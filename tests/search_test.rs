use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use tempfile::TempDir;
use vault_lite_search::db::{Database, StoredChunk};
use vault_lite_search::embeddings::{serialize_vector, EmbeddingClient};
use vault_lite_search::search::{
    apply_path_boosts, cosine_similarity, fts_search, fts_search_or_warn, hydrate_results,
    normalize_fts_query, reciprocal_rank_fusion, search_with_embedding_client, semantic_scan,
    FusedId, RankedId,
};

#[test]
fn cosine_similarity_scores_identical_vectors_highest() {
    let a = vec![1.0, 0.0, 0.0];
    let b = vec![1.0, 0.0, 0.0];
    let c = vec![0.0, 1.0, 0.0];

    assert!(cosine_similarity(&a, &b) > 0.99);
    assert!(cosine_similarity(&a, &c) < 0.01);
}

#[test]
fn cosine_similarity_handles_invalid_shapes_as_zero() {
    assert_eq!(cosine_similarity(&[], &[]), 0.0);
    assert_eq!(cosine_similarity(&[1.0, 0.0], &[1.0]), 0.0);
    assert_eq!(cosine_similarity(&[0.0, 0.0], &[1.0, 0.0]), 0.0);
    assert_eq!(cosine_similarity(&[1.0, 0.0], &[0.0, 0.0]), 0.0);
}

#[test]
fn rrf_combines_ranked_lists() {
    let semantic = vec![RankedId { id: 1, rank: 1 }, RankedId { id: 2, rank: 2 }];
    let fts = vec![RankedId { id: 2, rank: 1 }, RankedId { id: 3, rank: 2 }];
    let merged = reciprocal_rank_fusion(&[semantic, fts], 60, 3);

    assert_eq!(merged.len(), 3);
    assert_eq!(merged[0].id, 2);
}

#[test]
fn rrf_tie_order_is_deterministic_by_id() {
    let first = vec![RankedId { id: 2, rank: 1 }];
    let second = vec![RankedId { id: 1, rank: 1 }];
    let merged = reciprocal_rank_fusion(&[first, second], 60, 10);

    assert_eq!(
        merged.iter().map(|item| item.id).collect::<Vec<_>>(),
        vec![1, 2]
    );
}

#[test]
fn path_boosts_prefer_atomic_when_scores_are_close() {
    let db = migrated_db();
    insert_file_chunks(
        &db,
        "10_Notes/summary.md",
        &[("summary", "summary body", &[1.0, 0.0])],
    );
    insert_file_chunks(
        &db,
        "20_Atomic/concept.md",
        &[("concept", "concept body", &[1.0, 0.0])],
    );

    let boosted = apply_path_boosts(
        &db,
        &[
            FusedId {
                id: 1,
                score: 0.0164,
            },
            FusedId {
                id: 2,
                score: 0.0161,
            },
        ],
        2,
    )
    .unwrap();

    assert_eq!(
        boosted.iter().map(|item| item.id).collect::<Vec<_>>(),
        vec![2, 1]
    );
}

#[test]
fn semantic_scan_ranks_inserted_embeddings_by_cosine_similarity() {
    let db = migrated_db();
    insert_file_chunks(
        &db,
        "note.md",
        &[
            ("alpha", "alpha body", &[1.0, 0.0]),
            ("beta", "beta body", &[0.0, 1.0]),
        ],
    );

    let results = semantic_scan(&db, &[0.9, 0.1], 2).unwrap();

    assert_eq!(results.len(), 2);
    assert_eq!(results[0].rank, 1);
    assert_eq!(results[0].id, 1);
    assert_eq!(results[1].rank, 2);
    assert_eq!(results[1].id, 2);
}

#[test]
fn semantic_scan_skips_malformed_and_mismatched_embeddings() {
    let db = migrated_db();
    insert_file_chunks(
        &db,
        "note.md",
        &[
            ("valid", "valid body", &[1.0, 0.0]),
            ("wrong-dimension", "wrong body", &[0.0, 1.0]),
            ("malformed", "malformed body", &[0.5, 0.5]),
        ],
    );
    db.conn()
        .execute(
            "UPDATE embeddings SET dimensions = 3, vector_blob = ?1 WHERE chunk_id = 2",
            [serialize_vector(&[0.0, 1.0, 0.0])],
        )
        .unwrap();
    db.conn()
        .execute(
            "UPDATE embeddings SET dimensions = 2, vector_blob = ?1 WHERE chunk_id = 3",
            [&[1_u8, 2, 3][..]],
        )
        .unwrap();

    let results = semantic_scan(&db, &[1.0, 0.0], 10).unwrap();

    assert_eq!(results, vec![RankedId { id: 1, rank: 1 }]);
}

#[test]
fn hydrate_results_skips_missing_chunk_ids_and_reassigns_ranks() {
    let db = migrated_db();
    insert_file_chunks(&db, "note.md", &[("heading", "body", &[1.0, 0.0])]);

    let results = hydrate_results(
        &db,
        &[
            FusedId {
                id: 999,
                score: 1.0,
            },
            FusedId { id: 1, score: 0.5 },
        ],
        "hybrid",
    )
    .unwrap();

    assert_eq!(results.len(), 1);
    assert_eq!(results[0].rank, 1);
    assert_eq!(results[0].score, 0.5);
    assert_eq!(results[0].path, "note.md");
}

#[test]
fn search_with_embedding_client_returns_empty_without_request_when_limit_is_zero() {
    let db = migrated_db();
    let client = EmbeddingClient::new("http://127.0.0.1:9", "test-key", "test-model").unwrap();

    let results = search_with_embedding_client(&db, &client, "query", 0).unwrap();

    assert!(results.is_empty());
}

#[test]
fn search_with_embedding_client_returns_empty_without_request_when_db_has_no_embeddings() {
    let db = migrated_db();
    let client = EmbeddingClient::new("http://127.0.0.1:9", "test-key", "test-model").unwrap();

    let results = search_with_embedding_client(&db, &client, "query", 8).unwrap();

    assert!(results.is_empty());
}

#[test]
fn search_cli_on_pristine_db_does_not_require_api_key() {
    let tmp = TempDir::new().unwrap();
    let vault_path = tmp.path().join("vault");
    let config_home = tmp.path().join("home");
    let config_dir = config_home.join(".config/vault-lite");
    let db_path = tmp.path().join("vault-lite.sqlite3");
    fs::create_dir_all(&vault_path).unwrap();
    fs::create_dir_all(&config_dir).unwrap();
    fs::write(
        config_dir.join("config.toml"),
        format!(
            "vault_path = {:?}\ndb_path = {:?}\nembedding_base_url = \"http://127.0.0.1:9\"\nembedding_model = \"test-model\"\n",
            vault_path,
            db_path
        ),
    )
    .unwrap();

    let output = Command::new(env!("CARGO_BIN_EXE_vault-lite"))
        .arg("search")
        .arg("query")
        .env("HOME", &config_home)
        .env_remove("OPENAI_API_KEY")
        .env_remove("VAULT_LITE_OPENAI_API_KEY")
        .output()
        .unwrap();

    assert!(
        output.status.success(),
        "status={:?} stderr={}",
        output.status.code(),
        String::from_utf8_lossy(&output.stderr)
    );
    assert_eq!(String::from_utf8_lossy(&output.stdout), "");
}

#[test]
fn normalize_fts_query_quotes_each_whitespace_token() {
    assert_eq!(
        normalize_fts_query("Everything Claude Code"),
        r#""Everything" "Claude" "Code""#
    );
}

#[test]
fn normalize_fts_query_preserves_cjk_tokens() {
    assert_eq!(normalize_fts_query("文字化け 修正"), r#""文字化け" "修正""#);
}

#[test]
fn normalize_fts_query_quotes_hyphenated_tokens_intact() {
    // Without quoting, FTS5 would treat `-` as a NEAR/NOT operator hint.
    assert_eq!(normalize_fts_query("foo-bar"), r#""foo-bar""#);
}

#[test]
fn normalize_fts_query_escapes_internal_double_quotes() {
    // FTS5 phrase escape rule: `"` -> `""`. Then the whole token is wrapped in
    // outer quotes, so a token like `"hi"` becomes `"""hi"""`.
    assert_eq!(normalize_fts_query(r#"say "hi""#), r#""say" """hi""""#);
}

#[test]
fn normalize_fts_query_returns_empty_for_blank_input() {
    assert_eq!(normalize_fts_query(""), "");
}

#[test]
fn normalize_fts_query_returns_empty_for_whitespace_only_input() {
    assert_eq!(normalize_fts_query("   \t\n"), "");
}

#[test]
fn fts_search_returns_empty_for_blank_query_without_querying_db() {
    // Even on a DB with no chunks_fts table, the empty-query early return must
    // succeed instead of bubbling up a "no such table" error.
    let db = Database::open_memory().unwrap();
    let results = fts_search(&db, "   ", 5).unwrap();
    assert!(results.is_empty());
}

#[test]
fn fts_search_matches_concatenated_cjk_query_via_trigram() {
    // Phase 2: trigram tokenizer enables substring match across CJK strings.
    // The query `文字化け` (4 chars → trigrams: 文字化, 字化け) matches the
    // document `これは文字化け修正です` even though the document never has
    // whitespace-separated `文字化け` as its own token.
    let db = migrated_db();
    insert_fts_row(&db, 1, "note.md", "h", "h", "これは文字化け修正です");

    let results = fts_search(&db, "文字化け", 5).unwrap();

    assert!(
        !results.is_empty(),
        "trigram must return substring match across the larger CJK token"
    );
    assert_eq!(results[0].id, 1);
}

#[test]
fn fts_search_matches_isolated_cjk_token_in_document() {
    let db = migrated_db();
    insert_fts_row(&db, 1, "note.md", "h", "h", "あ 文字化け い");

    let results = fts_search(&db, "文字化け", 5).unwrap();

    assert!(
        !results.is_empty(),
        "expected match when query token appears whitespace-isolated in document"
    );
    assert_eq!(results[0].id, 1);
}

#[test]
fn fts_search_matches_cjk_substring_inside_larger_token_with_trigram() {
    // Phase 2: trigram-based substring match works inside a single CJK string
    // with no whitespace boundaries at all. This is the exact case unicode61
    // could not handle and the primary motivation for the Phase 2 switch.
    let db = migrated_db();
    insert_fts_row(&db, 1, "note.md", "h", "h", "文字化け修正");

    let results = fts_search(&db, "文字化け", 5).unwrap();

    assert!(
        !results.is_empty(),
        "trigram must return substring match inside a single CJK token"
    );
    assert_eq!(results[0].id, 1);
}

#[test]
fn fts_search_returns_empty_for_query_below_trigram_minimum() {
    // trigram needs at least 3 characters per token to generate any trigrams,
    // so a 2-char CJK query like `修正` cannot be searched. This documents
    // the regression from the unicode61 era for callers that relied on
    // 2-char term lookups (we have no such caller in production).
    let db = migrated_db();
    insert_fts_row(&db, 1, "note.md", "h", "h", "文字化け修正の方法");

    let results = fts_search(&db, "修正", 5).unwrap();

    assert!(
        results.is_empty(),
        "queries shorter than 3 chars yield no trigrams and must return empty"
    );
}

#[test]
fn fts_search_or_warn_routes_failure_through_callback() {
    // open_memory() does not create chunks_fts, so the prepare in fts_search
    // fails. fts_search_or_warn must surface the error via the callback while
    // still returning the silent empty fallback we ship to callers.
    let db = Database::open_memory().unwrap();
    let mut warnings: Vec<String> = Vec::new();

    let results = fts_search_or_warn(&db, "broken", 5, |msg| warnings.push(msg.to_string()));

    assert!(results.is_empty(), "expected empty fallback on FTS failure");
    assert_eq!(warnings.len(), 1, "expected exactly one warning callback");
    assert!(
        warnings[0].contains("FTS search failed"),
        "warning should mention FTS search failure, got: {}",
        warnings[0]
    );
    assert!(
        warnings[0].contains("broken"),
        "warning should include the original query for triage, got: {}",
        warnings[0]
    );
}

fn migrated_db() -> Database {
    let mut db = Database::open_memory().unwrap();
    db.migrate().unwrap();
    db
}

/// Build a tempdir layout that the CLI can use as its `$HOME`, write a config
/// pointing at a tempdir DB and an unreachable embedding endpoint, and return
/// the paths the test needs.
fn cli_test_layout(tmp: &TempDir) -> (PathBuf, PathBuf) {
    let config_home = tmp.path().join("home");
    let config_dir = config_home.join(".config/vault-lite");
    let vault_path = tmp.path().join("vault");
    let db_path = tmp.path().join("vault-lite.sqlite3");
    fs::create_dir_all(&vault_path).unwrap();
    fs::create_dir_all(&config_dir).unwrap();
    fs::write(
        config_dir.join("config.toml"),
        format!(
            "vault_path = {:?}\ndb_path = {:?}\nembedding_base_url = \"http://127.0.0.1:1\"\nembedding_model = \"test-model\"\n",
            vault_path, db_path,
        ),
    )
    .unwrap();
    (config_home, db_path)
}

/// Populate the test DB with one file whose chunk lives in `chunks`,
/// `embeddings`, and `chunks_fts` together. This is what `has_searchable_embeddings()`
/// needs to return true so embedding/hybrid mode reaches the API key step.
fn populate_db_for_cli_tests(db_path: &Path) {
    let mut db = Database::open(db_path).unwrap();
    db.migrate().unwrap();
    let chunk = StoredChunk {
        chunk_hash: "h",
        chunk_index: 0,
        heading: "Everything Claude Code",
        heading_path: "Everything Claude Code",
        line_start: 1,
        line_end: 5,
        text: "this body mentions everything claude code keyword",
        provider: "test",
        model: "test-model",
        vector: &[1.0, 0.0, 0.0, 0.0],
    };
    db.replace_file_chunks("notes/everything.md", 1, 100, "hash", &[chunk])
        .unwrap();
}

#[test]
fn cli_keyword_mode_succeeds_without_api_key() {
    let tmp = TempDir::new().unwrap();
    let (config_home, db_path) = cli_test_layout(&tmp);
    populate_db_for_cli_tests(&db_path);

    let output = Command::new(env!("CARGO_BIN_EXE_vault-lite"))
        .args(["search", "everything", "--mode", "keyword", "--json"])
        .env("HOME", &config_home)
        .env_remove("OPENAI_API_KEY")
        .env_remove("VAULT_LITE_OPENAI_API_KEY")
        .output()
        .unwrap();

    assert!(
        output.status.success(),
        "expected --mode keyword to succeed without any API key configured: status={:?} stderr={}",
        output.status.code(),
        String::from_utf8_lossy(&output.stderr),
    );
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(
        stdout.contains(r#""match_type": "keyword""#),
        "expected match_type=keyword in JSON output, got: {stdout}",
    );
}

#[test]
fn cli_keyword_distinguishes_a_miss_from_an_unavailable_fts_index() {
    let tmp = TempDir::new().unwrap();
    let (home, db_path) = cli_test_layout(&tmp);
    populate_db_for_cli_tests(&db_path);
    let search = || {
        Command::new(env!("CARGO_BIN_EXE_vault-lite"))
            .args(["search", "absent", "--mode", "keyword", "--json"])
            .env_clear()
            .env("HOME", &home)
            .output()
            .unwrap()
    };
    let miss = search();
    assert!(miss.status.success());
    assert_eq!(
        serde_json::from_slice::<serde_json::Value>(&miss.stdout).unwrap(),
        serde_json::json!([])
    );

    Database::open(&db_path)
        .unwrap()
        .conn()
        .execute_batch("DROP TABLE chunks_fts")
        .unwrap();
    let failure = search();
    assert!(!failure.status.success());
    assert!(failure.stdout.is_empty());
}

#[test]
fn cli_embedding_mode_fails_when_api_key_is_missing() {
    let tmp = TempDir::new().unwrap();
    let (config_home, db_path) = cli_test_layout(&tmp);
    populate_db_for_cli_tests(&db_path);

    let output = Command::new(env!("CARGO_BIN_EXE_vault-lite"))
        .args(["search", "everything", "--mode", "embedding"])
        .env("HOME", &config_home)
        .env_remove("OPENAI_API_KEY")
        .env_remove("VAULT_LITE_OPENAI_API_KEY")
        .output()
        .unwrap();

    assert!(
        !output.status.success(),
        "expected --mode embedding to fail without API key configured",
    );
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("missing API key"),
        "expected 'missing API key' diagnostic in stderr, got: {stderr}",
    );
}

#[test]
fn cli_keyword_mode_does_not_reach_unreachable_embedding_endpoint() {
    // With a dummy API key configured, embedding mode will reach the HTTP
    // layer and fail (port 1 refuses connections). Keyword mode must not
    // touch the HTTP layer at all, so it succeeds even with the same
    // unreachable endpoint configured.
    let tmp = TempDir::new().unwrap();
    let (config_home, db_path) = cli_test_layout(&tmp);
    populate_db_for_cli_tests(&db_path);

    let keyword_output = Command::new(env!("CARGO_BIN_EXE_vault-lite"))
        .args(["search", "everything", "--mode", "keyword", "--json"])
        .env("HOME", &config_home)
        .env("VAULT_LITE_OPENAI_API_KEY", "dummy-not-used-by-keyword")
        .output()
        .unwrap();
    assert!(
        keyword_output.status.success(),
        "keyword mode must succeed even with an unreachable embedding endpoint: stderr={}",
        String::from_utf8_lossy(&keyword_output.stderr),
    );

    let embedding_output = Command::new(env!("CARGO_BIN_EXE_vault-lite"))
        .args(["search", "everything", "--mode", "embedding"])
        .env("HOME", &config_home)
        .env("VAULT_LITE_OPENAI_API_KEY", "dummy-not-used-by-keyword")
        .output()
        .unwrap();
    assert!(
        !embedding_output.status.success(),
        "embedding mode must fail when the configured endpoint is unreachable",
    );
}

/// Insert a single row into the `chunks_fts` virtual table without going
/// through the chunks/embeddings pipeline. Used by CJK-tokenization tests that
/// need direct control over the `text` column to verify what the unicode61
/// tokenizer can and cannot find.
fn insert_fts_row(
    db: &Database,
    rowid: i64,
    path: &str,
    heading: &str,
    heading_path: &str,
    text: &str,
) {
    db.conn()
        .execute(
            "INSERT INTO chunks_fts (rowid, path, heading, heading_path, text)
             VALUES (?1, ?2, ?3, ?4, ?5)",
            rusqlite::params![rowid, path, heading, heading_path, text],
        )
        .expect("failed to insert chunks_fts row in test fixture");
}

fn insert_file_chunks(db: &Database, path: &str, chunks: &[(&str, &str, &[f32])]) {
    let stored_chunks = chunks
        .iter()
        .enumerate()
        .map(|(index, (heading, text, vector))| StoredChunk {
            chunk_hash: heading,
            chunk_index: index,
            heading,
            heading_path: heading,
            line_start: index + 1,
            line_end: index + 1,
            text,
            provider: "test",
            model: "test-model",
            vector,
        })
        .collect::<Vec<_>>();

    db.replace_file_chunks(path, 1, 1, "hash", &stored_chunks)
        .unwrap();
}
