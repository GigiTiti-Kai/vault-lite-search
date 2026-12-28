use std::cell::RefCell;
use std::fs;
use std::path::Path;
use std::process::Command;
use std::rc::Rc;

use anyhow::{anyhow, Result};
use rusqlite::OptionalExtension;
use tempfile::TempDir;
use vault_lite_search::config::Config;
use vault_lite_search::db::{Database, StoredChunk};
use vault_lite_search::indexer::{index_vault_with_embedder, Embedder, IndexSummary};

struct FakeEmbedder {
    responses: RefCell<Vec<Result<Vec<Vec<f32>>>>>,
}

impl FakeEmbedder {
    fn new(responses: Vec<Result<Vec<Vec<f32>>>>) -> Self {
        Self {
            responses: RefCell::new(responses),
        }
    }
}

impl Embedder for FakeEmbedder {
    fn embed(&self, _texts: &[String]) -> Result<Vec<Vec<f32>>> {
        self.responses.borrow_mut().remove(0)
    }
}

struct CountingEmbedder {
    response: Vec<Vec<f32>>,
    calls: Rc<RefCell<usize>>,
}

impl CountingEmbedder {
    fn new(response: Vec<Vec<f32>>) -> Self {
        Self {
            response,
            calls: Rc::new(RefCell::new(0)),
        }
    }

    fn call_count(&self) -> usize {
        *self.calls.borrow()
    }
}

impl Embedder for CountingEmbedder {
    fn embed(&self, _texts: &[String]) -> Result<Vec<Vec<f32>>> {
        *self.calls.borrow_mut() += 1;
        Ok(self.response.clone())
    }
}

struct RecordingEmbedder {
    texts: Rc<RefCell<Vec<Vec<String>>>>,
}

impl RecordingEmbedder {
    fn new() -> Self {
        Self {
            texts: Rc::new(RefCell::new(Vec::new())),
        }
    }

    fn batches(&self) -> Vec<Vec<String>> {
        self.texts.borrow().clone()
    }
}

impl Embedder for RecordingEmbedder {
    fn embed(&self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
        self.texts.borrow_mut().push(texts.to_vec());
        Ok(texts.iter().map(|_| vec![1.0, 0.0]).collect())
    }
}

#[test]
fn indexes_one_markdown_file_into_chunks() {
    let tmp = TempDir::new().unwrap();
    let db = migrated_db();
    fs::write(
        tmp.path().join("note.md"),
        "# One\nfirst section\n\n## Two\nsecond section\n",
    )
    .unwrap();
    let config = test_config(tmp.path(), 8);
    let embedder = FakeEmbedder::new(vec![Ok(vec![vec![1.0, 0.0], vec![0.0, 1.0]])]);

    let summary = index_vault_with_embedder(&config, &db, &embedder).unwrap();

    assert_eq!(
        summary,
        IndexSummary {
            files_indexed: 1,
            chunks_indexed: 2,
            files_failed: 0,
        }
    );
    assert_eq!(table_count(&db, "chunks"), 2);
    assert_eq!(table_count(&db, "embeddings"), 2);
    assert_eq!(table_count(&db, "failed_chunks"), 0);
}

#[test]
fn empty_markdown_file_indexes_as_zero_chunks_without_failure() {
    let tmp = TempDir::new().unwrap();
    let db = migrated_db();
    fs::write(tmp.path().join("2026-04-19.md"), "").unwrap();
    let config = test_config(tmp.path(), 8);
    let embedder = RecordingEmbedder::new();

    let summary = index_vault_with_embedder(&config, &db, &embedder).unwrap();

    assert_eq!(
        summary,
        IndexSummary {
            files_indexed: 1,
            chunks_indexed: 0,
            files_failed: 0,
        }
    );
    assert!(embedder.batches().is_empty());
    assert_eq!(chunk_count_for_path(&db, "2026-04-19.md"), 0);
    assert_eq!(failed_chunk_count_for_path(&db, "2026-04-19.md"), 0);
    let (status, error) = file_status_and_error(&db, "2026-04-19.md").unwrap();
    assert_eq!(status, "indexed");
    assert_eq!(error, None);
}

#[test]
fn frontmatter_only_is_not_sent_for_embedding() {
    let tmp = TempDir::new().unwrap();
    let db = migrated_db();
    fs::write(
        tmp.path().join("note.md"),
        "---\ntags:\n  - vault-lite\n---\n",
    )
    .unwrap();
    let config = test_config(tmp.path(), 8);
    let embedder = RecordingEmbedder::new();

    let summary = index_vault_with_embedder(&config, &db, &embedder).unwrap();

    assert_eq!(
        summary,
        IndexSummary {
            files_indexed: 1,
            chunks_indexed: 0,
            files_failed: 0,
        }
    );
    assert!(embedder.batches().is_empty());
    assert_eq!(chunk_count_for_path(&db, "note.md"), 0);
}

#[test]
fn long_markdown_body_is_split_into_multiple_embedding_chunks() {
    let tmp = TempDir::new().unwrap();
    let db = migrated_db();
    let long_body = "a".repeat(9_500);
    fs::write(tmp.path().join("long.md"), format!("# Long\n{long_body}\n")).unwrap();
    let config = test_config(tmp.path(), 8);
    let embedder = RecordingEmbedder::new();

    let summary = index_vault_with_embedder(&config, &db, &embedder).unwrap();
    let batches = embedder.batches();
    let embedded_texts = batches.into_iter().flatten().collect::<Vec<_>>();

    assert_eq!(summary.files_indexed, 1);
    assert_eq!(summary.files_failed, 0);
    assert!(summary.chunks_indexed > 1);
    assert!(embedded_texts.len() > 1);
    assert!(embedded_texts
        .iter()
        .all(|text| text.chars().count() <= 4_000));
    assert_eq!(
        chunk_count_for_path(&db, "long.md"),
        summary.chunks_indexed as i64
    );
    assert_eq!(failed_chunk_count_for_path(&db, "long.md"), 0);
}

#[test]
fn embedding_failure_records_failed_chunks_without_deleting_existing_chunks() {
    let tmp = TempDir::new().unwrap();
    let db = migrated_db();
    let note_path = tmp.path().join("note.md");
    fs::write(
        &note_path,
        "# One\nfirst section\n\n## Two\nsecond section\n",
    )
    .unwrap();
    let config = test_config(tmp.path(), 8);
    let first_embedder = FakeEmbedder::new(vec![Ok(vec![vec![1.0, 0.0], vec![0.0, 1.0]])]);
    index_vault_with_embedder(&config, &db, &first_embedder).unwrap();
    assert_eq!(table_count(&db, "chunks"), 2);

    fs::write(
        &note_path,
        "# Changed\nnew body\n\n## Still two\nnew body\n",
    )
    .unwrap();
    let failing_embedder = FakeEmbedder::new(vec![Err(anyhow!("provider unavailable"))]);

    let summary = index_vault_with_embedder(&config, &db, &failing_embedder).unwrap();

    assert_eq!(
        summary,
        IndexSummary {
            files_indexed: 0,
            chunks_indexed: 0,
            files_failed: 1,
        }
    );
    assert_eq!(table_count(&db, "chunks"), 2);
    assert_eq!(table_count(&db, "failed_chunks"), 2);
    let (status, error) = file_status_and_error(&db, "note.md").unwrap();
    assert_eq!(status, "failed");
    assert_eq!(error.as_deref(), Some("embedding: provider unavailable"));
}

#[test]
fn successful_reindex_replaces_existing_chunks_atomically() {
    let tmp = TempDir::new().unwrap();
    let db = migrated_db();
    let note_path = tmp.path().join("note.md");
    fs::write(
        &note_path,
        "# One\nfirst section\n\n## Two\nsecond section\n",
    )
    .unwrap();
    let config = test_config(tmp.path(), 8);
    let first_embedder = FakeEmbedder::new(vec![Ok(vec![vec![1.0, 0.0], vec![0.0, 1.0]])]);
    index_vault_with_embedder(&config, &db, &first_embedder).unwrap();

    fs::write(&note_path, "# Replaced\nonly one section\n").unwrap();
    let second_embedder = FakeEmbedder::new(vec![Ok(vec![vec![0.5, 0.5]])]);
    let summary = index_vault_with_embedder(&config, &db, &second_embedder).unwrap();

    assert_eq!(
        summary,
        IndexSummary {
            files_indexed: 1,
            chunks_indexed: 1,
            files_failed: 0,
        }
    );
    assert_eq!(table_count(&db, "chunks"), 1);
    assert_eq!(table_count(&db, "embeddings"), 1);
    assert_eq!(table_count(&db, "failed_chunks"), 0);
}

#[test]
fn sqlite_vec_dimension_mismatch_is_recorded_as_file_failure() {
    let tmp = TempDir::new().unwrap();
    let db = migrated_db();
    if !db.sqlite_vec_available() {
        eprintln!("skipping sqlite-vec dimension mismatch regression: sqlite-vec unavailable");
        return;
    }

    let note_path = tmp.path().join("note.md");
    fs::write(&note_path, "# One\nfirst section\n").unwrap();
    let config = test_config(tmp.path(), 8);
    let first_embedder = FakeEmbedder::new(vec![Ok(vec![vec![1.0, 0.0]])]);
    index_vault_with_embedder(&config, &db, &first_embedder).unwrap();
    assert_eq!(
        db.get_metadata("embedding_dimensions").unwrap(),
        Some("2".to_string())
    );

    fs::write(&note_path, "# Changed\nnew body\n").unwrap();
    let mismatched_embedder = FakeEmbedder::new(vec![Ok(vec![vec![1.0, 0.0, 0.0]])]);

    let summary = index_vault_with_embedder(&config, &db, &mismatched_embedder).unwrap();

    assert_eq!(
        summary,
        IndexSummary {
            files_indexed: 0,
            chunks_indexed: 0,
            files_failed: 1,
        }
    );
    assert_eq!(table_count(&db, "chunks"), 1);
    assert!(table_count(&db, "failed_chunks") > 0);
    assert_eq!(
        db.get_metadata("embedding_dimensions").unwrap(),
        Some("2".to_string())
    );
}

#[test]
fn vector_shape_mismatch_records_failure_without_replacing_existing_chunks() {
    let tmp = TempDir::new().unwrap();
    let db = migrated_db();
    let note_path = tmp.path().join("note.md");
    fs::write(
        &note_path,
        "# One\nfirst section\n\n## Two\nsecond section\n",
    )
    .unwrap();
    let config = test_config(tmp.path(), 8);
    let first_embedder = FakeEmbedder::new(vec![Ok(vec![vec![1.0, 0.0], vec![0.0, 1.0]])]);
    index_vault_with_embedder(&config, &db, &first_embedder).unwrap();

    fs::write(
        &note_path,
        "# Changed\nnew body\n\n## Still two\nnew body\n",
    )
    .unwrap();
    let mismatched_embedder = FakeEmbedder::new(vec![Ok(vec![vec![1.0, 0.0], vec![1.0]])]);

    let summary = index_vault_with_embedder(&config, &db, &mismatched_embedder).unwrap();

    assert_eq!(summary.files_failed, 1);
    assert_eq!(table_count(&db, "chunks"), 2);
    assert_eq!(table_count(&db, "failed_chunks"), 2);
    let (status, error) = file_status_and_error(&db, "note.md").unwrap();
    assert_eq!(status, "failed");
    assert!(error
        .as_deref()
        .unwrap()
        .starts_with("validation: embedding dimension mismatch"));
}

#[test]
fn failed_reindex_is_retried_even_when_file_content_is_unchanged_after_failure() {
    let tmp = TempDir::new().unwrap();
    let db = migrated_db();
    let note_path = tmp.path().join("note.md");
    fs::write(&note_path, "# One\nfirst section\n").unwrap();
    let config = test_config(tmp.path(), 8);
    let first_embedder = FakeEmbedder::new(vec![Ok(vec![vec![1.0, 0.0]])]);
    index_vault_with_embedder(&config, &db, &first_embedder).unwrap();

    fs::write(&note_path, "# Changed\nnew body\n").unwrap();
    let failing_embedder = FakeEmbedder::new(vec![Err(anyhow!("provider unavailable"))]);
    let failed_summary = index_vault_with_embedder(&config, &db, &failing_embedder).unwrap();
    assert_eq!(failed_summary.files_failed, 1);

    let succeeding_embedder = FakeEmbedder::new(vec![Ok(vec![vec![0.0, 1.0]])]);
    let retry_summary = index_vault_with_embedder(&config, &db, &succeeding_embedder).unwrap();

    assert_eq!(
        retry_summary,
        IndexSummary {
            files_indexed: 1,
            chunks_indexed: 1,
            files_failed: 0,
        }
    );
    let (status, error) = file_status_and_error(&db, "note.md").unwrap();
    assert_eq!(status, "indexed");
    assert_eq!(error, None);
    assert_eq!(chunk_count_for_path(&db, "note.md"), 1);
    assert_eq!(failed_chunk_count_for_path(&db, "note.md"), 0);
}

#[test]
fn prepare_failure_records_file_level_failure_and_failed_status() {
    let tmp = TempDir::new().unwrap();
    let db = migrated_db();
    let note_path = tmp.path().join("broken.md");
    fs::write(&note_path, [0xff_u8, 0xfe, b'\n']).unwrap();
    let config = test_config(tmp.path(), 8);
    let embedder = FakeEmbedder::new(vec![]);

    let summary = index_vault_with_embedder(&config, &db, &embedder).unwrap();

    assert_eq!(
        summary,
        IndexSummary {
            files_indexed: 0,
            chunks_indexed: 0,
            files_failed: 1,
        }
    );
    assert_eq!(failed_chunk_count_for_path(&db, "broken.md"), 1);
    let (status, error) = file_status_and_error(&db, "broken.md").unwrap();
    assert_eq!(status, "failed");
    assert!(error
        .as_deref()
        .unwrap()
        .starts_with("read: failed to read "));
}

#[test]
fn unchanged_vault_is_indexed_incrementally_without_reembedding() {
    let tmp = TempDir::new().unwrap();
    let db = migrated_db();
    fs::write(tmp.path().join("note.md"), "# One\nfirst section\n").unwrap();
    let config = test_config(tmp.path(), 8);
    let embedder = CountingEmbedder::new(vec![vec![1.0, 0.0]]);

    let first_summary = index_vault_with_embedder(&config, &db, &embedder).unwrap();
    let second_summary = index_vault_with_embedder(&config, &db, &embedder).unwrap();

    assert_eq!(embedder.call_count(), 1);
    assert_eq!(
        first_summary,
        IndexSummary {
            files_indexed: 1,
            chunks_indexed: 1,
            files_failed: 0,
        }
    );
    assert_eq!(
        second_summary,
        IndexSummary {
            files_indexed: 0,
            chunks_indexed: 0,
            files_failed: 0,
        }
    );
    assert_eq!(table_count(&db, "chunks"), 1);
}

#[test]
fn deleted_files_are_pruned_from_the_index() {
    let tmp = TempDir::new().unwrap();
    let db = migrated_db();
    let keep_path = tmp.path().join("keep.md");
    let delete_path = tmp.path().join("delete.md");
    fs::write(&keep_path, "# Keep\nbody\n").unwrap();
    fs::write(&delete_path, "# Delete\nbody\n").unwrap();
    let config = test_config(tmp.path(), 8);
    let first_embedder =
        FakeEmbedder::new(vec![Ok(vec![vec![1.0, 0.0]]), Ok(vec![vec![0.0, 1.0]])]);
    index_vault_with_embedder(&config, &db, &first_embedder).unwrap();
    assert_eq!(table_count(&db, "files"), 2);
    assert_eq!(chunk_count_for_path(&db, "delete.md"), 1);

    fs::remove_file(&delete_path).unwrap();
    let second_embedder = FakeEmbedder::new(vec![]);
    let summary = index_vault_with_embedder(&config, &db, &second_embedder).unwrap();

    assert_eq!(
        summary,
        IndexSummary {
            files_indexed: 0,
            chunks_indexed: 0,
            files_failed: 0,
        }
    );
    assert_eq!(table_count(&db, "files"), 1);
    assert_eq!(file_count_for_path(&db, "delete.md"), 0);
    assert_eq!(chunk_count_for_path(&db, "delete.md"), 0);
    assert_eq!(failed_chunk_count_for_path(&db, "delete.md"), 0);
    assert_eq!(fts_count_for_path(&db, "delete.md"), 0);
    assert_eq!(embedding_count_for_path(&db, "delete.md"), 0);
    if db.sqlite_vec_available() {
        assert_eq!(vec_count_for_path(&db, "delete.md"), 0);
    }
}

#[test]
fn index_cli_deletion_only_cleanup_does_not_require_api_key() {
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

    let mut db = Database::open(&db_path).unwrap();
    db.migrate().unwrap();
    db.replace_file_chunks(
        "stale.md",
        1,
        1,
        "hash",
        &[StoredChunk {
            chunk_hash: "chunk",
            chunk_index: 0,
            heading: "stale",
            heading_path: "stale",
            line_start: 1,
            line_end: 1,
            text: "stale body",
            provider: "test",
            model: "test-model",
            vector: &[1.0, 0.0],
        }],
    )
    .unwrap();

    let output = Command::new(env!("CARGO_BIN_EXE_vault-lite"))
        .arg("index")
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
    assert_eq!(
        String::from_utf8_lossy(&output.stdout),
        "indexed files=0 chunks=0 failed_files=0\n"
    );

    let mut db = Database::open(&db_path).unwrap();
    db.migrate().unwrap();
    assert_eq!(table_count(&db, "files"), 0);
    assert_eq!(table_count(&db, "chunks"), 0);
}

fn migrated_db() -> Database {
    let mut db = Database::open_memory().unwrap();
    db.migrate().unwrap();
    db
}

fn test_config(vault_path: &Path, embedding_batch_size: usize) -> Config {
    Config {
        vault_path: vault_path.to_path_buf(),
        db_path: vault_path.join("index.sqlite"),
        embedding_base_url: "https://example.invalid/v1".to_string(),
        embedding_model: "test-model".to_string(),
        embedding_batch_size,
        ignore: Vec::new(),
        keyword_only_path_sha256: Vec::new(),
    }
}

fn table_count(db: &Database, table_name: &str) -> i64 {
    db.conn()
        .query_row(&format!("SELECT COUNT(*) FROM {table_name}"), [], |row| {
            row.get(0)
        })
        .unwrap()
}

fn file_count_for_path(db: &Database, path: &str) -> i64 {
    db.conn()
        .query_row(
            "SELECT COUNT(*) FROM files WHERE path = ?1",
            [path],
            |row| row.get(0),
        )
        .unwrap()
}

fn file_status_and_error(db: &Database, path: &str) -> Option<(String, Option<String>)> {
    db.conn()
        .query_row(
            "SELECT status, last_error FROM files WHERE path = ?1",
            [path],
            |row| Ok((row.get(0)?, row.get(1)?)),
        )
        .optional()
        .unwrap()
}

fn chunk_count_for_path(db: &Database, path: &str) -> i64 {
    db.conn()
        .query_row(
            "SELECT COUNT(*)
             FROM chunks
             JOIN files ON files.id = chunks.file_id
             WHERE files.path = ?1",
            [path],
            |row| row.get(0),
        )
        .unwrap()
}

fn failed_chunk_count_for_path(db: &Database, path: &str) -> i64 {
    db.conn()
        .query_row(
            "SELECT COUNT(*) FROM failed_chunks WHERE path = ?1",
            [path],
            |row| row.get(0),
        )
        .unwrap()
}

fn fts_count_for_path(db: &Database, path: &str) -> i64 {
    db.conn()
        .query_row(
            "SELECT COUNT(*) FROM chunks_fts WHERE path = ?1",
            [path],
            |row| row.get(0),
        )
        .unwrap()
}

fn embedding_count_for_path(db: &Database, path: &str) -> i64 {
    db.conn()
        .query_row(
            "SELECT COUNT(*)
             FROM embeddings
             JOIN chunks ON chunks.id = embeddings.chunk_id
             JOIN files ON files.id = chunks.file_id
             WHERE files.path = ?1",
            [path],
            |row| row.get(0),
        )
        .unwrap()
}

fn vec_count_for_path(db: &Database, path: &str) -> i64 {
    db.conn()
        .query_row(
            "SELECT COUNT(*)
             FROM vec_chunks
             JOIN chunks ON chunks.id = vec_chunks.chunk_id
             JOIN files ON files.id = chunks.file_id
             WHERE files.path = ?1",
            [path],
            |row| row.get(0),
        )
        .unwrap()
}
