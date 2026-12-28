use std::collections::HashMap;

use anyhow::{anyhow, Context, Result};
use rusqlite::{params, OptionalExtension};

use crate::db::Database;
use crate::embeddings::{deserialize_vector, serialize_vector, EmbeddingClient};
use crate::output::SearchResult;

/// Search backend selected by the `--mode` CLI flag. Lives in this module
/// (rather than `main.rs`) because it is a search-domain type, not a
/// CLI-specific concern, and several search functions branch on it.
#[derive(Copy, Clone, Debug, PartialEq, Eq, clap::ValueEnum)]
pub enum SearchMode {
    /// Embedding similarity + FTS5 BM25 fused with RRF (default).
    Hybrid,
    /// Embedding similarity only, using the configured provider.
    Embedding,
    /// FTS5 BM25 only — does not call the embedding API at all.
    Keyword,
}

impl std::fmt::Display for SearchMode {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            SearchMode::Hybrid => write!(f, "hybrid"),
            SearchMode::Embedding => write!(f, "embedding"),
            SearchMode::Keyword => write!(f, "keyword"),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RankedId {
    pub id: i64,
    pub rank: usize,
}

#[derive(Debug, Clone, PartialEq)]
pub struct FusedId {
    pub id: i64,
    pub score: f64,
}

pub fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
    if a.is_empty() || a.len() != b.len() {
        return 0.0;
    }

    let mut dot = 0.0_f32;
    let mut norm_a = 0.0_f32;
    let mut norm_b = 0.0_f32;
    for (left, right) in a.iter().zip(b) {
        dot += left * right;
        norm_a += left * left;
        norm_b += right * right;
    }

    if norm_a == 0.0 || norm_b == 0.0 {
        return 0.0;
    }

    dot / (norm_a.sqrt() * norm_b.sqrt())
}

pub fn reciprocal_rank_fusion(lists: &[Vec<RankedId>], k: usize, limit: usize) -> Vec<FusedId> {
    let mut scores = HashMap::<i64, f64>::new();

    for list in lists {
        for item in list {
            let score = 1.0 / (k + item.rank) as f64;
            *scores.entry(item.id).or_insert(0.0) += score;
        }
    }

    let mut fused = scores
        .into_iter()
        .map(|(id, score)| FusedId { id, score })
        .collect::<Vec<_>>();
    fused.sort_by(|left, right| {
        right
            .score
            .total_cmp(&left.score)
            .then_with(|| left.id.cmp(&right.id))
    });
    fused.truncate(limit);
    fused
}

pub fn apply_path_boosts(db: &Database, fused: &[FusedId], limit: usize) -> Result<Vec<FusedId>> {
    let mut boosted = Vec::with_capacity(fused.len());

    for item in fused {
        let path = db
            .conn()
            .query_row(
                "SELECT files.path
                 FROM chunks
                 JOIN files ON files.id = chunks.file_id
                 WHERE chunks.id = ?1",
                params![item.id],
                |row| row.get::<_, String>(0),
            )
            .optional()
            .with_context(|| format!("failed to read path for chunk {}", item.id))?;
        let Some(path) = path else {
            continue;
        };

        boosted.push(FusedId {
            id: item.id,
            score: item.score * path_boost(&path),
        });
    }

    boosted.sort_by(|left, right| {
        right
            .score
            .total_cmp(&left.score)
            .then_with(|| left.id.cmp(&right.id))
    });
    boosted.truncate(limit);
    Ok(boosted)
}

fn path_boost(path: &str) -> f64 {
    if path.starts_with("20_Atomic/") {
        1.08
    } else if path.starts_with("10_Notes/") {
        1.03
    } else if path.starts_with("30_MOC/") {
        1.02
    } else {
        1.0
    }
}

pub fn semantic_scan(db: &Database, query_vector: &[f32], limit: usize) -> Result<Vec<RankedId>> {
    let mut stmt = db
        .conn()
        .prepare("SELECT chunk_id, dimensions, vector_blob FROM embeddings")
        .context("failed to prepare semantic scan")?;
    let rows = stmt
        .query_map([], |row| {
            let chunk_id = row.get::<_, i64>(0)?;
            let dimensions = row.get::<_, i64>(1)?;
            let blob = row.get::<_, Vec<u8>>(2)?;
            Ok((chunk_id, dimensions, blob))
        })
        .context("failed to query stored embeddings")?;

    let mut scored = Vec::new();
    for row in rows {
        let (chunk_id, dimensions, blob) = row.context("failed to read embedding row")?;
        if usize::try_from(dimensions).ok() != Some(query_vector.len()) {
            continue;
        }

        let vector = match deserialize_vector(&blob) {
            Ok(vector) if vector.len() == query_vector.len() => vector,
            Ok(_) => continue,
            Err(error) => {
                eprintln!("warning: skipping malformed embedding for chunk {chunk_id}: {error}");
                continue;
            }
        };
        scored.push((chunk_id, cosine_similarity(query_vector, &vector)));
    }

    scored.sort_by(|left, right| {
        right
            .1
            .total_cmp(&left.1)
            .then_with(|| left.0.cmp(&right.0))
    });
    Ok(scored
        .into_iter()
        .take(limit)
        .enumerate()
        .map(|(index, (id, _score))| RankedId {
            id,
            rank: index + 1,
        })
        .collect())
}

pub fn semantic_sqlite_vec(
    db: &Database,
    query_vector: &[f32],
    limit: usize,
) -> Result<Vec<RankedId>> {
    let query_blob = serialize_vector(query_vector);
    let mut stmt = db
        .conn()
        .prepare(
            "SELECT chunk_id
             FROM vec_chunks
             WHERE embedding MATCH ?1 AND k = ?2",
        )
        .context("failed to prepare sqlite-vec search")?;
    let rows = stmt
        .query_map(params![query_blob, limit as i64], |row| {
            row.get::<_, i64>(0)
        })
        .context("failed to query sqlite-vec index")?;
    let ids = rows
        .collect::<std::result::Result<Vec<_>, _>>()
        .context("failed to read sqlite-vec rows")?;

    Ok(ids
        .into_iter()
        .enumerate()
        .map(|(index, id)| RankedId {
            id,
            rank: index + 1,
        })
        .collect())
}

pub fn semantic_search(db: &Database, query_vector: &[f32], limit: usize) -> Result<Vec<RankedId>> {
    if db.sqlite_vec_available() {
        match semantic_sqlite_vec(db, query_vector, limit) {
            Ok(results) if !results.is_empty() => return Ok(results),
            Ok(_) => {}
            Err(error) => {
                eprintln!(
                    "warning: sqlite-vec search failed, falling back to cosine scan: {error}"
                );
            }
        }
    }

    semantic_scan(db, query_vector, limit)
}

/// Make a raw user query safe for SQLite FTS5 `MATCH` by quoting every
/// whitespace-separated token as a phrase. Internal `"` characters are escaped
/// per FTS5 rules (`"` -> `""`). Returns an empty string for whitespace-only
/// or empty input so callers can short-circuit without sending a malformed
/// `MATCH` argument to SQLite.
pub fn normalize_fts_query(raw: &str) -> String {
    raw.split_whitespace()
        .map(|token| {
            let escaped = token.replace('"', "\"\"");
            format!("\"{escaped}\"")
        })
        .collect::<Vec<_>>()
        .join(" ")
}

/// Run [`fts_search`] and route any failure through the supplied callback before
/// falling back to an empty result. Production callers pass an `eprintln!`
/// closure so silent FTS errors become observable; tests can capture the
/// warning text into a `Vec<String>` without having to swap stderr.
pub fn fts_search_or_warn(
    db: &Database,
    query: &str,
    limit: usize,
    mut warn: impl FnMut(&str),
) -> Vec<RankedId> {
    match fts_search(db, query, limit) {
        Ok(results) => results,
        Err(error) => {
            warn(&format!("FTS search failed for query {query:?}: {error:#}"));
            Vec::new()
        }
    }
}

pub fn fts_search(db: &Database, query: &str, limit: usize) -> Result<Vec<RankedId>> {
    let normalized = normalize_fts_query(query);
    if normalized.is_empty() {
        return Ok(Vec::new());
    }

    let mut stmt = db
        .conn()
        .prepare(
            "SELECT rowid
             FROM chunks_fts
             WHERE chunks_fts MATCH ?1
             ORDER BY rank
             LIMIT ?2",
        )
        .context("failed to prepare FTS search")?;
    let rows = stmt
        .query_map(params![normalized, limit as i64], |row| {
            row.get::<_, i64>(0)
        })
        .context("failed to query FTS index")?;
    let ids = rows
        .collect::<std::result::Result<Vec<_>, _>>()
        .context("failed to read FTS rows")?;

    Ok(ids
        .into_iter()
        .enumerate()
        .map(|(index, id)| RankedId {
            id,
            rank: index + 1,
        })
        .collect())
}

pub fn hydrate_results(
    db: &Database,
    fused: &[FusedId],
    match_type: &str,
) -> Result<Vec<SearchResult>> {
    let mut results = Vec::with_capacity(fused.len());

    for item in fused {
        let result = db
            .conn()
            .query_row(
                "SELECT files.path, chunks.heading, chunks.line_start, chunks.line_end, chunks.text
                 FROM chunks
                 JOIN files ON files.id = chunks.file_id
                 WHERE chunks.id = ?1",
                params![item.id],
                |row| {
                    let text = row.get::<_, String>(4)?;
                    Ok(SearchResult {
                        rank: results.len() + 1,
                        score: item.score,
                        path: row.get(0)?,
                        heading: row.get(1)?,
                        line_start: row.get::<_, i64>(2)? as usize,
                        line_end: row.get::<_, i64>(3)? as usize,
                        snippet: make_snippet(&text, 240),
                        match_type: match_type.to_string(),
                    })
                },
            )
            .optional()
            .with_context(|| format!("failed to hydrate search result for chunk {}", item.id))?;
        if let Some(result) = result {
            results.push(result);
        }
    }

    Ok(results)
}

/// FTS5-only search. Does **not** call the embedding API and does **not**
/// require an API key. Used by `--mode keyword` and as a fast offline path.
pub fn search_keyword(db: &Database, query: &str, limit: usize) -> Result<Vec<SearchResult>> {
    if limit == 0 {
        return Ok(Vec::new());
    }

    let candidate_limit = limit.saturating_mul(4).max(limit);
    let fts = fts_search(db, query, candidate_limit)?;
    if fts.is_empty() {
        return Ok(Vec::new());
    }

    let fused = reciprocal_rank_fusion(&[fts], 60, candidate_limit);
    let fused = apply_path_boosts(db, &fused, limit)?;
    hydrate_results(db, &fused, "keyword")
}

/// Embedding-aware search dispatcher. Accepts [`SearchMode::Embedding`] or
/// [`SearchMode::Hybrid`]; passing [`SearchMode::Keyword`] is a programming
/// bug because keyword search never needs an embedding client. Use
/// [`search_keyword`] instead in that case.
pub fn search_with_embeddings(
    db: &Database,
    client: &EmbeddingClient,
    query: &str,
    limit: usize,
    mode: SearchMode,
) -> Result<Vec<SearchResult>> {
    if mode == SearchMode::Keyword {
        anyhow::bail!(
            "search_with_embeddings cannot serve SearchMode::Keyword; call search_keyword instead"
        );
    }
    if limit == 0 {
        return Ok(Vec::new());
    }
    if !db.has_searchable_embeddings()? {
        return Ok(Vec::new());
    }

    let response = client.embed_batch(&[query.to_string()])?;
    let query_vector = response
        .embeddings
        .first()
        .ok_or_else(|| anyhow!("embedding provider returned no embedding for search query"))?;

    rank_vector(db, query_vector, query, limit, mode, false)
}

pub fn search_local(
    db: &Database,
    query: &str,
    limit: usize,
    mode: SearchMode,
) -> Result<Vec<SearchResult>> {
    use crate::indexer::Embedder;
    if mode == SearchMode::Keyword || limit == 0 {
        return search_keyword(db, query, limit);
    }
    if !db.has_searchable_embeddings()? {
        if mode == SearchMode::Embedding {
            anyhow::bail!("no local embeddings available");
        }
        eprintln!("warning: no local embeddings; keyword search only");
        return search_keyword(db, query, limit);
    }
    let local = crate::local::Ruri::query();
    let vectors = match local.embed(&[query.to_string()]) {
        Ok(v) => v,
        Err(_) if mode == SearchMode::Hybrid => {
            eprintln!("warning: local embedding unavailable; keyword search only");
            return search_keyword(db, query, limit);
        }
        Err(e) => return Err(e),
    };
    rank_vector(db, &vectors[0], query, limit, mode, true)
}

fn rank_vector(
    db: &Database,
    query_vector: &[f32],
    query: &str,
    limit: usize,
    mode: SearchMode,
    local_profile: bool,
) -> Result<Vec<SearchResult>> {
    let candidate_limit = limit.saturating_mul(4).max(limit);
    let semantic = semantic_search(db, query_vector, candidate_limit)?;

    let (fused, match_type) = match mode {
        SearchMode::Embedding => {
            let fused = reciprocal_rank_fusion(&[semantic], 60, candidate_limit);
            (fused, "embedding")
        }
        SearchMode::Hybrid => {
            let fts = if local_profile {
                fts_search(db, query, candidate_limit)?
            } else {
                fts_search_or_warn(db, query, candidate_limit, |msg| {
                    eprintln!("warning: {msg}");
                })
            };
            let mut lists = vec![semantic, fts];
            if local_profile && !lists[1].is_empty() {
                // Keep the strongest all-terms match competitive with the many
                // chunks that occur near the tail of both lists.
                let lexical = reciprocal_rank_fusion(&lists[1..], 60, candidate_limit);
                if let Some(hit) = apply_path_boosts(db, &lexical, 1)?.first() {
                    lists.push(vec![RankedId {
                        id: hit.id,
                        rank: 1,
                    }]);
                }
            }
            let fused = reciprocal_rank_fusion(&lists, 60, candidate_limit);
            (fused, "hybrid")
        }
        SearchMode::Keyword => unreachable!("guarded above"),
    };
    let fused = apply_path_boosts(db, &fused, limit)?;
    hydrate_results(db, &fused, match_type)
}

/// Backward-compatible wrapper that defaults to [`SearchMode::Hybrid`]. Kept
/// so existing callers and tests do not have to thread the mode through.
pub fn search_with_embedding_client(
    db: &Database,
    client: &EmbeddingClient,
    query: &str,
    limit: usize,
) -> Result<Vec<SearchResult>> {
    search_with_embeddings(db, client, query, limit, SearchMode::Hybrid)
}

fn make_snippet(text: &str, max_chars: usize) -> String {
    let snippet = text.split_whitespace().collect::<Vec<_>>().join(" ");
    if snippet.chars().count() <= max_chars {
        return snippet;
    }

    let take = max_chars.saturating_sub(3);
    format!("{}...", snippet.chars().take(take).collect::<String>())
}
