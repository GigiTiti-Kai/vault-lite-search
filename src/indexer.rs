use std::fs;
use std::path::Path;
use std::time::UNIX_EPOCH;

use anyhow::{bail, Context, Result};
use sha2::{Digest, Sha256};

use crate::chunker::{chunk_markdown, Chunk};
use crate::config::Config;
use crate::db::{Database, FailedChunk, FailedChunkRecord, FileFailureMetadata, StoredChunk};
use crate::embeddings::EmbeddingClient;
use crate::scanner::scan_markdown_files;

const MAX_CHUNK_CHARS: usize = 4_000;

pub trait Embedder {
    fn embed(&self, texts: &[String]) -> Result<Vec<Vec<f32>>>;
}

impl Embedder for EmbeddingClient {
    fn embed(&self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
        Ok(self.embed_batch(texts)?.embeddings)
    }
}

#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct IndexSummary {
    pub files_indexed: usize,
    pub chunks_indexed: usize,
    pub files_failed: usize,
}

pub fn index_vault_with_embedder(
    config: &Config,
    db: &Database,
    embedder: &dyn Embedder,
) -> Result<IndexSummary> {
    struct EmbedderRef<'a> {
        inner: &'a dyn Embedder,
    }

    impl Embedder for EmbedderRef<'_> {
        fn embed(&self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
            self.inner.embed(texts)
        }
    }

    index_vault_with_embedder_factory(config, db, || Ok(EmbedderRef { inner: embedder }))
}

pub fn index_vault_with_embedder_factory<T, F>(
    config: &Config,
    db: &Database,
    mut embedder_factory: F,
) -> Result<IndexSummary>
where
    T: Embedder,
    F: FnMut() -> Result<T>,
{
    let mut unavailable = false;
    let batch_size = if config.local() {
        config.embedding_batch_size.clamp(1, 64)
    } else {
        config.embedding_batch_size.max(1)
    };
    let files = scan_markdown_files(&config.vault_path, &config.ignore)?;
    let mut summary = IndexSummary::default();
    let mut embedder = None;
    let current_paths = files
        .iter()
        .map(|file| normalize_slashes(&file.relative_path))
        .collect::<Vec<_>>();

    for stale_path in db.indexed_paths_not_in(current_paths.iter().map(String::as_str))? {
        db.remove_file(&stale_path)?;
    }

    for (file, relative_path) in files.into_iter().zip(current_paths) {
        let indexed_file = match prepare_file(&file.absolute_path) {
            Ok(indexed_file) => indexed_file,
            Err(error) => {
                summary.files_failed += 1;
                db.record_failed_file(
                    &relative_path,
                    read_failure_metadata(&file.absolute_path).as_ref(),
                    config.provider(),
                    &config.embedding_model,
                    "read",
                    &error.to_string(),
                )?;
                continue;
            }
        };

        let held = !config.keyword_only_path_sha256.is_empty()
            && config
                .keyword_only_path_sha256
                .contains(&sha256_hex(relative_path.as_bytes()));
        if file_is_unchanged(db, &relative_path, &indexed_file, held)? {
            continue;
        }

        if held {
            let keywords = build_stored_chunks(&indexed_file, None, config);
            db.replace_keywords(
                &relative_path,
                indexed_file.mtime,
                indexed_file.size,
                &indexed_file.content_hash,
                &keywords,
                true,
            )?;
            continue;
        }

        let result = if config.local() && !indexed_file.chunks.is_empty() {
            let cache = db.cached_local_chunks(&relative_path)?;
            let mut vectors: Vec<Vec<f32>> = indexed_file
                .chunk_hashes
                .iter()
                .map(|hash| cache.get(hash).cloned().unwrap_or_default())
                .collect();
            let save_partial = |saved: &[Vec<f32>]| {
                let stored = build_stored_chunks(&indexed_file, Some(saved), config);
                db.replace_keywords(
                    &relative_path,
                    indexed_file.mtime,
                    indexed_file.size,
                    &indexed_file.content_hash,
                    &stored,
                    false,
                )
            };
            if !db.indexed_file_state(&relative_path)?.is_some_and(|f| {
                f.status == "pending" && f.content_hash == indexed_file.content_hash
            }) {
                save_partial(&vectors)?;
            }
            if unavailable {
                continue;
            }
            let before = vectors.iter().filter(|v| v.is_empty()).count();
            if complete_local_chunks(&indexed_file.chunks, &mut vectors, batch_size, |batch| {
                embed_chunks_lazy(&mut embedder, &mut embedder_factory, batch, batch_size)
            })
            .is_err()
            {
                // A long file can outlast the caller budget. Checkpoint the completed
                // batches so the next index starts at the missing chunks.
                if vectors.iter().filter(|v| v.is_empty()).count() < before {
                    save_partial(&vectors)?;
                }
                eprintln!("warning: local embedding unavailable; keywords saved, retry pending files on next index");
                unavailable = true;
                continue;
            }
            Ok(vectors)
        } else {
            embed_chunks_lazy(
                &mut embedder,
                &mut embedder_factory,
                &indexed_file.chunks,
                batch_size,
            )
        };
        let embeddings = match result {
            Ok(vectors) => vectors,
            Err(error) => {
                summary.files_failed += 1;
                record_file_failure(
                    db,
                    &relative_path,
                    &indexed_file,
                    config,
                    "embedding",
                    &error,
                )?;
                continue;
            }
        };

        if let Err(error) = validate_embeddings(&embeddings, indexed_file.chunks.len()) {
            summary.files_failed += 1;
            record_file_failure(
                db,
                &relative_path,
                &indexed_file,
                config,
                "validation",
                &error,
            )?;
            continue;
        }

        let stored_chunks = build_stored_chunks(&indexed_file, Some(&embeddings), config);
        if let Err(error) = db.replace_file_chunks(
            &relative_path,
            indexed_file.mtime,
            indexed_file.size,
            &indexed_file.content_hash,
            &stored_chunks,
        ) {
            summary.files_failed += 1;
            record_file_failure(
                db,
                &relative_path,
                &indexed_file,
                config,
                "db_replace",
                &error,
            )?;
            continue;
        }
        summary.files_indexed += 1;
        summary.chunks_indexed += indexed_file.chunks.len();
    }

    Ok(summary)
}

struct IndexedFile {
    mtime: i64,
    size: i64,
    content_hash: String,
    chunks: Vec<Chunk>,
    chunk_hashes: Vec<String>,
}

fn prepare_file(path: &Path) -> Result<IndexedFile> {
    let content =
        fs::read_to_string(path).with_context(|| format!("failed to read {}", path.display()))?;
    let metadata =
        fs::metadata(path).with_context(|| format!("failed to stat {}", path.display()))?;
    let mtime = metadata
        .modified()
        .context("failed to read file modification time")?
        .duration_since(UNIX_EPOCH)
        .context("file modification time is before Unix epoch")?
        .as_secs();
    let chunks = chunk_markdown(&content, MAX_CHUNK_CHARS)
        .into_iter()
        .filter(|chunk| !chunk.text.trim().is_empty())
        .collect::<Vec<_>>();
    let chunk_hashes = chunks
        .iter()
        .map(|chunk| sha256_hex(chunk.text.as_bytes()))
        .collect();

    Ok(IndexedFile {
        mtime: i64::try_from(mtime).context("file modification time is too large")?,
        size: i64::try_from(metadata.len()).context("file size is too large")?,
        content_hash: sha256_hex(content.as_bytes()),
        chunks,
        chunk_hashes,
    })
}

fn complete_local_chunks(
    chunks: &[Chunk],
    vectors: &mut [Vec<f32>],
    batch_size: usize,
    mut embed: impl FnMut(&[Chunk]) -> Result<Vec<Vec<f32>>>,
) -> Result<()> {
    let mut i = 0;
    while i < chunks.len() {
        if !vectors[i].is_empty() {
            i += 1;
            continue;
        }
        let mut n = 1;
        let mut chars = chunks[i].text.chars().count();
        while n < batch_size && i + n < chunks.len() && vectors[i + n].is_empty() {
            chars += chunks[i + n].text.chars().count();
            if chars > MAX_CHUNK_CHARS {
                break;
            }
            n += 1;
        }
        let batch = embed(&chunks[i..i + n])?;
        validate_embeddings(&batch, n)?;
        for (slot, v) in vectors[i..i + n].iter_mut().zip(batch) {
            *slot = v;
        }
        i += n;
    }
    Ok(())
}

fn embed_chunks(
    embedder: &dyn Embedder,
    chunks: &[Chunk],
    batch_size: usize,
) -> Result<Vec<Vec<f32>>> {
    let mut embeddings = Vec::with_capacity(chunks.len());

    for batch in chunks.chunks(batch_size) {
        let texts = batch
            .iter()
            .map(|chunk| chunk.text.clone())
            .collect::<Vec<_>>();
        embeddings.extend(embedder.embed(&texts)?);
    }

    Ok(embeddings)
}

fn embed_chunks_lazy<T, F>(
    embedder: &mut Option<T>,
    embedder_factory: &mut F,
    chunks: &[Chunk],
    batch_size: usize,
) -> Result<Vec<Vec<f32>>>
where
    T: Embedder,
    F: FnMut() -> Result<T>,
{
    if chunks.is_empty() {
        return Ok(Vec::new());
    }

    if embedder.is_none() {
        *embedder = Some(embedder_factory()?);
    }

    let embedder = embedder
        .as_ref()
        .expect("embedder should be initialized before embedding chunks");
    embed_chunks(embedder, chunks, batch_size)
}

fn validate_embeddings(embeddings: &[Vec<f32>], chunk_count: usize) -> Result<()> {
    if embeddings.len() != chunk_count {
        bail!(
            "expected {chunk_count} embeddings for chunks, got {}",
            embeddings.len()
        );
    }

    let Some(first) = embeddings.first() else {
        return Ok(());
    };
    let dimensions = first.len();
    if dimensions == 0 {
        bail!("embedding dimensions must be greater than zero");
    }

    for (index, embedding) in embeddings.iter().enumerate() {
        if embedding.len() != dimensions {
            bail!(
                "embedding dimension mismatch at chunk {index}: expected {dimensions}, got {}",
                embedding.len()
            );
        }
    }

    Ok(())
}

fn build_stored_chunks<'a>(
    indexed_file: &'a IndexedFile,
    embeddings: Option<&'a [Vec<f32>]>,
    config: &'a Config,
) -> Vec<StoredChunk<'a>> {
    indexed_file
        .chunks
        .iter()
        .zip(&indexed_file.chunk_hashes)
        .enumerate()
        .map(|(i, (chunk, chunk_hash))| StoredChunk {
            chunk_hash,
            chunk_index: chunk.chunk_index,
            heading: &chunk.heading,
            heading_path: &chunk.heading_path,
            line_start: chunk.line_start,
            line_end: chunk.line_end,
            text: &chunk.text,
            provider: config.provider(),
            model: &config.embedding_model,
            vector: embeddings.map_or(&[], |values| values[i].as_slice()),
        })
        .collect()
}

fn record_file_failure(
    db: &Database,
    path: &str,
    indexed_file: &IndexedFile,
    config: &Config,
    error_kind: &str,
    error: &anyhow::Error,
) -> Result<()> {
    let failed_chunks = indexed_file
        .chunks
        .iter()
        .zip(&indexed_file.chunk_hashes)
        .map(|(chunk, chunk_hash)| FailedChunk {
            chunk_hash,
            heading: &chunk.heading,
        })
        .collect::<Vec<_>>();
    let metadata = FileFailureMetadata {
        mtime: indexed_file.mtime,
        size: indexed_file.size,
        content_hash: indexed_file.content_hash.clone(),
    };
    let error_message = error.to_string();

    db.record_failed_chunks(
        path,
        &failed_chunks,
        FailedChunkRecord {
            metadata: &metadata,
            provider: config.provider(),
            model: &config.embedding_model,
            error_kind,
            error_message: &error_message,
        },
    )
}

fn file_is_unchanged(
    db: &Database,
    path: &str,
    indexed_file: &IndexedFile,
    held: bool,
) -> Result<bool> {
    let Some(stored_state) = db.indexed_file_state(path)? else {
        return Ok(false);
    };

    if stored_state.status != if held { "keyword_only" } else { "indexed" } {
        return Ok(false);
    }

    if stored_state.content_hash != indexed_file.content_hash {
        return Ok(false);
    }

    if stored_state.mtime != indexed_file.mtime || stored_state.size != indexed_file.size {
        db.refresh_indexed_file(
            path,
            indexed_file.mtime,
            indexed_file.size,
            &indexed_file.content_hash,
        )?;
    }

    Ok(true)
}

fn sha256_hex(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

fn normalize_slashes(path: &Path) -> String {
    path.components()
        .map(|component| component.as_os_str().to_string_lossy())
        .collect::<Vec<_>>()
        .join("/")
}

fn read_failure_metadata(path: &Path) -> Option<FileFailureMetadata> {
    let metadata = fs::metadata(path).ok()?;
    let mtime = metadata
        .modified()
        .ok()?
        .duration_since(UNIX_EPOCH)
        .ok()?
        .as_secs();

    Some(FileFailureMetadata {
        mtime: i64::try_from(mtime).ok()?,
        size: i64::try_from(metadata.len()).ok()?,
        content_hash: String::new(),
    })
}
