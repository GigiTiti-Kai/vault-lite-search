use std::fs;
use std::path::Path;
use std::sync::OnceLock;

use anyhow::{bail, Context, Result};
use rusqlite::{params, Connection, OptionalExtension, Transaction};
use sqlite_vec::sqlite3_vec_init;

use crate::embeddings::serialize_vector;

static SQLITE_VEC_REGISTRATION: OnceLock<Result<(), String>> = OnceLock::new();

const PRODUCTION_MIGRATIONS: &[(i64, &str)] = &[
    (1, include_str!("../migrations/001_init.sql")),
    (2, include_str!("../migrations/002_trigram_tokenizer.sql")),
];

pub struct Database {
    conn: Connection,
    sqlite_vec_available: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StoredFileState {
    pub mtime: i64,
    pub size: i64,
    pub content_hash: String,
    pub status: String,
}

pub struct StoredChunk<'a> {
    pub chunk_hash: &'a str,
    pub chunk_index: usize,
    pub heading: &'a str,
    pub heading_path: &'a str,
    pub line_start: usize,
    pub line_end: usize,
    pub text: &'a str,
    pub provider: &'a str,
    pub model: &'a str,
    pub vector: &'a [f32],
}

pub struct FailedChunk<'a> {
    pub chunk_hash: &'a str,
    pub heading: &'a str,
}

pub struct FailedChunkRecord<'a> {
    pub metadata: &'a FileFailureMetadata,
    pub provider: &'a str,
    pub model: &'a str,
    pub error_kind: &'a str,
    pub error_message: &'a str,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FileFailureMetadata {
    pub mtime: i64,
    pub size: i64,
    pub content_hash: String,
}

impl Database {
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        register_sqlite_vec()?;

        let path = path.as_ref();
        if let Some(parent) = path
            .parent()
            .filter(|parent| !parent.as_os_str().is_empty())
        {
            fs::create_dir_all(parent).with_context(|| {
                format!("failed to create database directory {}", parent.display())
            })?;
        }

        let conn = Connection::open(path)
            .with_context(|| format!("failed to open database {}", path.display()))?;
        Self::from_connection(conn)
    }

    pub fn open_memory() -> Result<Self> {
        register_sqlite_vec()?;

        let conn = Connection::open_in_memory().context("failed to open in-memory database")?;
        Self::from_connection(conn)
    }

    pub fn conn(&self) -> &Connection {
        &self.conn
    }

    pub fn conn_mut(&mut self) -> &mut Connection {
        &mut self.conn
    }

    pub fn sqlite_vec_available(&self) -> bool {
        self.sqlite_vec_available
    }

    pub fn migrate(&mut self) -> Result<()> {
        apply_migrations(&mut self.conn, PRODUCTION_MIGRATIONS)
    }

    pub fn ensure_vec_table(&self, dimensions: usize) -> Result<()> {
        self.prepare_vec_table(dimensions)?;
        if self.sqlite_vec_available {
            self.set_metadata("embedding_dimensions", &dimensions.to_string())?;
        }
        Ok(())
    }

    fn prepare_vec_table(&self, dimensions: usize) -> Result<()> {
        if !self.sqlite_vec_available {
            return Ok(());
        }
        if dimensions == 0 {
            bail!("embedding dimensions must be greater than zero");
        }

        if let Some(existing_dimensions) = self.get_metadata("embedding_dimensions")? {
            let existing_dimensions = existing_dimensions.parse::<usize>().with_context(|| {
                format!("invalid embedding_dimensions metadata: {existing_dimensions}")
            })?;
            if existing_dimensions != dimensions {
                bail!(
                    "embedding dimension mismatch: existing vec_chunks table uses {existing_dimensions} dimensions, requested {dimensions}"
                );
            }
        }

        self.conn
            .execute_batch(&format!(
                "CREATE VIRTUAL TABLE IF NOT EXISTS vec_chunks USING vec0(
                  chunk_id INTEGER PRIMARY KEY,
                  embedding float[{dimensions}] distance_metric=cosine
                )"
            ))
            .context("failed to create sqlite-vec chunks table")
    }

    pub fn replace_file_chunks(
        &self,
        path: &str,
        mtime: i64,
        size: i64,
        content_hash: &str,
        chunks: &[StoredChunk<'_>],
    ) -> Result<()> {
        self.write_chunks(path, mtime, size, content_hash, chunks, "indexed")
    }

    /// Keep vectors only for unchanged text from this file and this exact provider.
    pub(crate) fn cached_local_chunks(
        &self,
        path: &str,
    ) -> Result<std::collections::HashMap<String, Vec<f32>>> {
        let mut statement=self.conn.prepare(
            "SELECT c.chunk_hash,e.vector_blob FROM files f JOIN chunks c ON c.file_id=f.id
             JOIN embeddings e ON e.chunk_id=c.id WHERE f.path=?1 AND e.provider=?2 AND e.model=?3 AND e.dimensions=?4")?;
        let rows = statement.query_map(
            params![
                path,
                crate::local::PROVIDER,
                crate::local::MODEL,
                crate::local::DIM
            ],
            |r| Ok((r.get::<_, String>(0)?, r.get::<_, Vec<u8>>(1)?)),
        )?;
        let mut vectors = std::collections::HashMap::new();
        for row in rows {
            let (hash, data) = row?;
            let v = crate::embeddings::deserialize_vector(&data)?;
            if v.len() == crate::local::DIM
                && (0.99..=1.01).contains(&v.iter().map(|x| x * x).sum::<f32>())
            {
                vectors.insert(hash, v);
            }
        }
        Ok(vectors)
    }

    /// Commit current text with any verified vectors, never placeholder vectors.
    /// Pending files are retried regardless of their content hash.
    pub(crate) fn replace_keywords(
        &self,
        path: &str,
        mtime: i64,
        size: i64,
        content_hash: &str,
        chunks: &[StoredChunk<'_>],
        held: bool,
    ) -> Result<()> {
        self.write_chunks(
            path,
            mtime,
            size,
            content_hash,
            chunks,
            if held { "keyword_only" } else { "pending" },
        )
    }

    fn write_chunks(
        &self,
        path: &str,
        mtime: i64,
        size: i64,
        content_hash: &str,
        chunks: &[StoredChunk<'_>],
        status: &str,
    ) -> Result<()> {
        let keep = |chunk: &StoredChunk<'_>| {
            status == "indexed" || (status == "pending" && !chunk.vector.is_empty())
        };
        let first = chunks.iter().find(|chunk| keep(chunk));
        if let Some(chunk) = first {
            self.prepare_vec_table(chunk.vector.len())?;
        }
        let embedding_dimensions = first
            .filter(|_| self.sqlite_vec_available)
            .map(|c| c.vector.len());

        let tx = self
            .conn
            .unchecked_transaction()
            .context("failed to start index replacement transaction")?;
        let now = current_timestamp();
        let existing_file_id = file_id(&tx, path)?;

        if let Some(file_id) = existing_file_id {
            delete_fts_rows_for_file(&tx, file_id)?;
            if table_exists(&tx, "vec_chunks")? {
                tx.execute(
                    "DELETE FROM vec_chunks
                     WHERE chunk_id IN (SELECT id FROM chunks WHERE file_id = ?1)",
                    params![file_id],
                )
                .with_context(|| format!("failed to delete vector rows for {path}"))?;
            }
            tx.execute("DELETE FROM chunks WHERE file_id = ?1", params![file_id])
                .with_context(|| format!("failed to delete old chunks for {path}"))?;
        }

        tx.execute(
            "INSERT INTO files (path, mtime, size, content_hash, indexed_at, status, last_error)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, NULL)
             ON CONFLICT(path) DO UPDATE SET
               mtime = excluded.mtime,
               size = excluded.size,
               content_hash = excluded.content_hash,
               indexed_at = excluded.indexed_at,
               status = excluded.status,
               last_error = NULL",
            params![path, mtime, size, content_hash, now, status],
        )
        .with_context(|| format!("failed to upsert file row for {path}"))?;
        let file_id = file_id(&tx, path)?.context("file row missing after upsert")?;

        for chunk in chunks {
            let dimensions = i64::try_from(chunk.vector.len()).context("vector is too large")?;
            tx.execute(
                "INSERT INTO chunks (
                   file_id, chunk_hash, chunk_index, heading, heading_path,
                   line_start, line_end, text, embedded_at
                 )
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9)",
                params![
                    file_id,
                    chunk.chunk_hash,
                    i64::try_from(chunk.chunk_index).context("chunk index is too large")?,
                    chunk.heading,
                    chunk.heading_path,
                    i64::try_from(chunk.line_start).context("line_start is too large")?,
                    i64::try_from(chunk.line_end).context("line_end is too large")?,
                    chunk.text,
                    now,
                ],
            )
            .with_context(|| format!("failed to insert chunk {} for {path}", chunk.chunk_index))?;
            let chunk_id = tx.last_insert_rowid();

            if keep(chunk) {
                let vector_blob = serialize_vector(chunk.vector);
                tx.execute(
                    "INSERT INTO embeddings (chunk_id, provider, model, dimensions, vector_blob)
                 VALUES (?1, ?2, ?3, ?4, ?5)",
                    params![
                        chunk_id,
                        chunk.provider,
                        chunk.model,
                        dimensions,
                        vector_blob
                    ],
                )
                .with_context(|| {
                    format!(
                        "failed to insert embedding for chunk {} in {path}",
                        chunk.chunk_index
                    )
                })?;
            }
            tx.execute(
                "INSERT INTO chunks_fts (rowid, path, heading, heading_path, text)
                 VALUES (?1, ?2, ?3, ?4, ?5)",
                params![
                    chunk_id,
                    path,
                    chunk.heading,
                    chunk.heading_path,
                    chunk.text
                ],
            )
            .with_context(|| {
                format!(
                    "failed to insert FTS row for chunk {} in {path}",
                    chunk.chunk_index
                )
            })?;

            if keep(chunk) && self.sqlite_vec_available {
                tx.execute(
                    "INSERT INTO vec_chunks (chunk_id, embedding) VALUES (?1, ?2)",
                    params![chunk_id, serialize_vector(chunk.vector)],
                )
                .with_context(|| {
                    format!(
                        "failed to insert vector row for chunk {} in {path}",
                        chunk.chunk_index
                    )
                })?;
            }
        }

        tx.execute("DELETE FROM failed_chunks WHERE path = ?1", params![path])
            .with_context(|| format!("failed to clear previous failures for {path}"))?;

        if let Some(dimensions) = embedding_dimensions {
            tx.execute(
                "INSERT INTO metadata (key, value)
                 VALUES ('embedding_dimensions', ?1)
                 ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                params![dimensions.to_string()],
            )
            .context("failed to set embedding dimensions metadata")?;
        }

        tx.commit()
            .with_context(|| format!("failed to commit replacement for {path}"))
    }

    pub fn indexed_file_state(&self, path: &str) -> Result<Option<StoredFileState>> {
        self.conn
            .query_row(
                "SELECT mtime, size, content_hash, status FROM files WHERE path = ?1",
                params![path],
                |row| {
                    Ok(StoredFileState {
                        mtime: row.get(0)?,
                        size: row.get(1)?,
                        content_hash: row.get(2)?,
                        status: row.get(3)?,
                    })
                },
            )
            .optional()
            .with_context(|| format!("failed to fetch indexed file state for {path}"))
    }

    pub fn refresh_indexed_file(
        &self,
        path: &str,
        mtime: i64,
        size: i64,
        content_hash: &str,
    ) -> Result<()> {
        let tx = self
            .conn
            .unchecked_transaction()
            .context("failed to start file refresh transaction")?;
        let now = current_timestamp();
        tx.execute(
            "UPDATE files
             SET mtime = ?2,
                 size = ?3,
                 content_hash = ?4,
                 indexed_at = ?5,
                 last_error = NULL
             WHERE path = ?1",
            params![path, mtime, size, content_hash, now],
        )
        .with_context(|| format!("failed to refresh file row for {path}"))?;
        tx.execute("DELETE FROM failed_chunks WHERE path = ?1", params![path])
            .with_context(|| format!("failed to clear previous failures for {path}"))?;
        tx.commit()
            .with_context(|| format!("failed to commit file refresh for {path}"))
    }

    pub fn indexed_paths_not_in<'a, I>(&self, current_paths: I) -> Result<Vec<String>>
    where
        I: IntoIterator<Item = &'a str>,
    {
        let current_paths = current_paths.into_iter().collect::<Vec<_>>();
        let mut sql = String::from("SELECT path FROM files");
        if !current_paths.is_empty() {
            let placeholders = (1..=current_paths.len())
                .map(|index| format!("?{index}"))
                .collect::<Vec<_>>()
                .join(", ");
            sql.push_str(&format!(" WHERE path NOT IN ({placeholders})"));
        }

        let mut statement = self
            .conn
            .prepare(&sql)
            .context("failed to prepare indexed path lookup")?;
        let rows = statement
            .query_map(
                rusqlite::params_from_iter(current_paths.iter().copied()),
                |row| row.get::<_, String>(0),
            )
            .context("failed to query indexed paths")?;

        rows.collect::<std::result::Result<Vec<_>, _>>()
            .context("failed to collect indexed paths")
    }

    pub fn remove_file(&self, path: &str) -> Result<()> {
        let tx = self
            .conn
            .unchecked_transaction()
            .context("failed to start file removal transaction")?;

        if let Some(file_id) = file_id(&tx, path)? {
            delete_fts_rows_for_file(&tx, file_id)?;
            if table_exists(&tx, "vec_chunks")? {
                tx.execute(
                    "DELETE FROM vec_chunks
                     WHERE chunk_id IN (SELECT id FROM chunks WHERE file_id = ?1)",
                    params![file_id],
                )
                .with_context(|| format!("failed to delete vector rows for {path}"))?;
            }
            tx.execute("DELETE FROM chunks WHERE file_id = ?1", params![file_id])
                .with_context(|| format!("failed to delete chunks for {path}"))?;
            tx.execute("DELETE FROM files WHERE id = ?1", params![file_id])
                .with_context(|| format!("failed to delete file row for {path}"))?;
        }

        tx.execute("DELETE FROM failed_chunks WHERE path = ?1", params![path])
            .with_context(|| format!("failed to delete failed chunks for {path}"))?;

        tx.commit()
            .with_context(|| format!("failed to commit file removal for {path}"))
    }

    pub fn has_searchable_embeddings(&self) -> Result<bool> {
        let embedding_count = self
            .conn
            .query_row("SELECT COUNT(*) FROM embeddings", [], |row| {
                row.get::<_, i64>(0)
            })
            .context("failed to count embeddings")?;
        Ok(embedding_count > 0)
    }

    pub fn record_failed_file(
        &self,
        path: &str,
        metadata: Option<&FileFailureMetadata>,
        provider: &str,
        model: &str,
        error_kind: &str,
        error_message: &str,
    ) -> Result<()> {
        let tx = self
            .conn
            .unchecked_transaction()
            .context("failed to start failed file transaction")?;
        let now = current_timestamp();
        let (mtime, size, content_hash) = metadata
            .map(|metadata| (metadata.mtime, metadata.size, metadata.content_hash.clone()))
            .or_else(|| stored_file_state_in_tx(&tx, path).ok().flatten())
            .unwrap_or((0, 0, String::new()));

        tx.execute(
            "INSERT INTO files (path, mtime, size, content_hash, indexed_at, status, last_error)
             VALUES (?1, ?2, ?3, ?4, ?5, 'failed', ?6)
             ON CONFLICT(path) DO UPDATE SET
               mtime = excluded.mtime,
               size = excluded.size,
               content_hash = excluded.content_hash,
               indexed_at = excluded.indexed_at,
               status = 'failed',
               last_error = excluded.last_error",
            params![
                path,
                mtime,
                size,
                content_hash,
                now,
                format!("{error_kind}: {error_message}")
            ],
        )
        .with_context(|| format!("failed to upsert failed file row for {path}"))?;
        tx.execute("DELETE FROM failed_chunks WHERE path = ?1", params![path])
            .with_context(|| format!("failed to delete previous failures for {path}"))?;
        tx.execute(
            "INSERT INTO failed_chunks (
               path, chunk_hash, heading, provider, model,
               error_kind, error_message, failed_at
             )
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)",
            params![
                path,
                "__file__",
                "__file__",
                provider,
                model,
                error_kind,
                error_message,
                now
            ],
        )
        .with_context(|| format!("failed to record failed file sentinel for {path}"))?;

        tx.commit()
            .with_context(|| format!("failed to commit failed file records for {path}"))
    }

    pub fn record_failed_chunks(
        &self,
        path: &str,
        chunks: &[FailedChunk<'_>],
        record: FailedChunkRecord<'_>,
    ) -> Result<()> {
        let tx = self
            .conn
            .unchecked_transaction()
            .context("failed to start failed chunk transaction")?;
        upsert_failed_file_row(
            &tx,
            path,
            record.metadata.mtime,
            record.metadata.size,
            &record.metadata.content_hash,
            record.error_kind,
            record.error_message,
        )
        .with_context(|| format!("failed to upsert failed file row for {path}"))?;
        tx.execute("DELETE FROM failed_chunks WHERE path = ?1", params![path])
            .with_context(|| format!("failed to delete previous failures for {path}"))?;

        let failed_at = current_timestamp();
        for chunk in chunks {
            tx.execute(
                "INSERT INTO failed_chunks (
                   path, chunk_hash, heading, provider, model,
                   error_kind, error_message, failed_at
                 )
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)",
                params![
                    path,
                    chunk.chunk_hash,
                    chunk.heading,
                    record.provider,
                    record.model,
                    record.error_kind,
                    record.error_message,
                    failed_at
                ],
            )
            .with_context(|| format!("failed to record failed chunk for {path}"))?;
        }

        tx.commit()
            .with_context(|| format!("failed to commit failed chunk records for {path}"))
    }

    pub fn set_metadata(&self, key: &str, value: &str) -> Result<()> {
        self.conn
            .execute(
                "INSERT INTO metadata (key, value)
                 VALUES (?1, ?2)
                 ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                params![key, value],
            )
            .with_context(|| format!("failed to set metadata key {key}"))?;
        Ok(())
    }

    pub fn get_metadata(&self, key: &str) -> Result<Option<String>> {
        self.conn
            .query_row(
                "SELECT value FROM metadata WHERE key = ?1",
                params![key],
                |row| row.get(0),
            )
            .optional()
            .with_context(|| format!("failed to get metadata key {key}"))
    }

    fn from_connection(conn: Connection) -> Result<Self> {
        conn.pragma_update(None, "foreign_keys", true)
            .context("failed to enable SQLite foreign keys")?;
        let sqlite_vec_available = probe_sqlite_vec(&conn);
        Ok(Self {
            conn,
            sqlite_vec_available,
        })
    }
}

fn current_timestamp() -> String {
    chrono::Utc::now().to_rfc3339()
}

fn file_id(tx: &Transaction<'_>, path: &str) -> Result<Option<i64>> {
    tx.query_row(
        "SELECT id FROM files WHERE path = ?1",
        params![path],
        |row| row.get(0),
    )
    .optional()
    .with_context(|| format!("failed to fetch file id for {path}"))
}

fn stored_file_state_in_tx(tx: &Transaction<'_>, path: &str) -> Result<Option<(i64, i64, String)>> {
    tx.query_row(
        "SELECT mtime, size, content_hash FROM files WHERE path = ?1",
        params![path],
        |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)),
    )
    .optional()
    .with_context(|| format!("failed to fetch stored file state for {path}"))
}

fn upsert_failed_file_row(
    tx: &Transaction<'_>,
    path: &str,
    mtime: i64,
    size: i64,
    content_hash: &str,
    error_kind: &str,
    error_message: &str,
) -> Result<()> {
    let now = current_timestamp();
    tx.execute(
        "INSERT INTO files (path, mtime, size, content_hash, indexed_at, status, last_error)
         VALUES (?1, ?2, ?3, ?4, ?5, 'failed', ?6)
         ON CONFLICT(path) DO UPDATE SET
           mtime = excluded.mtime,
           size = excluded.size,
           content_hash = excluded.content_hash,
           indexed_at = excluded.indexed_at,
           status = 'failed',
           last_error = excluded.last_error",
        params![
            path,
            mtime,
            size,
            content_hash,
            now,
            format!("{error_kind}: {error_message}")
        ],
    )?;
    Ok(())
}

fn delete_fts_rows_for_file(tx: &Transaction<'_>, file_id: i64) -> Result<()> {
    tx.execute(
        "INSERT INTO chunks_fts (chunks_fts, rowid, path, heading, heading_path, text)
         SELECT 'delete', chunks.id, files.path, chunks.heading, chunks.heading_path, chunks.text
         FROM chunks
         JOIN files ON files.id = chunks.file_id
         WHERE chunks.file_id = ?1",
        params![file_id],
    )
    .context("failed to delete old FTS rows")?;
    Ok(())
}

fn table_exists(conn: &Connection, table_name: &str) -> Result<bool> {
    let count: i64 = conn
        .query_row(
            "SELECT COUNT(*) FROM sqlite_master WHERE name = ?1",
            params![table_name],
            |row| row.get(0),
        )
        .with_context(|| format!("failed to check table {table_name}"))?;
    Ok(count == 1)
}

pub(crate) fn apply_migrations(conn: &mut Connection, migrations: &[(i64, &str)]) -> Result<()> {
    let current_version: i64 = conn
        .pragma_query_value(None, "user_version", |row| row.get(0))
        .context("failed to read user_version")?;

    for (version, sql) in migrations {
        if current_version >= *version {
            continue;
        }

        let tx = conn
            .transaction()
            .with_context(|| format!("failed to start transaction for migration {version}"))?;
        tx.execute_batch(sql)
            .with_context(|| format!("failed to apply migration {version}"))?;
        tx.execute_batch(&format!("PRAGMA user_version = {version}"))
            .with_context(|| format!("failed to bump user_version to {version} in transaction"))?;
        tx.commit()
            .with_context(|| format!("failed to commit migration {version}"))?;
    }

    Ok(())
}

fn register_sqlite_vec() -> Result<()> {
    let registration = SQLITE_VEC_REGISTRATION.get_or_init(|| {
        // SAFETY: sqlite-vec 0.1.9 exposes `sqlite3_vec_init` as the SQLite extension
        // initializer. The crate's rusqlite integration test registers this exact symbol
        // through `sqlite3_auto_extension`; rusqlite's checked helper expects the same
        // raw auto-extension ABI that SQLite calls when opening a connection.
        let init = unsafe {
            std::mem::transmute::<*const (), rusqlite::auto_extension::RawAutoExtension>(
                sqlite3_vec_init as *const (),
            )
        };

        // SAFETY: `init` is the sqlite-vec extension initializer registered once for
        // future SQLite connections. We do not open connections or mutate SQLite's
        // extension registry from inside an auto-extension callback.
        unsafe { rusqlite::auto_extension::register_auto_extension(init) }
            .map_err(|err| err.to_string())
    });

    if let Err(message) = registration {
        bail!("failed to register sqlite-vec extension: {message}");
    }
    Ok(())
}

fn probe_sqlite_vec(conn: &Connection) -> bool {
    conn.query_row("SELECT vec_version()", [], |row| row.get::<_, String>(0))
        .is_ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn read_user_version(db: &Database) -> i64 {
        db.conn()
            .pragma_query_value(None, "user_version", |row| row.get(0))
            .expect("user_version pragma should be readable")
    }

    #[test]
    fn migrate_on_new_db_sets_user_version_to_latest() {
        let mut db = Database::open_memory().unwrap();
        db.migrate().unwrap();

        assert_eq!(read_user_version(&db), 2);
    }

    #[test]
    fn migrate_preserves_existing_data_on_user_version_zero_db() {
        // Simulate the legacy production state: 001 was applied via the older
        // execute_batch code path that never bumped user_version.
        let mut db = Database::open_memory().unwrap();
        db.conn_mut()
            .execute_batch(include_str!("../migrations/001_init.sql"))
            .unwrap();

        db.conn()
            .execute(
                "INSERT INTO files (path, mtime, size, content_hash, indexed_at, status, last_error)
                 VALUES ('legacy.md', 1, 100, 'hash', '2024-01-01T00:00:00Z', 'indexed', NULL)",
                [],
            )
            .unwrap();
        let file_id = db.conn().last_insert_rowid();
        db.conn()
            .execute(
                "INSERT INTO chunks (file_id, chunk_hash, chunk_index, heading, heading_path,
                                     line_start, line_end, text, embedded_at)
                 VALUES (?1, 'chunkhash', 0, 'h', 'h', 1, 2, 'body', '2024-01-01T00:00:00Z')",
                rusqlite::params![file_id],
            )
            .unwrap();

        assert_eq!(
            read_user_version(&db),
            0,
            "precondition: legacy DB has user_version=0"
        );

        db.migrate().unwrap();

        assert_eq!(read_user_version(&db), 2);
        let files_count: i64 = db
            .conn()
            .query_row("SELECT COUNT(*) FROM files", [], |row| row.get(0))
            .unwrap();
        let chunks_count: i64 = db
            .conn()
            .query_row("SELECT COUNT(*) FROM chunks", [], |row| row.get(0))
            .unwrap();
        assert_eq!(
            files_count, 1,
            "files row must survive re-applied migration"
        );
        assert_eq!(
            chunks_count, 1,
            "chunks row must survive re-applied migration"
        );
        let fts_count: i64 = db
            .conn()
            .query_row("SELECT COUNT(*) FROM chunks_fts", [], |row| row.get(0))
            .unwrap();
        assert_eq!(
            fts_count, 1,
            "chunks_fts must be repopulated after trigram rebuild"
        );
    }

    #[test]
    fn migrate_is_idempotent_when_called_twice() {
        let mut db = Database::open_memory().unwrap();
        db.migrate().unwrap();
        db.migrate().unwrap();

        assert_eq!(read_user_version(&db), 2);
    }

    #[test]
    fn apply_migrations_rolls_back_on_failure_and_keeps_user_version() {
        let mut db = Database::open_memory().unwrap();
        db.migrate().unwrap();

        let bad_migrations: &[(i64, &str)] = &[(
            3,
            "INSERT INTO metadata (key, value) VALUES ('atomicity_check', 'inserted');\n\
             THIS IS NOT VALID SQL;",
        )];
        let result = apply_migrations(db.conn_mut(), bad_migrations);
        assert!(result.is_err(), "expected migration 3 to fail");

        assert_eq!(
            read_user_version(&db),
            2,
            "user_version must not advance on failed migration"
        );

        let marker: Option<String> = db
            .conn()
            .query_row(
                "SELECT value FROM metadata WHERE key = 'atomicity_check'",
                [],
                |row| row.get(0),
            )
            .ok();
        assert_eq!(marker, None, "failed migration must roll back its writes");
    }
}
