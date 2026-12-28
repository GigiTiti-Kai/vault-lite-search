use std::fs::{self, File, OpenOptions};
use std::io;
use std::path::{Path, PathBuf};
use std::process;

use anyhow::{anyhow, Context, Result};
use chrono::{DateTime, Local, TimeZone};
use clap::{Parser, Subcommand};
use vault_lite_search::config::Config;
use vault_lite_search::db::Database;
use vault_lite_search::embeddings::EmbeddingClient;
use vault_lite_search::indexer::{index_vault_with_embedder_factory, IndexSummary};
use vault_lite_search::local::{check_profile, Ruri};
use vault_lite_search::output::{print_json_results, print_text_results};
use vault_lite_search::read::{parse_line_range, read_vault_file};
use vault_lite_search::search::{search_keyword, search_local, search_with_embeddings, SearchMode};

mod errors;

#[derive(Parser, Debug)]
#[command(name = "vault-lite")]
#[command(about = "Lightweight Obsidian vault search CLI", long_about = None)]
struct Cli {
    /// Config file to use instead of ~/.config/vault-lite/config.toml.
    /// Lets one binary serve several corpora, each with its own db_path.
    #[arg(long, global = true, value_name = "PATH")]
    config: Option<PathBuf>,
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand, Debug)]
enum Commands {
    /// Manually index changed Markdown files
    Index {
        /// Wait for pending local vectors outside the short session-close path
        #[arg(long)]
        finish_local: bool,
    },
    /// Search the indexed vault
    Search {
        query: String,
        #[arg(long)]
        json: bool,
        #[arg(long, default_value_t = 8)]
        limit: usize,
        /// Search backend: hybrid (default), embedding, or keyword. `keyword`
        /// runs FTS5 only and does not require an OpenAI API key.
        #[arg(long, value_enum, default_value = "hybrid")]
        mode: SearchMode,
    },
    /// Safely read a vault-relative Markdown file
    Read {
        path: String,
        #[arg(long)]
        lines: Option<String>,
    },
    /// Show database and provider status
    Status,
    /// Back up and rebuild the full index
    Rebuild,
}

fn open_index(config: &Config, path: &Path) -> Result<Database> {
    let mut db = Database::open(path)?;
    vault_lite_search::local::preflight(&db, config, false)?;
    db.migrate()?;
    check_profile(&db, config)?;
    Ok(db)
}

fn pending_count(db: &Database) -> Result<i64> {
    Ok(db.conn().query_row(
        "SELECT count(*) FROM files WHERE status='pending'",
        [],
        |r| r.get(0),
    )?)
}

fn index(config: &Config, db: &Database, finish: bool) -> Result<IndexSummary> {
    if config.local() {
        let summary = index_vault_with_embedder_factory(config, db, || {
            Ok(if finish {
                Ruri::backfill()
            } else {
                Ruri::documents()
            })
        })?;
        anyhow::ensure!(
            summary.files_failed == 0,
            "{} file(s) failed indexing",
            summary.files_failed
        );
        let pending = pending_count(db)?;
        anyhow::ensure!(
            !finish || pending == 0,
            "{pending} files still lack local embeddings"
        );
        if pending > 0 {
            eprintln!("warning: {pending} files pending local vectors; keyword data is available");
        }
        Ok(summary)
    } else {
        index_vault_with_embedder_factory(config, db, || {
            let api_key = Config::resolve_api_key()?;
            EmbeddingClient::new(&config.embedding_base_url, api_key, &config.embedding_model)
        })
    }
}

fn main() -> Result<()> {
    let Cli {
        config: config_path,
        command,
    } = Cli::parse();
    let load_config = || match &config_path {
        Some(path) => Config::load_from_path(path),
        None => Config::load(),
    };
    match command {
        Commands::Index { finish_local } => {
            let config = load_config()?;
            anyhow::ensure!(
                !finish_local || config.local(),
                "--finish-local requires the local provider"
            );
            let db = open_index(&config, &config.db_path)?;
            let summary = index(&config, &db, finish_local)?;
            println!(
                "indexed files={} chunks={} failed_files={}",
                summary.files_indexed, summary.chunks_indexed, summary.files_failed
            );
        }
        Commands::Search {
            query,
            json,
            limit,
            mode,
        } => {
            let config = load_config()?;
            let db = open_index(&config, &config.db_path)?;
            let results = if limit == 0 {
                Vec::new()
            } else if config.local() {
                search_local(&db, &query, limit, mode)?
            } else {
                match mode {
                    // Keyword mode skips API key resolution and the
                    // EmbeddingClient entirely so it can run on a pristine
                    // environment with no OpenAI credentials at all.
                    SearchMode::Keyword => search_keyword(&db, &query, limit)?,
                    SearchMode::Embedding | SearchMode::Hybrid => {
                        if !db.has_searchable_embeddings()? {
                            Vec::new()
                        } else {
                            let api_key = Config::resolve_api_key()?;
                            let embedder = EmbeddingClient::new(
                                &config.embedding_base_url,
                                api_key,
                                &config.embedding_model,
                            )?;
                            search_with_embeddings(&db, &embedder, &query, limit, mode)?
                        }
                    }
                }
            };
            if json {
                print_json_results(&results)?;
            } else {
                print_text_results(&results);
            }
        }
        Commands::Read { path, lines } => {
            let config = load_config()?;
            let lines = lines.as_deref().map(parse_line_range).transpose()?;
            let content = read_vault_file(&config.vault_path, &path, lines)?;
            print!("{content}");
        }
        Commands::Status => {
            let config = load_config()?;
            let db = open_index(&config, &config.db_path)?;
            let vector_backend = if db.sqlite_vec_available() {
                "sqlite-vec"
            } else {
                "cosine-scan fallback"
            };

            println!("vault path: {}", config.vault_path.display());
            println!("db path: {}", config.db_path.display());
            println!("provider: {}", config.provider());
            if config.local() {
                println!("pending files: {}", pending_count(&db)?);
                let held: i64 = db.conn().query_row(
                    "SELECT count(*) FROM files WHERE status='keyword_only'",
                    [],
                    |r| r.get(0),
                )?;
                println!("keyword-only files: {held}");
                println!("embedded chunks: {}", table_count(&db, "embeddings")?);
            }
            println!("model: {}", config.embedding_model);
            println!("file count: {}", table_count(&db, "files")?);
            println!("chunk count: {}", table_count(&db, "chunks")?);
            println!("failed chunk count: {}", table_count(&db, "failed_chunks")?);
            println!("vector backend: {vector_backend}");
        }
        Commands::Rebuild => {
            let config = load_config()?;
            if config.db_path.exists() {
                let live = Database::open(&config.db_path)?;
                vault_lite_search::local::preflight(&live, &config, true)?;
            }
            let rebuild =
                rebuild_database(&config.db_path, Local::now(), process::id(), |db_path| {
                    let db = open_index(&config, db_path)?;
                    let result = index(&config, &db, true)?;
                    anyhow::ensure!(result.files_failed == 0, "incomplete replacement");
                    Ok(result)
                })?;
            if let Some(backup_path) = rebuild.backup_path {
                println!("backed up db to {}", backup_path.display());
            }
            println!(
                "rebuilt files={} chunks={} failed_files={}",
                rebuild.value.files_indexed,
                rebuild.value.chunks_indexed,
                rebuild.value.files_failed
            );
        }
    }
    Ok(())
}

#[derive(Debug)]
struct RebuildResult<T> {
    value: T,
    backup_path: Option<PathBuf>,
}

fn rebuild_database<Tz, F, T>(
    db_path: &Path,
    timestamp: DateTime<Tz>,
    pid: u32,
    build_replacement: F,
) -> Result<RebuildResult<T>>
where
    F: FnOnce(&Path) -> Result<T>,
    Tz: TimeZone,
    Tz::Offset: std::fmt::Display,
{
    let temp_db_path = create_temp_db_path(db_path, &timestamp, pid)?;
    let build_result = build_replacement(&temp_db_path);
    let value = match build_result {
        Ok(value) => value,
        Err(error) => {
            cleanup_temp_db(&temp_db_path);
            return Err(error);
        }
    };

    let backup_path = promote_rebuilt_db(db_path, &temp_db_path, &timestamp, pid)?;

    Ok(RebuildResult { value, backup_path })
}

fn create_temp_db_path<Tz>(db_path: &Path, timestamp: &DateTime<Tz>, pid: u32) -> Result<PathBuf>
where
    Tz: TimeZone,
    Tz::Offset: std::fmt::Display,
{
    for attempt in 0u32.. {
        let temp_path = rebuild_temp_path(db_path, timestamp, pid, attempt);
        match OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&temp_path)
        {
            Ok(_) => return Ok(temp_path),
            Err(error) if error.kind() == io::ErrorKind::AlreadyExists => continue,
            Err(error) => {
                return Err(error).with_context(|| {
                    format!(
                        "failed to reserve temporary rebuild db {}",
                        temp_path.display()
                    )
                });
            }
        }
    }
    unreachable!("u32 backup attempts exhausted");
}

fn copy_live_db_to_backup<Tz>(
    db_path: &Path,
    timestamp: &DateTime<Tz>,
    pid: u32,
) -> Result<Option<PathBuf>>
where
    Tz: TimeZone,
    Tz::Offset: std::fmt::Display,
{
    if !db_path.exists() {
        return Ok(None);
    }

    let mut live_db = File::open(db_path)
        .with_context(|| format!("failed to open live db {} for backup", db_path.display()))?;

    for attempt in 0u32.. {
        let backup_path = backup_path_for_attempt(db_path, timestamp, pid, attempt);
        match OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&backup_path)
        {
            Ok(mut backup_file) => {
                if let Err(error) =
                    io::copy(&mut live_db, &mut backup_file).and_then(|_| backup_file.sync_all())
                {
                    cleanup_backup_file(&backup_path);
                    return Err(error).with_context(|| {
                        format!("failed to copy live db to {}", backup_path.display())
                    });
                }
                return Ok(Some(backup_path));
            }
            Err(error) if error.kind() == io::ErrorKind::AlreadyExists => continue,
            Err(error) => {
                return Err(error).with_context(|| {
                    format!("failed to reserve backup path {}", backup_path.display())
                });
            }
        }
    }
    unreachable!("u32 backup attempts exhausted");
}

fn promote_rebuilt_db<Tz>(
    live_db_path: &Path,
    temp_db_path: &Path,
    timestamp: &DateTime<Tz>,
    pid: u32,
) -> Result<Option<PathBuf>>
where
    Tz: TimeZone,
    Tz::Offset: std::fmt::Display,
{
    let backup_path = copy_live_db_to_backup(live_db_path, timestamp, pid)?;
    promote_rebuilt_db_with_fs_ops(live_db_path, temp_db_path, backup_path.as_deref())?;
    Ok(backup_path)
}

fn promote_rebuilt_db_with_fs_ops(
    live_db_path: &Path,
    temp_db_path: &Path,
    backup_path: Option<&Path>,
) -> Result<()> {
    if cfg!(unix) || backup_path.is_none() {
        fs::rename(temp_db_path, live_db_path).with_context(|| {
            format!(
                "failed to promote rebuilt db {} into place at {}",
                temp_db_path.display(),
                live_db_path.display()
            )
        })?;
        return Ok(());
    }

    promote_rebuilt_db_non_atomic_with_ops(
        live_db_path,
        temp_db_path,
        backup_path.expect("backup path required for non-atomic replacement"),
        |path| fs::remove_file(path),
        |from, to| fs::rename(from, to),
        |from, to| {
            fs::copy(from, to)?;
            Ok(())
        },
    )
}

fn promote_rebuilt_db_non_atomic_with_ops<FRemove, FRename, FCopy>(
    live_db_path: &Path,
    temp_db_path: &Path,
    backup_path: &Path,
    mut remove_file_fn: FRemove,
    mut rename_fn: FRename,
    mut copy_fn: FCopy,
) -> Result<()>
where
    FRemove: FnMut(&Path) -> io::Result<()>,
    FRename: FnMut(&Path, &Path) -> io::Result<()>,
    FCopy: FnMut(&Path, &Path) -> io::Result<()>,
{
    remove_file_fn(live_db_path).with_context(|| {
        format!(
            "failed to remove live db {} before promotion",
            live_db_path.display()
        )
    })?;

    if let Err(error) = rename_fn(temp_db_path, live_db_path) {
        match copy_fn(backup_path, live_db_path) {
            Ok(_) => {
                return Err(error).with_context(|| {
                    format!(
                        "failed to promote rebuilt db {} into place",
                        temp_db_path.display()
                    )
                });
            }
            Err(restore_error) => {
                return Err(anyhow!(
                    "failed to promote rebuilt db {} into place at {}: {}; failed to restore original db from {}: {}",
                    temp_db_path.display(),
                    live_db_path.display(),
                    error,
                    backup_path.display(),
                    restore_error,
                ));
            }
        }
    }

    Ok(())
}

fn backup_path_for_attempt<Tz>(
    db_path: &Path,
    timestamp: &DateTime<Tz>,
    pid: u32,
    attempt: u32,
) -> PathBuf
where
    Tz: TimeZone,
    Tz::Offset: std::fmt::Display,
{
    let timestamp = timestamp.format("%Y%m%d%H%M%S%.6f");
    let file_name = db_path
        .file_name()
        .map(|file_name| file_name.to_string_lossy())
        .unwrap_or_else(|| "index.sqlite".into());
    let suffix = if attempt == 0 {
        String::new()
    } else {
        format!("-{attempt}")
    };
    db_path.with_file_name(format!("{file_name}.backup-{timestamp}-pid{pid}{suffix}"))
}

fn rebuild_temp_path<Tz>(
    db_path: &Path,
    timestamp: &DateTime<Tz>,
    pid: u32,
    attempt: u32,
) -> PathBuf
where
    Tz: TimeZone,
    Tz::Offset: std::fmt::Display,
{
    let timestamp = timestamp.format("%Y%m%d%H%M%S%.6f");
    let file_name = db_path
        .file_name()
        .map(|file_name| file_name.to_string_lossy())
        .unwrap_or_else(|| "index.sqlite".into());
    db_path.with_file_name(format!(
        "{file_name}.rebuild-{timestamp}-pid{pid}-{attempt}.tmp"
    ))
}

fn cleanup_temp_db(temp_db_path: &Path) {
    if let Err(error) = fs::remove_file(temp_db_path) {
        if error.kind() != io::ErrorKind::NotFound {
            eprintln!(
                "warning: failed to remove temporary rebuild db {}: {error}",
                temp_db_path.display()
            );
        }
    }
}

fn cleanup_backup_file(backup_path: &Path) {
    if let Err(error) = fs::remove_file(backup_path) {
        if error.kind() != io::ErrorKind::NotFound {
            eprintln!(
                "warning: failed to remove incomplete backup db {}: {error}",
                backup_path.display()
            );
        }
    }
}

fn table_count(db: &Database, table_name: &str) -> Result<i64> {
    db.conn()
        .query_row(&format!("SELECT COUNT(*) FROM {table_name}"), [], |row| {
            row.get(0)
        })
        .map_err(Into::into)
}

#[cfg(test)]
mod tests {
    use anyhow::Result;
    use chrono::{TimeZone, Timelike, Utc};
    use std::fs;
    use std::io;
    use tempfile::TempDir;

    #[test]
    fn missing_db_does_not_create_backup() {
        let tmp = TempDir::new().unwrap();
        let db_path = tmp.path().join("index.sqlite");
        let timestamp = Utc.with_ymd_and_hms(2026, 4, 24, 9, 8, 7).unwrap();

        let backup_path = super::copy_live_db_to_backup(&db_path, &timestamp, 4242).unwrap();

        assert_eq!(backup_path, None);
        assert!(!db_path.exists());
        assert_eq!(fs::read_dir(tmp.path()).unwrap().count(), 0);
    }

    #[test]
    fn backup_name_collision_uses_unique_suffix_without_overwriting_existing_backup() {
        let tmp = TempDir::new().unwrap();
        let db_path = tmp.path().join("index.sqlite");
        fs::write(&db_path, b"live database").unwrap();
        let timestamp = Utc
            .with_ymd_and_hms(2026, 4, 24, 9, 8, 7)
            .unwrap()
            .with_nanosecond(123_456_000)
            .unwrap();
        let existing_backup = tmp
            .path()
            .join("index.sqlite.backup-20260424090807.123456-pid4242");
        fs::write(&existing_backup, b"existing backup").unwrap();

        let backup_path = super::copy_live_db_to_backup(&db_path, &timestamp, 4242).unwrap();

        assert_eq!(
            backup_path,
            Some(
                tmp.path()
                    .join("index.sqlite.backup-20260424090807.123456-pid4242-1")
            )
        );
        assert_eq!(fs::read(&existing_backup).unwrap(), b"existing backup");
        assert_eq!(
            fs::read(backup_path.as_ref().unwrap()).unwrap(),
            b"live database"
        );
        assert!(db_path.exists());
    }

    #[test]
    fn failed_rebuild_before_promotion_leaves_live_db_untouched() {
        let tmp = TempDir::new().unwrap();
        let db_path = tmp.path().join("index.sqlite");
        fs::write(&db_path, b"live database").unwrap();
        let timestamp = Utc.with_ymd_and_hms(2026, 4, 24, 9, 8, 7).unwrap();

        let error = super::rebuild_database(&db_path, timestamp, 4242, |temp_path| -> Result<()> {
            fs::write(temp_path, b"incomplete rebuild")?;
            anyhow::bail!("simulated rebuild failure")
        })
        .unwrap_err();

        assert!(error.to_string().contains("simulated rebuild failure"));
        assert_eq!(fs::read(&db_path).unwrap(), b"live database");
        assert_eq!(fs::read_dir(tmp.path()).unwrap().count(), 1);
    }

    #[test]
    fn non_atomic_promotion_failure_restores_original_db_from_backup_copy() {
        let tmp = TempDir::new().unwrap();
        let db_path = tmp.path().join("index.sqlite");
        let temp_path = tmp.path().join("index.sqlite.rebuild");
        let backup_path = tmp.path().join("index.sqlite.backup");
        fs::write(&db_path, b"live database").unwrap();
        fs::write(&temp_path, b"rebuilt database").unwrap();
        fs::write(&backup_path, b"live database").unwrap();

        let mut rename_calls = 0;
        let error = super::promote_rebuilt_db_non_atomic_with_ops(
            &db_path,
            &temp_path,
            &backup_path,
            |_| Ok(()),
            |from, to| {
                rename_calls += 1;
                if rename_calls == 1 {
                    return Err(io::Error::other(format!(
                        "simulated rename failure from {} to {}",
                        from.display(),
                        to.display()
                    )));
                }
                fs::rename(from, to)
            },
            |from, to| {
                fs::copy(from, to)?;
                Ok(())
            },
        )
        .unwrap_err();

        assert!(error.to_string().contains("failed to promote rebuilt db"));
        assert_eq!(fs::read(&db_path).unwrap(), b"live database");
        assert_eq!(fs::read(&temp_path).unwrap(), b"rebuilt database");
        assert_eq!(fs::read(&backup_path).unwrap(), b"live database");
    }
}
