//! An offline, per-command worker. Only the sibling executable is trusted,
//! never a command or interpreter selected by a TOML file.
use std::cell::RefCell;
use std::io::{Read, Write};
use std::os::fd::OwnedFd;
use std::os::unix::net::UnixStream;
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

use anyhow::{bail, ensure, Context, Result};

use crate::config::Config;
use crate::db::Database;
use crate::embeddings::deserialize_vector;
use crate::indexer::Embedder;

pub const URL: &str = "local://ruri";
pub const MODEL: &str = "cl-nagoya/ruri-v3-130m";
pub const PROVIDER: &str = "local-ruri";
pub const DIM: usize = 512;
const PROFILE: &str =
    "cl-nagoya/ruri-v3-130m@e3114c6ee10dbab8b4b235fbc6dcf9dd4d5ac1a6/mean-l2-512/q-doc-v1";
const KEY: &str = "local_embedding_profile";

/// Inspect provider identity before migrations touch a live DB. Recovery may
/// replace a damaged metadata table only if the remaining vectors identify it.
pub fn preflight(db: &Database, config: &Config, rebuilding: bool) -> Result<()> {
    let has = |name: &str| {
        db.conn().query_row(
            "SELECT EXISTS(SELECT 1 FROM sqlite_schema WHERE type='table' AND name=?1)",
            [name],
            |r| r.get::<_, bool>(0),
        )
    };
    if !has("files")? && !has("embeddings")? && !has("metadata")? {
        let empty: bool = db.conn().query_row(
            "SELECT NOT EXISTS (SELECT 1 FROM sqlite_schema WHERE type='table')",
            [],
            |r| r.get(0),
        )?;
        ensure!(empty, "unrecognized database");
        return Ok(());
    }
    let marker = if has("metadata")? {
        db.get_metadata(KEY)?
    } else {
        None
    };
    if let Some(profile) = marker {
        ensure!(
            config.local() && profile == PROFILE,
            "incompatible local profile"
        );
        return check_local_rows(db);
    }
    if config.local() && !rebuilding {
        bail!("choose a separate, empty database for Ruri");
    }
    if has("embeddings")? {
        if config.local() {
            let (total, matching): (i64, i64) = db.conn().query_row(
                "SELECT count(*), count(*) FILTER (WHERE provider=?1 AND model=?2
                   AND dimensions=?3) FROM embeddings",
                rusqlite::params![PROVIDER, MODEL, DIM],
                |r| Ok((r.get(0)?, r.get(1)?)),
            )?;
            if total == 0 {
                // Files staged during an outage can have FTS data without any vectors.
                let pending:bool=db.conn().query_row(
                   "SELECT EXISTS(SELECT 1 FROM files WHERE status IN ('pending','keyword_only'))
                      AND NOT EXISTS(SELECT 1 FROM files WHERE status NOT IN ('pending','keyword_only'))",
                   [], |r| r.get(0))?;
                ensure!(pending, "unverified database for local recovery");
            } else {
                ensure!(total == matching, "unverified database for local recovery");
                check_local_rows(db)?;
            }
        } else {
            let local_rows: bool = db.conn().query_row(
                "SELECT EXISTS(SELECT 1 FROM embeddings WHERE provider=?1 OR model=?2)",
                rusqlite::params![PROVIDER, MODEL],
                |r| r.get(0),
            )?;
            ensure!(!local_rows, "unmarked database contains local embeddings");
        }
    } else {
        ensure!(
            !config.local() && has("metadata")?,
            "unverified database provider"
        );
    }
    Ok(())
}

pub fn check_profile(db: &Database, config: &Config) -> Result<()> {
    let marker = db.get_metadata(KEY)?;
    if !config.local() {
        ensure!(
            marker.is_none(),
            "local database used with a remote provider"
        );
        return Ok(());
    }
    match marker.as_deref() {
        Some(PROFILE) => {}
        None => {
            let used: bool = db.conn().query_row(
                "SELECT EXISTS(SELECT 1 FROM files) OR EXISTS(SELECT 1 FROM embeddings)
                OR EXISTS(SELECT 1 FROM chunks) OR EXISTS(SELECT 1 FROM metadata WHERE key='embedding_dimensions')",
                [], |r| r.get(0),
            )?;
            ensure!(!used, "choose a separate, empty database for Ruri");
            db.set_metadata(KEY, PROFILE)?;
        }
        _ => bail!("local embedding profile changed; use a new database"),
    }
    Ok(())
}

fn check_local_rows(db: &Database) -> Result<()> {
    let mixed: bool = db.conn().query_row(
        "SELECT EXISTS(SELECT 1 FROM embeddings WHERE provider != ?1 OR model != ?2
        OR dimensions != ?3 OR length(vector_blob) != ?3 * 4)",
        rusqlite::params![PROVIDER, MODEL, DIM],
        |r| r.get(0),
    )?;
    ensure!(!mixed, "incompatible embedding rows in local database");
    Ok(())
}

struct Process {
    child: Child,
    socket: UnixStream,
}

impl Drop for Process {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

pub struct Ruri {
    worker: RefCell<Option<Process>>,
    deadline: Instant,
    role: &'static str,
}

impl Ruri {
    pub fn documents() -> Self {
        // Leave time for keyword updates inside the shortest 30-second caller.
        Self::new("document", 18)
    }

    pub fn backfill() -> Self {
        Self::new("document", 8 * 60 * 60)
    }

    pub fn query() -> Self {
        Self::new("query", 8)
    }

    fn new(role: &'static str, seconds: u64) -> Self {
        Self {
            worker: RefCell::new(None),
            deadline: Instant::now() + Duration::from_secs(seconds),
            role,
        }
    }

    fn remaining(&self) -> Result<Duration> {
        self.deadline
            .checked_duration_since(Instant::now())
            .filter(|d| !d.is_zero())
            .context("local embedding timeout")
    }

    fn start(&self) -> Result<Process> {
        let program = std::env::current_exe()?.with_file_name("ruri-run");
        let (socket, peer) = UnixStream::pair()?;
        let child = Command::new(program)
            .arg(self.role)
            .env_clear()
            .stdin(Stdio::from(OwnedFd::from(peer.try_clone()?)))
            .stdout(Stdio::from(OwnedFd::from(peer)))
            .stderr(Stdio::null())
            .spawn()
            .context("local embedding worker unavailable")?;
        Ok(Process { child, socket })
    }
}

impl Embedder for Ruri {
    fn embed(&self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
        ensure!(
            !texts.is_empty() && texts.len() <= 64,
            "invalid input count"
        );
        self.remaining()?;
        let mut slot = self.worker.borrow_mut();
        if slot.is_none() {
            *slot = Some(self.start()?);
        }
        let socket = &mut slot.as_mut().context("worker missing")?.socket;
        let mut request = serde_json::to_vec(texts)?;
        request.push(b'\n');
        let stop = self.deadline.min(Instant::now() + Duration::from_secs(90));
        let timeout = || {
            stop.checked_duration_since(Instant::now())
                .filter(|d| !d.is_zero())
                .context("embedding batch timeout")
        };
        let mut remaining = &request[..];
        while !remaining.is_empty() {
            socket.set_write_timeout(Some(timeout()?))?;
            let n = socket.write(remaining)?;
            ensure!(n != 0, "local embedding worker closed input");
            remaining = &remaining[n..];
        }
        let mut bytes = vec![0u8; 4 + texts.len() * DIM * 4];
        let mut rest = bytes.as_mut_slice();
        while !rest.is_empty() {
            socket.set_read_timeout(Some(timeout()?))?;
            let n = socket.read(rest)?;
            ensure!(n != 0, "incomplete local embedding");
            rest = &mut rest[n..];
        }
        let expected = (texts.len() * DIM * 4) as u32;
        ensure!(
            bytes[..4] == expected.to_le_bytes(),
            "unexpected local response length"
        );
        bytes[4..]
            .as_chunks::<{ DIM * 4 }>()
            .0
            .iter()
            .map(|b| {
                let v = deserialize_vector(b)?;
                let norm: f32 = v.iter().map(|x| x * x).sum();
                ensure!((0.99..=1.01).contains(&norm), "invalid local embedding");
                Ok(v)
            })
            .collect()
    }
}
