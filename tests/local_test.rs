#![cfg(unix)]
use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use rusqlite::Connection;
use tempfile::TempDir;

struct Rig {
    tmp: TempDir,
    cli: PathBuf,
}

impl Rig {
    fn new() -> Self {
        // A parallel fork may inherit a writable copy and make exec fail with ETXTBSY.
        let built = Path::new(env!("CARGO_BIN_EXE_vault-lite"));
        let tmp = tempfile::tempdir_in(built.parent().unwrap()).unwrap();
        let root = tmp.path();
        fs::create_dir(root.join("notes")).unwrap();
        let cli = root.join("vault-lite");
        fs::hard_link(built, &cli).unwrap();
        fs::write(
            root.join("local.toml"),
            format!(
                r#"
vault_path = "{}/notes"
db_path = "{}/test.sqlite"
embedding_model = "cl-nagoya/ruri-v3-130m"
embedding_base_url = "local://ruri"
"#,
                root.display(),
                root.display()
            ),
        )
        .unwrap();
        Self { tmp, cli }
    }
    fn path(&self, name: &str) -> PathBuf {
        self.tmp.path().join(name)
    }
    fn run(&self, args: &[&str]) -> Output {
        Command::new(&self.cli)
            .env_clear()
            .env("HOME", self.tmp.path())
            .env("OPENAI_API_KEY", "never-forward")
            .env("VAULT_LITE_OPENAI_API_KEY", "never-forward")
            .arg("--config")
            .arg(self.path("local.toml"))
            .args(args)
            .output()
            .unwrap()
    }
    fn ok(&self, args: &[&str]) -> String {
        let o = self.run(args);
        assert!(
            o.status.success(),
            "{args:?}: {}",
            String::from_utf8_lossy(&o.stderr)
        );
        String::from_utf8(o.stdout).unwrap()
    }
    fn db(&self) -> Connection {
        Connection::open(self.path("test.sqlite")).unwrap()
    }
    fn helper(&self, payload: &str) {
        let path = self.path("ruri-run");
        fs::write(&path,format!("#!/usr/bin/python3 -I\nimport sys,json,struct,os\nassert 'OPENAI_API_KEY' not in os.environ and 'VAULT_LITE_OPENAI_API_KEY' not in os.environ\nassert sys.argv[1] in ('query','document')\nfor line in sys.stdin:\n batch=json.loads(line)\n sys.stdout.buffer.write(struct.pack('<I', 2048*len(batch)))\n {payload}\n sys.stdout.buffer.flush()\n")).unwrap();
        fs::set_permissions(path, fs::Permissions::from_mode(0o700)).unwrap();
    }
    fn good(&self) {
        self.helper("sys.stdout.buffer.write(struct.pack('<512f',1.,*([0.]*511))*len(batch))");
    }
    fn check(&self, term: &str, mode: &str, expected: &str) {
        let o = self.ok(&["search", term, "--json", "--mode", mode]);
        let v: serde_json::Value = serde_json::from_str(&o).unwrap();
        assert_eq!(v[0]["path"], "today.md", "{o}");
        assert_eq!(v[0]["match_type"], expected, "{o}");
    }
    fn vectors(&self) -> i64 {
        self.db()
            .query_row("SELECT count(*) FROM embeddings", [], |r| r.get(0))
            .unwrap()
    }
}
fn note(path: &Path, text: &str) {
    fs::write(path, format!("# 任意の日誌\n\n{text}\n")).unwrap()
}

#[test]
fn local_loss_and_recovery_never_hide_new_or_keep_obsolete_text() {
    let env = Rig::new();
    note(&env.path("notes/today.md"), "uniquealpha");
    env.ok(&["index"]);
    env.check("uniquealpha", "hybrid", "keyword");
    env.check("uniquealpha", "keyword", "keyword");
    assert!(!env
        .run(&["search", "uniquealpha", "--mode", "embedding"])
        .status
        .success());
    assert!(env.ok(&["status"]).contains("pending files: 1"));
    env.good();
    env.ok(&["index"]);
    assert!(env.vectors() > 0);
    env.check("unrelated", "embedding", "embedding");
    env.check("uniquealpha", "hybrid", "hybrid");
    assert!(env.ok(&["status"]).contains("pending files: 0"));
    fs::remove_file(env.path("ruri-run")).unwrap();
    env.check("uniquealpha", "hybrid", "keyword");
    note(&env.path("notes/today.md"), "uniquebeta");
    env.ok(&["index"]);
    assert_eq!(env.vectors(), 0);
    env.check("uniquebeta", "hybrid", "keyword");
    assert_eq!(
        env.ok(&["search", "uniquealpha", "--mode", "keyword", "--json"])
            .trim(),
        "[]"
    );
    env.good();
    env.ok(&["index"]);
    env.check("uniquebeta", "hybrid", "hybrid");
    fs::remove_file(env.path("notes/today.md")).unwrap();
    env.ok(&["index"]);
    assert_eq!(env.vectors(), 0);
}

#[test]
fn damaged_response_does_not_corrupt_fts_or_leak_input() {
    let e = Rig::new();
    for payload in [
        "sys.exit(1)",
        "sys.stdout.buffer.write(b'x');sys.exit(0)",
        "sys.stdout.buffer.write(bytes(2048*len(batch)))",
        "sys.stdout.buffer.write(struct.pack('<f',float('nan'))*512*len(batch))",
    ] {
        e.helper(payload);
        note(&e.path("notes/today.md"), "canary-unprinted");
        let o = e.run(&["index"]);
        assert!(o.status.success());
        assert!(!String::from_utf8_lossy(&o.stderr).contains("canary-unprinted"));
        assert_eq!(e.vectors(), 0);
        e.check("canary", "hybrid", "keyword");
        assert!(e.ok(&["status"]).contains("pending files: 1"));
    }
}
#[test]
fn local_index_cannot_be_reopened_as_cloud_or_cross_profiles() {
    let e = Rig::new();
    e.good();
    note(&e.path("notes/today.md"), "uniquealpha");
    e.ok(&["index"]);
    let original = fs::read_to_string(e.path("local.toml")).unwrap();
    let other = original
        .replace("local://ruri", "http://127.0.0.1:1")
        .replace("cl-nagoya/ruri-v3-130m", "text-embedding-3-large");
    fs::write(e.path("local.toml"), other).unwrap();
    for op in ["index", "rebuild", "status"] {
        assert!(!e.run(&[op]).status.success(), "{op}");
    }
    fs::write(e.path("local.toml"), original).unwrap();
    e.db()
        .execute("update embeddings set model='other'", [])
        .unwrap();
    assert!(!e.run(&["index"]).status.success());
    assert!(!e.run(&["search", "uniquealpha"]).status.success());
}
#[test]
fn local_keyword_integrity_failure_is_not_a_success() {
    let e = Rig::new();
    e.good();
    note(&e.path("notes/today.md"), "uniquealpha");
    e.ok(&["index"]);
    e.db().execute_batch("drop table chunks_fts").unwrap();
    assert!(!e
        .run(&["search", "uniquealpha", "--mode", "hybrid"])
        .status
        .success());
}

#[test]
fn keyword_hold_is_applied_to_existing_and_edited_files() {
    use sha2::{Digest, Sha256};
    let e = Rig::new();
    e.good();
    note(&e.path("notes/today.md"), "safeword");
    e.ok(&["index"]);
    assert!(e.vectors() > 0);
    let original = fs::read_to_string(e.path("local.toml")).unwrap();
    let h = format!("{:x}", Sha256::digest(b"today.md"));
    fs::write(
        e.path("local.toml"),
        format!("{original}\nkeyword_only_path_sha256 = [\"{h}\"]\n"),
    )
    .unwrap();
    for value in ["safeword", "newerword"] {
        note(&e.path("notes/today.md"), value);
        e.ok(&["index"]);
        e.check(value, "hybrid", "keyword");
        assert_eq!(e.vectors(), 0);
        assert!(e.ok(&["status"]).contains("keyword-only files: 1"));
    }
    fs::write(e.path("local.toml"), original).unwrap();
    e.ok(&["index"]);
    assert!(e.vectors() > 0);
}

#[test]
fn backfill_and_failed_rebuild_do_not_silently_promote_incomplete_vectors() {
    let e = Rig::new();
    note(&e.path("notes/today.md"), "originalmark");
    assert!(!e.run(&["index", "--finish-local"]).status.success());
    e.good();
    e.ok(&["index", "--finish-local"]);
    let original_count = e.vectors();
    assert!(original_count > 0);
    fs::remove_file(e.path("ruri-run")).unwrap();
    note(&e.path("notes/today.md"), "differentmark");
    assert!(!e.run(&["rebuild"]).status.success());
    assert_eq!(e.vectors(), original_count);
    e.check("originalmark", "keyword", "keyword");
}

#[test]
fn malformed_profile_and_existing_unmarked_index_are_not_adopted() {
    let e = Rig::new();
    let cfg = fs::read_to_string(e.path("local.toml")).unwrap();
    for bad in [
        cfg.replace("local://ruri", "https://example.invalid"),
        cfg.replace("cl-nagoya/ruri-v3-130m", "text-embedding-3-large"),
        cfg.clone() + "\nkeyword_only_path_sha256 = [\"oops\"]",
    ] {
        fs::write(e.path("local.toml"), bad).unwrap();
        assert!(!e.run(&["index"]).status.success());
    }
    fs::write(e.path("local.toml"), &cfg).unwrap();
    e.good();
    note(&e.path("notes/today.md"), "old");
    e.ok(&["index"]);
    e.db()
        .execute(
            "delete from metadata where key='local_embedding_profile'",
            [],
        )
        .unwrap();
    assert!(!e.run(&["index"]).status.success());
}

#[test]
fn local_query_deadline_kills_unresponsive_worker() {
    let e = Rig::new();
    e.good();
    note(&e.path("notes/today.md"), "deadlineword");
    e.ok(&["index"]);
    e.helper("import time;time.sleep(60)");
    let start = std::time::Instant::now();
    e.check("deadlineword", "hybrid", "keyword");
    assert!(start.elapsed().as_secs() < 13);
}
#[test]
fn explicit_local_model_rejects_legacy_model_database() {
    let e = Rig::new();
    e.good();
    let db = vault_lite_search::db::Database::open(e.path("test.sqlite")).unwrap();
    let mut db = db;
    db.migrate().unwrap();
    db.set_metadata("embedding_dimensions", "3072").unwrap();
    drop(db);
    assert!(!e.run(&["index"]).status.success());
}

#[test]
fn rebuild_recovers_missing_metadata_without_promoting_a_different_provider() {
    let e = Rig::new();
    e.good();
    note(&e.path("notes/today.md"), "firstrevision");
    e.ok(&["index"]);
    let config = fs::read_to_string(e.path("local.toml")).unwrap();
    e.db().execute_batch("DROP TABLE metadata").unwrap();
    let original = fs::read(e.path("test.sqlite")).unwrap();
    note(&e.path("notes/today.md"), "latestrevision");
    fs::write(
        e.path("local.toml"),
        config
            .replace("local://ruri", "http://127.0.0.1:1")
            .replace("cl-nagoya/ruri-v3-130m", "text-embedding-3-large"),
    )
    .unwrap();
    assert!(!e.run(&["rebuild"]).status.success());
    fs::write(e.path("local.toml"), config).unwrap();
    let output = e.ok(&["rebuild"]);
    let backup = output
        .lines()
        .find_map(|l| l.strip_prefix("backed up db to "))
        .unwrap();
    assert_eq!(fs::read(backup).unwrap(), original);
    e.check("latestrevision", "hybrid", "hybrid");
}
#[test]
fn mismatched_config_never_migrates_or_adopts_local_vectors() {
    let e = Rig::new();
    e.good();
    note(&e.path("notes/today.md"), "localonly");
    e.ok(&["index"]);
    let config = fs::read_to_string(e.path("local.toml")).unwrap();
    fs::write(
        e.path("local.toml"),
        config
            .replace("local://ruri", "http://127.0.0.1:1")
            .replace("cl-nagoya/ruri-v3-130m", "text-embedding-3-large"),
    )
    .unwrap();
    e.db().execute_batch("PRAGMA user_version=1;").unwrap();
    let original = fs::read(e.path("test.sqlite")).unwrap();
    assert!(!e.run(&["index"]).status.success());
    assert!(fs::read(e.path("test.sqlite")).unwrap() == original);
    e.db()
        .execute_batch(
            "PRAGMA user_version=2; DELETE FROM metadata WHERE key='local_embedding_profile';",
        )
        .unwrap();
    assert!(!e.run(&["status"]).status.success());
}

#[test]
fn local_hybrid_keeps_the_best_all_terms_hit_even_when_it_has_no_vector() {
    use sha2::{Digest, Sha256};
    let e = Rig::new();
    e.good();
    let config = fs::read_to_string(e.path("local.toml")).unwrap();
    let h = format!("{:x}", Sha256::digest(b"today.md"));
    fs::write(
        e.path("local.toml"),
        format!("{config}\nkeyword_only_path_sha256 = [\"{h}\"]\n"),
    )
    .unwrap();
    fs::write(e.path("notes/today.md"), "python zephyr").unwrap();
    fs::write(
        e.path("notes/another.md"),
        "A longer tangential reference to python and zephyr on another day.",
    )
    .unwrap();
    e.ok(&["index"]);
    e.check("python zephyr", "keyword", "keyword");
    e.check("python zephyr", "hybrid", "hybrid");
}
#[test]
fn mixed_rows_are_checked_before_migrations() {
    let e = Rig::new();
    e.good();
    note(&e.path("notes/today.md"), "word");
    e.ok(&["index"]);
    e.db()
        .execute_batch("UPDATE embeddings SET provider='other'; PRAGMA user_version=1;")
        .unwrap();
    let original = fs::read(e.path("test.sqlite")).unwrap();
    assert!(!e.run(&["status"]).status.success());
    assert!(original == fs::read(e.path("test.sqlite")).unwrap());
}
#[test]
fn missing_metadata_with_only_pending_files_allows_local_rebuild() {
    let e = Rig::new();
    note(&e.path("notes/today.md"), "oldword");
    e.ok(&["index"]);
    e.db().execute_batch("DROP TABLE metadata").unwrap();
    e.good();
    e.ok(&["rebuild"]);
    e.check("oldword", "embedding", "embedding");
}

#[test]
fn resume_at_missing_chunk_without_reviving_edited_text() {
    let e = Rig::new();
    let file = e.path("notes/today.md");
    fs::write(
        &file,
        format!(
            "# oldpiece\n{}\n# middlepiece\n{}\n# thirdpiece\n{}",
            "a".repeat(3500),
            "b".repeat(3500),
            "c".repeat(3500)
        ),
    )
    .unwrap();
    // The helper accepts just one chunk per run. A whole-file retry would never finish.
    e.helper("assert len(batch)==1;sys.stdout.buffer.write(struct.pack('<512f',1.,*([0.]*511)));sys.stdout.buffer.flush();sys.exit(0)");
    e.ok(&["index"]);
    assert_eq!(e.vectors(), 1);
    e.check("thirdpiece", "keyword", "keyword");
    e.ok(&["index"]);
    assert_eq!(e.vectors(), 2);
    e.ok(&["index"]);
    assert_eq!(e.vectors(), 3);
    assert!(e.ok(&["status"]).contains("pending files: 0"));
    fs::remove_file(e.path("ruri-run")).unwrap();
    let changed = fs::read_to_string(&file)
        .unwrap()
        .replace("oldpiece", "newpiece");
    fs::write(&file, changed).unwrap();
    e.ok(&["index"]);
    assert_eq!(e.vectors(), 2);
    e.check("newpiece", "keyword", "keyword");
    assert_eq!(
        e.ok(&["search", "oldpiece", "--mode", "keyword", "--json"])
            .trim(),
        "[]"
    );
    assert!(e.ok(&["status"]).contains("pending files: 1"));
    e.good();
    e.ok(&["index", "--finish-local"]);
    assert_eq!(e.vectors(), 3);
    assert!(e.ok(&["status"]).contains("pending files: 0"));
}
