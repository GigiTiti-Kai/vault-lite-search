use tempfile::TempDir;
use vault_lite_search::db::Database;

#[test]
fn migration_creates_core_tables() {
    let tmp = TempDir::new().unwrap();
    let db_path = tmp.path().join("index.sqlite");
    let mut db = Database::open(&db_path).unwrap();
    db.migrate().unwrap();
    assert!(db.sqlite_vec_available());

    for table_name in [
        "files",
        "chunks",
        "embeddings",
        "failed_chunks",
        "metadata",
        "chunks_fts",
    ] {
        assert!(
            table_exists(&db, table_name),
            "expected table {table_name} to exist"
        );
    }

    let foreign_keys_enabled: i64 = db
        .conn()
        .query_row("PRAGMA foreign_keys", [], |row| row.get(0))
        .unwrap();
    assert_eq!(foreign_keys_enabled, 1);

    let chunks_references_files: i64 = db
        .conn()
        .query_row(
            "SELECT COUNT(*) FROM pragma_foreign_key_list('chunks')
             WHERE \"table\" = 'files' AND \"from\" = 'file_id' AND \"to\" = 'id'",
            [],
            |row| row.get(0),
        )
        .unwrap();
    assert_eq!(chunks_references_files, 1);

    db.set_metadata("embedding_model", "text-embedding-3-small")
        .unwrap();
    assert_eq!(
        db.get_metadata("embedding_model").unwrap(),
        Some("text-embedding-3-small".to_string())
    );
}

#[test]
fn vec_table_is_created_after_dimensions_are_known() {
    let mut db = Database::open_memory().unwrap();
    db.migrate().unwrap();
    db.ensure_vec_table(3).unwrap();

    let version: String = db
        .conn()
        .query_row("SELECT vec_version()", [], |row| row.get(0))
        .unwrap();
    assert!(!version.is_empty());

    assert!(table_exists(&db, "vec_chunks"));
    assert_eq!(
        db.get_metadata("embedding_dimensions").unwrap(),
        Some("3".to_string())
    );
}

#[test]
fn vec_table_rejects_zero_dimensions() {
    let mut db = Database::open_memory().unwrap();
    db.migrate().unwrap();

    assert!(db.ensure_vec_table(0).is_err());
    assert!(!table_exists(&db, "vec_chunks"));
}

#[test]
fn vec_table_rejects_dimension_change_without_changing_metadata() {
    let mut db = Database::open_memory().unwrap();
    db.migrate().unwrap();
    db.ensure_vec_table(2).unwrap();

    assert!(db.ensure_vec_table(3).is_err());
    assert_eq!(
        db.get_metadata("embedding_dimensions").unwrap(),
        Some("2".to_string())
    );
}

#[test]
fn mutable_connection_path_supports_transactions() {
    let mut db = Database::open_memory().unwrap();
    db.migrate().unwrap();

    let tx = db.conn_mut().transaction().unwrap();
    tx.execute(
        "INSERT INTO metadata (key, value) VALUES ('task6_tx_path', 'available')",
        [],
    )
    .unwrap();
    tx.commit().unwrap();

    assert_eq!(
        db.get_metadata("task6_tx_path").unwrap(),
        Some("available".to_string())
    );
}

fn table_exists(db: &Database, table_name: &str) -> bool {
    let count: i64 = db
        .conn()
        .query_row(
            "SELECT COUNT(*) FROM sqlite_master WHERE name = ?1",
            [table_name],
            |row| row.get(0),
        )
        .unwrap();
    count == 1
}
