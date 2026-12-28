use std::fs;

use tempfile::TempDir;
use vault_lite_search::read::{parse_line_range, read_vault_file};

#[test]
fn parent_escape_is_rejected() {
    let tmp = TempDir::new().unwrap();
    let vault = tmp.path().join("vault");
    fs::create_dir(&vault).unwrap();
    fs::write(tmp.path().join("secret.md"), "secret\n").unwrap();

    let error = read_vault_file(&vault, "../secret.md", None).unwrap_err();

    assert!(error.to_string().contains("outside vault"));
}

#[test]
fn inclusive_line_ranges_preserve_trailing_newline() {
    let tmp = TempDir::new().unwrap();
    fs::write(tmp.path().join("note.md"), "one\ntwo\nthree\n").unwrap();

    let content = read_vault_file(tmp.path(), "note.md", Some((2, 3))).unwrap();

    assert_eq!(content, "two\nthree\n");
}

#[test]
fn non_markdown_file_is_rejected() {
    let tmp = TempDir::new().unwrap();
    fs::write(tmp.path().join("note.txt"), "plain text\n").unwrap();

    let error = read_vault_file(tmp.path(), "note.txt", None).unwrap_err();

    assert!(error.to_string().contains("Markdown"));
}

#[test]
fn parse_line_range_accepts_inclusive_range() {
    assert_eq!(parse_line_range("2:5").unwrap(), (2, 5));
}

#[test]
fn parse_line_range_rejects_invalid_values() {
    for value in ["", "0:1", "2:1", "2", "a:b", "1:2:3"] {
        assert!(parse_line_range(value).is_err(), "{value} should fail");
    }
}

#[cfg(unix)]
#[test]
fn symlink_escape_is_rejected() {
    use std::os::unix::fs::symlink;

    let tmp = TempDir::new().unwrap();
    let vault = tmp.path().join("vault");
    fs::create_dir(&vault).unwrap();
    fs::write(tmp.path().join("secret.md"), "secret\n").unwrap();
    symlink(tmp.path().join("secret.md"), vault.join("link.md")).unwrap();

    let error = read_vault_file(&vault, "link.md", None).unwrap_err();

    assert!(error.to_string().contains("outside vault"));
}
