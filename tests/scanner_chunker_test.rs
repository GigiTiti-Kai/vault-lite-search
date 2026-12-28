use std::{env, fs, path::Path};

use tempfile::TempDir;
use vault_lite_search::chunker::chunk_markdown;
use vault_lite_search::scanner::scan_markdown_files;

#[test]
fn scanner_finds_markdown_and_applies_ignores() {
    let tmp = TempDir::new().unwrap();
    fs::create_dir_all(tmp.path().join(".obsidian")).unwrap();
    fs::create_dir_all(tmp.path().join("10_Notes")).unwrap();
    fs::write(tmp.path().join("10_Notes").join("a.md"), "# A\n").unwrap();
    fs::write(
        tmp.path().join(".obsidian").join("workspace.md"),
        "# Hidden\n",
    )
    .unwrap();
    fs::write(tmp.path().join("canvas.canvas"), "{}").unwrap();

    let files = scan_markdown_files(
        tmp.path(),
        &[".obsidian/**".to_string(), "*.canvas".to_string()],
    )
    .unwrap();

    assert_eq!(files.len(), 1);
    assert_eq!(files[0].relative_path, Path::new("10_Notes").join("a.md"));
}

#[cfg(unix)]
#[test]
fn scanner_does_not_follow_symlinks() {
    let tmp = TempDir::new().unwrap();
    let outside = TempDir::new().unwrap();
    fs::write(outside.path().join("linked.md"), "# Linked\n").unwrap();
    std::os::unix::fs::symlink(outside.path(), tmp.path().join("linked_dir")).unwrap();
    fs::write(tmp.path().join("local.md"), "# Local\n").unwrap();

    let files = scan_markdown_files(tmp.path(), &[]).unwrap();

    assert_eq!(files.len(), 1);
    assert_eq!(files[0].relative_path, Path::new("local.md"));
}

#[test]
fn scanner_sorts_results_by_relative_path_and_populates_absolute_path() {
    let tmp = TempDir::new().unwrap();
    fs::create_dir_all(tmp.path().join("b")).unwrap();
    fs::create_dir_all(tmp.path().join("a")).unwrap();
    fs::write(tmp.path().join("b").join("two.md"), "# Two\n").unwrap();
    fs::write(tmp.path().join("a").join("one.md"), "# One\n").unwrap();

    let files = scan_markdown_files(tmp.path(), &[]).unwrap();

    let relative_paths: Vec<_> = files
        .iter()
        .map(|file| file.relative_path.clone())
        .collect();
    assert_eq!(
        relative_paths,
        vec![Path::new("a").join("one.md"), Path::new("b").join("two.md")]
    );
    assert_eq!(files[0].absolute_path, tmp.path().join("a").join("one.md"));
    assert_eq!(files[1].absolute_path, tmp.path().join("b").join("two.md"));
}

#[test]
fn scanner_populates_absolute_paths_from_relative_vault_path() {
    let tmp = TempDir::new_in(".").unwrap();
    fs::create_dir_all(tmp.path().join("vault").join("notes")).unwrap();
    fs::write(tmp.path().join("vault").join("notes").join("a.md"), "# A\n").unwrap();
    let vault_path = tmp.path().join("vault");
    let current_dir = env::current_dir().unwrap();
    let relative_vault_path = vault_path.strip_prefix(current_dir).unwrap_or(&vault_path);
    assert!(!relative_vault_path.is_absolute());

    let files = scan_markdown_files(relative_vault_path, &[]).unwrap();

    assert_eq!(files.len(), 1);
    assert_eq!(files[0].relative_path, Path::new("notes").join("a.md"));
    assert_eq!(
        files[0].absolute_path,
        tmp.path()
            .join("vault")
            .join("notes")
            .join("a.md")
            .canonicalize()
            .unwrap()
    );
}

#[test]
fn scanner_prunes_ignored_directory_entries() {
    let tmp = TempDir::new().unwrap();
    fs::create_dir_all(tmp.path().join(".obsidian")).unwrap();
    fs::create_dir_all(tmp.path().join(".git")).unwrap();
    fs::create_dir_all(tmp.path().join("node_modules").join("package")).unwrap();
    fs::create_dir_all(tmp.path().join("notes")).unwrap();
    fs::write(
        tmp.path().join(".obsidian").join("workspace.md"),
        "# Hidden\n",
    )
    .unwrap();
    fs::write(tmp.path().join(".git").join("config.md"), "# Git\n").unwrap();
    fs::write(
        tmp.path()
            .join("node_modules")
            .join("package")
            .join("readme.md"),
        "# Package\n",
    )
    .unwrap();
    fs::write(tmp.path().join("notes").join("keep.md"), "# Keep\n").unwrap();

    let files = scan_markdown_files(
        tmp.path(),
        &[
            ".obsidian/**".to_string(),
            ".git/**".to_string(),
            "node_modules/**".to_string(),
        ],
    )
    .unwrap();

    assert_eq!(files.len(), 1);
    assert_eq!(files[0].relative_path, Path::new("notes").join("keep.md"));
}

#[test]
fn chunker_splits_by_headings_with_line_ranges() {
    let markdown = "# Title\nintro\n\n## CPU fallback\nbody line\n\n## BAR1\nbar text\n";
    let chunks = chunk_markdown(markdown, 10_000);

    assert_eq!(chunks.len(), 3);
    assert_eq!(chunks[0].heading, "Title");
    assert_eq!(chunks[0].heading_path, "Title");
    assert_eq!(chunks[0].line_start, 1);
    assert_eq!(chunks[1].heading, "CPU fallback");
    assert_eq!(chunks[1].heading_path, "Title > CPU fallback");
    assert_eq!(chunks[2].heading_path, "Title > BAR1");
}

#[test]
fn chunker_preserves_preamble_before_first_heading() {
    let markdown = "---\ntags: x\n---\n# Title\nbody";
    let chunks = chunk_markdown(markdown, 10_000);

    assert_eq!(chunks.len(), 1);
    assert_eq!(chunks[0].heading, "Title");
    assert_eq!(chunks[0].heading_path, "Title");
    assert_eq!(chunks[0].line_start, 4);
    assert_eq!(chunks[0].line_end, 5);
    assert_eq!(chunks[0].text, "# Title\nbody");
}

#[test]
fn chunker_keeps_preamble_after_frontmatter_when_body_exists_before_heading() {
    let markdown = "---\ntags: x\n---\nintro\n# Title\nbody";
    let chunks = chunk_markdown(markdown, 10_000);

    assert_eq!(chunks.len(), 2);
    assert_eq!(chunks[0].heading, "Untitled");
    assert_eq!(chunks[0].line_start, 4);
    assert_eq!(chunks[0].line_end, 4);
    assert_eq!(chunks[0].text, "intro");
    assert_eq!(chunks[1].heading, "Title");
    assert_eq!(chunks[1].line_start, 5);
}

#[test]
fn chunker_preserves_heading_text_ending_in_hash() {
    let chunks = chunk_markdown("# C#\nbody\n# Closed ###\nbody", 10_000);

    assert_eq!(chunks.len(), 2);
    assert_eq!(chunks[0].heading, "C#");
    assert_eq!(chunks[0].heading_path, "C#");
    assert_eq!(chunks[1].heading, "Closed");
    assert_eq!(chunks[1].heading_path, "Closed");
}

#[test]
fn chunker_returns_one_untitled_chunk_without_headings() {
    let markdown = "intro\nbody line\n";
    let chunks = chunk_markdown(markdown, 10_000);

    assert_eq!(chunks.len(), 1);
    assert_eq!(chunks[0].chunk_index, 0);
    assert_eq!(chunks[0].heading, "Untitled");
    assert_eq!(chunks[0].heading_path, "Untitled");
    assert_eq!(chunks[0].line_start, 1);
    assert_eq!(chunks[0].line_end, 2);
    assert_eq!(chunks[0].text, markdown);
}

#[test]
fn chunker_tracks_heading_stack_through_h6() {
    let markdown = "# Title\n### H3\n#### H4\n##### H5\n###### H6\n";
    let chunks = chunk_markdown(markdown, 10_000);

    assert_eq!(chunks.len(), 5);
    assert_eq!(chunks[1].heading_path, "Title > H3");
    assert_eq!(chunks[2].heading_path, "Title > H3 > H4");
    assert_eq!(chunks[3].heading_path, "Title > H3 > H4 > H5");
    assert_eq!(chunks[4].heading_path, "Title > H3 > H4 > H5 > H6");
}

#[test]
fn chunker_splits_oversized_sections_preserving_heading_context() {
    let chunks = chunk_markdown("# T\nabcdef", 4);

    assert_eq!(chunks.len(), 3);
    assert_eq!(chunks[0].chunk_index, 0);
    assert_eq!(chunks[1].chunk_index, 1);
    assert_eq!(chunks[2].chunk_index, 2);
    assert!(chunks.iter().all(|chunk| chunk.text.chars().count() <= 4));
    assert!(chunks
        .iter()
        .all(|chunk| chunk.heading_path == "T" && chunk.heading == "T"));
}
