use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use globset::{Glob, GlobSetBuilder};
use walkdir::WalkDir;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MarkdownFile {
    pub absolute_path: PathBuf,
    pub relative_path: PathBuf,
}

pub fn scan_markdown_files(vault_path: &Path, ignore: &[String]) -> Result<Vec<MarkdownFile>> {
    let vault_root = vault_path
        .canonicalize()
        .with_context(|| format!("failed to resolve vault path {}", vault_path.display()))?;
    let ignore_matcher = build_ignore_matcher(ignore)?;
    let mut files = Vec::new();

    for entry in WalkDir::new(&vault_root)
        .follow_links(false)
        .into_iter()
        .filter_entry(|entry| {
            entry
                .path()
                .strip_prefix(&vault_root)
                .map_or(true, |relative_path| {
                    !is_ignored(relative_path, entry.file_type().is_dir(), &ignore_matcher)
                })
        })
    {
        let entry = entry.with_context(|| format!("failed to walk {}", vault_root.display()))?;

        if !entry.file_type().is_file()
            || entry.path().extension().and_then(|ext| ext.to_str()) != Some("md")
        {
            continue;
        }

        let relative_path = entry
            .path()
            .strip_prefix(&vault_root)
            .with_context(|| {
                format!(
                    "failed to make {} relative to {}",
                    entry.path().display(),
                    vault_root.display()
                )
            })?
            .to_path_buf();

        if is_ignored(&relative_path, false, &ignore_matcher) {
            continue;
        }

        files.push(MarkdownFile {
            absolute_path: vault_root.join(&relative_path),
            relative_path,
        });
    }

    files.sort_by(|left, right| left.relative_path.cmp(&right.relative_path));
    Ok(files)
}

fn build_ignore_matcher(ignore: &[String]) -> Result<globset::GlobSet> {
    let mut builder = GlobSetBuilder::new();

    for pattern in ignore {
        builder.add(
            Glob::new(pattern)
                .with_context(|| format!("invalid ignore glob pattern: {pattern}"))?,
        );
    }

    builder.build().context("failed to build ignore matcher")
}

fn is_ignored(path: &Path, is_dir: bool, ignore_matcher: &globset::GlobSet) -> bool {
    let normalized_path = normalize_slashes(path);
    if normalized_path.is_empty() {
        return false;
    }

    if ignore_matcher.is_match(&normalized_path) {
        return true;
    }

    if is_dir {
        let child_probe = format!("{normalized_path}/__vault_lite_probe__");
        return ignore_matcher.is_match(child_probe);
    }

    false
}

fn normalize_slashes(path: &Path) -> String {
    path.components()
        .map(|component| component.as_os_str().to_string_lossy())
        .collect::<Vec<_>>()
        .join("/")
}
