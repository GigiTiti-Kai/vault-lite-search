use std::fs;
use std::path::{Component, Path};

use anyhow::{bail, Context, Result};

pub fn read_vault_file(
    vault_path: &Path,
    relative_path: &str,
    lines: Option<(usize, usize)>,
) -> Result<String> {
    let relative = Path::new(relative_path);
    if relative.is_absolute()
        || relative
            .components()
            .any(|component| matches!(component, Component::ParentDir))
    {
        bail!("path is outside vault");
    }

    let vault = vault_path
        .canonicalize()
        .with_context(|| format!("failed to canonicalize vault {}", vault_path.display()))?;
    let target = vault_path.join(relative);
    let target = target
        .canonicalize()
        .with_context(|| format!("failed to canonicalize target {}", target.display()))?;
    if !target.starts_with(&vault) {
        bail!("path is outside vault");
    }
    if target.extension().and_then(|ext| ext.to_str()) != Some("md") {
        bail!("path must point to a Markdown (.md) file");
    }

    let content = fs::read_to_string(&target)
        .with_context(|| format!("failed to read {}", target.display()))?;
    let Some((start, end)) = lines else {
        return Ok(content);
    };

    Ok(content
        .split_inclusive('\n')
        .skip(start - 1)
        .take(end - start + 1)
        .collect())
}

pub fn parse_line_range(value: &str) -> Result<(usize, usize)> {
    let parts = value.split(':').collect::<Vec<_>>();
    if parts.len() != 2 {
        bail!("line range must use start:end format");
    }

    let start = parts[0]
        .parse::<usize>()
        .with_context(|| format!("invalid line range start: {}", parts[0]))?;
    let end = parts[1]
        .parse::<usize>()
        .with_context(|| format!("invalid line range end: {}", parts[1]))?;

    if start == 0 {
        bail!("line range start must be greater than zero");
    }
    if end < start {
        bail!("line range end must be greater than or equal to start");
    }

    Ok((start, end))
}
