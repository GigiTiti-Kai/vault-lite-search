use std::env;
use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use serde::Deserialize;

#[derive(Debug, Clone, Deserialize, PartialEq, Eq)]
pub struct Config {
    pub vault_path: PathBuf,
    pub db_path: PathBuf,
    pub embedding_base_url: String,
    pub embedding_model: String,
    #[serde(default = "default_batch_size")]
    pub embedding_batch_size: usize,
    #[serde(default = "default_ignore")]
    pub ignore: Vec<String>,
    #[serde(default)]
    pub keyword_only_path_sha256: Vec<String>,
}

fn default_batch_size() -> usize {
    64
}

fn default_ignore() -> Vec<String> {
    vec![
        ".git/**".to_string(),
        ".obsidian/**".to_string(),
        ".trash/**".to_string(),
        "node_modules/**".to_string(),
        "plans/**".to_string(),
        "*.canvas".to_string(),
    ]
}

impl Config {
    pub fn local(&self) -> bool {
        self.embedding_base_url == crate::local::URL
    }

    pub fn provider(&self) -> &'static str {
        if self.local() {
            crate::local::PROVIDER
        } else {
            "openai"
        }
    }

    pub fn default_config_path() -> PathBuf {
        let home = env::var("HOME").unwrap_or_else(|_| ".".to_string());
        PathBuf::from(home).join(".config/vault-lite/config.toml")
    }

    pub fn default_api_key_path() -> PathBuf {
        let home = env::var("HOME").unwrap_or_else(|_| ".".to_string());
        PathBuf::from(home).join(".config/vault-lite/openai_api_key")
    }

    pub fn load() -> Result<Self> {
        Self::load_from_path(Self::default_config_path())
    }

    pub fn load_from_path(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let raw = fs::read_to_string(path)
            .with_context(|| format!("failed to read config at {}", path.display()))?;
        let config: Self = toml::from_str(&raw)
            .with_context(|| format!("failed to parse config at {}", path.display()))?;
        if config.local() != (config.embedding_model == crate::local::MODEL)
            || (!config.local() && config.embedding_base_url.starts_with("local:"))
        {
            anyhow::bail!("invalid local embedding configuration");
        }
        if config.keyword_only_path_sha256.iter().any(|s| {
            s.len() != 64
                || !s
                    .bytes()
                    .all(|c| c.is_ascii_digit() || (b'a'..=b'f').contains(&c))
        }) {
            anyhow::bail!("invalid keyword-only path hash");
        }
        Ok(config)
    }

    pub fn resolve_api_key() -> Result<String> {
        Self::resolve_api_key_from_with_path(
            |name| env::var(name).ok(),
            Self::default_api_key_path(),
        )
    }

    pub fn resolve_api_key_from(mut get_var: impl FnMut(&str) -> Option<String>) -> Result<String> {
        Self::resolve_api_key_from_with_path(&mut get_var, Self::default_api_key_path())
    }

    pub fn resolve_api_key_from_with_path(
        mut get_var: impl FnMut(&str) -> Option<String>,
        api_key_path: impl AsRef<Path>,
    ) -> Result<String> {
        if let Some(value) = get_var("VAULT_LITE_OPENAI_API_KEY") {
            if !value.trim().is_empty() {
                return Ok(value);
            }
        }
        if let Some(value) = get_var("OPENAI_API_KEY") {
            if !value.trim().is_empty() {
                return Ok(value);
            }
        }
        if let Some(value) = read_api_key_file(api_key_path.as_ref())? {
            return Ok(value);
        }
        Err(anyhow::anyhow!(
            "missing API key: set VAULT_LITE_OPENAI_API_KEY or OPENAI_API_KEY, or create ~/.config/vault-lite/openai_api_key"
        ))
    }
}

fn read_api_key_file(path: &Path) -> Result<Option<String>> {
    if !path.exists() {
        return Ok(None);
    }

    let raw = fs::read_to_string(path)
        .with_context(|| format!("failed to read API key file at {}", path.display()))?;
    let value = raw.trim().to_string();
    if value.is_empty() {
        return Ok(None);
    }
    Ok(Some(value))
}
