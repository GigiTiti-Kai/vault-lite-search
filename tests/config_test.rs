use std::fs;

use tempfile::TempDir;
use vault_lite_search::config::Config;

#[test]
fn loads_config_from_explicit_path() {
    let tmp = TempDir::new().unwrap();
    let config_path = tmp.path().join("config.toml");
    fs::write(
        &config_path,
        r#"
vault_path = "/tmp/vault"
db_path = "/tmp/vault-lite/index.sqlite"
embedding_base_url = "https://api.openai.com/v1"
embedding_model = "text-embedding-3-small"
embedding_batch_size = 32
ignore = [".git/**", "*.canvas"]
"#,
    )
    .unwrap();

    let config = Config::load_from_path(&config_path).unwrap();
    assert_eq!(config.vault_path.to_string_lossy(), "/tmp/vault");
    assert_eq!(config.embedding_batch_size, 32);
    assert_eq!(
        config.ignore,
        vec![".git/**".to_string(), "*.canvas".to_string()]
    );
}

#[test]
fn config_uses_default_ignore_patterns_when_omitted() {
    let tmp = TempDir::new().unwrap();
    let config_path = tmp.path().join("config.toml");
    fs::write(
        &config_path,
        r#"
vault_path = "/tmp/vault"
db_path = "/tmp/vault-lite/index.sqlite"
embedding_base_url = "https://api.openai.com/v1"
embedding_model = "text-embedding-3-small"
"#,
    )
    .unwrap();

    let config = Config::load_from_path(&config_path).unwrap();

    assert_eq!(
        config.ignore,
        vec![
            ".git/**".to_string(),
            ".obsidian/**".to_string(),
            ".trash/**".to_string(),
            "node_modules/**".to_string(),
            "plans/**".to_string(),
            "*.canvas".to_string(),
        ]
    );
}

#[test]
fn api_key_prefers_vault_lite_specific_env() {
    let key = Config::resolve_api_key_from(|name| match name {
        "OPENAI_API_KEY" => Some("openai-key".to_string()),
        "VAULT_LITE_OPENAI_API_KEY" => Some("specific-key".to_string()),
        _ => None,
    })
    .unwrap();
    assert_eq!(key, "specific-key");
}

#[test]
fn api_key_uses_openai_env_when_specific_env_missing() {
    let tmp = TempDir::new().unwrap();
    let secret_path = tmp.path().join("openai_api_key");
    fs::write(&secret_path, "file-key").unwrap();

    let key = Config::resolve_api_key_from_with_path(
        |name| match name {
            "OPENAI_API_KEY" => Some("openai-key".to_string()),
            _ => None,
        },
        &secret_path,
    )
    .unwrap();

    assert_eq!(key, "openai-key");
}

#[test]
fn api_key_uses_secret_file_when_env_missing() {
    let tmp = TempDir::new().unwrap();
    let secret_path = tmp.path().join("openai_api_key");
    fs::write(&secret_path, "file-key\n").unwrap();

    let key = Config::resolve_api_key_from_with_path(|_| None, &secret_path).unwrap();

    assert_eq!(key, "file-key");
}

#[test]
fn api_key_rejects_empty_secret_file() {
    let tmp = TempDir::new().unwrap();
    let secret_path = tmp.path().join("openai_api_key");
    fs::write(&secret_path, " \n\t").unwrap();

    let error = Config::resolve_api_key_from_with_path(|_| None, &secret_path).unwrap_err();

    assert!(error.to_string().contains("missing API key"));
}
