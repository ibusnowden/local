use serde::Deserialize;
use std::collections::HashMap;
use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Deserialize)]
#[serde(default)]
pub struct GatewayConfig {
    pub openai_bind: Option<String>,
    pub openai_unix_socket: Option<PathBuf>,
    pub anthropic_bind: Option<String>,
    pub anthropic_upstream: String,
    pub api_key_file: PathBuf,
    pub poll_interval_secs: u64,
    pub probe_timeout_secs: u64,
    pub request_timeout_secs: u64,
    pub env_dirs: Vec<PathBuf>,
    pub model_config_dirs: Vec<PathBuf>,
    pub defaults: HashMap<String, ModelDefaults>,
}

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(default)]
pub struct ModelDefaults {
    pub chat_template_kwargs: HashMap<String, serde_json::Value>,
}

impl Default for GatewayConfig {
    fn default() -> Self {
        Self {
            openai_bind: Some("127.0.0.1:4000".to_string()),
            openai_unix_socket: None,
            anthropic_bind: Some("127.0.0.1:8789".to_string()),
            anthropic_upstream: "https://api.anthropic.com".to_string(),
            api_key_file: PathBuf::from("/project/inniang/inference/.webui_secret_key"),
            poll_interval_secs: 5,
            probe_timeout_secs: 2,
            request_timeout_secs: 600,
            env_dirs: vec![
                PathBuf::from("/project/inniang/inference/logs"),
                PathBuf::from("/project/inniang/vllm/logs"),
            ],
            model_config_dirs: vec![
                PathBuf::from("/project/inniang/inference/models"),
                PathBuf::from("/project/inniang/vllm/models"),
            ],
            defaults: HashMap::new(),
        }
    }
}

impl GatewayConfig {
    pub fn load(path: Option<&Path>) -> Result<Self, String> {
        match path {
            Some(p) => {
                let raw = fs::read_to_string(p)
                    .map_err(|e| format!("failed to read config {}: {}", p.display(), e))?;
                toml::from_str(&raw)
                    .map_err(|e| format!("failed to parse config {}: {}", p.display(), e))
            }
            None => Ok(Self::default()),
        }
    }
}

/// Loads the shared local API key, matching `local-api-key.sh`:
/// - Prefers `LOCAL_API_KEY` env var if already exported and >= 24 chars.
/// - Otherwise reads `api_key_file` and enforces mode `0600` (no group/other bits).
pub fn load_api_key(key_file: &Path) -> Result<String, String> {
    if let Ok(env_key) = std::env::var("LOCAL_API_KEY") {
        let trimmed = env_key.trim_matches(|c| c == '\r' || c == '\n');
        if trimmed.len() >= 24 {
            return Ok(trimmed.to_string());
        }
    }

    let meta = fs::metadata(key_file)
        .map_err(|e| format!("local API key unreadable at {}: {}", key_file.display(), e))?;
    let mode = meta.permissions().mode() & 0o777;
    if (mode & 0o077) != 0 {
        return Err(format!(
            "refusing group/world-readable local API key: {} (mode {:03o}; require 600)",
            key_file.display(),
            mode
        ));
    }

    let raw = fs::read_to_string(key_file)
        .map_err(|e| format!("failed reading {}: {}", key_file.display(), e))?;
    let key = raw.trim_matches(|c| c == '\r' || c == '\n').to_string();
    if key.len() < 24 {
        return Err(format!(
            "local API key in {} is too short (minimum 24 characters)",
            key_file.display()
        ));
    }
    Ok(key)
}
