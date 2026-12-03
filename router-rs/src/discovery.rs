use arc_swap::ArcSwap;
use futures_util::future::join_all;
use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;
use tracing::{info, warn};

use crate::config::GatewayConfig;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Backend {
    pub alias: String,
    pub served_name: String,
    pub profile: String,
    pub host: String,
    pub port: u16,
    pub ctx_per_slot: Option<u64>,
    pub job_id: Option<String>,
}

impl Backend {
    pub fn base_url(&self) -> String {
        format!("http://{}:{}", self.host, self.port)
    }
}

#[derive(Debug, Clone, Default)]
pub struct RouteTable {
    pub by_alias: HashMap<String, Backend>,
}

impl RouteTable {
    pub fn resolve(&self, model: &str) -> Option<&Backend> {
        if let Some(b) = self.by_alias.get(model) {
            return Some(b);
        }
        self.by_alias.values().find(|b| b.served_name == model)
    }

    pub fn aliases_sorted(&self) -> Vec<String> {
        let mut keys: Vec<String> = self.by_alias.keys().cloned().collect();
        keys.sort();
        keys
    }
}

/// Parses `current-<alias>-<profile>.env` filename into `(alias, profile)`.
pub fn parse_env_filename(name: &str) -> Option<(String, String)> {
    let stripped = name.strip_prefix("current-")?.strip_suffix(".env")?;
    let (alias, profile) = stripped.rsplit_once('-')?;
    if alias.is_empty() || profile.is_empty() {
        return None;
    }
    Some((alias.to_string(), profile.to_string()))
}

/// Unescapes shell values written by `printf '%q'` or quoted with `'` / `"`.
fn unquote_shell_value(raw: &str) -> String {
    let s = raw.trim();
    if s.len() >= 2 && ((s.starts_with('\'') && s.ends_with('\'')) || (s.starts_with('"') && s.ends_with('"'))) {
        return s[1..s.len() - 1].to_string();
    }
    let mut out = String::with_capacity(s.len());
    let mut chars = s.chars();
    while let Some(c) = chars.next() {
        if c == '\\' {
            if let Some(next) = chars.next() {
                out.push(next);
            }
        } else {
            out.push(c);
        }
    }
    out
}

/// Parses a `current-*.env` file into key-value pairs.
pub fn parse_env_file(contents: &str) -> HashMap<String, String> {
    let mut map = HashMap::new();
    for line in contents.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let line = line.strip_prefix("export ").unwrap_or(line);
        if let Some((k, v)) = line.split_once('=') {
            map.insert(k.trim().to_string(), unquote_shell_value(v));
        }
    }
    map
}

/// Returns true if any matching `<dir>/<alias>.sh` sets `WIRE_SKIP=1`.
pub fn is_wire_skipped(alias: &str, model_config_dirs: &[PathBuf]) -> bool {
    for dir in model_config_dirs {
        let cfg_path = dir.join(format!("{}.sh", alias));
        let Ok(contents) = fs::read_to_string(&cfg_path) else {
            continue;
        };
        let mut skipped = false;
        for line in contents.lines() {
            let trimmed = line.trim();
            if trimmed.is_empty() || trimmed.starts_with('#') {
                continue;
            }
            // Strip inline comments
            let code = trimmed.split('#').next().unwrap_or("").trim();
            if let Some(val) = code.strip_prefix("WIRE_SKIP=") {
                let unquoted = unquote_shell_value(val);
                skipped = unquoted == "1" || unquoted.eq_ignore_ascii_case("true");
            }
        }
        if skipped {
            return true;
        }
    }
    false
}

/// Scans `env_dirs` and returns all candidate backends (not yet health-probed).
pub fn scan_candidates(env_dirs: &[PathBuf], model_config_dirs: &[PathBuf]) -> Vec<Backend> {
    let mut out = Vec::new();
    for dir in env_dirs {
        let Ok(entries) = fs::read_dir(dir) else {
            continue;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            if !path.is_file() {
                continue;
            }
            let Some(fname) = path.file_name().and_then(|s| s.to_str()) else {
                continue;
            };
            let Some((alias, profile)) = parse_env_filename(fname) else {
                continue;
            };
            if is_wire_skipped(&alias, model_config_dirs) {
                continue;
            }
            let Ok(contents) = fs::read_to_string(&path) else {
                continue;
            };
            let vars = parse_env_file(&contents);
            let host = first_nonempty(&vars, &["LLAMACPP_HOST", "VLLM_HOST", "KTRANSFORMERS_HOST"]);
            let port_str = first_nonempty(&vars, &["LLAMACPP_PORT", "VLLM_PORT", "KTRANSFORMERS_PORT"]);
            let (Some(host), Some(port_str)) = (host, port_str) else {
                continue;
            };
            let Ok(port) = port_str.parse::<u16>() else {
                continue;
            };
            let served_name = first_nonempty(
                &vars,
                &[
                    "LLAMACPP_SERVED_NAME",
                    "VLLM_SERVED_NAME",
                    "KTRANSFORMERS_SERVED_NAME",
                    "SERVED_NAME",
                ],
            )
            .unwrap_or_else(|| alias.clone());
            let ctx_per_slot = first_nonempty(
                &vars,
                &[
                    "LLAMACPP_CTX_PER_SLOT",
                    "LLAMACPP_CONTEXT_LENGTH",
                    "VLLM_CONTEXT_LENGTH",
                ],
            )
            .and_then(|s| s.parse::<u64>().ok());
            let job_id = first_nonempty(
                &vars,
                &["LLAMACPP_JOB_ID", "VLLM_JOB_ID", "KTRANSFORMERS_JOB_ID"],
            );

            out.push(Backend {
                alias,
                served_name,
                profile,
                host,
                port,
                ctx_per_slot,
                job_id,
            });
        }
    }
    out
}

fn first_nonempty(vars: &HashMap<String, String>, keys: &[&str]) -> Option<String> {
    for &k in keys {
        if let Some(v) = vars.get(k) {
            if !v.is_empty() {
                return Some(v.clone());
            }
        }
    }
    None
}

async fn probe_backend(
    client: &reqwest::Client,
    backend: &Backend,
    api_key: &str,
    timeout: Duration,
) -> bool {
    let url = format!("{}/v1/models", backend.base_url());
    match client
        .get(&url)
        .bearer_auth(api_key)
        .timeout(timeout)
        .send()
        .await
    {
        Ok(resp) => resp.status().is_success(),
        Err(_) => false,
    }
}

/// Runs one discovery + concurrent health-probe pass and atomically swaps `routes`.
pub async fn refresh_once(
    config: &GatewayConfig,
    client: &reqwest::Client,
    api_key: &str,
    routes: &Arc<ArcSwap<RouteTable>>,
) {
    let candidates = scan_candidates(&config.env_dirs, &config.model_config_dirs);
    let timeout = Duration::from_secs(config.probe_timeout_secs);

    let probes = candidates.into_iter().map(|b| async move {
        let ok = probe_backend(client, &b, api_key, timeout).await;
        (b, ok)
    });
    let results = join_all(probes).await;

    let mut next_map: HashMap<String, Backend> = HashMap::new();
    for (backend, healthy) in results {
        if healthy {
            next_map.insert(backend.alias.clone(), backend);
        }
    }

    let prev = routes.load();
    // Log only transitions so steady-state polling stays quiet.
    for (alias, new_b) in &next_map {
        match prev.by_alias.get(alias) {
            None => info!(
                alias = %alias,
                endpoint = %new_b.base_url(),
                served_name = %new_b.served_name,
                profile = %new_b.profile,
                "backend online"
            ),
            Some(old_b) if old_b.host != new_b.host || old_b.port != new_b.port => info!(
                alias = %alias,
                from = %old_b.base_url(),
                to = %new_b.base_url(),
                "backend moved"
            ),
            _ => {}
        }
    }
    for (alias, old_b) in &prev.by_alias {
        if !next_map.contains_key(alias) {
            warn!(
                alias = %alias,
                endpoint = %old_b.base_url(),
                "backend offline"
            );
        }
    }

    routes.store(Arc::new(RouteTable { by_alias: next_map }));
}

pub fn spawn_discovery_loop(
    config: Arc<GatewayConfig>,
    client: reqwest::Client,
    api_key: Arc<String>,
    routes: Arc<ArcSwap<RouteTable>>,
) -> tokio::task::JoinHandle<()> {
    tokio::spawn(async move {
        let mut interval = tokio::time::interval(Duration::from_secs(config.poll_interval_secs.max(1)));
        // First tick fires immediately, but main() already runs an initial refresh before serving.
        interval.tick().await;
        loop {
            interval.tick().await;
            refresh_once(&config, &client, &api_key, &routes).await;
        }
    })
}

/// Helper for tests: check if a file path looks like an env file.
#[allow(dead_code)]
pub fn is_env_file_path(path: &Path) -> bool {
    path.file_name()
        .and_then(|s| s.to_str())
        .and_then(parse_env_filename)
        .is_some()
}
