use arc_swap::ArcSwap;
use axum::body::Body;
use axum::extract::{Request, State};
use axum::http::{HeaderMap, HeaderName, HeaderValue, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{any, get};
use axum::{Json, Router};
use bytes::Bytes;
use futures_util::TryStreamExt;
use serde_json::{json, Value};
use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};
use tracing::warn;

use crate::config::GatewayConfig;
use crate::discovery::{Backend, RouteTable};

#[derive(Clone)]
pub struct AppState {
    pub routes: Arc<ArcSwap<RouteTable>>,
    pub client: reqwest::Client,
    pub api_key: Arc<String>,
    pub config: Arc<GatewayConfig>,
}

const HOP_BY_HOP: &[&str] = &[
    "host",
    "content-length",
    "connection",
    "keep-alive",
    "transfer-encoding",
    "upgrade",
    "accept-encoding",
    "proxy-connection",
    "te",
    "trailer",
];

fn is_hop_by_hop(name: &str) -> bool {
    HOP_BY_HOP.iter().any(|h| h.eq_ignore_ascii_case(name))
}

fn check_bearer_auth(headers: &HeaderMap, expected: &str) -> bool {
    let Some(val) = headers.get(http::header::AUTHORIZATION) else {
        return false;
    };
    let Ok(s) = val.to_str() else {
        return false;
    };
    s.strip_prefix("Bearer ").map(|t| t == expected).unwrap_or(false)
}

/// Extracts `"model"` from a JSON request body if present.
pub fn extract_model(body: &[u8]) -> Option<String> {
    if body.is_empty() {
        return None;
    }
    let val: Value = serde_json::from_slice(body).ok()?;
    val.get("model")?.as_str().map(|s| s.to_string())
}

/// Rewrites `model` -> `backend.served_name` and injects missing `chat_template_kwargs`
/// defaults from `config.defaults[alias]`. Returns the original `Bytes` untouched if no
/// mutation is needed.
pub fn prepare_local_body(
    raw: Bytes,
    backend: &Backend,
    config: &GatewayConfig,
) -> Bytes {
    if raw.is_empty() {
        return raw;
    }
    let Ok(mut val) = serde_json::from_slice::<Value>(&raw) else {
        return raw;
    };
    let Some(obj) = val.as_object_mut() else {
        return raw;
    };

    let mut mutated = false;

    if let Some(m) = obj.get("model").and_then(|v| v.as_str()) {
        if m != backend.served_name {
            obj.insert("model".to_string(), Value::String(backend.served_name.clone()));
            mutated = true;
        }
    }

    if let Some(defaults) = config.defaults.get(&backend.alias) {
        if !defaults.chat_template_kwargs.is_empty() {
            let entry = obj
                .entry("chat_template_kwargs".to_string())
                .or_insert_with(|| Value::Object(serde_json::Map::new()));
            if let Some(kwargs_map) = entry.as_object_mut() {
                for (k, v) in &defaults.chat_template_kwargs {
                    if !kwargs_map.contains_key(k) {
                        kwargs_map.insert(k.clone(), v.clone());
                        mutated = true;
                    }
                }
            }
        }
    }

    if !mutated {
        return raw;
    }

    match serde_json::to_vec(&val) {
        Ok(buf) => Bytes::from(buf),
        Err(_) => raw,
    }
}

pub fn openai_router(state: AppState) -> Router {
    Router::new()
        .route("/health", get(health_handler))
        .route("/v1/models", get(list_models_handler))
        .fallback(any(openai_proxy_handler))
        .with_state(state)
}

pub fn anthropic_router(state: AppState) -> Router {
    Router::new()
        .route("/health", get(health_handler))
        .fallback(any(anthropic_proxy_handler))
        .with_state(state)
}

async fn health_handler(State(state): State<AppState>) -> impl IntoResponse {
    let table = state.routes.load();
    Json(json!({
        "status": "ok",
        "models": table.aliases_sorted(),
    }))
}

async fn list_models_handler(
    State(state): State<AppState>,
    headers: HeaderMap,
) -> Response {
    if !check_bearer_auth(&headers, &state.api_key) {
        return (
            StatusCode::UNAUTHORIZED,
            Json(json!({
                "error": {
                    "message": "Invalid API key",
                    "type": "authentication_error",
                }
            })),
        )
            .into_response();
    }

    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let table = state.routes.load();
    let mut aliases = table.aliases_sorted();
    aliases.sort();
    let data: Vec<Value> = aliases
        .into_iter()
        .filter_map(|alias| {
            let b = table.by_alias.get(&alias)?;
            Some(json!({
                "id": b.alias,
                "object": "model",
                "created": now,
                "owned_by": b.profile,
            }))
        })
        .collect();

    Json(json!({
        "object": "list",
        "data": data,
    }))
    .into_response()
}

async fn openai_proxy_handler(
    State(state): State<AppState>,
    req: Request,
) -> Response {
    if !check_bearer_auth(req.headers(), &state.api_key) {
        return (
            StatusCode::UNAUTHORIZED,
            Json(json!({
                "error": {
                    "message": "Invalid API key",
                    "type": "authentication_error",
                }
            })),
        )
            .into_response();
    }

    let method = req.method().clone();
    let path_and_query = req
        .uri()
        .path_and_query()
        .map(|pq| pq.as_str().to_string())
        .unwrap_or_else(|| "/".to_string());
    let req_headers = req.headers().clone();

    let body = match axum::body::to_bytes(req.into_body(), 128 * 1024 * 1024).await {
        Ok(b) => b,
        Err(e) => {
            return (
                StatusCode::BAD_REQUEST,
                Json(json!({
                    "error": {
                        "message": format!("failed to read request body: {}", e),
                        "type": "invalid_request_error",
                    }
                })),
            )
                .into_response();
        }
    };

    let Some(model) = extract_model(&body) else {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({
                "error": {
                    "message": "request JSON must specify a 'model' field",
                    "type": "invalid_request_error",
                }
            })),
        )
            .into_response();
    };

    let table = state.routes.load();
    let Some(backend) = table.resolve(&model).cloned() else {
        return (
            StatusCode::NOT_FOUND,
            Json(json!({
                "error": {
                    "message": format!(
                        "model '{}' is not currently live; available: {:?}",
                        model,
                        table.aliases_sorted()
                    ),
                    "type": "invalid_request_error",
                }
            })),
        )
            .into_response();
    };

    let out_body = prepare_local_body(body, &backend, &state.config);
    let url = format!("{}{}", backend.base_url(), path_and_query);
    forward_stream(
        &state.client,
        method,
        &url,
        &req_headers,
        out_body,
        Some(&state.api_key),
        Duration::from_secs(state.config.request_timeout_secs),
    )
    .await
}

async fn anthropic_proxy_handler(
    State(state): State<AppState>,
    req: Request,
) -> Response {
    let method = req.method().clone();
    let path = req.uri().path().to_string();
    let path_and_query = req
        .uri()
        .path_and_query()
        .map(|pq| pq.as_str().to_string())
        .unwrap_or_else(|| "/".to_string());
    let req_headers = req.headers().clone();

    let body = match axum::body::to_bytes(req.into_body(), 128 * 1024 * 1024).await {
        Ok(b) => b,
        Err(e) => {
            return (
                StatusCode::BAD_REQUEST,
                Json(json!({
                    "type": "error",
                    "error": {
                        "type": "invalid_request_error",
                        "message": format!("failed to read request body: {}", e),
                    }
                })),
            )
                .into_response();
        }
    };

    let model = extract_model(&body);
    let table = state.routes.load();
    let local_backend = model
        .as_deref()
        .and_then(|m| table.resolve(m))
        .cloned();

    if let Some(backend) = local_backend {
        if path.ends_with("/count_tokens") {
            let est = (body.len() / 4).max(1);
            return Json(json!({ "input_tokens": est })).into_response();
        }
        let out_body = prepare_local_body(body, &backend, &state.config);
        let url = format!("{}{}", backend.base_url(), path_and_query);
        return forward_stream(
            &state.client,
            method,
            &url,
            &req_headers,
            out_body,
            Some(&state.api_key),
            Duration::from_secs(state.config.request_timeout_secs),
        )
        .await;
    }

    // Real Claude models: pass through verbatim with original OAuth / anthropic-beta headers.
    let upstream = state.config.anthropic_upstream.trim_end_matches('/');
    let url = format!("{}{}", upstream, path_and_query);
    forward_stream(
        &state.client,
        method,
        &url,
        &req_headers,
        body,
        None,
        Duration::from_secs(state.config.request_timeout_secs),
    )
    .await
}

async fn forward_stream(
    client: &reqwest::Client,
    method: http::Method,
    url: &str,
    req_headers: &HeaderMap,
    body: Bytes,
    override_bearer: Option<&str>,
    timeout: Duration,
) -> Response {
    let mut rb = client.request(method, url).timeout(timeout);

    for (name, value) in req_headers {
        let name_str = name.as_str();
        if is_hop_by_hop(name_str) {
            continue;
        }
        if override_bearer.is_some() && name_str.eq_ignore_ascii_case("authorization") {
            continue;
        }
        rb = rb.header(name, value);
    }

    if let Some(key) = override_bearer {
        rb = rb.bearer_auth(key);
    }

    if !body.is_empty() {
        rb = rb.body(body);
    }

    let upstream_resp = match rb.send().await {
        Ok(r) => r,
        Err(e) => {
            warn!(url = %url, error = %e, "upstream request failed");
            return (
                StatusCode::BAD_GATEWAY,
                Json(json!({
                    "type": "error",
                    "error": {
                        "type": "proxy_error",
                        "message": format!("upstream {} error: {}", url, e),
                    }
                })),
            )
                .into_response();
        }
    };

    let status = upstream_resp.status();
    let mut resp_builder = Response::builder().status(status);
    if let Some(headers_mut) = resp_builder.headers_mut() {
        for (name, value) in upstream_resp.headers() {
            if is_hop_by_hop(name.as_str()) {
                continue;
            }
            if let (Ok(hn), Ok(hv)) = (
                HeaderName::from_bytes(name.as_str().as_bytes()),
                HeaderValue::from_bytes(value.as_bytes()),
            ) {
                headers_mut.append(hn, hv);
            }
        }
    }

    let stream = upstream_resp
        .bytes_stream()
        .map_err(std::io::Error::other);

    resp_builder
        .body(Body::from_stream(stream))
        .unwrap_or_else(|_| StatusCode::INTERNAL_SERVER_ERROR.into_response())
}
