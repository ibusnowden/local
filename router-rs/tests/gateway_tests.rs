use arc_swap::ArcSwap;
use axum::body::Body;
use axum::extract::Request;
use axum::http::StatusCode;
use axum::response::Response;
use axum::routing::{get, post};
use axum::{Json, Router};
use bytes::Bytes;
use futures_util::stream;
use infer_gw::config::{GatewayConfig, ModelDefaults};
use infer_gw::discovery::{
    is_wire_skipped, parse_env_file, parse_env_filename, refresh_once, Backend, RouteTable,
};
use infer_gw::proxy::{anthropic_router, openai_router, prepare_local_body, AppState};
use serde_json::{json, Value};
use std::collections::HashMap;
use std::fs;
use std::sync::Arc;
use tokio::net::TcpListener;

const TEST_KEY: &str = "test-local-api-key-0123456789abcdef";

#[test]
fn test_parse_env_filename() {
    assert_eq!(
        parse_env_filename("current-glm-5.3-flash-llamacpp.env"),
        Some(("glm-5.3-flash".to_string(), "llamacpp".to_string()))
    );
    assert_eq!(
        parse_env_filename("current-qwen3.8-27b-vllm.env"),
        Some(("qwen3.8-27b".to_string(), "vllm".to_string()))
    );
    assert_eq!(parse_env_filename("slurm-12345.out"), None);
    assert_eq!(parse_env_filename("current-.env"), None);
}

#[test]
fn test_parse_env_file_and_wire_skip() {
    let raw = r#"
# comment
LLAMACPP_ALIAS=glm-5.3-flash
LLAMACPP_SERVED_NAME='glm-5.3-flash'
LLAMACPP_HOST=itiger06
LLAMACPP_PORT=8013
OPENAI_BASE_URL=http://itiger06:8013/v1
"#;
    let map = parse_env_file(raw);
    assert_eq!(map.get("LLAMACPP_HOST").map(String::as_str), Some("itiger06"));
    assert_eq!(map.get("LLAMACPP_PORT").map(String::as_str), Some("8013"));
    assert_eq!(
        map.get("LLAMACPP_SERVED_NAME").map(String::as_str),
        Some("glm-5.3-flash")
    );

    let tmp = tempfile::tempdir().unwrap();
    fs::write(
        tmp.path().join("skipped-model.sh"),
        "PORT=8012\nWIRE_SKIP=1 # retired\n",
    )
    .unwrap();
    fs::write(tmp.path().join("live-model.sh"), "PORT=8013\nWIRE_SKIP=0\n").unwrap();

    let dirs = vec![tmp.path().to_path_buf()];
    assert!(is_wire_skipped("skipped-model", &dirs));
    assert!(!is_wire_skipped("live-model", &dirs));
    assert!(!is_wire_skipped("unknown-model", &dirs));
}

#[test]
fn test_prepare_local_body_injects_defaults_and_preserves_overrides() {
    let mut defaults = HashMap::new();
    let mut kwargs = HashMap::new();
    kwargs.insert("reasoning_effort".to_string(), json!("low"));
    kwargs.insert("clear_thinking".to_string(), json!(true));
    defaults.insert(
        "glm-5.3-flash".to_string(),
        ModelDefaults {
            chat_template_kwargs: kwargs,
        },
    );
    let cfg = GatewayConfig {
        defaults,
        ..Default::default()
    };
    let backend = Backend {
        alias: "glm-5.3-flash".to_string(),
        served_name: "glm-served".to_string(),
        profile: "llamacpp".to_string(),
        host: "127.0.0.1".to_string(),
        port: 8013,
        ctx_per_slot: Some(409600),
        job_id: None,
    };

    // Case 1: missing chat_template_kwargs -> both injected, model rewritten
    let body = Bytes::from(
        serde_json::to_vec(&json!({
            "model": "glm-5.3-flash",
            "messages": [{"role": "user", "content": "hi"}]
        }))
        .unwrap(),
    );
    let out: Value = serde_json::from_slice(&prepare_local_body(body, &backend, &cfg)).unwrap();
    assert_eq!(out["model"], "glm-served");
    assert_eq!(out["chat_template_kwargs"]["reasoning_effort"], "low");
    assert_eq!(out["chat_template_kwargs"]["clear_thinking"], true);

    // Case 2: caller sets reasoning_effort=high -> preserved, clear_thinking still filled
    let body2 = Bytes::from(
        serde_json::to_vec(&json!({
            "model": "glm-5.3-flash",
            "chat_template_kwargs": {"reasoning_effort": "high"}
        }))
        .unwrap(),
    );
    let out2: Value = serde_json::from_slice(&prepare_local_body(body2, &backend, &cfg)).unwrap();
    assert_eq!(out2["chat_template_kwargs"]["reasoning_effort"], "high");
    assert_eq!(out2["chat_template_kwargs"]["clear_thinking"], true);
}

async fn spawn_mock_backend(tag: &'static str) -> u16 {
    let app = Router::new()
        .route(
            "/v1/models",
            get(move || async move {
                Json(json!({
                    "object": "list",
                    "data": [{"id": "served-mock", "object": "model"}]
                }))
            }),
        )
        .route(
            "/v1/chat/completions",
            post(move |req: Request| async move {
                let auth = req
                    .headers()
                    .get("authorization")
                    .and_then(|v| v.to_str().ok())
                    .unwrap_or("")
                    .to_string();
                let body = axum::body::to_bytes(req.into_body(), 1024 * 1024)
                    .await
                    .unwrap();
                let val: Value = serde_json::from_slice(&body).unwrap();
                let chunk1 = format!(
                    "data: {}\n\n",
                    json!({
                        "backend": tag,
                        "auth_ok": auth == format!("Bearer {}", TEST_KEY),
                        "model": val["model"],
                        "effort": val["chat_template_kwargs"]["reasoning_effort"],
                    })
                );
                let chunk2 = "data: [DONE]\n\n".to_string();
                let s = stream::iter(vec![
                    Ok::<Bytes, std::io::Error>(Bytes::from(chunk1)),
                    Ok::<Bytes, std::io::Error>(Bytes::from(chunk2)),
                ]);
                Response::builder()
                    .status(StatusCode::OK)
                    .header("content-type", "text/event-stream")
                    .body(Body::from_stream(s))
                    .unwrap()
            }),
        )
        .route(
            "/v1/messages",
            post(move |req: Request| async move {
                let body = axum::body::to_bytes(req.into_body(), 1024 * 1024)
                    .await
                    .unwrap();
                let val: Value = serde_json::from_slice(&body).unwrap();
                Json(json!({
                    "backend": tag,
                    "model": val["model"],
                    "content": [{"type": "text", "text": "hello from mock"}]
                }))
            }),
        );

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    port
}

#[tokio::test]
async fn test_end_to_end_discovery_streaming_and_hotswap() {
    let port_a = spawn_mock_backend("node-a").await;
    let port_b = spawn_mock_backend("node-b").await;

    let env_dir = tempfile::tempdir().unwrap();
    let cfg_dir = tempfile::tempdir().unwrap();

    // Write live env file pointing to node-a
    let env_path = env_dir.path().join("current-glm-5.3-flash-llamacpp.env");
    fs::write(
        &env_path,
        format!(
            "LLAMACPP_HOST=127.0.0.1\nLLAMACPP_PORT={}\nLLAMACPP_SERVED_NAME=served-mock\n",
            port_a
        ),
    )
    .unwrap();

    // Write a WIRE_SKIP=1 model that must NOT be exposed
    fs::write(
        env_dir.path().join("current-retired-llamacpp.env"),
        format!("LLAMACPP_HOST=127.0.0.1\nLLAMACPP_PORT={}\n", port_a),
    )
    .unwrap();
    fs::write(cfg_dir.path().join("retired.sh"), "WIRE_SKIP=1\n").unwrap();

    let mut defaults = HashMap::new();
    let mut kwargs = HashMap::new();
    kwargs.insert("reasoning_effort".to_string(), json!("low"));
    defaults.insert(
        "glm-5.3-flash".to_string(),
        ModelDefaults {
            chat_template_kwargs: kwargs,
        },
    );

    let cfg = Arc::new(GatewayConfig {
        env_dirs: vec![env_dir.path().to_path_buf()],
        model_config_dirs: vec![cfg_dir.path().to_path_buf()],
        defaults,
        ..Default::default()
    });

    let client = reqwest::Client::builder()
        .no_gzip()
        .no_brotli()
        .no_deflate()
        .build()
        .unwrap();
    let routes = Arc::new(ArcSwap::from_pointee(RouteTable::default()));
    refresh_once(&cfg, &client, TEST_KEY, &routes).await;

    assert_eq!(routes.load().aliases_sorted(), vec!["glm-5.3-flash".to_string()]);

    let state = AppState {
        routes: Arc::clone(&routes),
        client: client.clone(),
        api_key: Arc::new(TEST_KEY.to_string()),
        config: Arc::clone(&cfg),
    };

    // Start OpenAI + Anthropic listeners on ephemeral ports
    let oa_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let oa_port = oa_listener.local_addr().unwrap().port();
    let oa_app = openai_router(state.clone());
    tokio::spawn(async move {
        let _ = axum::serve(oa_listener, oa_app).await;
    });

    let an_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let an_port = an_listener.local_addr().unwrap().port();
    let an_app = anthropic_router(state.clone());
    tokio::spawn(async move {
        let _ = axum::serve(an_listener, an_app).await;
    });

    // 1. Unauthorized OpenAI request -> 401
    let unauth = client
        .get(format!("http://127.0.0.1:{}/v1/models", oa_port))
        .send()
        .await
        .unwrap();
    assert_eq!(unauth.status(), StatusCode::UNAUTHORIZED);

    // 2. Authorized /v1/models
    let models_bytes = client
        .get(format!("http://127.0.0.1:{}/v1/models", oa_port))
        .bearer_auth(TEST_KEY)
        .send()
        .await
        .unwrap()
        .bytes()
        .await
        .unwrap();
    let models_resp: Value = serde_json::from_slice(&models_bytes).unwrap();
    assert_eq!(models_resp["data"][0]["id"], "glm-5.3-flash");

    // 3. Streaming /v1/chat/completions to node-a with injected default
    let sse = client
        .post(format!("http://127.0.0.1:{}/v1/chat/completions", oa_port))
        .bearer_auth(TEST_KEY)
        .header("content-type", "application/json")
        .body(
            serde_json::to_vec(&json!({
                "model": "glm-5.3-flash",
                "stream": true,
                "messages": [{"role": "user", "content": "ping"}]
            }))
            .unwrap(),
        )
        .send()
        .await
        .unwrap()
        .text()
        .await
        .unwrap();
    assert!(sse.contains("\"backend\":\"node-a\""), "sse={}", sse);
    assert!(sse.contains("\"auth_ok\":true"), "sse={}", sse);
    assert!(sse.contains("\"model\":\"served-mock\""), "sse={}", sse);
    assert!(sse.contains("\"effort\":\"low\""), "sse={}", sse);
    assert!(sse.contains("[DONE]"), "sse={}", sse);

    // 4. Anthropic local /v1/messages and /count_tokens
    let cnt_bytes = client
        .post(format!("http://127.0.0.1:{}/v1/messages/count_tokens", an_port))
        .header("content-type", "application/json")
        .body(
            serde_json::to_vec(&json!({"model": "glm-5.3-flash", "messages": [{"role": "user", "content": "hello world"}]}))
                .unwrap(),
        )
        .send()
        .await
        .unwrap()
        .bytes()
        .await
        .unwrap();
    let cnt: Value = serde_json::from_slice(&cnt_bytes).unwrap();
    assert!(cnt["input_tokens"].as_u64().unwrap() >= 1);

    let msg_bytes = client
        .post(format!("http://127.0.0.1:{}/v1/messages", an_port))
        .header("content-type", "application/json")
        .body(
            serde_json::to_vec(&json!({"model": "glm-5.3-flash", "messages": [{"role": "user", "content": "hi"}]}))
                .unwrap(),
        )
        .send()
        .await
        .unwrap()
        .bytes()
        .await
        .unwrap();
    let msg: Value = serde_json::from_slice(&msg_bytes).unwrap();
    assert_eq!(msg["backend"], "node-a");
    assert_eq!(msg["model"], "served-mock");

    // 5. Simulate SLURM resubmitting job to node-b -> zero-downtime hot-swap
    fs::write(
        &env_path,
        format!(
            "LLAMACPP_HOST=127.0.0.1\nLLAMACPP_PORT={}\nLLAMACPP_SERVED_NAME=served-mock\n",
            port_b
        ),
    )
    .unwrap();
    refresh_once(&cfg, &client, TEST_KEY, &routes).await;

    let sse_b = client
        .post(format!("http://127.0.0.1:{}/v1/chat/completions", oa_port))
        .bearer_auth(TEST_KEY)
        .header("content-type", "application/json")
        .body(
            serde_json::to_vec(&json!({
                "model": "glm-5.3-flash",
                "stream": true,
                "messages": [{"role": "user", "content": "ping"}]
            }))
            .unwrap(),
        )
        .send()
        .await
        .unwrap()
        .text()
        .await
        .unwrap();
    assert!(sse_b.contains("\"backend\":\"node-b\""), "sse_b={}", sse_b);
}
