use arc_swap::ArcSwap;
use clap::Parser;
use infer_gw::config::{load_api_key, GatewayConfig};
use infer_gw::discovery::{refresh_once, spawn_discovery_loop, RouteTable};
use infer_gw::proxy::{anthropic_router, openai_router, AppState};
use std::os::unix::fs::PermissionsExt;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;
use tokio::net::{TcpListener, UnixListener};
use tracing::{error, info};

#[derive(Parser, Debug)]
#[command(name = "infer-gw", about = "Low-latency Rust OpenAI + Anthropic inference gateway")]
struct Cli {
    /// Path to gateway.toml
    #[arg(short, long, env = "INFER_GW_CONFIG")]
    config: Option<PathBuf>,

    /// Override OpenAI TCP bind address (e.g. 127.0.0.1:4000)
    #[arg(long, env = "INFER_GW_OPENAI_BIND")]
    openai_bind: Option<String>,

    /// Optional 0600 Unix socket path for OpenAI API
    #[arg(long, env = "INFER_GW_OPENAI_UNIX_SOCKET")]
    openai_unix_socket: Option<PathBuf>,

    /// Override Anthropic TCP bind address (e.g. 127.0.0.1:8789)
    #[arg(long, env = "INFER_GW_ANTHROPIC_BIND")]
    anthropic_bind: Option<String>,

    /// Disable the OpenAI listener
    #[arg(long)]
    no_openai: bool,

    /// Disable the Anthropic passthrough/local router listener
    #[arg(long)]
    no_anthropic: bool,

    /// Validate config + API key + run one discovery pass and exit
    #[arg(long)]
    check: bool,
}

async fn shutdown_signal() {
    let ctrl_c = async {
        let _ = tokio::signal::ctrl_c().await;
    };
    let terminate = async {
        if let Ok(mut sig) = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()) {
            sig.recv().await;
        }
    };
    tokio::select! {
        _ = ctrl_c => {},
        _ = terminate => {},
    }
    info!("shutdown signal received");
}

#[tokio::main]
async fn main() {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("infer_gw=info")),
        )
        .init();

    let cli = Cli::parse();
    let mut cfg = match GatewayConfig::load(cli.config.as_deref()) {
        Ok(c) => c,
        Err(e) => {
            error!("{}", e);
            std::process::exit(2);
        }
    };

    if let Some(bind) = cli.openai_bind {
        cfg.openai_bind = Some(bind);
    }
    if let Some(sock) = cli.openai_unix_socket {
        cfg.openai_unix_socket = Some(sock);
    }
    if let Some(bind) = cli.anthropic_bind {
        cfg.anthropic_bind = Some(bind);
    }
    if cli.no_openai {
        cfg.openai_bind = None;
        cfg.openai_unix_socket = None;
    }
    if cli.no_anthropic {
        cfg.anthropic_bind = None;
    }

    let api_key = match load_api_key(&cfg.api_key_file) {
        Ok(k) => Arc::new(k),
        Err(e) => {
            error!("{}", e);
            std::process::exit(2);
        }
    };

    let client = reqwest::Client::builder()
        .pool_idle_timeout(Duration::from_secs(90))
        .pool_max_idle_per_host(32)
        .connect_timeout(Duration::from_secs(10))
        .no_gzip()
        .no_brotli()
        .no_deflate()
        .build()
        .expect("failed to build reqwest client");

    let routes = Arc::new(ArcSwap::from_pointee(RouteTable::default()));
    refresh_once(&cfg, &client, &api_key, &routes).await;

    if cli.check {
        let table = routes.load();
        info!(models = ?table.aliases_sorted(), "check passed");
        return;
    }

    let cfg = Arc::new(cfg);
    let _discovery_task = spawn_discovery_loop(
        Arc::clone(&cfg),
        client.clone(),
        Arc::clone(&api_key),
        Arc::clone(&routes),
    );

    let state = AppState {
        routes,
        client,
        api_key,
        config: Arc::clone(&cfg),
    };

    let mut handles = Vec::new();

    if let Some(bind) = &cfg.openai_bind {
        let listener = TcpListener::bind(bind)
            .await
            .unwrap_or_else(|e| panic!("failed to bind OpenAI TCP {}: {}", bind, e));
        info!(addr = %bind, "OpenAI gateway listening");
        let app = openai_router(state.clone());
        handles.push(tokio::spawn(async move {
            let _ = axum::serve(listener, app)
                .with_graceful_shutdown(shutdown_signal())
                .await;
        }));
    }

    let unix_sock_cleanup = cfg.openai_unix_socket.clone();
    if let Some(sock_path) = &cfg.openai_unix_socket {
        let _ = std::fs::remove_file(sock_path);
        if let Some(parent) = sock_path.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        let listener = UnixListener::bind(sock_path)
            .unwrap_or_else(|e| panic!("failed to bind Unix socket {}: {}", sock_path.display(), e));
        std::fs::set_permissions(sock_path, std::fs::Permissions::from_mode(0o600))
            .unwrap_or_else(|e| panic!("failed to chmod 0600 {}: {}", sock_path.display(), e));
        info!(socket = %sock_path.display(), "OpenAI gateway listening on 0600 Unix socket");
        let app = openai_router(state.clone());
        handles.push(tokio::spawn(async move {
            let _ = axum::serve(listener, app)
                .with_graceful_shutdown(shutdown_signal())
                .await;
        }));
    }

    if let Some(bind) = &cfg.anthropic_bind {
        let listener = TcpListener::bind(bind)
            .await
            .unwrap_or_else(|e| panic!("failed to bind Anthropic TCP {}: {}", bind, e));
        info!(
            addr = %bind,
            upstream = %cfg.anthropic_upstream,
            "Anthropic gateway listening"
        );
        let app = anthropic_router(state.clone());
        handles.push(tokio::spawn(async move {
            let _ = axum::serve(listener, app)
                .with_graceful_shutdown(shutdown_signal())
                .await;
        }));
    }

    if handles.is_empty() {
        error!("no listeners configured");
        std::process::exit(2);
    }

    for h in handles {
        let _ = h.await;
    }

    if let Some(sock_path) = unix_sock_cleanup {
        let _ = std::fs::remove_file(sock_path);
    }
}
