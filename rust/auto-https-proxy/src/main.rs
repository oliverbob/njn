//! auto-https-proxy entrypoint: config, ACME certificates, HTTP->HTTPS
//! redirector, HTTPS reverse proxy, graceful shutdown.

use std::time::Duration;

use anyhow::{Context, Result};
use tokio::net::TcpListener;
use tracing::info;

#[tokio::main]
async fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info")),
        )
        .init();

    let config_path = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "config.toml".to_string());
    let cfg = auto_https_proxy::config::Config::load(std::path::Path::new(&config_path))
        .with_context(|| format!("loading {config_path}"))?;
    info!(routes = cfg.routes.len(), production = cfg.acme.production, "config loaded");

    let state = auto_https_proxy::proxy::build_state(cfg);
    let (acceptor, acme_driver) = auto_https_proxy::tls::setup(&state.cfg).await?;

    let http_addr = format!("0.0.0.0:{}", state.cfg.server.http_port);
    let https_addr = format!("0.0.0.0:{}", state.cfg.server.https_port);
    let http_listener = TcpListener::bind(&format!("0.0.0.0:{}", state.cfg.server.http_port)).await?;
    let https_listener = TcpListener::bind(&https_addr).await?;
    info!(%http_addr, "HTTP redirector listening");
    info!(%https_addr, "HTTPS proxy listening");

    let stats = state.stats.clone();
    let http_task = tokio::spawn(auto_https_proxy::redirect::serve(http_listener, stats));
    let https_task = tokio::spawn(auto_https_proxy::proxy::serve_tls(
        https_listener,
        state.clone(),
        acceptor,
    ));

    // Graceful shutdown: stop accepting, then drain in-flight connections
    // for up to 10 seconds.
    let sig = tokio::select! {
        _ = tokio::signal::ctrl_c() => "SIGINT",
        _ = terminate() => "SIGTERM",
    };
    info!(sig, "shutdown signal received; draining up to 10s");
    http_task.abort();
    https_task.abort();
    acme_driver.abort();

    let deadline = tokio::time::sleep(Duration::from_secs(10));
    tokio::select! {
        _ = drain(&state) => info!("drained cleanly"),
        _ = deadline => tracing::warn!("drain timeout; exiting with in-flight requests"),
    }
    Ok(())
}

#[cfg(unix)]
async fn terminate() {
    use tokio::signal::unix::{SignalKind, signal};
    if let Ok(mut sig) = signal(SignalKind::terminate()) {
        sig.recv().await;
    } else {
        std::future::pending::<()>().await;
    }
}

#[cfg(not(unix))]
async fn terminate() {
    std::future::pending::<()>().await;
}

async fn drain(state: &auto_https_proxy::proxy::ProxyState) {
    loop {
        if state.stats.active_connections.load(std::sync::atomic::Ordering::Relaxed) == 0 {
            return;
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
}