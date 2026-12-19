//! ACME (TLS-ALPN-01) certificate management and the rustls acceptor.
//!
//! One [`setup`] call: builds the ACME state from configured domains,
//! spawns the renewal driver task, and returns a `TlsAcceptor` plus the
//! driver handle for shutdown.

use crate::config::Config;

/// Build the ACME state, spawn the renewal driver, return the acceptor.
pub async fn setup(
    cfg: &Config,
) -> anyhow::Result<(
    tokio_rustls::TlsAcceptor,
    tokio::task::JoinHandle<()>,
)> {
    let domains: Vec<String> = cfg.domains().into_iter().map(str::to_string).collect();
    anyhow::ensure!(!domains.is_empty(), "no domains configured for ACME");

    let acme = rustls_acme::AcmeConfig::new(domains.clone())
        .contact([format!("mailto:{}", cfg.acme.email)])
        .cache(rustls_acme::caches::DirCache::new(cfg.acme.cache_dir.clone()))
        .directory_lets_encrypt(cfg.acme.production);

    let state = acme.state();

    // Regular-connection TLS config: advertise h2 + http/1.1 via ALPN.
    // (The acme-tls/1 challenge protocol is handled inside rustls-acme.)
    let mut rustls_cfg = state.default_rustls_config();
    let cfg_mut = std::sync::Arc::get_mut(&mut rustls_cfg)
        .ok_or_else(|| anyhow::anyhow!("acme rustls config arc is shared"))?;
    cfg_mut.alpn_protocols = vec![b"h2".to_vec(), b"http/1.1".to_vec()];
    let acceptor = tokio_rustls::TlsAcceptor::from(rustls_cfg);

    let driver = tokio::spawn(async move {
        use futures::StreamExt;
        let mut state = state;
        loop {
            match state.next().await {
                Some(Ok(ev)) => tracing::info!(?ev, "acme event"),
                Some(Err(e)) => tracing::warn!(?e, "acme error"),
                None => break,
            }
        }
    });

    Ok((acceptor, driver))
}