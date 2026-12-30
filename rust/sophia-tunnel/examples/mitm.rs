//! TLS MITM capture proxy for debugging the frp control channel.
//!
//!   frpc (plain TCP) -> this proxy -> frps (TLS)
//!
//! Logs decrypted plaintext bytes in both directions. Run frpc against the
//! proxy with `transport.tls.enable = false`.
//!
//! Usage: cargo run --release -p sophia-tunnel --example mitm -- 7503 127.0.0.1:7500

use std::sync::Arc;
use std::time::Duration;

use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let listen_port: u16 = args.get(0).and_then(|s| s.parse().ok()).unwrap_or(7503);
    let target = args.get(1).cloned().unwrap_or_else(|| "127.0.0.1:7500".into());

    let listener = tokio::net::TcpListener::bind(("127.0.0.1", listen_port)).await?;
    eprintln!("mitm listening on 127.0.0.1:{listen_port} -> {target} (plaintext downstream)");

    let (downstream, peer) = listener.accept().await?;
    eprintln!("[mitm] downstream connected from {peer}");
    if let Err(e) = handle(downstream, &target).await {
        eprintln!("mitm error: {e:#}");
    }
    Ok(())
}

async fn handle(downstream: tokio::net::TcpStream, target: &str) -> anyhow::Result<()> {
    // Upstream: TLS client to frps (self-signed cert -> skip verification).
    let upstream = tokio::net::TcpStream::connect(target).await?;
    let provider = Arc::new(rustls::crypto::ring::default_provider());
    let mut client_cfg = rustls::ClientConfig::builder_with_provider(provider)
        .with_protocol_versions(&[&rustls::version::TLS13, &rustls::version::TLS12])?
        .dangerous()
        .with_custom_certificate_verifier(Arc::new(NoVerify))
        .with_no_client_auth();
    client_cfg.alpn_protocols = vec![];
    let host = target
        .rsplit_once(':')
        .map(|(h, _)| h.to_string())
        .unwrap_or_else(|| target.to_string());
    let name = rustls::pki_types::ServerName::try_from(host)?;
    let connector = tokio_rustls::TlsConnector::from(Arc::new(client_cfg));
    let mut up = connector.connect(name, upstream).await?;
    eprintln!("[mitm] upstream TLS ok -> {target}");

    let mut down = downstream;

    // Pump both directions, logging plaintext bytes.
    let (mut dr, mut dw) = tokio::io::split(down);
    let (mut ur, mut uw) = tokio::io::split(up);

    let t1 = tokio::spawn(async move {
        let mut buf = vec![0u8; 65536];
        loop {
            match dr.read(&mut buf).await {
                Ok(0) | Err(_) => break,
                Ok(n) => {
                    log("C->S", &buf[..n.min(1024)]);
                    if uw.write_all(&buf[..n]).await.is_err() {
                        break;
                    }
                }
            }
        }
        let _ = uw.shutdown().await;
    });
    let t2 = tokio::spawn(async move {
        let mut buf = vec![0u8; 65536];
        loop {
            match ur.read(&mut buf).await {
                Ok(0) | Err(_) => break,
                Ok(n) => {
                    log("S->C", &buf[..n.min(1024)]);
                    if dw.write_all(&buf[..n]).await.is_err() {
                        break;
                    }
                }
            }
        }
    });
    let _ = tokio::join!(t1, t2);
    Ok(())
}

fn log(dir: &str, data: &[u8]) {
    let hex: Vec<String> = data.iter().map(|b| format!("{b:02x}")).collect();
    eprintln!("[mitm {dir} +{}] {}", data.len(), hex.join(" "));
}

#[derive(Debug)]
struct NoVerify;

impl rustls::client::danger::ServerCertVerifier for NoVerify {
    fn verify_server_cert(
        &self,
        _end_entity: &rustls::pki_types::CertificateDer<'_>,
        _intermediates: &[rustls::pki_types::CertificateDer<'_>],
        _server_name: &rustls::pki_types::ServerName<'_>,
        _ocsp_response: &[u8],
        _now: rustls::pki_types::UnixTime,
    ) -> Result<rustls::client::danger::ServerCertVerified, rustls::Error> {
        Ok(rustls::client::danger::ServerCertVerified::assertion())
    }

    fn verify_tls12_signature(
        &self,
        _message: &[u8],
        _cert: &rustls::pki_types::CertificateDer<'_>,
        _dss: &rustls::DigitallySignedStruct,
    ) -> Result<rustls::client::danger::HandshakeSignatureValid, rustls::Error> {
        Ok(rustls::client::danger::HandshakeSignatureValid::assertion())
    }

    fn verify_tls13_signature(
        &self,
        _message: &[u8],
        _cert: &rustls::pki_types::CertificateDer<'_>,
        _dss: &rustls::DigitallySignedStruct,
    ) -> Result<rustls::client::danger::HandshakeSignatureValid, rustls::Error> {
        Ok(rustls::client::danger::HandshakeSignatureValid::assertion())
    }

    fn supported_verify_schemes(&self) -> Vec<rustls::SignatureScheme> {
        use rustls::SignatureScheme::*;
        vec![
            ECDSA_NISTP256_SHA256,
            ECDSA_NISTP384_SHA384,
            ED25519,
            RSA_PSS_SHA256,
            RSA_PKCS1_SHA256,
        ]
    }
}