//! Channel-backed HTTP body: one producer task feeds frames, the server drains.
use std::pin::Pin;
use std::task::{Context, Poll};

use bytes::Bytes;
use http_body::Body;
use tokio::sync::mpsc;

pub struct Chan {
    rx: mpsc::Receiver<Bytes>,
}

impl Chan {
    pub fn new(rx: mpsc::Receiver<Bytes>) -> Self {
        Self { rx }
    }
}

impl Body for Chan {
    type Data = Bytes;
    type Error = std::convert::Infallible;

    fn poll_frame(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Result<hyper::body::Frame<Bytes>, Self::Error>>> {
        match self.get_mut().rx.poll_recv(cx) {
            Poll::Ready(Some(bytes)) => Poll::Ready(Some(Ok(hyper::body::Frame::data(bytes)))),
            Poll::Ready(None) => Poll::Ready(None),
            Poll::Pending => Poll::Pending,
        }
    }
}

/// A single-shot JSON/HTML body.
pub fn one_shot(text: String) -> Chan {
    from_bytes(Bytes::from(text))
}

/// A single-shot binary body (static assets).
pub fn from_bytes(bytes: Bytes) -> Chan {
    let (tx, rx) = mpsc::channel(1);
    let _ = tx.try_send(bytes);
    Chan::new(rx)
}
