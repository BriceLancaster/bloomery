//! An answer's body that is written while it is sent.

use std::io;
use std::pin::Pin;
use std::task::{ready, Context, Poll};

use axum::body::Body;
use hyper::body::{Bytes, Frame};
use tokio::sync::mpsc;

use super::client::Leaving;

pub(super) type Piece = io::Result<Bytes>;

/// The writing end. Dropping it ends the body.
pub(crate) struct Pieces(mpsc::Sender<Piece>);

/// The client is not there any more.
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct ClientLeft;

/// A body, and what writes it.
pub(crate) fn body() -> (Pieces, Body) {
    let (send, receive) = mpsc::channel(1);
    (Pieces(send), Body::new(Receiver(receive)))
}

/// A body whose writer never waits. `leaving` goes when the body does.
pub(super) fn unbounded(leaving: Leaving) -> (mpsc::UnboundedSender<Piece>, Body) {
    let (send, receive) = mpsc::unbounded_channel();
    let body = Unbounded {
        receive,
        _leaving: leaving,
    };
    (send, Body::new(body))
}

impl Pieces {
    /// Waits while the client is slower than the pieces come.
    pub(crate) async fn send(&self, piece: Bytes) -> Result<(), ClientLeft> {
        self.0.send(Ok(piece)).await.map_err(|_| ClientLeft)
    }

    /// Returns once the client has left.
    pub(crate) async fn closed(&self) {
        self.0.closed().await;
    }

    /// Ends the connection instead of the body, so the client can tell it
    /// from a whole answer.
    pub(crate) async fn break_off(self, why: &str) {
        // The error drops what is not written yet, so the pieces before it
        // get a moment to go out.
        tokio::time::sleep(std::time::Duration::from_millis(50)).await;
        let _ = self.0.send(Err(io::Error::other(why.to_string()))).await;
    }
}

struct Receiver(mpsc::Receiver<Piece>);

impl hyper::body::Body for Receiver {
    type Data = Bytes;
    type Error = io::Error;

    fn poll_frame(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
    ) -> Poll<Option<io::Result<Frame<Bytes>>>> {
        let piece = ready!(self.0.poll_recv(cx));
        Poll::Ready(piece.map(|piece| piece.map(Frame::data)))
    }
}

struct Unbounded {
    receive: mpsc::UnboundedReceiver<Piece>,
    _leaving: Leaving,
}

impl hyper::body::Body for Unbounded {
    type Data = Bytes;
    type Error = io::Error;

    fn poll_frame(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
    ) -> Poll<Option<io::Result<Frame<Bytes>>>> {
        let piece = ready!(self.receive.poll_recv(cx));
        Poll::Ready(piece.map(|piece| piece.map(Frame::data)))
    }
}
