//! Whoever waits for an answer, as the blocking dispatches see them.

use std::cell::Cell;
use std::time::{Duration, Instant};

use axum::http::HeaderValue;
use axum::response::Response;
use bloomery_substrate::StopFlag;
use hyper::body::Bytes;
use serde_json::Value;
use tokio::sync::{mpsc, oneshot};

use super::stream::{self, Piece};
use crate::queue::{Refused, Ticket, Turn};
use crate::swap_gate::Patience;

/// Sets its flag when dropped: hyper drops the future that makes an answer,
/// or the body being sent, once the connection they are for has ended.
pub(crate) struct Leaving(Option<StopFlag>);

impl Leaving {
    pub(super) fn new(flag: StopFlag) -> Self {
        Leaving(Some(flag))
    }

    /// The answer is on its way, and its body says from now on.
    pub(super) fn answered(mut self) {
        self.0 = None;
    }
}

impl Drop for Leaving {
    fn drop(&mut self) {
        if let Some(flag) = &self.0 {
            flag.stop();
        }
    }
}

/// Takes one answer: a whole one from [`Client::answer`], or a stream that a
/// dispatch began before it returned.
pub(crate) struct Client {
    left: StopFlag,
    is_probe: bool,
    came: Instant,
    /// The request's own limit, for the line and a GPU swap together.
    max_wait: Option<Duration>,
    ticket: Option<Ticket>,
    answer: Cell<Option<oneshot::Sender<Response>>>,
}

impl Client {
    pub(crate) fn new(left: StopFlag, is_probe: bool, answer: oneshot::Sender<Response>) -> Self {
        Client {
            left,
            is_probe,
            came: Instant::now(),
            max_wait: None,
            ticket: None,
            answer: Cell::new(Some(answer)),
        }
    }

    pub(crate) fn with_max_wait(mut self, max_wait: Option<Duration>) -> Self {
        self.max_wait = max_wait;
        self
    }

    /// Gives the request a place in line, for a route that uses the model.
    pub(crate) fn with_ticket(mut self, ticket: Option<Ticket>) -> Self {
        self.ticket = ticket;
        self
    }

    /// Waits until it is this request's turn to use the model.
    pub(crate) fn turn(&self) -> Result<Turn, Refused> {
        match &self.ticket {
            Some(ticket) => ticket.wait(self.max_wait, &self.left),
            None => Ok(Turn::unlimited()),
        }
    }

    /// What ends its wait for a GPU swap, whatever it waited for before.
    pub(crate) fn patience(&self) -> Patience {
        let unwanted = self.ticket.as_ref().map(|t| t.unwanted(&self.left));
        Patience {
            unwanted: unwanted.unwrap_or_else(|| self.left.clone()),
            until: self.max_wait.and_then(|wait| self.came.checked_add(wait)),
        }
    }

    /// The refusal once [`Self::patience`] has ended.
    pub(crate) fn gave_up(&self) -> Refused {
        if self.left.is_stopped() {
            return Refused::Left;
        }
        Refused::TooLate {
            waited: self.came.elapsed(),
        }
    }

    /// Set once the client has left. It ends an inference.
    pub(crate) fn left(&self) -> &StopFlag {
        &self.left
    }

    /// Whether it is the boot probe, by the address it used.
    pub(crate) fn is_probe(&self) -> bool {
        self.is_probe
    }

    /// Sends `response`, unless the answer was streamed.
    pub(crate) fn answer(&self, response: Response) {
        if let Some(answer) = self.answer.take() {
            let _ = answer.send(response);
        }
    }

    /// Answers `200` with server-sent events, and `headers` besides. What
    /// the dispatch returns afterwards is not sent.
    pub(crate) fn stream(&self, headers: &[(&'static str, &'static str)]) -> Events {
        let (send, body) = stream::unbounded(Leaving::new(self.left.clone()));
        let mut response = Response::new(body);
        let head = response.headers_mut();
        for (name, value) in [
            ("content-type", "text/event-stream"),
            ("cache-control", "no-cache"),
        ]
        .iter()
        .chain(headers)
        {
            head.insert(*name, HeaderValue::from_static(value));
        }
        self.answer(response);
        Events {
            send,
            finished: false,
        }
    }
}

/// A stream being written. It never waits for the client: the writer holds
/// the pager, and a client that does not read must not hold it too. A reply
/// is small enough to wait in memory.
pub(crate) struct Events {
    send: mpsc::UnboundedSender<Piece>,
    finished: bool,
}

impl Events {
    pub(crate) fn event(&self, data: &Value) {
        self.line(&data.to_string());
    }

    pub(crate) fn line(&self, data: &str) {
        // A client that left has set the stop flag.
        let _ = self.send.send(Ok(Bytes::from(format!("data: {data}\n\n"))));
    }

    /// Without this the client sees a broken answer and not a whole one.
    pub(crate) fn finish(mut self) {
        self.finished = true;
    }
}

impl Drop for Events {
    fn drop(&mut self) {
        if !self.finished {
            let broke = std::io::Error::other("the answer broke off");
            let _ = self.send.send(Err(broke));
        }
    }
}
