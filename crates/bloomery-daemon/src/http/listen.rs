//! Accepting connections, and the limits on what one client can hold.
//!
//! `axum::serve` has no setting for a head that never ends or for how many
//! connections may be open, so the accept loop is this one.

use std::io;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;

use axum::body::Body;
use axum::extract::Request;
use axum::Router;
use http_body_util::BodyExt;
use hyper::body::{Body as _, Incoming};
use hyper::server::conn::http1;
use hyper::service::{service_fn, Service};
use hyper_util::rt::{TokioIo, TokioTimer};
use hyper_util::service::TowerToHyperService;
use tokio::net::TcpStream;
use tokio::sync::{watch, OwnedSemaphorePermit, Semaphore};
use tokio::time::{timeout, Instant};

#[derive(Clone, Copy)]
pub(super) struct Limits {
    /// Connections open at once. The next one waits in the system's queue.
    /// Every request may hold a thread that waits for the pager, so this is
    /// also the most threads that do.
    pub(super) connections: usize,
    /// For a request's head to arrive, and so also how long a connection may
    /// sit unused between two requests. Longer than HTTP clients keep an
    /// unused connection, so it is they who close it.
    pub(super) head: Duration,
    /// Between two pieces of a request's body.
    pub(super) body: Duration,
}

pub(super) const LIMITS: Limits = Limits {
    connections: 128,
    head: Duration::from_secs(120),
    body: Duration::from_secs(30),
};

/// After a failed accept. Being out of file descriptors lasts until some
/// connection ends, and asking again at once would only burn a core.
const ACCEPT_AGAIN: Duration = Duration::from_millis(100);

/// How long a body past the limit is still read, and thrown away: a client
/// that sends it all before it reads would miss the refusal otherwise.
const DISCARD: Duration = Duration::from_secs(10);

/// One of the [`Limits::connections`], held by a connection and by every
/// job its requests started. A job outlives a client that leaves.
#[derive(Clone)]
pub(super) struct Place {
    _permit: Arc<OwnedSemaphorePermit>,
}

/// Ends when `stop` turns true. With its sender gone nobody can ask any
/// more, and the server runs for good.
async fn stopped(stop: &mut watch::Receiver<bool>) {
    let forever = stop.wait_for(|stop| *stop).await.is_err();
    if forever {
        std::future::pending::<()>().await;
    }
}

/// Takes connections until told to stop. A failed accept is reported and the
/// next one tried: a daemon that is up but takes no requests looks healthy
/// from outside.
pub(super) async fn listen(
    mut accept: impl AsyncFnMut() -> io::Result<TcpStream>,
    app: Router,
    limits: Limits,
    places: Arc<Semaphore>,
    mut stop: watch::Receiver<bool>,
) {
    let app = TowerToHyperService::new(app);
    let mut last_error = String::new();
    loop {
        let next = async {
            let permit = Arc::clone(&places).acquire_owned().await;
            let place = Place {
                _permit: Arc::new(permit.expect("the semaphore is never closed")),
            };
            (accept().await, place)
        };
        let (stream, place) = tokio::select! {
            next = next => next,
            () = stopped(&mut stop) => return,
        };
        match stream {
            Ok(stream) => {
                last_error.clear();
                tokio::spawn(connection(stream, app.clone(), limits, place, stop.clone()));
            }
            Err(e) => {
                let text = e.to_string();
                if text != last_error {
                    eprintln!("bloomery-daemon: could not take a connection: {text}");
                    last_error = text;
                }
                tokio::time::sleep(ACCEPT_AGAIN).await;
            }
        }
    }
}

async fn connection(
    stream: TcpStream,
    app: TowerToHyperService<Router>,
    limits: Limits,
    place: Place,
    mut stop: watch::Receiver<bool>,
) {
    // Small pieces of a streamed reply go out as they are written.
    let _ = stream.set_nodelay(true);
    let asked = Arc::new(AtomicBool::new(false));
    let service = service_fn({
        let asked = Arc::clone(&asked);
        move |request: hyper::Request<Incoming>| {
            asked.store(true, Ordering::Relaxed);
            let mut request: Request = request.map(Body::new);
            request.extensions_mut().insert(place.clone());
            app.call(request)
        }
    });
    let connection = http1::Builder::new()
        .timer(TokioTimer::new())
        .header_read_timeout(limits.head)
        .title_case_headers(true)
        .serve_connection(TokioIo::new(stream), service);
    tokio::pin!(connection);
    // An error here is a client that left, or one that was too slow. Neither
    // is there to be told.
    tokio::select! {
        _ = connection.as_mut() => return,
        () = stopped(&mut stop) => {}
    }
    if asked.load(Ordering::Relaxed) {
        connection.as_mut().graceful_shutdown();
        let _ = connection.await;
    }
}

/// Why a request has no body to act on.
#[derive(Debug, PartialEq, Eq)]
pub(super) enum BodyError {
    TooLarge,
    TooSlow,
    /// The client left in the middle of it.
    Gone,
}

/// Reads a whole body of at most `max` bytes, with at most `wait` between
/// two pieces.
pub(super) async fn read_body(
    mut body: Body,
    max: usize,
    wait: Duration,
) -> Result<Vec<u8>, BodyError> {
    let mut bytes = Vec::new();
    // Set once the body is known to be too large, from its declared length
    // where there is one.
    let mut discard_until =
        (body.size_hint().lower() > max as u64).then(|| Instant::now() + DISCARD);
    loop {
        let wait = match discard_until {
            Some(end) if Instant::now() >= end => return Err(BodyError::TooLarge),
            Some(end) => wait.min(end - Instant::now()),
            None => wait,
        };
        let Ok(frame) = timeout(wait, body.frame()).await else {
            return Err(match discard_until {
                Some(_) => BodyError::TooLarge,
                None => BodyError::TooSlow,
            });
        };
        let data = match frame {
            None if discard_until.is_some() => return Err(BodyError::TooLarge),
            None => return Ok(bytes),
            Some(Err(_)) => return Err(BodyError::Gone),
            Some(Ok(frame)) => frame.into_data().unwrap_or_default(),
        };
        if discard_until.is_some() {
            continue;
        }
        if bytes.len() + data.len() > max {
            bytes = Vec::new();
            discard_until = Some(Instant::now() + DISCARD);
            continue;
        }
        bytes.extend_from_slice(&data);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{Read, Write};
    use std::net::TcpStream as Client;
    use std::sync::atomic::AtomicUsize;

    /// A server that answers `/` with the body it got, and `slow` when the
    /// body stalled. `fail` is how many accepts fail first.
    struct Server {
        addr: std::net::SocketAddr,
        stop: watch::Sender<bool>,
        /// How many requests have reached the app.
        asked: Arc<AtomicUsize>,
        thread: std::thread::JoinHandle<()>,
    }

    fn serve(limits: Limits, mut fail: usize) -> Server {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        listener.set_nonblocking(true).unwrap();
        let addr = listener.local_addr().unwrap();
        let (stop, stopped) = watch::channel(false);
        let asked = Arc::new(AtomicUsize::new(0));
        let count = Arc::clone(&asked);
        let app = Router::new().fallback(move |request: Request| async move {
            count.fetch_add(1, Ordering::Relaxed);
            match read_body(request.into_body(), 8, limits.body).await {
                Ok(bytes) => String::from_utf8(bytes).unwrap(),
                Err(e) => format!("{e:?}"),
            }
        });
        let thread = std::thread::spawn(move || {
            let runtime = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .unwrap();
            runtime.block_on(async {
                let listener = tokio::net::TcpListener::from_std(listener).unwrap();
                let accept = async || {
                    if fail > 0 {
                        fail -= 1;
                        return Err(io::Error::other("no file descriptors"));
                    }
                    listener.accept().await.map(|(stream, _)| stream)
                };
                let places = Arc::new(Semaphore::new(limits.connections));
                listen(accept, app, limits, Arc::clone(&places), stopped).await;
                let all = u32::try_from(limits.connections).unwrap();
                let _ = places.acquire_many(all).await.unwrap();
            });
        });
        Server {
            addr,
            stop,
            asked,
            thread,
        }
    }

    impl Server {
        fn send(&self, text: &str) -> Client {
            let mut client = Client::connect(self.addr).unwrap();
            client
                .set_read_timeout(Some(Duration::from_secs(5)))
                .unwrap();
            client.write_all(text.as_bytes()).unwrap();
            client
        }

        fn ask(&self, body: &str) -> String {
            rest(self.send(&format!(
                "POST / HTTP/1.1\r\nHost: x\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            )))
        }

        fn end(self) {
            self.stop.send(true).unwrap();
            self.thread.join().unwrap();
        }
    }

    /// All the server still sends before it closes the connection.
    fn rest(mut client: Client) -> String {
        let mut text = String::new();
        client.read_to_string(&mut text).unwrap();
        text
    }

    const QUICK: Limits = Limits {
        connections: 4,
        head: Duration::from_millis(300),
        body: Duration::from_millis(300),
    };

    #[test]
    fn a_failed_accept_does_not_end_the_server() {
        let server = serve(QUICK, 3);
        assert!(server.ask("hello").ends_with("hello"));
        server.end();
    }

    #[test]
    fn a_stalled_client_loses_its_connection_and_the_next_one_gets_its_place() {
        let server = serve(QUICK, 0);
        let head = "POST / HTTP/1.1\r\nHost: x\r\nContent-Length: 5\r\n";
        // Silent, stopped in its head, stopped in its body, and idle after
        // an answer: every place is taken.
        let silent = server.send("");
        let in_head = server.send(head);
        let in_body = server.send(&format!("{head}\r\nhe"));
        let idle = server.send(&format!("{head}\r\nhello"));
        assert!(server.ask("next").ends_with("next"));
        assert_eq!(rest(silent), "");
        assert_eq!(rest(in_head), "");
        assert!(rest(in_body).ends_with("TooSlow"));
        assert!(rest(idle).ends_with("hello"));
        server.end();
    }

    #[test]
    fn a_body_past_the_limit_is_refused_after_it_was_sent() {
        let server = serve(QUICK, 0);
        assert!(server.ask("12345678").ends_with("12345678"));
        assert!(server.ask(&"9".repeat(4_000_000)).ends_with("TooLarge"));
        let chunked =
            "POST / HTTP/1.1\r\nHost: x\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n\
                       5\r\n12345\r\n5\r\n67890\r\n0\r\n\r\n";
        assert!(rest(server.send(chunked)).ends_with("TooLarge"));
        server.end();
    }

    #[test]
    fn stopping_waits_for_a_request_and_not_for_an_idle_connection() {
        let slow = Limits {
            head: Duration::from_secs(60),
            body: Duration::from_secs(60),
            ..QUICK
        };
        let server = serve(slow, 0);
        let silent = server.send("");
        let head = "POST / HTTP/1.1\r\nHost: x\r\nContent-Length: 5\r\n\r\n";
        let idle = server.send(&format!("{head}hello"));
        let mut busy = server.send(&format!("{head}he"));
        // Stopping keeps only the requests the server knows of, so both have
        // to have arrived, however slow the machine is.
        let patience = std::time::Instant::now() + Duration::from_secs(30);
        while server.asked.load(Ordering::Relaxed) < 2 {
            assert!(std::time::Instant::now() < patience, "no request arrived");
            std::thread::sleep(Duration::from_millis(5));
        }
        server.stop.send(true).unwrap();
        std::thread::sleep(Duration::from_millis(100));
        assert!(!server.thread.is_finished());
        busy.write_all(b"llo").unwrap();
        assert!(rest(busy).ends_with("hello"));
        server.thread.join().unwrap();
        assert_eq!(rest(silent), "");
        assert!(rest(idle).ends_with("hello"));
    }
}
