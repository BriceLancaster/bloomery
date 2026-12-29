//! Session images that go to a file and come from one, a piece at a time.
//!
//! A Basalt on this machine names a folder in its geometry. It writes an
//! image there itself, and the file is moved to where the caller wants it;
//! for a load it gets a second name there for as long as the load takes.
//! That is one write to the disk per save and none per load. Any other
//! Basalt sends and takes the image over HTTP, and writes it once more on
//! its side each way.

use std::fs::{self, File};
use std::io::{self, BufRead, BufReader, Read, Write};
use std::net::TcpStream;
use std::path::{Path, PathBuf};
use std::time::Duration;

use serde_json::json;

use super::owner::{is_gone, own_label};
use super::{
    parse_origin, session_answer, split_http, state_error, state_fault, BasaltSubstrate,
    SessionFault, NOT_LISTENING,
};
use crate::{CtxHandle, SubstrateError, STATE_SIZE_MISMATCH};

/// How much of an image is in RAM at one time.
const PIECE: usize = 1 << 20;

impl BasaltSubstrate {
    /// Basalt's folder and this daemon's file for `c` in it, when that
    /// folder is on this machine and open to this process.
    fn shared_file(&self, c: CtxHandle) -> Option<PathBuf> {
        let dir = self.shared_dir()?;
        Some(dir.join(format!("{}.{c}.kvimg", own_label()?.replace(':', "_"))))
    }

    fn shared_dir(&self) -> Option<&Path> {
        let (host, _) = parse_origin(&self.origin()).ok()?;
        let local = matches!(host.as_str(), "127.0.0.1" | "localhost" | "[::1]");
        let dir = self.geometry.as_ref()?.state_dir.as_deref()?;
        (local && fs::read_dir(dir).is_ok()).then_some(dir)
    }

    /// Removes what a daemon that was killed during a save or a load left in
    /// Basalt's folder. Files of living daemons and of others stay.
    pub(super) fn sweep_shared(&self) {
        let Some(entries) = self.shared_dir().and_then(|dir| fs::read_dir(dir).ok()) else {
            return;
        };
        for entry in entries.flatten() {
            let name = entry.file_name();
            let label = name.to_str().and_then(|n| n.split('.').next());
            if label.is_some_and(|label| is_gone(&label.replace('_', ":"))) {
                let _ = fs::remove_file(entry.path());
            }
        }
    }

    /// The image of `session_id` into a new file at `path`; returns its
    /// length. No file is left when it fails.
    pub(super) fn save_image(
        &self,
        c: CtxHandle,
        session_id: &str,
        path: &Path,
    ) -> Result<u64, SubstrateError> {
        let saved = match self.shared_file(c) {
            Some(shared) => self.save_shared(session_id, &shared, path),
            None => self.download(session_id, path),
        };
        let saved = saved.and_then(|()| {
            let len = fs::metadata(path)
                .map_err(|e| failed("saving the image", &e))?
                .len();
            if len == 0 {
                return Err(SubstrateError::State(format!(
                    "state {STATE_SIZE_MISMATCH} on save: image is empty"
                )));
            }
            Ok(len)
        });
        if saved.is_err() {
            let _ = fs::remove_file(path);
        }
        saved
    }

    fn save_shared(
        &self,
        session_id: &str,
        shared: &Path,
        path: &Path,
    ) -> Result<(), SubstrateError> {
        let (status, body) = self
            .name_file("save", session_id, shared)
            .map_err(state_fault)?;
        if status != 200 {
            return Err(state_error(status, &body));
        }
        let moved = move_file(shared, path);
        let _ = fs::remove_file(shared);
        moved.map_err(|e| failed("moving the image", &e))
    }

    /// The image in the file at `path` into `session_id`.
    pub(super) fn load_image(
        &self,
        c: CtxHandle,
        session_id: &str,
        path: &Path,
    ) -> Result<(u16, Vec<u8>), SessionFault> {
        if let Some(shared) = self.shared_file(c) {
            let _ = fs::remove_file(&shared);
            // A folder on another disk takes no second name for the file.
            if fs::hard_link(path, &shared).is_ok() {
                let answer = self.name_file("load", session_id, &shared);
                let _ = fs::remove_file(&shared);
                return answer;
            }
        }
        session_answer(self.upload(session_id, path))
    }

    /// `op` (`"save"` or `"load"`) of a session with a file in Basalt's folder.
    fn name_file(
        &self,
        op: &str,
        session_id: &str,
        shared: &Path,
    ) -> Result<(u16, Vec<u8>), SessionFault> {
        let name = shared.file_name().and_then(|n| n.to_str());
        let body = json!({ "file": name }).to_string();
        self.session_call(
            "POST",
            session_id,
            &format!("/{op}"),
            Some(body.as_bytes()),
            Some("application/json"),
        )
    }

    fn download(&self, session_id: &str, path: &Path) -> Result<(), SubstrateError> {
        let ask = || -> Result<Response, String> {
            let mut stream = self.connect()?;
            self.send_head(&mut stream, "GET", session_id, 0)?;
            Response::read(stream, self.cfg.reply_wait)
        };
        let mut response = match ask() {
            Ok(response) if response.status == 200 => response,
            other => {
                let refused = other.and_then(|mut r| {
                    let mut text = Vec::new();
                    r.body.read_to_end(&mut text).map_err(|e| e.to_string())?;
                    Ok((r.status, text))
                });
                let (status, text) = session_answer(refused).map_err(state_fault)?;
                return Err(state_error(status, &text));
            }
        };
        let write = |e: io::Error| failed("writing the image", &e);
        let mut file = File::create(path).map_err(write)?;
        let mut piece = vec![0; PIECE];
        let mut got = 0u64;
        loop {
            let n = match response.body.read(&mut piece) {
                Ok(0) => break,
                Ok(n) => n,
                Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                Err(e) => return Err(failed("read response", &e)),
            };
            file.write_all(&piece[..n]).map_err(write)?;
            got += n as u64;
        }
        // Basalt can be stopped while it sends an image. The connection then
        // simply ends, and half an image must not be stored as a whole one.
        match response.length {
            Some(declared) if declared != got => Err(SubstrateError::State(format!(
                "response cut short: {got} of {declared} bytes arrived"
            ))),
            _ => file.sync_all().map_err(write),
        }
    }

    fn upload(&self, session_id: &str, path: &Path) -> Result<(u16, Vec<u8>), String> {
        let read = |e: io::Error| format!("reading the image: {e}");
        let mut file = File::open(path).map_err(read)?;
        let len = file.metadata().map_err(read)?.len();
        let mut stream = self.connect()?;
        self.send_head(&mut stream, "PUT", session_id, len)?;
        let mut piece = vec![0; PIECE];
        let mut sent = Ok(());
        loop {
            let n = file.read(&mut piece).map_err(read)?;
            if n == 0 {
                break;
            }
            sent = stream.write_all(&piece[..n]);
            if sent.is_err() {
                break; // Basalt may have refused the image before its end.
            }
        }
        stream.set_read_timeout(Some(self.cfg.reply_wait)).ok();
        let mut raw = Vec::new();
        let answer = stream.read_to_end(&mut raw);
        match split_http(&raw) {
            Ok(answer) => Ok(answer),
            Err(_) => match (sent, answer) {
                (Err(e), _) => Err(format!("write body: {e}")),
                (_, Err(e)) => Err(format!("read response: {e}")),
                _ => split_http(&raw),
            },
        }
    }

    fn connect(&self) -> Result<TcpStream, String> {
        let (host, port) = parse_origin(&self.origin())?;
        let stream = TcpStream::connect((host.as_str(), port)).map_err(|e| match e.kind() {
            io::ErrorKind::ConnectionRefused => format!("connect {host}:{port}: {NOT_LISTENING}"),
            _ => format!("connect {host}:{port}: {e}"),
        })?;
        stream.set_write_timeout(Some(Duration::from_secs(30))).ok();
        Ok(stream)
    }

    fn send_head(
        &self,
        stream: &mut TcpStream,
        method: &str,
        session_id: &str,
        len: u64,
    ) -> Result<(), String> {
        let (host, port) = parse_origin(&self.origin())?;
        let head = format!(
            "{method} /v1/native/sessions/{session_id}/state HTTP/1.1\r\nHost: {host}:{port}\r\n\
             Connection: close\r\nContent-Type: application/octet-stream\r\nContent-Length: {len}\r\n\r\n"
        );
        stream
            .write_all(head.as_bytes())
            .map_err(|e| format!("write request: {e}"))
    }
}

/// An answer whose head is read and whose body is still on the connection.
struct Response {
    status: u16,
    length: Option<u64>,
    body: BufReader<TcpStream>,
}

impl Response {
    fn read(stream: TcpStream, wait: Duration) -> Result<Self, String> {
        stream.set_read_timeout(Some(wait)).ok();
        let mut body = BufReader::with_capacity(PIECE, stream);
        let mut line = String::new();
        let mut status = None;
        let mut length = None;
        loop {
            line.clear();
            let n = body
                .read_line(&mut line)
                .map_err(|e| format!("read response: {e}"))?;
            if n == 0 {
                return Err("HTTP response missing header terminator".into());
            }
            let text = line.trim_end();
            if text.is_empty() {
                break;
            }
            if status.is_none() {
                status = text.split_whitespace().nth(1).and_then(|s| s.parse().ok());
            } else if let Some((name, value)) = text.split_once(':') {
                if name.eq_ignore_ascii_case("content-length") {
                    length = value.trim().parse().ok();
                }
            }
        }
        Ok(Self {
            status: status.ok_or("HTTP status missing")?,
            length,
            body,
        })
    }
}

/// `from` at `to`, by its name where both are on one disk.
fn move_file(from: &Path, to: &Path) -> io::Result<()> {
    match fs::rename(from, to) {
        Err(e) if e.kind() == io::ErrorKind::CrossesDevices => fs::copy(from, to).map(drop),
        done => done,
    }
}

fn failed(doing: &str, e: &io::Error) -> SubstrateError {
    SubstrateError::State(format!("{doing}: {e}"))
}
