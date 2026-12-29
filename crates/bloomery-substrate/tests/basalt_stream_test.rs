//! A reply read while Basalt makes it, against a Basalt played line by line.
#![cfg(feature = "basalt")]

use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::mpsc::{channel, Receiver, Sender};
use std::thread;
use std::time::{Duration, Instant};

use bloomery_substrate::basalt::{BasaltConfig, BasaltSubstrate};
use bloomery_substrate::{
    CtxHandle, InferOptions, Reply, Sampling, StopFlag, Substrate, SubstrateError, SESSION_GONE,
};

const HEAD: &str = "HTTP/1.0 200 OK\r\nContent-Type: text/event-stream\r\n\r\n";

enum Step {
    /// Sends this part of the answer.
    Say(&'static str),
    /// Waits for the stop route to be asked.
    AwaitStop,
    Wait(Duration),
}
use Step::{AwaitStop, Say, Wait};

/// Serves one infer with `steps` and everything around it, and passes on the
/// body of the infer.
fn basalt(steps: Vec<Step>) -> (String, Receiver<serde_json::Value>) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    let (asked, infers) = channel();
    thread::spawn(move || {
        let (stop, stops): (Sender<()>, _) = channel();
        let mut infer = Some((steps, stops, asked));
        for stream in listener.incoming() {
            let mut stream = stream.unwrap();
            let (path, body) = request(&mut stream);
            if path.ends_with("/infer") {
                let (steps, stops, asked) = infer.take().expect("one infer");
                let _ = asked.send(serde_json::from_slice(&body).unwrap());
                thread::spawn(move || play(stream, steps, &stops));
                continue;
            }
            let answer = if path.ends_with("/stop") {
                stop.send(()).unwrap();
                ""
            } else if path == "/health" {
                r#"{"loaded":true}"#
            } else if path.starts_with("/v1/native/geometry") {
                r#"{"kv_bytes_per_token":16,"running_bytes":0,"slots":2,"window":4096,"infer":["sampling"]}"#
            } else {
                r#"{"session_id":"s1","n_ctx":128}"#
            };
            let _ = write!(stream, "HTTP/1.0 200 OK\r\n\r\n{answer}");
        }
    });
    (url, infers)
}

fn request(stream: &mut TcpStream) -> (String, Vec<u8>) {
    let mut raw = Vec::new();
    let mut buf = [0; 4096];
    loop {
        let n = stream.read(&mut buf).unwrap();
        raw.extend_from_slice(&buf[..n]);
        let Some(head) = raw.windows(4).position(|w| w == b"\r\n\r\n") else {
            assert!(n > 0, "half a request");
            continue;
        };
        let text = String::from_utf8_lossy(&raw[..head]).into_owned();
        let length: usize = text
            .lines()
            .find_map(|l| l.strip_prefix("Content-Length: ")?.parse().ok())
            .unwrap_or(0);
        if raw.len() >= head + 4 + length {
            let path = text.split_whitespace().nth(1).unwrap().to_string();
            return (path, raw[head + 4..].to_vec());
        }
    }
}

fn play(mut stream: TcpStream, steps: Vec<Step>, stops: &Receiver<()>) {
    for step in steps {
        match step {
            Say(text) => stream.write_all(text.as_bytes()).unwrap(),
            AwaitStop => stops.recv_timeout(Duration::from_secs(5)).unwrap(),
            Wait(time) => thread::sleep(time),
        }
    }
}

fn open(url: String, reply_wait: Duration) -> (BasaltSubstrate, CtxHandle) {
    let mut s = BasaltSubstrate::new(BasaltConfig {
        base_url: Some(url),
        reply_wait,
        ..BasaltConfig::default()
    });
    let m = s.load_model(std::path::Path::new("m.basalt"), 0).unwrap();
    let c = s.create_context(m, 128).unwrap();
    (s, c)
}

/// Runs one infer, and stops it at the first piece if `stop`.
fn infer(steps: Vec<Step>, stop: bool) -> (Result<Reply, SubstrateError>, Vec<String>) {
    let (mut s, c) = open(basalt(steps).0, Duration::from_millis(500));
    let flag = StopFlag::new();
    let mut heard = Vec::new();
    let mut hear = |text: &str| {
        heard.push(text.to_string());
        if stop {
            flag.stop();
        }
    };
    let mut opts = InferOptions::new(8).with_stop_flag(&flag);
    opts.on_text = Some(&mut hear);
    let result = s.infer_with(c, "hello", opts);
    (result, heard)
}

#[test]
fn the_pieces_are_heard_as_they_come_and_join_to_the_reply() {
    let (url, infers) = basalt(vec![
        Say(HEAD),
        Say("data: {\"text\": \"one\"}\n\n"),
        Wait(Duration::from_millis(300)),
        // An event may arrive in parts, and two at once.
        Say(": keep-alive\n\ndata: {\"te"),
        Wait(Duration::from_millis(300)),
        Say("xt\": \" two\"}\n\ndata: {\"done\": true, \"prompt_tokens\": 3, "),
        Say("\"completion_tokens\": 2, \"stopped\": false}\n\n"),
        // The connection stays open: the last event is the end.
        Wait(Duration::from_secs(3)),
    ]);
    // Longer than any silence here, shorter than the whole.
    let (mut s, c) = open(url, Duration::from_millis(500));
    let started = Instant::now();
    let mut heard = Vec::new();
    let mut hear = |text: &str| heard.push((text.to_string(), started.elapsed()));
    let mut opts = InferOptions::new(8).with_stop(Some("\nuser:"));
    opts.on_text = Some(&mut hear);
    let sampling = Sampling {
        temperature: 0.5,
        top_k: Some(20),
        ..Sampling::default()
    };
    opts.sampling = Some(&sampling);
    assert!(s.samples());
    let reply = s.infer_with(c, "hello", opts).unwrap();
    assert!(started.elapsed() < Duration::from_secs(2));
    assert_eq!(reply.text, "one two");
    assert_eq!(reply.prompt_tokens, Some(3));
    assert_eq!(reply.completion_tokens, Some(2));
    assert_eq!(heard[0].0, "one");
    assert!(heard[0].1 < Duration::from_millis(250), "{heard:?}");
    assert_eq!(heard[1].0, " two");
    assert_eq!(
        infers.recv().unwrap(),
        serde_json::json!({
            "prompt": "hello", "max_tokens": 8, "temperature": 0.5, "top_k": 20, "stream": true,
            "stop": "\nuser:"
        })
    );
}

#[test]
fn a_stop_is_passed_on_and_basalt_says_what_became_of_it() {
    let start = |last| {
        vec![
            Say(HEAD),
            Say("data: {\"text\": \"one\"}\n\n"),
            AwaitStop,
            Say(last),
        ]
    };
    let (stopped, _) = infer(
        start("data: {\"done\": true, \"prompt_tokens\": 3, \"completion_tokens\": 1, \"stopped\": true}\n\n"),
        true,
    );
    assert!(
        matches!(stopped, Err(SubstrateError::Stopped)),
        "{stopped:?}"
    );
    // The reply was finished before the stop got there, and it stands.
    let (stands, _) = infer(
        start("data: {\"done\": true, \"prompt_tokens\": 3, \"completion_tokens\": 1, \"stopped\": false}\n\n"),
        true,
    );
    assert_eq!(stands.unwrap().text, "one");
}

/// Basalt answers whole when it cannot stream, and does not know the stop
/// route.
#[test]
fn an_unstreamed_reply_comes_in_one_piece() {
    let (reply, heard) = infer(
        vec![Say(
            "HTTP/1.0 200 OK\r\nContent-Type: application/json\r\n\r\n\
             {\"text\": \"one two\", \"prompt_tokens\": 3, \"completion_tokens\": 2}",
        )],
        false,
    );
    assert_eq!(reply.unwrap().text, "one two");
    assert_eq!(heard, ["one two"]);
}

#[test]
fn a_reply_that_breaks_off_is_an_error_that_says_how() {
    let failure = |steps| match infer(steps, false).0 {
        Err(SubstrateError::Infer(why)) => why,
        other => panic!("{other:?}"),
    };
    let piece = Say("data: {\"text\": \"one\"}\n\n");
    let ended = failure(vec![Say(HEAD), piece]);
    assert!(ended.contains("in the middle of a reply"), "{ended}");

    let silent = failure(vec![Say(HEAD), Wait(Duration::from_secs(3))]);
    assert!(silent.contains("no answer from Basalt"), "{silent}");

    let died = failure(vec![
        Say(HEAD),
        Say("data: {\"error\": {\"code\": \"engine_unavailable\", \"message\": \"it died\"}}\n\n"),
    ]);
    assert!(died.contains(SESSION_GONE), "{died}");

    let failed = failure(vec![
        Say(HEAD),
        Say("data: {\"error\": {\"code\": \"engine_error\", \"message\": \"no luck\"}}\n\n"),
    ]);
    assert!(failed.contains("no luck"), "{failed}");
    assert!(!failed.contains(SESSION_GONE), "{failed}");
}
