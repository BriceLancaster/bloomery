//! Who gets the model next.
//!
//! One reply holds the pager's lock from its first token to its last, and a
//! `Mutex` goes to whoever asks first once it is free: the requests that waited
//! for it used to race, in no order and without a limit. Whatever uses the
//! model now takes a [`Turn`] here first, and there is one. The lock itself
//! stays, for what is quick: listing agents, starting a task or reading
//! `/v1/models` waits for a running reply and for nobody in line, because
//! whoever gets the turn lets those go first ([`TurnQueue::quick`]).
//!
//! A request is read and checked before it gets in line, so one that is wrong
//! hears so at once.
//!
//! **The order.** Requests that manage agents and models come first, because
//! they are short and often make room. Then replies by priority, the highest
//! first: what the request says in `X-Bloomery-Priority`, or its agent's own.
//! Equal ones go in the order they came, and a task stands in line again for
//! each of its steps, so it lets others in between.
//!
//! **Who gives up.** A request that has waited longer than `max_wait_secs`, or
//! than its own `X-Bloomery-Max-Wait-Ms`, is refused, and so is one that finds
//! `max_waiting` others in line. Nothing was done for either, so it can be
//! sent again as it is. A request whose client leaves is out of the line. A
//! task's steps and the boot probe are never refused here. Whoever has the
//! turn while a GPU swap runs waits for that too, and its own limit and its
//! client's leaving end that wait the same way (`swap_gate::Patience`).
//!
//! `POST /gpu/release` takes no turn. A swap asks for it while whoever has the
//! turn may be waiting for that swap to end.

use std::cmp::Reverse;
use std::collections::BTreeMap;
use std::ops::{Deref, DerefMut};
use std::str::FromStr;
use std::sync::mpsc::{sync_channel, RecvTimeoutError, SyncSender};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};

use axum::http::HeaderMap;
use bloomery_substrate::{StopFlag, Substrate};
use serde_json::{json, Value};

use crate::pager::Pager;

/// The `[queue]` table.
#[derive(Debug, Clone, Copy, PartialEq, serde::Deserialize)]
#[serde(default)]
pub struct QueueConfig {
    /// How many may wait before the next reply is refused, 0 for no limit.
    /// The daemon takes 128 connections, waiting ones included.
    pub max_waiting: usize,
    /// How long a reply waits for its turn, 0 for as long as it takes.
    pub max_wait_secs: u64,
}

impl Default for QueueConfig {
    /// As long as a request waits for a GPU swap.
    fn default() -> Self {
        QueueConfig {
            max_waiting: 64,
            max_wait_secs: 900,
        }
    }
}

/// Where a request stands in line. The greatest comes first.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum Rank {
    /// A reply, or one step of a task, at this priority.
    Reply(u8),
    /// Managing agents and models.
    Control,
}

/// What a request without a turn is told.
#[derive(Debug, PartialEq)]
pub(crate) enum Refused {
    Full {
        waiting: usize,
    },
    TooLate {
        waited: Duration,
    },
    /// It is not wanted any more, and nobody reads this.
    Left,
}

impl Refused {
    /// The body of the `503`, in the shape of the surface it was asked on.
    pub(crate) fn body(&self, is_v1: bool) -> Value {
        let (code, message) = match self {
            Refused::Full { waiting } => (
                "queue_full",
                format!("{waiting} requests are waiting for the model already"),
            ),
            Refused::TooLate { waited } => (
                "queue_timeout",
                format!(
                    "the model was busy for the {:.1} seconds this request could wait",
                    waited.as_secs_f64()
                ),
            ),
            Refused::Left => ("stopped", "the client left".to_string()),
        };
        let message = format!("{message}; nothing was done, so it can be sent again");
        if is_v1 {
            json!({"error": {"message": message, "type": "server_error", "code": code}})
        } else {
            json!({"error": code, "message": message})
        }
    }
}

/// What a request says about its place in line.
#[derive(Debug, Default, PartialEq)]
pub(crate) struct Limits {
    pub(crate) priority: Option<u8>,
    pub(crate) max_wait: Option<Duration>,
}

/// A header that is there and does not say what it should.
#[derive(Debug, PartialEq)]
pub(crate) struct BadLimit(String);

impl BadLimit {
    /// The body of the `400`.
    pub(crate) fn body(&self, is_v1: bool) -> Value {
        let BadLimit(message) = self;
        if is_v1 {
            json!({"error": {
                "message": message,
                "type": "invalid_request_error",
                "code": "bad_request",
            }})
        } else {
            json!({"error": "bad_request", "message": message})
        }
    }
}

impl Limits {
    pub(crate) fn read(headers: &HeaderMap) -> Result<Self, BadLimit> {
        fn number<N: FromStr>(
            headers: &HeaderMap,
            name: &str,
            what: &str,
        ) -> Result<Option<N>, BadLimit> {
            let Some(value) = headers.get(name) else {
                return Ok(None);
            };
            let number = value
                .to_str()
                .ok()
                .and_then(|text| text.trim().parse().ok());
            let bad = || BadLimit(format!("{name} takes {what}, not {value:?}"));
            number.map(Some).ok_or_else(bad)
        }
        Ok(Limits {
            priority: number(headers, "x-bloomery-priority", "a number from 0 to 255")?,
            max_wait: number(headers, "x-bloomery-max-wait-ms", "milliseconds")?
                .map(Duration::from_millis),
        })
    }
}

/// The line itself, without threads or a clock: `T` is whoever waits, and
/// every call that needs the time is told it.
struct Line<T> {
    came: u64,
    waiting: BTreeMap<Spot, Waiting<T>>,
}

/// The greatest rank first, then who came first.
type Spot = (Reverse<Rank>, u64);

struct Waiting<T> {
    who: T,
    since: Instant,
    until: Option<Instant>,
}

impl<T> Line<T> {
    fn new() -> Self {
        Line {
            came: 0,
            waiting: BTreeMap::new(),
        }
    }

    fn join(&mut self, who: T, rank: Rank, since: Instant, until: Option<Instant>) -> Spot {
        self.came += 1;
        let spot = (Reverse(rank), self.came);
        self.waiting.insert(spot, Waiting { who, since, until });
        spot
    }

    /// Takes the first one out. Whoever could wait only until `now` or before
    /// is dropped on the way.
    fn next(&mut self, now: Instant) -> Option<T> {
        while let Some((_, first)) = self.waiting.pop_first() {
            if first.until.is_none_or(|until| now < until) {
                return Some(first.who);
            }
        }
        None
    }

    fn longest_wait(&self, now: Instant) -> Option<Duration> {
        let since = self.waiting.values().map(|w| w.since).min()?;
        Some(now.saturating_duration_since(since))
    }
}

struct State {
    line: Line<SyncSender<Turn>>,
    /// Whether somebody has the turn.
    is_taken: bool,
    /// How many quick requests want the pager's lock, or have it.
    quick: usize,
}

/// The line for the model, and whose turn it is.
pub struct TurnQueue {
    state: Mutex<State>,
    /// Told when the last quick request is done.
    quick_done: Condvar,
    config: QueueConfig,
}

/// The right to use the model. Dropping it passes it on.
pub(crate) struct Turn(Option<Arc<TurnQueue>>);

impl Turn {
    /// For a caller that stands in no line.
    pub(crate) fn unlimited() -> Self {
        Turn(None)
    }
}

impl Drop for Turn {
    fn drop(&mut self) {
        if let Some(queue) = self.0.take() {
            queue.pass_on();
        }
    }
}

/// One quick request, from before it asks for the lock until it is done.
pub(crate) struct Quick<'a>(&'a TurnQueue);

impl Drop for Quick<'_> {
    fn drop(&mut self) {
        let mut state = self.0.state();
        state.quick -= 1;
        if state.quick == 0 {
            self.0.quick_done.notify_all();
        }
    }
}

/// The pager in the hands of whoever has the turn. The lock is let go first.
pub(crate) struct Using<'a, S: Substrate> {
    pager: MutexGuard<'a, Pager<S>>,
    _turn: Turn,
}

impl<'a, S: Substrate> Using<'a, S> {
    pub(crate) fn new(pager: MutexGuard<'a, Pager<S>>, turn: Turn) -> Self {
        Using { pager, _turn: turn }
    }
}

impl<S: Substrate> Deref for Using<'_, S> {
    type Target = Pager<S>;

    fn deref(&self) -> &Pager<S> {
        &self.pager
    }
}

impl<S: Substrate> DerefMut for Using<'_, S> {
    fn deref_mut(&mut self) -> &mut Pager<S> {
        &mut self.pager
    }
}

/// Takes its spot out of the line when dropped, whatever ended the wait.
struct Leave<'a> {
    queue: &'a TurnQueue,
    spot: Spot,
}

impl Drop for Leave<'_> {
    fn drop(&mut self) {
        self.queue.state().line.waiting.remove(&self.spot);
    }
}

/// How long whoever has the turn waits for quick requests at most. They take
/// milliseconds, and one that is stuck must not keep the model from everyone.
const QUICK_WAIT: Duration = Duration::from_secs(1);

/// How soon a request in line notices that it is not wanted any more.
const NOTICE: Duration = Duration::from_millis(50);

impl TurnQueue {
    pub fn new(config: QueueConfig) -> Arc<Self> {
        Arc::new(TurnQueue {
            state: Mutex::new(State {
                line: Line::new(),
                is_taken: false,
                quick: 0,
            }),
            quick_done: Condvar::new(),
            config,
        })
    }

    /// Nothing under this lock can leave the line half changed.
    fn state(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Announces a request that takes the pager's lock without a turn. One
    /// that is announced while a reply runs has the lock before the next one:
    /// a `Mutex` alone gives it to whoever comes first.
    pub(crate) fn quick(&self) -> Quick<'_> {
        self.state().quick += 1;
        Quick(self)
    }

    fn let_quick_ones_in(&self) {
        let wait = self
            .quick_done
            .wait_timeout_while(self.state(), QUICK_WAIT, |state| state.quick > 0);
        drop(wait);
    }

    fn pass_on(self: &Arc<Self>) {
        loop {
            let next = {
                let mut state = self.state();
                let next = state.line.next(Instant::now());
                state.is_taken = next.is_some();
                next
            };
            let Some(bell) = next else { return };
            match bell.send(Turn(Some(Arc::clone(self)))) {
                Ok(()) => return,
                // Whoever it was has left. Not dropped as a turn: this loop
                // passes it on.
                Err(mut left) => left.0 .0 = None,
            }
        }
    }

    /// Takes the turn at once if it is free, and waits in line otherwise,
    /// until `unwanted` is set or the time is over.
    ///
    /// `max_wait` is the request's own limit, which counts when it is shorter
    /// than the configured one. Only an `is_limited` request is held to the
    /// configured limits.
    fn wait(
        self: &Arc<Self>,
        rank: Rank,
        max_wait: Option<Duration>,
        is_limited: bool,
        unwanted: &StopFlag,
    ) -> Result<Turn, Refused> {
        let QueueConfig {
            max_waiting,
            max_wait_secs,
        } = self.config;
        let longest = (max_wait_secs > 0).then(|| Duration::from_secs(max_wait_secs));
        let max_wait = match (max_wait, longest.filter(|_| is_limited)) {
            (Some(own), Some(longest)) => Some(own.min(longest)),
            (own, longest) => own.or(longest),
        };
        let came = Instant::now();
        let until = max_wait.and_then(|wait| came.checked_add(wait));
        let (bell, turn) = sync_channel(1);
        let _leave = {
            let mut state = self.state();
            if !state.is_taken {
                state.is_taken = true;
                drop(state);
                let turn = Turn(Some(Arc::clone(self)));
                self.let_quick_ones_in();
                return Ok(turn);
            }
            let waiting = state.line.waiting.len();
            if is_limited && max_waiting > 0 && waiting >= max_waiting {
                return Err(Refused::Full { waiting });
            }
            let spot = state.line.join(bell, rank, came, until);
            Leave { queue: self, spot }
        };
        loop {
            let left = until.map(|until| until.saturating_duration_since(Instant::now()));
            match turn.recv_timeout(left.unwrap_or(NOTICE).min(NOTICE)) {
                Ok(turn) => {
                    self.let_quick_ones_in();
                    return Ok(turn);
                }
                Err(_) if unwanted.is_stopped() => return Err(Refused::Left),
                Err(RecvTimeoutError::Timeout) if left != Some(Duration::ZERO) => {}
                // Out of time, or `Line::next` saw first that it was.
                Err(_) => {
                    return Err(Refused::TooLate {
                        waited: came.elapsed(),
                    })
                }
            }
        }
    }

    /// The turn for one step of a task, which waits as long as it takes.
    /// `None` once `cancelled` is set.
    pub(crate) fn wait_for_step(
        self: &Arc<Self>,
        priority: u8,
        cancelled: &StopFlag,
    ) -> Option<Turn> {
        self.wait(Rank::Reply(priority), None, false, cancelled)
            .ok()
    }

    /// The `queue` part of `/status`.
    pub(crate) fn report(&self) -> Value {
        let state = self.state();
        let longest = state.line.longest_wait(Instant::now());
        json!({
            "busy": state.is_taken,
            "waiting": state.line.waiting.len(),
            "longest_wait_ms": longest.map(|wait| u64::try_from(wait.as_millis()).unwrap_or(u64::MAX)),
            "max_waiting": self.config.max_waiting,
            "max_wait_secs": self.config.max_wait_secs,
        })
    }
}

/// How one request waits, which is settled before it is read.
pub(crate) struct Ticket {
    pub(crate) queue: Arc<TurnQueue>,
    pub(crate) rank: Rank,
    pub(crate) is_limited: bool,
}

impl Ticket {
    /// What ends the wait: `left`, which is set once the client has left, for
    /// a reply. Nothing for what manages agents and models, which is done all
    /// the same: whoever deletes an agent and hangs up wants it gone.
    pub(crate) fn unwanted(&self, left: &StopFlag) -> StopFlag {
        match self.rank {
            Rank::Reply(_) => left.clone(),
            Rank::Control => StopFlag::new(),
        }
    }

    pub(crate) fn wait(
        &self,
        max_wait: Option<Duration>,
        left: &StopFlag,
    ) -> Result<Turn, Refused> {
        let unwanted = self.unwanted(left);
        self.queue
            .wait(self.rank, max_wait, self.is_limited, &unwanted)
    }
}

/// How a route uses the model.
#[derive(Debug, PartialEq)]
pub(crate) enum Use<'a> {
    /// It replies, for this agent if the address names one.
    Reply(Option<&'a str>),
    /// It manages agents or models.
    Control,
}

/// Whether a route takes the pager's lock without a turn, and is worth
/// announcing: `/health` takes no lock, and `/status` waits for none.
pub(crate) fn is_quick(method: &str, segments: &[String]) -> bool {
    let first = segments.first().map(String::as_str);
    uses_model(method, segments).is_none() && !matches!(first, Some("health" | "status") | None)
}

/// `None` for a route that takes no turn.
pub(crate) fn uses_model<'a>(method: &str, segments: &'a [String]) -> Option<Use<'a>> {
    let parts: Vec<&str> = segments.iter().map(String::as_str).collect();
    match (method, parts.as_slice()) {
        ("POST", ["v1", "chat", "completions"]) => Some(Use::Reply(None)),
        ("POST", ["agents", id, "infer"]) => Some(Use::Reply(Some(*id))),
        ("POST", ["agents", "clear"])
        | ("POST", ["agents", _, "suspend" | "resume"])
        | ("DELETE", ["agents", _])
        | ("POST", ["models", _, "unload"]) => Some(Use::Control),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SECOND: Duration = Duration::from_secs(1);

    #[test]
    fn the_line_goes_by_rank_and_then_by_who_came_first() {
        let now = Instant::now();
        let mut line = Line::new();
        for (who, rank) in [
            ("low", Rank::Reply(10)),
            ("first", Rank::Reply(100)),
            ("second", Rank::Reply(100)),
            ("control", Rank::Control),
            ("high", Rank::Reply(255)),
            ("third", Rank::Reply(100)),
        ] {
            line.join(who, rank, now, None);
        }
        let order: Vec<_> = std::iter::from_fn(|| line.next(now)).collect();
        assert_eq!(
            order,
            ["control", "high", "first", "second", "third", "low"]
        );
    }

    #[test]
    fn whoever_waited_too_long_is_passed_over() {
        let start = Instant::now();
        let mut line = Line::new();
        let until = |secs: u32| Some(start + SECOND * secs);
        line.join("short", Rank::Reply(200), start, until(5));
        line.join("long", Rank::Reply(100), start + SECOND, until(50));
        line.join("patient", Rank::Reply(1), start + SECOND * 2, None);

        assert_eq!(line.longest_wait(start + SECOND * 4), Some(SECOND * 4));
        assert_eq!(line.next(start + SECOND * 5), Some("long"));
        assert_eq!(line.longest_wait(start + SECOND * 5), Some(SECOND * 3));
        assert_eq!(line.next(start + SECOND * 5000), Some("patient"));
        assert_eq!(line.next(start), None);
        assert_eq!(line.longest_wait(start), None);
    }

    const NONE: Option<Duration> = Some(Duration::ZERO);

    fn waiting(queue: &TurnQueue) -> usize {
        queue.state().line.waiting.len()
    }

    fn until_waiting(queue: &TurnQueue, many: usize) {
        while waiting(queue) != many {
            std::thread::yield_now();
        }
    }

    #[test]
    fn a_turn_goes_to_the_next_in_line_and_past_those_who_left() {
        let queue = TurnQueue::new(QueueConfig::default());
        let (here, gone) = (StopFlag::new(), StopFlag::new());
        let first = queue.wait_for_step(1, &here).unwrap();
        std::thread::scope(|s| {
            let leaves = s.spawn(|| queue.wait_for_step(9, &gone).is_some());
            until_waiting(&queue, 1);
            let stays = s.spawn(|| queue.wait_for_step(1, &here));
            until_waiting(&queue, 2);
            gone.stop();
            assert!(!leaves.join().unwrap());
            assert_eq!(waiting(&queue), 1);
            assert!(!stays.is_finished());

            // One that is gone without having said so.
            let (bell, nobody) = sync_channel(1);
            drop(nobody);
            let now = Instant::now();
            queue.state().line.join(bell, Rank::Control, now, None);
            drop(first);
            let turn = stays.join().unwrap().expect("its turn");
            assert!(queue.state().is_taken);
            drop(turn);
        });
        assert!(!queue.state().is_taken, "the turn came back");
    }

    /// Turns are given while their takers time out or leave, and none may be
    /// lost on the way or given twice.
    #[test]
    fn a_turn_survives_a_crowd() {
        let queue = TurnQueue::new(QueueConfig::default());
        let holders = std::sync::atomic::AtomicUsize::new(0);
        std::thread::scope(|s| {
            for n in 0..8_u64 {
                let (queue, holders) = (&queue, &holders);
                s.spawn(move || {
                    for i in 0..300 {
                        let max_wait = (n % 2 == 0).then(|| Duration::from_micros(i));
                        let rank = Rank::Reply(u8::try_from(n).unwrap());
                        let Ok(_turn) = queue.wait(rank, max_wait, true, &StopFlag::new()) else {
                            continue;
                        };
                        use std::sync::atomic::Ordering::SeqCst;
                        assert_eq!(holders.fetch_add(1, SeqCst), 0, "one turn, two takers");
                        std::thread::sleep(Duration::from_micros(20));
                        holders.fetch_sub(1, SeqCst);
                    }
                });
            }
        });
        assert_eq!(waiting(&queue), 0);
        assert!(!queue.state().is_taken, "the turn came back");
    }

    #[test]
    fn a_full_line_refuses_replies_and_nothing_else() {
        let queue = TurnQueue::new(QueueConfig {
            max_waiting: 1,
            max_wait_secs: 0,
        });
        let stop = StopFlag::new();
        let busy = queue.wait_for_step(1, &stop).unwrap();
        std::thread::scope(|s| {
            s.spawn(|| queue.wait_for_step(1, &stop).is_some());
            until_waiting(&queue, 1);
            let refused = queue.wait(Rank::Reply(255), None, true, &stop).err();
            assert_eq!(refused, Some(Refused::Full { waiting: 1 }));
            // Not refused, but out of time.
            let control = queue.wait(Rank::Control, NONE, false, &stop);
            assert!(matches!(control, Err(Refused::TooLate { .. })));
            drop(busy);
        });
        assert_eq!(waiting(&queue), 0);
    }

    #[test]
    fn a_request_can_shorten_its_wait_and_not_stretch_it() {
        let queue = TurnQueue::new(QueueConfig {
            max_waiting: 0,
            max_wait_secs: 1,
        });
        let stop = StopFlag::new();
        // A wait of nothing still takes a turn that is free.
        let busy = queue.wait(Rank::Reply(1), NONE, true, &stop).unwrap();
        for own in [NONE, Some(SECOND * 1000)] {
            let started = Instant::now();
            let refused = queue.wait(Rank::Reply(1), own, true, &stop).err();
            assert!(matches!(refused, Some(Refused::TooLate { .. })));
            assert_eq!(started.elapsed() >= SECOND, own != NONE);
        }
        drop(busy);
        assert!(!queue.state().is_taken);
    }

    #[test]
    fn the_next_turn_waits_for_quick_requests_and_not_forever() {
        let queue = TurnQueue::new(QueueConfig::default());
        let stop = StopFlag::new();
        let quick = queue.quick();
        std::thread::scope(|s| {
            let next = s.spawn(|| {
                let turn = queue.wait_for_step(1, &stop);
                (turn.is_some(), Instant::now())
            });
            while !queue.state().is_taken {
                std::thread::yield_now();
            }
            std::thread::sleep(Duration::from_millis(20));
            let done = Instant::now();
            drop(quick);
            let (has_turn, at) = next.join().unwrap();
            assert!(has_turn && at >= done);
        });
        let _stuck = queue.quick();
        let started = Instant::now();
        assert!(queue.wait_for_step(1, &stop).is_some());
        assert!(started.elapsed() >= QUICK_WAIT);
    }

    #[test]
    fn a_header_says_what_it_should_or_is_refused() {
        let read = |name: &'static str, value: &'static str| {
            let mut headers = HeaderMap::new();
            headers.insert(name, value.parse().unwrap());
            Limits::read(&headers)
        };
        assert_eq!(Limits::read(&HeaderMap::new()), Ok(Limits::default()));
        let limits = read("x-bloomery-priority", "200").unwrap();
        assert_eq!((limits.priority, limits.max_wait), (Some(200), None));
        let limits = read("x-bloomery-max-wait-ms", " 1500 ").unwrap();
        assert_eq!(limits.max_wait, Some(Duration::from_millis(1500)));
        for (name, value) in [
            ("x-bloomery-priority", "256"),
            ("x-bloomery-priority", "high"),
            ("x-bloomery-max-wait-ms", "-1"),
        ] {
            let BadLimit(why) = read(name, value).unwrap_err();
            assert!(why.contains(name) && why.contains(value), "{why}");
        }
    }

    #[test]
    fn only_what_uses_the_model_takes_a_turn() {
        let of = |method: &str, path: &str| {
            let segments: Vec<String> = path.split('/').map(str::to_string).collect();
            match uses_model(method, &segments) {
                Some(Use::Reply(agent)) => format!("reply {}", agent.unwrap_or("-")),
                Some(Use::Control) => "control".to_string(),
                None => "none".to_string(),
            }
        };
        for (method, path, is) in [
            ("POST", "v1/chat/completions", "reply -"),
            ("POST", "agents/a1/infer", "reply a1"),
            ("POST", "agents/a1/suspend", "control"),
            ("DELETE", "agents/a1", "control"),
            ("POST", "agents/clear", "control"),
            ("POST", "agents/a1/budget", "none"),
            ("POST", "models/m/unload", "control"),
            ("GET", "status", "none"),
            ("GET", "v1/models", "none"),
            ("POST", "agents", "none"),
            ("POST", "agents/a1/task", "none"),
            ("POST", "agents/a1/task/task-1/cancel", "none"),
            ("POST", "gpu/release", "none"),
        ] {
            assert_eq!(of(method, path), is, "{method} {path}");
        }
    }
}
