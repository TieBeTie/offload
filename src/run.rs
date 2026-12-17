//! The running scheduler, the small API over the planner: `notify`, `prefetch`, `wait`.
//!
//! Each thread that uses units takes its own `Notifier`: a lock-free single-producer single-consumer ring (rtrb) into
//! the scheduler thread, so a notify is a push and a wake, never a lock or a load. The scheduler drains the rings,
//! feeds the planner, starts loads on a pool of loader threads and unloads; it spins `spin_us` after its last
//! activity and then parks until the planner's next wake, a poll of the memory (`poll_s`) or a new event.
//!
//! The backend does the copies: CPU threads, ONNX sessions, CUDA (`cuda`: a copy stream, and `ready` makes the
//! consumer's compute stream wait on the event recorded after the unit's copy). The library knows none of them.
//!
//! A unit in use is never unloaded: `wait` counts it busy before it asks, and the scheduler leaves a unit only after
//! moving it from Ready to Evicting and finding it not busy; otherwise it is kept.

use crate::planner::{History, PlanCfg, Planner, UnitCfg};
use rtrb::{Consumer, Producer, PushError, RingBuffer};
use serde::{Deserialize, Serialize};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicU8, AtomicUsize, Ordering::SeqCst};
use std::sync::mpsc::{channel, Receiver, Sender};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::thread::{JoinHandle, Thread};
use std::time::{Duration, Instant};

/// What a backend does with a unit.
pub trait Backend: Send + Sync + 'static {
    /// Bring `unit` into memory, on a loader thread. An asynchronous backend may return once the copy is queued.
    fn load(&self, unit: usize) -> Result<(), String>;
    fn unload(&self, unit: usize);
    /// On the consumer's thread inside `wait`, before it computes: a CUDA backend makes the compute stream wait on
    /// the event recorded after the unit's copy.
    fn ready(&self, _unit: usize) -> Result<(), String> {
        Ok(())
    }
    /// Bytes above the reserve of `pool` now (negative: memory is short).
    fn headroom(&self, pool: usize) -> isize;
}

/// A signal for the planner. `Signal`: an event with no order of its own (start of speech, end of a token), the
/// planner learns which units follow it. `Next`: the graph's order, `unit` is used `in_s` from now. `Off`: the unit
/// is switched off (F9), it leaves once not in use and is not preloaded until the next `wait` or `On`. `On`: switched
/// on and needed now (F9 on), it loads before any use.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Event {
    Signal(u32),
    Next { unit: usize, in_s: f64 },
    Off { unit: usize },
    On { unit: usize },
}

/// Why a unit left the memory.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Why {
    /// switched off (`Event::Off`)
    Off,
    /// its pool was below its reserve
    Short,
    /// the plan: keeping it was worth less than its memory (the rent, or a unit due sooner)
    Plan,
}

/// What the scheduler did, for whoever measures it (`Offload::start_observed`). Times in seconds, `headroom` is the
/// room of the unit's pool above its reserve in bytes, read in the round of the fact.
/// Who asked for a load: a use that had to wait for it (a miss), a prefetch, or the plan on its own (a forecast, a
/// signal it has learned).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum By {
    Use,
    Prefetch,
    Plan,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Fact {
    /// a load ended, `took_s` since the plan asked for it: who asked for it, and the last signal before it began with its age
    Loaded { unit: usize, took_s: f64, headroom: isize, by: By, signal: Option<(u32, f64)> },
    Failed { unit: usize, took_s: f64 },
    Unloaded { unit: usize, why: Why, headroom: isize },
    /// a `wait` returned: whether the unit was in memory when asked for, how long the use waited, and the last
    /// signal before it with its age (a signal that comes too late to load the unit shows here)
    Used { unit: usize, batch: u64, ready: bool, wait_s: f64, signal: Option<(u32, f64)> },
    /// the guard of a use was dropped after holding the unit `held_s`
    Released { unit: usize, held_s: f64 },
}

/// Told on the scheduler's thread (loads, unloads) and on the user's inside `wait` (uses): it must not block.
pub type Observe = Arc<dyn Fn(Fact) + Send + Sync>;

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RunCfg {
    pub plan: PlanCfg,
    /// slots of each thread's ring
    pub ring: usize,
    /// the scheduler spins this long after its last activity before it parks, µs
    pub spin_us: u64,
    /// the longest park: the memory is read again at least this often, s
    pub poll_s: f64,
    /// loader threads
    pub loaders: usize,
}

impl RunCfg {
    pub fn validate(&self) -> Result<(), String> {
        self.plan.validate()?;
        if self.ring == 0 {
            return Err("ring must be at least 1".into());
        }
        if self.loaders == 0 {
            return Err("loaders must be at least 1".into());
        }
        if !(self.poll_s.is_finite() && self.poll_s > 0.0) {
            return Err(format!("poll_s must be above 0, got {}", self.poll_s));
        }
        Ok(())
    }
}

enum Msg {
    Event(Event, Instant),
    Want { unit: usize, batch: u64, at: Instant },
    Used { units: Arc<[usize]>, batch: u64, at: Instant },
}

const UNLOADED: u8 = 0;
const LOADING: u8 = 1;
const READY: u8 = 2;
const EVICTING: u8 = 3;
const FAILED: u8 = 4;

#[derive(Default)]
struct Slot {
    state: AtomicU8,
    busy: AtomicUsize,
    /// loads finished, ok or not: a waiter wants an outcome newer than the one it saw
    outcomes: AtomicU64,
    error: Mutex<Option<String>>,
    lock: Mutex<()>,
    changed: Condvar,
}

impl Slot {
    fn set(&self, state: u8) {
        let _g = self.lock.lock().unwrap();
        self.state.store(state, SeqCst);
        self.changed.notify_all();
    }
}

struct Shared {
    slots: Vec<Slot>,
    backend: Arc<dyn Backend>,
    fresh: Mutex<Vec<Consumer<Msg>>>,
    has_fresh: AtomicBool,
    stop: AtomicBool,
    rounds: AtomicU64,
    scheduler: OnceLock<Thread>,
    ring: usize,
    pools: usize,
    observe: Option<Observe>,
    /// the last signal: its kind and when it was sent
    signal: Mutex<Option<(u32, Instant)>>,
}

impl Shared {
    fn tell(&self, fact: Fact) {
        if let Some(observe) = &self.observe {
            observe(fact);
        }
    }

    fn wake(&self) {
        if let Some(t) = self.scheduler.get() {
            t.unpark();
        }
    }
}

pub struct Offload {
    shared: Arc<Shared>,
    thread: Option<JoinHandle<History>>,
}

/// One thread's handle: its own ring into the scheduler.
pub struct Notifier {
    ring: Producer<Msg>,
    shared: Arc<Shared>,
}

/// A unit in use: it stays in memory until the guard is dropped.
#[derive(Debug)]
pub struct Guard {
    shared: Arc<Shared>,
    unit: usize,
    /// when the use got the unit, None while it waits for it or when nobody observes
    since: Option<Instant>,
}

impl std::fmt::Debug for Shared {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("predictive_offloading::run::Shared")
    }
}

impl Offload {
    pub fn start<B: Backend>(cfg: RunCfg, units: Vec<UnitCfg>, backend: Arc<B>) -> Result<Self, String> {
        Self::run(cfg, units, backend, None)
    }

    /// `start`, and `observe` is told each load, unload and use (`Fact`).
    pub fn start_observed<B: Backend>(cfg: RunCfg, units: Vec<UnitCfg>, backend: Arc<B>, observe: Observe) -> Result<Self, String> {
        Self::run(cfg, units, backend, Some(observe))
    }

    /// `start`, with what an earlier run learned (`stop`): this one begins with its loads, pauses and delays.
    pub fn start_from<B: Backend>(
        cfg: RunCfg,
        units: Vec<UnitCfg>,
        backend: Arc<B>,
        observe: Option<Observe>,
        history: Option<&History>,
    ) -> Result<Self, String> {
        Self::run_from(cfg, units, backend, observe, history)
    }

    /// Stops the scheduler and gives what the run learned, for the next one. Nothing is written anywhere: keeping it
    /// between runs is the caller's.
    pub fn stop(mut self) -> History {
        self.end().unwrap_or_default()
    }

    fn end(&mut self) -> Option<History> {
        self.shared.stop.store(true, SeqCst);
        self.shared.wake();
        self.thread.take().and_then(|t| t.join().ok())
    }

    fn run<B: Backend>(cfg: RunCfg, units: Vec<UnitCfg>, backend: Arc<B>, observe: Option<Observe>) -> Result<Self, String> {
        Self::run_from(cfg, units, backend, observe, None)
    }

    fn run_from<B: Backend>(
        cfg: RunCfg,
        units: Vec<UnitCfg>,
        backend: Arc<B>,
        observe: Option<Observe>,
        history: Option<&History>,
    ) -> Result<Self, String> {
        cfg.validate()?;
        let pools = units.iter().map(|u| u.pool + 1).max().unwrap_or(0);
        let pool_of: Vec<usize> = units.iter().map(|u| u.pool).collect();
        let mut planner = Planner::new(cfg.plan.clone(), units)?;
        if let Some(history) = history {
            planner.learn(history)?;
        }
        let shared = Arc::new(Shared {
            slots: (0..planner.units()).map(|_| Slot::default()).collect(),
            backend,
            fresh: Mutex::new(Vec::new()),
            has_fresh: AtomicBool::new(false),
            stop: AtomicBool::new(false),
            rounds: AtomicU64::new(0),
            scheduler: OnceLock::new(),
            ring: cfg.ring,
            pools,
            observe,
            signal: Mutex::new(None),
        });
        let (jobs, job_rx) = channel::<(usize, Instant)>();
        let (done, done_rx) = channel::<(usize, Result<(), String>, f64)>();
        let job_rx = Arc::new(Mutex::new(job_rx));
        for i in 0..cfg.loaders {
            let (shared, job_rx, done) = (shared.clone(), job_rx.clone(), done.clone());
            std::thread::Builder::new()
                .name(format!("offload-loader-{i}"))
                .spawn(move || loader(shared, job_rx, done))
                .map_err(|e| e.to_string())?;
        }
        let s = shared.clone();
        let thread = std::thread::Builder::new()
            .name("offload-scheduler".into())
            .spawn(move || schedule(s, planner, cfg, pool_of, jobs, done_rx))
            .map_err(|e| e.to_string())?;
        let _ = shared.scheduler.set(thread.thread().clone());
        Ok(Self { shared, thread: Some(thread) })
    }

    /// A ring of this thread's own into the scheduler.
    pub fn notifier(&self) -> Notifier {
        Notifier::new(&self.shared)
    }

    /// The holds of this scheduler's units (keep.rs).
    pub fn keeps(&self) -> crate::keep::Keeps {
        crate::keep::Keeps::new(self.notifier(), self.shared.slots.len())
    }

    pub fn resident(&self, unit: usize) -> bool {
        self.shared.slots[unit].state.load(SeqCst) == READY
    }

    /// Rounds of the scheduler's loop so far (each drain of the rings).
    pub fn rounds(&self) -> u64 {
        self.shared.rounds.load(SeqCst)
    }
}

impl Drop for Offload {
    fn drop(&mut self) {
        self.end();
    }
}

impl Notifier {
    fn new(shared: &Arc<Shared>) -> Self {
        let (ring, rx) = RingBuffer::new(shared.ring);
        shared.fresh.lock().unwrap().push(rx);
        shared.has_fresh.store(true, SeqCst);
        shared.wake();
        Notifier { ring, shared: shared.clone() }
    }

    /// Another ring into the same scheduler, for another thread.
    pub fn fork(&self) -> Notifier {
        Notifier::new(&self.shared)
    }

    fn push(&mut self, mut msg: Msg) {
        loop {
            match self.ring.push(msg) {
                Ok(()) => break,
                Err(PushError::Full(m)) => {
                    msg = m;
                    self.shared.wake();
                    std::thread::yield_now();
                }
            }
        }
        self.shared.wake();
    }

    pub fn notify(&mut self, event: Event) {
        let now = Instant::now();
        if let (Event::Signal(kind), true) = (event, self.shared.observe.is_some()) {
            *self.shared.signal.lock().unwrap() = Some((kind, now));
        }
        self.push(Msg::Event(event, now));
    }

    /// A use of `units` together by `batch`, which does without those not in memory (the blocks of one model, which it
    /// reads itself). It is learned from, and a unit loads only where the plan has room for it, while `wait` loads
    /// it whatever it costs. One message and one time for all: told one by one, the blocks not told yet would look
    /// due and take the place of those just used.
    pub fn used(&mut self, units: &Arc<[usize]>, batch: u64) {
        self.push(Msg::Used { units: units.clone(), batch, at: Instant::now() });
    }

    /// The unit is needed now: load it if it is not in memory, switched off or not.
    pub fn prefetch(&mut self, unit: usize) {
        self.notify(Event::On { unit });
    }

    /// A use of `unit` by `batch`: returns once it is in memory, and it stays there while the guard lives.
    pub fn wait(&mut self, unit: usize, batch: u64) -> Result<Guard, String> {
        let shared = self.shared.clone();
        let slot = shared.slots.get(unit).ok_or_else(|| format!("no unit {unit}"))?;
        let seen = slot.outcomes.load(SeqCst);
        slot.busy.fetch_add(1, SeqCst);
        let mut guard = Guard { shared: self.shared.clone(), unit, since: None };
        let asked = Instant::now();
        let was_ready = slot.state.load(SeqCst) == READY;
        self.push(Msg::Want { unit, batch, at: asked });
        let ready = |s: u8| s == READY || (s == FAILED && slot.outcomes.load(SeqCst) > seen);
        if !ready(slot.state.load(SeqCst)) {
            let mut g = slot.lock.lock().unwrap();
            while !ready(slot.state.load(SeqCst)) {
                g = slot.changed.wait(g).unwrap();
            }
        }
        if slot.state.load(SeqCst) == FAILED {
            return Err(slot.error.lock().unwrap().clone().unwrap_or_default());
        }
        self.shared.backend.ready(unit)?;
        if self.shared.observe.is_some() {
            let signal = self.shared.signal.lock().unwrap().map(|(kind, at)| (kind, asked.saturating_duration_since(at).as_secs_f64()));
            self.shared.tell(Fact::Used { unit, batch, ready: was_ready, wait_s: asked.elapsed().as_secs_f64(), signal });
            guard.since = Some(Instant::now());
        }
        Ok(guard)
    }
}

impl Guard {
    pub fn unit(&self) -> usize {
        self.unit
    }
}

impl Drop for Guard {
    fn drop(&mut self) {
        self.shared.slots[self.unit].busy.fetch_sub(1, SeqCst);
        self.shared.wake();
        if let Some(since) = self.since {
            self.shared.tell(Fact::Released { unit: self.unit, held_s: since.elapsed().as_secs_f64() });
        }
    }
}

/// A load takes from the moment the plan asked for it: the wait for a free loader is part of it.
fn loader(shared: Arc<Shared>, jobs: Arc<Mutex<Receiver<(usize, Instant)>>>, done: Sender<(usize, Result<(), String>, f64)>) {
    loop {
        let job = jobs.lock().unwrap().recv();
        let Ok((unit, t)) = job else { return };
        let result = shared.backend.load(unit);
        if done.send((unit, result, t.elapsed().as_secs_f64())).is_err() {
            return;
        }
        shared.wake();
    }
}

fn schedule(
    shared: Arc<Shared>,
    mut planner: Planner,
    cfg: RunCfg,
    pool_of: Vec<usize>,
    jobs: Sender<(usize, Instant)>,
    done: Receiver<(usize, Result<(), String>, f64)>,
) -> History {
    let epoch = Instant::now();
    let secs = |t: Instant| t.saturating_duration_since(epoch).as_secs_f64();
    let poll = Duration::from_secs_f64(cfg.poll_s);
    let spin = Duration::from_micros(cfg.spin_us);
    let mut rings: Vec<Consumer<Msg>> = Vec::new();
    let mut wake_at: Option<f64> = None;
    let mut next_poll = Instant::now();
    // no activity yet: nothing to spin for at the start
    let mut active = Instant::now().checked_sub(spin).unwrap_or_else(Instant::now);
    let mut off = vec![false; pool_of.len()];
    // who asked for each unit since it was last in memory, and what its running load began with
    let mut asked: Vec<Option<By>> = vec![None; pool_of.len()];
    let mut began: Vec<(By, Option<(u32, f64)>)> = vec![(By::Plan, None); pool_of.len()];
    let room = |unit: usize| shared.backend.headroom(pool_of[unit]);
    while !shared.stop.load(SeqCst) {
        shared.rounds.fetch_add(1, SeqCst);
        if shared.has_fresh.swap(false, SeqCst) {
            rings.append(&mut shared.fresh.lock().unwrap());
        }
        let mut changed = false;
        for ring in &mut rings {
            while let Ok(msg) = ring.pop() {
                changed = true;
                match msg {
                    Msg::Event(Event::Signal(kind), t) => planner.signal(secs(t), kind),
                    Msg::Event(Event::Next { unit, in_s }, t) if unit < planner.units() => planner.next(secs(t), unit, in_s),
                    Msg::Event(Event::Off { unit }, _) if unit < planner.units() => {
                        off[unit] = true;
                        planner.off(unit)
                    }
                    Msg::Event(Event::On { unit }, t) if unit < planner.units() => {
                        off[unit] = false;
                        if asked[unit].is_none() && shared.slots[unit].state.load(SeqCst) != READY {
                            asked[unit] = Some(By::Prefetch);
                        }
                        planner.on(secs(t), unit)
                    }
                    Msg::Event(Event::Next { .. } | Event::Off { .. } | Event::On { .. }, _) => {}
                    Msg::Want { unit, batch, at } => {
                        off[unit] = false;
                        if shared.slots[unit].state.load(SeqCst) != READY {
                            asked[unit] = Some(By::Use);
                        }
                        planner.want(secs(at), unit, batch)
                    }
                    Msg::Used { units, batch, at } => {
                        units.iter().filter(|&&u| u < shared.slots.len()).for_each(|&u| planner.used(secs(at), u, batch));
                    }
                }
            }
        }
        while let Ok((unit, result, took)) = done.try_recv() {
            changed = true;
            let slot = &shared.slots[unit];
            match result {
                Ok(()) => {
                    planner.loaded(unit, took);
                    slot.outcomes.fetch_add(1, SeqCst);
                    slot.set(READY);
                    if shared.observe.is_some() {
                        let (by, signal) = began[unit];
                        shared.tell(Fact::Loaded { unit, took_s: took, headroom: room(unit), by, signal });
                    }
                }
                Err(e) => {
                    planner.failed(unit);
                    *slot.error.lock().unwrap() = Some(e);
                    slot.outcomes.fetch_add(1, SeqCst);
                    slot.set(FAILED);
                    shared.tell(Fact::Failed { unit, took_s: took });
                }
            }
        }
        let now = Instant::now();
        let due = now >= next_poll || wake_at.is_some_and(|w| secs(now) >= w);
        if changed || due {
            for (u, slot) in shared.slots.iter().enumerate() {
                planner.set_busy(u, slot.busy.load(SeqCst) > 0);
            }
            let headroom: Vec<isize> = (0..shared.pools).map(|p| shared.backend.headroom(p)).collect();
            let plan = planner.plan(secs(now), &headroom);
            for u in plan.unload {
                let slot = &shared.slots[u];
                let evicting = slot.state.compare_exchange(READY, EVICTING, SeqCst, SeqCst).is_ok();
                if evicting && slot.busy.load(SeqCst) == 0 {
                    shared.backend.unload(u);
                    slot.set(UNLOADED);
                    let before = headroom[pool_of[u]];
                    let why = if off[u] { Why::Off } else if before < 0 { Why::Short } else { Why::Plan };
                    shared.tell(Fact::Unloaded { unit: u, why, headroom: before });
                } else {
                    if evicting {
                        slot.set(READY);
                    }
                    planner.kept(u);
                }
            }
            for u in plan.load {
                let signal = shared.signal.lock().unwrap().map(|(kind, at)| (kind, now.saturating_duration_since(at).as_secs_f64()));
                began[u] = (asked[u].take().unwrap_or(By::Plan), signal);
                shared.slots[u].set(LOADING);
                if jobs.send((u, Instant::now())).is_err() {
                    return planner.history();
                }
            }
            wake_at = plan.wake_at;
            next_poll = now + poll;
        }
        if changed {
            active = now;
            continue;
        }
        if now.duration_since(active) < spin {
            std::hint::spin_loop();
            continue;
        }
        let mut until = next_poll.saturating_duration_since(now);
        if let Some(w) = wake_at {
            until = until.min(Duration::from_secs_f64((w - secs(now)).max(0.0)));
        }
        std::thread::park_timeout(until);
    }
    planner.history()
}
