//! The running scheduler: notify, prefetch and wait from any number of threads, each with its own ring, a backend
//! that does the loads. The backend here is a fake that sleeps for its load and counts its memory.

use offload::chance::GapsCfg;
use offload::planner::{PlanCfg, UnitCfg};
use offload::run::{Backend, Event, Offload, RunCfg};
use offload::stats::Estimate;
use std::sync::atomic::{AtomicIsize, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

const BYTES: usize = 100;

struct Fake {
    load_ms: u64,
    room: AtomicIsize,
    loads: Mutex<Vec<usize>>,
    readies: AtomicUsize,
    broken: Option<usize>,
}

impl Fake {
    fn new(load_ms: u64, room: isize) -> Arc<Self> {
        Arc::new(Self { load_ms, room: AtomicIsize::new(room), loads: Mutex::new(vec![]), readies: AtomicUsize::new(0), broken: None })
    }
    fn loads(&self) -> Vec<usize> {
        self.loads.lock().unwrap().clone()
    }
}

impl Backend for Fake {
    fn load(&self, unit: usize) -> Result<(), String> {
        std::thread::sleep(Duration::from_millis(self.load_ms));
        if self.broken == Some(unit) {
            return Err("broken file".into());
        }
        self.room.fetch_sub(BYTES as isize, Ordering::SeqCst);
        self.loads.lock().unwrap().push(unit);
        Ok(())
    }
    fn unload(&self, _unit: usize) {
        self.room.fetch_add(BYTES as isize, Ordering::SeqCst);
    }
    fn ready(&self, _unit: usize) -> Result<(), String> {
        self.readies.fetch_add(1, Ordering::SeqCst);
        Ok(())
    }
    fn headroom(&self, _pool: usize) -> isize {
        self.room.load(Ordering::SeqCst)
    }
}

fn cfg() -> RunCfg {
    RunCfg {
        plan: PlanCfg {
            gaps: GapsCfg { window: 16, half_life: f64::INFINITY, warm_after: 3 },
            load_window: 8,
            load_estimate: Estimate::Median,
            default_load_s: 0.05,
            spare: 1.5,
            rent_s_per_gib: vec![],
        },
        ring: 1024,
        spin_us: 200,
        poll_s: 0.02,
        loaders: 2,
    }
}

fn units(n: usize) -> Vec<UnitCfg> {
    (0..n).map(|_| UnitCfg { bytes: BYTES, first: false, pool: 0 }).collect()
}

#[test]
fn wait_loads_a_unit_on_demand_once_and_the_backend_fences_each_use() {
    let fake = Fake::new(30, 1 << 30);
    let off = Offload::start(cfg(), units(1), fake.clone()).unwrap();
    let mut n = off.notifier();
    drop(n.wait(0, 0).unwrap());
    drop(n.wait(0, 0).unwrap());
    assert_eq!(fake.loads(), vec![0]);
    assert_eq!(fake.readies.load(Ordering::SeqCst), 2);
}

/// F9 off, then F9 on: the prefetch of F9 switches the unit on again and loads it before any use.
#[test]
fn a_prefetch_after_off_loads_the_unit_again() {
    let fake = Fake::new(10, 1 << 30);
    let off = Offload::start(cfg(), units(1), fake.clone()).unwrap();
    let mut n = off.notifier();
    drop(n.wait(0, 0).unwrap());
    n.notify(Event::Off { unit: 0 });
    let t = Instant::now();
    while off.resident(0) && t.elapsed() < Duration::from_secs(5) {
        std::thread::sleep(Duration::from_millis(5));
    }
    assert!(!off.resident(0), "off: left");
    n.prefetch(0);
    let t = Instant::now();
    while !off.resident(0) && t.elapsed() < Duration::from_secs(5) {
        std::thread::sleep(Duration::from_millis(5));
    }
    assert!(off.resident(0), "the prefetch after off did not load it");
}

#[test]
fn a_prefetched_unit_is_ready_when_it_is_waited_for() {
    let fake = Fake::new(50, 1 << 30);
    let off = Offload::start(cfg(), units(1), fake.clone()).unwrap();
    let mut n = off.notifier();
    n.prefetch(0);
    std::thread::sleep(Duration::from_millis(400));
    let t = Instant::now();
    drop(n.wait(0, 0).unwrap());
    assert!(t.elapsed() < Duration::from_millis(25), "waited {:?} for a load of 50 ms prefetched 400 ms ago", t.elapsed());
}

#[test]
fn every_thread_has_its_own_ring_and_none_is_lost() {
    let fake = Fake::new(5, 1 << 30);
    let off = Arc::new(Offload::start(cfg(), units(4), fake.clone()).unwrap());
    let threads: Vec<_> = (0..4)
        .map(|u| {
            let off = off.clone();
            std::thread::spawn(move || {
                let mut n = off.notifier();
                for b in 0..50 {
                    n.notify(Event::Signal(u as u32));
                    drop(n.wait(u, b).unwrap());
                }
            })
        })
        .collect();
    for t in threads {
        t.join().unwrap();
    }
    let mut loads = fake.loads();
    loads.sort();
    assert_eq!(loads, vec![0, 1, 2, 3]);
}

/// notify only pushes into the ring: on the hot path it costs a few hundred nanoseconds, never a load.
#[test]
fn notify_is_cheap() {
    let fake = Fake::new(1, 1 << 30);
    let off = Offload::start(cfg(), units(1), fake).unwrap();
    let mut n = off.notifier();
    let count = 100_000;
    let t = Instant::now();
    for _ in 0..count {
        n.notify(Event::Signal(1));
    }
    let mean_ns = t.elapsed().as_nanos() as f64 / count as f64;
    assert!(mean_ns < 2_000.0, "mean notify {mean_ns:.0} ns");
}

#[test]
fn a_failed_load_is_an_error_for_whoever_waits() {
    let fake = Arc::new(Fake { broken: Some(0), ..Arc::try_unwrap(Fake::new(1, 1 << 30)).ok().unwrap() });
    let off = Offload::start(cfg(), units(1), fake).unwrap();
    let mut n = off.notifier();
    assert!(n.wait(0, 0).unwrap_err().contains("broken file"));
}

/// Memory runs short while a unit is in use: it stays until its guard is dropped, then leaves at the next poll.
#[test]
fn a_unit_in_use_stays_and_leaves_once_released_when_memory_is_short() {
    let fake = Fake::new(1, 1 << 30);
    let off = Offload::start(cfg(), units(1), fake.clone()).unwrap();
    let mut n = off.notifier();
    let guard = n.wait(0, 0).unwrap();
    fake.room.store(-1, Ordering::SeqCst);
    std::thread::sleep(Duration::from_millis(100));
    assert!(off.resident(0), "in use: stays");
    drop(guard);
    std::thread::sleep(Duration::from_millis(100));
    assert!(!off.resident(0), "released and memory short: left");
}

/// Idle, the scheduler parks: it wakes for its poll, not in a busy loop.
#[test]
fn the_scheduler_parks_when_idle() {
    let fake = Fake::new(1, 1 << 30);
    let off = Offload::start(RunCfg { poll_s: 0.05, ..cfg() }, units(1), fake).unwrap();
    std::thread::sleep(Duration::from_millis(50));
    let before = off.rounds();
    std::thread::sleep(Duration::from_millis(500));
    let rounds = off.rounds() - before;
    assert!(rounds <= 15, "{rounds} rounds in 0.5 s idle with a poll of 0.05 s");
}

#[test]
fn a_config_out_of_its_range_is_refused() {
    let fake = Fake::new(1, 1 << 30);
    assert!(Offload::start(RunCfg { ring: 0, ..cfg() }, units(1), fake.clone()).is_err());
    assert!(Offload::start(RunCfg { loaders: 0, ..cfg() }, units(1), fake.clone()).is_err());
    assert!(Offload::start(RunCfg { poll_s: 0.0, ..cfg() }, units(1), fake).is_err());
}

/// F9 off: `Event::Off` unloads a unit once it is not in use; the next `wait` loads it again.
#[test]
fn a_unit_switched_off_leaves_and_the_next_wait_brings_it_back() {
    let fake = Fake::new(1, 1 << 30);
    let off = Offload::start(cfg(), units(1), fake.clone()).unwrap();
    let mut n = off.notifier();
    drop(n.wait(0, 0).unwrap());
    n.notify(Event::Off { unit: 0 });
    std::thread::sleep(Duration::from_millis(100));
    assert!(!off.resident(0));
    drop(n.wait(0, 1).unwrap());
    assert!(off.resident(0));
    assert_eq!(fake.loads(), vec![0, 0]);
}

/// The blocks of one model, which a phrase reads itself when they are not held: each phrase notes their use, and the
/// scheduler holds only as many as there is room for, without swapping one for another of the same worth.
#[test]
fn units_only_used_never_take_more_than_the_room() {
    let fake = Fake::new(30, 2 * BYTES as isize + 50);
    let mut all = units(6);
    all.iter_mut().for_each(|u| u.first = true);
    let off = Offload::start(cfg(), all, fake.clone()).unwrap();
    let mut n = off.notifier();
    let blocks: Arc<[usize]> = (0..6).collect();
    for batch in 0..20 {
        n.used(&blocks, batch);
        std::thread::sleep(Duration::from_millis(80));
        let held = (0..6).filter(|&u| off.resident(u)).count();
        assert!(held <= 2, "{held} held with room for 2");
    }
    let t = Instant::now(); // one may be on its way in another's place
    while (0..6).filter(|&u| off.resident(u)).count() < 2 && t.elapsed() < Duration::from_secs(5) {
        std::thread::sleep(Duration::from_millis(5));
    }
    assert_eq!((0..6).filter(|&u| off.resident(u)).count(), 2, "the room is used");
    // each may be tried once, to measure its load
    assert!(fake.loads().len() <= 9, "swapped in turn: {:?}", fake.loads());
}
