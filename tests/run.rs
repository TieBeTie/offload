//! The running scheduler: notify, prefetch and wait from any number of threads, each with its own ring, a backend
//! that does the loads. The backend here is a fake that sleeps for its load and counts its memory.

use predictive_offloading::chance::GapsCfg;
use predictive_offloading::planner::{PlanCfg, UnitCfg};
use predictive_offloading::run::{Backend, By, Event, Fact, Offload, RunCfg, Why};
use predictive_offloading::stats::Estimate;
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
            load_cost: 0.0,
            stay: 0.0,
        },
        ring: 1024,
        spin_us: 200,
        poll_s: 0.02,
        loaders: 2,
    }
}

fn units(n: usize) -> Vec<UnitCfg> {
    (0..n).map(|_| UnitCfg { bytes: BYTES, pool: 0, head: None }).collect()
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
    let all = units(6);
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

fn observed(fake: Arc<Fake>, n: usize) -> (Offload, Arc<Mutex<Vec<Fact>>>) {
    let facts = Arc::new(Mutex::new(Vec::new()));
    let f = facts.clone();
    let off = Offload::start_observed(cfg(), units(n), fake, Arc::new(move |fact| f.lock().unwrap().push(fact))).unwrap();
    (off, facts)
}

fn until(what: impl Fn() -> bool) -> bool {
    let t = Instant::now();
    while !what() && t.elapsed() < Duration::from_secs(5) {
        std::thread::sleep(Duration::from_millis(5));
    }
    what()
}

/// Whoever measures the scheduler is told each load with its time and each use with its wait: the first use of a
/// unit not in memory waited for its load, the second found it there.
#[test]
fn the_observer_is_told_each_load_and_how_long_each_use_waited() {
    let (off, facts) = observed(Fake::new(40, 1 << 30), 1);
    let mut n = off.notifier();
    drop(n.wait(0, 7).unwrap());
    drop(n.wait(0, 8).unwrap());
    let facts = facts.lock().unwrap().clone();
    let loads: Vec<_> = facts.iter().filter_map(|f| if let Fact::Loaded { unit, took_s, .. } = f { Some((*unit, *took_s)) } else { None }).collect();
    assert_eq!(loads.len(), 1, "{facts:?}");
    assert!(loads[0].0 == 0 && loads[0].1 >= 0.04, "{loads:?}");
    let uses: Vec<_> = facts.iter().filter_map(|f| if let Fact::Used { unit: 0, batch, ready, wait_s, .. } = f { Some((*batch, *ready, *wait_s)) } else { None }).collect();
    assert_eq!(uses.len(), 2, "{facts:?}");
    assert!(uses[0].0 == 7 && !uses[0].1 && uses[0].2 >= 0.04, "the cold use waited for the load: {uses:?}");
    assert!(uses[1].0 == 8 && uses[1].1 && uses[1].2 < 0.02, "the second found it in memory: {uses:?}");
}

/// A load is told with who asked for it: a use that had to wait (a miss), a prefetch, or the plan on its own
/// (a forecast); and with the last signal before the load began and its age.
#[test]
fn a_load_is_told_with_who_asked_for_it() {
    let (off, facts) = observed(Fake::new(1, 1 << 30), 3);
    let mut n = off.notifier();
    n.notify(Event::Signal(5));
    drop(n.wait(0, 0).unwrap());
    n.prefetch(1);
    assert!(until(|| off.resident(1)));
    n.notify(Event::Next { unit: 2, in_s: 0.0 });
    assert!(until(|| off.resident(2)));
    assert!(until(|| facts.lock().unwrap().iter().filter(|f| matches!(f, Fact::Loaded { .. })).count() == 3));
    let by = |u: usize| facts.lock().unwrap().iter().find_map(|f| match f {
        Fact::Loaded { unit, by, signal, .. } if *unit == u => Some((*by, *signal)),
        _ => None,
    }).unwrap();
    assert_eq!(by(0).0, By::Use);
    assert_eq!(by(1).0, By::Prefetch);
    assert_eq!(by(2).0, By::Plan);
    assert!(matches!(by(0).1, Some((5, age)) if age < 1.0), "the signal before the load: {:?}", by(0).1);
}

/// A use names the last signal before it and how long ago it came: whether a signal comes early enough is read
/// from this.
#[test]
fn a_use_names_the_signal_before_it_and_its_age() {
    let (off, facts) = observed(Fake::new(1, 1 << 30), 1);
    let mut n = off.notifier();
    drop(n.wait(0, 0).unwrap());
    n.notify(Event::Signal(5));
    std::thread::sleep(Duration::from_millis(60));
    drop(n.wait(0, 1).unwrap());
    let facts = facts.lock().unwrap().clone();
    let signals: Vec<_> = facts.iter().filter_map(|f| if let Fact::Used { signal, .. } = f { Some(*signal) } else { None }).collect();
    assert_eq!(signals[0], None, "no signal before the first use");
    let (kind, age) = signals[1].expect("the signal before the second use");
    assert!(kind == 5 && (0.06..1.0).contains(&age), "{kind} {age}");
}

/// Each unload comes with its reason and the room of the unit's pool: switched off, or memory short.
#[test]
fn an_unload_is_told_with_its_reason() {
    let fake = Fake::new(1, 1 << 30);
    let (off, facts) = observed(fake.clone(), 2);
    let mut n = off.notifier();
    drop(n.wait(0, 0).unwrap());
    drop(n.wait(1, 0).unwrap());
    n.notify(Event::Off { unit: 0 });
    assert!(until(|| !off.resident(0)));
    fake.room.store(-1, Ordering::SeqCst);
    assert!(until(|| !off.resident(1)));
    let left: Vec<_> = facts.lock().unwrap().iter().filter_map(|f| if let Fact::Unloaded { unit, why, headroom } = f { Some((*unit, *why, *headroom)) } else { None }).collect();
    assert_eq!(left.len(), 2, "{left:?}");
    assert!(left[0].0 == 0 && left[0].1 == Why::Off && left[0].2 > 0, "{left:?}");
    assert!(left[1].0 == 1 && left[1].1 == Why::Short && left[1].2 < 0, "{left:?}");
}

#[test]
fn a_failed_load_is_told() {
    let fake = Arc::new(Fake { load_ms: 5, room: AtomicIsize::new(1 << 30), loads: Mutex::new(vec![]), readies: AtomicUsize::new(0), broken: Some(0) });
    let (off, facts) = observed(fake, 1);
    assert!(off.notifier().wait(0, 0).is_err());
    assert!(facts.lock().unwrap().iter().any(|f| matches!(f, Fact::Failed { unit: 0, .. })));
}

/// The end of a use is told with how long the unit was held: the time a unit lies in memory unused is the time it
/// was there less these.
#[test]
fn the_end_of_a_use_is_told_with_the_time_it_held_the_unit() {
    let (off, facts) = observed(Fake::new(1, 1 << 30), 1);
    let mut n = off.notifier();
    let guard = n.wait(0, 3).unwrap();
    std::thread::sleep(Duration::from_millis(50));
    assert!(!facts.lock().unwrap().iter().any(|f| matches!(f, Fact::Released { .. })), "still held");
    drop(guard);
    let held: Vec<_> = facts.lock().unwrap().iter().filter_map(|f| if let Fact::Released { unit: 0, held_s } = f { Some(*held_s) } else { None }).collect();
    assert!(held.len() == 1 && (0.05..1.0).contains(&held[0]), "{held:?}");
}

/// What a run learned leaves with it and the next run begins with it: the scheduler itself keeps no file.
#[test]
fn a_run_ends_with_its_history_and_the_next_begins_with_it() {
    let off = Offload::start(cfg(), units(1), Fake::new(30, 1 << 30)).unwrap();
    let mut n = off.notifier();
    drop(n.wait(0, 0).unwrap());
    let history = off.stop();
    assert_eq!(history.units[0].loads.len(), 1, "one load was measured");
    assert!(history.units[0].loads[0] >= 0.03);
    let next = Offload::start_from(cfg(), units(1), Fake::new(30, 1 << 30), None, Some(&history)).unwrap();
    assert_eq!(next.stop(), history, "nothing was added, nothing was lost");
    assert!(Offload::start_from(cfg(), units(2), Fake::new(30, 1 << 30), None, Some(&history)).is_err());
}
