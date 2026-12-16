//! Holds: a unit the program wants in memory whatever the plan (its microphone is on, its user asked for it), kept
//! until the program lets it go. One way for every unit, where Daimo had three: a hold of Silero in the voice, a pin
//! of the recogniser, and for the eye only a prefetch, which held nothing.

use predictive_offloading::chance::GapsCfg;
use predictive_offloading::planner::{PlanCfg, UnitCfg};
use predictive_offloading::run::{Backend, Event, Offload, RunCfg};
use predictive_offloading::stats::Estimate;
use std::sync::atomic::{AtomicBool, AtomicIsize, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

const BYTES: usize = 100;

/// A backend whose load of unit 0 lasts until `open` is set.
struct Fake {
    room: AtomicIsize,
    open: AtomicBool,
}

impl Backend for Fake {
    fn load(&self, unit: usize) -> Result<(), String> {
        while unit == 0 && !self.open.load(Ordering::SeqCst) {
            std::thread::sleep(Duration::from_millis(1));
        }
        self.room.fetch_sub(BYTES as isize, Ordering::SeqCst);
        Ok(())
    }
    fn unload(&self, _unit: usize) {
        self.room.fetch_add(BYTES as isize, Ordering::SeqCst);
    }
    fn ready(&self, _unit: usize) -> Result<(), String> {
        Ok(())
    }
    fn headroom(&self, _pool: usize) -> isize {
        self.room.load(Ordering::SeqCst)
    }
}

fn started(open: bool, units: usize) -> (Offload, Arc<Fake>) {
    let fake = Arc::new(Fake { room: AtomicIsize::new(1 << 30), open: AtomicBool::new(open) });
    let cfg = RunCfg {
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
        ring: 64,
        spin_us: 200,
        poll_s: 0.02,
        loaders: 2,
    };
    let units = (0..units).map(|_| UnitCfg { bytes: BYTES, pool: 0, head: None }).collect();
    (Offload::start(cfg, units, fake.clone()).unwrap(), fake)
}

fn until(what: impl Fn() -> bool) -> bool {
    let t = Instant::now();
    while !what() && t.elapsed() < Duration::from_secs(5) {
        std::thread::sleep(Duration::from_millis(5));
    }
    what()
}

/// 2026-12-12, Daimo: with little free RAM the plan took Silero out after every phrase and loaded it for the next
/// one, 55 loads in an hour. A unit held stays while memory is short, and leaves once it is let go.
#[test]
fn a_unit_held_stays_while_memory_is_short_and_leaves_once_let_go() {
    let (off, fake) = started(true, 1);
    let keeps = off.keeps();
    keeps.want(0);
    assert_eq!(keeps.hold(0, 0), Ok(true));
    assert!(off.resident(0) && keeps.held(0));
    fake.room.store(-1, Ordering::SeqCst);
    std::thread::sleep(Duration::from_millis(100));
    assert!(off.resident(0), "held: stays");
    keeps.release(0);
    assert!(!keeps.held(0));
    assert!(until(|| !off.resident(0)), "let go and memory short: left");
}

/// A hold of a unit nobody wants held holds nothing: a sentence said with the microphone off does not keep its
/// voice in memory.
#[test]
fn a_hold_of_a_unit_not_wanted_holds_nothing() {
    let (off, fake) = started(true, 1);
    let keeps = off.keeps();
    assert_eq!(keeps.hold(0, 0), Ok(false));
    assert!(!keeps.held(0) && !off.resident(0), "it is not even loaded");
    keeps.want(0);
    assert_eq!(keeps.hold(0, 1), Ok(true));
    assert_eq!(keeps.hold(0, 2), Ok(true), "held already: once");
    keeps.release(0);
    fake.room.store(-1, Ordering::SeqCst);
    assert!(until(|| !off.resident(0)), "one release lets it all go");
}

/// F9 off while the recogniser still loads (its load takes seconds): the hold in flight must not land after the
/// release, or the model stays in memory with the microphone off, until the next F9 off.
#[test]
fn a_release_while_the_unit_loads_wins_over_the_hold_in_flight() {
    let (off, fake) = started(false, 1);
    let keeps = Arc::new(off.keeps());
    keeps.want(0);
    let holding = std::thread::spawn({
        let keeps = keeps.clone();
        move || keeps.hold(0, 0)
    });
    std::thread::sleep(Duration::from_millis(50));
    keeps.release(0);
    off.notifier().notify(Event::Off { unit: 0 });
    fake.open.store(true, Ordering::SeqCst);
    assert_eq!(holding.join().unwrap(), Ok(false), "the load ended after the release: nothing is held");
    assert!(!keeps.held(0));
    assert!(until(|| !off.resident(0)), "switched off and not held: left");
}

/// The holds of two units do not wait for each other: the voice is held while the recogniser still loads.
#[test]
fn a_hold_does_not_wait_for_the_load_of_another_unit() {
    let (off, fake) = started(false, 2);
    let keeps = Arc::new(off.keeps());
    keeps.want(0);
    keeps.want(1);
    let slow = std::thread::spawn({
        let keeps = keeps.clone();
        move || keeps.hold(0, 0)
    });
    std::thread::sleep(Duration::from_millis(30));
    assert_eq!(keeps.hold(1, 0), Ok(true));
    assert!(keeps.held(1) && !keeps.held(0) && !slow.is_finished(), "unit 0 still loads");
    fake.open.store(true, Ordering::SeqCst);
    assert_eq!(slow.join().unwrap(), Ok(true));
}
