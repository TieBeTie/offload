//! Holds: units the program wants in memory whatever the plan, until it lets them go. The plan weighs chances; a
//! hold is the program's own knowledge (its microphone is on, its user asked for the model), which no history gives.
//!
//! `want` opens a unit for holding, `hold` loads it if needed and keeps it, `release` lets it go and closes it. A
//! release wins over a hold in flight: a load that ends after it holds nothing. A hold of a unit that is not wanted
//! holds nothing and loads nothing, so whoever uses a unit may ask for a hold at each use without knowing whether
//! one is wanted now.

use crate::run::{Guard, Notifier};
use std::sync::{Mutex, OnceLock};

pub struct Keeps {
    /// the rings of the holds are forked from it, one for each unit held: a hold waits for its unit's load with its
    /// ring taken, and must not make the hold of another unit wait
    seed: Mutex<Notifier>,
    slots: Vec<Slot>,
}

#[derive(Default)]
struct Slot {
    ring: OnceLock<Mutex<Notifier>>,
    state: Mutex<State>,
}

#[derive(Default)]
struct State {
    wanted: bool,
    guard: Option<Guard>,
}

impl Keeps {
    pub fn new(seed: Notifier, units: usize) -> Self {
        Self { seed: Mutex::new(seed), slots: (0..units).map(|_| Slot::default()).collect() }
    }

    /// From now on `unit` may be held, until `release`.
    pub fn want(&self, unit: usize) {
        if let Some(slot) = self.slots.get(unit) {
            slot.state.lock().unwrap().wanted = true;
        }
    }

    /// Holds `unit` in memory until `release`, where it is wanted: a use of it by `batch` that loads it when it is not
    /// there (blocking, as `Notifier::wait`). Says whether it is held now.
    pub fn hold(&self, unit: usize, batch: u64) -> Result<bool, String> {
        let slot = self.slots.get(unit).ok_or_else(|| format!("no unit {unit}"))?;
        {
            let state = slot.state.lock().unwrap();
            if !state.wanted || state.guard.is_some() {
                return Ok(state.wanted);
            }
        }
        let ring = slot.ring.get_or_init(|| Mutex::new(self.seed.lock().unwrap().fork()));
        let guard = ring.lock().unwrap().wait(unit, batch)?;
        let mut state = slot.state.lock().unwrap();
        if state.wanted && state.guard.is_none() {
            state.guard = Some(guard);
        }
        Ok(state.wanted)
    }

    /// Lets `unit` go: the plan decides on it again, and a hold in flight holds nothing.
    pub fn release(&self, unit: usize) {
        if let Some(slot) = self.slots.get(unit) {
            *slot.state.lock().unwrap() = State::default();
        }
    }

    pub fn held(&self, unit: usize) -> bool {
        self.slots.get(unit).is_some_and(|slot| slot.state.lock().unwrap().guard.is_some())
    }
}
