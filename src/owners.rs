//! The backend of owners: each unit's load and unload are its owner's own code (a recognizer's thread, a voice, an
//! ONNX session built in place), run on the scheduler's loader threads; each pool's headroom is a function the program
//! gives (RAM from the system, a card from its driver). Owners register after the scheduler starts, once per unit.

use crate::run::Backend;
use std::sync::OnceLock;

type Load = Box<dyn Fn() -> Result<(), String> + Send + Sync>;
type Unload = Box<dyn Fn() + Send + Sync>;
type Headroom = Box<dyn Fn() -> isize + Send + Sync>;

pub struct Owner {
    load: Load,
    unload: Unload,
}

impl Owner {
    pub fn new(load: impl Fn() -> Result<(), String> + Send + Sync + 'static, unload: impl Fn() + Send + Sync + 'static) -> Self {
        Self { load: Box::new(load), unload: Box::new(unload) }
    }
}

pub struct Owners {
    units: Vec<OnceLock<Owner>>,
    pools: Vec<Headroom>,
}

impl Owners {
    /// `units` units, and the headroom of each pool in order.
    pub fn new(units: usize, pools: Vec<Headroom>) -> Self {
        Self { units: (0..units).map(|_| OnceLock::new()).collect(), pools }
    }

    pub fn own(&self, unit: usize, owner: Owner) -> Result<(), String> {
        let slot = self.units.get(unit).ok_or_else(|| format!("no unit {unit}"))?;
        slot.set(owner).map_err(|_| format!("unit {unit} has an owner already"))
    }
}

impl Backend for Owners {
    fn load(&self, unit: usize) -> Result<(), String> {
        let owner = self.units.get(unit).and_then(OnceLock::get).ok_or_else(|| format!("unit {unit}: no owner"))?;
        (owner.load)()
    }

    fn unload(&self, unit: usize) {
        if let Some(owner) = self.units.get(unit).and_then(OnceLock::get) {
            (owner.unload)();
        }
    }

    fn headroom(&self, pool: usize) -> isize {
        self.pools.get(pool).map_or(0, |f| f())
    }
}
