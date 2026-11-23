//! The event schedule, for models used at moments not known in advance (the tutor's): a load starts its estimated
//! time before the expected use, a model unused for its idle time leaves, and when room is needed the one used
//! farthest ahead leaves first (Belady), the least recently used first when the order is not known.

use crate::stats::{Estimate, Series};
use serde::{Deserialize, Serialize};

/// One resource in memory: its size, when it is next used (s from now, None: not known), how long ago it was used.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Item {
    pub bytes: usize,
    pub next_use_s: Option<f64>,
    pub since_use_s: f64,
    /// in use now, or kept on purpose: never leaves
    pub pinned: bool,
}

/// Loaded and unused for `idle_s` (0: never while it is wanted).
pub fn idle_due(loaded: bool, unused_s: f64, idle_s: f64) -> bool {
    loaded && idle_s > 0.0 && unused_s >= idle_s
}

/// When to start a load estimated at `load_s` so that it is ready at `use_at_s`, `spare` times the estimate ahead,
/// never before now (0).
pub fn start_at(use_at_s: f64, load_s: f64, spare: f64) -> f64 {
    (use_at_s - load_s * spare).max(0.0)
}

/// The items to free, in order, for `need` bytes, None if all that may leave is not enough.
pub fn evict(items: &[Item], need: usize) -> Option<Vec<usize>> {
    let mut order: Vec<usize> = (0..items.len()).filter(|&i| !items[i].pinned).collect();
    // farthest next use first, an unknown one farthest of all, among equals the least recently used
    let far = |i: usize| items[i].next_use_s.unwrap_or(f64::INFINITY);
    order.sort_by(|&a, &b| far(b).total_cmp(&far(a)).then(items[b].since_use_s.total_cmp(&items[a].since_use_s)));
    let (mut freed, mut out) = (0usize, Vec::new());
    for i in order {
        if freed >= need {
            break;
        }
        freed += items[i].bytes;
        out.push(i);
    }
    (freed >= need).then_some(out)
}

/// How a model that is used in batches at moments not known in advance is kept.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct KeeperCfg {
    /// pauses kept, and how they are estimated (a quantile: the share of pauses that end before the model leaves)
    pub window: usize,
    pub estimate: Estimate,
    /// bounds of the idle time; under memory pressure the model leaves at min_idle_s
    pub min_idle_s: f64,
    pub max_idle_s: f64,
    /// the share of total RAM left to the system
    pub reserve_fraction: f64,
}

/// The idle time of a model from its pauses between batches, per-batch statistics: the uses of one batch (the pieces
/// of a phrase, the blocks of a chunk) are one, the pause is from the last use of a batch to the first of the next.
pub struct Keeper {
    cfg: KeeperCfg,
    pauses: Series,
    last: Option<(f64, u64)>,
}

impl Keeper {
    pub fn new(cfg: KeeperCfg) -> Self {
        Self { cfg, pauses: Series::new(cfg.window, cfg.estimate), last: None }
    }

    /// A use at `t_s` (any clock in seconds) by batch `batch`.
    pub fn used(&mut self, t_s: f64, batch: u64) {
        if let Some((last_t, last_batch)) = self.last {
            if last_batch != batch {
                self.pauses.observe(t_s - last_t);
            }
        }
        self.last = Some((t_s, batch));
    }

    /// The idle time after which the model leaves, `pressure`: RAM is under the reserve.
    pub fn idle_s(&self, pressure: bool) -> f64 {
        if pressure {
            return self.cfg.min_idle_s;
        }
        self.pauses.estimate().map_or(self.cfg.max_idle_s, |p| p.clamp(self.cfg.min_idle_s, self.cfg.max_idle_s))
    }

    pub fn unload_due(&self, unused_s: f64, pressure: bool) -> bool {
        unused_s >= self.idle_s(pressure)
    }

    /// RAM is under the reserve: `available` of `total` bytes.
    pub fn pressure(&self, total: usize, available: usize) -> bool {
        crate::budget::headroom(total, available, self.cfg.reserve_fraction) == 0
    }

    /// RAM under the reserve on this machine now (false when it cannot be read).
    pub fn pressure_now(&self) -> bool {
        crate::budget::physical_ram().is_some_and(|(total, available)| self.pressure(total, available))
    }
}
