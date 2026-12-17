//! The chance that a unit is used within a horizon, from a decaying history of the gaps between its uses (or between
//! a signal and the use that followed it). No distribution is assumed: the estimate is the weighted share of the gaps
//! seen,
//!
//!   P(next use within t | unused for s) = W(s < g ≤ s + t) / (W(g > s) + w_next),
//!
//! where the newest gap weighs 1, each older one half as much per `half_life` gaps, and w_next = 1 is the weight of
//! the next gap, not seen yet: with n equal gaps it is the order-statistics rule of hearing/keep.rs (a new gap outlasts
//! the k-th smallest of n with probability (n + 1 − k) / (n + 1)). A miss (a signal no use followed) is an infinite gap.

use serde::{Deserialize, Serialize};
use std::collections::VecDeque;

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct GapsCfg {
    /// gaps kept
    pub window: usize,
    /// in gaps: a gap `half_life` gaps older weighs half as much (infinite: all weigh the same)
    pub half_life: f64,
    /// gaps before the chance is trusted: until then the first unit of a model stays resident
    pub warm_after: usize,
}

impl GapsCfg {
    pub fn validate(&self) -> Result<(), String> {
        if self.window == 0 {
            return Err("gaps.window must be at least 1".into());
        }
        if self.half_life.is_nan() || self.half_life <= 0.0 {
            return Err(format!("gaps.half_life must be above 0, got {}", self.half_life));
        }
        if self.warm_after == 0 || self.warm_after > self.window {
            return Err(format!("gaps.warm_after must be in 1..={} (the window), got {}", self.window, self.warm_after));
        }
        Ok(())
    }
}

#[derive(Clone, Debug)]
pub struct Gaps {
    cfg: GapsCfg,
    /// oldest first
    values: VecDeque<f64>,
}

impl Gaps {
    pub fn new(cfg: GapsCfg) -> Self {
        Self { cfg, values: VecDeque::with_capacity(cfg.window) }
    }

    /// A gap in seconds; infinite for a miss. Not a number or negative: not an observation.
    pub fn observe(&mut self, g: f64) {
        if g.is_nan() || g < 0.0 {
            return;
        }
        if self.values.len() == self.cfg.window {
            self.values.pop_front();
        }
        self.values.push_back(g);
    }

    pub fn len(&self) -> usize {
        self.values.len()
    }

    pub fn is_empty(&self) -> bool {
        self.values.is_empty()
    }

    /// The gaps kept, oldest first; infinite for a miss.
    pub fn values(&self) -> impl Iterator<Item = f64> + '_ {
        self.values.iter().copied()
    }

    /// The shortest gap kept, None if none is finite.
    pub fn least(&self) -> Option<f64> {
        self.values.iter().copied().filter(|g| g.is_finite()).reduce(f64::min)
    }

    pub fn warm(&self) -> bool {
        self.values.len() >= self.cfg.warm_after
    }

    /// (gap, weight), the newest weighing 1.
    fn weighted(&self) -> impl Iterator<Item = (f64, f64)> + '_ {
        let n = self.values.len();
        let h = self.cfg.half_life;
        self.values.iter().enumerate().map(move |(i, &g)| {
            let age = (n - 1 - i) as f64;
            (g, if h.is_infinite() { 1.0 } else { 0.5f64.powf(age / h) })
        })
    }

    /// P(the next use comes within `t` seconds | unused for `s`).
    pub fn within(&self, s: f64, t: f64) -> f64 {
        let (mut hit, mut alive) = (0.0, 1.0);
        for (g, w) in self.weighted() {
            if g > s {
                alive += w;
                if g <= s + t {
                    hit += w;
                }
            }
        }
        hit / alive
    }

    /// The pause still to go, s, after `s` without a use: the median of the gaps longer than `s`, less `s`. None when
    /// there is none, or when a use more often than not did not come at all.
    pub fn median_after(&self, s: f64) -> Option<f64> {
        let mut left: Vec<f64> = self.values.iter().copied().filter(|&g| g > s).collect();
        left.sort_by(f64::total_cmp);
        let g = *left.get(left.len().checked_sub(1)? / 2)?;
        g.is_finite().then_some(g - s)
    }

    /// The first pause at or after `from` at which `within(pause, t)` is above `p`, None if never. The chance is a
    /// step function of the pause that changes only where the pause reaches g − t or g, so those are the candidates.
    pub fn first_above(&self, from: f64, t: f64, p: f64) -> Option<f64> {
        let mut steps: Vec<f64> = std::iter::once(from)
            .chain(self.values.iter().flat_map(|&g| [g - t, g]))
            .filter(|&s| s >= from && s.is_finite())
            .collect();
        steps.sort_by(f64::total_cmp);
        steps.into_iter().find(|&s| self.within(s, t) > p)
    }
}
