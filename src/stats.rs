//! Measured costs and how they are estimated. An observation is one call (a block read, a copy, a load) or, through
//! `Batched`, one batch (a chunk, a phrase, a pass of blocks): its sum. The estimate is set in the configuration:
//! the median for the typical case, a quantile or Max for a guarded cost (wan-dit-lab's guarded profile takes the
//! maximum of loads and the minimum of compute), EWMA to follow a drift.

use serde::{Deserialize, Serialize};
use std::collections::VecDeque;

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", tag = "kind")]
pub enum Estimate {
    Median,
    /// q in [0, 1], the nearest rank
    Quantile { q: f64 },
    Max,
    Min,
    Mean,
    /// over every value seen, not only the window: x̂ ← αx + (1 − α)x̂
    Ewma { alpha: f64 },
}

/// The last `window` observations of one cost.
#[derive(Clone, Debug)]
pub struct Series {
    window: usize,
    estimate: Estimate,
    values: VecDeque<f64>,
    ewma: Option<f64>,
}

impl Series {
    pub fn new(window: usize, estimate: Estimate) -> Self {
        Self { window: window.max(1), estimate, values: VecDeque::new(), ewma: None }
    }

    /// A value that is not finite is not an observation.
    pub fn observe(&mut self, x: f64) {
        if !x.is_finite() {
            return;
        }
        if self.values.len() == self.window {
            self.values.pop_front();
        }
        self.values.push_back(x);
        if let Estimate::Ewma { alpha } = self.estimate {
            self.ewma = Some(self.ewma.map_or(x, |e| alpha * x + (1.0 - alpha) * e));
        }
    }

    /// The observations kept, oldest first.
    pub fn values(&self) -> impl Iterator<Item = f64> + '_ {
        self.values.iter().copied()
    }

    pub fn estimate(&self) -> Option<f64> {
        if self.values.is_empty() {
            return None;
        }
        let sorted = || {
            let mut v: Vec<f64> = self.values.iter().copied().collect();
            v.sort_by(f64::total_cmp);
            v
        };
        Some(match self.estimate {
            Estimate::Max => self.values.iter().copied().fold(f64::MIN, f64::max),
            Estimate::Min => self.values.iter().copied().fold(f64::MAX, f64::min),
            Estimate::Mean => self.values.iter().sum::<f64>() / self.values.len() as f64,
            Estimate::Median => {
                let v = sorted();
                let n = v.len();
                if n % 2 == 1 {
                    v[n / 2]
                } else {
                    (v[n / 2 - 1] + v[n / 2]) / 2.0
                }
            }
            Estimate::Quantile { q } => {
                let v = sorted();
                v[((q.clamp(0.0, 1.0) * (v.len() - 1) as f64).round() as usize).min(v.len() - 1)]
            }
            Estimate::Ewma { .. } => self.ewma?,
        })
    }

    pub fn len(&self) -> usize {
        self.values.len()
    }

    pub fn is_empty(&self) -> bool {
        self.values.is_empty()
    }
}

/// Per-batch statistics: the values of a batch add up, and the batch's sum is one observation of its series.
#[derive(Clone, Debug)]
pub struct Batched {
    series: Series,
    open: f64,
    count: usize,
}

impl Batched {
    pub fn new(series: Series) -> Self {
        Self { series, open: 0.0, count: 0 }
    }

    pub fn add(&mut self, x: f64) {
        if x.is_finite() {
            self.open += x;
            self.count += 1;
        }
    }

    /// The batch is over; an empty one is not an observation.
    pub fn end_batch(&mut self) {
        if self.count > 0 {
            self.series.observe(self.open);
        }
        (self.open, self.count) = (0.0, 0);
    }

    pub fn series(&self) -> &Series {
        &self.series
    }
}
