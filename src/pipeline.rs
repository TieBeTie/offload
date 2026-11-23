//! The cyclic prefetch pipeline of wan-dit-lab (prefetch.rs, rows.rs): rows of weights go from the disk through
//! `host` staging slots in RAM to `device` slots on the card, one window ahead of the blocks that use them, in a
//! cyclic order. `simulate` is its timing model from measured costs, `choose` the smallest memory within the
//! throughput tolerance of the best.
//!
//! Two additions. `Producer::Thread`: a thread of its own reads the disk, so a read no longer holds back the
//! submission of the next block (`Inline` is wan-dit-lab's synchronous refill). RAM only (`device` 0, the tutor):
//! the compute reads the RAM slot itself, which is free again only when its block is done.

use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Candidate {
    pub host: usize,
    pub device: usize,
    pub host_bytes: usize,
    pub device_bytes: usize,
    pub seconds: f64,
}

/// Costs of one row, ms: its read from the disk, its copy to the card, the compute of its block, and how long the
/// submitting thread is busy with the block (a kernel launch on a card, the whole compute on the processor).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Costs {
    pub read: f64,
    pub copy: f64,
    pub compute: f64,
    pub host: f64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Producer {
    /// the thread that submits the blocks reads the disk itself, between two submissions
    Inline,
    /// a thread of its own reads the disk and queues the copy when the read is done
    Thread,
}

/// Seconds of one pass of `blocks` rows in steady state: three cyclic passes, the first one's startup omitted.
pub fn simulate(blocks: usize, host: usize, device: usize, c: Costs, disk: bool, producer: Producer) -> Option<f64> {
    let Costs { read, copy, compute, host: busy } = c;
    let ram_only = device == 0;
    let depth = if ram_only { host } else { device };
    if blocks == 0 || host == 0 || depth > blocks
        || [read, copy, compute, busy].iter().any(|x| !x.is_finite() || *x < 0.0) || compute == 0.0 {
        return None;
    }
    let read = if disk { read } else { 0.0 };
    let n = 3 * blocks;
    let (mut submit, mut reader, mut copy_end) = (0.0f64, 0.0f64, 0.0f64);
    let mut stage_free = vec![0.0f64; host];
    let mut ready = vec![0.0f64; n + depth];
    let mut finish = vec![0.0f64; n];
    // row j into its slot, free from `free` on (the end of the block that held it)
    let mut refill = |j: usize, free: f64, submit: &mut f64, ready: &mut Vec<f64>| {
        let stage = (j % blocks) % host;
        // RAM only: the slot is the compute's own, free when its block is done; else the staging slot is free when
        // its last row is on the card
        let wait = if ram_only { free } else { stage_free[stage] };
        let read_end = match producer {
            Producer::Inline => {
                *submit = submit.max(wait) + read;
                *submit
            }
            Producer::Thread => {
                reader = reader.max(wait) + read;
                reader
            }
        };
        if ram_only {
            ready[j] = read_end;
        } else {
            copy_end = read_end.max(copy_end).max(free) + copy;
            ready[j] = copy_end;
            stage_free[stage] = copy_end;
        }
    };
    for j in 0..depth {
        refill(j, 0.0, &mut submit, &mut ready);
    }
    for i in 0..n {
        let start = submit.max(ready[i]).max(if i == 0 { 0.0 } else { finish[i - 1] });
        finish[i] = start + compute;
        submit = start + busy;
        refill(i + depth, finish[i], &mut submit, &mut ready);
    }
    Some((finish[n - 1] - finish[2 * blocks - 1]) / 1000.0)
}

/// Of the candidates within `fps_tolerance` frames per second of the best that fit both budgets, the one with the
/// least memory.
pub fn choose(candidates: &[Candidate], host_budget: usize, device_budget: usize, frames: f64, fps_tolerance: f64)
    -> Option<Candidate> {
    if !frames.is_finite() || frames <= 0.0 || !fps_tolerance.is_finite() || fps_tolerance < 0.0 {
        return None;
    }
    let valid = |p: &&Candidate| p.seconds.is_finite() && p.seconds > 0.0 && p.host > 0
        && p.host_bytes <= host_budget && p.device_bytes <= device_budget;
    let best = candidates.iter().filter(valid).map(|p| frames / p.seconds).fold(0.0f64, f64::max);
    candidates.iter().filter(valid)
        .filter(|p| frames / p.seconds + 1e-10 * best.max(1.0) >= best - fps_tolerance)
        .min_by_key(|p| (p.host_bytes.saturating_add(p.device_bytes), p.device_bytes, p.host_bytes))
        .copied()
}
