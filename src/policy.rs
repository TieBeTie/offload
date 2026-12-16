//! What a unit is worth in memory, in seconds of expected wait, and what leaves when memory is short.
//!
//! The loss of a unit is the wait its absence would cost: P(used within its load time) · max(0, lead − slack). The
//! lead is its load time · its weight (1 + the misses the plan caused: a miss is the error that must not repeat, and
//! a unit that came late is trusted with a longer load). The slack is 0 for the first block of a model; a later
//! block is used `slack` after the first, for certain, so only the part of its lead the slack does not cover can be
//! waited for, and P is the first block's. A use known from
//! the graph's order is certain, and counts only while it is nearer than a reload (load time · spare): a farther one is
//! reloaded in time. Memory is free while the headroom above the reserve holds the bytes; beyond it, its price is the
//! loss of what would have to leave. Rule 4: the lowest loss per byte leaves first (Belady's farthest use among
//! equals, an unknown use counting as farthest), unless fewer units lose less in all: a small need does not send a
//! large unit away.

/// One unit as the policy sees it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct View {
    pub bytes: usize,
    pub load_s: f64,
    pub loaded: bool,
    /// in use or being loaded: never leaves
    pub busy: bool,
    /// a use known from the graph, s from now
    pub next_s: Option<f64>,
    /// P(used within load_s), 1 for a cold first unit
    pub p: f64,
    /// what a wait for this unit weighs: 1, 1 + its misses for a unit that was missed after the plan sent it away
    pub weight: f64,
    /// how long after its model's first block this one is used, s (0 for a first block): that much of its load is
    /// covered by the blocks computed before it
    pub slack: f64,
}

impl View {
    /// The load time the unit is trusted with: its measured one, longer by each miss.
    pub fn lead(&self) -> f64 {
        self.load_s * self.weight
    }
}

pub fn loss(v: &View, spare: f64) -> f64 {
    let load = v.lead();
    match v.next_s {
        Some(next) if next <= load * spare => load,
        Some(_) => 0.0,
        None => v.p * (load - v.slack).max(0.0),
    }
}

/// The units to free, in order, for `need` bytes, None if all that may leave is not enough. They are taken by the
/// lowest loss per byte; then one the others make needless stays, the costliest first; and a single unit that is
/// enough alone leaves instead when it loses less than they do in all.
pub fn evict(views: &[View], need: usize, spare: f64) -> Option<Vec<usize>> {
    let mut order: Vec<usize> = (0..views.len()).filter(|&i| views[i].loaded && !views[i].busy).collect();
    let cost = |i: usize| loss(&views[i], spare);
    let per_byte = |i: usize| cost(i) / views[i].bytes.max(1) as f64;
    let far = |i: usize| views[i].next_s.unwrap_or(f64::INFINITY);
    order.sort_by(|&a, &b| per_byte(a).total_cmp(&per_byte(b)).then(far(b).total_cmp(&far(a))));
    let (mut freed, mut out) = (0usize, Vec::new());
    for &i in &order {
        if freed >= need {
            break;
        }
        freed += views[i].bytes;
        out.push(i);
    }
    if freed < need {
        return None;
    }
    let mut costly = out.clone();
    costly.sort_by(|&a, &b| cost(b).total_cmp(&cost(a)));
    for i in costly {
        if cost(i) > 0.0 && freed - views[i].bytes >= need {
            freed -= views[i].bytes;
            out.retain(|&o| o != i);
        }
    }
    let alone = order.iter().copied().filter(|&i| views[i].bytes >= need).min_by(|&a, &b| cost(a).total_cmp(&cost(b)).then(far(b).total_cmp(&far(a))));
    match alone {
        Some(i) if need > 0 && cost(i) < out.iter().map(|&o| cost(o)).sum::<f64>() => Some(vec![i]),
        _ => Some(out),
    }
}

/// The price, in seconds of expected wait, of holding `bytes` more with `headroom` bytes above the reserve: 0 while
/// they fit, else the loss of what would leave for them, None if they cannot fit.
pub fn price(views: &[View], bytes: usize, headroom: isize, spare: f64) -> Option<f64> {
    let short = bytes as i128 - headroom as i128;
    if short <= 0 {
        return Some(0.0);
    }
    let need = usize::try_from(short).ok()?;
    evict(views, need, spare).map(|out| out.iter().map(|&i| loss(&views[i], spare)).sum())
}
