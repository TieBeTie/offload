//! The event schedule, for models used at moments not known in advance (the tutor's): a load starts its estimated
//! time before the expected use, a model unused for its idle time leaves, and when room is needed the one used
//! farthest ahead leaves first (Belady), the least recently used first when the order is not known.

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
