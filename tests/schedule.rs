use offload::schedule::{evict, idle_due, start_at, Item};

#[test]
fn a_model_unused_for_its_idle_time_unloads_and_only_then() {
    assert!(idle_due(true, 300.0, 300.0));
    assert!(!idle_due(true, 299.0, 300.0));
    assert!(!idle_due(false, 999.0, 300.0));
    assert!(!idle_due(true, 9999.0, 0.0), "0: never");
}

#[test]
fn a_load_starts_its_estimated_time_before_the_use_with_the_spare() {
    assert!((start_at(10.0, 1.0, 1.5) - 8.5).abs() < 1e-12);
    assert_eq!(start_at(0.5, 1.0, 1.0), 0.0, "late already: at once");
}

fn item(bytes: usize, next_use_s: Option<f64>, since_use_s: f64) -> Item {
    Item { bytes, next_use_s, since_use_s, pinned: false }
}

/// Known order: the farthest next use leaves first, and only as many as the room needs.
#[test]
fn the_farthest_next_use_leaves_first() {
    let items = [item(100, Some(1.0), 0.0), item(100, Some(30.0), 0.0), item(100, Some(5.0), 0.0)];
    assert_eq!(evict(&items, 150), Some(vec![1, 2]));
    assert_eq!(evict(&items, 50), Some(vec![1]));
    assert_eq!(evict(&items, 0), Some(vec![]));
}

/// No known order: the least recently used leaves first; an unknown next use counts as farther than any known one.
#[test]
fn without_an_order_the_least_recently_used_leaves_first() {
    let items = [item(100, None, 5.0), item(100, None, 50.0), item(100, Some(100.0), 99.0)];
    assert_eq!(evict(&items, 200), Some(vec![1, 0]));
}

#[test]
fn a_pinned_item_never_leaves_and_too_little_room_is_none() {
    let mut items = [item(100, Some(30.0), 0.0), item(100, Some(1.0), 0.0)];
    items[0].pinned = true;
    assert_eq!(evict(&items, 100), Some(vec![1]));
    assert_eq!(evict(&items, 150), None);
}

use offload::schedule::{Keeper, KeeperCfg};
use offload::stats::Estimate;

fn keeper() -> Keeper {
    Keeper::new(KeeperCfg { window: 32, estimate: Estimate::Quantile { q: 0.9 }, min_idle_s: 20.0, max_idle_s: 600.0, reserve_fraction: 0.125 })
}

/// The pauses between batches (phrases) set when the model leaves: a pause already longer than 90 % of the measured
/// ones is a long one. Uses inside one batch (the pieces of a phrase) are not pauses.
#[test]
fn the_model_leaves_when_the_pause_outlasts_the_measured_ones() {
    let mut k = keeper();
    assert_eq!(k.idle_s(false), 600.0, "nothing measured: the longest");
    for (t, batch) in [(0.0, 1), (0.5, 1), (1.0, 1), (31.0, 2), (61.0, 3), (91.0, 4), (121.0, 5)] {
        k.used(t, batch);
    }
    // four pauses of 30 s between the ends and starts of batches
    assert_eq!(k.idle_s(false), 30.0);
    assert!(!k.unload_due(29.0, false));
    assert!(k.unload_due(30.0, false));
}

/// A sudden load: when RAM falls under the reserve the model leaves at the shortest idle time; the bounds hold.
#[test]
fn under_memory_pressure_the_model_leaves_at_the_shortest_idle_time() {
    let mut k = keeper();
    for (t, b) in [(0.0, 1), (5.0, 2), (10.0, 3)] {
        k.used(t, b);
    }
    assert_eq!(k.idle_s(false), 20.0, "5 s pauses, but never under min_idle_s");
    let mut k = keeper();
    for (t, b) in [(0.0, 1), (5000.0, 2)] {
        k.used(t, b);
    }
    assert_eq!(k.idle_s(false), 600.0, "never over max_idle_s");
    assert_eq!(k.idle_s(true), 20.0, "pressure: the shortest");
    assert!(k.pressure(16 << 30, 1 << 30), "1 GB free of 16 is under the 2 GB reserve");
    assert!(!k.pressure(16 << 30, 4 << 30));
}
