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
