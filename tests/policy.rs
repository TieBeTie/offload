//! What a unit is worth in memory and what leaves when memory is short. The loss of a unit is the expected wait, in
//! seconds, its absence would cost: its chance of use within its load time times that load time.

use offload::policy::{evict, loss, price, View};

const SPARE: f64 = 1.5;

fn v(bytes: usize, load_s: f64, p: f64) -> View {
    View { bytes, load_s, loaded: true, busy: false, next_s: None, p, weight: 1.0, slack: 0.0 }
}

#[test]
fn the_loss_is_the_chance_times_the_load_and_a_known_use_counts_as_certain_only_when_near() {
    assert!((loss(&v(1, 2.0, 0.25), SPARE) - 0.5).abs() < 1e-12);
    let near = View { next_s: Some(2.9), ..v(1, 2.0, 0.0) };
    assert_eq!(loss(&near, SPARE), 2.0, "used in 2.9 s, a reload takes 2 x 1.5: it would come late");
    let far = View { next_s: Some(3.1), ..v(1, 2.0, 0.9) };
    assert_eq!(loss(&far, SPARE), 0.0, "known far use: reloaded in time, nothing lost");
}

/// The lowest loss per byte leaves first, and only as many as the room needs.
#[test]
fn the_lowest_chance_of_near_use_per_byte_leaves_first() {
    let views = [v(100, 1.0, 0.5), v(400, 1.0, 0.5), v(100, 1.0, 0.1)];
    // loss per byte: 0.005, 0.00125, 0.001
    assert_eq!(evict(&views, 450, SPARE), Some(vec![2, 1]));
    assert_eq!(evict(&views, 50, SPARE), Some(vec![2]));
    assert_eq!(evict(&views, 0, SPARE), Some(vec![]));
}

#[test]
fn among_equals_the_farthest_known_use_leaves_first_and_an_unknown_one_counts_as_farthest() {
    let a = View { next_s: Some(10.0), ..v(100, 1.0, 0.0) };
    let b = View { next_s: Some(20.0), ..v(100, 1.0, 0.0) };
    let c = v(100, 1.0, 0.0);
    assert_eq!(evict(&[a, b, c], 300, SPARE), Some(vec![2, 1, 0]));
}

#[test]
fn a_busy_or_unloaded_unit_never_leaves_and_too_little_room_is_none() {
    let views = [View { busy: true, ..v(100, 1.0, 0.0) }, View { loaded: false, ..v(100, 1.0, 0.0) }, v(100, 1.0, 0.9)];
    assert_eq!(evict(&views, 100, SPARE), Some(vec![2]));
    assert_eq!(evict(&views, 101, SPARE), None);
}

/// Memory is free while the headroom above the reserve holds the bytes; beyond it, its price is the loss of what
/// would have to leave.
#[test]
fn the_price_of_memory_is_zero_with_room_and_the_loss_of_the_evicted_without() {
    let views = [v(100, 2.0, 0.5), v(100, 4.0, 0.5)];
    assert_eq!(price(&views, 100, 100, SPARE), Some(0.0));
    assert_eq!(price(&views, 150, 100, SPARE), Some(1.0), "50 bytes short: the cheaper one leaves, loss 1 s");
    assert_eq!(price(&views, 150, -50, SPARE), Some(3.0), "200 short: both");
    assert_eq!(price(&views, 400, 100, SPARE), None);
}
