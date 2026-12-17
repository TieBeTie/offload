//! What a unit is worth in memory and what leaves when memory is short. The loss of a unit is the expected wait, in
//! seconds, its absence would cost: its chance of use within its load time times that load time.

use predictive_offloading::policy::{evict, loss, price, View};

const SPARE: f64 = 1.5;

fn v(bytes: usize, load_s: f64, p: f64) -> View {
    View { bytes, load_s, loaded: true, busy: false, next_s: None, due_s: None, p, weight: 1.0 }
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

/// 2026-12-16, SD-Turbo with 2.3 GiB: for 0.1 GiB of room the plan sent away the UNet (1.6 GiB, back in 0.5 s) and
/// not the VAE (0.16 GiB, back in 0.04 s), because the UNet's loss per byte was lower. What leaves is what loses the
/// least in all, not per byte.
#[test]
fn a_small_need_does_not_send_away_a_large_unit_when_a_small_one_is_enough() {
    let (unet, vae) = (v(1600, 0.5, 0.5), v(156, 0.04, 1.0));
    // loss 0.25 and 0.04, per byte 0.00016 and 0.00026
    assert_eq!(evict(&[unet, vae], 100, SPARE), Some(vec![1]));
    assert_eq!(price(&[unet, vae], 100, 0, SPARE), Some(0.04));
    assert_eq!(evict(&[unet, vae], 200, SPARE), Some(vec![0]), "the small one is not enough: the large one alone");
}

/// The same hole from the other side: a unit taken first for its low loss per byte is kept when the ones taken after
/// it free enough without it.
#[test]
fn a_unit_the_others_make_needless_stays() {
    let views = [v(100, 1.0, 0.1), v(1000, 2.0, 1.0)];
    // per byte 0.001 and 0.002: unit 0 is taken first, then unit 1, which alone frees the 1000
    assert_eq!(evict(&views, 1000, SPARE), Some(vec![1]));
}

#[test]
fn of_two_single_units_that_are_enough_the_one_with_the_lower_loss_leaves() {
    let views = [v(500, 1.0, 0.9), v(300, 1.0, 0.2), v(300, 1.0, 0.5)];
    assert_eq!(evict(&views, 250, SPARE), Some(vec![1]));
}

/// Two units that lose nothing by leaving, one just used and one about to be: the one due last leaves, whatever
/// their order.
#[test]
fn of_units_that_lose_the_same_the_one_due_last_leaves() {
    let soon = View { due_s: Some(0.2), ..v(100, 1.0, 0.0) };
    let just_used = View { due_s: Some(9.0), ..v(100, 1.0, 0.0) };
    assert_eq!(evict(&[soon, just_used], 100, 1.5), Some(vec![1]));
    assert_eq!(evict(&[just_used, soon], 100, 1.5), Some(vec![0]));
    let unknown = v(100, 1.0, 0.0);
    assert_eq!(evict(&[soon, unknown], 100, 1.5), Some(vec![1]), "no signal tells of it: it is due last");
}
