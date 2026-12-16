//! The chance that a unit is used within a horizon, from a decaying history of gaps between its uses. Reference
//! values are computed by hand in each test.

use predictive_offloading::chance::{Gaps, GapsCfg};

fn gaps(half_life: f64, values: &[f64]) -> Gaps {
    let mut g = Gaps::new(GapsCfg { window: 16, half_life, warm_after: 3 });
    for &v in values {
        g.observe(v);
    }
    g
}

const EQUAL: f64 = f64::INFINITY;

/// Four gaps of 10 s, all of one weight: unused 6 s, the next use comes within 5 s for each of the four, and the
/// next gap, not seen yet, counts once in the denominator: 4 / 5.
#[test]
fn the_share_of_gaps_that_end_within_the_horizon_among_those_longer_than_the_pause() {
    let g = gaps(EQUAL, &[10.0; 4]);
    assert_eq!(g.within(0.0, 5.0), 0.0, "no gap ends in (0, 5]");
    assert!((g.within(6.0, 5.0) - 0.8).abs() < 1e-12);
    assert!((g.within(5.0, 5.0) - 0.8).abs() < 1e-12, "the horizon is closed: a gap of 10 ends within (5, 10]");
    assert_eq!(g.within(10.0, 5.0), 0.0, "unused longer than every gap seen: no expectation");
}

/// Half-life of one gap: the newest has weight 1, the one before it 1/2. Gaps 1 then 100.
#[test]
fn older_gaps_weigh_less() {
    let g = gaps(1.0, &[1.0, 100.0]);
    assert!((g.within(0.0, 2.0) - 0.5 / 2.5).abs() < 1e-12);
    assert!((g.within(0.0, 200.0) - 1.5 / 2.5).abs() < 1e-12);
}

/// A signal that no use followed is a miss: an infinite gap, in the denominator only.
#[test]
fn a_miss_lowers_the_chance_and_never_ends_within_a_horizon() {
    let mut g = gaps(EQUAL, &[1.0, 1.0]);
    g.observe(f64::INFINITY);
    assert!((g.within(0.0, 2.0) - 2.0 / 4.0).abs() < 1e-12);
}

#[test]
fn not_a_number_and_a_negative_gap_are_not_observations_and_the_window_drops_the_oldest() {
    let mut g = gaps(EQUAL, &[]);
    g.observe(f64::NAN);
    g.observe(-1.0);
    assert_eq!(g.len(), 0);
    let mut g = Gaps::new(GapsCfg { window: 2, half_life: EQUAL, warm_after: 1 });
    for v in [1.0, 50.0, 60.0] {
        g.observe(v);
    }
    assert_eq!(g.len(), 2);
    assert_eq!(g.within(0.0, 2.0), 0.0, "the gap of 1 s has left the window");
}

#[test]
fn warm_after_the_configured_number_of_gaps() {
    let mut g = gaps(EQUAL, &[1.0, 1.0]);
    assert!(!g.warm());
    g.observe(1.0);
    assert!(g.warm());
}

/// The chance is a step function of the pause s: it changes only where s + horizon reaches a gap or s passes one.
/// The first pause at or after `from` with a chance above `p` is one of those steps.
#[test]
fn the_first_pause_with_a_chance_above_a_threshold() {
    let g = gaps(EQUAL, &[10.0; 4]);
    assert_eq!(g.first_above(0.0, 5.0, 0.5), Some(5.0), "in (5, 10] four of five");
    assert_eq!(g.first_above(7.0, 5.0, 0.5), Some(7.0), "already above");
    assert_eq!(g.first_above(0.0, 5.0, 0.8), None, "never above 4/5");
    assert_eq!(g.first_above(11.0, 5.0, 0.0), None, "past every gap");
    let empty = gaps(EQUAL, &[]);
    assert_eq!(empty.first_above(0.0, 5.0, 0.0), None);
}

#[test]
fn a_config_out_of_its_range_is_refused() {
    assert!(GapsCfg { window: 0, half_life: 1.0, warm_after: 1 }.validate().is_err());
    assert!(GapsCfg { window: 4, half_life: 0.0, warm_after: 1 }.validate().is_err());
    assert!(GapsCfg { window: 4, half_life: 1.0, warm_after: 5 }.validate().is_err(), "warm after more gaps than kept");
    assert!(GapsCfg { window: 4, half_life: f64::INFINITY, warm_after: 4 }.validate().is_ok());
}
