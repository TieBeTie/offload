//! The planner: one rule for every unit of every model. Events in, loads, unloads and the next wake out; the clock
//! is the caller's, so each scenario is exact.

use predictive_offloading::chance::GapsCfg;
use predictive_offloading::planner::{History, Plan, PlanCfg, Planner, UnitCfg};
use predictive_offloading::stats::Estimate;

const BIG: isize = 1 << 40;

fn cfg() -> PlanCfg {
    PlanCfg {
        gaps: GapsCfg { window: 16, half_life: f64::INFINITY, warm_after: 3 },
        load_window: 8,
        load_estimate: Estimate::Median,
        default_load_s: 2.0,
        spare: 1.5,
        rent_s_per_gib: vec![],
        load_cost: 0.0,
        stay: 0.0,
    }
}

fn unit() -> UnitCfg {
    UnitCfg { bytes: 100, pool: 0 }
}


fn plan(p: &mut Planner, now: f64, headroom: isize) -> Plan {
    p.plan(now, &[headroom])
}

/// Rule 5: the first unit of a model, once the model is in use, is resident until its gaps are enough to judge. A
/// model never used (a recognizer not chosen) does not load for being first.
#[test]
fn a_first_unit_stays_resident_from_its_first_use_while_cold_and_an_unused_one_never_loads() {
    let mut p = Planner::new(cfg(), vec![unit(), unit()]).unwrap();
    assert!(plan(&mut p, 0.0, BIG).load.is_empty(), "never used: nothing");
    p.want(0.0, 0, 0);
    assert_eq!(plan(&mut p, 0.0, BIG).load, vec![0], "used: loads, the other still not");
    let mut q = Planner::new(PlanCfg { rent_s_per_gib: vec![1e9], ..cfg() }, vec![unit()]).unwrap();
    q.want(0.0, 0, 0);
    q.plan(0.0, &[BIG]);
    q.loaded(0, 2.0);
    assert!(q.plan(100.0, &[BIG]).unload.is_empty(), "cold: stays whatever its rent");
}

/// A unit that is asked for loads whatever it costs, evicting what the policy picks.
#[test]
fn a_wanted_unit_loads_even_without_room_and_the_cheapest_leaves_for_it() {
    let mut p = Planner::new(cfg(), vec![unit(), unit()]).unwrap();
    p.want(0.0, 0, 1);
    assert_eq!(plan(&mut p, 0.0, BIG).load, vec![0]);
    p.loaded(0, 2.0);
    p.want(1.0, 1, 2);
    let out = plan(&mut p, 1.0, 50);
    assert_eq!(out.unload, vec![0], "50 bytes of room for 100: unit 0, not wanted, leaves");
    assert_eq!(out.load, vec![1]);
}

/// Rules 1 and 4: uses every 10 s, a load of 2 s. Right after a use no use is expected within 2 s, so under
/// pressure the unit leaves; it is due again 8 s after its last use, when four uses in five came within 2 s.
#[test]
fn a_regular_unit_leaves_under_pressure_and_comes_back_just_before_its_next_use() {
    let mut p = Planner::new(cfg(), vec![unit()]).unwrap();
    for (i, t) in [0.0, 10.0, 20.0, 30.0].into_iter().enumerate() {
        p.want(t, 0, i as u64);
        if i == 0 {
            assert_eq!(plan(&mut p, t, BIG).load, vec![0]);
            p.loaded(0, 2.0);
        }
    }
    assert_eq!(plan(&mut p, 30.0, -1).unload, vec![0]);
    let out = plan(&mut p, 30.0, 500);
    assert!(out.load.is_empty());
    assert_eq!(out.wake_at, Some(38.0));
    assert_eq!(plan(&mut p, 38.0, 500).load, vec![0]);
}

/// The pieces of one batch are one use: only the pause between batches is a gap.
#[test]
fn uses_within_one_batch_are_one_use() {
    let mut p = Planner::new(cfg(), vec![unit()]).unwrap();
    for t in [0.0, 0.1, 0.2, 10.0, 10.1, 20.0] {
        p.want(t, 0, (t / 10.0) as u64);
    }
    assert_eq!(p.gaps(0), 2, "9.8 s and 9.9 s, not five pauses");
}

/// Rule 2: a known use, from the graph's order, is loaded its load time times the spare ahead of it.
#[test]
fn a_known_next_use_loads_just_in_time() {
    let mut p = Planner::new(cfg(), vec![unit()]).unwrap();
    p.next(0.0, 0, 5.0);
    let out = plan(&mut p, 0.0, BIG);
    assert!(out.load.is_empty());
    assert_eq!(out.wake_at, Some(2.0), "5 - 2 x 1.5");
    assert_eq!(plan(&mut p, 2.0, BIG).load, vec![0]);
}

/// Rule 3: a root with no order of its own. A signal (start of speech) that was followed by the unit's use 0.3 s
/// later loads it the moment the signal comes, though the unit's own pauses expect nothing (four uses: its pauses
/// are warm, the cold start is over).
#[test]
fn a_signal_that_preceded_uses_loads_the_unit_when_it_comes() {
    let mut p = Planner::new(cfg(), vec![unit()]).unwrap();
    for (i, t) in [0.0, 10.0, 20.0, 30.0].into_iter().enumerate() {
        p.signal(t, 7);
        p.want(t + 0.3, 0, i as u64);
        if i == 0 {
            plan(&mut p, t + 0.3, BIG);
            p.loaded(0, 1.0);
        }
    }
    assert_eq!(plan(&mut p, 50.0, -1).unload, vec![0]);
    assert!(plan(&mut p, 99.0, 500).load.is_empty(), "no signal: nothing expected");
    p.signal(100.0, 7);
    assert_eq!(plan(&mut p, 100.0, 500).load, vec![0]);
}

/// A signal that no use followed is a miss and lowers that signal's chance.
#[test]
fn a_signal_without_a_use_counts_as_a_miss() {
    let mut p = Planner::new(cfg(), vec![unit()]).unwrap();
    p.signal(0.0, 7);
    p.want(0.3, 0, 0);
    p.signal(10.0, 7);
    p.signal(20.0, 7);
    assert_eq!(p.signal_gaps(0, 7), 2, "one delay and one miss, the last signal still open");
}

#[test]
fn a_busy_unit_never_leaves() {
    let mut p = Planner::new(cfg(), vec![unit()]).unwrap();
    p.want(0.0, 0, 0);
    plan(&mut p, 0.0, BIG);
    p.loaded(0, 1.0);
    p.set_busy(0, true);
    assert!(plan(&mut p, 50.0, -1).unload.is_empty());
}

/// Bytes being loaded are not free: two units of 100 known to be used now, with 150 of room, the second waits.
#[test]
fn loads_in_flight_hold_their_bytes() {
    let mut p = Planner::new(cfg(), vec![unit(), unit()]).unwrap();
    p.next(0.0, 0, 0.0);
    p.next(0.0, 1, 0.0);
    assert_eq!(plan(&mut p, 0.0, 150).load, vec![0]);
}

/// The load time is measured: the median of the loads seen replaces the default.
#[test]
fn the_load_time_is_the_estimate_of_the_loads_measured() {
    let mut p = Planner::new(cfg(), vec![unit()]).unwrap();
    assert_eq!(p.load_s(0), 2.0);
    for (took, t) in [(4.0, 0.0), (6.0, 10.0), (5.0, 20.0)] {
        p.want(t, 0, t as u64);
        plan(&mut p, t, BIG);
        p.loaded(0, took);
        p.unloaded(0);
    }
    assert_eq!(p.load_s(0), 5.0);
}

#[test]
fn a_config_out_of_its_range_is_refused() {
    assert!(Planner::new(PlanCfg { spare: 0.5, ..cfg() }, vec![]).is_err());
    assert!(Planner::new(PlanCfg { default_load_s: -1.0, ..cfg() }, vec![]).is_err());
    assert!(Planner::new(PlanCfg { load_window: 0, ..cfg() }, vec![]).is_err());
}

/// Two pools (RAM and the card): memory short on the card never evicts a unit from RAM, and the price of a unit is
/// the price in its own pool.
#[test]
fn each_pool_has_its_own_headroom_and_evicts_only_its_own_units() {
    let ram = UnitCfg { bytes: 100, pool: 0 };
    let card = UnitCfg { bytes: 100, pool: 1 };
    let mut p = Planner::new(cfg(), vec![ram, card]).unwrap();
    for u in [0, 1] {
        p.want(0.0, u, 0);
    }
    assert_eq!(p.plan(0.0, &[BIG, BIG]).load, vec![0, 1]);
    p.loaded(0, 1.0);
    p.loaded(1, 1.0);
    assert_eq!(p.plan(10.0, &[BIG, -1]).unload, vec![1], "short on the card: the card's unit leaves, not RAM's");
    assert_eq!(p.plan(10.0, &[-1, BIG]).unload, vec![0]);
}

#[test]
fn a_pool_with_no_headroom_given_decides_nothing() {
    let card = UnitCfg { bytes: 100, pool: 1 };
    assert!(Planner::new(cfg(), vec![card]).is_ok());
    let mut p = Planner::new(cfg(), vec![card]).unwrap();
    p.want(0.0, 0, 0);
    assert!(p.plan(0.0, &[BIG]).load.is_empty(), "pool 1 has no headroom given: nothing is decided for it");
}

/// 2026-12-13: a miss is the error that must not repeat. A unit the plan sent away and that was then needed pays
/// for it: its loss weighs 1 + its misses, with no constant to tune, so of two equal units the one that was missed
/// stays and the other leaves. A unit switched off by its user and wanted again is no miss of the plan.
#[test]
fn a_unit_missed_after_the_plan_sent_it_away_is_the_last_to_leave() {
    let mut p = {
        let mut p = Planner::new(cfg(), vec![unit(), unit()]).unwrap();
        p.want(0.0, 0, 0);
        p.want(0.0, 1, 0);
        assert_eq!(plan(&mut p, 0.0, BIG).load, vec![0, 1]);
        p.loaded(0, 1.0);
        p.loaded(1, 1.0);
        assert_eq!(plan(&mut p, 1.0, -1).unload, vec![0], "short, equal units: the first leaves");
        p.want(2.0, 0, 1);
        assert_eq!(plan(&mut p, 2.0, BIG).load, vec![0], "needed again: a miss");
        p.loaded(0, 1.0);
        p
    };
    assert_eq!((p.misses(0), p.misses(1)), (1, 0));
    assert_eq!(plan(&mut p, 3.0, -1).unload, vec![1], "the one that was missed stays, the other leaves");

    let mut off = Planner::new(cfg(), vec![unit()]).unwrap();
    off.want(0.0, 0, 0);
    plan(&mut off, 0.0, BIG);
    off.loaded(0, 1.0);
    off.off(0);
    assert_eq!(plan(&mut off, 1.0, BIG).unload, vec![0]);
    off.want(2.0, 0, 1);
    assert_eq!(off.misses(0), 0, "switched off by its user: not a miss of the plan");
}

/// A unit switched off (F9) leaves as soon as it is not in use, is never preloaded, and a use switches it on again.
#[test]
fn a_unit_switched_off_leaves_and_is_not_preloaded_until_it_is_wanted() {
    let mut p = Planner::new(cfg(), vec![unit()]).unwrap();
    p.want(0.0, 0, 0);
    assert_eq!(plan(&mut p, 0.0, BIG).load, vec![0], "used, cold first: resident");
    p.loaded(0, 1.0);
    p.off(0);
    assert_eq!(plan(&mut p, 1.0, BIG).unload, vec![0], "off: leaves with room to spare");
    p.next(1.0, 0, 0.0);
    p.signal(1.0, 3);
    assert!(plan(&mut p, 2.0, BIG).load.is_empty(), "off: no preload, cold or known");
    p.want(3.0, 0, 1);
    assert_eq!(plan(&mut p, 3.0, BIG).load, vec![0]);
}

/// A unit switched off is switched on by an explicit ask for it now (F9 on), without a use.
#[test]
fn a_unit_switched_off_is_switched_on_and_loaded_by_on() {
    let mut p = Planner::new(cfg(), vec![unit()]).unwrap();
    p.want(0.0, 0, 0);
    plan(&mut p, 0.0, BIG);
    p.loaded(0, 1.0);
    p.off(0);
    assert_eq!(plan(&mut p, 1.0, BIG).unload, vec![0]);
    p.unloaded(0);
    p.on(2.0, 0);
    assert_eq!(plan(&mut p, 2.0, BIG).load, vec![0], "on: loads now");
}

/// 2026-12-13: «первые K блоков могут держаться в памяти, потому что какой-то из них опоздал когда-то». No unit is
/// told its place in a model (2026-12-17): a block that was sent away and came late is a miss as any unit's, and the
/// one that missed more stays.
#[test]
fn a_block_that_came_late_is_then_held() {
    let mut p = Planner::new(cfg(), vec![unit(), unit()]).unwrap();
    p.want(0.0, 0, 0);
    p.want(0.5, 1, 0);
    plan(&mut p, 0.5, BIG);
    p.loaded(0, 2.0);
    p.loaded(1, 2.0);
    assert_eq!(plan(&mut p, 4.0, -1).unload, vec![0], "equal units: the first leaves");
    p.unloaded(0);
    p.want(10.0, 0, 1);
    p.loaded(0, 2.0);
    assert_eq!(p.misses(0), 1);
    p.want(10.5, 1, 1);
    assert_eq!(plan(&mut p, 14.0, -1).unload, vec![1], "the block that came late stays, the other leaves");
}

const GIB: usize = 1 << 30;

fn regular(rent: f64) -> Planner {
    let mut p = Planner::new(PlanCfg { rent_s_per_gib: vec![rent], ..cfg() }, vec![UnitCfg { bytes: GIB, pool: 0 }]).unwrap();
    for (i, t) in [0.0, 10.0, 20.0, 30.0].into_iter().enumerate() {
        p.want(t, 0, i as u64);
        if i == 0 {
            p.plan(t, &[BIG]);
            p.loaded(0, 2.0);
        }
    }
    p
}

/// Memory has a rent: a unit whose expected wait saved is below the rent of its bytes leaves even with room, and
/// comes back when its chance makes it worth the rent. Uses every 10 s, a load of 2 s, 1 GiB at 1 s per GiB: right
/// after a use nothing is expected, so it leaves; 8 s after its last use four uses in five come within 2 s, a loss of
/// 1.5 s above the rent of 1 s, so it loads.
#[test]
fn a_unit_below_its_rent_leaves_with_room_and_comes_back_when_it_pays() {
    let mut p = regular(1.0);
    let out = p.plan(30.0, &[BIG]);
    assert_eq!(out.unload, vec![0]);
    assert_eq!(out.wake_at, Some(38.0));
    assert_eq!(p.plan(38.0, &[BIG]).load, vec![0]);
}

/// At 2 s per GiB it never pays (1.5 s at best): it stays out until it is asked for.
#[test]
fn a_unit_that_never_pays_its_rent_loads_only_when_asked_for() {
    let mut p = regular(2.0);
    assert_eq!(p.plan(30.0, &[BIG]).unload, vec![0]);
    let out = p.plan(38.0, &[BIG]);
    assert!(out.load.is_empty());
    assert_eq!(out.wake_at, None);
    p.want(40.0, 0, 9);
    assert_eq!(p.plan(40.0, &[BIG]).load, vec![0]);
}

/// Rule 5 holds over the rent: a cold first unit stays.
#[test]
fn a_cold_first_unit_pays_no_rent() {
    let mut p = Planner::new(PlanCfg { rent_s_per_gib: vec![100.0], ..cfg() }, vec![UnitCfg { bytes: GIB, pool: 0 }]).unwrap();
    p.want(0.0, 0, 0);
    assert_eq!(p.plan(0.0, &[BIG]).load, vec![0]);
    p.loaded(0, 2.0);
    assert!(p.plan(1.0, &[BIG]).unload.is_empty());
}

#[test]
fn a_negative_rent_is_refused() {
    assert!(Planner::new(PlanCfg { rent_s_per_gib: vec![-1.0], ..cfg() }, vec![]).is_err());
}

/// 2026-12-16, SD-Turbo trace: the VAE was used 0.2 s after the UNet in every request and still loaded by its own
/// use each time. A use of one unit is a signal to the others: the delays from it to their uses are learned.
#[test]
fn a_unit_used_after_another_each_time_loads_when_that_one_is_used() {
    let mut p = Planner::new(cfg(), vec![unit(), unit()]).unwrap();
    for (i, t) in [0.0, 10.0, 20.0, 30.0].into_iter().enumerate() {
        p.want(t, 0, i as u64);
        p.want(t + 0.3, 1, i as u64);
        if i == 0 {
            plan(&mut p, t + 0.3, BIG);
            p.loaded(0, 1.0);
            p.loaded(1, 1.0);
        }
    }
    p.unloaded(1);
    assert!(plan(&mut p, 99.0, 500).load.is_empty(), "nothing used: nothing expected");
    p.want(100.0, 0, 4);
    assert_eq!(plan(&mut p, 100.0, 500).load, vec![1], "unit 0 is used: unit 1 follows it");
}

/// A use is no signal to the unit itself, or each of its uses would count as a miss of its own signal.
#[test]
fn a_use_is_no_signal_to_its_own_unit() {
    let mut p = Planner::new(cfg(), vec![unit(), unit()]).unwrap();
    for (i, t) in [0.0, 10.0, 20.0, 30.0].into_iter().enumerate() {
        p.used(t, 0, i as u64);
    }
    assert_eq!(p.signal_gaps(0, Planner::use_kind(0)), 0);
    assert_eq!(p.signal_gaps(1, Planner::use_kind(0)), 3, "three uses of unit 0 that unit 1 did not follow");
}

/// A unit that does not follow the other is not loaded by its use.
#[test]
fn a_unit_that_never_followed_another_does_not_load_at_its_use() {
    let mut p = Planner::new(cfg(), vec![unit(), unit()]).unwrap();
    for (i, t) in [0.0, 10.0, 20.0, 30.0, 40.0].into_iter().enumerate() {
        p.want(t, 0, i as u64);
        if i == 0 {
            plan(&mut p, t, BIG);
            p.loaded(0, 1.0);
        }
    }
    assert!(!plan(&mut p, 40.0, 500).load.contains(&1));
}

/// Uses of one batch together are one use: the later ones of the batch open no signal again.
#[test]
fn only_the_first_use_of_a_batch_is_a_signal() {
    let mut p = Planner::new(cfg(), vec![unit(), unit()]).unwrap();
    p.used(0.0, 0, 0);
    p.used(0.1, 0, 0);
    p.used(0.2, 0, 0);
    assert_eq!(p.signal_gaps(1, Planner::use_kind(0)), 0, "one signal, still open: no miss counted");
}

/// 2026-12-15, Daimo's journal: the formula recognizer failed to load 90 933 times in a day, one try after another,
/// while a PDF was open. A load that failed is not tried again until the unit is asked for anew.
#[test]
fn a_load_that_failed_is_not_tried_again_until_the_unit_is_asked_for() {
    let mut p = Planner::new(cfg(), vec![unit()]).unwrap();
    p.on(0.0, 0);
    assert_eq!(plan(&mut p, 0.0, BIG).load, vec![0]);
    p.failed(0);
    assert!(plan(&mut p, 0.1, BIG).load.is_empty(), "no second try on the next round");
    assert!(plan(&mut p, 60.0, BIG).load.is_empty(), "nor later, by itself");
    p.on(61.0, 0);
    assert_eq!(plan(&mut p, 61.0, BIG).load, vec![0], "asked for anew (the PDF opened again): one more try");
    p.failed(0);
    p.want(62.0, 0, 0);
    assert_eq!(plan(&mut p, 62.0, BIG).load, vec![0], "a use asks too");
}

/// Nor does a signal it had learned to follow bring the failed load back.
#[test]
fn a_signal_does_not_retry_a_load_that_failed() {
    let mut p = Planner::new(cfg(), vec![unit()]).unwrap();
    for (i, t) in [0.0, 10.0, 20.0, 30.0].into_iter().enumerate() {
        p.signal(t, 7);
        p.want(t + 0.5, 0, i as u64);
        if i == 0 {
            plan(&mut p, t + 0.5, BIG);
            p.loaded(0, 1.0);
        }
    }
    p.unloaded(0);
    p.signal(40.0, 7);
    assert_eq!(plan(&mut p, 40.0, BIG).load, vec![0], "the signal loads it");
    p.failed(0);
    assert!(plan(&mut p, 40.1, BIG).load.is_empty());
    p.signal(50.0, 7);
    assert!(plan(&mut p, 50.0, BIG).load.is_empty(), "the next signal is no new ask: the unit is broken until asked for");
}

/// 2026-12-16, three models in a random order under a budget below their sum: misses cannot be avoided there, each
/// raised a unit's weight for good, the weights reached 45 and a unit with a chance of 0.06 was loaded ahead of
/// everything, 7 to 12 loads a request. Misses that every unit of the pool has are not the plan's to avoid: only
/// those above the fewest weigh.
#[test]
fn misses_all_units_of_a_pool_share_weigh_nothing() {
    let mut p = Planner::new(cfg(), vec![unit(), unit()]).unwrap();
    let mut batch = 0;
    // room for one: each use of the one away is a miss, in turn
    let mut miss = |p: &mut Planner, t: f64, gone: usize| {
        batch += 1;
        p.want(t, gone, batch);
        let made = plan(p, t, 0);
        assert_eq!((made.load.as_slice(), made.unload.as_slice()), (&[gone][..], &[1 - gone][..]));
        p.unloaded(1 - gone);
        p.loaded(gone, 1.0);
    };
    p.want(0.0, 0, 0);
    plan(&mut p, 0.0, BIG);
    p.loaded(0, 1.0);
    miss(&mut p, 10.0, 1); // unit 1 was never sent away: its first load is no miss
    miss(&mut p, 20.0, 0);
    assert_eq!((p.misses(0), p.misses(1)), (1, 0));
    assert_eq!((p.weight(0), p.weight(1)), (2.0, 1.0));
    miss(&mut p, 30.0, 1);
    assert_eq!((p.misses(0), p.misses(1)), (1, 1));
    assert_eq!((p.weight(0), p.weight(1)), (1.0, 1.0), "both missed once: neither weighs more");
    for i in 0..20 {
        miss(&mut p, 40.0 + 10.0 * i as f64, i % 2);
    }
    assert!(p.misses(0) >= 10);
    assert!(p.weight(0) <= 2.0 && p.weight(1) <= 2.0, "the weights stay finite where misses cannot be avoided");
}

/// A load ahead of a use takes the card and the bus from what is computing: it is charged a share of its own time,
/// and a unit is loaded ahead only when the wait it saves is above that.
#[test]
fn a_load_ahead_must_save_more_wait_than_the_load_costs() {
    let history = |load_cost: f64| {
        let mut p = Planner::new(PlanCfg { load_cost, ..cfg() }, vec![unit()]).unwrap();
        // the signal is followed by a use one time in four; four uses, so the unit's own gaps are warm
        for (i, t) in (0..16).map(|i| i as f64 * 10.0).enumerate() {
            p.signal(t, 7);
            if i % 4 == 0 {
                p.want(t + 0.3, 0, i as u64);
                if i == 0 {
                    plan(&mut p, t + 0.3, BIG);
                    p.loaded(0, 1.0);
                }
            }
        }
        p.unloaded(0);
        // 50 s after the last use, past its own gaps of 40 s: only the signal speaks
        p.signal(170.0, 7);
        plan(&mut p, 170.0, BIG).load
    };
    assert_eq!(history(0.0), vec![0], "a free load: any chance is worth it");
    assert!(history(0.5).is_empty(), "a chance below the cost of the load: not ahead");

    // a signal that is always followed still loads the unit
    let mut p = Planner::new(PlanCfg { load_cost: 0.5, ..cfg() }, vec![unit()]).unwrap();
    for (i, t) in [0.0, 10.0, 20.0, 30.0].into_iter().enumerate() {
        p.signal(t, 7);
        p.want(t + 0.3, 0, i as u64);
        if i == 0 {
            plan(&mut p, t + 0.3, BIG);
            p.loaded(0, 1.0);
        }
    }
    p.unloaded(0);
    p.signal(100.0, 7);
    assert_eq!(plan(&mut p, 100.0, BIG).load, vec![0]);
    assert!(Planner::new(PlanCfg { load_cost: -1.0, ..cfg() }, vec![]).is_err());
}

/// 2026-12-16, an image request under a budget that holds the text encoder or the UNet, not both: by the signal the
/// UNet stayed (its loss is larger), the request waited for the text encoder, sent the UNet away for it, then waited
/// for the UNet too, 233 ms where 177 were due. A unit used right after another, with no room for both, leaves at
/// that other's use whatever is done now: sending it away at the signal costs nothing (proofs/Sequence.lean,
/// keep_loses_la), and it is not brought back in the place of the one it follows.
#[test]
fn a_unit_used_right_after_another_gives_it_its_place_at_the_signal() {
    let mut p = Planner::new(cfg(), vec![unit(), unit()]).unwrap();
    let loads = [1.0, 3.0];
    // room for one of the two
    let step = |p: &mut Planner, now: f64| {
        let held: isize = (0..2).filter(|&u| p.is_loaded(u)).count() as isize * 100;
        let made = plan(p, now, 100 - held);
        for &u in &made.unload {
            p.unloaded(u);
        }
        for &u in &made.load {
            p.loaded(u, loads[u]);
        }
        made
    };
    // a signal, 5 s later unit 0, half a second after it unit 1
    for k in 0..16u64 {
        let t = 20.0 * k as f64;
        p.signal(t, 7);
        p.want(t + 5.0, 0, 2 * k);
        step(&mut p, t + 5.0);
        p.want(t + 5.5, 1, 2 * k + 1);
        step(&mut p, t + 5.5);
    }
    assert!(p.is_loaded(1) && !p.is_loaded(0));
    p.signal(320.0, 7);
    // 0.8 s before the use of unit 0, within its load of 1 s
    let made = step(&mut p, 324.2);
    assert_eq!((made.load.as_slice(), made.unload.as_slice()), (&[0][..], &[1][..]), "unit 1 leaves for the one it follows");
    let made = step(&mut p, 324.3);
    assert!(made.load.is_empty() && made.unload.is_empty(), "and is not brought back in its place: {made:?}");
}

/// Unit 0 in memory and idle, unit 1 away, room for one, both load in 1 s. `gaps` are the pauses between the uses of
/// unit 1; its last use is at 3000.
fn one_idle_one_away(gaps: &[f64]) -> Planner {
    let mut p = Planner::new(PlanCfg { stay: 1.0, ..cfg() }, vec![unit(), unit()]).unwrap();
    let mut batch = 0;
    let mut use_at = |p: &mut Planner, t: f64, u: usize| {
        batch += 1;
        p.want(t, u, batch);
        plan(p, t, BIG);
        p.loaded(u, 1.0);
    };
    for t in [0.0, 1000.0, 2000.0] {
        use_at(&mut p, t, 0);
    }
    let mut t = 3000.0 - gaps.iter().sum::<f64>();
    use_at(&mut p, t, 1);
    for g in gaps {
        t += g;
        use_at(&mut p, t, 1);
    }
    use_at(&mut p, 3000.0, 0);
    p.unloaded(1);
    p
}

/// 2026-12-16, replay at 2.6 GiB: between requests, with no signal open, the units took each other's place 11 times
/// a request. A chance of one gap in six against an idle unit whose chance is 0 at that instant was enough, and a
/// request found its unit half loaded. Keep or send away is the ski rental (proofs/BreakEven.lean): the idle unit
/// stays until the wait expected for the one outside has added up to its reload, less by the trust in the forecast
/// (1 − the chance): a sure use takes the place at once, a rare one never does. `stay` is the share of that asked.
#[test]
fn an_idle_unit_leaves_only_once_the_wait_expected_outside_adds_up_to_its_reload() {
    // one pause of 10 s among five: at 9.5 s the chance of unit 1 within its load is 1/6
    let mut p = one_idle_one_away(&[100.0, 100.0, 100.0, 100.0, 10.0]);
    for t in [3009.2, 3009.5, 3009.9] {
        let made = plan(&mut p, t, 0);
        assert!(made.load.is_empty() && made.unload.is_empty(), "a chance of 1/6 for half a second is not a reload: {made:?}");
    }
    // every pause is 10 s: the chance is 5/6, and 1/6 of the reload is owed within a quarter of a second
    let mut p = one_idle_one_away(&[10.0; 5]);
    assert!(plan(&mut p, 3009.2, 0).load.is_empty(), "nothing is owed yet");
    let made = plan(&mut p, 3009.45, 0);
    assert_eq!((made.load.as_slice(), made.unload.as_slice()), (&[1][..], &[0][..]), "5/6 · 0.25 s against 1/6 · 1 s");
}

/// 2026-12-16, replay: the first 20 requests of a run waited 17 to 50 ms each where the later ones waited 0 to 6:
/// each run began with no history. What a run has learned (loads, pauses, the delays after signals, the order of
/// blocks) is taken out at its end and given to the next one at its start, where it counts as older observations:
/// the new run's own push them out of the windows.
#[test]
fn a_run_begins_with_what_the_last_one_learned() {
    let mut first = Planner::new(cfg(), vec![unit()]).unwrap();
    for k in 0..8u64 {
        let t = 20.0 * k as f64;
        first.signal(t, 7);
        first.want(t + 5.0, 0, k);
        plan(&mut first, t + 5.0, BIG);
        first.loaded(0, 1.0);
    }
    let history = first.history();
    // it is a file between the runs: a signal no use followed has no delay, which JSON must carry
    let text = serde_json::to_string(&history).unwrap();
    let history: History = serde_json::from_str(&text).unwrap();

    let mut cold = Planner::new(cfg(), vec![unit()]).unwrap();
    cold.signal(0.0, 7);
    assert!(plan(&mut cold, 4.2, BIG).load.is_empty(), "a run with no history does not know the signal");

    let mut next = Planner::new(cfg(), vec![unit()]).unwrap();
    next.learn(&history).unwrap();
    assert_eq!(next.load_s(0), 1.0, "the load time is known before any load");
    next.signal(0.0, 7);
    assert!(plan(&mut next, 3.0, BIG).load.is_empty());
    assert_eq!(plan(&mut next, 4.2, BIG).load, vec![0], "its first request is loaded ahead: 0.8 s before, a load of 1 s");

    let mut other = Planner::new(cfg(), vec![unit(), unit()]).unwrap();
    assert!(other.learn(&history).is_err(), "the history of one unit is not that of two");
}

/// 2026-12-17: a unit no signal announces in time is found by its misses and then kept. The misses were not in the
/// history, so every run paid for them again before it kept the unit.
#[test]
fn the_misses_of_a_run_weigh_in_the_next_one() {
    let mut first = Planner::new(cfg(), vec![unit(), unit()]).unwrap();
    first.want(0.0, 0, 0);
    first.want(0.0, 1, 0);
    plan(&mut first, 0.0, BIG);
    first.loaded(0, 1.0);
    first.loaded(1, 1.0);
    assert_eq!(plan(&mut first, 1.0, -1).unload, vec![0]);
    first.want(2.0, 0, 1);
    assert_eq!(first.misses(0), 1);
    let text = serde_json::to_string(&first.history()).unwrap();

    let mut next = Planner::new(cfg(), vec![unit(), unit()]).unwrap();
    next.learn(&serde_json::from_str(&text).unwrap()).unwrap();
    assert_eq!((next.misses(0), next.misses(1)), (1, 0));
    next.want(0.0, 0, 0);
    next.want(0.0, 1, 0);
    plan(&mut next, 0.0, BIG);
    next.loaded(0, 1.0);
    next.loaded(1, 1.0);
    assert_eq!(plan(&mut next, 1.0, -1).unload, vec![1], "the unit the last run missed stays from the start");
}

/// A history written before 2026-12-17 has the slack of each unit and no misses: it is still read.
#[test]
fn an_older_history_is_still_read() {
    let old = r#"{"units":[{"loads":[1.0],"gaps":[20.0,null],"signals":[[7,[5.0]]],"slack":[0.5]}]}"#;
    let mut p = Planner::new(cfg(), vec![unit()]).unwrap();
    p.learn(&serde_json::from_str(old).unwrap()).unwrap();
    assert_eq!((p.load_s(0), p.misses(0)), (1.0, 0));
}

/// 2026-12-17: «сначала мы за один блок notify делаем, потом, если он не успевает, берём за 2 блока». Three blocks
/// used 1 s apart, the third loads in 1.5 s. The use of the second announces it 1 s ahead, too late; the use of the
/// first, 2 s ahead, is outside its load time. Once it came 0.5 s late it is begun 0.5 s earlier, 2 s ahead, and the
/// use of the first block begins it at once.
#[test]
fn a_block_that_came_late_is_announced_by_an_earlier_block() {
    let mut p = Planner::new(cfg(), vec![unit(), unit(), unit()]).unwrap();
    // memory is short while the first two are in use: only the third may leave
    let short = |p: &mut Planner, now: f64| {
        (0..2).for_each(|u| p.set_busy(u, true));
        let out = plan(p, now, -1).unload;
        (0..2).for_each(|u| p.set_busy(u, false));
        out
    };
    let pass = |p: &mut Planner, k: u64| {
        let t = 100.0 * k as f64;
        for (u, at) in [(0, t), (1, t + 1.0), (2, t + 2.0)] {
            p.want(at, u, k);
            if !plan(p, at, BIG).load.is_empty() {
                p.loaded(u, if u == 2 { 1.5 } else { 0.1 });
            }
        }
        t
    };
    let mut t = 0.0;
    for k in 0..5 {
        t = pass(&mut p, k);
    }
    assert_eq!(short(&mut p, t + 3.0), vec![2]);
    p.unloaded(2);
    p.used(500.0, 0, 5);
    assert!(plan(&mut p, 500.0, BIG).load.is_empty(), "no miss yet: 2 s ahead is outside its load of 1.5 s");
    p.used(501.0, 1, 5);
    assert_eq!(plan(&mut p, 501.0, BIG).load, vec![2], "the second block announces it, 1 s ahead");
    p.want(502.0, 2, 5);
    p.loaded(2, 1.5);
    assert_eq!(p.horizon(2), 2.0);
    assert_eq!(p.misses(2), 1);
    assert_eq!(short(&mut p, 503.0), vec![2]);
    p.unloaded(2);
    p.used(600.0, 0, 6);
    assert_eq!(plan(&mut p, 600.0, BIG).load, vec![2], "it came late: the first block announces it");
}

/// 2026-12-17: «если мы чуть-чуть опоздали, это даёт статистике понимание, что надо чуть-чуть сдвинуться; если
/// супер сильно опоздали, то мы раз и прыгаем». How far ahead a unit is begun is its load plus how late it came, the
/// largest of the last loads: a little late moves it a little, very late moves it far, and loads that came in time
/// bring it back.
#[test]
fn how_late_a_unit_came_is_how_much_earlier_it_is_begun() {
    let mut p = Planner::new(cfg(), vec![unit()]).unwrap();
    // begun `ahead` s before its use, a load of 1 s
    let mut t = 0.0;
    let mut round = |p: &mut Planner, ahead: f64| {
        t += 100.0;
        p.next(t, 0, 0.0);
        assert_eq!(plan(p, t, BIG).load, vec![0]);
        p.want(t + ahead, 0, t as u64);
        p.loaded(0, 1.0);
        assert_eq!(plan(p, t + 50.0, -1).unload, vec![0]);
        p.unloaded(0);
    };
    round(&mut p, 1.0);
    assert_eq!(p.horizon(0), 1.0, "in time");
    round(&mut p, 0.9);
    assert!((p.horizon(0) - 1.1).abs() < 1e-9, "0.1 s late: begun 0.1 s earlier");
    round(&mut p, 0.2);
    assert!((p.horizon(0) - 1.8).abs() < 1e-9, "0.8 s late: a jump");
    for _ in 0..8 {
        round(&mut p, 2.0);
    }
    assert_eq!(p.horizon(0), 1.0, "eight loads in time: back to its load");
    let text = serde_json::to_string(&p.history()).unwrap();
    assert!(text.contains("leads"), "the next run begins with it");
}

/// 2026-12-17, blocks under a budget: with a history nine loads of ten left unused, begun at a chance of 0.07, and
/// the blocks a request needed stood behind them in the loader's queue. A load ahead takes the loader from a load
/// that is needed with the chance q that one arrives while it runs, for half its time on average
/// (proofs/LoadAhead.lean): it pays when P · T > q · t / 2. q is measured: an idle loader loads at any chance, a
/// busy one at a chance above 1/2.
#[test]
fn a_load_ahead_is_charged_what_it_makes_needed_loads_wait() {
    // unit 0: its signal is followed by a use one time in four. Unit 1 is the one a request needs
    let mut p = Planner::new(cfg(), vec![unit(), unit()]).unwrap();
    for (i, t) in (0..16).map(|i| i as f64 * 10.0).enumerate() {
        p.signal(t, 7);
        if i % 4 == 0 {
            p.want(t + 0.3, 0, i as u64);
            if i == 0 {
                plan(&mut p, t + 0.3, BIG);
                p.loaded(0, 1.0);
            }
        }
    }
    p.unloaded(0);
    assert_eq!(p.contention(), 0.0, "no load ahead has made a needed one wait");
    p.signal(170.0, 7);
    assert_eq!(plan(&mut p, 170.0, BIG).load, vec![0], "an idle loader: a chance of 1/4 is worth a load");
    // while it loads, unit 1 is needed: the load ahead stood in its way
    p.want(170.5, 1, 100);
    p.loaded(0, 1.0);
    assert_eq!(p.contention(), 1.0);
    plan(&mut p, 171.0, BIG);
    p.loaded(1, 1.0);
    p.unloaded(0);
    p.signal(180.0, 7);
    assert!(plan(&mut p, 180.0, BIG).load.is_empty(), "a busy loader: a chance of 1/4 is below the bar of 1/2");
}

/// 2026-12-17, blocks under a budget: an image request stood waiting for its blocks longer than it computed. The
/// same blocks were late in every request: loaded ahead, then sent away in the middle of the request for the block
/// in use, then loaded again at their own use. A block already used and a block about to be used both have no chance
/// within their load, so both lose nothing by leaving, and the tie fell by the order of the units. Of units that
/// lose the same, the one due last leaves: the one just used.
#[test]
fn of_units_that_lose_the_same_the_one_due_last_leaves() {
    // the order of use is unit 2, unit 1, unit 0; room for two
    let mut p = Planner::new(PlanCfg { default_load_s: 0.01, ..cfg() }, vec![unit(), unit(), unit()]).unwrap();
    let step = |p: &mut Planner, now: f64| {
        let held: isize = (0..3).filter(|&u| p.is_loaded(u)).count() as isize * 100;
        let made = plan(p, now, 200 - held);
        for &u in &made.unload {
            p.unloaded(u);
        }
        for &u in &made.load {
            p.loaded(u, 0.01);
        }
        made
    };
    for k in 0..16u64 {
        let t = 20.0 * k as f64;
        p.signal(t, 7);
        for (n, (unit, after)) in [(2, 1.0), (1, 1.2), (0, 1.4)].into_iter().enumerate() {
            p.want(t + after, unit, 3 * k + n as u64);
            step(&mut p, t + after);
        }
    }
    // the last request left unit 0, used last, in memory, and one of the others. By the start of the next one the two
    // due first are there: unit 0, due last, gave its place
    p.signal(320.0, 7);
    for t in [320.5, 320.9, 320.95, 320.99] {
        step(&mut p, t);
    }
    assert!(p.is_loaded(2) && p.is_loaded(1), "{:?}", (0..3).map(|u| p.is_loaded(u)).collect::<Vec<_>>());
}

/// The one loader of the model clock: the loads handed to it, the one on its way with the time it lands, and the
/// wake the last plan asked for.
struct Loader {
    n: usize,
    room: isize,
    load: f64,
    queue: std::collections::VecDeque<usize>,
    landing: Option<(f64, usize)>,
    wake: Option<f64>,
    /// the unit the request stands waiting for: it is taken the moment it lands
    awaited: Option<usize>,
}

impl Loader {
    /// The plan at `now`, its unloads done at once and its loads handed to the loader.
    fn step(&mut self, p: &mut Planner, now: f64) {
        let held: isize = (0..self.n).filter(|&u| p.is_loaded(u)).count() as isize * 100;
        let made = p.plan(now, &[self.room - held]);
        for &u in &made.unload {
            p.unloaded(u);
        }
        self.queue.extend(made.load.iter().copied());
        if self.landing.is_none() {
            self.landing = self.queue.pop_front().map(|u| (now + self.load, u));
        }
        self.wake = made.wake_at;
    }

    /// The loads that land and the wakes up to `t`.
    fn run_to(&mut self, p: &mut Planner, t: f64) {
        loop {
            let next = [self.landing.map(|l| l.0), self.wake].into_iter().flatten().fold(f64::INFINITY, f64::min);
            if next > t {
                break;
            }
            if let Some((at, u)) = self.landing.filter(|l| l.0 <= next) {
                self.landing = None;
                p.loaded(u, self.load);
                if self.awaited == Some(u) {
                    p.set_busy(u, true);
                }
                self.step(p, at);
            } else {
                self.wake = None;
                self.step(p, next);
            }
        }
    }
}

/// One request after another over units that do not all fit, on a model clock: a signal, 1 s later the units in
/// order, each computed for `compute` s; one loader, a load takes `load` s. What the requests waited, by request.
fn conveyor(p: &mut Planner, n: usize, room: isize, compute: f64, load: f64, rounds: usize) -> Vec<f64> {
    let mut l = Loader { n, room, load, queue: Default::default(), landing: None, wake: None, awaited: None };
    let mut waits = Vec::new();
    for k in 0..rounds {
        let start = 30.0 * k as f64;
        l.run_to(p, start);
        p.signal(start, 7);
        l.step(p, start);
        let (mut t, mut waited) = (start + 1.0, 0.0);
        for u in 0..n {
            l.run_to(p, t);
            p.want(t, u, k as u64);
            if p.is_loaded(u) {
                p.set_busy(u, true);
            }
            l.awaited = Some(u);
            l.step(p, t);
            let asked = t;
            while !p.is_loaded(u) {
                t = l.landing.expect("a wanted unit is on the loader").0;
                l.run_to(p, t);
            }
            l.awaited = None;
            waited += t - asked;
            t += compute;
            l.run_to(p, t);
            p.set_busy(u, false);
            l.step(p, t);
        }
        waits.push(waited);
    }
    waits
}

/// 2026-12-17, blocks under a budget: the blocks of an image do not all fit, and the request waited 0.19 s for those
/// of its second half, each loaded at its use, while the loader stood idle as the first half was computed. A load is
/// shorter than a computation here: once the order is learned, the place of a unit that was computed is taken by the
/// next one in the order, and the request does not wait.
#[test]
fn the_place_of_a_unit_that_was_computed_is_taken_by_the_next_in_the_order() {
    let mut p = Planner::new(PlanCfg { default_load_s: 0.004, ..cfg() }, vec![unit(); 12]).unwrap();
    let waits = conveyor(&mut p, 12, 600, 0.010, 0.004, 24);
    let last = waits[waits.len() - 4..].iter().cloned().fold(0.0, f64::max);
    assert!(last < 0.004, "a request waits less than one load: {:?}", waits.iter().map(|w| (w * 1000.0).round()).collect::<Vec<_>>());
}
