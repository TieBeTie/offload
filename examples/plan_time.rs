//! How long one plan takes: the cost of a decision, to set against the load it decides on.
//!
//!     cargo run --release --example plan_time
use predictive_offloading::chance::GapsCfg;
use predictive_offloading::planner::{PlanCfg, Planner, UnitCfg};
use predictive_offloading::stats::Estimate;
use std::time::Instant;

fn main() {
    for units in [3usize, 30, 300] {
        let cfg = PlanCfg {
            gaps: GapsCfg { window: 16, half_life: f64::INFINITY, warm_after: 3 },
            load_window: 8,
            load_estimate: Estimate::Median,
            default_load_s: 0.5,
            spare: 1.5,
            rent_s_per_gib: vec![],
            load_cost: 0.0,
            stay: 0.0,
        };
        let mut p = Planner::new(cfg, (0..units).map(|_| UnitCfg { bytes: 100 << 20, pool: 0, head: None }).collect()).unwrap();
        // a history: every unit used in turn, 20 rounds, with room for two thirds of them
        let room = |loaded: usize| ((units * 2 / 3) as isize - loaded as isize) * (100 << 20);
        let (mut now, mut loaded, mut plans, mut spent) = (0.0f64, vec![false; units], 0u64, 0.0f64);
        for round in 0..20u64 {
            for u in 0..units {
                now += 0.05;
                p.want(now, u, round);
                let start = Instant::now();
                let plan = p.plan(now, &[room(loaded.iter().filter(|&&l| l).count())]);
                spent += start.elapsed().as_secs_f64();
                plans += 1;
                for v in plan.unload {
                    loaded[v] = false;
                    p.unloaded(v);
                }
                for v in plan.load {
                    loaded[v] = true;
                    p.loaded(v, 0.1);
                }
            }
            now += 3.0;
        }
        println!("{units:>4} units: {:.1} µs a plan ({plans} plans)", spent / plans as f64 * 1e6);
    }
}
