//! The planner on a virtual clock, without a card: three models whose requests come in a random order (the scenario
//! of bench/mixed.py, with the sizes, loads and computes measured there), each announced by a signal of its kind.
//!
//!     cargo run --release --example replay -- [BUDGET_GIB ...]
//!
//! SIGNALS=near adds a second signal 0.1 s before the request, SIGNALS=chain has each unit of a pipeline say when
//! the next one is due, SIGNALS=known also says when the request itself comes. LOAD_COST and STAY set the plan's.
//!
//! Prints, per budget: the wait the uses spent on loads, the loads, the loads that left unused, and the loads that
//! ran while a request was computing (they share the card with it).
use predictive_offloading::chance::GapsCfg;
use predictive_offloading::planner::{History, PlanCfg, Planner, UnitCfg};
use predictive_offloading::stats::Estimate;

const GIB: f64 = 1073741824.0;
// name, GiB, load s, compute s
const UNITS: [(&str, f64, f64, f64); 5] =
    [("text_encoder", 0.634, 0.056, 0.036), ("unet", 1.613, 0.177, 0.233), ("vae", 0.156, 0.016, 0.171), ("whisper", 0.45, 0.05, 0.53), ("blip", 0.46, 0.05, 0.20)];
const KINDS: [&[usize]; 3] = [&[0, 1, 2], &[3], &[4]];
const REQUESTS: usize = 400;
const SIGNAL_S: f64 = 1.0;
const NEAR_S: f64 = 0.1;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> f64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (self.0 >> 11) as f64 / (1u64 << 53) as f64
    }
}

pub struct Outcome {
    pub wait_s: f64,
    pub loads: u32,
    pub unused: u32,
    pub while_busy: u32,
    pub requests: usize,
    /// the wait of each unit's uses, and how many of them waited
    pub by_unit: Vec<(f64, u32, u32)>,
    /// the wait of each request, s
    pub by_request: Vec<f64>,
    /// what the run learned
    pub history: History,
}

pub fn run(budget_gib: f64, cfg: PlanCfg) -> Outcome {
    run_from(budget_gib, cfg, 7, None)
}

/// A run whose requests are drawn from `seed`, beginning with the history of an earlier one.
pub fn run_from(budget_gib: f64, cfg: PlanCfg, seed: u64, history: Option<&History>) -> Outcome {
    let n = UNITS.len();
    let mut p = Planner::new(cfg, UNITS.iter().map(|u| UnitCfg { bytes: (u.1 * GIB) as usize, pool: 0, head: None }).collect()).unwrap();
    if let Some(h) = history {
        p.learn(h).unwrap();
    }
    let mut rng = Rng(seed);
    let mode = std::env::var("SIGNALS").unwrap_or_default();
    let (mut resident, mut loading, mut used_since) = (vec![false; n], vec![None::<f64>; n], vec![true; n]);
    let mut out = Outcome { wait_s: 0.0, loads: 0, unused: 0, while_busy: 0, requests: REQUESTS, by_unit: vec![(0.0, 0, 0); n], by_request: vec![0.0; REQUESTS], history: History::default() };
    let mut now = 0.0f64;
    let mut busy_until = 0.0f64;
    // one step of the world at `now`: loads that ended, then the plan
    let step = |p: &mut Planner, now: f64, busy_until: f64, resident: &mut Vec<bool>, loading: &mut Vec<Option<f64>>, used_since: &mut Vec<bool>, out: &mut Outcome| -> Option<f64> {
        for u in 0..n {
            if loading[u].is_some_and(|t| t <= now) {
                loading[u] = None;
                resident[u] = true;
                p.loaded(u, UNITS[u].2);
            }
        }
        let held: f64 = (0..n).filter(|&u| resident[u]).map(|u| UNITS[u].1).sum();
        let plan = p.plan(now, &[((budget_gib - held) * GIB) as isize]);
        for u in plan.unload {
            resident[u] = false;
            p.unloaded(u);
            if !used_since[u] {
                out.unused += 1;
            }
        }
        for u in plan.load {
            loading[u] = Some(now + UNITS[u].2);
            used_since[u] = false;
            out.loads += 1;
            if now < busy_until {
                out.while_busy += 1;
            }
        }
        plan.wake_at
    };
    // advance to `until`, stepping at the plan's wakes, at the ends of loads and at least every 20 ms (the poll)
    macro_rules! advance {
        ($until:expr) => {{
            let until: f64 = $until;
            loop {
                let wake = step(&mut p, now, busy_until, &mut resident, &mut loading, &mut used_since, &mut out);
                let mut next = (now + 0.02).min(until);
                for t in loading.iter().flatten() {
                    next = next.min(*t);
                }
                if let Some(w) = wake {
                    if w > now {
                        next = next.min(w);
                    }
                }
                if next >= until {
                    now = until;
                    break;
                }
                now = next.max(now + 1e-6);
            }
        }};
    }
    for batch in 0..REQUESTS {
        let pause = 1.5 + 2.5 * rng.next();
        let kind = (rng.next() * 3.0) as usize % 3;
        advance!(now + pause - SIGNAL_S);
        p.signal(now, kind as u32);
        // SIGNALS=known: the caller knows when the request comes, and says so for its first unit
        if mode == "known" {
            p.next(now, KINDS[kind][0], SIGNAL_S);
        }
        // SIGNALS=near: a second signal of its own kind, NEAR_S before the request
        if mode == "near" {
            advance!(now + SIGNAL_S - NEAR_S);
            p.signal(now, 3 + kind as u32);
            advance!(now + NEAR_S);
        } else {
            advance!(now + SIGNAL_S);
        }
        busy_until = now + KINDS[kind].iter().map(|&u| UNITS[u].3 + UNITS[u].2).sum::<f64>();
        for &u in KINDS[kind] {
            p.want(now, u, batch as u64);
            p.set_busy(u, true);
            used_since[u] = true;
            let asked = now;
            // SIGNALS=chain: a pipeline knows its order, and at the use of a unit says when the next one is due
            if mode == "chain" || mode == "known" {
                let at = KINDS[kind].iter().position(|&k| k == u).unwrap();
                if let Some(&after) = KINDS[kind].get(at + 1) {
                    p.next(now, after, UNITS[u].3);
                }
            }
            // the use waits until the unit is there
            while !resident[u] {
                let wake = step(&mut p, now, busy_until, &mut resident, &mut loading, &mut used_since, &mut out);
                if resident[u] {
                    break;
                }
                let mut next = now + 0.02;
                for t in loading.iter().flatten() {
                    next = next.min(*t);
                }
                if let Some(w) = wake {
                    if w > now {
                        next = next.min(w);
                    }
                }
                now = next.max(now + 1e-6);
                if now - asked > 30.0 {
                    panic!("unit {u} never loads at budget {budget_gib}");
                }
            }
            out.wait_s += now - asked;
            out.by_unit[u].0 += now - asked;
            out.by_request[batch] += now - asked;
            out.by_unit[u].1 += (now > asked) as u32;
            out.by_unit[u].2 += 1;
            advance!(now + UNITS[u].3);
            p.set_busy(u, false);
        }
        busy_until = now;
    }
    out.history = p.history();
    out
}

pub fn cfg() -> PlanCfg {
    PlanCfg {
        gaps: GapsCfg { window: 16, half_life: f64::INFINITY, warm_after: 3 },
        load_window: 8,
        load_estimate: Estimate::Median,
        default_load_s: 0.5,
        spare: 1.5,
        rent_s_per_gib: vec![],
        load_cost: 0.0,
        stay: 0.0,
    }
}

/// The least wait of one request of each kind, s, for a scheduler that knows the future: every set of units that
/// fits may be in memory when the request comes (the pauses are longer than all the loads together), and at the
/// beginning and at the end of each unit's compute any idle units may leave and any that fit may begin to load. A
/// unit holds its bytes from the beginning of its load. Found by trying every choice.
pub fn oracle(budget_gib: f64) -> [f64; 3] {
    const N: usize = UNITS.len();
    let fits = |ready: &[f64; N]| (0..N).filter(|&u| ready[u].is_finite()).map(|u| UNITS[u].1).sum::<f64>() <= budget_gib + 1e-9;
    // every way to send idle units away and begin loads at `t`, keeping `pinned`
    fn moves(ready: [f64; N], t: f64, pinned: Option<usize>, fits: &dyn Fn(&[f64; N]) -> bool) -> Vec<[f64; N]> {
        let mut out = Vec::new();
        for code in 0..3usize.pow(N as u32) {
            let (mut next, mut c, mut ok) = (ready, code, true);
            for u in 0..N {
                match c % 3 {
                    // leave: only one that is there or on its way, and not in use
                    1 => {
                        ok &= ready[u].is_finite() && pinned != Some(u);
                        next[u] = f64::INFINITY;
                    }
                    // begin to load: only one that is away
                    2 => {
                        ok &= ready[u].is_infinite();
                        next[u] = t + UNITS[u].2;
                    }
                    _ => {}
                }
                c /= 3;
            }
            if ok && fits(&next) {
                out.push(next);
            }
        }
        out
    }
    fn best(kind: usize, at: usize, ready: [f64; N], t: f64, fits: &dyn Fn(&[f64; N]) -> bool) -> f64 {
        let Some(&u) = KINDS[kind].get(at) else { return 0.0 };
        let mut least = f64::INFINITY;
        // before the use: the unit must be there or on its way
        for before in moves(ready, t, None, fits) {
            if before[u].is_infinite() {
                continue;
            }
            let wait = (before[u] - t).max(0.0);
            let begin = t + wait;
            for during in moves(before, begin, Some(u), fits) {
                least = least.min(wait + best(kind, at + 1, during, begin + UNITS[u].3, fits));
            }
        }
        least
    }
    let mut out = [f64::INFINITY; 3];
    for (kind, slot) in out.iter_mut().enumerate() {
        // every set in memory as the request comes
        for set in 0..1usize << N {
            let mut ready = [f64::INFINITY; N];
            for (u, r) in ready.iter_mut().enumerate() {
                if set >> u & 1 == 1 {
                    *r = 0.0;
                }
            }
            if fits(&ready) {
                *slot = slot.min(best(kind, 0, ready, 0.0, &fits));
            }
        }
    }
    out
}

#[allow(dead_code)]
fn main() {
    let budgets: Vec<f64> = std::env::args().skip(1).filter_map(|a| a.parse().ok()).collect();
    let budgets = if budgets.is_empty() { vec![1.65, 2.0, 2.6, 3.0, 3.4] } else { budgets };
    println!("| budget, GiB | wait per request, ms | loads per request | left unused | while a request computes |");
    println!("|---:|---:|---:|---:|---:|");
    let load_cost: f64 = std::env::var("LOAD_COST").ok().and_then(|v| v.parse().ok()).unwrap_or(0.0);
    let stay: f64 = std::env::var("STAY").ok().and_then(|v| v.parse().ok()).unwrap_or(0.0);
    for b in budgets {
        let o = run(b, PlanCfg { load_cost, stay, ..cfg() });
        let per = |x: u32| x as f64 / o.requests as f64;
        println!("| {b} | {:.1} | {:.2} | {:.2} | {:.2} |", o.wait_s / o.requests as f64 * 1e3, per(o.loads), per(o.unused), per(o.while_busy));
        if std::env::var("ORACLE").is_ok() {
            let least = oracle(b);
            let mut rng = Rng(7);
            let mut total = 0.0;
            for _ in 0..REQUESTS {
                rng.next();
                total += least[(rng.next() * 3.0) as usize % 3];
            }
            let ours = o.by_request[100..].iter().sum::<f64>() / (REQUESTS - 100) as f64 * 1e3;
            println!("    oracle: {:.1} ms a request (image {:.0}, speech {:.0}, caption {:.0}); ours after request 100: {ours:.1}", total / REQUESTS as f64 * 1e3, least[0] * 1e3, least[1] * 1e3, least[2] * 1e3);
        }
        if std::env::var("BY_TIME").is_ok() {
            let show = |what: &str, o: &Outcome| {
                let mean = |r: std::ops::Range<usize>| o.by_request[r.clone()].iter().sum::<f64>() / r.len() as f64 * 1e3;
                println!("    {what}: requests 0-19: {:.1} ms, 20-49: {:.1}, 50-99: {:.1}, 100-399: {:.1}", mean(0..20), mean(20..50), mean(50..100), mean(100..400));
            };
            show("this run", &o);
            // other requests, drawn anew: a run with no history, and one that begins with this run's
            show("another run, no history", &run_from(b, PlanCfg { load_cost, stay, ..cfg() }, 11, None));
            show("another run, with history", &run_from(b, PlanCfg { load_cost, stay, ..cfg() }, 11, Some(&o.history)));
        }
        if std::env::var("BY_UNIT").is_ok() {
            for (u, (wait, waited, uses)) in o.by_unit.iter().enumerate() {
                println!("    {:<12} uses {uses:>3}, waited {waited:>3}, mean wait of those {:.0} ms", UNITS[u].0, if *waited > 0 { wait / *waited as f64 * 1e3 } else { 0.0 });
            }
        }
    }
}
