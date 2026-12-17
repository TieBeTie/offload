//! One rule for every unit of every model (a block, a graph, a whole session): events in, loads, unloads and the next
//! wake out. The clock is the caller's, in seconds, so the planner is deterministic and tested by exact scenarios.
//!
//! 1. Each unit keeps its measured load time and a decaying history of the gaps between its uses (`chance`); a use
//!    updates them, and `plan` gives the moment the unit is next worth loading, for the scheduler's timer.
//! 2. A use known from the graph's order (`next`) loads just in time: load time · spare before it.
//! 3. A root without such an order loads when P(used within its load time) · load time beats the price of the memory
//!    it would hold (`policy::price`). The chance is the larger of its own pauses' and of every signal's (start of
//!    speech, end of token) that is still open: the delays from a signal to the unit's next use are gaps of their own.
//!    A use of one unit is such a signal to every other unit.
//! 4. Memory short: the lowest loss per byte leaves first (`policy::evict`). A use that finds a unit gone after the
//!    plan sent it away is a miss: the unit's loss weighs 1 + its misses above the fewest of its pool. Misses every
//!    unit of a pool has are those no plan could avoid (the pool is smaller than what is used): they weigh nothing.
//! 7. Two units with no room for both, one used right after the other (learned from rule 3's signals): the later one
//!    gives its place to the earlier one at no cost, and does not take it back before the earlier one is used.
//! 8. With `stay` above 0 an idle unit leaves for one outside only once the wait expected for that one has added up
//!    to stay · the idle unit's reload · (1 − the chance): a sure use takes the place at once, a rare chance never.
//! 5. Cold start: a unit counts as certain (P = 1) from its first use until its gaps are warm.
//! 6. No unit is told which model it belongs to, nor its place in it. The order of the blocks of a model is what rule
//!    3 learns from their uses; a block no use or signal announces in time (the first after a pause, and those too
//!    near it to load on the way) is found by its misses (rule 4) and stays in memory. The misses are in the history
//!    between runs.

use crate::chance::{Gaps, GapsCfg};
use crate::policy::{evict, loss, View};
use crate::stats::{Estimate, Series};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PlanCfg {
    pub gaps: GapsCfg,
    /// loads kept, and how they are estimated
    pub load_window: usize,
    pub load_estimate: Estimate,
    /// the load time before any is measured, s
    pub default_load_s: f64,
    /// a known use is loaded load time · spare ahead (at least 1)
    pub spare: f64,
    /// the rent of memory in each pool, s of expected wait per GiB held: a unit stays only while the wait it saves
    /// is above its rent (0, or a pool not listed: memory with room is free)
    pub rent_s_per_gib: Vec<f64>,
    /// what a load ahead of a use is charged, as a share of its own time: the card and the bus it takes from what is
    /// computing. A unit is loaded ahead only when the wait it saves is above this (0: a load is free)
    #[serde(default)]
    pub load_cost: f64,
    /// the share of an idle unit's reload that the wait expected for a unit outside must add up to before the idle
    /// one leaves for it (rule 8; 0: it leaves for any gain). It trades loads for waits: at 1 a unit is not sent away
    /// and reloaded by the noise of small chances, and a unit used all the time waits longer behind a rare one
    #[serde(default)]
    pub stay: f64,
}

impl PlanCfg {
    pub fn validate(&self) -> Result<(), String> {
        self.gaps.validate()?;
        if self.load_window == 0 {
            return Err("load_window must be at least 1".into());
        }
        match self.load_estimate {
            Estimate::Quantile { q } if !(0.0..=1.0).contains(&q) => return Err(format!("load_estimate.q must be in [0, 1], got {q}")),
            Estimate::Ewma { alpha } if !(alpha > 0.0 && alpha <= 1.0) => {
                return Err(format!("load_estimate.alpha must be in (0, 1], got {alpha}"))
            }
            _ => {}
        }
        if !(self.default_load_s.is_finite() && self.default_load_s > 0.0) {
            return Err(format!("default_load_s must be above 0, got {}", self.default_load_s));
        }
        if !(self.spare.is_finite() && self.spare >= 1.0) {
            return Err(format!("spare must be at least 1, got {}", self.spare));
        }
        if !(self.load_cost.is_finite() && self.load_cost >= 0.0) {
            return Err(format!("load_cost must be 0 or above, got {}", self.load_cost));
        }
        if !(self.stay.is_finite() && self.stay >= 0.0) {
            return Err(format!("stay must be 0 or above, got {}", self.stay));
        }
        if let Some(r) = self.rent_s_per_gib.iter().find(|r| !(r.is_finite() && **r >= 0.0)) {
            return Err(format!("rent_s_per_gib must be 0 or above, got {r}"));
        }
        Ok(())
    }
}

/// A unit: its size, the pool of memory it lives in (RAM, a card: each pool has its own headroom, and a unit leaves
/// only for its own pool).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct UnitCfg {
    pub bytes: usize,
    pub pool: usize,
}

/// What to do now, and when to look again (absolute time, None: only on an event).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Plan {
    pub load: Vec<usize>,
    pub unload: Vec<usize>,
    pub wake_at: Option<f64>,
}

/// What one unit has learned in a run. A gap or a delay is None for a miss (a signal no use followed).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct UnitHistory {
    pub loads: Vec<f64>,
    pub gaps: Vec<Option<f64>>,
    /// the delays after each signal, by its kind
    pub signals: Vec<(u32, Vec<Option<f64>>)>,
    /// its loads, each longer by how late it came to its use: how far ahead it is begun
    #[serde(default)]
    pub leads: Vec<f64>,
    /// the uses that found it gone after the plan sent it away: a unit nothing announces in time is known by them,
    /// and the next run keeps it from its start
    #[serde(default)]
    pub misses: u32,
}

/// What a run has learned, unit by unit in the order the planner was given them: taken at the end of a run
/// (`Planner::history`), given to the next at its start (`Planner::learn`). The planner does not keep it anywhere
/// itself.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct History {
    pub units: Vec<UnitHistory>,
}

struct Signal {
    delays: Gaps,
    /// the signal's time, while no use of the unit has followed it
    open: Option<f64>,
}

struct Unit {
    cfg: UnitCfg,
    loads: Series,
    gaps: Gaps,
    /// the last use and its batch
    last: Option<(f64, u64)>,
    signals: HashMap<u32, Signal>,
    next_at: Option<f64>,
    loaded: bool,
    loading: bool,
    busy: bool,
    wanted: bool,
    /// switched off (F9): leaves once not in use, never preloaded, until it is wanted again
    off: bool,
    /// the plan sent it away (memory short, or below its rent) and it has not been in memory since
    sent_away: bool,
    /// its last load failed: not loaded by the plan again until it is asked for anew (switched on, or a use)
    broken: bool,
    /// when its load in flight was begun, and when a use first asked for it while it was not in memory
    began: Option<f64>,
    needed: Option<f64>,
    /// its load in flight was begun ahead of any use, and a unit that was needed arrived while it ran
    ahead: bool,
    stood_in_the_way: bool,
    /// each load and how late it came to its use, together: the unit is begun the largest of the last ones ahead
    leads: Series,
    /// uses that found it gone after the plan sent it away: its loss weighs 1 + misses, the multiplier of the
    /// constraint "no miss", raised by one at each
    misses: u32,
    /// the wait expected for it, s, added up over the plans since it is out of memory
    owed: f64,
    /// its chance at the last plan
    chance_then: f64,
}

pub struct Planner {
    cfg: PlanCfg,
    units: Vec<Unit>,
    /// the last plan's time
    planned_at: Option<f64>,
    /// of the last loads ahead, 1 for each that a needed unit arrived during
    contended: Series,
}

impl Planner {
    pub fn new(cfg: PlanCfg, units: Vec<UnitCfg>) -> Result<Self, String> {
        cfg.validate()?;
        let units = units
            .into_iter()
            .map(|u| Unit {
                cfg: u,
                loads: Series::new(cfg.load_window, cfg.load_estimate),
                gaps: Gaps::new(cfg.gaps),
                last: None,
                signals: HashMap::new(),
                next_at: None,
                loaded: false,
                loading: false,
                busy: false,
                wanted: false,
                off: false,
                sent_away: false,
                broken: false,
                began: None,
                needed: None,
                ahead: false,
                stood_in_the_way: false,
                leads: Series::new(cfg.load_window, Estimate::Max),
                misses: 0,
                owed: 0.0,
                chance_then: 0.0,
            })
            .collect();
        let contended = Series::new(cfg.load_window, Estimate::Mean);
        Ok(Self { cfg, units, planned_at: None, contended })
    }

    /// A use at `now` by batch `batch`: the pieces of one batch (a phrase, a pass of blocks) are one use, the gap runs
    /// from the last use of a batch to the first of the next. It closes every open signal and the known next use.
    pub fn used(&mut self, now: f64, unit: usize, batch: u64) {
        let new_pass = self.units[unit].last.is_none_or(|(_, b)| b != batch);
        let u = &mut self.units[unit];
        // a miss of the plan: it sent the unit away and here it is needed, counted once
        if std::mem::take(&mut u.sent_away) && !u.loaded {
            u.misses += 1;
        }
        if let Some((t, b)) = u.last {
            if b != batch {
                u.gaps.observe(now - t);
            }
        }
        u.last = Some((now, batch));
        for s in u.signals.values_mut() {
            if let Some(t) = s.open.take() {
                s.delays.observe(now - t);
            }
        }
        u.next_at = None;
        // the use is a signal to the other units: the delays from it to their uses are learned as any signal's
        if new_pass {
            let (kind, gaps) = (Self::use_kind(unit), self.cfg.gaps);
            for (i, other) in self.units.iter_mut().enumerate() {
                if i != unit {
                    let s = other.signals.entry(kind).or_insert_with(|| Signal { delays: Gaps::new(gaps), open: None });
                    if s.open.is_some() {
                        s.delays.observe(f64::INFINITY);
                    }
                    s.open = Some(now);
                }
            }
        }
    }

    /// A use that needs the unit resident: it loads whatever it costs.
    pub fn want(&mut self, now: f64, unit: usize, batch: u64) {
        self.used(now, unit, batch);
        let u = &mut self.units[unit];
        u.wanted = !u.loaded;
        if !u.loaded {
            u.needed.get_or_insert(now);
        }
        (u.off, u.broken) = (false, false);
        if !self.units[unit].loaded {
            for (i, other) in self.units.iter_mut().enumerate() {
                other.stood_in_the_way |= i != unit && other.loading && other.ahead;
            }
        }
    }

    /// Switched off: the unit leaves as soon as it is not in use and is not preloaded until it is wanted again.
    pub fn off(&mut self, unit: usize) {
        let u = &mut self.units[unit];
        (u.off, u.wanted, u.next_at) = (true, false, None);
    }

    /// Switched on and asked for now (F9 on): loads before any use.
    pub fn on(&mut self, now: f64, unit: usize) {
        let u = &mut self.units[unit];
        (u.off, u.broken, u.next_at) = (false, false, Some(now));
    }

    /// A signal with no order of its own (start of speech). One still open, that no use followed, is a miss.
    pub fn signal(&mut self, now: f64, kind: u32) {
        let gaps = self.cfg.gaps;
        for u in &mut self.units {
            let s = u.signals.entry(kind).or_insert_with(|| Signal { delays: Gaps::new(gaps), open: None });
            if s.open.is_some() {
                s.delays.observe(f64::INFINITY);
            }
            s.open = Some(now);
        }
    }

    /// The graph's order: `unit` is used `in_s` from `now`.
    pub fn next(&mut self, now: f64, unit: usize, in_s: f64) {
        if in_s.is_finite() {
            self.units[unit].next_at = Some(now + in_s.max(0.0));
        }
    }

    pub fn loaded(&mut self, unit: usize, took_s: f64) {
        let u = &mut self.units[unit];
        (u.loaded, u.loading, u.wanted, u.sent_away) = (true, false, false, false);
        u.loads.observe(took_s);
        // begun ahead and still late, by what was left of the load when the use came. A load in time adds nothing,
        // nor does one the use itself began: nothing announced that one, so beginning earlier is not what it lacks
        let late = match (u.began.take(), u.needed.take()) {
            (Some(began), Some(needed)) if began < needed => (began + took_s - needed).max(0.0),
            _ => 0.0,
        };
        u.leads.observe(took_s + late);
        if std::mem::take(&mut u.ahead) {
            let stood = std::mem::take(&mut u.stood_in_the_way);
            self.contended.observe(if stood { 1.0 } else { 0.0 });
        }
    }

    pub fn failed(&mut self, unit: usize) {
        let u = &mut self.units[unit];
        (u.loaded, u.loading, u.wanted, u.next_at, u.broken) = (false, false, false, None, true);
    }

    pub fn unloaded(&mut self, unit: usize) {
        self.units[unit].loaded = false;
    }

    /// An unload the plan asked for did not happen (the unit was taken for use meanwhile): it is still in memory.
    pub fn kept(&mut self, unit: usize) {
        self.units[unit].loaded = true;
    }

    /// In use by a consumer: never leaves.
    pub fn set_busy(&mut self, unit: usize, busy: bool) {
        self.units[unit].busy = busy;
    }

    pub fn load_s(&self, unit: usize) -> f64 {
        self.units[unit].loads.estimate().unwrap_or(self.cfg.default_load_s)
    }

    /// q: the share of the last loads ahead during which a unit that was needed arrived, 0 before any. A load
    /// ahead is charged q / 2 of its time (proofs/LoadAhead.lean).
    pub fn contention(&self) -> f64 {
        self.contended.estimate().unwrap_or(0.0)
    }

    /// How far ahead of its use the unit is begun, s: its load and how late it came, the largest of the last loads.
    /// A little late moves it a little, very late moves it far, and loads in time bring it back to its load.
    pub fn horizon(&self, unit: usize) -> f64 {
        self.units[unit].leads.estimate().unwrap_or_else(|| self.load_s(unit))
    }

    pub fn gaps(&self, unit: usize) -> usize {
        self.units[unit].gaps.len()
    }

    /// The kind of the signal a use of `unit` is to the other units: the kinds from the top of u32 down are taken.
    pub fn use_kind(unit: usize) -> u32 {
        u32::MAX - unit as u32
    }

    pub fn signal_gaps(&self, unit: usize, kind: u32) -> usize {
        self.units[unit].signals.get(&kind).map_or(0, |s| s.delays.len())
    }

    /// The misses of the unit the plan caused: what they add to the weight of its loss.
    pub fn misses(&self, unit: usize) -> u32 {
        self.units[unit].misses
    }

    /// What a wait for the unit weighs: 1 + its misses above the fewest among the units of its pool that are in use.
    /// As in GreedyDual, what all have in common is not a difference between them.
    pub fn weight(&self, unit: usize) -> f64 {
        let pool = self.units[unit].cfg.pool;
        let floor = self.units.iter().filter(|u| u.cfg.pool == pool && u.last.is_some() && !u.off).map(|u| u.misses).min().unwrap_or(0);
        1.0 + self.units[unit].misses.saturating_sub(floor) as f64
    }

    /// What this run has learned, to give to the next one.
    pub fn history(&self) -> History {
        let seen = |g: &Gaps| g.values().map(|v| v.is_finite().then_some(v)).collect::<Vec<_>>();
        let units = self
            .units
            .iter()
            .map(|u| {
                let mut signals: Vec<_> = u.signals.iter().map(|(&kind, s)| (kind, seen(&s.delays))).collect();
                signals.sort_by_key(|s| s.0);
                UnitHistory { loads: u.loads.values().collect(), gaps: seen(&u.gaps), signals, leads: u.leads.values().collect(), misses: u.misses }
            })
            .collect();
        History { units }
    }

    /// Begin with what an earlier run learned: its observations count as older than any of this run's, which push
    /// them out of the windows. The units must be the same, in the same order.
    pub fn learn(&mut self, history: &History) -> Result<(), String> {
        if history.units.len() != self.units.len() {
            return Err(format!("the history is of {} units, the planner has {}", history.units.len(), self.units.len()));
        }
        let gaps = self.cfg.gaps;
        for (u, h) in self.units.iter_mut().zip(&history.units) {
            h.loads.iter().for_each(|&x| u.loads.observe(x));
            h.leads.iter().for_each(|&x| u.leads.observe(x));
            u.misses += h.misses;
            h.gaps.iter().for_each(|g| u.gaps.observe(g.unwrap_or(f64::INFINITY)));
            for (kind, delays) in &h.signals {
                let s = u.signals.entry(*kind).or_insert_with(|| Signal { delays: Gaps::new(gaps), open: None });
                delays.iter().for_each(|d| s.delays.observe(d.unwrap_or(f64::INFINITY)));
            }
        }
        Ok(())
    }

    pub fn is_loaded(&self, unit: usize) -> bool {
        self.units[unit].loaded
    }

    pub fn units(&self) -> usize {
        self.units.len()
    }

    /// A unit in use (used at least once) before its gaps are warm (rule 5). One never used, a recognizer not
    /// chosen, is not cold.
    fn cold(&self, i: usize) -> bool {
        let u = &self.units[i];
        u.last.is_some() && !u.gaps.warm()
    }

    /// The rent of the unit's bytes in its pool, s of expected wait.
    fn rent(&self, i: usize) -> f64 {
        let u = &self.units[i];
        let per_gib = self.cfg.rent_s_per_gib.get(u.cfg.pool).copied().unwrap_or(0.0);
        u.cfg.bytes as f64 / (1u64 << 30) as f64 * per_gib
    }

    /// How surely `later` is used after `earlier` and not the other way: P(it follows a use of `earlier` sooner than
    /// `earlier` has ever followed a use of it). 0 until both delays are learned.
    fn follows(&self, later: usize, earlier: usize) -> f64 {
        let (l, e) = (&self.units[later], &self.units[earlier]);
        let after = l.signals.get(&Self::use_kind(earlier)).filter(|s| s.delays.warm());
        let back = e.signals.get(&Self::use_kind(later)).and_then(|s| s.delays.least());
        match (after, back) {
            (Some(s), Some(back)) => s.delays.within(0.0, back),
            _ => 0.0,
        }
    }

    /// When the unit is due by what it has learned, s from `now`: the soonest that a signal still open gives it, the
    /// median of the delays it has not yet outlived. None: no signal tells.
    fn due_in(&self, now: f64, i: usize) -> Option<f64> {
        self.units[i]
            .signals
            .values()
            .filter(|s| s.delays.warm())
            .filter_map(|s| s.delays.median_after(now - s.open?))
            .reduce(f64::min)
    }

    /// How far ahead of its use each unit is begun at `now`, s. The loader does one load at a time, so a unit out of
    /// memory begins early enough for those due after it too: from the last one due back,
    /// begin = min(its use, the begin of the next) − its horizon. A unit no signal tells of begins its horizon ahead.
    fn reach(&self, now: f64) -> Vec<f64> {
        let mut reach: Vec<f64> = (0..self.units.len()).map(|i| self.horizon(i)).collect();
        let mut due: Vec<(f64, usize)> = self
            .units
            .iter()
            .enumerate()
            .filter(|(_, u)| !u.loaded && !u.loading && !u.off && !u.broken)
            .filter_map(|(i, _)| Some((self.due_in(now, i)?, i)))
            .collect();
        due.sort_by(|a, b| b.0.total_cmp(&a.0));
        let mut next = f64::INFINITY;
        for (d, i) in due {
            next = d.min(next) - reach[i];
            reach[i] = d - next;
        }
        reach
    }

    /// How much more wait must be expected for unit `i` before `victims` leave for it, s (0 or less: they may). An
    /// idle unit is rented by the wait of the one outside and bought back by its reload: it
    /// stays until that wait adds up to its reload, less by the trust in the forecast, 1 − the chance. A known or a
    /// cold use is sure; a unit that follows `i` leaves at its use anyway.
    fn due(&self, views: &[View], i: usize, victims: &[usize]) -> f64 {
        let sure = views[i].next_s.is_some() || self.cold(i);
        let doubt = if sure { 0.0 } else { 1.0 - views[i].p };
        let reload: f64 = victims.iter().map(|&v| views[v].lead() * (1.0 - self.follows(v, i))).sum();
        self.cfg.stay * doubt * reload - self.units[i].owed
    }

    /// What loading unit `i` with `room` bytes free would take: the wait it saves, the loss of what leaves for it, and
    /// what leaves. None if it cannot fit. Two units with no room for both, one used right after
    /// the other: the later one leaves at the earlier one's use whatever is done now, so its leaving now costs
    /// nothing; and the later one in the earlier one's place saves nothing and makes the earlier one's load a wait.
    /// What may leave is weighed over the same time ahead as the unit it leaves for (`reach`), else a unit begun
    /// early for those behind it would outweigh one of the same worth in memory.
    fn offer(&self, now: f64, reach: &[f64], views: &[View], i: usize, room: isize) -> Option<(f64, f64, Vec<usize>)> {
        let short = views[i].bytes as i128 - room as i128;
        if short <= 0 {
            return Some((loss(&views[i], self.cfg.spare), 0.0, Vec::new()));
        }
        let mut seen = views.to_vec();
        for (v, view) in seen.iter_mut().enumerate() {
            if view.loaded && !view.busy {
                if reach[i] > reach[v] {
                    view.p = self.chance(now, v, reach[i]);
                }
                view.p *= 1.0 - self.follows(v, i);
            }
        }
        let spare = self.cfg.spare;
        let victims = evict(&seen, usize::try_from(short).ok()?, spare)?;
        let cost = victims.iter().map(|&v| loss(&seen[v], spare)).sum();
        let after: Vec<f64> = victims.iter().map(|&v| self.follows(i, v)).collect();
        let stands = after.iter().map(|q| 1.0 - q).fold(1.0, f64::min);
        let waits: f64 = victims.iter().zip(&after).map(|(&v, q)| q * views[i].p * views[v].lead()).sum();
        Some((loss(&views[i], spare) * stands - waits, cost, victims))
    }

    /// The margin of a load begun by a signal of `kind`: that of a known use (spare) for a signal the caller sends,
    /// none for a use of another unit, whose delay is as exact as the unit's own pauses.
    fn margin(&self, kind: u32) -> f64 {
        if (u32::MAX - kind) as usize >= self.units.len() { self.cfg.spare } else { 1.0 }
    }

    /// P(used within `t`, how far ahead it is begun) at `now`; after a signal the caller sent, within that · spare.
    /// A unit that came late is begun farther ahead, so an earlier use announces it than the one before it.
    fn chance(&self, now: f64, i: usize, t: f64) -> f64 {
        let u = &self.units[i];
        if self.cold(i) {
            return 1.0;
        }
        let own = u.last.map_or(0.0, |(at, _)| u.gaps.within(now - at, t));
        u.signals.iter().filter_map(|(&kind, s)| s.open.map(|at| s.delays.within(now - at, t * self.margin(kind)))).fold(own, f64::max)
    }

    fn views(&self, now: f64) -> Vec<View> {
        let reach = self.reach(now);
        (0..self.units.len())
            .map(|i| {
                let u = &self.units[i];
                View {
                    bytes: u.cfg.bytes,
                    load_s: self.load_s(i),
                    loaded: u.loaded,
                    busy: u.busy || u.loading,
                    next_s: u.next_at.map(|at| at - now),
                    due_s: self.due_in(now, i),
                    p: self.chance(now, i, reach[i]),
                    weight: self.weight(i),
                }
            })
            .collect()
    }

    /// The decisions at `now` with `headroom[pool]` bytes above each pool's reserve (negative: memory is short). A
    /// pool with no headroom given is not decided on.
    pub fn plan(&mut self, now: f64, headroom: &[isize]) -> Plan {
        let mut out = Plan::default();
        // what each unit outside is owed: the chance it had at the last plan, over the time since, no more than one
        // load of it
        let dt = self.planned_at.map_or(0.0, |at| (now - at).max(0.0));
        self.planned_at = Some(now);
        let reach = self.reach(now);
        for (i, &t) in reach.iter().enumerate() {
            let (chance, load) = (self.chance(now, i, t), self.load_s(i));
            let u = &mut self.units[i];
            u.owed = if u.loaded || u.loading || u.off { 0.0 } else { u.owed + u.chance_then * dt.min(load) };
            u.chance_then = chance;
        }
        let pools = self.units.iter().map(|u| u.cfg.pool + 1).max().unwrap_or(0).min(headroom.len());
        for (pool, &room) in headroom.iter().enumerate().take(pools) {
            self.plan_pool(now, pool, room, &mut out);
        }
        out.wake_at = (0..pools).filter_map(|pool| self.wake_at(now, pool, headroom[pool])).reduce(f64::min);
        out
    }

    /// What is free in the pool once the loads in flight have landed.
    fn room(&self, pool: usize, headroom: isize) -> isize {
        let in_flight: isize = self.units.iter().filter(|u| u.cfg.pool == pool && u.loading).map(|u| u.cfg.bytes as isize).sum();
        headroom.saturating_sub(in_flight)
    }

    /// The views of one pool: a unit of another pool is neither loaded nor a candidate here.
    fn pool_views(&self, now: f64, pool: usize) -> Vec<View> {
        let mut views = self.views(now);
        for (v, u) in views.iter_mut().zip(&self.units) {
            if u.cfg.pool != pool {
                (v.loaded, v.busy) = (false, true);
            }
        }
        views
    }

    fn plan_pool(&mut self, now: f64, pool: usize, headroom: isize, out: &mut Plan) {
        let spare = self.cfg.spare;
        let mut views = self.pool_views(now, pool);
        let reach = self.reach(now);
        let mine = |u: &Unit| u.cfg.pool == pool;
        let mut room = self.room(pool, headroom);

        let free = |victims: Vec<usize>, units: &mut Vec<Unit>, views: &mut Vec<View>, room: &mut isize, out: &mut Plan| {
            for v in victims {
                units[v].sent_away = !units[v].off;
                units[v].loaded = false;
                views[v].loaded = false;
                *room += units[v].cfg.bytes as isize;
                out.unload.push(v);
            }
        };
        let start = |i: usize, units: &mut Vec<Unit>, views: &mut Vec<View>, room: &mut isize, out: &mut Plan| {
            units[i].loading = true;
            units[i].ahead = !units[i].wanted;
            units[i].began = Some(now);
            views[i].busy = true;
            *room -= units[i].cfg.bytes as isize;
            out.load.push(i);
        };

        // a unit switched off leaves once it is not in use
        let off: Vec<usize> = (0..self.units.len()).filter(|&i| mine(&self.units[i]) && self.units[i].off && views[i].loaded && !views[i].busy).collect();
        free(off, &mut self.units, &mut views, &mut room, out);

        // a unit asked for loads first, whatever it costs
        for i in 0..self.units.len() {
            let u = &self.units[i];
            if mine(u) && u.wanted && !u.loaded && !u.loading {
                let short = u.cfg.bytes as isize - room;
                if short > 0 {
                    if let Some(victims) = evict(&views, short as usize, spare) {
                        free(victims, &mut self.units, &mut views, &mut room, out);
                    }
                }
                start(i, &mut self.units, &mut views, &mut room, out);
            }
        }

        // memory short: give back the lowest loss per byte
        if room < 0 {
            let victims = evict(&views, (-room) as usize, spare)
                .unwrap_or_else(|| (0..views.len()).filter(|&i| views[i].loaded && !views[i].busy).collect());
            free(victims, &mut self.units, &mut views, &mut room, out);
        }

        // a unit that saves less wait than the rent of its memory leaves, room or not; a cold first one stays
        let below: Vec<usize> = (0..views.len())
            .filter(|&i| views[i].loaded && !views[i].busy && !self.cold(i) && loss(&views[i], spare) < self.rent(i))
            .collect();
        free(below, &mut self.units, &mut views, &mut room, out);

        // the rest: the most valuable first, when it beats the price and the rent of its memory
        let rest = out.load.len();
        let mut candidates: Vec<usize> =
            (0..views.len()).filter(|&i| !views[i].loaded && !views[i].busy && !self.units[i].off && !self.units[i].broken).collect();
        candidates.sort_by(|&a, &b| loss(&views[b], spare).total_cmp(&loss(&views[a], spare)));
        for i in candidates {
            // what leaves for it must be worth less by the margin of the load times (spare), else units of one worth
            // take each other's place by the noise of their measured loads
            let Some((gain, cost, victims)) = self.offer(now, &reach, &views, i, room) else { continue };
            let cost = cost * spare;
            if gain <= 0.0 {
                continue;
            }
            let charge = (self.cfg.load_cost + self.contention() / 2.0) * views[i].load_s;
            if self.due(&views, i, &victims) > 0.0 {
                continue;
            }
            if gain > cost + self.rent(i) + charge || (self.cold(i) && gain > cost) {
                free(victims, &mut self.units, &mut views, &mut room, out);
                start(i, &mut self.units, &mut views, &mut room, out);
            }
        }
        // the loader takes them in this order: the one due first goes first
        out.load[rest..].sort_by(|&a, &b| views[a].due_s.unwrap_or(f64::INFINITY).total_cmp(&views[b].due_s.unwrap_or(f64::INFINITY)));
    }

    /// The first moment after `now` a unit not in memory becomes worth loading: a known use's start, or the pause at
    /// which its chance first beats the price of its memory now.
    fn wake_at(&self, now: f64, pool: usize, headroom: isize) -> Option<f64> {
        let spare = self.cfg.spare;
        let views = &self.pool_views(now, pool);
        let room = self.room(pool, headroom);
        let reach = self.reach(now);
        let mut wake: Option<f64> = None;
        let mut at = |t: f64| {
            if t > now && t.is_finite() {
                wake = Some(wake.map_or(t, |w: f64| w.min(t)));
            }
        };
        for (i, u) in self.units.iter().enumerate() {
            if u.cfg.pool != pool || u.loaded || u.loading || u.off || u.broken {
                continue;
            }
            let load = self.horizon(i);
            if let Some(next) = u.next_at {
                at(next - views[i].lead() * spare);
            }
            let Some((gain, cost, victims)) = self.offer(now, &reach, views, i, room) else { continue };
            let due = self.due(views, i, &victims);
            if due > 0.0 && views[i].p > 0.0 {
                at(now + due / views[i].p);
            }
            // the share of its loss that stands against what it would take the place of
            let stands = if views[i].p > 0.0 { gain / loss(&views[i], spare) } else { 1.0 };
            if stands.is_nan() || stands <= 0.0 {
                continue;
            }
            let p = ((cost * spare + self.rent(i)) / load + self.cfg.load_cost + self.contention() / 2.0) / stands;
            if let Some((last, _)) = u.last {
                if let Some(s) = u.gaps.first_above(now - last, reach[i], p) {
                    at(last + s);
                }
            }
            for (&kind, s) in &u.signals {
                if let Some(open) = s.open {
                    if let Some(d) = s.delays.first_above(now - open, reach[i] * self.margin(kind), p) {
                        at(open + d);
                    }
                }
            }
        }
        wake
    }
}
