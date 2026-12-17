//! What to load, where and when, for any network.
//!
//! Resources (weights, state, buffers, code) sit on tiers (SSD, RAM, VRAM). One rule for every unit of every model:
//! `chance` estimates the chance of a use within a horizon from a decaying history of gaps, `policy` prices memory and
//! picks what leaves, `planner` turns uses and signals into loads, unloads and the next wake, and `run` is the small
//! API over it (`notify`, `prefetch`, `wait`) with a scheduler thread and a backend that does the copies: `owners`
//! (each unit's own load and unload, on the loader threads) or `cuda` (with the feature of that name). `keep` holds a
//! unit its user wants resident, `stats` estimates a cost from its measurements, `budget` reads the RAM above a
//! reserve and `lateness` counts what came late to its consumer.

pub mod budget;
pub mod chance;
#[cfg(feature = "cuda")]
pub mod cuda;
pub mod keep;
pub mod lateness;
pub mod owners;
pub mod planner;
pub mod policy;
pub mod run;
pub mod stats;
