//! What to load, where and when, for any network.
//!
//! Resources sit on tiers (SSD, RAM, VRAM). Read-only weights are read from the SSD, mutable state (KV) never goes
//! there by itself. From measured costs (`stats`, per call or per batch, the estimate set in the configuration) the
//! cyclic `pipeline` picks its slot depths (wan-dit-lab's blocks), `budget` admits an allocation against the RAM
//! reserve and `lateness` counts what came late to its consumer.
//!
//! Preloading, one rule for every unit (a block, a graph, a session) of every model: `chance` estimates the chance
//! of a use within a horizon from a decaying history of gaps, `policy` prices memory and picks what leaves, `planner`
//! turns uses, signals and the graph's order into loads, unloads and the next wake, and `run` is the small API over it
//! (`notify`, `prefetch`, `wait`) with a scheduler thread and a backend that does the copies: `owners` (each unit's own load and
//! unload, on the loader threads) or `cuda` (with the feature of that name). `schedule` is the older event schedule (the Keeper), kept until its users move to `run`.

pub mod budget;
pub mod chance;
#[cfg(feature = "cuda")]
pub mod cuda;
pub mod lateness;
pub mod owners;
pub mod pipeline;
pub mod planner;
pub mod policy;
pub mod run;
pub mod schedule;
pub mod stats;
