//! What to load, where and when, for any network: the decisions only, the copies are each program's own.
//!
//! Resources sit on tiers (SSD, RAM, VRAM). Read-only weights are read from the SSD, mutable state (KV) never goes
//! there by itself. From measured costs (`stats`, per call or per batch, the estimate set in the configuration) the
//! cyclic `pipeline` picks its slot depths (wan-dit-lab's blocks), the event `schedule` picks when a model loads and
//! which leaves (the tutor's models), `budget` admits an allocation against the RAM reserve and `lateness` counts
//! what came late to its consumer.

pub mod budget;
pub mod lateness;
pub mod pipeline;
pub mod schedule;
pub mod stats;
