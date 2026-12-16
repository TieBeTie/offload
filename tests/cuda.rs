//! The CUDA backend on the card: weights in pinned RAM, copies on a copy stream of their own, the compute stream waits
//! on the event recorded after each unit's copy. Runs with `--features cuda` on a machine with a card.
#![cfg(feature = "cuda")]

use predictive_offloading::chance::GapsCfg;
use predictive_offloading::cuda::{Cuda, CudaCfg};
use predictive_offloading::planner::{PlanCfg, UnitCfg};
use predictive_offloading::run::{Backend, Offload, RunCfg};
use predictive_offloading::stats::Estimate;
use std::sync::Arc;

const MB: usize = 1 << 20;

fn pattern(unit: usize, bytes: usize) -> Vec<u8> {
    (0..bytes).map(|i| (i.wrapping_mul(31).wrapping_add(unit * 7) % 251) as u8).collect()
}

fn cfg() -> RunCfg {
    RunCfg {
        plan: PlanCfg {
            gaps: GapsCfg { window: 16, half_life: f64::INFINITY, warm_after: 3 },
            load_window: 8,
            load_estimate: Estimate::Median,
            default_load_s: 0.05,
            spare: 1.5,
            rent_s_per_gib: vec![],
            load_cost: 0.0,
            stay: 0.0,
        },
        ring: 1024,
        spin_us: 200,
        poll_s: 0.02,
        loaders: 1,
    }
}

fn cuda(sizes: &[usize]) -> Arc<Cuda> {
    let weights = sizes.iter().enumerate().map(|(u, &b)| pattern(u, b)).collect();
    Arc::new(Cuda::new(CudaCfg { device: 0, reserve_fraction: 0.05 }, weights).unwrap())
}

fn units(c: &Cuda) -> Vec<UnitCfg> {
    c.sizes().into_iter().map(|bytes| UnitCfg { bytes, pool: 0, head: None }).collect()
}

/// The copy runs on its own stream and the compute stream reads the unit right after `wait`, without a synchronize
/// of the host: what it reads is the whole unit, because it waited on the copy's event.
#[test]
fn the_compute_stream_reads_a_unit_whole_right_after_wait() {
    let c = cuda(&[4 * MB, 256 * MB, 4 * MB]);
    assert_ne!(c.copy().cu_stream(), c.compute().cu_stream(), "two streams");
    let off = Offload::start(cfg(), units(&c), c.clone()).unwrap();
    let mut n = off.notifier();
    let guard = n.wait(1, 0).unwrap();
    // the copy of 256 MB takes tens of ms: work queued on the compute stream now ends only after it
    let copy_tail = c.copy().record_event(None).unwrap();
    c.compute().record_event(None).unwrap().synchronize().unwrap();
    assert!(
        unsafe { cudarc::driver::result::event::query(copy_tail.cu_event()) }.is_ok(),
        "the compute stream finished before the unit's copy: it did not wait on the copy's event"
    );
    let back: Vec<u8> = c.with(1, |d| c.compute().clone_dtoh(d).unwrap()).unwrap();
    drop(guard);
    assert!(back == pattern(1, 256 * MB), "the unit read back differs from its weights");
}

#[test]
fn an_unloaded_unit_gives_its_memory_back() {
    let c = cuda(&[256 * MB]);
    c.load(0).unwrap();
    c.copy().synchronize().unwrap();
    let loaded = c.headroom(0);
    c.unload(0);
    c.copy().synchronize().unwrap();
    let freed = c.headroom(0) - loaded;
    assert!(freed >= (250 * MB) as isize, "freed {} MB", freed / MB as isize);
    assert!(c.with(0, |_| ()).is_none());
}

#[test]
fn the_headroom_is_the_free_memory_above_the_reserve() {
    let c = cuda(&[MB]);
    let (free, total) = c.memory().unwrap();
    let h = c.headroom(0);
    let expected = free as isize - (total as f64 * 0.05) as isize;
    assert!((h - expected).abs() < (64 * MB) as isize, "headroom {h}, expected about {expected}");
}
