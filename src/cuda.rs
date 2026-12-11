//! The CUDA backend: each unit's weights wait in pinned RAM, a load copies them to the card on a copy stream of its
//! own and records an event after the copy, and `ready` (inside `wait`, on the consumer's thread) makes the compute
//! stream wait on that event, so the compute never reads a unit before its copy is done and the host never blocks.
//! An unload frees the unit on the copy stream after the compute stream's work so far, so a kernel still queued on a
//! unit keeps it until it ends.

use crate::run::Backend;
use cudarc::driver::{CudaContext, CudaEvent, CudaSlice, CudaStream, PinnedHostSlice};
use serde::{Deserialize, Serialize};
use std::sync::{Arc, Mutex};

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct CudaCfg {
    /// the card's ordinal
    pub device: usize,
    /// the share of the card's memory left to everything else
    pub reserve_fraction: f64,
}

impl CudaCfg {
    pub fn validate(&self) -> Result<(), String> {
        if !(0.0..1.0).contains(&self.reserve_fraction) {
            return Err(format!("reserve_fraction must be in [0, 1), got {}", self.reserve_fraction));
        }
        Ok(())
    }
}

struct Unit {
    host: PinnedHostSlice<u8>,
    device: Mutex<Option<(CudaSlice<u8>, CudaEvent)>>,
}

pub struct Cuda {
    cfg: CudaCfg,
    ctx: Arc<CudaContext>,
    copy: Arc<CudaStream>,
    compute: Arc<CudaStream>,
    units: Vec<Unit>,
}

fn es(e: impl std::fmt::Debug) -> String {
    format!("cuda: {e:?}")
}

impl Cuda {
    /// Each unit's weights, copied into pinned RAM once.
    pub fn new(cfg: CudaCfg, weights: Vec<Vec<u8>>) -> Result<Self, String> {
        cfg.validate()?;
        let ctx = CudaContext::new(cfg.device).map_err(es)?;
        // the streams are kept in order by this backend's own events (ready, unload), as a consumer that hands raw
        // pointers to its kernels (onnxruntime, candle) needs; cudarc's own tracking would hide a missing one
        unsafe { ctx.disable_event_tracking() };
        let copy = ctx.new_stream().map_err(es)?;
        let compute = ctx.new_stream().map_err(es)?;
        let units = weights
            .into_iter()
            .map(|w| {
                let mut host = unsafe { ctx.alloc_pinned::<u8>(w.len().max(1)) }.map_err(es)?;
                host.as_mut_slice().map_err(es)?[..w.len()].copy_from_slice(&w);
                Ok(Unit { host, device: Mutex::new(None) })
            })
            .collect::<Result<Vec<_>, String>>()?;
        Ok(Self { cfg, ctx, copy, compute, units })
    }

    pub fn sizes(&self) -> Vec<usize> {
        self.units.iter().map(|u| u.host.len()).collect()
    }

    pub fn copy(&self) -> &Arc<CudaStream> {
        &self.copy
    }

    /// The stream the consumer computes on: `wait` makes it wait for the unit's copy.
    pub fn compute(&self) -> &Arc<CudaStream> {
        &self.compute
    }

    /// (free, total) bytes of the card.
    pub fn memory(&self) -> Result<(usize, usize), String> {
        self.ctx.mem_get_info().map_err(es)
    }

    /// The unit on the card, None when it is not loaded. Use it on the compute stream, under the unit's guard.
    pub fn with<R>(&self, unit: usize, f: impl FnOnce(&CudaSlice<u8>) -> R) -> Option<R> {
        self.units.get(unit)?.device.lock().unwrap().as_ref().map(|(d, _)| f(d))
    }
}

impl Backend for Cuda {
    fn load(&self, unit: usize) -> Result<(), String> {
        let u = self.units.get(unit).ok_or_else(|| format!("no unit {unit}"))?;
        let mut device = unsafe { self.copy.alloc::<u8>(u.host.len()) }.map_err(es)?;
        self.copy.memcpy_htod(&u.host, &mut device).map_err(es)?;
        let copied = self.copy.record_event(None).map_err(es)?;
        *u.device.lock().unwrap() = Some((device, copied));
        Ok(())
    }

    fn unload(&self, unit: usize) {
        let Some(u) = self.units.get(unit) else { return };
        let Some((device, _)) = u.device.lock().unwrap().take() else { return };
        // the compute stream's work so far may still read the unit: the free waits for it
        if let Ok(done) = self.compute.record_event(None) {
            let _ = self.copy.wait(&done);
        }
        drop(device);
    }

    fn ready(&self, unit: usize) -> Result<(), String> {
        let u = self.units.get(unit).ok_or_else(|| format!("no unit {unit}"))?;
        let device = u.device.lock().unwrap();
        let (_, copied) = device.as_ref().ok_or_else(|| format!("unit {unit} is not on the card"))?;
        self.compute.wait(copied).map_err(es)
    }

    /// One pool, the card.
    fn headroom(&self, _pool: usize) -> isize {
        match self.ctx.mem_get_info() {
            Ok((free, total)) => free as isize - (total as f64 * self.cfg.reserve_fraction) as isize,
            Err(_) => 0,
        }
    }
}
