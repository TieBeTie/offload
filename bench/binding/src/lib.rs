//! The Python binding: `predictive_offloading_core.Offload(units, budgets, load, unload)`. Each unit's load and unload are Python
//! callables, called on the library's threads; a pool's headroom is its budget less the bytes of the units in it and
//! what the caller says the computation takes (`other`), so the scheduler never asks the interpreter for it. A `wait` leaves the interpreter free while it blocks.
use predictive_offloading::chance::GapsCfg;
use predictive_offloading::planner::{History, PlanCfg, UnitCfg};
use predictive_offloading::run::{Backend, By, Event, Fact, Guard, Notifier, Offload, RunCfg, Why};
use predictive_offloading::stats::Estimate;
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use std::sync::atomic::{AtomicIsize, Ordering::SeqCst};
use std::sync::{Arc, Mutex};
use std::time::Instant;

struct Callables {
    load: Py<PyAny>,
    unload: Py<PyAny>,
    units: Vec<UnitCfg>,
    budgets: Vec<isize>,
    held: Vec<AtomicIsize>,
    /// what else lives in each pool, as the caller measured it: the activations of the computation
    other: Vec<AtomicIsize>,
}

impl Backend for Callables {
    fn load(&self, unit: usize) -> Result<(), String> {
        Python::attach(|py| self.load.call1(py, (unit,)).map(|_| ()).map_err(|e| e.to_string()))?;
        self.held[self.units[unit].pool].fetch_add(self.units[unit].bytes as isize, SeqCst);
        Ok(())
    }
    fn unload(&self, unit: usize) {
        Python::attach(|py| {
            if let Err(e) = self.unload.call1(py, (unit,)) {
                e.print(py);
            }
        });
        self.held[self.units[unit].pool].fetch_sub(self.units[unit].bytes as isize, SeqCst);
    }
    fn headroom(&self, pool: usize) -> isize {
        self.budgets[pool] - self.held[pool].load(SeqCst) - self.other[pool].load(SeqCst)
    }
}

#[pyclass(name = "Offload")]
struct PyOffload {
    inner: Option<Offload>,
    backend: Arc<Callables>,
    facts: Arc<Mutex<Vec<(f64, Fact)>>>,
}

#[pymethods]
impl PyOffload {
    /// `units`: (bytes, pool) of each; `budgets`: bytes of each pool; `load(unit)`, `unload(unit)`; `history`: what
    /// `close` of an earlier run returned, to begin with what it learned.
    #[new]
    #[pyo3(signature = (units, budgets, load, unload, *, default_load_s=0.5, spare=1.5, window=16, warm_after=3, loaders=1, stay=0.0, load_cost=0.0, history=None))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        units: Vec<(usize, usize)>,
        budgets: Vec<isize>,
        load: Py<PyAny>,
        unload: Py<PyAny>,
        default_load_s: f64,
        spare: f64,
        window: usize,
        warm_after: usize,
        loaders: usize,
        stay: f64,
        load_cost: f64,
        history: Option<&str>,
    ) -> PyResult<Self> {
        let history: Option<History> =
            history.map(serde_json::from_str).transpose().map_err(|e| PyValueError::new_err(format!("history: {e}")))?;
        let units: Vec<UnitCfg> = units.into_iter().map(|(bytes, pool)| UnitCfg { bytes, pool }).collect();
        if let Some(u) = units.iter().find(|u| u.pool >= budgets.len()) {
            return Err(PyValueError::new_err(format!("pool {} has no budget", u.pool)));
        }
        let cfg = RunCfg {
            plan: PlanCfg {
                gaps: GapsCfg { window, half_life: f64::INFINITY, warm_after },
                load_window: 8,
                load_estimate: Estimate::Median,
                default_load_s,
                spare,
                rent_s_per_gib: vec![],
                load_cost,
                stay,
            },
            ring: 1024,
            spin_us: 200,
            poll_s: 0.02,
            loaders,
        };
        let held = budgets.iter().map(|_| AtomicIsize::new(0)).collect();
        let other = budgets.iter().map(|_| AtomicIsize::new(0)).collect();
        let backend = Arc::new(Callables { load, unload, units: units.clone(), budgets, held, other });
        let facts = Arc::new(Mutex::new(Vec::new()));
        let (sink, born) = (facts.clone(), Instant::now());
        let observe = Arc::new(move |f: Fact| sink.lock().unwrap().push((born.elapsed().as_secs_f64(), f)));
        let inner = Offload::start_from(cfg, units, backend.clone(), Some(observe), history.as_ref()).map_err(PyValueError::new_err)?;
        Ok(Self { inner: Some(inner), backend, facts })
    }

    fn notifier(&self) -> PyResult<PyNotifier> {
        Ok(PyNotifier { n: Mutex::new(self.live()?.notifier()) })
    }

    /// The pool also holds `bytes` that are not units (what the computation allocates): they are out of its budget.
    fn other(&self, pool: usize, bytes: isize) -> PyResult<()> {
        let slot = self.backend.other.get(pool).ok_or_else(|| PyValueError::new_err(format!("no pool {pool}")))?;
        slot.store(bytes, SeqCst);
        Ok(())
    }

    fn resident(&self, unit: usize) -> PyResult<bool> {
        Ok(self.live()?.resident(unit))
    }

    /// Each load, unload and use so far, oldest first, and forgets them.
    fn facts<'py>(&self, py: Python<'py>) -> PyResult<Vec<Bound<'py, PyDict>>> {
        let facts = std::mem::take(&mut *self.facts.lock().unwrap());
        facts.into_iter().map(|(at, f)| fact(py, at, f)).collect()
    }

    /// Stops the scheduler and returns what the run learned, as JSON, for the `history` of the next one (None if
    /// already closed). Its threads may be inside `unload`, so the interpreter is left free for them.
    fn close(&mut self, py: Python<'_>) -> PyResult<Option<String>> {
        let Some(inner) = self.inner.take() else { return Ok(None) };
        let history = py.detach(move || inner.stop());
        serde_json::to_string(&history).map(Some).map_err(|e| PyRuntimeError::new_err(e.to_string()))
    }
}

impl PyOffload {
    fn live(&self) -> PyResult<&Offload> {
        self.inner.as_ref().ok_or_else(|| PyRuntimeError::new_err("closed"))
    }
}

impl Drop for PyOffload {
    fn drop(&mut self) {
        // dropped with the interpreter held: the scheduler may want it to end, so it ends on a thread of its own
        if let Some(inner) = self.inner.take() {
            std::thread::spawn(move || drop(inner));
        }
    }
}

fn fact<'py>(py: Python<'py>, at: f64, f: Fact) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("at", at)?;
    let signal = |d: &Bound<'py, PyDict>, s: Option<(u32, f64)>| d.set_item("signal_age_s", s.map(|(_, age)| age));
    match f {
        Fact::Loaded { unit, took_s, headroom, by, signal: s } => {
            d.set_item("kind", "loaded")?;
            d.set_item("unit", unit)?;
            d.set_item("took_s", took_s)?;
            d.set_item("headroom", headroom)?;
            d.set_item("by", match by { By::Use => "use", By::Prefetch => "prefetch", By::Plan => "plan" })?;
            signal(&d, s)?;
        }
        Fact::Failed { unit, took_s } => {
            d.set_item("kind", "failed")?;
            d.set_item("unit", unit)?;
            d.set_item("took_s", took_s)?;
        }
        Fact::Unloaded { unit, why, headroom } => {
            d.set_item("kind", "unloaded")?;
            d.set_item("unit", unit)?;
            d.set_item("headroom", headroom)?;
            d.set_item("why", match why { Why::Off => "off", Why::Short => "short", Why::Plan => "plan" })?;
        }
        Fact::Used { unit, batch, ready, wait_s, signal: s } => {
            d.set_item("kind", "used")?;
            d.set_item("unit", unit)?;
            d.set_item("batch", batch)?;
            d.set_item("ready", ready)?;
            d.set_item("wait_s", wait_s)?;
            signal(&d, s)?;
        }
        Fact::Released { unit, held_s } => {
            d.set_item("kind", "released")?;
            d.set_item("unit", unit)?;
            d.set_item("held_s", held_s)?;
        }
    }
    Ok(d)
}

/// One thread's handle.
#[pyclass(name = "Notifier")]
struct PyNotifier {
    /// a ring has one producer: one thread at a time
    n: Mutex<Notifier>,
}

#[pymethods]
impl PyNotifier {
    /// An event with no order of its own (a prompt is being typed): the planner learns which units follow it.
    fn signal(&mut self, kind: u32) {
        self.n.lock().unwrap().notify(Event::Signal(kind));
    }
    /// `unit` is used `in_s` seconds from now.
    fn next(&mut self, unit: usize, in_s: f64) {
        self.n.lock().unwrap().notify(Event::Next { unit, in_s });
    }
    fn prefetch(&mut self, unit: usize) {
        self.n.lock().unwrap().prefetch(unit);
    }
    fn off(&mut self, unit: usize) {
        self.n.lock().unwrap().notify(Event::Off { unit });
    }
    /// A use of `unit`: returns once it is in memory; it stays there until the guard is released.
    fn wait(&mut self, py: Python<'_>, unit: usize, batch: u64) -> PyResult<PyGuard> {
        let n = &self.n;
        py.detach(move || n.lock().unwrap().wait(unit, batch)).map(|g| PyGuard { g: Some(g) }).map_err(PyRuntimeError::new_err)
    }
}

#[pyclass(name = "Guard")]
struct PyGuard {
    g: Option<Guard>,
}

#[pymethods]
impl PyGuard {
    fn release(&mut self) {
        self.g = None;
    }
    fn __enter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
        slf
    }
    #[pyo3(signature = (*_args))]
    fn __exit__(&mut self, _args: &Bound<'_, PyAny>) {
        self.g = None;
    }
}

#[pymodule]
fn predictive_offloading_core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyOffload>()?;
    m.add_class::<PyNotifier>()?;
    m.add_class::<PyGuard>()?;
    Ok(())
}
