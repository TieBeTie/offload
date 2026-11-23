//! Whether a resource was ready when its consumer asked for it (wan-dit-lab's consumer_ready.ready_at_request and
//! prefetch_wait): each request records how long the consumer waited, a wait over the tolerance is late.

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Lateness {
    pub tolerance_s: f64,
    pub requests: usize,
    pub late: usize,
    pub wait_s_total: f64,
    pub wait_s_max: f64,
}

impl Lateness {
    pub fn new(tolerance_s: f64) -> Self {
        Self { tolerance_s, ..Default::default() }
    }

    pub fn record(&mut self, wait_s: f64) {
        if !wait_s.is_finite() {
            return;
        }
        let w = wait_s.max(0.0);
        self.requests += 1;
        self.late += usize::from(w > self.tolerance_s);
        self.wait_s_total += w;
        self.wait_s_max = self.wait_s_max.max(w);
    }

    /// The share of requests the resource was ready for, 1 with no request.
    pub fn ready_share(&self) -> f64 {
        if self.requests == 0 {
            1.0
        } else {
            1.0 - self.late as f64 / self.requests as f64
        }
    }
}
