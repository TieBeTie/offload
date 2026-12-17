//! Physical memory: the reserve is a fraction of total RAM left to the system, the headroom is what is available
//! above it. Existing allocations are already out of `available`, so they are not charged twice.

pub fn headroom(total: usize, available: usize, fraction: f64) -> usize {
    available.saturating_sub((total as f64 * fraction) as usize)
}

/// (total, available) physical RAM in bytes, from GlobalMemoryStatusEx.
#[cfg(windows)]
pub fn physical_ram() -> Option<(usize, usize)> {
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    let mut m: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
    m.dwLength = std::mem::size_of::<MEMORYSTATUSEX>() as u32;
    (unsafe { GlobalMemoryStatusEx(&mut m) } != 0).then_some((m.ullTotalPhys as usize, m.ullAvailPhys as usize))
}

/// (total, available) physical RAM in bytes, from /proc/meminfo.
#[cfg(not(windows))]
pub fn physical_ram() -> Option<(usize, usize)> {
    let text = std::fs::read_to_string("/proc/meminfo").ok()?;
    let kb = |key: &str| -> Option<usize> {
        text.lines().find(|l| l.starts_with(key))?.split_whitespace().nth(1)?.parse::<usize>().ok().map(|k| k * 1024)
    };
    Some((kb("MemTotal:")?, kb("MemAvailable:")?))
}
