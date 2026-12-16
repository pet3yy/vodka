//! Frame-time figures for the automatic frame-rate cap (`larp-hle`
//! `settings::autocap`): for each logged window of presents, the 95th
//! percentile of the times between them and of the time each frame
//! worked, its interval less its waits for the title's frame events. Under
//! a cap the intervals only show the cap; the worked time shows the room.

use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// One window's figures; `generation` counts windows from 1.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Window {
    pub generation: u64,
    pub frames: u32,
    pub p95_interval_us: u32,
    pub p95_busy_us: u32,
}

static WAITED_US: AtomicU64 = AtomicU64::new(0);
static LATEST: Mutex<Window> = Mutex::new(Window { generation: 0, frames: 0, p95_interval_us: 0, p95_busy_us: 0 });

/// A frame-event wait slept `us` (`crate::frame::wait`).
pub(crate) fn waited(us: u64) {
    WAITED_US.fetch_add(us, Relaxed);
}

/// The waits since the last call, once per present.
pub(crate) fn take_waited() -> u32 {
    WAITED_US.swap(0, Relaxed).min(u64::from(u32::MAX)) as u32
}

/// The 95th percentile of `sorted`.
pub(crate) fn p95(sorted: &[u32]) -> u32 {
    if sorted.is_empty() { 0 } else { sorted[((sorted.len() - 1) as f64 * 0.95).round() as usize] }
}

/// Ends a window: `intervals` and `busy` sorted, one entry a present.
pub(crate) fn publish(intervals: &[u32], busy: &[u32]) {
    let mut latest = LATEST.lock().unwrap_or_else(|e| e.into_inner());
    *latest = Window {
        generation: latest.generation + 1,
        frames: intervals.len() as u32,
        p95_interval_us: p95(intervals),
        p95_busy_us: p95(busy),
    };
}

/// The last window, if one has ended.
pub fn latest() -> Option<Window> {
    let w = *LATEST.lock().unwrap_or_else(|e| e.into_inner());
    (w.generation != 0).then_some(w)
}

#[cfg(test)]
mod tests {
    #[test]
    fn p95_picks_the_rounded_rank() {
        assert_eq!(super::p95(&[]), 0);
        assert_eq!(super::p95(&[7]), 7);
        let v: Vec<u32> = (1..=100).collect();
        assert_eq!(super::p95(&v), 95);
    }
}
