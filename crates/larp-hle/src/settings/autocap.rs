//! Automatic frame-rate cap: while `frame_rate` is left at its default (no
//! file value, no `LARP_FRAME_RATE`), move the cap between 30 and 60 by the
//! frames' own figures (`larp_gpu::pace`). It goes up when the 95th
//! percentile of worked time fits well inside a 60 FPS interval for 15 s,
//! and down when the 30-or-60 cap is missed for 10 s, so a PC that cannot
//! hold 60 runs at an even 30 instead of between the two. The pick is given
//! as an F10 choice would be (the title's interval and game-clock step
//! follow it) and is never written to `settings.ini`. 40 is left out: it
//! paces evenly only on 120 Hz and variable-refresh displays, which the
//! layer does not know. `LARP_FRAME_RATE_AUTO=0` turns this off.

use larp_gpu::pace::Window;

pub(crate) const FLOOR: u32 = 30;
pub(crate) const CEILING: u32 = 60;

/// Windows (5 s each) with room before going up, and missing before going down.
const UP_AFTER: u8 = 3;
const DOWN_AFTER: u8 = 2;
/// Windows after going down before going up again, doubled at each fall
/// up to `MAX_HOLD`: a card that can't hold 60 isn't retried every minute.
const UP_HOLD: u64 = 12;
const MAX_HOLD: u64 = 120;
/// Windows of fewer presents are menus and loads, not play.
const MIN_FRAMES: u32 = 60;

fn interval_us(fps: u32) -> u32 {
    1_000_000 / fps
}

#[derive(Debug, Default)]
pub(crate) struct AutoCap {
    seen: u64,
    up: u8,
    down: u8,
    up_from: u64,
    hold: u64,
}

impl AutoCap {
    pub(crate) const DEFAULT: AutoCap = AutoCap { seen: 0, up: 0, down: 0, up_from: 0, hold: 0 };

    /// The cap to give for `w` at the running `cap`, if it changes.
    pub(crate) fn decide(&mut self, cap: u32, w: Window) -> Option<u32> {
        if w.generation <= self.seen {
            return None;
        }
        self.seen = w.generation;
        if w.frames < MIN_FRAMES {
            return None;
        }
        // Missing: the 95th percentile frame 15% past the interval.
        let missed = u64::from(w.p95_interval_us) * 100 > u64::from(interval_us(cap)) * 115;
        self.down = if missed && cap > FLOOR { self.down + 1 } else { 0 };
        // Room: 95% of frames worked in 85% of the higher interval.
        let room = cap < CEILING && u64::from(w.p95_busy_us) * 100 < u64::from(interval_us(CEILING)) * 85;
        self.up = if room && w.generation >= self.up_from { self.up + 1 } else { 0 };
        if self.down >= DOWN_AFTER {
            let hold = if self.hold == 0 { UP_HOLD } else { (self.hold * 2).min(MAX_HOLD) };
            *self = AutoCap { seen: self.seen, up_from: self.seen + hold, hold, ..AutoCap::default() };
            return Some(FLOOR);
        }
        if self.up >= UP_AFTER {
            *self = AutoCap { seen: self.seen, up_from: self.up_from, hold: self.hold, ..AutoCap::default() };
            return Some(CEILING);
        }
        None
    }
}

pub(crate) fn enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        !matches!(
            std::env::var("LARP_FRAME_RATE_AUTO").ok().as_deref().map(str::trim),
            Some("0" | "off" | "false" | "no")
        )
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn w(generation: u64, p95_interval_ms: f64, p95_busy_ms: f64) -> Window {
        Window {
            generation,
            frames: 150,
            p95_interval_us: (p95_interval_ms * 1e3) as u32,
            p95_busy_us: (p95_busy_ms * 1e3) as u32,
        }
    }

    #[test]
    fn goes_up_after_three_windows_of_room_and_ignores_repeats() {
        let mut a = AutoCap::default();
        assert_eq!(a.decide(30, w(1, 33.4, 9.0)), None);
        assert_eq!(a.decide(30, w(1, 33.4, 9.0)), None, "same window twice");
        assert_eq!(a.decide(30, w(2, 33.4, 9.0)), None);
        assert_eq!(a.decide(30, w(3, 33.4, 9.0)), Some(60));
    }

    #[test]
    fn stays_at_30_when_frames_need_more_than_a_60_interval() {
        let mut a = AutoCap::default();
        for g in 1..20 {
            assert_eq!(a.decide(30, w(g, 33.4, 16.0)), None);
        }
    }

    #[test]
    fn goes_down_after_two_missed_windows_then_holds_before_going_up() {
        let mut a = AutoCap::default();
        assert_eq!(a.decide(60, w(1, 21.0, 20.0)), None);
        assert_eq!(a.decide(60, w(2, 21.0, 20.0)), Some(30));
        // Room again at once: held for UP_HOLD windows.
        for g in 3..2 + UP_HOLD {
            assert_eq!(a.decide(30, w(g, 33.4, 9.0)), None, "window {g}");
        }
        let start = 2 + UP_HOLD;
        assert_eq!(a.decide(30, w(start, 33.4, 9.0)), None);
        assert_eq!(a.decide(30, w(start + 1, 33.4, 9.0)), None);
        assert_eq!(a.decide(30, w(start + 2, 33.4, 9.0)), Some(60));
    }

    #[test]
    fn the_hold_doubles_after_each_fall_up_to_ten_minutes() {
        let mut a = AutoCap::default();
        let mut g = 0;
        let mut holds = Vec::new();
        for _ in 0..6 {
            // Fall from 60.
            g += 1;
            a.decide(60, w(g, 21.0, 20.0));
            g += 1;
            assert_eq!(a.decide(60, w(g, 21.0, 20.0)), Some(30));
            let fell = g;
            // Count windows of room until it goes up again.
            loop {
                g += 1;
                if a.decide(30, w(g, 33.4, 9.0)) == Some(60) {
                    break;
                }
            }
            holds.push(g - fell);
        }
        // Hold windows plus the three of room.
        assert_eq!(holds, [12 + 2, 24 + 2, 48 + 2, 96 + 2, 120 + 2, 120 + 2]);
    }

    #[test]
    fn a_single_slow_window_or_a_menu_changes_nothing() {
        let mut a = AutoCap::default();
        assert_eq!(a.decide(60, w(1, 25.0, 24.0)), None);
        assert_eq!(a.decide(60, w(2, 16.8, 12.0)), None);
        assert_eq!(a.decide(60, w(3, 25.0, 24.0)), None);
        let menu = Window { frames: 10, ..w(4, 90.0, 90.0) };
        assert_eq!(a.decide(60, menu), None);
        assert_eq!(a.decide(60, w(5, 25.0, 24.0)), Some(30));
    }

    #[test]
    fn never_below_the_floor_or_above_the_ceiling() {
        let mut a = AutoCap::default();
        for g in 1..10 {
            assert_eq!(a.decide(30, w(g, 60.0, 59.0)), None);
        }
        let mut a = AutoCap::default();
        for g in 1..10 {
            assert_eq!(a.decide(60, w(g, 16.7, 5.0)), None);
        }
    }
}
