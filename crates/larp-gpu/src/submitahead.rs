//! Opt-in `LARP_SUBMIT_AHEAD=1`: offloads the title's queue submissions and
//! subsequent queue `Signal`/`Wait` calls onto a dedicated layer thread
//! (`larp-submit-ahead`), preserving strict call order while letting the
//! title's `ExecuteCommandLists` return as soon as host-side command lists are
//! detached.
//!
//! Ported from LarpCity PR #5706 (`LARP_SUBMIT_AHEAD`, GPL-3.0-or-later) and
//! adapted to VODKA's queue (`VecDeque<Held>`, `WAITING_LEN` mirror,
//! `Releaser::Queue` pass accounting).
//!
//! What runs where (with list calls written down, `crate::list::thin`, and
//! `LARP_SUBMIT_AHEAD_TRANSLATE` not `0`, [`translates`]): on the title's
//! thread only the closing of its lists (`crate::list::thin_close`: the
//! batch marked required, each list's recording taken); on
//! `larp-submit-ahead`, in line, the wait for their translation (the worker
//! translates what no thread has begun, as the title's thread did), then
//! all that follows below. The title's `ExecuteCommandLists` then costs it
//! no translation; its present still drains the line. Otherwise:
//! - On the title's thread, at `ExecuteCommandLists`: what touches the title's
//!   lists (`crate::list::detach`, `detach_parts` from the first list cut at a
//!   memory-value wait, and frame-generation's note of an upscaler dispatch).
//!   The title may reset its lists immediately once the call returns: the
//!   detached host sides (`crate::list::Detached`: its `HostList`, upload
//!   memory and draw state) are owned by the queued call, exactly as with a
//!   submission a waiting queue holds (`Held::Run`, "the title may reset the
//!   list meanwhile").
//! - On `larp-submit-ahead`, in the order of the title's calls across all
//!   queues: submission preparation and host `ExecuteCommandLists`
//!   (`crate::queue::Ahead::run`), plus any queue `Signal` or `Wait` made while
//!   queued calls are still pending.
//!
//! Drain points ([`drain`]) where the title thread waits until every call
//! queued so far has executed: `PresentX`, final queue `Release`, blocking
//! `SetEventOnCompletion` with no event handle, and a null-queue
//! `ExecuteCommandLists`. (Upstream also drains on queue `Suspend`; this tree
//! has no queue suspend method, so there is no such drain point here.)
//! Fences still signal when their flights land after the worker submits them,
//! so title fence waits remain ordered.
//!
//! Lease lifetimes are thread-independent: [`keep_small`](crate::host)'s
//! `(lease, list)` holds and `Deferred::copies_held` travel with the
//! detached lists and are kept until the flight the worker's `execute_late`
//! starts lands, whichever thread started it. `cardzones::frame()` runs on
//! the title's present after the present drain, so no detached list can race
//! it.
//!
//! Disabled automatically when `LARP_GPU_TIMING` is enabled (no late flights).
//! Logs a periodic summary line alongside the frame line ([`line`]).

use std::cell::Cell;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed, Ordering::SeqCst};
use std::sync::{Condvar, Mutex, OnceLock};
use std::time::Instant;

/// Maximum queued calls before the title thread waits for room (counted).
const MOST_QUEUED: usize = 64;

/// Whether an opt-in switch value enables the feature (`1`, `on`, `true`).
fn opted_value(v: &str) -> bool {
    let v = v.trim();
    v == "1" || v.eq_ignore_ascii_case("on") || v.eq_ignore_ascii_case("true")
}

/// Whether `LARP_SUBMIT_AHEAD=1` is active (opt-in, default off).
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        if !std::env::var("LARP_SUBMIT_AHEAD").is_ok_and(|v| opted_value(&v)) {
            return false;
        }
        if !crate::host::late() {
            tracing::warn!("submit ahead (LARP_SUBMIT_AHEAD): requires late submission, and LARP_GPU_TIMING is set; off");
            return false;
        }
        tracing::info!(
            "submit ahead (LARP_SUBMIT_AHEAD=1): title queue calls run in order on larp-submit-ahead; \
             ExecuteCommandLists returns once host lists are detached"
        );
        true
    })
}

/// Whether, with submit ahead on and list calls written down, the title's
/// `ExecuteCommandLists` also leaves the wait for its lists' translation to
/// `larp-submit-ahead` (`LARP_SUBMIT_AHEAD_TRANSLATE`, on unless `0`): the
/// call closes the lists and returns, and the worker translates what no
/// thread has begun, waits for the rest, then takes and sends them. Without
/// it the call waits for the translation, then hands the lists over.
pub(crate) fn translates() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = translate_flag(on(), crate::list::thin_on(), std::env::var("LARP_SUBMIT_AHEAD_TRANSLATE").ok().as_deref());
        if on {
            tracing::info!(
                "submit ahead: lists are translated to their ends on larp-submit-ahead \
                 (LARP_SUBMIT_AHEAD_TRANSLATE=0 waits on the title's thread)"
            );
        }
        on
    })
}

fn translate_flag(ahead: bool, thin: bool, asked: Option<&str>) -> bool {
    ahead && thin && !asked.is_some_and(|v| matches!(v.trim(), "0" | "off" | "false"))
}

/// A call queued for `larp-submit-ahead`.
enum Work {
    /// A detached title submission.
    Lists(crate::queue::Ahead),
    /// A title submission whose lists are closed and may still be being
    /// translated: queue, lists.
    Closed(usize, crate::list::ThinClosing),
    /// A queue `Signal` or `Wait`.
    Call(Box<dyn FnOnce() + Send>),
}

/// Pending calls in FIFO order, plus monotonic pushed/done counters.
struct Line {
    queue: VecDeque<(Work, Instant)>,
    pushed: u64,
    done: u64,
}

static LINE: Mutex<Line> = Mutex::new(Line { queue: VecDeque::new(), pushed: 0, done: 0 });
/// Signalled when work is pushed to [`LINE`].
static GIVEN: Condvar = Condvar::new();
/// Signalled when the worker completes work (wakes drains and full-queue waiters).
static RAN: Condvar = Condvar::new();
/// Lock-free mirror of [`Line::pushed`] and [`Line::done`] for [`busy`] (updated under [`LINE`]).
static PUSHED: AtomicU64 = AtomicU64::new(0);
static DONE: AtomicU64 = AtomicU64::new(0);

thread_local! {
    /// True on the `larp-submit-ahead` worker thread.
    static WORKER: Cell<bool> = const { Cell::new(false) };
}

fn lock() -> std::sync::MutexGuard<'static, Line> {
    LINE.lock().unwrap_or_else(|e| e.into_inner())
}

/// Whether any queued calls have not yet finished running. False when off.
pub(crate) fn busy() -> bool {
    on() && PUSHED.load(SeqCst) != DONE.load(SeqCst)
}

/// Reason the title thread drained the worker ([`drain`]).
#[derive(Clone, Copy)]
pub(crate) enum Drain {
    Present = 0,
    Fence = 1,
    Release = 2,
    Other = 3,
}

// Per-interval telemetry counters.
const CALLS: usize = 0;
const LISTS: usize = 1;
const OTHER: usize = 2;
const TAKE_US: usize = 3;
const RUN_US: usize = 4;
const DELAY_US: usize = 5;
const DELAY_MOST_US: usize = 6;
const QUEUED_MOST: usize = 7;
const FULL: usize = 8;
const FULL_US: usize = 9;
const RUNS: usize = 10;
/// Drains that waited, and their microseconds, by [`Drain`] (2 slots each).
const DRAINS: usize = 11;
/// Runs begun more than [`LATE_US`] after enqueue.
const LATE: usize = DRAINS + 8;
/// On the worker: microseconds translating or waiting for lists' translation.
const TRANSLATE_US: usize = LATE + 1;
const N: usize = TRANSLATE_US + 1;

/// Threshold (8 ms, half a 60 FPS frame) past which a queued run is counted late ([`LATE`]).
const LATE_US: u64 = 8_000;

static STATS: [AtomicU64; N] = [const { AtomicU64::new(0) }; N];

fn add(i: usize, n: u64) {
    STATS[i].fetch_add(n, Relaxed);
}

/// Spawns `larp-submit-ahead` once; returns false if spawning failed (calls run inline).
fn started() -> bool {
    static STARTED: OnceLock<bool> = OnceLock::new();
    *STARTED.get_or_init(|| match std::thread::Builder::new().name("larp-submit-ahead".into()).spawn(worker) {
        Ok(_) => true,
        Err(e) => {
            tracing::warn!(error = %e, "submit ahead (LARP_SUBMIT_AHEAD): failed to spawn worker thread; running inline");
            false
        }
    })
}

/// Enqueues `work` in FIFO order behind previously queued calls: its
/// place in the line (the count of calls pushed with it; 0: run here).
fn push(work: Work) -> u64 {
    if !started() {
        run(work);
        return 0;
    }
    let mut line = lock();
    if line.queue.len() >= MOST_QUEUED {
        let began = Instant::now();
        while line.queue.len() >= MOST_QUEUED {
            line = RAN.wait(line).unwrap_or_else(|e| e.into_inner());
        }
        add(FULL, 1);
        add(FULL_US, began.elapsed().as_micros() as u64);
    }
    line.queue.push_back((work, Instant::now()));
    line.pushed += 1;
    let at = line.pushed;
    PUSHED.store(line.pushed, SeqCst);
    STATS[QUEUED_MOST].fetch_max(line.queue.len() as u64, Relaxed);
    drop(line);
    GIVEN.notify_one();
    at
}

/// Waits until the call at place `at` in the line ([`push`]) has run.
fn wait_for(at: u64, why: Drain) {
    if at == 0 || WORKER.get() || DONE.load(SeqCst) >= at {
        return;
    }
    let began = Instant::now();
    let mut line = lock();
    while line.done < at {
        line = RAN.wait(line).unwrap_or_else(|e| e.into_inner());
    }
    drop(line);
    add(DRAINS + 2 * why as usize, 1);
    add(DRAINS + 2 * why as usize + 1, began.elapsed().as_micros() as u64);
}

/// Whether the title's present goes into the line too (`LARP_PRESENT_AHEAD=1`
/// with submit ahead on; never in a diagnostics build, whose present-time
/// captures read the frame as the title leaves it). The title's thread does
/// the present's bookkeeping and returns; the host's present runs on
/// `larp-submit-ahead` behind the frame's submissions. A present waits for
/// the one before it to have run, so the title is at most one frame ahead.
pub(crate) fn presents() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = present_flag(on(), cfg!(feature = "diagnostics"), std::env::var("LARP_PRESENT_AHEAD").ok().as_deref());
        if on {
            tracing::info!(
                "present ahead (LARP_PRESENT_AHEAD=1): the host's present runs on larp-submit-ahead, \
                 the title at most one frame ahead"
            );
        }
        on
    })
}

fn present_flag(ahead: bool, diagnostics: bool, asked: Option<&str>) -> bool {
    ahead && !diagnostics && asked.is_some_and(opted_value)
}

/// The place in the line of the last present pushed ([`push_present`]).
static LAST_PRESENT: AtomicU64 = AtomicU64::new(0);

/// Queues a present ([`presents`]) once the one before it has run.
pub(crate) fn push_present(present: impl FnOnce() + Send + 'static) {
    wait_for(LAST_PRESENT.load(SeqCst), Drain::Present);
    add(OTHER, 1);
    let at = push(Work::Call(Box::new(present)));
    LAST_PRESENT.store(at, SeqCst);
}

/// Enqueues a detached title submission (taken starting at `began`).
pub(crate) fn push_lists(ahead: crate::queue::Ahead, began: Instant) {
    add(CALLS, 1);
    add(LISTS, ahead.lists() as u64);
    let _ = push(Work::Lists(ahead));
    add(TAKE_US, began.elapsed().as_micros() as u64);
}

/// Enqueues a title submission whose lists are closed, for translation and
/// sending on the worker ([`translates`]).
pub(crate) fn push_closed(queue: crate::object::This, closing: crate::list::ThinClosing, lists: usize, began: Instant) {
    add(CALLS, 1);
    add(LISTS, lists as u64);
    let _ = push(Work::Closed(queue as usize, closing));
    add(TAKE_US, began.elapsed().as_micros() as u64);
}

/// Enqueues a queue `Signal` or `Wait` behind pending calls ([`busy`]).
pub(crate) fn push_call(call: impl FnOnce() + Send + 'static) {
    add(OTHER, 1);
    let _ = push(Work::Call(Box::new(call)));
}

/// Waits until every call enqueued before this point has run.
/// No-op on the worker thread itself or when the switch is off.
pub(crate) fn drain(why: Drain) {
    if !busy() || WORKER.get() {
        return;
    }
    wait_all(why);
}

fn wait_all(why: Drain) {
    let began = Instant::now();
    let mut line = lock();
    let target = line.pushed;
    if line.done >= target {
        return;
    }
    while line.done < target {
        line = RAN.wait(line).unwrap_or_else(|e| e.into_inner());
    }
    drop(line);
    add(DRAINS + 2 * why as usize, 1);
    add(DRAINS + 2 * why as usize + 1, began.elapsed().as_micros() as u64);
}

fn run(work: Work) {
    match work {
        Work::Lists(ahead) => ahead.run(),
        Work::Closed(queue, closing) => {
            let began = Instant::now();
            let (lists, kept) = closing.finish(false);
            add(TRANSLATE_US, began.elapsed().as_micros() as u64);
            crate::queue::submit_translated(queue as crate::object::This, &lists);
            // Their host sides are taken: the lists of ours may be used again.
            drop(kept);
        }
        Work::Call(call) => call(),
    }
}

/// Worker loop for `larp-submit-ahead`: executes queued calls in strict FIFO order.
fn worker() {
    WORKER.set(true);
    crate::host::frame_thread();
    // Match the title's submit thread priority so queued submissions are not delayed behind bulk workers.
    // SAFETY: GetCurrentThread returns a valid pseudo-handle for this thread.
    unsafe {
        use windows::Win32::System::Threading::*;
        let _ = SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_HIGHEST);
    }
    loop {
        let (work, at) = {
            let mut line = lock();
            while line.queue.is_empty() {
                line = GIVEN.wait(line).unwrap_or_else(|e| e.into_inner());
            }
            let Some((work, at)) = line.queue.pop_front() else { continue };
            (work, at)
        };
        let delay = at.elapsed().as_micros() as u64;
        add(RUNS, 1);
        add(DELAY_US, delay);
        STATS[DELAY_MOST_US].fetch_max(delay, Relaxed);
        if delay > LATE_US {
            add(LATE, 1);
        }
        let began = Instant::now();
        if std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| run(work))).is_err() {
            // Mirror the title-thread FFI boundary where unwinding is impossible.
            tracing::error!("submit ahead (LARP_SUBMIT_AHEAD): a queued title call panicked on larp-submit-ahead; aborting");
            std::process::abort();
        }
        add(RUN_US, began.elapsed().as_micros() as u64);
        {
            let mut line = lock();
            line.done += 1;
            DONE.store(line.done, SeqCst);
        }
        RAN.notify_all();
    }
}

/// Logs per-frame `LARP_SUBMIT_AHEAD` telemetry alongside the periodic frame line.
pub(crate) fn line(frames: f64) {
    if !on() || frames <= 0.0 {
        return;
    }
    let s: [u64; N] = std::array::from_fn(|i| STATS[i].swap(0, Relaxed));
    let per = |v: u64| v as f64 / frames;
    let ms = |us: u64| us as f64 / 1e3 / frames;
    let runs = s[RUNS].max(1);
    let drain = |d: Drain| (per(s[DRAINS + 2 * d as usize]), ms(s[DRAINS + 2 * d as usize + 1]));
    let (present, fence, release, other) =
        (drain(Drain::Present), drain(Drain::Fence), drain(Drain::Release), drain(Drain::Other));
    tracing::info!(
        "submit ahead (LARP_SUBMIT_AHEAD), a frame over {frames:.0} frames: {:.1} title submissions ({:.1} lists) \
         and {:.1} signals and waits behind them; on the title's threads {:.3} ms taking the lists, {:.3} ms waiting \
         at present ({:.1}), {:.3} at a fence ({:.1}), {:.3} at queue release ({:.1}), {:.3} elsewhere ({:.1}), \
         {:.3} for room in a full line ({:.1}); on larp-submit-ahead {:.3} ms running them ({:.3} of it translating \
         or waiting for translation), begun {:.3} ms after \
         enqueue on average and {:.3} at most, {} runs over 8 ms late; at most {} calls waiting",
        per(s[CALLS]),
        per(s[LISTS]),
        per(s[OTHER]),
        ms(s[TAKE_US]),
        present.1,
        present.0,
        fence.1,
        fence.0,
        release.1,
        release.0,
        other.1,
        other.0,
        ms(s[FULL_US]),
        per(s[FULL]),
        ms(s[RUN_US]),
        ms(s[TRANSLATE_US]),
        s[DELAY_US] as f64 / 1e3 / runs as f64,
        s[DELAY_MOST_US] as f64 / 1e3,
        s[LATE],
        s[QUEUED_MOST],
    );
}

#[cfg(test)]
mod tests {
    use super::{Drain, Work, opted_value, present_flag, push, push_present, translate_flag, wait_all};
    use std::sync::{Arc, Mutex};

    #[test]
    fn opt_in_parsing_accepts_expected_values() {
        assert!(opted_value("1"));
        assert!(opted_value(" 1 "));
        assert!(opted_value("on"));
        assert!(opted_value("ON"));
        assert!(opted_value("true"));
        assert!(!opted_value("0"));
        assert!(!opted_value("off"));
        assert!(!opted_value("false"));
        assert!(!opted_value(""));
        assert!(!opted_value("2"));
    }

    #[test]
    fn translation_moves_only_with_submit_ahead_and_written_down_lists() {
        assert!(translate_flag(true, true, None));
        assert!(translate_flag(true, true, Some("1")));
        assert!(!translate_flag(true, true, Some(" 0 ")));
        assert!(!translate_flag(true, true, Some("off")));
        assert!(!translate_flag(false, true, None));
        assert!(!translate_flag(true, false, None));
    }

    #[test]
    fn presents_go_ahead_only_when_asked_with_submit_ahead_and_never_in_diagnostics() {
        assert!(present_flag(true, false, Some("1")));
        assert!(!present_flag(true, false, None));
        assert!(!present_flag(true, false, Some("0")));
        assert!(!present_flag(false, false, Some("1")));
        assert!(!present_flag(true, true, Some("1")));
    }

    /// A present waits for the one before it: the title is at most one
    /// frame ahead of the host's presents.
    #[test]
    fn a_present_is_queued_only_once_the_one_before_it_has_run() {
        use std::sync::atomic::{AtomicBool, Ordering};
        let first_ran = Arc::new(AtomicBool::new(false));
        let ran = Arc::clone(&first_ran);
        push_present(move || {
            std::thread::sleep(std::time::Duration::from_millis(30));
            ran.store(true, Ordering::SeqCst);
        });
        let order = Arc::new(Mutex::new(Vec::new()));
        let seen = Arc::clone(&order);
        push_present(move || seen.lock().unwrap().push(2));
        assert!(first_ran.load(Ordering::SeqCst), "the second present waited for the first");
        wait_all(Drain::Other);
        assert_eq!(*order.lock().unwrap(), [2]);
    }

    /// A closed submission takes its place in the line like any call.
    #[test]
    fn a_closed_submission_runs_in_line_order() {
        let seen = Arc::new(Mutex::new(Vec::new()));
        let mark = |i: u32| {
            let seen = Arc::clone(&seen);
            Work::Call(Box::new(move || seen.lock().unwrap().push(i)))
        };
        push(mark(1));
        // No queue: the submission is translated (it has no lists) and
        // given to nothing.
        super::push_closed(std::ptr::null(), crate::list::thin_close(&[]), 0, std::time::Instant::now());
        push(mark(2));
        wait_all(Drain::Other);
        assert_eq!(*seen.lock().unwrap(), [1, 2]);
    }

    /// Calls run in strict FIFO order even past a full line, and `wait_all` waits for completion.
    #[test]
    fn calls_run_in_order_and_a_drain_waits_for_them() {
        let seen = Arc::new(Mutex::new(Vec::new()));
        for i in 0..200u32 {
            let seen = Arc::clone(&seen);
            push(Work::Call(Box::new(move || {
                if i % 50 == 0 {
                    std::thread::sleep(std::time::Duration::from_millis(2));
                }
                seen.lock().unwrap().push(i);
            })));
        }
        wait_all(Drain::Other);
        assert_eq!(*seen.lock().unwrap(), (0..200).collect::<Vec<_>>());
    }
}
