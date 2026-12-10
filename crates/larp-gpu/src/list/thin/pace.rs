//! Spacing of the title's presents while threads of ours translate its lists.
//!
//! Why: with the deferral, a submission waits for its lists. On a CPU with few
//! cores the translators are sometimes preempted by the title's own busy
//! threads, so one frame's lists finish late and the next frame's finish right
//! behind them: two presents a few milliseconds apart, then a long gap. The mean
//! frame time is unchanged, but what is shown updates in uneven pairs.
//! Measured on #3863 (Ryzen 5 3600 + RTX 3080, CPU-bound): frame-to-frame
//! change 9–11 ms and shortest present gap 16–21 ms with the deferral, against
//! 2 ms and ~50 ms without it. Holding the second of a pair to 0.9 of the mean
//! interval brought them to 4 ms and ~35 ms at the same frame time, and on a
//! Ryzen 5 5500 + RX 6800 XT with the card as the limit it halved the
//! frame-to-frame median (8.6 to 4.5 ms) with the translators at HIGHEST.
//!
//! How: a present sooner than [`FRACTION`] of the running mean interval
//! ([`ALPHA`]) is held until then; a hold that would be [`MOST_HOLD`] or longer
//! is not made (that is a stall, not a pair). The fraction must stay below 1: a
//! hold lengthens the interval it ends, which the mean then takes in, so at 1 or
//! more the mean ratchets up (measured: 1.0 settled at ~101 ms, 10 fps). Below
//! 1 the hold takes from the long half of a pair what it gives the short one.
//! Gaps of a stall ([`STALL`] or longer) neither hold nor move the mean.
//!
//! Only while threads of ours translate (`LARP_DEFER_LISTS=1`, or `auto` when
//! it has chosen them): with the title's threads translating there are no
//! pairs to space and nothing is held, but the mean is kept so a switch back
//! starts from it.

use std::sync::Mutex;
use std::time::{Duration, Instant};

/// A present is held until this part of the mean interval has passed.
const FRACTION: f64 = 0.9;
/// Weight of the newest shown interval in the running mean.
const ALPHA: f64 = 0.1;
/// A hold this long or longer is not made.
const MOST_HOLD: Duration = Duration::from_millis(100);
/// An interval this long is a stall: it neither holds nor moves the mean.
const STALL: Duration = Duration::from_millis(250);

/// When the last present was let through, and the running mean interval (zero before there is one).
static STATE: Mutex<(Option<Instant>, f64)> = Mutex::new((None, 0.0));

/// How long to hold a present that comes `since` after the one before, with
/// `mean` the running mean interval (seconds both): zero if it is not too soon.
pub(super) fn hold(mean: f64, since: f64) -> f64 {
    if mean <= 0.0 || since >= STALL.as_secs_f64() {
        return 0.0;
    }
    let want = FRACTION * mean - since;
    if want <= 0.0 {
        return 0.0;
    }
    if want >= MOST_HOLD.as_secs_f64() { 0.0 } else { want }
}

/// The running mean after an interval of `shown` seconds was shown.
pub(super) fn next_mean(mean: f64, shown: f64) -> f64 {
    if shown >= STALL.as_secs_f64() {
        return mean;
    }
    if mean <= 0.0 { shown } else { mean + ALPHA * (shown - mean) }
}

/// Before the title's present (`crate::queue`): holds it if threads of ours
/// translate (`active`) and it comes too soon after the last; keeps the mean.
pub(super) fn before_present(active: bool) {
    let mut state = STATE.lock().unwrap_or_else(|e| e.into_inner());
    let (last, mean) = *state;
    if let Some(last) = last {
        if active {
            let wait = hold(mean, last.elapsed().as_secs_f64());
            if wait > 0.0 {
                std::thread::sleep(Duration::from_secs_f64(wait));
            }
        }
        state.1 = next_mean(mean, last.elapsed().as_secs_f64());
    }
    state.0 = Some(Instant::now());
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_second_of_a_pair_is_held_to_most_of_the_mean() {
        // A mean of 44 ms, a present 8 ms after the last: held to 39.6 ms after it.
        let wait = hold(0.044, 0.008);
        assert!((0.008 + wait - 0.0396).abs() < 1e-9, "{wait}");
    }

    #[test]
    fn presents_that_are_not_too_soon_are_not_held() {
        assert_eq!(hold(0.044, 0.040), 0.0);
        assert_eq!(hold(0.044, 0.080), 0.0);
        assert_eq!(hold(0.0, 0.001), 0.0, "no mean yet");
        assert_eq!(hold(0.044, 0.300), 0.0, "a stall");
    }

    #[test]
    fn a_hold_of_a_stall_is_not_made() {
        // At a 44 ms mean a present right behind the last is held 39.6 ms...
        assert!((hold(0.044, 0.0) - 0.0396).abs() < 1e-12);
        // ...but at a 200 ms mean the 180 ms it would take is a stall: none.
        assert_eq!(hold(0.200, 0.0), 0.0);
    }

    #[test]
    fn stalls_do_not_move_the_mean() {
        assert_eq!(next_mean(0.040, 0.300), 0.040);
        assert!((next_mean(0.040, 0.050) - 0.041).abs() < 1e-12);
        assert_eq!(next_mean(0.0, 0.033), 0.033, "the first interval seeds it");
    }

    #[test]
    fn the_mean_does_not_ratchet_up() {
        // Presents in pairs (8 ms, then 80 ms) where the next frame is already under way, so a
        // hold comes out of the gap after it (as measured: the same frame time with the pacer
        // as without). The mean has to settle at the pairs' own mean, not grow.
        let mut mean: f64 = 0.0;
        let mut pending: f64 = 0.0;
        for i in 0..20_000 {
            let natural: f64 = if i % 2 == 0 { 0.008 } else { 0.080 };
            let since = (natural - pending).max(0.0);
            let wait = hold(mean, since);
            let shown = since + wait;
            pending = wait;
            mean = next_mean(mean, shown);
        }
        assert!(mean < 0.050, "the mean ran away: {mean}");
        assert!(mean > 0.035, "{mean}");
    }

    #[test]
    fn even_presents_settle_without_holds() {
        let mut mean: f64 = 0.0;
        let mut held: f64 = 0.0;
        for _ in 0..1_000 {
            held += hold(mean, 0.040);
            mean = next_mean(mean, 0.040);
        }
        assert_eq!(held, 0.0);
        assert!((mean - 0.040).abs() < 1e-9);
    }
}
