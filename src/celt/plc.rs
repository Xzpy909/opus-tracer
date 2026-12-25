//! Pitch-based concealment of lost CELT frames.

use super::mdct::{window, OVERLAP};
use super::HISTORY;

pub const LPC_ORDER: usize = 24;
const MAX_PERIOD: usize = 1024;
const LAG_MIN: usize = 100;
const LAG_MAX: usize = 720;

fn dot(a: &[f32], b: &[f32]) -> f32 {
    // Independent partial sums let the compiler vectorize.
    let mut acc = [0f32; 8];
    let (ca, cb) = (a.chunks_exact(8), b.chunks_exact(8));
    let tail: f32 = ca
        .remainder()
        .iter()
        .zip(cb.remainder())
        .map(|(x, y)| x * y)
        .sum();
    for (x, y) in ca.zip(cb) {
        for i in 0..8 {
            acc[i] += x[i] * y[i];
        }
    }
    acc.iter().sum::<f32>() + tail
}

/// Autocorrelation at lags `0..N`, conditioned for `lpc`.
fn autocorr<const N: usize>(x: &[f32]) -> [f32; N] {
    let mut ac: [f32; N] = std::array::from_fn(|k| dot(&x[k..], &x[..x.len() - k]));
    ac[0] *= 1.0001;
    for (i, a) in ac.iter_mut().enumerate().skip(1) {
        *a -= *a * (0.008 * i as f32) * (0.008 * i as f32);
    }
    ac
}

/// Levinson-Durbin recursion.
pub fn lpc(ac: &[f32], out: &mut [f32]) {
    out.fill(0.0);
    let mut error = ac[0];
    if error <= 1e-10 {
        return;
    }
    for i in 0..out.len() {
        let rr = ac[i + 1] + (0..i).map(|j| out[j] * ac[i - j]).sum::<f32>();
        let r = -rr / error;
        out[i] = r;
        for j in 0..(i + 1) >> 1 {
            let (a, b) = (out[j], out[i - 1 - j]);
            out[j] = a + r * b;
            out[i - 1 - j] = b + r * a;
        }
        error -= r * r * error;
        if error <= 0.001 * ac[0] {
            break;
        }
    }
}

/// Finds the pitch period of the decoded history.
pub fn find_pitch(history: [Option<&[f32]>; 2]) -> usize {
    const LEN: usize = HISTORY / 2;
    let mut low = [0f32; LEN];
    for x in history.into_iter().flatten() {
        low[0] += 0.25 * x[1] + 0.5 * x[0];
        for (i, l) in low.iter_mut().enumerate().skip(1) {
            *l += 0.25 * x[2 * i - 1] + 0.25 * x[2 * i + 1] + 0.5 * x[2 * i];
        }
    }

    // Flatten the spectrum so that formants do not dominate the correlation.
    let mut a = [0f32; 4];
    lpc(&autocorr::<5>(&low), &mut a);
    let mut g = 1.0;
    for a in &mut a {
        g *= 0.9;
        *a *= g;
    }
    let fir = [
        a[0] + 0.8,
        a[1] + 0.8 * a[0],
        a[2] + 0.8 * a[1],
        a[3] + 0.8 * a[2],
        0.8 * a[3],
    ];
    let mut mem = [0f32; 5];
    for v in &mut low {
        let x = *v;
        *v += fir.iter().zip(&mem).map(|(f, m)| f * m).sum::<f32>();
        mem.copy_within(..4, 1);
        mem[0] = x;
    }
    LAG_MAX
        - search(
            &low[LAG_MAX / 2..],
            &low,
            HISTORY - LAG_MAX,
            LAG_MAX - LAG_MIN,
        )
}

/// Two-stage search for the offset of `y` that best matches `x`.
fn search(x: &[f32], y: &[f32], len: usize, max_pitch: usize) -> usize {
    const COARSE: usize = HISTORY / 4;
    let mut x4 = [0f32; COARSE];
    let mut y4 = [0f32; COARSE];
    let coarse_len = len >> 2;
    for (d, s) in x4[..coarse_len].iter_mut().zip(x.iter().step_by(2)) {
        *d = *s;
    }
    for (d, s) in y4.iter_mut().zip(y.iter().step_by(2)) {
        *d = *s;
    }
    let mut corr = [0f32; (LAG_MAX - LAG_MIN) / 2];
    let coarse_pitch = max_pitch >> 2;
    for (i, c) in corr[..coarse_pitch].iter_mut().enumerate() {
        *c = dot(&x4[..coarse_len], &y4[i..i + coarse_len]);
    }
    let best = best_pitch(&corr[..coarse_pitch], &y4, coarse_len);

    let fine_len = len >> 1;
    let fine_pitch = max_pitch >> 1;
    for (i, c) in corr[..fine_pitch].iter_mut().enumerate() {
        *c = if best.iter().any(|&b| i.abs_diff(2 * b) <= 2) {
            dot(&x[..fine_len], &y[i..i + fine_len]).max(-1.0)
        } else {
            0.0
        };
    }
    let p = best_pitch(&corr[..fine_pitch], y, fine_len)[0];
    if p == 0 || p >= fine_pitch - 1 {
        return 2 * p;
    }
    let (a, b, c) = (corr[p - 1], corr[p], corr[p + 1]);
    if c - a > 0.7 * (b - a) {
        2 * p - 1
    } else if a - c > 0.7 * (b - c) {
        2 * p + 1
    } else {
        2 * p
    }
}

/// The two offsets with the highest normalized correlation.
fn best_pitch(corr: &[f32], y: &[f32], len: usize) -> [usize; 2] {
    let mut num = [-1f32; 2];
    let mut den = [0f32; 2];
    let mut pitch = [0, 1];
    let mut energy = 1.0 + dot(&y[..len], &y[..len]);
    for (i, &c) in corr.iter().enumerate() {
        if c > 0.0 {
            let c = c * 1e-12;
            let n = c * c;
            if n * den[1] > num[1] * energy {
                if n * den[0] > num[0] * energy {
                    (num[1], den[1], pitch[1]) = (num[0], den[0], pitch[0]);
                    (num[0], den[0], pitch[0]) = (n, energy, i);
                } else {
                    (num[1], den[1], pitch[1]) = (n, energy, i);
                }
            }
        }
        energy = (energy + y[i + len] * y[i + len] - y[i] * y[i]).max(1.0);
    }
    pitch
}

/// Shifts `buf` by `n` samples and extends it by `n + OVERLAP` samples made
/// from the last pitch periods. `lpc_state` is computed on the first loss.
pub fn extrapolate(
    buf: &mut [f32],
    n: usize,
    pitch: usize,
    first_loss: bool,
    lpc_state: &mut [f32; LPC_ORDER],
) {
    let w = window();
    let mut hist = [0f32; MAX_PERIOD + LPC_ORDER];
    hist.copy_from_slice(&buf[HISTORY - MAX_PERIOD - LPC_ORDER..HISTORY]);
    if first_loss {
        let mut x = [0f32; MAX_PERIOD];
        x.copy_from_slice(&hist[LPC_ORDER..]);
        for (i, w) in w.iter().enumerate() {
            x[i] *= w;
            x[MAX_PERIOD - 1 - i] *= w;
        }
        lpc(&autocorr::<{ LPC_ORDER + 1 }>(&x), lpc_state);
    }

    // Excitation of the last two periods at most.
    let exc_len = (2 * pitch).min(MAX_PERIOD);
    let mut exc = [0f32; MAX_PERIOD];
    for (i, e) in exc.iter_mut().enumerate().skip(MAX_PERIOD - exc_len) {
        let past = &hist[i..i + LPC_ORDER];
        let pred: f32 = past.iter().rev().zip(&*lpc_state).map(|(x, a)| x * a).sum();
        *e = hist[i + LPC_ORDER] + pred;
    }

    // Follow the decay between those periods, but never let it grow.
    let half = exc_len / 2;
    let late = &exc[MAX_PERIOD - half..];
    let early = &exc[MAX_PERIOD - 2 * half..MAX_PERIOD - half];
    let e2 = 1.0 + dot(early, early);
    let e1 = (1.0 + dot(late, late)).min(e2);
    let decay = (e1 / e2).sqrt();

    buf.copy_within(n..HISTORY, 0);
    let at = HISTORY - n;
    let len = n + OVERLAP;
    let mut gain = if first_loss { decay } else { 0.8 * decay };
    let mut s1 = 0f32;
    let mut j = 0;
    for i in 0..len {
        if j >= pitch {
            j -= pitch;
            gain *= decay;
        }
        buf[at + i] = gain * exc[MAX_PERIOD - pitch + j];
        let orig = buf[at - pitch + j];
        s1 += orig * orig;
        j += 1;
    }

    // Synthesis filter, continuing from the real signal.
    let mut s2 = 0f32;
    for i in at..at + len {
        let past = &buf[i - LPC_ORDER..i];
        let pred: f32 = past.iter().rev().zip(&*lpc_state).map(|(x, a)| x * a).sum();
        buf[i] -= pred;
        s2 += buf[i] * buf[i];
    }

    // Guard against an unstable filter blowing up.
    let new = &mut buf[at..at + len];
    if s1.is_nan() || s2.is_nan() || s1 <= 0.2 * s2 {
        new.fill(0.0);
    } else if s1 < s2 {
        let ratio = ((s1 + 1.0) / (s2 + 1.0)).sqrt();
        for (i, v) in new.iter_mut().enumerate() {
            *v *= match w.get(i) {
                Some(w) => 1.0 - w * (1.0 - ratio),
                None => ratio,
            };
        }
    }
}
