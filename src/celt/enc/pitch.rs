//! Open-loop pitch search for the prefilter.

use super::super::plc::lpc;
use super::dot;

/// The two offsets with the highest normalized correlation.
fn best_pitch(corr: &[f32], y: &[f32], len: usize) -> [usize; 2] {
    let mut num = [-1f32; 2];
    let mut den = [0f32; 2];
    let mut pitch = [0, 1];
    let mut energy = y[..len].iter().fold(1f32, |e, v| e + v * v);
    for (i, &c) in corr.iter().enumerate() {
        if c > 0.0 {
            // The scaling avoids overflow.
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
        energy += y[i + len] * y[i + len] - y[i] * y[i];
        energy = energy.max(1.0);
    }
    pitch
}

/// Mixes the channels, halves the rate and flattens the spectrum.
pub fn downsample(x: &[&[f32]], low: &mut [f32]) {
    for (c, x) in x.iter().enumerate() {
        let mut add = |i: usize, v: f32| {
            if c == 0 {
                low[i] = v;
            } else {
                low[i] += v;
            }
        };
        for i in 1..x.len() / 2 {
            add(
                i,
                0.25 * x[2 * i - 1] + 0.25 * x[2 * i + 1] + 0.5 * x[2 * i],
            );
        }
        add(0, 0.25 * x[1] + 0.5 * x[0]);
    }

    let mut ac = [0f32; 5];
    autocorr(low, &mut ac);
    ac[0] *= 1.0001;
    for (i, a) in ac.iter_mut().enumerate().skip(1) {
        *a -= *a * (0.008 * i as f32) * (0.008 * i as f32);
    }
    let mut a = [0f32; 4];
    lpc(&ac, &mut a);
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
    for v in low {
        let x = *v;
        *v = fir.iter().zip(&mem).fold(x, |s, (f, m)| s + f * m);
        mem.copy_within(..4, 1);
        mem[0] = x;
    }
}

/// Autocorrelation at the first `ac.len()` lags.
pub fn autocorr(x: &[f32], ac: &mut [f32]) {
    let lag = ac.len() - 1;
    let fast = x.len() - lag;
    for (k, a) in ac.iter_mut().enumerate() {
        let tail = (k + fast..x.len()).fold(0f32, |d, i| d + x[i] * x[i - k]);
        *a = dot(&x[..fast], &x[k..k + fast]) + tail;
    }
}

/// Finds the offset of `y`, below `max_pitch`, that best matches `x`. Offsets
/// and `len` are in samples at the full rate, twice that of the signals.
pub fn search(x: &[f32], y: &[f32], len: usize, max_pitch: usize) -> usize {
    let decimate = |s: &[f32], n: usize| s.iter().step_by(2).take(n).copied().collect::<Vec<_>>();
    let x4 = decimate(x, len / 4);
    let y4 = decimate(y, (len + max_pitch) / 4);
    let mut corr = vec![0f32; max_pitch / 2];
    for (i, c) in corr[..max_pitch / 4].iter_mut().enumerate() {
        *c = dot(&x4, &y4[i..i + len / 4]);
    }
    let best = best_pitch(&corr[..max_pitch / 4], &y4, len / 4);

    for (i, c) in corr.iter_mut().enumerate() {
        *c = if best.iter().any(|&b| i.abs_diff(2 * b) <= 2) {
            dot(&x[..len / 2], &y[i..i + len / 2]).max(-1.0)
        } else {
            0.0
        };
    }
    let p = best_pitch(&corr, y, len / 2)[0];
    let shift = if p > 0 && p < max_pitch / 2 - 1 {
        interpolate([corr[p - 1], corr[p], corr[p + 1]])
    } else {
        0
    };
    (2 * p as i32 - shift) as usize
}

/// Side of the peak `b` on which the true maximum lies.
fn interpolate([a, b, c]: [f32; 3]) -> i32 {
    if c - a > 0.7 * (b - a) {
        1
    } else if a - c > 0.7 * (b - c) {
        -1
    } else {
        0
    }
}

/// Replaces a period that is a multiple of the real one. `low` holds
/// `max_period` samples of history and `n` new ones, at half rate. Returns
/// the period and the prediction gain.
pub fn remove_doubling(
    low: &[f32],
    max_period: usize,
    min_period: usize,
    n: usize,
    period: usize,
    prev_period: usize,
    prev_gain: f32,
) -> (usize, f32) {
    const SECOND_CHECK: [usize; 16] = [0, 0, 3, 2, 3, 2, 5, 2, 3, 2, 3, 2, 5, 2, 3, 2];
    let gain = |xy: f32, xx: f32, yy: f32| xy / (1.0 + xx * yy).sqrt();
    let min0 = min_period;
    let (max, min, n) = (max_period / 2, min_period / 2, n / 2);
    let prev = prev_period / 2;
    let t0 = (period / 2).min(max - 1);
    let x = &low[max..max + n];
    let past = |t: usize| &low[max - t..max - t + n];

    let xx = dot(x, x);
    let xy = dot(x, past(t0));
    let mut energy = vec![xx; max + 1];
    let mut yy = xx;
    for (i, e) in energy.iter_mut().enumerate().skip(1) {
        yy = yy + low[max - i] * low[max - i] - low[max + n - i] * low[max + n - i];
        *e = yy.max(0.0);
    }

    let mut t = t0;
    let (mut best_xy, mut best_yy) = (xy, energy[t0]);
    let g0 = gain(xy, xx, energy[t0]);
    let mut g = g0;
    for k in 2..=15 {
        let t1 = (2 * t0 + k) / (2 * k);
        if t1 < min {
            break;
        }
        // Look for another peak at a multiple of the shorter period.
        let t1b = if k == 2 {
            if t1 + t0 > max {
                t0
            } else {
                t0 + t1
            }
        } else {
            (2 * SECOND_CHECK[k] * t0 + k) / (2 * k)
        };
        let xy = 0.5 * (dot(x, past(t1)) + dot(x, past(t1b)));
        let yy = 0.5 * (energy[t1] + energy[t1b]);
        let g1 = gain(xy, xx, yy);
        let cont = match t1.abs_diff(prev) {
            0 | 1 => prev_gain,
            2 if 5 * k * k < t0 => 0.5 * prev_gain,
            _ => 0.0,
        };
        // Very short periods need more evidence.
        let thresh = if t1 < 3 * min {
            (0.85 * g0 - cont).max(0.4)
        } else {
            (0.7 * g0 - cont).max(0.3)
        };
        if g1 > thresh {
            (best_xy, best_yy) = (xy, yy);
            t = t1;
            g = g1;
        }
    }
    let best_xy = best_xy.max(0.0);
    let pg = if best_yy <= best_xy {
        1.0
    } else {
        best_xy / (best_yy + 1.0)
    };
    let corr = [t - 1, t, t + 1].map(|t| dot(x, past(t)));
    let period = (2 * t as i32 + interpolate(corr)) as usize;
    (period.max(min0), pg.min(g))
}
