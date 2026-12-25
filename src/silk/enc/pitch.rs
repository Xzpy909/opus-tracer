//! Pitch estimation: a coarse-to-fine lag search at 4 kHz, 8 kHz and the
//! internal rate.

use super::super::math::*;
use super::super::tables::*;
use super::super::MAX_SUBFR;
use super::dsp::{dot, energy, log2, round};
use super::tables::*;

const SUBFR_MS: usize = 5;
const LTP_MEM_MS: usize = 20;
const MIN_LAG_MS: usize = 2;
const MAX_LAG_MS: usize = 18;
const MAX_MS: usize = LTP_MEM_MS + MAX_SUBFR * SUBFR_MS;
/// Lags tested around the 8 kHz result in the last stage.
const STAGE3_LAGS: usize = 5;
const MAX_CONTOURS: usize = 34;

/// What to search, and how hard.
pub struct Search {
    pub fs_khz: usize,
    pub nb_subfr: usize,
    /// 0, 1 or 2.
    pub complexity: usize,
    /// Fraction of the best 4 kHz correlation that a candidate must reach.
    pub threshold_coarse: f32,
    /// Normalized correlation needed to call the frame voiced.
    pub threshold: f32,
}

/// A lag per subframe, with its quantization indices.
#[derive(Clone, Copy)]
pub struct Pitch {
    pub lags: [i32; MAX_SUBFR],
    pub lag_index: i32,
    pub contour: usize,
}

/// Correlation in single precision, which is what sets the last bits.
fn corr(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).fold(0f32, |s, (x, y)| s + x * y)
}

/// Halves the rate with a pair of first-order allpass sections.
fn decimate2(out: &mut [i16], x: &[i16]) {
    let mut s = [0i32; 2];
    for (o, x) in out.iter_mut().zip(x.chunks_exact(2)) {
        let even = (x[0] as i32) << 10;
        let y = even.wrapping_sub(s[0]);
        let v = smlawb(y, y, 39809 - 65536);
        let mut acc = s[0].wrapping_add(v);
        s[0] = even.wrapping_add(v);
        let odd = (x[1] as i32) << 10;
        let v = smulwb(odd.wrapping_sub(s[1]), 9872);
        acc = acc.wrapping_add(s[1]).wrapping_add(v);
        s[1] = odd.wrapping_add(v);
        *o = sat16(rshift_round(acc, 11));
    }
}

/// Reduces the rate by 3:2.
fn decimate3to2(out: &mut [i16], x: &[i16]) {
    let c = RESAMPLER_2_3_LQ.map(|c| c as i32);
    let mut iir = [0i32; 2];
    let mut buf = [0i32; 4 + 12 * MAX_MS];
    for (b, &x) in buf[4..].iter_mut().zip(x) {
        let v = iir[0].wrapping_add((x as i32) << 8);
        *b = v;
        let v = v.wrapping_shl(2);
        iir[0] = smlawb(iir[1], v, c[0]);
        iir[1] = smulwb(v, c[1]);
    }
    let fir = |x: &[i32], c: [i32; 4]| {
        let acc = x.iter().zip(c).fold(0, |a, (&x, c)| smlawb(a, x, c));
        sat16(rshift_round(acc, 6))
    };
    for (o, b) in out.chunks_exact_mut(2).zip(buf.windows(5).step_by(3)) {
        o[0] = fir(&b[..4], [c[2], c[3], c[5], c[4]]);
        o[1] = fir(&b[1..], [c[4], c[5], c[3], c[2]]);
    }
}

fn to_pcm(x: f32) -> i16 {
    sat16(round(x))
}

/// Partial insertion sort: brings the `k` largest values of `a` to the front
/// and records their original positions.
fn largest(a: &mut [f32], idx: &mut [usize]) {
    let k = idx.len();
    for (i, x) in idx.iter_mut().enumerate() {
        *x = i;
    }
    for i in 1..a.len() {
        let v = a[i];
        let mut j = i;
        if i >= k {
            if v <= a[k - 1] {
                continue;
            }
            j = k - 1;
        }
        while j > 0 && v > a[j - 1] {
            a[j] = a[j - 1];
            idx[j] = idx[j - 1];
            j -= 1;
        }
        a[j] = v;
        idx[j] = i;
    }
}

/// Finds the pitch of `x`, which holds 20 ms of history and the frame.
/// `ltp_corr` is the last frame's normalized correlation and receives the new
/// one. Returns `None` for unvoiced frames.
pub fn analyze(x: &[f32], s: &Search, prev_lag: i32, ltp_corr: &mut f32) -> Option<Pitch> {
    let found = search(x, s, prev_lag, *ltp_corr);
    *ltp_corr = found.map_or(0.0, |(_, corr)| corr);
    found.map(|(pitch, _)| pitch)
}

fn search(x: &[f32], s: &Search, prev_lag: i32, prev_corr: f32) -> Option<(Pitch, f32)> {
    let ms = LTP_MEM_MS + s.nb_subfr * SUBFR_MS;
    let x = &x[..ms * s.fs_khz];

    let mut pcm = [0i16; 16 * MAX_MS];
    for (o, &v) in pcm.iter_mut().zip(x) {
        *o = to_pcm(v);
    }
    let pcm = &pcm[..x.len()];
    let mut pcm8 = [0i16; 8 * MAX_MS];
    let pcm8 = &mut pcm8[..8 * ms];
    match s.fs_khz {
        16 => decimate2(pcm8, pcm),
        12 => decimate3to2(pcm8, pcm),
        _ => pcm8.copy_from_slice(pcm),
    }
    let mut pcm4 = [0i16; 4 * MAX_MS];
    let pcm4 = &mut pcm4[..4 * ms];
    decimate2(pcm4, pcm8);
    for i in (1..pcm4.len()).rev() {
        pcm4[i] = pcm4[i].saturating_add(pcm4[i - 1]);
    }
    let x4: [f32; 4 * MAX_MS] = core::array::from_fn(|i| *pcm4.get(i).unwrap_or(&0) as f32);
    let mut x8: [f32; 8 * MAX_MS] = core::array::from_fn(|i| *pcm8.get(i).unwrap_or(&0) as f32);
    if s.fs_khz == 8 {
        x8[..x.len()].copy_from_slice(x);
    }

    let candidates = coarse_candidates(&x4, s)?;
    let (lag, contour, score) = search_8khz(&x8, s, &candidates, prev_lag, prev_corr)?;
    let corr = score / s.nb_subfr as f32;
    let pitch = if s.fs_khz == 8 {
        let mut lags = [0; MAX_SUBFR];
        for (k, l) in lags[..s.nb_subfr].iter_mut().enumerate() {
            *l = (lag as i32 + contour_8khz(s, k)[contour] as i32).clamp(16, 144);
        }
        Pitch {
            lags,
            lag_index: lag as i32 - 16,
            contour,
        }
    } else {
        refine(x, s, lag)
    };
    Some((pitch, corr))
}

/// Candidate lags in samples at 4 kHz.
struct Candidates {
    lags: [usize; 8],
    len: usize,
}

fn coarse_candidates(x: &[f32], s: &Search) -> Option<Candidates> {
    const MIN: usize = MIN_LAG_MS * 4;
    const MAX: usize = MAX_LAG_MS * 4;
    const LEN: usize = 2 * SUBFR_MS * 4;
    let mut c = [0f32; MAX - MIN + 1];
    for k in 0..s.nb_subfr / 2 {
        let at = LTP_MEM_MS * 4 + k * LEN;
        let target = &x[at..at + LEN];
        let mut norm = energy(target) + energy(&x[at - MIN..][..LEN]);
        norm += (LEN as f32 * 4000.0) as f64;
        for (i, c) in c.iter_mut().enumerate() {
            let from = at - MIN - i;
            if i > 0 {
                let (add, drop) = (x[from] as f64, x[from + LEN] as f64);
                norm += add * add - drop * drop;
            }
            *c += (2.0 * corr(target, &x[from..from + LEN]) as f64 / norm) as f32;
        }
    }
    // Favour short lags.
    for (i, c) in c.iter_mut().enumerate() {
        *c -= *c * (i + MIN) as f32 / 4096.0;
    }

    let mut out = Candidates {
        lags: [0; 8],
        len: 4 + 2 * s.complexity,
    };
    largest(&mut c, &mut out.lags[..out.len]);
    if c[0] < 0.2 {
        return None;
    }
    let threshold = s.threshold_coarse * c[0];
    if let Some(n) = c[..out.len].iter().position(|&v| v <= threshold) {
        out.len = n;
    }
    for l in &mut out.lags {
        *l += MIN;
    }
    (out.len > 0).then_some(out)
}

/// Lag offsets of subframe `k` for each contour of the 8 kHz stage.
fn contour_8khz(s: &Search, k: usize) -> &'static [i8] {
    if s.nb_subfr != MAX_SUBFR {
        &CB_LAGS_10MS_NB[k]
    } else if s.fs_khz == 8 && s.complexity > 0 {
        &CB_LAGS_NB[k]
    } else {
        &CB_LAGS_NB[k][..3]
    }
}

/// Returns lag, contour and correlation summed over the subframes.
fn search_8khz(
    x: &[f32],
    s: &Search,
    candidates: &Candidates,
    prev_lag: i32,
    prev_corr: f32,
) -> Option<(usize, usize, f32)> {
    const MIN: usize = MIN_LAG_MS * 8;
    const MAX: usize = MAX_LAG_MS * 8 - 1;
    const LEN: usize = SUBFR_MS * 8;
    // Lags to test, and those plus the reach of the contours.
    let mut near = [false; MAX + 6];
    let mut reach = [false; MAX + 6];
    for &l in &candidates.lags[..candidates.len] {
        let l = 2 * l;
        near[l - 1..=l + 1].fill(true);
        reach[l - 2..=l + 3].fill(true);
    }

    let mut c = [[0f32; MAX + 6]; MAX_SUBFR];
    for (k, c) in c[..s.nb_subfr].iter_mut().enumerate() {
        let at = LTP_MEM_MS * 8 + k * LEN;
        let target = &x[at..at + LEN];
        let e0 = energy(target) + 1.0;
        for d in (MIN - 2..MAX + 2).filter(|&d| reach[d]) {
            let basis = &x[at - d..][..LEN];
            let cross = dot(basis, target);
            if cross > 0.0 {
                c[d] = (2.0 * cross / (energy(basis) + e0)) as f32;
            }
        }
    }

    let prev_log = match (prev_lag, s.fs_khz) {
        (..=0, _) => None,
        (l, 12) => Some(2 * l / 3),
        (l, 16) => Some(l >> 1),
        (l, _) => Some(l),
    }
    .map(|l| log2(l as f64));
    let nb = s.nb_subfr as f32;
    let mut best: Option<(usize, usize, f32)> = None;
    let mut best_biased = -1000f32;
    for d in (MIN..=MAX).filter(|&d| near[d]) {
        let (mut score, mut contour) = (-1000f32, 0);
        for j in 0..contour_8khz(s, 0).len() {
            let sum = (0..s.nb_subfr).fold(0f32, |sum, i| {
                sum + c[i][(d as i32 + contour_8khz(s, i)[j] as i32) as usize]
            });
            if sum > score {
                score = sum;
                contour = j;
            }
        }
        let lag_log = log2(d as f64);
        let mut biased = score - 0.2 * nb * lag_log;
        if let Some(prev) = prev_log {
            let mut delta = lag_log - prev;
            delta *= delta;
            biased -= 0.2 * nb * prev_corr * delta / (delta + 0.5);
        }
        if biased > best_biased && score > nb * s.threshold {
            best_biased = biased;
            best = Some((d, contour, score));
        }
    }
    best
}

/// Final search at the internal rate, around an 8 kHz lag.
fn refine(x: &[f32], s: &Search, lag8: usize) -> Pitch {
    let min = MIN_LAG_MS * s.fs_khz;
    let max = MAX_LAG_MS * s.fs_khz - 1;
    let lag = match s.fs_khz {
        12 => (lag8 * 3).div_ceil(2),
        _ => lag8 * 2,
    }
    .clamp(min, max);
    let start = (lag - 2).max(min);
    let end = (lag + 2).min(max);
    let len = SUBFR_MS * s.fs_khz;
    let contours = match (s.nb_subfr, s.complexity) {
        (MAX_SUBFR, 0) => 16,
        (MAX_SUBFR, 1) => 24,
        (MAX_SUBFR, _) => MAX_CONTOURS,
        _ => 12,
    };
    let offsets = |k: usize| -> &'static [i8] {
        if s.nb_subfr == MAX_SUBFR {
            &CB_LAGS[k]
        } else {
            &CB_LAGS_10MS[k]
        }
    };

    // Correlation and energy per subframe, indexed by offset from the range's
    // lowest lag.
    let mut cross = [[0f32; 22]; MAX_SUBFR];
    let mut nrg = [[0f32; 22]; MAX_SUBFR];
    let mut low = [0i32; MAX_SUBFR];
    for k in 0..s.nb_subfr {
        let [lo, hi] = if s.nb_subfr == MAX_SUBFR {
            LAG_RANGE_STAGE3[s.complexity][k]
        } else {
            LAG_RANGE_STAGE3_10MS[k]
        };
        low[k] = lo as i32;
        let at = LTP_MEM_MS * s.fs_khz + k * len;
        let target = &x[at..at + len];
        let first = (at as i32 - start as i32 - lo as i32) as usize;
        let mut e = energy(&x[first..first + len]) + 1e-3;
        for i in 0..=(hi - lo) as usize {
            let basis = &x[first - i..][..len];
            if i > 0 {
                let drop = x[first + len - i] as f64;
                e -= drop * drop;
                e += basis[0] as f64 * basis[0] as f64;
            }
            cross[k][i] = corr(target, basis);
            nrg[k][i] = e as f32;
        }
    }

    let at = LTP_MEM_MS * s.fs_khz;
    let e0 = energy(&x[at..at + s.nb_subfr * len]) + 1.0;
    let bias = 0.05 / lag as f32;
    let mut best = (-1000f32, lag, 0);
    for (i, d) in (start..=end).enumerate() {
        debug_assert!(i < STAGE3_LAGS);
        for j in 0..contours {
            let (mut c, mut e) = (0f64, e0);
            for k in 0..s.nb_subfr {
                let at = (offsets(k)[j] as i32 - low[k]) as usize + i;
                c += cross[k][at] as f64;
                e += nrg[k][at] as f64;
            }
            let score = if c > 0.0 {
                (2.0 * c / e) as f32 * (1.0 - bias * j as f32)
            } else {
                0.0
            };
            // The bound uses the 20 ms contours at either frame length.
            if score > best.0 && d as i32 + CB_LAGS[0][j] as i32 <= max as i32 {
                best = (score, d, j);
            }
        }
    }
    let (_, lag, contour) = best;
    let mut lags = [0; MAX_SUBFR];
    for (k, l) in lags[..s.nb_subfr].iter_mut().enumerate() {
        *l = (lag as i32 + offsets(k)[contour] as i32).clamp(min as i32, max as i32 + 1);
    }
    Pitch {
        lags,
        lag_index: (lag - min) as i32,
        contour,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finds_a_pulse_train() {
        for (fs_khz, period) in [(8, 60), (12, 90), (16, 120)] {
            let x: Vec<f32> = (0..40 * fs_khz)
                .map(|i| 8000.0 * (0.97f32).powi((i % period) as i32))
                .collect();
            let s = Search {
                fs_khz,
                nb_subfr: 4,
                complexity: 2,
                threshold_coarse: 0.7,
                threshold: 0.4,
            };
            let mut corr = 0.0;
            let p = analyze(&x, &s, 0, &mut corr).expect("voiced");
            assert!(corr > 0.8);
            for l in p.lags {
                assert!((l - period as i32).abs() <= 1, "{fs_khz}: {:?}", p.lags);
            }
        }
    }
}
