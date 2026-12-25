//! Long-term prediction: filter estimation and quantization.

use super::super::channel::LTP_ORDER;
use super::super::math::*;
use super::super::tables::*;
use super::super::MAX_SUBFR;
use super::dsp::{dot, energy, round};
use super::tables::*;

/// Normal equations of the five-tap predictor for one subframe.
#[derive(Clone, Copy, Default)]
pub struct Normal {
    xx: [[f32; LTP_ORDER]; LTP_ORDER],
    xy: [f32; LTP_ORDER],
}

/// Correlates `res[at..at + n]` with itself `lag` samples earlier.
pub fn correlate(res: &[f32], at: usize, n: usize, lag: usize) -> Normal {
    const LAST: usize = LTP_ORDER - 1;
    let base = at - lag - LTP_ORDER / 2;
    let target = &res[at..at + n];
    let x = &res[base..base + n + LAST];
    let mut out = Normal::default();
    for d in 0..LTP_ORDER {
        // Diagonal `d`, updated recursively from its first element.
        let mut e = dot(&x[LAST..], &x[LAST - d..LAST - d + n]);
        out.xx[d][0] = e as f32;
        out.xx[0][d] = e as f32;
        for j in 1..LTP_ORDER - d {
            let add = x[LAST - j] * x[LAST - d - j];
            let drop = x[LAST + n - j] * x[LAST + n - d - j];
            e += (add - drop) as f64;
            out.xx[d + j][j] = e as f32;
            out.xx[j][d + j] = e as f32;
        }
        out.xy[d] = dot(&x[LAST - d..], target) as f32;
    }
    let e = energy(&res[at..at + n + LTP_ORDER]) as f32;
    let floor = 0.03 * 0.5 * (out.xx[0][0] + out.xx[LAST][LAST]) + 1.0;
    let scale = 1.0 / e.max(floor);
    for v in out.xx.as_flattened_mut().iter_mut().chain(&mut out.xy) {
        *v *= scale;
    }
    out
}

pub struct Quantized {
    pub periodicity: usize,
    pub index: [usize; MAX_SUBFR],
    pub taps_q14: [[i16; LTP_ORDER]; MAX_SUBFR],
    pub pred_gain_db: f32,
}

struct Vq {
    taps_q7: &'static [[i8; LTP_ORDER]],
    gain_q7: &'static [u8],
    bits_q5: &'static [u8],
}

static CODEBOOKS: [Vq; 3] = [
    Vq {
        taps_q7: &LTP_GAIN_VQ_0,
        gain_q7: &LTP_VQ_GAIN_Q7_0,
        bits_q5: &LTP_GAIN_BITS_Q5_0,
    },
    Vq {
        taps_q7: &LTP_GAIN_VQ_1,
        gain_q7: &LTP_VQ_GAIN_Q7_1,
        bits_q5: &LTP_GAIN_BITS_Q5_1,
    },
    Vq {
        taps_q7: &LTP_GAIN_VQ_2,
        gain_q7: &LTP_VQ_GAIN_Q7_2,
        bits_q5: &LTP_GAIN_BITS_Q5_2,
    },
];

fn add_pos_sat(a: i32, b: i32) -> i32 {
    (a as u32).wrapping_add(b as u32).min(i32::MAX as u32) as i32
}

struct Match {
    index: usize,
    residual_q15: i32,
    cost_q7: i32,
    gain_q7: i32,
}

impl Vq {
    /// Best entry by rate-distortion cost, penalizing gains above `max_gain`.
    fn search(
        &self,
        xx_q17: &[[i32; LTP_ORDER]; LTP_ORDER],
        xy_q17: &[i32; LTP_ORDER],
        subfr_len: i32,
        max_gain_q7: i32,
    ) -> Match {
        let mut best = Match {
            index: 0,
            residual_q15: i32::MAX,
            cost_q7: i32::MAX,
            gain_q7: 0,
        };
        let entries = self.taps_q7.iter().zip(self.gain_q7).zip(self.bits_q5);
        for (index, ((taps, &gain), &bits)) in entries.enumerate() {
            let gain = gain as i32;
            let mut res = 32801i32; // 1.001 in Q15
            for i in 0..LTP_ORDER {
                let mut acc = xy_q17[i].wrapping_shl(7).wrapping_neg();
                for j in i + 1..LTP_ORDER {
                    acc = acc.wrapping_add(xx_q17[i][j].wrapping_mul(taps[j] as i32));
                }
                acc = acc.wrapping_shl(1);
                acc = acc.wrapping_add(xx_q17[i][i].wrapping_mul(taps[i] as i32));
                res = smlawb(res, acc, taps[i] as i32);
            }
            if res < 0 {
                continue;
            }
            let res = res.wrapping_add((gain - max_gain_q7).max(0) << 11);
            let cost = smulbb(subfr_len, lin2log(res) - (15 << 7)) + ((bits as i32) << 2);
            if cost <= best.cost_q7 {
                best = Match {
                    index,
                    residual_q15: res,
                    cost_q7: cost,
                    gain_q7: gain,
                };
            }
        }
        best
    }
}

/// Quantizes the taps of all subframes. `sum_log_gain_q7` limits how much
/// energy the prediction may build up over time.
pub fn quantize(eqs: &[Normal], subfr_len: usize, sum_log_gain_q7: &mut i32) -> Quantized {
    const SAFETY_Q7: i32 = 51; // 0.4
    let q17 = |v: f32| round(v * 131072.0);
    let fixed: [_; MAX_SUBFR] = core::array::from_fn(|k| {
        let n = eqs.get(k).copied().unwrap_or_default();
        (n.xx.map(|r| r.map(q17)), n.xy.map(q17))
    });

    let mut best_cost = i32::MAX;
    let mut best_sum = 0;
    let mut best_residual = 0;
    let mut out = Quantized {
        periodicity: 0,
        index: [0; MAX_SUBFR],
        taps_q14: [[0; LTP_ORDER]; MAX_SUBFR],
        pred_gain_db: 0.0,
    };
    for (p, book) in CODEBOOKS.iter().enumerate() {
        let mut index = [0; MAX_SUBFR];
        let mut residual = 0i32;
        let mut cost = 0i32;
        let mut sum_log = *sum_log_gain_q7;
        for (ix, (xx, xy)) in index.iter_mut().zip(&fixed[..eqs.len()]) {
            let max_gain = log2lin((5333 - sum_log) + 896) - SAFETY_Q7;
            let m = book.search(xx, xy, subfr_len as i32, max_gain);
            *ix = m.index;
            residual = add_pos_sat(residual, m.residual_q15);
            cost = add_pos_sat(cost, m.cost_q7);
            sum_log = (sum_log + lin2log(SAFETY_Q7 + m.gain_q7) - 896).max(0);
        }
        if cost <= best_cost {
            best_cost = cost;
            best_sum = sum_log;
            out.periodicity = p;
            out.index = index;
        }
        // The gain reported is that of the last codebook tried.
        best_residual = residual;
    }

    for (taps, &ix) in out.taps_q14.iter_mut().zip(&out.index[..eqs.len()]) {
        *taps = CODEBOOKS[out.periodicity].taps_q7[ix].map(|t| (t as i16) << 7);
    }
    let mean = best_residual >> if eqs.len() == 2 { 1 } else { 2 };
    *sum_log_gain_q7 = best_sum;
    out.pred_gain_db = smulbb(-3, lin2log(mean) - (15 << 7)) as f32 * (1.0 / 128.0);
    out
}

/// Appends to `out` the residual of `x[at..at + n]` after prediction from
/// `lag` samples earlier, scaled by `gain`.
pub fn residual(
    out: &mut [f32],
    x: &[f32],
    at: usize,
    lag: usize,
    taps: &[f32; LTP_ORDER],
    gain: f32,
) {
    let past = x[at - lag - LTP_ORDER / 2..].windows(LTP_ORDER);
    for ((o, &x), w) in out.iter_mut().zip(&x[at..]).zip(past) {
        let r = (0..LTP_ORDER).fold(x, |r, j| r - taps[j] * w[LTP_ORDER - 1 - j]);
        *o = r * gain;
    }
}
