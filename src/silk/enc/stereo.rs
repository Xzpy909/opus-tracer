//! Mid/side conversion with prediction of the side signal, and the split of
//! the bitrate between the two.

use super::super::math::*;
use super::super::tables::*;
use super::super::MAX_FRAME_LENGTH;
use crate::range_encoder::RangeEncoder;

/// Quantization indices of the two predictors.
pub type PredIndices = [[u8; 3]; 2];

#[derive(Default, Clone)]
pub struct StereoEncoder {
    pred_prev_q13: [i32; 2],
    pub mid: [i16; 2],
    side: [i16; 2],
    amplitudes: [[i32; 2]; 2],
    pub smooth_width_q14: i32,
    width_prev_q14: i32,
    silent_side: usize,
    pub indices: [PredIndices; 3],
    pub mid_only: [bool; 3],
}

/// Conditions of the frame being converted.
pub struct StereoFrame {
    pub total_rate: i32,
    pub speech_q8: i32,
    /// Fold down to mono, ahead of a switch to one channel.
    pub to_mono: bool,
    pub fs_khz: usize,
    pub len: usize,
}

const WIDTH_1: i32 = 1 << 14;

/// Splits off a smoothed copy of `x`, which has one sample of margin.
fn low_high(x: &[i16], low: &mut [i16], high: &mut [i16]) {
    for ((w, l), h) in x.windows(3).zip(low).zip(high) {
        let s = rshift_round(w[0] as i32 + w[2] as i32 + 2 * w[1] as i32, 2);
        *l = s as i16;
        *h = (w[1] as i32 - s) as i16;
    }
}

/// Least-squares predictor of `y` from `x` in Q13, with the smoothed ratio of
/// residual to `x` amplitude in Q14.
fn find_predictor(x: &[i16], y: &[i16], amp: &mut [i32; 2], smooth_q16: i32) -> (i32, i32) {
    let (nrg_x, sx) = sum_sqr_shift(x);
    let (nrg_y, sy) = sum_sqr_shift(y);
    let scale = sx.max(sy);
    let scale = scale + (scale & 1);
    let nrg_y = nrg_y >> (scale - sy);
    let nrg_x = (nrg_x >> (scale - sx)).max(1);
    let corr = x.iter().zip(y).fold(0i32, |s, (&x, &y)| {
        s.wrapping_add((x as i32 * y as i32) >> scale)
    });
    let pred_q13 = div32_varq(corr, nrg_x, 13).clamp(-(1 << 14), 1 << 14);
    let pred2_q10 = smulwb(pred_q13, pred_q13);
    // Track faster when the prediction is strong.
    let smooth = smooth_q16.max(pred2_q10.abs());
    let half = scale >> 1;
    let track = |amp: &mut i32, nrg: i32| {
        let target = sqrt_approx(nrg) << half;
        *amp = smlawb(*amp, target.wrapping_sub(*amp), smooth);
    };
    track(&mut amp[0], nrg_x);
    let nrg_y = nrg_y.wrapping_sub(smulwb(corr, pred_q13) << 4);
    let nrg_y = nrg_y.wrapping_add(smulwb(nrg_x, pred2_q10) << 6);
    track(&mut amp[1], nrg_y);
    let ratio = div32_varq(amp[1], amp[0].max(1), 14).clamp(0, 32767);
    (pred_q13, ratio)
}

fn quantize_pred(pred_q13: &mut [i32; 2]) -> PredIndices {
    let mut ix = PredIndices::default();
    for (pred, ix) in pred_q13.iter_mut().zip(&mut ix) {
        let mut best = (i32::MAX, 0);
        'search: for i in 0..STEREO_PRED_QUANT_Q13.len() - 1 {
            let low = STEREO_PRED_QUANT_Q13[i];
            let step = smulwb(STEREO_PRED_QUANT_Q13[i + 1] - low, 6554);
            for j in 0..5 {
                let level = low + step * (2 * j + 1);
                let err = (*pred - level).abs();
                if err >= best.0 {
                    break 'search;
                }
                best = (err, level);
                *ix = [(i % 3) as u8, j as u8, (i / 3) as u8];
            }
        }
        *pred = best.1;
    }
    pred_q13[0] -= pred_q13[1];
    ix
}

pub fn write_pred(enc: &mut RangeEncoder, ix: &PredIndices) {
    enc.icdf(
        (5 * ix[0][2] + ix[1][2]) as usize,
        &STEREO_PRED_JOINT_ICDF,
        8,
    );
    for ix in ix {
        enc.icdf(ix[0] as usize, &UNIFORM3_ICDF, 8);
        enc.icdf(ix[1] as usize, &UNIFORM5_ICDF, 8);
    }
}

pub fn write_mid_only(enc: &mut RangeEncoder, mid_only: bool) {
    enc.icdf(mid_only as usize, &STEREO_MID_ONLY_ICDF, 8);
}

impl StereoEncoder {
    /// State for the first stereo frames after coding mono.
    pub fn restart(&mut self) {
        self.pred_prev_q13 = [0; 2];
        self.side = [0; 2];
        self.amplitudes = [[0, 1]; 2];
        self.width_prev_q14 = 0;
        self.smooth_width_q14 = WIDTH_1;
    }

    /// Converts left/right to mid/side in place and picks the predictors of
    /// frame `index`. The new samples start at index 2 of both buffers; the
    /// result, delayed by one sample, starts at index 1. Returns the bitrates
    /// of mid and side.
    pub fn mix(
        &mut self,
        index: usize,
        x1: &mut [i16],
        x2: &mut [i16],
        f: &StereoFrame,
    ) -> [i32; 2] {
        let n = f.len;
        let fs = f.fs_khz as i32;
        let mut side = [0i16; MAX_FRAME_LENGTH + 2];
        let side = &mut side[..n + 2];
        for ((l, &r), s) in x1.iter_mut().zip(&*x2).zip(&mut *side) {
            let (a, b) = (*l as i32, r as i32);
            *l = rshift_round(a + b, 1) as i16;
            *s = sat16(rshift_round(a - b, 1));
        }
        let mid = x1;
        mid[..2].copy_from_slice(&self.mid);
        side[..2].copy_from_slice(&self.side);
        self.mid.copy_from_slice(&mid[n..n + 2]);
        self.side.copy_from_slice(&side[n..n + 2]);

        let mut buf = [[0i16; MAX_FRAME_LENGTH]; 4];
        let [mid_lo, mid_hi, side_lo, side_hi] = buf.each_mut().map(|b| &mut b[..n]);
        low_high(&mid[..n + 2], mid_lo, mid_hi);
        low_high(side, side_lo, side_hi);

        let short = n == 10 * f.fs_khz;
        let smooth = smulwb(
            smulbb(f.speech_q8, f.speech_q8),
            if short { 328 } else { 655 }, // 0.01 per 20 ms
        );
        let [amp_lo, amp_hi] = &mut self.amplitudes;
        let (pred_lo, ratio_lo) = find_predictor(mid_lo, side_lo, amp_lo, smooth);
        let (pred_hi, ratio_hi) = find_predictor(mid_hi, side_hi, amp_hi, smooth);
        let mut pred = [pred_lo, pred_hi];
        // Share of the side signal that prediction leaves over.
        let frac_q16 = (ratio_hi + 3 * ratio_lo).min(1 << 16);

        let total = (f.total_rate - if short { 1200 } else { 600 }).max(1);
        let min_mid = 2000 + 600 * fs;
        let frac3_q16 = 3 * frac_q16;
        let mut rates = [div32_varq(total, (13 << 16) + frac3_q16, 19), 0];
        let mut width;
        if rates[0] < min_mid {
            rates[0] = min_mid;
            rates[1] = total - min_mid;
            let den = smulwb((1 << 16) + frac3_q16, min_mid);
            width = div32_varq((rates[1] << 1) - min_mid, den, 16).clamp(0, WIDTH_1);
        } else {
            rates[1] = total - rates[0];
            width = WIDTH_1;
        }
        self.smooth_width_q14 =
            smlawb(self.smooth_width_q14, width - self.smooth_width_q14, smooth) as i16 as i32;

        let smooth_width = self.smooth_width_q14;
        let scaled = |pred: [i32; 2]| pred.map(|p| smulbb(smooth_width, p) >> 14);
        let importance = smulwb(frac_q16, smooth_width);
        let mut mid_only = false;
        if f.to_mono {
            width = 0;
            pred = [0; 2];
            self.indices[index] = quantize_pred(&mut pred);
        } else if self.width_prev_q14 == 0 && (8 * total < 13 * min_mid || importance < 819) {
            // Below 0.05: stay mono.
            pred = scaled(pred);
            self.indices[index] = quantize_pred(&mut pred);
            width = 0;
            pred = [0; 2];
            rates = [total, 0];
            mid_only = true;
        } else if self.width_prev_q14 != 0 && (8 * total < 11 * min_mid || importance < 328) {
            // Below 0.02: fade to mono.
            pred = scaled(pred);
            self.indices[index] = quantize_pred(&mut pred);
            width = 0;
            pred = [0; 2];
        } else if smooth_width > 15565 {
            // Above 0.95: full width.
            self.indices[index] = quantize_pred(&mut pred);
            width = WIDTH_1;
        } else {
            pred = scaled(pred);
            self.indices[index] = quantize_pred(&mut pred);
            width = smooth_width;
        }

        // Keep coding the side until its fade-out has passed the look-ahead.
        if mid_only {
            self.silent_side += n - 8 * f.fs_khz;
            if self.silent_side < 5 * f.fs_khz {
                mid_only = false;
            } else {
                self.silent_side = 10000;
            }
        } else {
            self.silent_side = 0;
        }
        self.mid_only[index] = mid_only;
        if !mid_only && rates[1] < 1 {
            rates = [(total - 1).max(1), 1];
        }

        let ramp = 8 * f.fs_khz;
        let denom_q16 = (1 << 16) / ramp as i32;
        let prev = self.pred_prev_q13;
        let delta = [0, 1].map(|i| -rshift_round(smulbb(pred[i] - prev[i], denom_q16), 16));
        let delta_w = smulwb(width - self.width_prev_q14, denom_q16) << 10;
        let mut p = prev.map(|p| -p);
        let mut w = self.width_prev_q14 << 10;
        for i in 0..n {
            if i < ramp {
                p[0] += delta[0];
                p[1] += delta[1];
                w += delta_w;
            } else {
                p = pred.map(|p| -p);
                w = width << 10;
            }
            let m = mid[i + 1] as i32;
            let low = (mid[i] as i32 + mid[i + 2] as i32 + 2 * m) << 9;
            let s = smlawb(smulwb(w, side[i + 1] as i32), low, p[0]);
            let s = smlawb(s, m << 11, p[1]);
            x2[i + 1] = sat16(rshift_round(s, 8));
        }
        self.pred_prev_q13 = pred;
        self.width_prev_q14 = width;
        rates
    }
}
