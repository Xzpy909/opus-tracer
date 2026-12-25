//! Noise-shaping analysis: how much quantization noise to allow, and with
//! what spectrum.

use super::super::SignalType;
use super::channel::{ChannelEncoder, Control};
use super::dsp::*;
use super::MAX_SHAPE_ORDER;

/// Smoothed values carried between subframes.
#[derive(Clone, Default)]
pub struct ShapeState {
    pub last_gain_index: i32,
    harm: f32,
    tilt: f32,
}

const COEF_LIMIT: f32 = 3.999;

/// Largest magnitude and its position.
fn peak(a: &[f32]) -> (f32, usize) {
    let mut best = (-1.0, 0);
    for (i, a) in a.iter().enumerate() {
        if a.abs() > best.0 {
            best = (a.abs(), i);
        }
    }
    best
}

fn limiting_chirp(iter: usize, (max, at): (f32, usize)) -> f32 {
    0.99 - (0.8 + 0.1 * iter as f32) * (max - COEF_LIMIT) / (max * (at + 1) as f32)
}

/// Bandwidth-expands the filter until its coefficients can be represented.
fn limit(a: &mut [f32]) {
    for iter in 0..10 {
        let p = peak(a);
        if p.0 <= COEF_LIMIT {
            return;
        }
        bwexpand(a, limiting_chirp(iter, p));
    }
}

/// Gain that makes a warped filter with this response minimum-phase monic.
fn warped_gain(a: &[f32], lambda: f32) -> f32 {
    let lambda = -lambda;
    let gain = a.iter().rev().copied().reduce(|g, a| lambda * g + a);
    1.0 / (1.0 - lambda * gain.unwrap())
}

/// Converts warped coefficients to monic form, limiting their magnitude.
fn warped_to_monic(a: &mut [f32], lambda: f32) {
    let to_monic = |a: &mut [f32]| {
        for i in (1..a.len()).rev() {
            a[i - 1] -= lambda * a[i];
        }
        let gain = (1.0 - lambda * lambda) / (1.0 + lambda * a[0]);
        a.iter_mut().for_each(|a| *a *= gain);
        gain
    };
    let mut gain = to_monic(a);
    for iter in 0..10 {
        let p = peak(a);
        if p.0 <= COEF_LIMIT {
            return;
        }
        for i in 1..a.len() {
            a[i - 1] += lambda * a[i];
        }
        gain = 1.0 / gain;
        a.iter_mut().for_each(|a| *a *= gain);
        bwexpand(a, limiting_chirp(iter, p));
        gain = to_monic(a);
    }
}

impl ChannelEncoder {
    /// `residual` is the frame after the pitch analysis filter.
    pub fn analyze_shape(&mut self, ctrl: &mut Control, residual: &[f32]) {
        let nb = self.nb_subfr;
        let fs = self.fs_khz as f32;
        let speech = self.activity.speech_q8 as f32;
        let quality = self.activity.quality_q15;
        let voiced = self.indices.signal_type == SignalType::Voiced;

        let mut snr_db = self.snr_db_q7 as f32 * (1.0 / 128.0);
        ctrl.input_quality = 0.5 * (quality[0] + quality[1]) as f32 * (1.0 / 32768.0);
        ctrl.coding_quality = sigmoid(0.25 * (snr_db - 20.0));
        if !self.cbr {
            // Spend less on background noise.
            let b = 1.0 - speech * (1.0 / 256.0);
            snr_db -= 2.0 * ctrl.coding_quality * (0.5 + 0.5 * ctrl.input_quality) * b * b;
        }
        if voiced {
            snr_db += 2.0 * self.ltp_corr;
            self.indices.quant_offset = 0;
        } else {
            snr_db +=
                (-0.4 * self.snr_db_q7 as f32 * (1.0 / 128.0) + 6.0) * (1.0 - ctrl.input_quality);
            // Sparse signals get the smaller quantization offset.
            let len = 2 * self.fs_khz;
            let segments = 5 * nb / 2;
            let mut variation = 0f32;
            let mut prev = 0f32;
            for (k, seg) in residual.chunks_exact(len).take(segments).enumerate() {
                let nrg = len as f32 + energy(seg) as f32;
                let log = log2(nrg as f64);
                if k > 0 {
                    variation += (log - prev).abs();
                }
                prev = log;
            }
            self.indices.quant_offset = (variation <= 0.6 * (segments - 1) as f32) as usize;
        }

        let strength = 1e-3 * ctrl.pred_gain;
        let expansion = 0.94 / (1.0 + strength * strength);
        let warped = self.warping_q16 > 0;
        let warping = self.warping_q16 as f32 / 65536.0 + 0.01 * ctrl.coding_quality;
        let order = self.shape_order;
        let win = self.shape_window;
        let flat = 3 * self.fs_khz;
        let slope = (win - flat) / 2;
        for k in 0..nb {
            let x = &self.x_buf[self.ltp_mem - self.la_shape + k * self.subfr_length..][..win];
            let mut w = [0f32; super::MAX_SHAPE_WINDOW];
            let w = &mut w[..win];
            w.copy_from_slice(x);
            sine_window(&mut w[..slope], &x[..slope], true);
            sine_window(&mut w[slope + flat..], &x[slope + flat..], false);

            let mut ac = [0f32; MAX_SHAPE_ORDER + 1];
            let ac = &mut ac[..=order];
            if warped {
                warped_autocorr(ac, w, warping);
            } else {
                autocorr(ac, w);
            }
            ac[0] += ac[0] * 3e-5 + 1.0;
            let mut rc = [0f32; MAX_SHAPE_ORDER];
            let nrg = schur(&mut rc[..order], ac);
            let a = &mut ctrl.shape[k][..order];
            reflection_to_lpc(a, &rc[..order]);
            let mut gain = (nrg as f64).sqrt() as f32;
            if warped {
                gain *= warped_gain(a, warping);
            }
            bwexpand(a, expansion);
            if warped {
                warped_to_monic(a, warping);
            } else {
                limit(a);
            }
            ctrl.gains[k] = gain;
        }

        let mult = 2f64.powf((-0.16f32 * snr_db) as f64) as f32;
        let add = 2f64.powf((0.16f32 * 2.0) as f64) as f32;
        for g in &mut ctrl.gains[..nb] {
            *g *= mult;
            *g += add;
        }

        // Low-frequency shaping, tilt and harmonic shaping.
        let mut strength = 4.0 * (1.0 + 0.5 * (quality[0] as f32 * (1.0 / 32768.0) - 1.0));
        strength *= speech * (1.0 / 256.0);
        let (tilt, harm);
        if voiced {
            for k in 0..nb {
                let b = 0.2 / fs + 3.0 / ctrl.pitch[k] as f32;
                ctrl.lf_ma[k] = -1.0 + b;
                ctrl.lf_ar[k] = 1.0 - b - b * strength;
            }
            tilt = -0.25 - (1.0 - 0.25) * 0.35 * speech * (1.0 / 256.0);
            let h = 0.3 + 0.2 * (1.0 - (1.0 - ctrl.coding_quality) * ctrl.input_quality);
            harm = h * (self.ltp_corr as f64).sqrt() as f32;
        } else {
            let b = 1.3 / fs;
            ctrl.lf_ma = [-1.0 + b; 4];
            ctrl.lf_ar = [1.0 - b - b * strength * 0.6; 4];
            tilt = -0.25;
            harm = 0.0;
        }
        let s = &mut self.shape;
        for k in 0..nb {
            s.harm += 0.4 * (harm - s.harm);
            ctrl.harm[k] = s.harm;
            s.tilt += 0.4 * (tilt - s.tilt);
            ctrl.tilt[k] = s.tilt;
        }
    }
}
