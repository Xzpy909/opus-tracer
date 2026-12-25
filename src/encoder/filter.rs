//! Input filters: DC and rumble removal, fades of gain and stereo width.

use crate::celt::mdct::{window, OVERLAP};
use crate::silk::math::{lin2log, smulww};

/// Keeps the filters away from denormals.
const TINY: f32 = 1e-30;

/// Low-frequency cutoff of the high-pass filters.
pub const MIN_CUTOFF_HZ: i32 = 60;

/// Smoothed cutoff frequency to start with, on a log scale.
pub fn min_cutoff_q15() -> i32 {
    lin2log(MIN_CUTOFF_HZ) << 8
}

/// Second-order high-pass filter with its cutoff in Hz.
pub fn high_pass(
    x: &[f32],
    out: &mut [f32],
    mem: &mut [[f32; 2]; 2],
    channels: usize,
    khz: usize,
    cutoff: i32,
) {
    let fc_q19 = 2471 * cutoff / khz as i32;
    let r_q28 = (1 << 28) - 471 * fc_q19;
    let r_q22 = r_q28 >> 6;
    let q28 = |v: i32| v as f32 * (1.0 / (1 << 28) as f32);
    let b = [q28(r_q28), q28(-r_q28 << 1), q28(r_q28)];
    let a = [
        q28(smulww(r_q22, smulww(fc_q19, fc_q19) - (2 << 22))),
        q28(smulww(r_q22, r_q22)),
    ];
    for (c, s) in mem.iter_mut().enumerate().take(channels) {
        let x = x.iter().skip(c).step_by(channels);
        for (o, &x) in out.iter_mut().skip(c).step_by(channels).zip(x) {
            let y = s[0] + b[0] * x;
            s[0] = s[1] - y * a[0] + b[1] * x;
            s[1] = -y * a[1] + b[2] * x + TINY;
            *o = y;
        }
    }
}

/// First-order high-pass filter at 3 Hz.
pub fn dc_reject(x: &[f32], out: &mut [f32], mem: &mut [[f32; 2]; 2], channels: usize, khz: usize) {
    let coef = 6.3 * 3.0 / (khz * 1000) as f32;
    let coef2 = 1.0 - coef;
    for (c, s) in mem.iter_mut().enumerate().take(channels) {
        let x = x.iter().skip(c).step_by(channels);
        for (o, &x) in out.iter_mut().skip(c).step_by(channels).zip(x) {
            *o = x - s[0];
            s[0] = coef * x + TINY + coef2 * s[0];
        }
    }
}

/// Value of a fade from `from` to `to` at sample `i`.
fn fade(i: usize, from: f32, to: f32, khz: usize) -> f32 {
    let step = 48 / khz;
    if i * step >= OVERLAP {
        return to;
    }
    let w = window()[i * step];
    let w = w * w;
    w * to + (1.0 - w) * from
}

/// Scales the signal, going from one gain to another at the start.
pub fn gain_fade(x: &mut [f32], from: f32, to: f32, channels: usize, khz: usize) {
    for (i, x) in x.chunks_exact_mut(channels).enumerate() {
        let g = fade(i, from, to, khz);
        x.iter_mut().for_each(|x| *x *= g);
    }
}

/// Scales the difference between two channels likewise.
pub fn stereo_fade(x: &mut [f32], from: f32, to: f32, khz: usize) {
    let (from, to) = (1.0 - from, 1.0 - to);
    for (i, x) in x.chunks_exact_mut(2).enumerate() {
        let diff = fade(i, from, to, khz) * (0.5 * (x[0] - x[1]));
        x[0] -= diff;
        x[1] += diff;
    }
}

/// Tracks how much two channels differ.
#[derive(Clone, Default)]
pub struct StereoWidth {
    xx: f32,
    xy: f32,
    yy: f32,
    smoothed: f32,
    max: f32,
}

impl StereoWidth {
    /// Returns the width of the image, from 0 (mono) to 1.
    pub fn update(&mut self, pcm: &[f32], frame_rate: usize) -> f32 {
        let alpha = 1.0 - 25.0 / frame_rate.max(50) as f32;
        let (mut xx, mut xy, mut yy) = (0f32, 0f32, 0f32);
        for x in pcm.chunks_exact(8) {
            let sum = |a: usize, b: usize| {
                x[a] * x[b] + x[2 + a] * x[2 + b] + x[4 + a] * x[4 + b] + x[6 + a] * x[6 + b]
            };
            xx += sum(0, 0);
            xy += sum(0, 1);
            yy += sum(1, 1);
        }
        if !(xx < 1e9 && yy < 1e9) {
            (xx, xy, yy) = (0.0, 0.0, 0.0);
        }
        self.xx = (self.xx + alpha * (xx - self.xx)).max(0.0);
        self.xy = (self.xy + alpha * (xy - self.xy)).max(0.0);
        self.yy = (self.yy + alpha * (yy - self.yy)).max(0.0);
        if self.xx.max(self.yy) > 8e-4 {
            let (rx, ry) = (self.xx.sqrt(), self.yy.sqrt());
            let (qx, qy) = (rx.sqrt(), ry.sqrt());
            self.xy = self.xy.min(rx * ry);
            let corr = self.xy / (1e-15 + rx * ry);
            let level = (qx - qy).abs() / (1e-15 + qx + qy);
            let width = (1.0 - corr * corr).sqrt() * level;
            self.smoothed += (width - self.smoothed) / frame_rate as f32;
            self.max = (self.max - 0.02 / frame_rate as f32).max(self.smoothed);
        }
        (20.0 * self.max).min(1.0)
    }
}
