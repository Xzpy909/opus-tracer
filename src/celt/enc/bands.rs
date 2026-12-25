//! Band shape coding: splitting, stereo and the choice of split angles
//! (section 5.3.4). Mirrors the decoder's `bands`, whose helpers it uses.

use super::super::alloc::{bits_to_pulses, max_pulse_bits, pulses_to_bits, Allocation};
use super::super::bands::*;
use super::super::pvq::{renormalise, MAX_N};
use super::super::tables::*;
use super::super::{lcg_rand, Spread, BITRES, MAX_FRAME, NB_BANDS};
use super::pvq::code_shape;
use super::{dot, BandEnergies};
use crate::range_encoder::RangeEncoder;
use std::f32::consts::FRAC_1_SQRT_2;

/// How the angle between mid and side is rounded.
#[derive(Clone, Copy, PartialEq)]
enum Rounding {
    Nearest,
    Down,
    Up,
}

#[derive(Clone)]
struct Ctx<'a> {
    enc: RangeEncoder,
    band: usize,
    intensity: usize,
    spread: Spread,
    tf_change: i32,
    remaining: i32,
    energy: &'a BandEnergies,
    seed: u32,
    rounding: Rounding,
    no_inversion: bool,
    avoid_split_noise: bool,
    /// Whether to work out what the decoder will see.
    resynth: bool,
}

/// How a band's budget and energy divide between its two halves.
struct Split {
    inverted: bool,
    mid: f32,
    side: f32,
    delta: i32,
    theta: i32,
    cost: i32,
}

fn atan2(y: f32, x: f32) -> f32 {
    const A: f32 = 0.431_579_74;
    const B: f32 = 0.678_484_03;
    const C: f32 = 0.085_955_42;
    const E: f32 = std::f32::consts::PI / 2.0;
    let (x2, y2) = (x * x, y * y);
    if x2 + y2 < 1e-18 {
        return 0.0;
    }
    // Both arguments are positive here.
    if x2 < y2 {
        let den = (y2 + B * x2) * (y2 + C * x2);
        -x * y * (y2 + A * x2) / den + E
    } else {
        let den = (x2 + B * y2) * (x2 + C * y2);
        x * y * (x2 + A * y2) / den + E - E
    }
}

/// Angle between two halves of a band, or between mid and side, in units of
/// a quarter turn / 16384.
fn angle(x: &[f32], y: &[f32], stereo: bool) -> i32 {
    let (mut mid, mut side) = (1e-15f32, 1e-15f32);
    if stereo {
        for (&x, &y) in x.iter().zip(y) {
            let (m, s) = (x + y, x - y);
            mid += m * m;
            side += s * s;
        }
    } else {
        mid += dot(x, x);
        side += dot(y, y);
    }
    (0.5 + 16384.0 * 0.63662 * atan2(side.sqrt(), mid.sqrt())).floor() as i32
}

/// Turns left and right into the mono signal that keeps the most energy.
fn mix_intensity(x: &mut [f32], y: &[f32], left: f32, right: f32) {
    let norm = 1e-15 + (1e-15 + left * left + right * right).sqrt();
    let (a1, a2) = (left / norm, right / norm);
    for (x, &y) in x.iter_mut().zip(y) {
        *x = a1 * *x + a2 * y;
    }
}

fn mix_mid_side(x: &mut [f32], y: &mut [f32]) {
    for (x, y) in x.iter_mut().zip(y) {
        let (l, r) = (FRAC_1_SQRT_2 * *x, FRAC_1_SQRT_2 * *y);
        *x = l + r;
        *y = r - l;
    }
}

impl Ctx<'_> {
    #[allow(clippy::too_many_arguments)]
    fn code_split(
        &mut self,
        x: &mut [f32],
        y: &mut [f32],
        budget: &mut i32,
        blocks: usize,
        blocks0: usize,
        lm: i32,
        stereo: bool,
        fill: &mut u32,
    ) -> Split {
        let n = x.len() as i32;
        let pulse_cap = LOG_N[self.band] + lm * (1 << BITRES);
        let offset = (pulse_cap >> 1) - if stereo && n == 2 { 16 } else { 4 };
        let qn = if stereo && self.band >= self.intensity {
            1
        } else {
            theta_steps(n, *budget, offset, pulse_cap, stereo)
        };
        let raw = angle(x, y, stereo);
        let delta_of = |theta: i32| {
            let (mid, side) = (bitexact_cos(theta), bitexact_cos(16384 - theta));
            frac_mul16((n - 1) << 7, bitexact_log2tan(side, mid))
        };

        let (left, right) = (self.energy[0][self.band], self.energy[1][self.band]);
        let before = self.enc.tell_frac();
        let mut theta = 0;
        let mut inverted = false;
        if qn != 1 {
            let mut q = if !stereo || self.rounding == Rounding::Nearest {
                (raw * qn + 8192) >> 14
            } else {
                // Leave out the end points unless the angle is very close.
                let bias = if raw > 8192 { 32767 / qn } else { -32767 / qn };
                let down = ((raw * qn + bias) >> 14).clamp(0, qn - 1);
                down + (self.rounding == Rounding::Up) as i32
            };
            if !stereo && self.avoid_split_noise && q > 0 && q < qn {
                // If one half would get no bits, give it no energy either,
                // rather than filling it with noise around a transient.
                let delta = delta_of(q * 16384 / qn);
                if delta > *budget {
                    q = qn;
                } else if delta < -*budget {
                    q = 0;
                }
            }
            if stereo && n > 2 {
                // Step PDF favouring the first half.
                let x0 = qn / 2;
                let ft = 3 * (x0 + 1) + x0;
                let (fl, fh) = if q <= x0 {
                    (3 * q, 3 * (q + 1))
                } else {
                    ((q - 1 - x0) + (x0 + 1) * 3, (q - x0) + (x0 + 1) * 3)
                };
                self.enc.encode(fl as u32, fh as u32, ft as u32);
            } else if blocks0 > 1 || stereo {
                self.enc.uint(q as u32, qn as u32 + 1);
            } else {
                // Triangular PDF.
                let half = qn >> 1;
                let ft = (half + 1) * (half + 1);
                let (fs, fl) = if q <= half {
                    (q + 1, (q * (q + 1)) >> 1)
                } else {
                    let fs = qn + 1 - q;
                    (fs, ft - ((fs * (qn + 2 - q)) >> 1))
                };
                self.enc.encode(fl as u32, (fl + fs) as u32, ft as u32);
            }
            theta = q * 16384 / qn;
            if stereo {
                if theta == 0 {
                    mix_intensity(x, y, left, right);
                } else {
                    mix_mid_side(x, y);
                }
            }
        } else if stereo {
            inverted = raw > 8192 && !self.no_inversion;
            if inverted {
                y.iter_mut().for_each(|v| *v = -*v);
            }
            mix_intensity(x, y, left, right);
            if *budget > 2 << BITRES && self.remaining > 2 << BITRES {
                self.enc.bit_logp(inverted, 2);
            } else {
                inverted = false;
            }
        }
        let cost = self.enc.tell_frac() - before;
        *budget -= cost;

        let low_mask = (1u32 << blocks) - 1;
        let (mid, side, delta) = match theta {
            0 => {
                *fill &= low_mask;
                (32767, 0, -16384)
            }
            16384 => {
                *fill &= low_mask << blocks;
                (0, 32767, 16384)
            }
            _ => (
                bitexact_cos(theta),
                bitexact_cos(16384 - theta),
                delta_of(theta),
            ),
        };
        Split {
            inverted,
            mid: mid as f32 / 32768.0,
            side: side as f32 / 32768.0,
            delta,
            theta,
            cost,
        }
    }

    /// Single-coefficient band: only a sign is coded.
    fn code_sign(&mut self, x: &mut [f32]) {
        let mut negative = false;
        if self.remaining >= 1 << BITRES {
            negative = x[0] < 0.0;
            self.enc.bits(negative as u32, 1);
            self.remaining -= 1 << BITRES;
        }
        if self.resynth {
            x[0] = if negative { -1.0 } else { 1.0 };
        }
    }

    /// Codes a mono partition, halving it while the budget is too large for
    /// one codeword.
    #[allow(clippy::too_many_arguments)]
    fn partition(
        &mut self,
        x: &mut [f32],
        mut budget: i32,
        mut blocks: usize,
        lowband: Option<&[f32]>,
        mut lm: i32,
        gain: f32,
        mut fill: u32,
    ) -> u32 {
        let n = x.len();
        if lm != -1 && n > 2 && budget > max_pulse_bits(self.band, lm) + 12 {
            let half = n / 2;
            let blocks0 = blocks;
            let (lo, hi) = x.split_at_mut(half);
            lm -= 1;
            if blocks == 1 {
                fill = (fill & 1) | (fill << 1);
            }
            blocks = (blocks + 1) >> 1;
            let split = self.code_split(lo, hi, &mut budget, blocks, blocks0, lm, false, &mut fill);
            let mut delta = split.delta;
            // Give more bits to the block that precedes a transient.
            if blocks0 > 1 && split.theta & 0x3fff != 0 {
                if split.theta > 8192 {
                    delta -= delta >> (4 - lm);
                } else {
                    delta = (delta + ((half as i32) << BITRES >> (5 - lm))).min(0);
                }
            }
            let (mut mid_bits, mut side_bits) = split_budget(budget, delta);
            self.remaining -= split.cost;
            let (low1, low2) = match lowband {
                Some(l) => (Some(&l[..half]), Some(&l[half..])),
                None => (None, None),
            };
            let before = self.remaining;
            let (g1, g2) = (gain * split.mid, gain * split.side);
            let up = blocks0 >> 1;
            let slack = 3 << BITRES;
            if mid_bits >= side_bits {
                let cm = self.partition(lo, mid_bits, blocks, low1, lm, g1, fill);
                let unused = mid_bits - (before - self.remaining);
                if unused > slack && split.theta != 0 {
                    side_bits += unused - slack;
                }
                return cm
                    | self.partition(hi, side_bits, blocks, low2, lm, g2, fill >> blocks) << up;
            }
            let cm = self.partition(hi, side_bits, blocks, low2, lm, g2, fill >> blocks) << up;
            let unused = side_bits - (before - self.remaining);
            if unused > slack && split.theta != 16384 {
                mid_bits += unused - slack;
            }
            return cm | self.partition(lo, mid_bits, blocks, low1, lm, g1, fill);
        }

        let mut q = bits_to_pulses(self.band, lm, budget);
        let mut cost = pulses_to_bits(self.band, lm, q);
        self.remaining -= cost;
        while self.remaining < 0 && q > 0 {
            self.remaining += cost;
            q -= 1;
            cost = pulses_to_bits(self.band, lm, q);
            self.remaining -= cost;
        }
        if q != 0 {
            let k = if q < 8 {
                q
            } else {
                (8 + (q & 7)) << ((q >> 3) - 1)
            };
            return code_shape(&mut self.enc, x, k, self.spread, blocks, gain, self.resynth);
        }
        if !self.resynth {
            return 0;
        }
        fold(x, blocks, lowband, gain, fill, &mut self.seed)
    }

    /// Codes one mono band, applying the time-frequency change around the
    /// partition coder. `lowband` is used as scratch space.
    #[allow(clippy::too_many_arguments)]
    fn band(
        &mut self,
        x: &mut [f32],
        budget: i32,
        blocks: usize,
        mut lowband: Option<&mut [f32]>,
        lm: i32,
        lowband_out: Option<&mut [f32]>,
        gain: f32,
        mut fill: u32,
    ) -> u32 {
        let n = x.len();
        if n == 1 {
            self.code_sign(x);
            if let Some(out) = lowband_out {
                out[0] = x[0];
            }
            return 1;
        }

        let long_blocks = blocks == 1;
        let recombine = self.tf_change.max(0) as usize;
        for k in 0..recombine {
            haar(x, 1 << k);
            if let Some(low) = lowband.as_deref_mut() {
                haar(low, 1 << k);
            }
            fill = INTERLEAVE[(fill & 15) as usize] | INTERLEAVE[(fill >> 4) as usize] << 2;
        }
        let mut b = blocks >> recombine;
        let mut n_b = (n / blocks) << recombine;
        let mut divisions = 0;
        while n_b & 1 == 0 && divisions < -self.tf_change {
            haar(x, b);
            if let Some(low) = lowband.as_deref_mut() {
                haar(low, b);
            }
            fill |= fill << b;
            b <<= 1;
            n_b >>= 1;
            divisions += 1;
        }
        let stride = b << recombine;
        if b > 1 {
            deinterleave(x, stride, long_blocks);
            if let Some(low) = lowband.as_deref_mut() {
                deinterleave(low, stride, long_blocks);
            }
        }

        let mut cm = self.partition(x, budget, b, lowband.as_deref(), lm, gain, fill);
        if !self.resynth {
            return cm;
        }

        if b > 1 {
            interleave(x, stride, long_blocks);
        }
        for _ in 0..divisions {
            b >>= 1;
            cm |= cm >> b;
            haar(x, b);
        }
        for k in 0..recombine {
            cm = DEINTERLEAVE[(cm & 15) as usize];
            haar(x, 1 << k);
        }
        b <<= recombine;
        if let Some(out) = lowband_out {
            let scale = (n as f32).sqrt();
            for (o, &v) in out.iter_mut().zip(&*x) {
                *o = scale * v;
            }
        }
        cm & ((1 << b) - 1)
    }

    /// Codes a stereo band jointly.
    #[allow(clippy::too_many_arguments)]
    fn band_stereo(
        &mut self,
        x: &mut [f32],
        y: &mut [f32],
        mut budget: i32,
        blocks: usize,
        lowband: Option<&mut [f32]>,
        lm: i32,
        lowband_out: Option<&mut [f32]>,
        mut fill: u32,
    ) -> u32 {
        let n = x.len();
        if n == 1 {
            self.code_sign(x);
            self.code_sign(y);
            if let Some(out) = lowband_out {
                out[0] = x[0];
            }
            return 1;
        }
        let orig_fill = fill;
        let split = self.code_split(x, y, &mut budget, blocks, blocks, lm, true, &mut fill);
        let cm;
        if n == 2 {
            // The side is orthogonal to the mid, so only its sign is coded.
            let sign_bits = if split.theta != 0 && split.theta != 16384 {
                1 << BITRES
            } else {
                0
            };
            self.remaining -= split.cost + sign_bits;
            let (main, other) = if split.theta > 8192 {
                (&mut *y, &mut *x)
            } else {
                (&mut *x, &mut *y)
            };
            let mut sign = 1.0;
            if sign_bits != 0 {
                let negative = main[0] * other[1] - main[1] * other[0] < 0.0;
                self.enc.bits(negative as u32, 1);
                if negative {
                    sign = -1.0;
                }
            }
            let bits = budget - sign_bits;
            cm = self.band(main, bits, blocks, lowband, lm, lowband_out, 1.0, orig_fill);
            if !self.resynth {
                return cm;
            }
            other[0] = -sign * main[1];
            other[1] = sign * main[0];
            for (x, y) in x.iter_mut().zip(y.iter_mut()) {
                let (m, s) = (split.mid * *x, split.side * *y);
                *x = m - s;
                *y = m + s;
            }
        } else {
            let (mut mid_bits, mut side_bits) = split_budget(budget, split.delta);
            self.remaining -= split.cost;
            let before = self.remaining;
            let slack = 3 << BITRES;
            let side_fill = fill >> blocks;
            if mid_bits >= side_bits {
                let m = self.band(x, mid_bits, blocks, lowband, lm, lowband_out, 1.0, fill);
                let unused = mid_bits - (before - self.remaining);
                if unused > slack && split.theta != 0 {
                    side_bits += unused - slack;
                }
                cm = m | self.band(y, side_bits, blocks, None, lm, None, split.side, side_fill);
            } else {
                let s = self.band(y, side_bits, blocks, None, lm, None, split.side, side_fill);
                let unused = side_bits - (before - self.remaining);
                if unused > slack && split.theta != 16384 {
                    mid_bits += unused - slack;
                }
                cm = s | self.band(x, mid_bits, blocks, lowband, lm, lowband_out, 1.0, fill);
            }
            if !self.resynth {
                return cm;
            }
            merge_stereo(x, y, split.mid);
        }
        if split.inverted {
            y.iter_mut().for_each(|v| *v = -*v);
        }
        cm
    }
}

/// What the decoder puts into a band that got no pulses.
fn fold(
    x: &mut [f32],
    blocks: usize,
    lowband: Option<&[f32]>,
    gain: f32,
    fill: u32,
    seed: &mut u32,
) -> u32 {
    let all = (1u32 << blocks) - 1;
    let fill = fill & all;
    if fill == 0 {
        x.fill(0.0);
        return 0;
    }
    let mask = match lowband {
        None => {
            for v in x.iter_mut() {
                *seed = lcg_rand(*seed);
                *v = (*seed as i32 >> 20) as f32;
            }
            all
        }
        Some(low) => {
            for (v, &l) in x.iter_mut().zip(low) {
                *seed = lcg_rand(*seed);
                let dither = if *seed & 0x8000 != 0 { 1.0 } else { -1.0 };
                *v = l + dither / 256.0;
            }
            fill
        }
    };
    renormalise(x, gain);
    mask
}

pub struct ShapeParams<'a> {
    pub start: usize,
    pub end: usize,
    pub lm: usize,
    pub channels: usize,
    pub transient: bool,
    pub spread: Spread,
    pub tf_res: &'a [i32; NB_BANDS],
    pub total_bits: i32,
    pub no_inversion: bool,
    pub energy: &'a BandEnergies,
    /// Try two ways of rounding every stereo angle.
    pub thorough: bool,
}

/// Codes the normalized spectrum of every band, using `x` as scratch space.
pub fn code_shapes(
    enc: &mut RangeEncoder,
    x: &mut [[f32; MAX_FRAME]; 2],
    p: &ShapeParams,
    alloc: &Allocation,
    seed: &mut u32,
) {
    let m = 1usize << p.lm;
    let edge = |i: usize| m * EBANDS[i];
    let blocks = if p.transient { m } else { 1 };
    let lm = p.lm as i32;
    let base = edge(p.start);
    let mut dual_stereo = alloc.dual_stereo;
    // Only comparing alternatives needs to know what the decoder will see.
    let resynth = p.thorough && p.channels == 2 && !dual_stereo;
    let mut masks = [0u32; NB_BANDS];
    let mut norm = [0f32; MAX_FRAME];
    let mut balance = alloc.balance;
    let mut update_lowband = true;
    let mut lowband_at = 0;
    let mut ctx = Ctx {
        enc: enc.clone(),
        band: 0,
        intensity: alloc.intensity,
        spread: p.spread,
        tf_change: 0,
        remaining: 0,
        energy: p.energy,
        seed: *seed,
        rounding: Rounding::Nearest,
        no_inversion: p.no_inversion,
        avoid_split_noise: blocks > 1,
        resynth,
    };

    for i in p.start..p.end {
        ctx.band = i;
        ctx.tf_change = p.tf_res[i];
        let last = i == p.end - 1;
        let (from, to) = (edge(i), edge(i + 1));
        let n = to - from;

        let tell = ctx.enc.tell_frac();
        if i != p.start {
            balance -= tell;
        }
        ctx.remaining = p.total_bits - tell - 1;
        let budget = if i < alloc.coded_bands {
            let share = balance / (alloc.coded_bands - i).min(3) as i32;
            (alloc.pulses[i] + share)
                .min(ctx.remaining + 1)
                .clamp(0, 16383)
        } else {
            0
        };

        // Pick the folding source as the decoder does.
        let mut source = None;
        let mut fill = (1u32 << blocks) - 1;
        if resynth {
            if (from >= base + n || i == p.start + 1) && (update_lowband || lowband_at == 0) {
                lowband_at = i;
            }
            if i == p.start + 1 {
                let n1 = edge(i) - base;
                if n > n1 {
                    norm.copy_within(2 * n1 - n..n1, n1);
                }
            }
            if lowband_at != 0
                && (p.spread != Spread::Aggressive || blocks > 1 || ctx.tf_change < 0)
            {
                let at = (edge(lowband_at) - base).saturating_sub(n);
                let mut copy = [0f32; MAX_N];
                copy[..n].copy_from_slice(&norm[at..at + n]);
                source = Some(copy);
                let mut first = lowband_at - 1;
                while edge(first) > at + base {
                    first -= 1;
                }
                let mut end = lowband_at;
                while end < i && edge(end) < at + base + n {
                    end += 1;
                }
                fill = masks[first..end].iter().fold(0, |f, m| f | m);
            }
        }
        if dual_stereo && i == alloc.intensity {
            dual_stereo = false;
        }

        let [x0, x1] = &mut *x;
        let (x0, x1) = (&mut x0[from..to], &mut x1[from..to]);
        let mut out = [0f32; MAX_N];
        let out = &mut out[..n];
        let cm = if dual_stereo {
            ctx.band(x0, budget / 2, blocks, None, lm, None, 1.0, fill);
            ctx.band(x1, budget / 2, blocks, None, lm, None, 1.0, fill)
        } else if p.channels == 1 {
            ctx.band(x0, budget, blocks, None, lm, None, 1.0, fill)
        } else {
            let code = |ctx: &mut Ctx, x0: &mut [f32], x1: &mut [f32], out: &mut [f32]| {
                let mut copy = source;
                let low = copy.as_mut().map(|c| &mut c[..n]);
                ctx.band_stereo(x0, x1, budget, blocks, low, lm, Some(out), fill)
            };
            if resynth && i < alloc.intensity {
                // Louder channels matter more, but not in full proportion.
                let (l, r) = (p.energy[0][i], p.energy[1][i]);
                let min = l.min(r);
                let (wl, wr) = (l + min / 3.0, r + min / 3.0);
                let (orig0, orig1) = (copy_band(x0), copy_band(x1));
                let score =
                    |x0: &[f32], x1: &[f32]| wl * dot(&orig0[..n], x0) + wr * dot(&orig1[..n], x1);

                let mut other = ctx.clone();
                ctx.rounding = Rounding::Down;
                let mut cm = code(&mut ctx, x0, x1, out);
                let (mut alt0, mut alt1, mut alt_out) = (orig0, orig1, [0f32; MAX_N]);
                other.rounding = Rounding::Up;
                let alt_cm = code(
                    &mut other,
                    &mut alt0[..n],
                    &mut alt1[..n],
                    &mut alt_out[..n],
                );
                if score(x0, x1) < score(&alt0[..n], &alt1[..n]) {
                    ctx = other;
                    cm = alt_cm;
                    out.copy_from_slice(&alt_out[..n]);
                }
                cm
            } else {
                ctx.rounding = Rounding::Nearest;
                code(&mut ctx, x0, x1, out)
            }
        };
        if resynth && !last {
            norm[from - base..to - base].copy_from_slice(out);
        }
        masks[i] = cm;
        balance += alloc.pulses[i] + tell;
        update_lowband = budget > (n as i32) << BITRES;
        ctx.avoid_split_noise = false;
    }
    *seed = ctx.seed;
    *enc = ctx.enc;
}

fn copy_band(x: &[f32]) -> [f32; MAX_N] {
    let mut out = [0f32; MAX_N];
    out[..x.len()].copy_from_slice(x);
    out
}
