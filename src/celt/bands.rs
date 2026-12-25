//! Band shape decoding: splitting, folding, stereo and anti-collapse
//! (sections 4.3.4 and 4.3.5).

use super::alloc::{bits_to_pulses, max_pulse_bits, pulses_to_bits, Allocation};
use super::energy::Energies;
use super::pvq::{decode_shape, renormalise, MAX_N};
use super::tables::*;
use super::{lcg_rand, Spread, BITRES, MAX_FRAME, NB_BANDS};
use crate::range::RangeDecoder;
use std::f32::consts::{FRAC_1_SQRT_2, SQRT_2};

/// One collapse mask per band and channel.
pub type CollapseMasks = [[u8; 2]; NB_BANDS];

/// Maps of block masks when pairs of short blocks merge or split.
pub const INTERLEAVE: [u32; 16] = [0, 1, 1, 1, 2, 3, 3, 3, 2, 3, 3, 3, 2, 3, 3, 3];
pub const DEINTERLEAVE: [u32; 16] = [
    0x00, 0x03, 0x0C, 0x0F, 0x30, 0x33, 0x3C, 0x3F, 0xC0, 0xC3, 0xCC, 0xCF, 0xF0, 0xF3, 0xFC, 0xFF,
];

struct Ctx<'a, 'b> {
    rd: &'a mut RangeDecoder<'b>,
    band: usize,
    intensity: usize,
    spread: Spread,
    tf_change: i32,
    remaining: i32,
    seed: u32,
    no_inversion: bool,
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

pub fn frac_mul16(a: i32, b: i32) -> i32 {
    (16384 + a as i16 as i32 * b as i16 as i32) >> 15
}

/// Integer cosine whose rounding is part of the format.
pub fn bitexact_cos(x: i32) -> i32 {
    let x2 = (4096 + x * x) >> 13;
    let poly = frac_mul16(x2, -7651 + frac_mul16(x2, 8277 + frac_mul16(-626, x2)));
    1 + (32767 - x2) + poly
}

pub fn bitexact_log2tan(sin: i32, cos: i32) -> i32 {
    let log = |v: i32| 32 - (v as u32).leading_zeros() as i32;
    let (lc, ls) = (log(cos), log(sin));
    let poly = |v: i32| frac_mul16(v, frac_mul16(v, -2597) + 7932);
    (ls - lc) * (1 << 11) + poly(sin << (15 - ls)) - poly(cos << (15 - lc))
}

fn isqrt(v: u32) -> i32 {
    (v as f64).sqrt() as i32
}

pub fn haar(x: &mut [f32], stride: usize) {
    for block in x.chunks_exact_mut(2 * stride) {
        let (a, b) = block.split_at_mut(stride);
        for (a, b) in a.iter_mut().zip(b) {
            let (u, v) = (FRAC_1_SQRT_2 * *a, FRAC_1_SQRT_2 * *b);
            *a = u + v;
            *b = u - v;
        }
    }
}

/// Position of each short block in Hadamard (sequency) order.
fn block_order(stride: usize, hadamard: bool) -> [usize; 16] {
    const ORDER: [&[usize]; 4] = [
        &[1, 0],
        &[3, 0, 2, 1],
        &[7, 0, 4, 3, 6, 1, 5, 2],
        &[15, 0, 8, 7, 12, 3, 11, 4, 14, 1, 9, 6, 13, 2, 10, 5],
    ];
    let mut out = std::array::from_fn(|i| i);
    if hadamard {
        out[..stride].copy_from_slice(ORDER[stride.trailing_zeros() as usize - 1]);
    }
    out
}

pub fn deinterleave(x: &mut [f32], stride: usize, hadamard: bool) {
    let mut tmp = [0f32; MAX_N];
    let n0 = x.len() / stride;
    for (i, &at) in block_order(stride, hadamard)[..stride].iter().enumerate() {
        for (t, &v) in tmp[at * n0..][..n0]
            .iter_mut()
            .zip(x[i..].iter().step_by(stride))
        {
            *t = v;
        }
    }
    x.copy_from_slice(&tmp[..x.len()]);
}

pub fn interleave(x: &mut [f32], stride: usize, hadamard: bool) {
    let mut tmp = [0f32; MAX_N];
    let n0 = x.len() / stride;
    for (i, &at) in block_order(stride, hadamard)[..stride].iter().enumerate() {
        for (t, &v) in tmp[i..].iter_mut().step_by(stride).zip(&x[at * n0..][..n0]) {
            *t = v;
        }
    }
    x.copy_from_slice(&tmp[..x.len()]);
}

/// Splits `budget` between mid and side according to `delta`.
pub fn split_budget(budget: i32, delta: i32) -> (i32, i32) {
    let mid = ((budget - delta) / 2).min(budget).max(0);
    (mid, budget - mid)
}

/// Number of steps used to quantize the split angle.
pub fn theta_steps(n: i32, budget: i32, offset: i32, pulse_cap: i32, stereo: bool) -> i32 {
    const EXP2: [i32; 8] = [16384, 17866, 19483, 21247, 23170, 25267, 27554, 30048];
    let dof = 2 * n - 1 - (stereo && n == 2) as i32;
    let qb = ((budget + dof * offset) / dof)
        .min(budget - pulse_cap - (4 << BITRES))
        .min(8 << BITRES);
    if qb < 1 << BITRES >> 1 {
        1
    } else {
        ((EXP2[(qb & 7) as usize] >> (14 - (qb >> BITRES))) + 1) >> 1 << 1
    }
}

impl Ctx<'_, '_> {
    #[allow(clippy::too_many_arguments)]
    fn read_split(
        &mut self,
        n: usize,
        budget: &mut i32,
        blocks: usize,
        blocks0: usize,
        lm: i32,
        stereo: bool,
        fill: &mut u32,
    ) -> Split {
        let n = n as i32;
        let pulse_cap = LOG_N[self.band] + lm * (1 << BITRES);
        let offset = (pulse_cap >> 1) - if stereo && n == 2 { 16 } else { 4 };
        let qn = if stereo && self.band >= self.intensity {
            1
        } else {
            theta_steps(n, *budget, offset, pulse_cap, stereo)
        };

        let before = self.rd.tell_frac();
        let mut theta = 0;
        let mut inverted = false;
        if qn != 1 {
            theta = if stereo && n > 2 {
                // Step PDF favouring the first half.
                let x0 = qn / 2;
                let ft = 3 * (x0 + 1) + x0;
                let fs = self.rd.decode(ft as u32) as i32;
                let x = if fs < (x0 + 1) * 3 {
                    fs / 3
                } else {
                    x0 + 1 + (fs - (x0 + 1) * 3)
                };
                let (fl, fh) = if x <= x0 {
                    (3 * x, 3 * (x + 1))
                } else {
                    ((x - 1 - x0) + (x0 + 1) * 3, (x - x0) + (x0 + 1) * 3)
                };
                self.rd.update(fl as u32, fh as u32, ft as u32);
                x
            } else if blocks0 > 1 || stereo {
                self.rd.uint(qn as u32 + 1) as i32
            } else {
                // Triangular PDF.
                let half = qn >> 1;
                let ft = (half + 1) * (half + 1);
                let fm = self.rd.decode(ft as u32) as i32;
                let (x, fs, fl);
                if fm < (half * (half + 1)) >> 1 {
                    x = (isqrt(8 * fm as u32 + 1) - 1) >> 1;
                    fs = x + 1;
                    fl = (x * (x + 1)) >> 1;
                } else {
                    x = (2 * (qn + 1) - isqrt(8 * (ft - fm - 1) as u32 + 1)) >> 1;
                    fs = qn + 1 - x;
                    fl = ft - (((qn + 1 - x) * (qn + 2 - x)) >> 1);
                }
                self.rd.update(fl as u32, (fl + fs) as u32, ft as u32);
                x
            };
            theta = theta * 16384 / qn;
        } else if stereo {
            if *budget > 2 << BITRES && self.remaining > 2 << BITRES {
                inverted = self.rd.bit_logp(2);
            }
            inverted &= !self.no_inversion;
        }
        let cost = self.rd.tell_frac() - before;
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
            _ => {
                let mid = bitexact_cos(theta);
                let side = bitexact_cos(16384 - theta);
                let delta = frac_mul16((n - 1) << 7, bitexact_log2tan(side, mid));
                (mid, side, delta)
            }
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
    fn read_sign(&mut self, x: &mut [f32]) {
        let mut negative = false;
        if self.remaining >= 1 << BITRES {
            negative = self.rd.bits(1) != 0;
            self.remaining -= 1 << BITRES;
        }
        x[0] = if negative { -1.0 } else { 1.0 };
    }

    /// Decodes a mono partition, halving it while the budget is too large for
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
            let split = self.read_split(half, &mut budget, blocks, blocks0, lm, false, &mut fill);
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
                cm | self.partition(hi, side_bits, blocks, low2, lm, g2, fill >> blocks) << up
            } else {
                let cm = self.partition(hi, side_bits, blocks, low2, lm, g2, fill >> blocks) << up;
                let unused = side_bits - (before - self.remaining);
                if unused > slack && split.theta != 16384 {
                    mid_bits += unused - slack;
                }
                cm | self.partition(lo, mid_bits, blocks, low1, lm, g1, fill)
            }
        } else {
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
                return decode_shape(self.rd, x, k, self.spread, blocks, gain);
            }
            self.fold(x, blocks, lowband, gain, fill)
        }
    }

    /// Fills a band that got no pulses from lower bands or from noise.
    fn fold(
        &mut self,
        x: &mut [f32],
        blocks: usize,
        lowband: Option<&[f32]>,
        gain: f32,
        fill: u32,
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
                    self.seed = lcg_rand(self.seed);
                    *v = (self.seed as i32 >> 20) as f32;
                }
                all
            }
            Some(low) => {
                for (v, &l) in x.iter_mut().zip(low) {
                    self.seed = lcg_rand(self.seed);
                    let dither = if self.seed & 0x8000 != 0 { 1.0 } else { -1.0 };
                    *v = l + dither / 256.0;
                }
                fill
            }
        };
        renormalise(x, gain);
        mask
    }

    /// Decodes one mono band, applying the time-frequency change around the
    /// partition decoder. `lowband` is used as scratch space.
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
            self.read_sign(x);
            if let Some(out) = lowband_out {
                out[0] = x[0];
            }
            return 1;
        }

        let long_blocks = blocks == 1;
        let recombine = self.tf_change.max(0) as usize;
        for k in 0..recombine {
            if let Some(low) = lowband.as_deref_mut() {
                haar(low, 1 << k);
            }
            fill = INTERLEAVE[(fill & 15) as usize] | INTERLEAVE[(fill >> 4) as usize] << 2;
        }
        let mut b = blocks >> recombine;
        let mut n_b = (n / blocks) << recombine;
        let mut divisions = 0;
        while n_b & 1 == 0 && divisions < -self.tf_change {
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
            if let Some(low) = lowband.as_deref_mut() {
                deinterleave(low, stride, long_blocks);
            }
        }

        let mut cm = self.partition(x, budget, b, lowband.as_deref(), lm, gain, fill);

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

    /// Decodes a jointly coded stereo band.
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
            self.read_sign(x);
            self.read_sign(y);
            if let Some(out) = lowband_out {
                out[0] = x[0];
            }
            return 1;
        }
        let orig_fill = fill;
        let split = self.read_split(n, &mut budget, blocks, blocks, lm, true, &mut fill);
        let cm;
        if n == 2 {
            // The side is orthogonal to the mid, so only its sign is coded.
            let sign_bits = if split.theta != 0 && split.theta != 16384 {
                1 << BITRES
            } else {
                0
            };
            self.remaining -= split.cost + sign_bits;
            let negative = sign_bits != 0 && self.rd.bits(1) != 0;
            let sign = if negative { -1.0 } else { 1.0 };
            let (main, other) = if split.theta > 8192 {
                (&mut *y, &mut *x)
            } else {
                (&mut *x, &mut *y)
            };
            let bits = budget - sign_bits;
            cm = self.band(main, bits, blocks, lowband, lm, lowband_out, 1.0, orig_fill);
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
            merge_stereo(x, y, split.mid);
        }
        if split.inverted {
            y.iter_mut().for_each(|v| *v = -*v);
        }
        cm
    }
}

/// Turns a unit-norm mid and a scaled side into unit-norm left and right.
pub fn merge_stereo(x: &mut [f32], y: &mut [f32], mid: f32) {
    let mut cross = 0f32;
    let mut side = 0f32;
    for (&m, &s) in x.iter().zip(&*y) {
        cross += m * s;
        side += s * s;
    }
    cross *= mid;
    let left = mid * mid + side - 2.0 * cross;
    let right = mid * mid + side + 2.0 * cross;
    if left < 6e-4 || right < 6e-4 {
        y.copy_from_slice(x);
        return;
    }
    let (gl, gr) = (1.0 / left.sqrt(), 1.0 / right.sqrt());
    for (x, y) in x.iter_mut().zip(y) {
        let (m, s) = (mid * *x, *y);
        *x = gl * (m - s);
        *y = gr * (m + s);
    }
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
}

/// Decodes the normalized spectrum of every band.
pub fn read_shapes(
    rd: &mut RangeDecoder,
    x: &mut [[f32; MAX_FRAME]; 2],
    p: &ShapeParams,
    alloc: &Allocation,
    seed: &mut u32,
) -> CollapseMasks {
    let m = 1usize << p.lm;
    let edge = |i: usize| m * EBANDS[i];
    let blocks = if p.transient { m } else { 1 };
    let lm = p.lm as i32;
    let base = edge(p.start);
    let mut masks: CollapseMasks = [[0; 2]; NB_BANDS];
    // Decoded bands, kept as folding sources, relative to `base`.
    let mut norm = [[0f32; MAX_FRAME]; 2];
    let mut dual_stereo = alloc.dual_stereo;
    let mut balance = alloc.balance;
    let mut update_lowband = true;
    let mut lowband_at = 0;
    let mut ctx = Ctx {
        rd,
        band: 0,
        intensity: alloc.intensity,
        spread: p.spread,
        tf_change: 0,
        remaining: 0,
        seed: *seed,
        no_inversion: p.no_inversion,
    };

    for i in p.start..p.end {
        ctx.band = i;
        ctx.tf_change = p.tf_res[i];
        let last = i == p.end - 1;
        let (from, to) = (edge(i), edge(i + 1));
        let n = to - from;
        let out = from - base..to - base;

        let tell = ctx.rd.tell_frac();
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

        if (from >= base + n || i == p.start + 1) && (update_lowband || lowband_at == 0) {
            lowband_at = i;
        }
        if i == p.start + 1 {
            // In hybrid mode the second band is wider than the first, so
            // extend the first to have enough to fold from (RFC 8251).
            let n1 = edge(i) - base;
            if n > n1 {
                for norm in &mut norm {
                    norm.copy_within(2 * n1 - n..n1, n1);
                }
            }
        }

        // Pick the folding source and the blocks it covers.
        let mut source = None;
        let mut fill = [(1u32 << blocks) - 1; 2];
        if lowband_at != 0 && (p.spread != Spread::Aggressive || blocks > 1 || ctx.tf_change < 0) {
            let at = (edge(lowband_at) - base).saturating_sub(n);
            source = Some(at);
            let mut first = lowband_at - 1;
            while edge(first) > at + base {
                first -= 1;
            }
            let mut end = lowband_at;
            while end < i && edge(end) < at + base + n {
                end += 1;
            }
            fill = [0; 2];
            for mask in &masks[first..end] {
                fill[0] |= mask[0] as u32;
                fill[1] |= mask[p.channels - 1] as u32;
            }
        }

        if dual_stereo && i == alloc.intensity {
            dual_stereo = false;
            let (a, b) = norm.split_at_mut(1);
            for (a, &b) in a[0][..from - base].iter_mut().zip(&b[0]) {
                *a = 0.5 * (*a + b);
            }
        }

        let [x0, x1] = &mut *x;
        let (x0, x1) = (&mut x0[from..to], &mut x1[from..to]);
        // The band decoder transforms its folding source, so hand it a copy.
        let mut copies = [[0f32; MAX_N]; 2];
        if let Some(at) = source {
            for (copy, norm) in copies.iter_mut().zip(&norm) {
                copy[..n].copy_from_slice(&norm[at..at + n]);
            }
        }
        let cm = if dual_stereo {
            let mut cm = [0; 2];
            for (c, x) in [x0, x1].into_iter().enumerate() {
                let low = source.map(|_| &mut copies[c][..n]);
                let keep = (!last).then_some(&mut norm[c][out.clone()]);
                cm[c] = ctx.band(x, budget / 2, blocks, low, lm, keep, 1.0, fill[c]);
            }
            cm
        } else {
            let low = source.map(|_| &mut copies[0][..n]);
            let keep = (!last).then_some(&mut norm[0][out]);
            let fill = fill[0] | fill[1];
            let cm = if p.channels == 2 {
                ctx.band_stereo(x0, x1, budget, blocks, low, lm, keep, fill)
            } else {
                ctx.band(x0, budget, blocks, low, lm, keep, 1.0, fill)
            };
            [cm; 2]
        };
        masks[i] = cm.map(|m| m as u8);
        balance += alloc.pulses[i] + tell;
        update_lowband = budget > (n as i32) << BITRES;
    }
    *seed = ctx.seed;
    masks
}

pub struct History<'a> {
    pub energy: &'a Energies,
    pub prev1: &'a Energies,
    pub prev2: &'a Energies,
}

/// Injects noise into short blocks of a transient that ended up empty.
pub fn anti_collapse(
    x: &mut [[f32; MAX_FRAME]; 2],
    masks: &CollapseMasks,
    p: &ShapeParams,
    pulses: &[i32; NB_BANDS],
    history: &History,
    mut seed: u32,
) {
    for i in p.start..p.end {
        let n0 = EBANDS[i + 1] - EBANDS[i];
        let depth = ((1 + pulses[i]) / n0 as i32) >> p.lm;
        let thresh = 0.5 * (-0.125 * depth as f32).exp2();
        let scale = 1.0 / ((n0 << p.lm) as f32).sqrt();
        for c in 0..p.channels {
            let mut prev1 = history.prev1[c][i];
            let mut prev2 = history.prev2[c][i];
            if p.channels == 1 {
                prev1 = prev1.max(history.prev1[1][i]);
                prev2 = prev2.max(history.prev2[1][i]);
            }
            let diff = (history.energy[c][i] - prev1.min(prev2)).max(0.0);
            let mut r = 2.0 * (-diff).exp2();
            if p.lm == 3 {
                r *= SQRT_2;
            }
            let r = r.min(thresh) * scale;
            let band = &mut x[c][EBANDS[i] << p.lm..EBANDS[i + 1] << p.lm];
            let mut filled = false;
            for k in 0..1 << p.lm {
                if masks[i][c] & (1 << k) == 0 {
                    for v in band[k..].iter_mut().step_by(1 << p.lm) {
                        seed = lcg_rand(seed);
                        *v = if seed & 0x8000 != 0 { r } else { -r };
                    }
                    filled = true;
                }
            }
            if filled {
                renormalise(band, 1.0);
            }
        }
    }
}
