//! Normalized LSF reconstruction and conversion to LPC (section 4.2.7.5).
//!
//! These steps must be bit-exact to avoid drift from the encoder.

use super::math::*;
use super::tables::*;
use crate::range::RangeDecoder;

pub const MAX_ORDER: usize = 16;

/// Two-stage vector quantizer tables for one LPC order.
pub struct Codebook {
    pub order: usize,
    pub quant_step_q16: i32,
    pub cb1_q8: &'static [u8],
    pub cb1_weight_q9: &'static [i16],
    pub cb1_icdf: &'static [[u8; 32]; 2],
    select: &'static [u8],
    pub cb2_icdf: &'static [[u8; 9]; 8],
    pred_q8: &'static [u8],
    pub delta_min_q15: &'static [i32],
}

pub static CODEBOOK_NB_MB: Codebook = Codebook {
    order: 10,
    quant_step_q16: 11796,
    cb1_q8: NLSF_CB1_NB_MB_Q8.as_flattened(),
    cb1_weight_q9: NLSF_CB1_NB_MB_WGHT_Q9.as_flattened(),
    cb1_icdf: &NLSF_CB1_NB_MB_ICDF,
    select: NLSF_CB2_SELECT_NB_MB.as_flattened(),
    cb2_icdf: &NLSF_CB2_NB_MB_ICDF,
    pred_q8: NLSF_PRED_NB_MB_Q8.as_flattened(),
    delta_min_q15: &NLSF_DELTA_MIN_NB_MB_Q15,
};

pub static CODEBOOK_WB: Codebook = Codebook {
    order: 16,
    quant_step_q16: 9830,
    cb1_q8: NLSF_CB1_WB_Q8.as_flattened(),
    cb1_weight_q9: NLSF_CB1_WB_WGHT_Q9.as_flattened(),
    cb1_icdf: &NLSF_CB1_WB_ICDF,
    select: NLSF_CB2_SELECT_WB.as_flattened(),
    cb2_icdf: &NLSF_CB2_WB_ICDF,
    pred_q8: NLSF_PRED_WB_Q8.as_flattened(),
    delta_min_q15: &NLSF_DELTA_MIN_WB_Q15,
};

/// Quantization indices for one frame's LSFs.
#[derive(Clone, Copy, Default)]
pub struct NlsfIndices {
    pub stage1: usize,
    pub stage2: [i8; MAX_ORDER],
}

impl Codebook {
    /// Stage-2 PDF index and prediction weight of coefficient `i`.
    pub fn select(&self, stage1: usize, i: usize) -> (usize, i32) {
        let entry = self.select[(stage1 * self.order + i) / 2] >> ((i & 1) * 4);
        let list = (entry & 1) as usize * (self.order - 1);
        // The last coefficient has no successor to be predicted from, so its
        // weight is never used.
        let pred = self.pred_q8.get(i + list).copied().unwrap_or(0);
        (((entry >> 1) & 7) as usize, pred as i32)
    }

    pub fn read_indices(&self, rd: &mut RangeDecoder, voiced: bool) -> NlsfIndices {
        let mut ix = NlsfIndices {
            stage1: rd.icdf(&self.cb1_icdf[voiced as usize], 8),
            ..Default::default()
        };
        for i in 0..self.order {
            let (pdf, _) = self.select(ix.stage1, i);
            let mut v = rd.icdf(&self.cb2_icdf[pdf], 8) as i8 - 4;
            if v == -4 {
                v -= rd.icdf(&NLSF_EXT_ICDF, 8) as i8;
            } else if v == 4 {
                v += rd.icdf(&NLSF_EXT_ICDF, 8) as i8;
            }
            ix.stage2[i] = v;
        }
        ix
    }

    /// Reconstructs stabilized LSFs in Q15.
    pub fn decode(&self, ix: &NlsfIndices, out: &mut [i16; MAX_ORDER]) {
        let base = ix.stage1 * self.order;
        let mut res_q10 = 0i32;
        for i in (0..self.order).rev() {
            let (_, pred_q8) = self.select(ix.stage1, i);
            let pred = (res_q10 * pred_q8) >> 8;
            let q = (ix.stage2[i] as i32) << 10;
            let q = q - q.signum() * 102;
            res_q10 = smlawb(pred, q, self.quant_step_q16);
            let v = (res_q10 << 14) / self.cb1_weight_q9[base + i] as i32
                + ((self.cb1_q8[base + i] as i32) << 7);
            out[i] = v.clamp(0, 32767) as i16;
        }
        stabilize(&mut out[..self.order], self.delta_min_q15);
    }
}

/// Enforces the minimum spacing between neighbouring LSFs (4.2.7.5.4).
pub fn stabilize(nlsf: &mut [i16], delta_min: &[i32]) {
    let l = nlsf.len();
    for _ in 0..20 {
        let mut min_diff = i32::MAX;
        let mut at = 0;
        for i in 0..=l {
            let lo = if i == 0 { 0 } else { nlsf[i - 1] as i32 };
            let hi = if i == l { 1 << 15 } else { nlsf[i] as i32 };
            let diff = hi - lo - delta_min[i];
            if diff < min_diff {
                min_diff = diff;
                at = i;
            }
        }
        if min_diff >= 0 {
            return;
        }
        if at == 0 {
            nlsf[0] = delta_min[0] as i16;
        } else if at == l {
            nlsf[l - 1] = ((1 << 15) - delta_min[l]) as i16;
        } else {
            let half = delta_min[at] >> 1;
            let min_center = delta_min[..at].iter().sum::<i32>() + half;
            let max_center = (1 << 15) - delta_min[at + 1..=l].iter().sum::<i32>() - half;
            let mid = rshift_round(nlsf[at - 1] as i32 + nlsf[at] as i32, 1);
            let center = mid.clamp(min_center, max_center);
            nlsf[at - 1] = (center - half) as i16;
            nlsf[at] = (center - half + delta_min[at]) as i16;
        }
    }

    // Fallback that always terminates with a valid spacing.
    nlsf.sort_unstable();
    let mut floor = 0;
    for i in 0..l {
        floor = (nlsf[i] as i32).max((floor + delta_min[i]).min(32767));
        nlsf[i] = floor as i16;
    }
    let mut ceil = 1 << 15;
    for i in (0..l).rev() {
        ceil = (nlsf[i] as i32).min(ceil - delta_min[i + 1]);
        nlsf[i] = ceil as i16;
    }
}

/// Expands the product of `dd` root pairs; only the first half is needed.
fn find_poly(out: &mut [i32; MAX_ORDER / 2 + 1], c_lsf: &[i32], dd: usize) {
    let mul = |a: i32, b: i32| rshift_round64(a as i64 * b as i64, 16) as i32;
    out[0] = 1 << 16;
    out[1] = -c_lsf[0];
    for k in 1..dd {
        let f = c_lsf[2 * k];
        out[k + 1] = (out[k - 1] << 1).wrapping_sub(mul(f, out[k]));
        for n in (2..=k).rev() {
            out[n] = out[n].wrapping_add(out[n - 2].wrapping_sub(mul(f, out[n - 1])));
        }
        out[1] = out[1].wrapping_sub(f);
    }
}

/// Converts Q15 LSFs to a stable Q12 LPC filter (4.2.7.5.6 to 4.2.7.5.8).
pub fn nlsf_to_lpc(nlsf: &[i16], a_q12: &mut [i16; MAX_ORDER]) {
    const ORDERING_16: [u8; 16] = [0, 15, 8, 7, 4, 11, 12, 3, 2, 13, 10, 5, 6, 9, 14, 1];
    const ORDERING_10: [u8; 10] = [0, 9, 6, 3, 4, 5, 8, 1, 2, 7];

    let d = nlsf.len();
    let dd = d / 2;
    let ordering: &[u8] = if d == 16 { &ORDERING_16 } else { &ORDERING_10 };

    let mut c = [0i32; MAX_ORDER];
    for (&n, &o) in nlsf.iter().zip(ordering) {
        let i = (n >> 8) as usize;
        let f = (n & 255) as i32;
        let (c0, c1) = (LSF_COS_Q12[i], LSF_COS_Q12[i + 1]);
        c[o as usize] = rshift_round((c0 << 8) + (c1 - c0) * f, 4);
    }

    let mut p = [0i32; MAX_ORDER / 2 + 1];
    let mut q = [0i32; MAX_ORDER / 2 + 1];
    find_poly(&mut p, &c, dd);
    find_poly(&mut q, &c[1..], dd);

    let mut a = [0i32; MAX_ORDER];
    for k in 0..dd {
        let pt = p[k + 1].wrapping_add(p[k]);
        let qt = q[k + 1].wrapping_sub(q[k]);
        a[k] = qt.wrapping_neg().wrapping_sub(pt);
        a[d - k - 1] = qt.wrapping_sub(pt);
    }
    let a = &mut a[..d];
    let a_q12 = &mut a_q12[..d];

    limit_range(a, a_q12);
    for i in 0..16 {
        if inverse_pred_gain(a_q12) != 0 {
            break;
        }
        bwexpander_32(a, 65536 - (2 << i));
        for (o, &v) in a_q12.iter_mut().zip(a.iter()) {
            *o = rshift_round(v, 5) as i16;
        }
    }
}

/// Bandwidth-expands Q17 coefficients until they fit 16 bits in Q12.
fn limit_range(a: &mut [i32], a_q12: &mut [i16]) {
    for _ in 0..10 {
        let mut max = 0i32;
        let mut idx = 0;
        for (k, v) in a.iter().enumerate() {
            let abs = v.wrapping_abs();
            if abs > max {
                max = abs;
                idx = k as i32;
            }
        }
        let max = rshift_round(max, 5);
        if max <= 32767 {
            for (o, &v) in a_q12.iter_mut().zip(a.iter()) {
                *o = rshift_round(v, 5) as i16;
            }
            return;
        }
        let max = max.min(163_838);
        bwexpander_32(a, 65470 - ((max - 32767) << 14) / ((max * (idx + 1)) >> 2));
    }
    for (o, v) in a_q12.iter_mut().zip(a.iter_mut()) {
        *o = sat16(rshift_round(*v, 5));
        *v = (*o as i32) << 5;
    }
}

fn next_chirp(chirp: i32, minus_one: i32) -> i32 {
    chirp.wrapping_add(rshift_round(chirp.wrapping_mul(minus_one), 16))
}

pub fn bwexpander_32(a: &mut [i32], mut chirp_q16: i32) {
    let minus_one = chirp_q16 - 65536;
    for v in a {
        *v = smulww(chirp_q16, *v);
        chirp_q16 = next_chirp(chirp_q16, minus_one);
    }
}

pub fn bwexpander(a: &mut [i16], mut chirp_q16: i32) {
    let minus_one = chirp_q16 - 65536;
    for v in a {
        *v = rshift_round(chirp_q16.wrapping_mul(*v as i32), 16) as i16;
        chirp_q16 = next_chirp(chirp_q16, minus_one);
    }
}

/// Inverse prediction gain in Q30, or 0 if the filter is (nearly) unstable.
pub fn inverse_pred_gain(a_q12: &[i16]) -> i32 {
    const A_LIMIT: i32 = 16_773_022; // 0.99975 in Q24
    const MIN_INV_GAIN: i32 = 107_374; // 1e-4 in Q30

    if a_q12.iter().map(|&v| v as i32).sum::<i32>() >= 4096 {
        return 0;
    }
    let mut a = [0i32; MAX_ORDER];
    for (o, &v) in a.iter_mut().zip(a_q12) {
        *o = (v as i32) << 12;
    }

    let mut inv_gain = 1i32 << 30;
    for k in (0..a_q12.len()).rev() {
        if !(-A_LIMIT..=A_LIMIT).contains(&a[k]) {
            return 0;
        }
        let rc_q31 = -(a[k] << 7);
        let div_q30 = (1 << 30) - smmul(rc_q31, rc_q31);
        inv_gain = smmul(inv_gain, div_q30) << 2;
        if inv_gain < MIN_INV_GAIN {
            return 0;
        }
        if k == 0 {
            break;
        }

        let q = 32 - div_q30.leading_zeros() as i32;
        let gain = inverse32_varq(div_q30, q + 30) as i64;
        let step = |x: i32, y: i32| {
            let num = x.saturating_sub(rshift_round64(y as i64 * rc_q31 as i64, 31) as i32);
            i32::try_from(rshift_round64(num as i64 * gain, q as u32))
        };
        for n in 0..k.div_ceil(2) {
            let (x, y) = (a[n], a[k - n - 1]);
            match (step(x, y), step(y, x)) {
                (Ok(u), Ok(v)) => {
                    a[n] = u;
                    a[k - n - 1] = v;
                }
                _ => return 0,
            }
        }
    }
    inv_gain
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stabilize_enforces_spacing() {
        for cb in [&CODEBOOK_NB_MB, &CODEBOOK_WB] {
            let mut seed = 1i32;
            for round in 0..2000 {
                let mut v = [0i16; MAX_ORDER];
                for x in &mut v[..cb.order] {
                    seed = next_rand(seed);
                    *x = if round % 3 == 0 {
                        32767
                    } else {
                        (seed >> 17) as i16 & 0x7fff
                    };
                }
                stabilize(&mut v[..cb.order], cb.delta_min_q15);
                let mut prev = 0;
                for (&x, &min) in v[..cb.order].iter().zip(cb.delta_min_q15) {
                    assert!(x as i32 - prev >= min);
                    prev = x as i32;
                }
                assert!(32768 - prev >= cb.delta_min_q15[cb.order]);
                let mut a = [0; MAX_ORDER];
                nlsf_to_lpc(&v[..cb.order], &mut a);
                assert_ne!(inverse_pred_gain(&a[..cb.order]), 0);
            }
        }
    }
}
