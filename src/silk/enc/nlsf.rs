//! LPC to line spectral frequencies, and their two-stage quantization.

use super::super::math::*;
use super::super::nlsf::{bwexpander_32, stabilize, Codebook, NlsfIndices, MAX_ORDER};
use super::super::tables::LSF_COS_Q12;
use super::tables::*;

const HALF: usize = MAX_ORDER / 2 + 1;

fn to_cosine_poly(p: &mut [i32]) {
    let dd = p.len() - 1;
    for k in 2..=dd {
        for n in (k + 1..=dd).rev() {
            p[n - 2] = p[n - 2].wrapping_sub(p[n]);
        }
        p[k - 2] = p[k - 2].wrapping_sub(p[k] << 1);
    }
}

fn eval(p: &[i32], x: i32) -> i32 {
    let x_q16 = x << 4;
    p.iter()
        .rev()
        .copied()
        .reduce(|y, c| c.wrapping_add(((y as i64 * x_q16 as i64) >> 16) as i32))
        .unwrap()
}

/// Sum and difference polynomials of the filter, in powers of cos(w).
fn split(a_q16: &[i32]) -> [[i32; HALF]; 2] {
    let dd = a_q16.len() / 2;
    let (mut p, mut q) = ([0; HALF], [0; HALF]);
    p[dd] = 1 << 16;
    q[dd] = 1 << 16;
    for k in 0..dd {
        let (lo, hi) = (a_q16[dd - k - 1], a_q16[dd + k]);
        p[k] = lo.wrapping_neg().wrapping_sub(hi);
        q[k] = lo.wrapping_neg().wrapping_add(hi);
    }
    for k in (1..=dd).rev() {
        p[k - 1] = p[k - 1].wrapping_sub(p[k]);
        q[k - 1] = q[k - 1].wrapping_add(q[k]);
    }
    to_cosine_poly(&mut p[..=dd]);
    to_cosine_poly(&mut q[..=dd]);
    [p, q]
}

/// Converts prediction coefficients to Q15 LSFs by finding the interleaved
/// roots of the two polynomials. Expands the bandwidth until all are found.
pub fn from_lpc(out: &mut [i16], lpc: &[f32]) {
    let d = lpc.len();
    let dd = d / 2;
    let mut a_q16 = [0i32; MAX_ORDER];
    for (o, &a) in a_q16.iter_mut().zip(lpc) {
        *o = (a * 65536.0).round_ties_even() as i32;
    }
    let a_q16 = &mut a_q16[..d];

    for attempt in 0..=16 {
        if attempt > 0 {
            bwexpander_32(a_q16, 65536 - (1 << attempt));
        }
        if find_roots(out, &split(a_q16), dd) {
            return;
        }
    }
    let step = (1 << 15) / (d as i32 + 1);
    for (k, o) in out[..d].iter_mut().enumerate() {
        *o = (step * (k as i32 + 1)) as i16;
    }
}

fn find_roots(out: &mut [i16], polys: &[[i32; HALF]; 2], dd: usize) -> bool {
    let d = 2 * dd;
    let mut root = 0;
    let mut xlo = LSF_COS_Q12[0];
    let mut ylo = eval(&polys[0][..=dd], xlo);
    if ylo < 0 {
        out[0] = 0;
        root = 1;
        ylo = eval(&polys[1][..=dd], xlo);
    }
    let mut k = 1;
    let mut thr = 0;
    while k < LSF_COS_Q12.len() {
        let p = &polys[root & 1][..=dd];
        let mut xhi = LSF_COS_Q12[k];
        let mut yhi = eval(p, xhi);
        if !((ylo <= 0 && yhi >= thr) || (ylo >= 0 && yhi <= -thr)) {
            k += 1;
            xlo = xhi;
            ylo = yhi;
            thr = 0;
            continue;
        }
        thr = (yhi == 0) as i32;
        let mut frac = -256;
        for m in 0..3 {
            let xmid = rshift_round(xlo + xhi, 1);
            let ymid = eval(p, xmid);
            if (ylo <= 0 && ymid >= 0) || (ylo >= 0 && ymid <= 0) {
                xhi = xmid;
                yhi = ymid;
            } else {
                xlo = xmid;
                ylo = ymid;
                frac += 128 >> m;
            }
        }
        let den = ylo.wrapping_sub(yhi);
        if ylo.wrapping_abs() < 65536 {
            if den != 0 {
                frac += ((ylo << 5) + (den >> 1)) / den;
            }
        } else {
            frac += ylo / (den >> 5);
        }
        out[root] = (((k as i32) << 8) + frac).min(32767) as i16;
        root += 1;
        if root >= d {
            return true;
        }
        xlo = LSF_COS_Q12[k - 1];
        ylo = (1 - (root as i32 & 2)) << 12;
    }
    false
}

pub fn interpolate(out: &mut [i16], x0: &[i16], x1: &[i16], factor_q2: i32) {
    for ((o, &a), &b) in out.iter_mut().zip(x0).zip(x1) {
        let diff = b as i32 - a as i32;
        *o = (a as i32 + ((smulbb(diff, factor_q2)) >> 2)) as i16;
    }
}

/// Laroia weights: the inverse distance to both neighbours, in Q2.
pub fn weights(out: &mut [i16], nlsf: &[i16]) {
    let mut inv_lo = (1 << 17) / (nlsf[0] as i32).max(1);
    for (k, o) in out[..nlsf.len()].iter_mut().enumerate() {
        let next = nlsf.get(k + 1).map_or(1 << 15, |&v| v as i32);
        let inv_hi = (1 << 17) / (next - nlsf[k] as i32).max(1);
        *o = (inv_lo + inv_hi).min(32767) as i16;
        inv_lo = inv_hi;
    }
}

/// Moves the `k` smallest values of `a` to its front, in order, and returns
/// where they came from.
fn smallest(a: &mut [i32], k: usize) -> [usize; 32] {
    let mut idx = [0usize; 32];
    for (i, x) in idx.iter_mut().enumerate() {
        *x = i;
    }
    for i in 1..a.len() {
        let v = a[i];
        let mut j = i;
        if i >= k {
            if v >= a[k - 1] {
                continue;
            }
            j = k - 1;
        }
        while j > 0 && v < a[j - 1] {
            a[j] = a[j - 1];
            idx[j] = idx[j - 1];
            j -= 1;
        }
        a[j] = v;
        idx[j] = i;
    }
    idx
}

fn first_stage_errors(cb: &Codebook, nlsf: &[i16]) -> [i32; 32] {
    let mut err = [0i32; 32];
    let vectors = cb.cb1_q8.chunks_exact(cb.order);
    let weights = cb.cb1_weight_q9.chunks_exact(cb.order);
    for ((e, v), w) in err.iter_mut().zip(vectors).zip(weights) {
        let mut pred = 0i32;
        for m in (0..cb.order).rev() {
            let diff = nlsf[m] as i32 - ((v[m] as i32) << 7);
            let diff = smulbb(diff, w[m] as i32);
            *e += (diff - (pred >> 1)).abs();
            pred = diff;
        }
    }
    err
}

/// Quantizes stabilized LSFs, replacing them with their decoded values.
pub fn encode(
    cb: &Codebook,
    nlsf: &mut [i16; MAX_ORDER],
    w_q2: &[i16],
    mu_q20: i32,
    survivors: usize,
    voiced: bool,
) -> NlsfIndices {
    let order = cb.order;
    stabilize(&mut nlsf[..order], cb.delta_min_q15);
    let mut err = first_stage_errors(cb, &nlsf[..order]);
    let candidates = smallest(&mut err, survivors);

    let mut best = (i32::MAX, NlsfIndices::default());
    for &stage1 in &candidates[..survivors] {
        let base = &cb.cb1_q8[stage1 * order..];
        let base_w = &cb.cb1_weight_q9[stage1 * order..];
        let mut res = [0i16; MAX_ORDER];
        let mut w_adj = [0i16; MAX_ORDER];
        for i in 0..order {
            let w = base_w[i] as i32;
            let diff = nlsf[i] as i32 - ((base[i] as i32) << 7);
            res[i] = (smulbb(diff, w) >> 14) as i16;
            w_adj[i] = div32_varq(w_q2[i] as i32, smulbb(w, w), 21) as i16;
        }
        let mut ix = NlsfIndices {
            stage1,
            stage2: [0; MAX_ORDER],
        };
        let rd = trellis(cb, &mut ix, &res, &w_adj, mu_q20);
        let icdf = &cb.cb1_icdf[voiced as usize];
        let hi = if stage1 == 0 {
            256
        } else {
            icdf[stage1 - 1] as i32
        };
        let bits_q7 = (8 << 7) - lin2log(hi - icdf[stage1] as i32);
        let rd = rd.wrapping_add(smulbb(bits_q7, mu_q20 >> 2));
        if rd < best.0 {
            best = (rd, ix);
        }
    }
    cb.decode(&best.1, nlsf);
    best.1
}

const STATES: usize = 4;
const MAX_AMPLITUDE: i32 = 10;

/// Delayed-decision quantization of the second-stage residual, last
/// coefficient first. Returns the rate-distortion cost in Q25.
fn trellis(
    cb: &Codebook,
    ix: &mut NlsfIndices,
    x_q10: &[i16; MAX_ORDER],
    w_q5: &[i16; MAX_ORDER],
    mu_q20: i32,
) -> i32 {
    let (rates, inv_step_q6) = if cb.order == 16 {
        (&NLSF_CB2_BITS_WB_Q5, 427)
    } else {
        (&NLSF_CB2_BITS_NB_MB_Q5, 356)
    };
    let level = |i: i32| {
        let q = (i << 10) - i.signum() * 102;
        smulbb(q, cb.quant_step_q16) >> 16
    };

    let mut n_states = 1;
    let mut path = [[0i8; MAX_ORDER]; STATES];
    let mut prev = [0i16; 2 * STATES];
    let mut rd = [0i32; 2 * STATES];
    for i in (0..cb.order).rev() {
        let (pdf, pred_q8) = cb.select(ix.stage1, i);
        let rates = &rates[pdf];
        let rate = |v: i32| match v.abs() {
            0..=3 => rates[(v + 4) as usize] as i32,
            4 => 280,
            a => 280 + 43 * (a - 4),
        };
        let x = x_q10[i] as i32;
        for j in 0..n_states {
            let pred = smulbb(pred_q8, prev[j] as i32) >> 8;
            let res = (x - pred) as i16 as i32;
            let q = (smulbb(inv_step_q6, res) >> 16).clamp(-MAX_AMPLITUDE, MAX_AMPLITUDE - 1);
            path[j][i] = q as i8;
            let base = rd[j];
            for (up, v) in [q, q + 1].into_iter().enumerate() {
                let out = (level(v) + pred) as i16;
                let diff = (x - out as i32) as i16 as i32;
                let at = j + up * n_states;
                prev[at] = out;
                rd[at] = base
                    .wrapping_add(smulbb(diff, diff).wrapping_mul(w_q5[i] as i32))
                    .wrapping_add(smulbb(mu_q20, rate(v)));
            }
        }

        if n_states <= STATES / 2 {
            for j in 0..n_states {
                path[j + n_states][i] = path[j][i] + 1;
            }
            n_states *= 2;
            for j in n_states..STATES {
                path[j][i] = path[j - n_states][i];
            }
            continue;
        }

        // Keep the best half of the candidates: first the better of each
        // pair, then swap in losers that beat other pairs' winners.
        let mut from = [0usize; STATES];
        let mut max = [0i32; STATES];
        let mut min = [0i32; STATES];
        for j in 0..STATES {
            from[j] = j;
            if rd[j] > rd[j + STATES] {
                rd.swap(j, j + STATES);
                prev.swap(j, j + STATES);
                from[j] = j + STATES;
            }
            min[j] = rd[j];
            max[j] = rd[j + STATES];
        }
        loop {
            let (mut min_max, mut max_min) = (i32::MAX, 0);
            let (mut a, mut b) = (0, 0);
            for j in 0..STATES {
                if min_max > max[j] {
                    min_max = max[j];
                    a = j;
                }
                if max_min < min[j] {
                    max_min = min[j];
                    b = j;
                }
            }
            if min_max >= max_min {
                break;
            }
            from[b] = from[a] ^ STATES;
            rd[b] = rd[a + STATES];
            prev[b] = prev[a + STATES];
            min[b] = 0;
            max[a] = i32::MAX;
            path[b] = path[a];
        }
        for (p, from) in path.iter_mut().zip(from) {
            p[i] += (from >= STATES) as i8;
        }
    }

    let mut best = 0;
    for j in 1..2 * STATES {
        if rd[j] < rd[best] {
            best = j;
        }
    }
    ix.stage2 = path[best % STATES];
    ix.stage2[0] += (best / STATES) as i8;
    rd[best]
}

#[cfg(test)]
mod tests {
    use super::super::super::nlsf::{nlsf_to_lpc, CODEBOOK_WB};
    use super::*;

    #[test]
    fn lsf_round_trip_and_quantization() {
        let nlsf: [i16; 16] = core::array::from_fn(|i| (1500 + 1900 * i + 300 * (i % 3)) as i16);
        let mut a = [0i16; 16];
        nlsf_to_lpc(&nlsf, &mut a);
        let mut back = [0i16; 16];
        from_lpc(&mut back, &a.map(|a| a as f32 / 4096.0));
        for (x, y) in nlsf.iter().zip(back) {
            assert!((x - y).abs() < 120, "{nlsf:?} {back:?}");
        }
        let mut w = [0i16; 16];
        weights(&mut w, &nlsf);
        let mut q = nlsf;
        let ix = encode(&CODEBOOK_WB, &mut q, &w, 3146, 16, false);
        let mut decoded = [0i16; 16];
        CODEBOOK_WB.decode(&ix, &mut decoded);
        assert_eq!(q, decoded);
        for (x, y) in nlsf.iter().zip(q) {
            assert!((x - y).abs() < 800, "{nlsf:?} {q:?}");
        }
    }
}
