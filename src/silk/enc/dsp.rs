//! Floating-point signal analysis: correlations, LPC estimation and filters.

pub const MAX_LPC: usize = 24;

#[inline]
fn sum_products(a: &[f32], b: &[f32]) -> f64 {
    let n = a.len().min(b.len());
    let (a4, b4) = (a[..n].chunks_exact(4), b[..n].chunks_exact(4));
    let tail = a4.remainder().iter().zip(b4.remainder());
    let sum = a4.zip(b4).fold(0f64, |s, (a, b)| {
        let p = |i: usize| a[i] as f64 * b[i] as f64;
        s + (p(0) + p(1) + p(2) + p(3))
    });
    tail.fold(sum, |s, (&a, &b)| s + a as f64 * b as f64)
}

pub fn dot(a: &[f32], b: &[f32]) -> f64 {
    sum_products(a, b)
}

pub fn energy(x: &[f32]) -> f64 {
    sum_products(x, x)
}

pub fn log2(x: f64) -> f32 {
    (3.32192809488736 * x.log10()) as f32
}

pub fn sigmoid(x: f32) -> f32 {
    (1.0 / (1.0 + (-x as f64).exp())) as f32
}

/// Rounds to the nearest integer, ties to even.
#[inline]
pub fn round(x: f32) -> i32 {
    x.round_ties_even() as i32
}

/// Autocorrelation at the first `out.len()` lags.
pub fn autocorr(out: &mut [f32], x: &[f32]) {
    for (i, o) in out.iter_mut().enumerate() {
        *o = dot(&x[..x.len() - i], &x[i..]) as f32;
    }
}

/// Autocorrelation on a frequency axis warped by `warping`.
pub fn warped_autocorr(out: &mut [f32], x: &[f32], warping: f32) {
    let order = out.len() - 1;
    let w = warping as f64;
    let mut state = [0f64; MAX_LPC + 1];
    let mut corr = [0f64; MAX_LPC + 1];
    for &x in x {
        let x = x as f64;
        let mut t1 = x;
        for i in (0..order).step_by(2) {
            let t2 = state[i] + w * state[i + 1] - w * t1;
            state[i] = t1;
            corr[i] += x * t1;
            t1 = state[i + 1] + w * state[i + 2] - w * t2;
            state[i + 1] = t2;
            corr[i + 1] += x * t2;
        }
        state[order] = t1;
        corr[order] += x * t1;
    }
    for (o, c) in out.iter_mut().zip(corr) {
        *o = c as f32;
    }
}

/// Multiplies a block by the rising or falling half of a sine window.
pub fn sine_window(out: &mut [f32], x: &[f32], rising: bool) {
    let freq = 3.1415926536f32 / (out.len() + 1) as f32;
    let c = 2.0 - freq * freq;
    let (mut s0, mut s1) = if rising { (0.0, freq) } else { (1.0, 0.5 * c) };
    for (o, x) in out.chunks_exact_mut(4).zip(x.chunks_exact(4)) {
        o[0] = x[0] * 0.5 * (s0 + s1);
        o[1] = x[1] * s1;
        s0 = c * s1 - s0;
        o[2] = x[2] * 0.5 * (s1 + s0);
        o[3] = x[3] * s0;
        s1 = c * s0 - s1;
    }
}

/// Reflection coefficients of an autocorrelation; returns the residual energy.
pub fn schur(rc: &mut [f32], ac: &[f32]) -> f32 {
    let order = rc.len();
    let mut c = [[0f64; 2]; MAX_LPC + 1];
    for (c, &a) in c.iter_mut().zip(ac) {
        *c = [a as f64; 2];
    }
    for k in 0..order {
        let r = -c[k + 1][0] / c[0][1].max(1e-9f32 as f64);
        rc[k] = r as f32;
        for n in 0..order - k {
            let (a, b) = (c[n + k + 1][0], c[n][1]);
            c[n + k + 1][0] = a + b * r;
            c[n][1] = b + a * r;
        }
    }
    c[0][1] as f32
}

/// Reflection to prediction coefficients.
pub fn reflection_to_lpc(a: &mut [f32], rc: &[f32]) {
    for (k, &r) in rc.iter().enumerate() {
        for n in 0..k.div_ceil(2) {
            let (x, y) = (a[n], a[k - n - 1]);
            a[n] = x + y * r;
            a[k - n - 1] = y + x * r;
        }
        a[k] = -r;
    }
}

pub fn bwexpand(a: &mut [f32], chirp: f32) {
    let mut c = chirp;
    for a in a {
        *a *= c;
        c *= chirp;
    }
}

/// Prediction residual of `x`. The first `a.len()` outputs are zero.
pub fn lpc_residual(out: &mut [f32], a: &[f32], x: &[f32]) {
    fn run<const N: usize>(out: &mut [f32], a: &[f32], x: &[f32]) {
        let mut rev: [f32; N] = a.try_into().unwrap();
        rev.reverse();
        for (o, w) in out[N..].iter_mut().zip(x.windows(N + 1)) {
            let mut p = w[N - 1] * rev[N - 1];
            for j in (0..N - 1).rev() {
                p += w[j] * rev[j];
            }
            *o = w[N] - p;
        }
        out[..N].fill(0.0);
    }
    let out = &mut out[..x.len()];
    match a.len() {
        6 => run::<6>(out, a, x),
        8 => run::<8>(out, a, x),
        10 => run::<10>(out, a, x),
        12 => run::<12>(out, a, x),
        16 => run::<16>(out, a, x),
        n => unreachable!("LPC order {n}"),
    }
}

/// Burg's method over `blocks` consecutive blocks of `x`, with the prediction
/// gain limited to `1 / min_inv_gain`. Returns the residual energy.
pub fn burg(a: &mut [f32], x: &[f32], min_inv_gain: f32, blocks: usize) -> f32 {
    const COND: f64 = 1e-5f32 as f64;
    let order = a.len();
    let len = x.len() / blocks;
    let min_inv_gain = min_inv_gain as f64;

    let mut c0 = energy(x);
    let mut first = [0f64; MAX_LPC];
    for b in x.chunks_exact(len) {
        for (n, c) in first[..order].iter_mut().enumerate() {
            *c += dot(&b[..len - n - 1], &b[n + 1..]);
        }
    }
    let mut last = first;
    let mut fwd = [0f64; MAX_LPC + 1];
    let mut bwd = [0f64; MAX_LPC + 1];
    fwd[0] = c0 + COND * c0 + 1e-9f32 as f64;
    bwd[0] = fwd[0];
    let mut af = [0f64; MAX_LPC];
    let mut inv_gain = 1f64;
    let mut limited = false;
    for n in 0..order {
        for b in x.chunks_exact(len) {
            let (head, tail) = (b[n], b[len - n - 1]);
            let mut t1 = head as f64;
            let mut t2 = tail as f64;
            for k in 0..n {
                let (p, q) = (b[n - k - 1], b[len - n + k]);
                first[k] -= (head * p) as f64;
                last[k] -= (tail * q) as f64;
                t1 += p as f64 * af[k];
                t2 += q as f64 * af[k];
            }
            for k in 0..=n {
                fwd[k] -= t1 * b[n - k] as f64;
                bwd[k] -= t2 * b[len - n + k - 1] as f64;
            }
        }
        let mut t1 = first[n];
        let mut t2 = last[n];
        for k in 0..n {
            t1 += last[n - k - 1] * af[k];
            t2 += first[n - k - 1] * af[k];
        }
        fwd[n + 1] = t1;
        bwd[n + 1] = t2;
        let mut num = t2;
        let mut nrg_b = bwd[0];
        let mut nrg_f = fwd[0];
        for k in 0..n {
            num += bwd[n - k] * af[k];
            nrg_b += bwd[k + 1] * af[k];
            nrg_f += fwd[k + 1] * af[k];
        }
        let mut rc = -2.0 * num / (nrg_f + nrg_b);
        let g = inv_gain * (1.0 - rc * rc);
        if g <= min_inv_gain {
            rc = (1.0 - min_inv_gain / inv_gain).sqrt();
            if num > 0.0 {
                rc = -rc;
            }
            inv_gain = min_inv_gain;
            limited = true;
        } else {
            inv_gain = g;
        }
        for k in 0..n.div_ceil(2) {
            let (p, q) = (af[k], af[n - k - 1]);
            af[k] = p + rc * q;
            af[n - k - 1] = q + rc * p;
        }
        af[n] = rc;
        if limited {
            break;
        }
        for k in 0..=n + 1 {
            let t = fwd[k];
            fwd[k] += rc * bwd[n + 1 - k];
            bwd[n + 1 - k] += rc * t;
        }
    }
    for (a, f) in a.iter_mut().zip(af) {
        *a = -f as f32;
    }
    if limited {
        for b in x.chunks_exact(len) {
            c0 -= energy(&b[..order]);
        }
        (c0 * inv_gain) as f32
    } else {
        let mut nrg = fwd[0];
        let mut t = 1f64;
        for k in 0..order {
            nrg += fwd[k + 1] * af[k];
            t += af[k] * af[k];
        }
        (nrg - COND * c0 * t) as f32
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn burg_finds_the_resonance() {
        // x[n] = 1.8 cos(w) x[n-1] - 0.81 x[n-2], driven by noise.
        let mut seed = 1u32;
        let (mut y1, mut y2) = (0f32, 0f32);
        let x: Vec<f32> = (0..320)
            .map(|_| {
                seed = seed.wrapping_mul(196_314_165).wrapping_add(907_633_515);
                let y = 1.2 * y1 - 0.81 * y2 + (seed as i32 >> 16) as f32;
                y2 = y1;
                y1 = y;
                y
            })
            .collect();
        let mut a = [0f32; 10];
        let residual = burg(&mut a, &x, 1e-4, 4);
        assert!(
            (a[0] - 1.2).abs() < 0.15 && (a[1] + 0.81).abs() < 0.15,
            "{a:?}"
        );
        assert!((residual as f64) < 0.5 * energy(&x));
    }
}
