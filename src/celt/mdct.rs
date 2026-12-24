//! Inverse MDCT with a low-overlap window (section 4.3.7).

use std::f64::consts::PI;
use std::sync::OnceLock;

/// Samples shared by neighbouring blocks.
pub const OVERLAP: usize = 120;
const MAX_FFT: usize = 480;

#[derive(Clone, Copy, Default)]
struct Cpx {
    re: f32,
    im: f32,
}

impl Cpx {
    fn unit(angle: f64) -> Cpx {
        Cpx {
            re: angle.cos() as f32,
            im: angle.sin() as f32,
        }
    }

    /// Multiplies by `-i`.
    #[inline]
    fn rot(self) -> Cpx {
        Cpx {
            re: self.im,
            im: -self.re,
        }
    }

    #[inline]
    fn scale(self, k: f32) -> Cpx {
        Cpx {
            re: self.re * k,
            im: self.im * k,
        }
    }
}

impl std::ops::Add for Cpx {
    type Output = Cpx;
    #[inline]
    fn add(self, o: Cpx) -> Cpx {
        Cpx {
            re: self.re + o.re,
            im: self.im + o.im,
        }
    }
}

impl std::ops::Sub for Cpx {
    type Output = Cpx;
    #[inline]
    fn sub(self, o: Cpx) -> Cpx {
        Cpx {
            re: self.re - o.re,
            im: self.im - o.im,
        }
    }
}

impl std::ops::Mul for Cpx {
    type Output = Cpx;
    #[inline]
    fn mul(self, o: Cpx) -> Cpx {
        Cpx {
            re: self.re * o.re - self.im * o.im,
            im: self.re * o.im + self.im * o.re,
        }
    }
}

/// Tables for one transform size.
struct Plan {
    radices: &'static [usize],
    /// `exp(-2πi k / fft)`.
    twiddles: Vec<Cpx>,
    /// Pre- and post-rotation factors.
    rotation: Vec<Cpx>,
}

struct Tables {
    /// Block sizes of 120, 240, 480 and 960 samples.
    plans: [Plan; 4],
    window: [f32; OVERLAP],
}

fn tables() -> &'static Tables {
    static TABLES: OnceLock<Tables> = OnceLock::new();
    TABLES.get_or_init(|| {
        const RADICES: [&[usize]; 4] = [&[4, 3, 5], &[4, 2, 3, 5], &[4, 4, 3, 5], &[4, 4, 2, 3, 5]];
        let plan = |lm: usize| {
            let fft = 60 << lm;
            Plan {
                radices: RADICES[lm],
                twiddles: (0..fft)
                    .map(|k| Cpx::unit(-2.0 * PI * k as f64 / fft as f64))
                    .collect(),
                rotation: (0..fft)
                    .map(|k| Cpx::unit(2.0 * PI * (k as f64 + 0.125) / (4 * fft) as f64))
                    .collect(),
            }
        };
        Tables {
            plans: std::array::from_fn(plan),
            window: std::array::from_fn(|i| {
                let s = (PI / 2.0 * (i as f64 + 0.5) / OVERLAP as f64).sin();
                (PI / 2.0 * s * s).sin() as f32
            }),
        }
    })
}

/// Rising half of the window.
pub fn window() -> &'static [f32; OVERLAP] {
    &tables().window
}

#[inline]
fn butterfly<const R: usize>(a: [Cpx; R]) -> [Cpx; R] {
    let mut o = [Cpx::default(); R];
    match R {
        2 => {
            o[0] = a[0] + a[1];
            o[1] = a[0] - a[1];
        }
        3 => {
            const S: f32 = 0.866_025_4;
            let t = a[1] + a[2];
            let m = a[0] - t.scale(0.5);
            let d = (a[1] - a[2]).scale(S).rot();
            o[0] = a[0] + t;
            o[1] = m + d;
            o[2] = m - d;
        }
        4 => {
            let (s, d) = (a[0] + a[2], a[0] - a[2]);
            let (t, e) = (a[1] + a[3], (a[1] - a[3]).rot());
            o[0] = s + t;
            o[1] = d + e;
            o[2] = s - t;
            o[3] = d - e;
        }
        _ => {
            const C1: f32 = 0.309_017;
            const C2: f32 = -0.809_017;
            const S1: f32 = 0.951_056_5;
            const S2: f32 = 0.587_785_25;
            let (t1, t2) = (a[1] + a[4], a[2] + a[3]);
            let (d1, d2) = (a[1] - a[4], a[2] - a[3]);
            let m1 = a[0] + t1.scale(C1) + t2.scale(C2);
            let m2 = a[0] + t1.scale(C2) + t2.scale(C1);
            let e1 = (d1.scale(S1) + d2.scale(S2)).rot();
            let e2 = (d1.scale(S2) - d2.scale(S1)).rot();
            o[0] = a[0] + t1 + t2;
            o[1] = m1 + e1;
            o[2] = m2 + e2;
            o[3] = m2 - e2;
            o[4] = m1 - e1;
        }
    }
    o
}

/// One self-sorting pass; `stride` transforms of the remaining size are
/// interleaved in `x`.
fn pass<const R: usize>(x: &[Cpx], y: &mut [Cpx], tw: &[Cpx], stride: usize) {
    let m = x.len() / (R * stride);
    for (p, out) in y.chunks_exact_mut(R * stride).enumerate() {
        let w: [Cpx; R] = std::array::from_fn(|k| tw[p * k * stride]);
        let src: [&[Cpx]; R] = std::array::from_fn(|k| &x[stride * (p + m * k)..][..stride]);
        let mut parts = out.chunks_exact_mut(stride);
        let dst: [&mut [Cpx]; R] = std::array::from_fn(|_| parts.next().unwrap());
        for q in 0..stride {
            let o = butterfly::<R>(std::array::from_fn(|k| src[k][q]));
            dst[0][q] = o[0];
            for k in 1..R {
                dst[k][q] = o[k] * w[k];
            }
        }
    }
}

/// Unscaled forward FFT. Returns whether the result ended up in `y`.
fn fft(plan: &Plan, x: &mut [Cpx], y: &mut [Cpx]) -> bool {
    let mut stride = 1;
    let mut in_y = false;
    for &r in plan.radices {
        let (src, dst) = if in_y { (&*y, &mut *x) } else { (&*x, &mut *y) };
        match r {
            2 => pass::<2>(src, dst, &plan.twiddles, stride),
            3 => pass::<3>(src, dst, &plan.twiddles, stride),
            4 => pass::<4>(src, dst, &plan.twiddles, stride),
            _ => pass::<5>(src, dst, &plan.twiddles, stride),
        }
        in_y = !in_y;
        stride *= r;
    }
    in_y
}

/// Transforms the `120 << lm` coefficients found every `step` entries of
/// `freq`, and overlap-adds them into `out`.
///
/// The first half of the overlap must hold the tail of the previous block;
/// the call leaves its own tail after the last finished sample.
pub fn inverse(freq: &[f32], step: usize, lm: usize, out: &mut [f32]) {
    let t = tables();
    let plan = &t.plans[lm];
    let n = 120usize << lm;
    let half = n / 2;
    let mut a = [Cpx::default(); MAX_FFT];
    let mut b = [Cpx::default(); MAX_FFT];
    let (a, b) = (&mut a[..half], &mut b[..half]);

    for (i, (z, &w)) in a.iter_mut().zip(&plan.rotation).enumerate() {
        let lo = freq[2 * i * step];
        let hi = freq[(n - 1 - 2 * i) * step];
        z.re = lo * w.re + hi * w.im;
        z.im = hi * w.re - lo * w.im;
    }
    let z = if fft(plan, a, b) { b } else { a };
    let body = &mut out[OVERLAP / 2..][..n];
    for (i, (z, &w)) in z.iter().zip(&plan.rotation).enumerate() {
        body[2 * i] = z.im * w.re - z.re * w.im;
        body[n - 1 - 2 * i] = -z.im * w.im - z.re * w.re;
    }

    // Window the overlap, cancelling the time-domain aliasing.
    let (rise, fall) = out[..OVERLAP].split_at_mut(OVERLAP / 2);
    for (i, (l, r)) in rise.iter_mut().zip(fall.iter_mut().rev()).enumerate() {
        let (w1, w2) = (t.window[i], t.window[OVERLAP - 1 - i]);
        let (prev, cur) = (*l, *r);
        *l = w2 * prev - w1 * cur;
        *r = w1 * prev + w2 * cur;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matches_direct_transform() {
        for lm in 0..4 {
            let n = 120usize << lm;
            let mut seed = 1u32;
            let freq: Vec<f32> = (0..n)
                .map(|_| {
                    seed = super::super::lcg_rand(seed);
                    (seed as i32 >> 16) as f32 / 32768.0
                })
                .collect();
            let mut out = vec![0f32; n + OVERLAP];
            inverse(&freq, 1, lm, &mut out);
            // Past the overlap the output is the plain transform.
            for i in (OVERLAP..n + OVERLAP / 2).step_by(7) {
                let t = (i + n / 2 - OVERLAP / 2) as f64;
                let direct: f64 = (0..n)
                    .map(|k| {
                        let phase = PI / n as f64 * (t + 0.5 + n as f64 / 2.0) * (k as f64 + 0.5);
                        freq[k] as f64 * phase.cos()
                    })
                    .sum();
                let got = out[i] as f64;
                assert!(
                    (got.abs() - direct.abs()).abs() < 1e-3,
                    "{lm} {i}: {got} {direct}"
                );
            }
        }
    }
}
