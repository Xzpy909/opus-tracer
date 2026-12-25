//! Forward FFT and MDCT of the encoder.
//!
//! The order of operations follows the reference encoder rather than the
//! decoder's own FFT, so that both encoders round alike and produce the same
//! packets.

use super::super::mdct::{window, OVERLAP};
use std::f64::consts::PI;
use std::sync::OnceLock;

/// Longest transform.
pub const MAX_FFT: usize = 480;

#[derive(Clone, Copy, Default)]
pub struct Cpx {
    pub re: f32,
    pub im: f32,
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
    /// Pairs of radix and size of the sub-transforms, outermost first.
    factors: &'static [(usize, usize)],
    /// Position of each input after digit reversal.
    order: Vec<u16>,
    /// `cos(2π (i + 1/8) / 4n)` for the pre- and post-rotation.
    trig: Vec<f32>,
}

struct Tables {
    /// FFT sizes of 480, 240, 120 and 60 points.
    plans: [Plan; 4],
    /// `exp(-2πi k / 480)`, shared by all sizes.
    twiddles: Vec<Cpx>,
}

fn digit_reversal(
    factors: &[(usize, usize)],
    at: usize,
    out: &mut [u16],
    offs: usize,
    step: usize,
) {
    let ((radix, m), rest) = (factors[0], &factors[1..]);
    for j in 0..radix {
        if rest.is_empty() {
            out[offs + j * step] = (at + j) as u16;
        } else {
            digit_reversal(rest, at + j * m, out, offs + j * step, step * radix);
        }
    }
}

fn tables() -> &'static Tables {
    static TABLES: OnceLock<Tables> = OnceLock::new();
    TABLES.get_or_init(|| {
        const FACTORS: [&[(usize, usize)]; 4] = [
            &[(5, 96), (3, 32), (4, 8), (2, 4), (4, 1)],
            &[(5, 48), (3, 16), (4, 4), (4, 1)],
            &[(5, 24), (3, 8), (2, 4), (4, 1)],
            &[(5, 12), (3, 4), (4, 1)],
        ];
        Tables {
            plans: std::array::from_fn(|shift| {
                let n = MAX_FFT >> shift;
                let mut order = vec![0; n];
                digit_reversal(FACTORS[shift], 0, &mut order, 0, 1);
                Plan {
                    factors: FACTORS[shift],
                    order,
                    trig: (0..2 * n)
                        .map(|i| (2.0 * PI * (i as f64 + 0.125) / (4 * n) as f64).cos() as f32)
                        .collect(),
                }
            }),
            twiddles: (0..MAX_FFT)
                .map(|i| {
                    let phase = -2.0 * PI * i as f64 / MAX_FFT as f64;
                    Cpx {
                        re: phase.cos() as f32,
                        im: phase.sin() as f32,
                    }
                })
                .collect(),
        }
    })
}

fn radix2(x: &mut [Cpx]) {
    const H: f32 = std::f32::consts::FRAC_1_SQRT_2;
    for x in x.chunks_exact_mut(8) {
        let (a, b) = x.split_at_mut(4);
        let t = [
            b[0],
            Cpx {
                re: (b[1].re + b[1].im) * H,
                im: (b[1].im - b[1].re) * H,
            },
            Cpx {
                re: b[2].im,
                im: -b[2].re,
            },
            Cpx {
                re: (b[3].im - b[3].re) * H,
                im: -(b[3].im + b[3].re) * H,
            },
        ];
        for ((a, b), t) in a.iter_mut().zip(b).zip(t) {
            *b = *a - t;
            *a = *a + t;
        }
    }
}

fn radix3(x: &mut [Cpx], m: usize, tw: &[Cpx], stride: usize) {
    let s = tw[stride * m].im;
    for x in x.chunks_exact_mut(3 * m) {
        let (x0, x) = x.split_at_mut(m);
        let (x1, x2) = x.split_at_mut(m);
        for k in 0..m {
            let t1 = x1[k] * tw[k * stride];
            let t2 = x2[k] * tw[2 * k * stride];
            let sum = t1 + t2;
            let diff = t1 - t2;
            let mid = Cpx {
                re: x0[k].re - sum.re * 0.5,
                im: x0[k].im - sum.im * 0.5,
            };
            let d = Cpx {
                re: diff.re * s,
                im: diff.im * s,
            };
            x0[k] = x0[k] + sum;
            x2[k] = Cpx {
                re: mid.re + d.im,
                im: mid.im - d.re,
            };
            x1[k] = Cpx {
                re: mid.re - d.im,
                im: mid.im + d.re,
            };
        }
    }
}

#[inline]
fn butterfly4(a: Cpx, b: Cpx, c: Cpx, d: Cpx) -> [Cpx; 4] {
    let diff = a - c;
    let a = a + c;
    let sum = b + d;
    let cross = b - d;
    [
        a + sum,
        Cpx {
            re: diff.re + cross.im,
            im: diff.im - cross.re,
        },
        a - sum,
        Cpx {
            re: diff.re - cross.im,
            im: diff.im + cross.re,
        },
    ]
}

fn radix4(x: &mut [Cpx], m: usize, tw: &[Cpx], stride: usize) {
    if m == 1 {
        for x in x.chunks_exact_mut(4) {
            let y = butterfly4(x[0], x[1], x[2], x[3]);
            x.copy_from_slice(&y);
        }
        return;
    }
    for x in x.chunks_exact_mut(4 * m) {
        let (x0, x) = x.split_at_mut(m);
        let (x1, x) = x.split_at_mut(m);
        let (x2, x3) = x.split_at_mut(m);
        for j in 0..m {
            [x0[j], x1[j], x2[j], x3[j]] = butterfly4(
                x0[j],
                x1[j] * tw[j * stride],
                x2[j] * tw[2 * j * stride],
                x3[j] * tw[3 * j * stride],
            );
        }
    }
}

fn radix5(x: &mut [Cpx], m: usize, tw: &[Cpx], stride: usize) {
    let (ya, yb) = (tw[stride * m], tw[2 * stride * m]);
    for x in x.chunks_exact_mut(5 * m) {
        let (x0, x) = x.split_at_mut(m);
        let (x1, x) = x.split_at_mut(m);
        let (x2, x) = x.split_at_mut(m);
        let (x3, x4) = x.split_at_mut(m);
        for u in 0..m {
            let s0 = x0[u];
            let s1 = x1[u] * tw[u * stride];
            let s2 = x2[u] * tw[2 * u * stride];
            let s3 = x3[u] * tw[3 * u * stride];
            let s4 = x4[u] * tw[4 * u * stride];
            let (s7, s10) = (s1 + s4, s1 - s4);
            let (s8, s9) = (s2 + s3, s2 - s3);
            x0[u] = Cpx {
                re: s0.re + (s7.re + s8.re),
                im: s0.im + (s7.im + s8.im),
            };
            let s5 = Cpx {
                re: s0.re + (s7.re * ya.re + s8.re * yb.re),
                im: s0.im + (s7.im * ya.re + s8.im * yb.re),
            };
            let s6 = Cpx {
                re: s10.im * ya.im + s9.im * yb.im,
                im: -(s10.re * ya.im + s9.re * yb.im),
            };
            x1[u] = s5 - s6;
            x4[u] = s5 + s6;
            let s11 = Cpx {
                re: s0.re + (s7.re * yb.re + s8.re * ya.re),
                im: s0.im + (s7.im * yb.re + s8.im * ya.re),
            };
            let s12 = Cpx {
                re: s9.im * ya.im - s10.im * yb.im,
                im: s10.re * yb.im - s9.re * ya.im,
            };
            x2[u] = s11 + s12;
            x3[u] = s11 - s12;
        }
    }
}

/// Transforms digit-reversed input in place.
fn run(plan: &Plan, twiddles: &[Cpx], x: &mut [Cpx]) {
    for &(radix, m) in plan.factors.iter().rev() {
        let stride = MAX_FFT / (radix * m);
        match radix {
            2 => radix2(x),
            3 => radix3(x, m, twiddles, stride),
            4 => radix4(x, m, twiddles, stride),
            _ => radix5(x, m, twiddles, stride),
        }
    }
}

/// Forward FFT of 480 points, scaled by 1/480.
pub fn fft480(x: &[Cpx; MAX_FFT]) -> [Cpx; MAX_FFT] {
    let t = tables();
    let plan = &t.plans[0];
    let scale = 1.0 / MAX_FFT as f32;
    let mut out = [Cpx::default(); MAX_FFT];
    for (x, &at) in x.iter().zip(&plan.order) {
        out[at as usize] = Cpx {
            re: scale * x.re,
            im: scale * x.im,
        };
    }
    run(plan, &t.twiddles, &mut out);
    out
}

/// Forward MDCT of a block of `120 << lm` samples. `x` holds the block and
/// the overlap that follows it. Coefficients go to every `step`th entry of
/// `out`.
pub fn mdct(x: &[f32], out: &mut [f32], lm: usize, step: usize) {
    let t = tables();
    let plan = &t.plans[3 - lm];
    let n2 = 120usize << lm;
    let n4 = n2 / 2;
    let w = window();
    const Q: usize = OVERLAP / 4;
    let half = OVERLAP / 2;

    // Window, and fold the overlapping parts onto the block.
    let mut z = [Cpx::default(); MAX_FFT];
    let z = &mut z[..n4];
    let scale = 1.0 / n4 as f32;
    let (cos, sin) = plan.trig.split_at(n4);
    for i in 0..n4 {
        let (up, down) = (half + 2 * i, n2 - 1 + half - 2 * i);
        let (re, im) = if i < Q {
            let (w1, w2) = (w[half + 2 * i], w[half - 1 - 2 * i]);
            (
                w2 * x[up + n2] + w1 * x[down],
                w1 * x[up] - w2 * x[down - n2],
            )
        } else if i < n4 - Q {
            (x[down], x[up])
        } else {
            let k = 2 * (i - (n4 - Q));
            let (w1, w2) = (w[k], w[OVERLAP - 1 - k]);
            (
                -(w1 * x[up - n2]) + w2 * x[down],
                w2 * x[up] + w1 * x[down + n2],
            )
        };
        let (c, s) = (cos[i], sin[i]);
        z[plan.order[i] as usize] = Cpx {
            re: scale * (re * c - im * s),
            im: scale * (im * c + re * s),
        };
    }
    run(plan, &t.twiddles, z);
    for (i, z) in z.iter().enumerate() {
        let (c, s) = (cos[i], sin[i]);
        out[2 * i * step] = z.im * s - z.re * c;
        out[(n2 - 1 - 2 * i) * step] = z.re * s + z.im * c;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matches_direct_transforms() {
        let mut seed = 1u32;
        let mut next = || {
            seed = super::super::super::lcg_rand(seed);
            (seed as i32 >> 16) as f32 / 32768.0
        };
        let x: [Cpx; MAX_FFT] = std::array::from_fn(|_| Cpx {
            re: next(),
            im: next(),
        });
        let y = fft480(&x);
        for k in (0..MAX_FFT).step_by(7) {
            let (mut re, mut im) = (0f64, 0f64);
            for (n, x) in x.iter().enumerate() {
                let (s, c) = (-2.0 * PI * (k * n) as f64 / 480.0).sin_cos();
                re += x.re as f64 * c - x.im as f64 * s;
                im += x.re as f64 * s + x.im as f64 * c;
            }
            assert!((y[k].re as f64 - re / 480.0).abs() < 1e-6);
            assert!((y[k].im as f64 - im / 480.0).abs() < 1e-6);
        }

        for lm in 0..4 {
            let n = 120usize << lm;
            let x: Vec<f32> = (0..n + OVERLAP).map(|_| next()).collect();
            let mut out = vec![0f32; n];
            mdct(&x, &mut out, lm, 1);
            for k in (0..n).step_by(11) {
                let direct: f64 = x
                    .iter()
                    .enumerate()
                    .map(|(i, &x)| {
                        let w = window()[i.min(n + OVERLAP - 1 - i).min(OVERLAP - 1)] as f64;
                        let t = (i + n / 2 - OVERLAP / 2) as f64;
                        let phase = PI / n as f64 * (t + 0.5 + n as f64 / 2.0);
                        w * x as f64 * (phase * (k as f64 + 0.5)).cos()
                    })
                    .sum::<f64>()
                    * 2.0
                    / n as f64;
                let got = out[k] as f64;
                assert!(
                    (got.abs() - direct.abs()).abs() < 1e-5,
                    "{lm} {k}: {got} {direct}"
                );
            }
        }
    }
}
