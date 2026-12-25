//! Pyramid vector quantizer search and coding (section 5.3.4).

use super::super::pvq::{pvq_u, MAX_N};
use super::super::Spread;
use crate::range_encoder::RangeEncoder;

/// Rank of `y`, whose magnitudes add up to `k`, among all such vectors.
fn code_pulses(enc: &mut RangeEncoder, y: &[i32], k: usize) {
    let n = y.len();
    let mut index = (y[n - 1] < 0) as u32;
    let mut sum = y[n - 1].unsigned_abs() as usize;
    for j in (0..n - 1).rev() {
        index += pvq_u(n - j, sum);
        sum += y[j].unsigned_abs() as usize;
        if y[j] < 0 {
            index += pvq_u(n - j, sum + 1);
        }
    }
    enc.uint(index, pvq_u(n, k) + pvq_u(n, k + 1));
}

fn rotate(x: &mut [f32], stride: usize, c: f32, s: f32) {
    let len = x.len();
    let mut step = |i: usize| {
        let (a, b) = (x[i], x[i + stride]);
        x[i + stride] = c * b + s * a;
        x[i] = c * a + -s * b;
    };
    for i in 0..len - stride {
        step(i);
    }
    for i in (0..len.saturating_sub(2 * stride)).rev() {
        step(i);
    }
}

/// Spreading rotation (4.3.4.3), or its inverse.
fn spread_energy(x: &mut [f32], blocks: usize, k: usize, spread: Spread, inverse: bool) {
    let len = x.len();
    let factor = match spread {
        Spread::None => return,
        Spread::Light => 15,
        Spread::Normal => 10,
        Spread::Aggressive => 5,
    };
    if 2 * k >= len {
        return;
    }
    let cos = |v: f32| ((0.5f32 * std::f32::consts::PI * v) as f64).cos() as f32;
    let gain = len as f32 / (len + factor * k) as f32;
    let theta = 0.5 * (gain * gain);
    let (c, s) = (cos(theta), cos(1.0 - theta));

    let mut stride2 = 0;
    if len >= 8 * blocks {
        stride2 = 1;
        while (stride2 * stride2 + stride2) * blocks + (blocks >> 2) < len {
            stride2 += 1;
        }
    }
    for block in x.chunks_exact_mut(len / blocks) {
        if inverse {
            if stride2 > 0 {
                rotate(block, stride2, s, c);
            }
            rotate(block, 1, c, s);
        } else {
            rotate(block, 1, c, -s);
            if stride2 > 0 {
                rotate(block, stride2, s, -c);
            }
        }
    }
}

/// Finds the vector of `k` pulses closest in direction to `x`, returning its
/// squared norm. `x` loses its signs.
fn search(x: &mut [f32], out: &mut [i32], k: usize) -> f32 {
    let n = x.len();
    let mut negative = [false; MAX_N];
    let mut y = [0f32; MAX_N];
    let y = &mut y[..n];
    let out = &mut out[..n];
    out.fill(0);
    for (x, s) in x.iter_mut().zip(&mut negative) {
        *s = *x < 0.0;
        *x = x.abs();
    }
    // `y` holds twice the pulses, which is what the update below needs.
    let (mut xy, mut yy) = (0f32, 0f32);
    let mut left = k as i32;

    // With many pulses, start from a projection onto the pyramid.
    if k > n / 2 {
        let mut sum = x.iter().fold(0f32, |s, v| s + v);
        if !(sum > 1e-15 && sum < 64.0) {
            x.fill(0.0);
            x[0] = 1.0;
            sum = 1.0;
        }
        let scale = (k as f32 + 0.8) * (1.0 / sum);
        for ((o, y), &x) in out.iter_mut().zip(y.iter_mut()).zip(&*x) {
            *o = (scale * x).floor() as i32;
            *y = *o as f32;
            yy += *y * *y;
            xy += x * *y;
            *y *= 2.0;
            left -= *o;
        }
    }
    if left > n as i32 + 3 {
        // Only happens on silence.
        let extra = left as f32;
        yy += extra * extra;
        yy += extra * y[0];
        out[0] += left;
        left = 0;
    }
    for _ in 0..left {
        yy += 1.0;
        let mut best = 0;
        let mut best_num = (xy + x[0]) * (xy + x[0]);
        let mut best_den = yy + y[0];
        for (j, (&x, &y)) in x.iter().zip(&*y).enumerate().skip(1) {
            let r = xy + x;
            let num = r * r;
            let den = yy + y;
            if best_den * num > den * best_num {
                best_den = den;
                best_num = num;
                best = j;
            }
        }
        xy += x[best];
        yy += y[best];
        y[best] += 2.0;
        out[best] += 1;
    }
    for (o, &s) in out.iter_mut().zip(&negative) {
        if s {
            *o = -*o;
        }
    }
    yy
}

/// Codes the shape of `x` with `k` pulses. With `resynth`, `x` becomes what
/// the decoder will see, scaled by `gain`. Returns a mask of the `blocks`
/// interleaved short blocks that received any pulse.
pub fn code_shape(
    enc: &mut RangeEncoder,
    x: &mut [f32],
    k: usize,
    spread: Spread,
    blocks: usize,
    gain: f32,
    resynth: bool,
) -> u32 {
    let mut y = [0i32; MAX_N];
    let y = &mut y[..x.len()];
    spread_energy(x, blocks, k, spread, false);
    let norm = search(x, y, k);
    code_pulses(enc, y, k);
    if resynth {
        let g = 1.0 / norm.sqrt() * gain;
        for (x, &y) in x.iter_mut().zip(&*y) {
            *x = g * y as f32;
        }
        spread_energy(x, blocks, k, spread, true);
    }
    if blocks <= 1 {
        return 1;
    }
    y.chunks_exact(y.len() / blocks)
        .enumerate()
        .fold(0, |m, (i, b)| m | ((b.iter().any(|&v| v != 0) as u32) << i))
}

#[cfg(test)]
mod tests {
    use super::super::super::pvq::decode_shape;
    use super::*;
    use crate::range::RangeDecoder;

    #[test]
    fn decoder_sees_the_same_shape() {
        let mut seed = 3u32;
        // Sizes with fewer than 2^32 vectors.
        for (n, most) in [(2, 30), (3, 30), (8, 9), (16, 5), (44, 5), (176, 2)] {
            for k in [1, 2, 5, 9, 30] {
                if k > most {
                    continue;
                }
                let mut x: Vec<f32> = (0..n)
                    .map(|_| {
                        seed = super::super::super::lcg_rand(seed);
                        (seed as i32 >> 16) as f32 / 32768.0
                    })
                    .collect();
                let norm = x.iter().map(|v| v * v).sum::<f32>().sqrt();
                x.iter_mut().for_each(|v| *v /= norm);
                let orig = x.clone();
                let mut enc = RangeEncoder::new(100);
                let mask = code_shape(&mut enc, &mut x, k, Spread::Normal, 1, 1.0, true);
                enc.finish();
                let mut y = vec![0f32; n];
                let mut dec = RangeDecoder::new(enc.bytes());
                assert_eq!(
                    decode_shape(&mut dec, &mut y, k, Spread::Normal, 1, 1.0),
                    mask
                );
                for (x, y) in x.iter().zip(&y) {
                    assert!((x - y).abs() < 1e-5);
                }
                if 2 * k >= n {
                    let corr: f32 = orig.iter().zip(&y).map(|(a, b)| a * b).sum();
                    assert!(corr > 0.8, "{n} {k}: {corr}");
                }
            }
        }
    }
}
