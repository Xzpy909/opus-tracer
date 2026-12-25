//! Pyramid vector quantizer decoding (section 4.3.4).

use super::Spread;
use crate::range::RangeDecoder;

/// Largest number of coefficients in one codeword.
pub const MAX_N: usize = 176;
const ROWS: usize = 15;
const COLS: usize = MAX_N + 2;

/// `U(n, k)` from section 4.3.4.2, stored for the smaller argument first.
/// Entries that overflow 32 bits saturate and are never used.
static PVQ_U: [[u32; COLS]; ROWS] = {
    let mut u = [[0u32; COLS]; ROWS];
    u[0][0] = 1;
    let mut n = 1;
    while n < ROWS {
        let mut k = 1;
        while k < COLS {
            u[n][k] = u[n - 1][k]
                .saturating_add(u[n][k - 1])
                .saturating_add(u[n - 1][k - 1]);
            k += 1;
        }
        n += 1;
    }
    u
};

pub fn pvq_u(n: usize, k: usize) -> u32 {
    PVQ_U[n.min(k)][n.max(k)]
}

/// Decodes a vector of `k` pulses into `y`, returning its squared norm.
fn decode_pulses(rd: &mut RangeDecoder, y: &mut [i32], mut k: usize) -> i32 {
    let len = y.len();
    let mut index = rd.uint(pvq_u(len, k) + pvq_u(len, k + 1));
    let mut norm = 0;
    for (i, v) in y.iter_mut().enumerate() {
        let n = len - i;
        let half = pvq_u(n, k + 1);
        let negative = index >= half;
        if negative {
            index -= half;
        }
        let before = k;
        let mut u = pvq_u(n, k);
        while u > index {
            k -= 1;
            u = pvq_u(n, k);
        }
        index -= u;
        let mag = (before - k) as i32;
        *v = if negative { -mag } else { mag };
        norm += mag * mag;
    }
    norm
}

fn rotate(x: &mut [f32], stride: usize, c: f32, s: f32) {
    let len = x.len();
    let mut step = |i: usize| {
        let (a, b) = (x[i], x[i + stride]);
        x[i + stride] = c * b + s * a;
        x[i] = c * a - s * b;
    };
    for i in 0..len - stride {
        step(i);
    }
    for i in (0..len.saturating_sub(2 * stride)).rev() {
        step(i);
    }
}

/// Undoes the spreading rotation (4.3.4.3).
fn unspread(x: &mut [f32], stride: usize, k: usize, spread: Spread) {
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
    let gain = len as f32 / (len + factor * k) as f32;
    let theta = std::f32::consts::FRAC_PI_4 * gain * gain;
    let (s, c) = theta.sin_cos();

    let mut stride2 = 0;
    if len >= 8 * stride {
        stride2 = 1;
        while (stride2 * stride2 + stride2) * stride + (stride >> 2) < len {
            stride2 += 1;
        }
    }
    for block in x.chunks_exact_mut(len / stride) {
        if stride2 > 0 {
            rotate(block, stride2, s, c);
        }
        rotate(block, 1, c, s);
    }
}

/// Decodes one unit-norm codeword scaled by `gain`. Returns a mask of the
/// `blocks` interleaved short blocks that received any pulse.
pub fn decode_shape(
    rd: &mut RangeDecoder,
    x: &mut [f32],
    k: usize,
    spread: Spread,
    blocks: usize,
    gain: f32,
) -> u32 {
    let mut y = [0i32; MAX_N];
    let y = &mut y[..x.len()];
    let norm = decode_pulses(rd, y, k);
    let g = gain / (norm as f32).sqrt();
    for (x, &y) in x.iter_mut().zip(&*y) {
        *x = g * y as f32;
    }
    unspread(x, blocks, k, spread);
    if blocks <= 1 {
        return 1;
    }
    y.chunks_exact(y.len() / blocks)
        .enumerate()
        .fold(0, |m, (i, b)| m | ((b.iter().any(|&v| v != 0) as u32) << i))
}

/// Scales `x` to the norm `gain`.
pub fn renormalise(x: &mut [f32], gain: f32) {
    let energy = 1e-15 + x.iter().map(|v| v * v).sum::<f32>();
    let g = gain / energy.sqrt();
    x.iter_mut().for_each(|v| *v *= g);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn codebook_sizes() {
        let v = |n, k| pvq_u(n, k) + pvq_u(n, k + 1);
        assert_eq!(v(2, 1), 4);
        assert_eq!(v(3, 2), 18);
        assert_eq!(v(4, 4), 192);
        assert_eq!(v(176, 1), 352);
    }
}
