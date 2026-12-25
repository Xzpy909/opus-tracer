//! Quantization of the subframe gains.

use super::super::channel::gain_q16;
use super::super::math::*;

/// Quantizes gains in place to their decoded values and returns the indices.
/// `prev` carries the last index over between frames.
pub fn quantize(gains_q16: &mut [i32], prev: &mut i32, conditional: bool) -> [i32; 4] {
    const LEVELS: i32 = 64;
    const MIN_DELTA: i32 = -4;
    const MAX_DELTA: i32 = 36;
    let mut out = [0; 4];
    for (k, (g, out)) in gains_q16.iter_mut().zip(&mut out).enumerate() {
        let mut ix = smulwb(2251, lin2log(*g) - 2090);
        // Round towards the previous gain.
        if ix < *prev {
            ix += 1;
        }
        ix = ix.clamp(0, LEVELS - 1);
        if k == 0 && !conditional {
            ix = ix.max(*prev + MIN_DELTA);
            *prev = ix;
            *out = ix;
        } else {
            // Large increases use a doubled step.
            let threshold = 2 * MAX_DELTA - LEVELS + *prev;
            let mut delta = ix - *prev;
            if delta > threshold {
                delta = threshold + ((delta - threshold + 1) >> 1);
            }
            delta = delta.clamp(MIN_DELTA, MAX_DELTA);
            *prev += if delta > threshold {
                2 * delta - threshold
            } else {
                delta
            };
            *prev = (*prev).min(LEVELS - 1);
            *out = delta - MIN_DELTA;
        }
        *g = gain_q16(*prev);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::super::super::channel::dequantize_gains;
    use super::*;

    #[test]
    fn indices_decode_to_the_same_gains() {
        let (mut enc_prev, mut dec_prev) = (10, 10);
        let mut seed = 7;
        for frame in 0..500 {
            let mut gains = [0; 4];
            for g in &mut gains {
                seed = next_rand(seed);
                *g = (1 << 16) + (seed as u32 >> (1 + frame % 12)) as i32 / 2;
            }
            let conditional = frame % 3 != 0;
            let ix = quantize(&mut gains, &mut enc_prev, conditional);
            let mut decoded = [0; 4];
            dequantize_gains(&mut decoded, &ix, &mut dec_prev, conditional);
            assert_eq!(gains, decoded);
        }
    }
}
