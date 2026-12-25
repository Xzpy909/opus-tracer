//! Band energy decoding (section 4.3.2). Energies are log2 amplitudes.

use super::alloc::{Allocation, MAX_FINE_BITS};
use super::tables::E_PROB_MODEL;
use super::NB_BANDS;
use crate::range::RangeDecoder;

pub type Energies = [[f32; NB_BANDS]; 2];

/// Weight of the previous frame when predicting energies, per frame size.
pub const PRED: [f32; 4] = [
    29440.0 / 32768.0,
    26112.0 / 32768.0,
    21248.0 / 32768.0,
    16384.0 / 32768.0,
];
/// Decay of the prediction from the band below, per frame size.
pub const BETA: [f32; 4] = [
    30147.0 / 32768.0,
    22282.0 / 32768.0,
    12124.0 / 32768.0,
    6554.0 / 32768.0,
];
pub const BETA_INTRA: f32 = 4915.0 / 32768.0;
/// Shape of the symbol used when fewer than 15 bits are left.
pub const SMALL_ICDF: [u8; 3] = [2, 1, 0];

/// Two-sided geometric distribution with a guaranteed minimum probability.
fn laplace(rd: &mut RangeDecoder, fs0: u32, decay: u32) -> i32 {
    let fm = rd.decode(1 << 15);
    let mut fl = 0;
    let mut fs = fs0;
    let mut val = 0i32;
    if fm >= fs {
        val = 1;
        fl = fs;
        fs = (((32768 - 32 - fs) * (16384 - decay)) >> 15) + 1;
        while fs > 1 && fm >= fl + 2 * fs {
            fs *= 2;
            fl += fs;
            fs = (((fs - 2) * decay) >> 15) + 1;
            val += 1;
        }
        if fs <= 1 {
            let steps = (fm - fl) >> 1;
            val += steps as i32;
            fl += 2 * steps;
        }
        if fm < fl + fs {
            val = -val;
        } else {
            fl += fs;
        }
    }
    rd.update(fl, (fl + fs).min(1 << 15), 1 << 15);
    val
}

pub fn read_coarse(
    rd: &mut RangeDecoder,
    e: &mut Energies,
    bands: std::ops::Range<usize>,
    channels: usize,
    lm: usize,
    intra: bool,
) {
    let (coef, beta) = if intra {
        (0.0, BETA_INTRA)
    } else {
        (PRED[lm], BETA[lm])
    };
    let model = &E_PROB_MODEL[2 * lm + intra as usize];
    let budget = rd.storage() as i32 * 8;
    let mut prev = [0f32; 2];
    for i in bands {
        for c in 0..channels {
            let left = budget - rd.tell();
            let q = if left >= 15 {
                laplace(
                    rd,
                    (model[2 * i] as u32) << 7,
                    (model[2 * i + 1] as u32) << 6,
                )
            } else if left >= 2 {
                let s = rd.icdf(&SMALL_ICDF, 2) as i32;
                (s >> 1) ^ -(s & 1)
            } else if left >= 1 {
                -(rd.bit_logp(1) as i32)
            } else {
                -1
            } as f32;
            e[c][i] = coef * e[c][i].max(-9.0) + prev[c] + q;
            prev[c] += q - beta * q;
        }
    }
}

pub fn read_fine(
    rd: &mut RangeDecoder,
    e: &mut Energies,
    bands: std::ops::Range<usize>,
    channels: usize,
    fine: &[i32; NB_BANDS],
) {
    for i in bands {
        if fine[i] > 0 {
            for e in &mut e[..channels] {
                let q = rd.bits(fine[i] as u32) as f32;
                e[i] += (q + 0.5) / (1 << fine[i]) as f32 - 0.5;
            }
        }
    }
}

/// Spends the bits left at the end of the frame on extra fine precision.
pub fn read_final(
    rd: &mut RangeDecoder,
    e: &mut Energies,
    bands: std::ops::Range<usize>,
    channels: usize,
    alloc: &Allocation,
    mut bits_left: i32,
) {
    for low_priority in [false, true] {
        for i in bands.clone() {
            if bits_left < channels as i32 {
                break;
            }
            if alloc.fine[i] >= MAX_FINE_BITS || alloc.low_priority[i] != low_priority {
                continue;
            }
            for e in &mut e[..channels] {
                let q = rd.bits(1) as f32;
                e[i] += (q - 0.5) / (2 << alloc.fine[i]) as f32;
                bits_left -= 1;
            }
        }
    }
}
