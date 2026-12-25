//! Band energy quantization (section 5.3.2).

use super::super::alloc::{Allocation, MAX_FINE_BITS};
use super::super::energy::{Energies, BETA, BETA_INTRA, PRED, SMALL_ICDF};
use super::super::tables::E_PROB_MODEL;
use super::super::{NB_BANDS, SILENCE};
use crate::range_encoder::RangeEncoder;
use std::ops::Range;

/// Codes `value`, or the closest value that can be coded, and returns it.
fn laplace(enc: &mut RangeEncoder, value: i32, fs0: u32, decay: u32) -> i32 {
    if value == 0 {
        enc.encode(0, fs0, 1 << 15);
        return 0;
    }
    let negative = value < 0;
    let mag = value.abs();
    let mut coded = mag;
    let mut fl = fs0;
    let mut fs = ((32768 - 32 - fs0) * (16384 - decay)) >> 15;
    let mut i = 1;
    while fs > 0 && i < mag {
        fs *= 2;
        fl += fs + 2;
        fs = (fs * decay) >> 15;
        i += 1;
    }
    if fs == 0 {
        // Everything this far out has the minimum probability.
        let max = (32768 - fl as i32 + negative as i32) >> 1;
        let di = (mag - i).min(max - 1);
        fl += (2 * di + !negative as i32) as u32;
        fs = (32768 - fl).min(1);
        coded = i + di;
    } else {
        fs += 1;
        if !negative {
            fl += fs;
        }
    }
    enc.encode(fl, fl + fs, 1 << 15);
    if negative {
        -coded
    } else {
        coded
    }
}

/// Settings of the coarse quantizer that hold for a whole frame.
pub struct CoarseParams {
    pub start: usize,
    pub end: usize,
    pub channels: usize,
    pub lm: usize,
    /// Size of the frame in bits.
    pub budget: i32,
    pub available_bytes: usize,
    pub force_intra: bool,
    /// Try both ways of predicting and keep the cheaper one.
    pub two_pass: bool,
    pub loss_rate: i32,
    pub lfe: bool,
}

/// Quantizes to whole steps of 6 dB. Returns how far the result had to be
/// moved away from the ideal one to fit.
fn coarse_pass(
    enc: &mut RangeEncoder,
    p: &CoarseParams,
    target: &Energies,
    old: &mut Energies,
    error: &mut Energies,
    intra: bool,
    max_decay: f32,
) -> i32 {
    if enc.tell() + 3 <= p.budget {
        enc.bit_logp(intra, 3);
    }
    let (coef, beta) = if intra {
        (0.0, BETA_INTRA)
    } else {
        (PRED[p.lm], BETA[p.lm])
    };
    let model = &E_PROB_MODEL[2 * p.lm + intra as usize];
    let mut badness = 0;
    let mut prev = [0f32; 2];
    for i in p.start..p.end {
        for c in 0..p.channels {
            let x = target[c][i];
            let old_e = old[c][i].max(-9.0);
            let f = x - coef * old_e - prev[c];
            let mut q = (0.5 + f).floor() as i32;
            // Do not let the energy drop so fast that a lost packet hurts.
            let bound = old[c][i].max(SILENCE) - max_decay;
            if q < 0 && x < bound {
                q = (q + (bound - x) as i32).min(0);
            }
            let ideal = q;
            let left = p.budget - enc.tell();
            let spare = left - 3 * (p.channels * (p.end - i)) as i32;
            if i != p.start && spare < 30 {
                if spare < 24 {
                    q = q.min(1);
                }
                if spare < 16 {
                    q = q.max(-1);
                }
            }
            if p.lfe && i >= 2 {
                q = q.min(0);
            }
            if left >= 15 {
                q = laplace(
                    enc,
                    q,
                    (model[2 * i] as u32) << 7,
                    (model[2 * i + 1] as u32) << 6,
                );
            } else if left >= 2 {
                q = q.clamp(-1, 1);
                enc.icdf(((2 * q) ^ -((q < 0) as i32)) as usize, &SMALL_ICDF, 2);
            } else if left >= 1 {
                q = q.min(0);
                enc.bit_logp(q != 0, 1);
            } else {
                q = -1;
            }
            error[c][i] = f - q as f32;
            badness += (ideal - q).abs();
            let q = q as f32;
            old[c][i] = coef * old_e + prev[c] + q;
            prev[c] = prev[c] + q - beta * q;
        }
    }
    if p.lfe {
        0
    } else {
        badness
    }
}

/// Codes `target`, updating `old` to the quantized energies and `error` to
/// what is missing. `delayed_intra` tracks how much a decoder that lost
/// packets would be off.
pub fn code_coarse(
    enc: &mut RangeEncoder,
    p: &CoarseParams,
    target: &Energies,
    old: &mut Energies,
    error: &mut Energies,
    delayed_intra: &mut f32,
) {
    let bands = p.end - p.start;
    let c = p.channels;
    let mut two_pass = p.two_pass;
    let mut intra = p.force_intra
        || (!two_pass && *delayed_intra > (2 * c * bands) as f32 && p.available_bytes > bands * c);
    let intra_bias =
        (p.budget as f32 * *delayed_intra * p.loss_rate as f32 / (c * 512) as f32) as i32;
    let mut distortion = 0f32;
    for (new, old) in target.iter().zip(old.iter()).take(c) {
        for i in p.start..p.end {
            let d = new[i] - old[i];
            distortion += d * d;
        }
    }
    let distortion = distortion.min(200.0);

    if enc.tell() + 3 > p.budget {
        two_pass = false;
        intra = false;
    }
    let mut max_decay = 16.0;
    if bands > 10 {
        max_decay = f32::min(max_decay, 0.125 * p.available_bytes as f32);
    }
    if p.lfe {
        max_decay = 3.0;
    }

    let start = enc.clone();
    let mut old_intra = *old;
    let mut error_intra = *error;
    let mut bad_intra = 0;
    if two_pass || intra {
        bad_intra = coarse_pass(
            enc,
            p,
            target,
            &mut old_intra,
            &mut error_intra,
            true,
            max_decay,
        );
    }
    if !intra {
        let intra_enc = std::mem::replace(enc, start);
        let bad = coarse_pass(enc, p, target, old, error, false, max_decay);
        if two_pass
            && (bad_intra < bad
                || (bad_intra == bad && enc.tell_frac() + intra_bias > intra_enc.tell_frac()))
        {
            *enc = intra_enc;
            intra = true;
        }
    }
    if intra {
        *old = old_intra;
        *error = error_intra;
        *delayed_intra = distortion;
    } else {
        *delayed_intra = PRED[p.lm] * PRED[p.lm] * *delayed_intra + distortion;
    }
}

/// Refines the energies by the number of bits the allocation gives them.
pub fn code_fine(
    enc: &mut RangeEncoder,
    old: &mut Energies,
    error: &mut Energies,
    bands: Range<usize>,
    channels: usize,
    fine: &[i32; NB_BANDS],
) {
    for i in bands {
        let bits = fine[i];
        if bits <= 0 {
            continue;
        }
        let steps = 1 << bits;
        for c in 0..channels {
            let q = (((error[c][i] + 0.5) * steps as f32).floor() as i32).clamp(0, steps - 1);
            enc.bits(q as u32, bits as u32);
            let offset = (q as f32 + 0.5) * (1 << (14 - bits)) as f32 * (1.0 / 16384.0) - 0.5;
            old[c][i] += offset;
            error[c][i] -= offset;
        }
    }
}

/// Spends the bits left at the end of the frame on extra fine precision.
pub fn code_final(
    enc: &mut RangeEncoder,
    old: &mut Energies,
    error: &mut Energies,
    bands: Range<usize>,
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
            for c in 0..channels {
                let up = error[c][i] >= 0.0;
                enc.bits(up as u32, 1);
                let offset = (up as i32 as f32 - 0.5)
                    * (1 << (14 - alloc.fine[i] - 1)) as f32
                    * (1.0 / 16384.0);
                old[c][i] += offset;
                error[c][i] -= offset;
                bits_left -= 1;
            }
        }
    }
}
