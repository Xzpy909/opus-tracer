//! Parsing of side information and excitation pulses (sections 4.2.7.3 to
//! 4.2.7.8).

use super::nlsf::{Codebook, NlsfIndices};
use super::tables::*;
use super::{CondCoding, SignalType, MAX_FRAME_LENGTH, MAX_SUBFR};
use crate::range::RangeDecoder;

/// Everything coded for a SILK frame ahead of its excitation.
#[derive(Clone, Copy, Default)]
pub struct Indices {
    pub signal_type: SignalType,
    pub quant_offset: usize,
    pub gains: [i32; MAX_SUBFR],
    pub nlsf: NlsfIndices,
    pub nlsf_interp_q2: i32,
    pub lag: i32,
    pub contour: usize,
    pub periodicity: usize,
    pub ltp: [usize; MAX_SUBFR],
    pub ltp_scale: usize,
    pub seed: i32,
}

/// Parsing context carried between frames of one channel.
#[derive(Clone, Copy, Default)]
pub struct PrevCoded {
    pub signal_type: SignalType,
    pub lag: i32,
}

pub fn read_indices(
    rd: &mut RangeDecoder,
    prev: &mut PrevCoded,
    cb: &Codebook,
    fs_khz: usize,
    nb_subfr: usize,
    active: bool,
    cond: CondCoding,
) -> Indices {
    let mut ix = Indices::default();

    let ty = if active {
        rd.icdf(&TYPE_OFFSET_VAD_ICDF, 8) + 2
    } else {
        rd.icdf(&TYPE_OFFSET_NO_VAD_ICDF, 8)
    };
    ix.signal_type = match ty >> 1 {
        0 => SignalType::Inactive,
        1 => SignalType::Unvoiced,
        _ => SignalType::Voiced,
    };
    ix.quant_offset = ty & 1;

    let conditional = cond == CondCoding::Conditional;
    ix.gains[0] = if conditional {
        rd.icdf(&DELTA_GAIN_ICDF, 8) as i32
    } else {
        let msb = rd.icdf(&GAIN_ICDF[ix.signal_type as usize], 8) as i32;
        (msb << 3) + rd.icdf(&UNIFORM8_ICDF, 8) as i32
    };
    for g in &mut ix.gains[1..nb_subfr] {
        *g = rd.icdf(&DELTA_GAIN_ICDF, 8) as i32;
    }

    let voiced = ix.signal_type == SignalType::Voiced;
    ix.nlsf = cb.read_indices(rd, voiced);
    ix.nlsf_interp_q2 = if nb_subfr == MAX_SUBFR {
        rd.icdf(&NLSF_INTERP_ICDF, 8) as i32
    } else {
        4
    };

    if voiced {
        let mut delta = 0;
        if conditional && prev.signal_type == SignalType::Voiced {
            delta = rd.icdf(&PITCH_DELTA_ICDF, 8) as i32;
        }
        ix.lag = if delta > 0 {
            prev.lag + delta - 9
        } else {
            let low: &[u8] = match fs_khz {
                8 => &UNIFORM4_ICDF,
                12 => &UNIFORM6_ICDF,
                _ => &UNIFORM8_ICDF,
            };
            let high = rd.icdf(&PITCH_LAG_ICDF, 8) * (fs_khz / 2);
            (high + rd.icdf(low, 8)) as i32
        };
        prev.lag = ix.lag;

        let contour: &[u8] = match (fs_khz, nb_subfr) {
            (8, MAX_SUBFR) => &PITCH_CONTOUR_NB_ICDF,
            (8, _) => &PITCH_CONTOUR_10MS_NB_ICDF,
            (_, MAX_SUBFR) => &PITCH_CONTOUR_ICDF,
            _ => &PITCH_CONTOUR_10MS_ICDF,
        };
        ix.contour = rd.icdf(contour, 8);

        ix.periodicity = rd.icdf(&LTP_PER_INDEX_ICDF, 8);
        let pdf: &[u8] = match ix.periodicity {
            0 => &LTP_GAIN_ICDF_0,
            1 => &LTP_GAIN_ICDF_1,
            _ => &LTP_GAIN_ICDF_2,
        };
        for l in &mut ix.ltp[..nb_subfr] {
            *l = rd.icdf(pdf, 8);
        }
        if cond == CondCoding::Independent {
            ix.ltp_scale = rd.icdf(&LTP_SCALE_ICDF, 8);
        }
    }
    prev.signal_type = ix.signal_type;
    ix.seed = rd.icdf(&UNIFORM4_ICDF, 8) as i32;
    ix
}

pub const SHELL_LEN: usize = 16;

pub fn read_pulses(
    rd: &mut RangeDecoder,
    pulses: &mut [i16; MAX_FRAME_LENGTH],
    signal_type: SignalType,
    quant_offset: usize,
    frame_length: usize,
) {
    let voiced = signal_type == SignalType::Voiced;
    let rate_level = rd.icdf(&RATE_LEVELS_ICDF[voiced as usize], 8);
    let blocks = frame_length.div_ceil(SHELL_LEN);

    let mut counts = [0usize; MAX_FRAME_LENGTH / SHELL_LEN];
    let mut lsbs = [0u32; MAX_FRAME_LENGTH / SHELL_LEN];
    for (count, lsb) in counts.iter_mut().zip(&mut lsbs).take(blocks) {
        *count = rd.icdf(&PULSES_PER_BLOCK_ICDF[rate_level], 8);
        while *count == 17 {
            *lsb += 1;
            // The tenth escape switches to a table that cannot escape again.
            *count = rd.icdf(&PULSES_PER_BLOCK_ICDF[9][(*lsb == 10) as usize..], 8);
        }
    }

    pulses.fill(0);
    for (block, &count) in pulses.chunks_exact_mut(SHELL_LEN).zip(&counts[..blocks]) {
        read_shell(rd, block, count);
    }

    for (block, &n) in pulses.chunks_exact_mut(SHELL_LEN).zip(&lsbs[..blocks]) {
        if n > 0 {
            for p in block {
                for _ in 0..n {
                    *p = (*p << 1) | rd.icdf(&LSB_ICDF, 8) as i16;
                }
            }
        }
    }

    let signs = &SIGN_ICDF[signal_type as usize * 2 + quant_offset];
    for (i, block) in pulses.chunks_exact_mut(SHELL_LEN).take(blocks).enumerate() {
        if counts[i] == 0 && lsbs[i] == 0 {
            continue;
        }
        let icdf = [signs[counts[i].min(6)], 0];
        for p in block.iter_mut().filter(|p| **p > 0) {
            if rd.icdf(&icdf, 8) == 0 {
                *p = -*p;
            }
        }
    }
}

/// Distributes `count` pulses by recursively halving the block.
fn read_shell(rd: &mut RangeDecoder, block: &mut [i16], count: usize) {
    if count == 0 {
        return;
    }
    if block.len() == 1 {
        block[0] = count as i16;
        return;
    }
    let table: &[u8] = match block.len() {
        16 => &SHELL_CODE_3,
        8 => &SHELL_CODE_2,
        4 => &SHELL_CODE_1,
        _ => &SHELL_CODE_0,
    };
    let left = rd.icdf(&table[SHELL_CODE_OFFSETS[count] as usize..], 8);
    let (a, b) = block.split_at_mut(block.len() / 2);
    read_shell(rd, a, left);
    read_shell(rd, b, count - left);
}
