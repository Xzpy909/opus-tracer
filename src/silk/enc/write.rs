//! Coding of side information and excitation pulses, mirroring the parser.

use super::super::indices::{Indices, PrevCoded, SHELL_LEN};
use super::super::nlsf::Codebook;
use super::super::tables::*;
use super::super::{CondCoding, SignalType, MAX_FRAME_LENGTH, MAX_SUBFR};
use super::tables::*;
use crate::range_encoder::RangeEncoder;

const MAX_PULSES: usize = 16;

#[allow(clippy::too_many_arguments)]
pub fn write_indices(
    enc: &mut RangeEncoder,
    prev: &mut PrevCoded,
    cb: &Codebook,
    fs_khz: usize,
    nb_subfr: usize,
    ix: &Indices,
    redundant: bool,
    cond: CondCoding,
) {
    let ty = 2 * ix.signal_type as usize + ix.quant_offset;
    if redundant || ty >= 2 {
        enc.icdf(ty - 2, &TYPE_OFFSET_VAD_ICDF, 8);
    } else {
        enc.icdf(ty, &TYPE_OFFSET_NO_VAD_ICDF, 8);
    }

    let conditional = cond == CondCoding::Conditional;
    let gain = ix.gains[0] as usize;
    if conditional {
        enc.icdf(gain, &DELTA_GAIN_ICDF, 8);
    } else {
        enc.icdf(gain >> 3, &GAIN_ICDF[ix.signal_type as usize], 8);
        enc.icdf(gain & 7, &UNIFORM8_ICDF, 8);
    }
    for &g in &ix.gains[1..nb_subfr] {
        enc.icdf(g as usize, &DELTA_GAIN_ICDF, 8);
    }

    let voiced = ix.signal_type == SignalType::Voiced;
    enc.icdf(ix.nlsf.stage1, &cb.cb1_icdf[voiced as usize], 8);
    for (i, &v) in ix.nlsf.stage2[..cb.order].iter().enumerate() {
        let (pdf, _) = cb.select(ix.nlsf.stage1, i);
        enc.icdf((v.clamp(-4, 4) + 4) as usize, &cb.cb2_icdf[pdf], 8);
        if v.abs() >= 4 {
            enc.icdf(v.unsigned_abs() as usize - 4, &NLSF_EXT_ICDF, 8);
        }
    }
    if nb_subfr == MAX_SUBFR {
        enc.icdf(ix.nlsf_interp_q2 as usize, &NLSF_INTERP_ICDF, 8);
    }

    if voiced {
        let mut absolute = true;
        if conditional && prev.signal_type == SignalType::Voiced {
            let delta = ix.lag - prev.lag;
            absolute = !(-8..=11).contains(&delta);
            let code = if absolute { 0 } else { delta + 9 };
            enc.icdf(code as usize, &PITCH_DELTA_ICDF, 8);
        }
        if absolute {
            let low: &[u8] = match fs_khz {
                8 => &UNIFORM4_ICDF,
                12 => &UNIFORM6_ICDF,
                _ => &UNIFORM8_ICDF,
            };
            let lag = ix.lag as usize;
            enc.icdf(lag / (fs_khz / 2), &PITCH_LAG_ICDF, 8);
            enc.icdf(lag % (fs_khz / 2), low, 8);
        }
        prev.lag = ix.lag;

        let contour: &[u8] = match (fs_khz, nb_subfr) {
            (8, MAX_SUBFR) => &PITCH_CONTOUR_NB_ICDF,
            (8, _) => &PITCH_CONTOUR_10MS_NB_ICDF,
            (_, MAX_SUBFR) => &PITCH_CONTOUR_ICDF,
            _ => &PITCH_CONTOUR_10MS_ICDF,
        };
        enc.icdf(ix.contour, contour, 8);
        enc.icdf(ix.periodicity, &LTP_PER_INDEX_ICDF, 8);
        let pdf: &[u8] = match ix.periodicity {
            0 => &LTP_GAIN_ICDF_0,
            1 => &LTP_GAIN_ICDF_1,
            _ => &LTP_GAIN_ICDF_2,
        };
        for &l in &ix.ltp[..nb_subfr] {
            enc.icdf(l, pdf, 8);
        }
        if cond == CondCoding::Independent {
            enc.icdf(ix.ltp_scale, &LTP_SCALE_ICDF, 8);
        }
    }
    prev.signal_type = ix.signal_type;
    enc.icdf(ix.seed as usize, &UNIFORM4_ICDF, 8);
}

/// Whether the shell code can represent the block without dropping bits.
fn fits(block: &[u16]) -> bool {
    [(2, 8), (4, 10), (8, 12), (16, MAX_PULSES as u16)]
        .iter()
        .all(|&(n, max)| block.chunks(n).all(|c| c.iter().sum::<u16>() <= max))
}

pub fn write_pulses(
    enc: &mut RangeEncoder,
    pulses: &[i8],
    signal_type: SignalType,
    quant_offset: usize,
) {
    const BLOCKS: usize = MAX_FRAME_LENGTH / SHELL_LEN;
    let voiced = signal_type == SignalType::Voiced;
    let blocks = pulses.len().div_ceil(SHELL_LEN);

    let mut abs = [[0u16; SHELL_LEN]; BLOCKS];
    let mut counts = [0usize; BLOCKS];
    let mut lsbs = [0u32; BLOCKS];
    for (i, p) in pulses.chunks(SHELL_LEN).enumerate() {
        for (a, p) in abs[i].iter_mut().zip(p) {
            *a = p.unsigned_abs() as u16;
        }
        while !fits(&abs[i]) {
            lsbs[i] += 1;
            for a in &mut abs[i] {
                *a >>= 1;
            }
        }
        counts[i] = abs[i].iter().sum::<u16>() as usize;
    }
    let (counts, lsbs) = (&counts[..blocks], &lsbs[..blocks]);

    let cost = |level: usize| {
        let bits = &PULSES_PER_BLOCK_BITS_Q5[level];
        let blocks = counts.iter().zip(lsbs);
        let sum: u32 = blocks
            .map(|(&c, &l)| bits[if l > 0 { MAX_PULSES + 1 } else { c }] as u32)
            .sum();
        sum + RATE_LEVELS_BITS_Q5[voiced as usize][level] as u32
    };
    let level = (0..PULSES_PER_BLOCK_BITS_Q5.len())
        .min_by_key(|&l| cost(l))
        .unwrap();
    enc.icdf(level, &RATE_LEVELS_ICDF[voiced as usize], 8);

    for (&count, &lsb) in counts.iter().zip(lsbs) {
        let mut icdf = &PULSES_PER_BLOCK_ICDF[level];
        for _ in 0..lsb {
            enc.icdf(MAX_PULSES + 1, icdf, 8);
            icdf = &PULSES_PER_BLOCK_ICDF[9];
        }
        enc.icdf(count, icdf, 8);
    }
    for (block, &count) in abs.iter().zip(counts) {
        if count > 0 {
            write_shell(enc, block, count);
        }
    }
    for (block, &n) in pulses.chunks(SHELL_LEN).zip(lsbs) {
        if n > 0 {
            for i in 0..SHELL_LEN {
                let p = block.get(i).map_or(0, |p| p.unsigned_abs());
                for bit in (0..n).rev() {
                    enc.icdf((p >> bit & 1) as usize, &LSB_ICDF, 8);
                }
            }
        }
    }

    let signs = &SIGN_ICDF[signal_type as usize * 2 + quant_offset];
    for (block, &count) in pulses.chunks(SHELL_LEN).zip(counts) {
        if count > 0 {
            let icdf = [signs[count.min(6)], 0];
            for &p in block.iter().filter(|&&p| p != 0) {
                enc.icdf((p > 0) as usize, &icdf, 8);
            }
        }
    }
}

/// Codes how the pulses divide between the halves of the block, recursively.
fn write_shell(enc: &mut RangeEncoder, block: &[u16], count: usize) {
    if count == 0 || block.len() == 1 {
        return;
    }
    let table: &[u8] = match block.len() {
        16 => &SHELL_CODE_3,
        8 => &SHELL_CODE_2,
        4 => &SHELL_CODE_1,
        _ => &SHELL_CODE_0,
    };
    let (a, b) = block.split_at(block.len() / 2);
    let left = a.iter().sum::<u16>() as usize;
    enc.icdf(left, &table[SHELL_CODE_OFFSETS[count] as usize..], 8);
    write_shell(enc, a, left);
    write_shell(enc, b, count - left);
}
