//! Per-channel SILK frame decoding: parameters, excitation and synthesis
//! (sections 4.2.7.4 to 4.2.7.9).

use super::cng::Cng;
use super::indices::{read_indices, read_pulses, Indices, PrevCoded};
use super::math::*;
use super::nlsf::{bwexpander, nlsf_to_lpc, Codebook, CODEBOOK_NB_MB, CODEBOOK_WB, MAX_ORDER};
use super::plc::Plc;
use super::resampler::Resampler;
use super::tables::*;
use super::{CondCoding, Loss, SignalType, MAX_FRAME_LENGTH, MAX_FS_KHZ, MAX_SUBFR};
use crate::range::RangeDecoder;

pub const LTP_ORDER: usize = 5;
const SUBFR_MS: usize = 5;
const LTP_MEM_MS: usize = 20;
pub const MAX_LTP_MEM: usize = LTP_MEM_MS * MAX_FS_KHZ;

/// Dequantized parameters of one frame.
#[derive(Default)]
pub struct Control {
    pub pitch: [i32; MAX_SUBFR],
    pub gains_q16: [i32; MAX_SUBFR],
    pub lpc_q12: [[i16; MAX_ORDER]; 2],
    pub ltp_q14: [[i16; LTP_ORDER]; MAX_SUBFR],
    pub ltp_scale_q14: i32,
}

/// Where a frame sits within its packet, and how it must be decoded.
#[derive(Clone, Copy)]
pub struct FrameContext {
    pub loss: Loss,
    pub cond: CondCoding,
}

#[derive(Clone)]
pub struct Channel {
    pub fs_khz: usize,
    pub api_khz: usize,
    pub nb_subfr: usize,
    pub subfr_length: usize,
    pub frame_length: usize,
    pub ltp_mem: usize,
    pub order: usize,

    pub frames_decoded: usize,
    pub frames_per_packet: usize,
    pub vad_flags: [bool; 3],
    pub lbrr_flags: [bool; 3],

    pub prev_gain_q16: i32,
    pub last_gain_index: i32,
    pub exc_q14: [i32; MAX_FRAME_LENGTH],
    pub lpc_state_q14: [i32; MAX_ORDER],
    /// Past output, followed by room for the first half of the current frame.
    pub out_buf: [i16; MAX_LTP_MEM + MAX_FRAME_LENGTH / 2],
    pub lag_prev: i32,
    pub prev_nlsf: [i16; MAX_ORDER],
    pub first_frame: bool,
    pub prev_signal_type: SignalType,
    pub loss_count: usize,
    prev_coded: PrevCoded,

    pub plc: Plc,
    pub cng: Cng,
    pub resampler: Resampler,
}

impl Channel {
    pub fn new() -> Self {
        Channel {
            fs_khz: 0,
            api_khz: 0,
            nb_subfr: 0,
            subfr_length: 0,
            frame_length: 0,
            ltp_mem: 0,
            order: 0,
            frames_decoded: 0,
            frames_per_packet: 0,
            vad_flags: [false; 3],
            lbrr_flags: [false; 3],
            prev_gain_q16: 1 << 16,
            last_gain_index: 0,
            exc_q14: [0; MAX_FRAME_LENGTH],
            lpc_state_q14: [0; MAX_ORDER],
            out_buf: [0; MAX_LTP_MEM + MAX_FRAME_LENGTH / 2],
            lag_prev: 0,
            prev_nlsf: [0; MAX_ORDER],
            first_frame: true,
            prev_signal_type: SignalType::Inactive,
            loss_count: 0,
            prev_coded: PrevCoded::default(),
            plc: Plc::new(),
            cng: Cng::new(),
            resampler: Resampler::new(16, 48),
        }
    }

    fn codebook(&self) -> &'static Codebook {
        if self.fs_khz == 16 {
            &CODEBOOK_WB
        } else {
            &CODEBOOK_NB_MB
        }
    }

    /// Forgets the signal history, keeping the configuration.
    pub fn clear_history(&mut self) {
        self.out_buf.fill(0);
        self.lpc_state_q14.fill(0);
        self.lag_prev = 100;
        self.last_gain_index = 10;
        self.prev_signal_type = SignalType::Inactive;
        self.first_frame = true;
    }

    pub fn configure(&mut self, fs_khz: usize, api_khz: usize, nb_subfr: usize) {
        self.nb_subfr = nb_subfr;
        self.subfr_length = SUBFR_MS * fs_khz;
        self.frame_length = nb_subfr * self.subfr_length;
        if self.fs_khz != fs_khz || self.api_khz != api_khz {
            self.resampler = Resampler::new(fs_khz, api_khz);
            self.api_khz = api_khz;
        }
        if self.fs_khz != fs_khz {
            self.fs_khz = fs_khz;
            self.ltp_mem = LTP_MEM_MS * fs_khz;
            self.order = self.codebook().order;
            self.clear_history();
        }
    }

    /// Reads one frame's side information and pulses without using them.
    pub fn skip_frame(&mut self, rd: &mut RangeDecoder, cond: CondCoding) {
        let mut pulses = [0; MAX_FRAME_LENGTH];
        self.read_frame(rd, true, cond, &mut pulses);
    }

    fn read_frame(
        &mut self,
        rd: &mut RangeDecoder,
        active: bool,
        cond: CondCoding,
        pulses: &mut [i16; MAX_FRAME_LENGTH],
    ) -> Indices {
        let codebook = self.codebook();
        let ix = read_indices(
            rd,
            &mut self.prev_coded,
            codebook,
            self.fs_khz,
            self.nb_subfr,
            active,
            cond,
        );
        read_pulses(
            rd,
            pulses,
            ix.signal_type,
            ix.quant_offset,
            self.frame_length,
        );
        ix
    }

    /// Decodes or conceals one frame into `out[..frame_length]`.
    pub fn decode_frame(&mut self, rd: &mut RangeDecoder, out: &mut [i16], ctx: FrameContext) {
        let out = &mut out[..self.frame_length];
        let n = self.frames_decoded;
        let coded = match ctx.loss {
            Loss::None => true,
            Loss::Fec => self.lbrr_flags[n],
            Loss::Lost => false,
        };
        let mut ctrl = Control::default();
        if coded {
            let mut pulses = [0; MAX_FRAME_LENGTH];
            let active = ctx.loss == Loss::Fec || self.vad_flags[n];
            let mut ix = self.read_frame(rd, active, ctx.cond, &mut pulses);
            self.dequantize(&mut ix, &mut ctrl, ctx.cond);
            self.synthesize(&ix, &mut ctrl, out, &pulses);
            self.push_output(out);
            Plc::update(self, &ctrl, ix.signal_type);
            self.loss_count = 0;
            self.prev_signal_type = ix.signal_type;
            self.first_frame = false;
        } else {
            Plc::conceal(self, &mut ctrl, out);
            self.loss_count += 1;
            self.push_output(out);
        }
        Cng::apply(self, &ctrl, out);
        self.plc.glue(self.loss_count > 0, out);
        self.lag_prev = ctrl.pitch[self.nb_subfr - 1];
    }

    fn push_output(&mut self, out: &[i16]) {
        let keep = self.ltp_mem - out.len();
        self.out_buf.copy_within(out.len()..self.ltp_mem, 0);
        self.out_buf[keep..self.ltp_mem].copy_from_slice(out);
    }

    fn dequantize(&mut self, ix: &mut Indices, ctrl: &mut Control, cond: CondCoding) {
        self.dequantize_gains(ix, ctrl, cond);

        let mut nlsf = [0i16; MAX_ORDER];
        self.codebook().decode(&ix.nlsf, &mut nlsf);
        let order = self.order;
        nlsf_to_lpc(&nlsf[..order], &mut ctrl.lpc_q12[1]);
        if self.first_frame {
            ix.nlsf_interp_q2 = 4;
        }
        if ix.nlsf_interp_q2 < 4 {
            let mut mixed = [0i16; MAX_ORDER];
            for ((m, &cur), &prev) in mixed.iter_mut().zip(&nlsf).zip(&self.prev_nlsf) {
                let diff = cur as i32 - prev as i32;
                *m = (prev as i32 + ((ix.nlsf_interp_q2 * diff) >> 2)) as i16;
            }
            nlsf_to_lpc(&mixed[..order], &mut ctrl.lpc_q12[0]);
        } else {
            ctrl.lpc_q12[0] = ctrl.lpc_q12[1];
        }
        self.prev_nlsf = nlsf;

        if self.loss_count > 0 {
            for lpc in &mut ctrl.lpc_q12 {
                bwexpander(&mut lpc[..order], 63570);
            }
        }

        if ix.signal_type == SignalType::Voiced {
            self.dequantize_pitch(ix, ctrl);
            for (dst, &i) in ctrl.ltp_q14.iter_mut().zip(&ix.ltp[..self.nb_subfr]) {
                let taps = match ix.periodicity {
                    0 => &LTP_GAIN_VQ_0[i],
                    1 => &LTP_GAIN_VQ_1[i],
                    _ => &LTP_GAIN_VQ_2[i],
                };
                *dst = taps.map(|t| (t as i16) << 7);
            }
            ctrl.ltp_scale_q14 = LTP_SCALES_Q14[ix.ltp_scale];
        }
    }

    fn dequantize_gains(&mut self, ix: &Indices, ctrl: &mut Control, cond: CondCoding) {
        dequantize_gains(
            &mut ctrl.gains_q16[..self.nb_subfr],
            &ix.gains,
            &mut self.last_gain_index,
            cond == CondCoding::Conditional,
        );
    }

    fn dequantize_pitch(&self, ix: &Indices, ctrl: &mut Control) {
        let (min, max) = (2 * self.fs_khz as i32, 18 * self.fs_khz as i32);
        for (k, lag) in ctrl.pitch[..self.nb_subfr].iter_mut().enumerate() {
            let offset = match (self.fs_khz, self.nb_subfr) {
                (8, MAX_SUBFR) => CB_LAGS_NB[k][ix.contour],
                (8, _) => CB_LAGS_10MS_NB[k][ix.contour],
                (_, MAX_SUBFR) => CB_LAGS[k][ix.contour],
                _ => CB_LAGS_10MS[k][ix.contour],
            };
            *lag = (min + ix.lag + offset as i32).clamp(min, max);
        }
    }

    fn build_excitation(&mut self, ix: &Indices, pulses: &[i16]) {
        const OFFSETS_Q10: [[i32; 2]; 2] = [[100, 240], [32, 100]];
        let voiced = ix.signal_type == SignalType::Voiced;
        let offset = OFFSETS_Q10[voiced as usize][ix.quant_offset] << 4;
        let mut seed = ix.seed;
        for (e, &p) in self.exc_q14.iter_mut().zip(&pulses[..self.frame_length]) {
            seed = next_rand(seed);
            let p = p as i32;
            let v = (p << 14)
                .wrapping_sub(p.signum() * (80 << 4))
                .wrapping_add(offset);
            *e = if seed < 0 { v.wrapping_neg() } else { v };
            seed = seed.wrapping_add(p);
        }
    }

    fn synthesize(
        &mut self,
        ix: &Indices,
        ctrl: &mut Control,
        out: &mut [i16],
        pulses: &[i16; MAX_FRAME_LENGTH],
    ) {
        self.build_excitation(ix, pulses);

        let len = self.subfr_length;
        let mut ltp_q15 = [0i32; MAX_LTP_MEM + MAX_FRAME_LENGTH];
        let mut res_q14 = [0i32; MAX_FRAME_LENGTH / MAX_SUBFR];
        let mut lpc_q14 = [0i32; MAX_ORDER + MAX_FRAME_LENGTH / MAX_SUBFR];
        lpc_q14[..MAX_ORDER].copy_from_slice(&self.lpc_state_q14);

        for k in 0..self.nb_subfr {
            let a_q12 = &ctrl.lpc_q12[k >> 1];
            let gain_q16 = ctrl.gains_q16[k];
            let mut inv_gain_q31 = inverse32_varq(gain_q16, 47);
            let mut gain_adj_q16 = 1 << 16;
            if gain_q16 != self.prev_gain_q16 {
                gain_adj_q16 = div32_varq(self.prev_gain_q16, gain_q16, 16);
                for s in &mut lpc_q14[..MAX_ORDER] {
                    *s = smulww(gain_adj_q16, *s);
                }
            }
            self.prev_gain_q16 = gain_q16;

            let mut voiced = ix.signal_type == SignalType::Voiced;
            if !voiced
                && self.loss_count > 0
                && self.prev_signal_type == SignalType::Voiced
                && k < MAX_SUBFR / 2
            {
                // Fade the long-term prediction out after a concealed
                // voiced frame instead of cutting it.
                ctrl.ltp_q14[k] = [0, 0, 1 << 12, 0, 0];
                ctrl.pitch[k] = self.lag_prev;
                voiced = true;
            }

            let res = &mut res_q14[..len];
            let exc = &self.exc_q14[k * len..(k + 1) * len];
            if voiced {
                let lag = ctrl.pitch[k] as usize;
                let at = self.ltp_mem + k * len;
                let history = at - lag - LTP_ORDER / 2..at;
                if k == 0 || (k == 2 && ix.nlsf_interp_q2 < 4) {
                    // Rewhiten past output with the new filter.
                    let mem = self.ltp_mem;
                    if k == 2 {
                        self.out_buf[mem..mem + 2 * len].copy_from_slice(&out[..2 * len]);
                    }
                    if k == 0 {
                        inv_gain_q31 = smulwb(inv_gain_q31, ctrl.ltp_scale_q14) << 2;
                    }
                    for i in history {
                        let hist = &self.out_buf[i - self.order..=i];
                        ltp_q15[i] = smulwb(inv_gain_q31, analyze(hist, a_q12) as i32);
                    }
                } else if gain_adj_q16 != 1 << 16 {
                    for s in &mut ltp_q15[history] {
                        *s = smulww(gain_adj_q16, *s);
                    }
                }

                let taps = &ctrl.ltp_q14[k];
                for (i, (r, &e)) in res.iter_mut().zip(exc).enumerate() {
                    let pred = ltp_predict(&ltp_q15, at + i - lag, taps);
                    *r = e.wrapping_add(pred << 1);
                    ltp_q15[at + i] = *r << 1;
                }
            } else {
                res.copy_from_slice(exc);
            }

            let gain_q10 = gain_q16 >> 6;
            for (i, o) in out[k * len..(k + 1) * len].iter_mut().enumerate() {
                let pred = lpc_predict(&lpc_q14, i, a_q12, self.order);
                let s = res[i].saturating_add(lshift_sat32(pred, 4));
                lpc_q14[MAX_ORDER + i] = s;
                *o = sat16(rshift_round(smulww(s, gain_q10), 8));
            }
            lpc_q14.copy_within(len..len + MAX_ORDER, 0);
        }
        self.lpc_state_q14.copy_from_slice(&lpc_q14[..MAX_ORDER]);
    }
}

/// Gain in Q16 of a quantization index.
pub fn gain_q16(index: i32) -> i32 {
    log2lin((smulwb(0x1D1C71, index) + 2090).min(3967))
}

/// Dequantizes the subframe gains; `index` carries over between frames.
pub fn dequantize_gains(out: &mut [i32], ix: &[i32], index: &mut i32, conditional: bool) {
    for (k, (g, &ix)) in out.iter_mut().zip(ix).enumerate() {
        if k == 0 && !conditional {
            *index = ix.max(*index - 16);
        } else {
            let delta = ix - 4;
            let threshold = 8 + *index;
            *index += if delta > threshold {
                2 * delta - threshold
            } else {
                delta
            };
        }
        *index = (*index).clamp(0, 63);
        *g = gain_q16(*index);
    }
}

/// LPC residual of the last sample of `hist`, which holds `order + 1` samples.
#[inline]
pub fn analyze(hist: &[i16], a_q12: &[i16; MAX_ORDER]) -> i16 {
    let (cur, past) = hist.split_last().unwrap();
    let pred = past
        .iter()
        .rev()
        .zip(a_q12)
        .fold(0i32, |acc, (&x, &a)| acc.wrapping_add(x as i32 * a as i32));
    sat16(rshift_round(((*cur as i32) << 12).wrapping_sub(pred), 12))
}

/// Five-tap long-term prediction centred on `buf[at]`.
#[inline]
pub fn ltp_predict(buf: &[i32], at: usize, taps_q14: &[i16; LTP_ORDER]) -> i32 {
    buf[at - 2..at + 3]
        .iter()
        .rev()
        .zip(taps_q14)
        .fold(2, |acc, (&x, &b)| smlawb(acc, x, b as i32))
}

/// Short-term prediction in Q10 from the 16 samples starting at `buf[at]`.
/// Coefficients beyond the filter order must be zero.
#[inline]
pub fn lpc_predict(buf: &[i32], at: usize, a_q12: &[i16; MAX_ORDER], order: usize) -> i32 {
    let hist: &[i32; MAX_ORDER] = buf[at..at + MAX_ORDER].try_into().unwrap();
    let mut acc = (order >> 1) as i32;
    for j in 0..MAX_ORDER {
        acc = smlawb(acc, hist[MAX_ORDER - 1 - j], a_q12[j] as i32);
    }
    acc
}
