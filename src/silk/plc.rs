//! Packet loss concealment for SILK: extrapolates the last pitch period and
//! excitation with decaying gains.

use super::channel::{analyze, lpc_predict, ltp_predict, Channel, Control, LTP_ORDER, MAX_LTP_MEM};
use super::math::*;
use super::nlsf::{bwexpander, inverse_pred_gain, MAX_ORDER};
use super::{SignalType, MAX_FRAME_LENGTH, MAX_SUBFR};

const RAND_BUF: usize = 128;
/// Attenuation per subframe for the first lost frame and for later ones.
const HARMONIC_ATT_Q15: [i32; 2] = [32440, 31130];
const NOISE_ATT_VOICED_Q15: [i32; 2] = [31130, 26214];
const NOISE_ATT_UNVOICED_Q15: [i32; 2] = [32440, 29491];

#[derive(Clone)]
pub struct Plc {
    fs_khz: usize,
    pitch_q8: i32,
    ltp_q14: [i16; LTP_ORDER],
    lpc_q12: [i16; MAX_ORDER],
    ltp_scale_q14: i32,
    pub gains_q16: [i32; 2],
    pub noise_scale_q14: i32,
    seed: i32,
    subfr_length: usize,
    nb_subfr: usize,
    last_lost: bool,
    energy: i32,
    energy_shift: i32,
}

impl Plc {
    pub fn new() -> Self {
        Plc {
            fs_khz: 0,
            pitch_q8: 0,
            ltp_q14: [0; LTP_ORDER],
            lpc_q12: [0; MAX_ORDER],
            ltp_scale_q14: 0,
            gains_q16: [1 << 16; 2],
            noise_scale_q14: 0,
            seed: 0,
            subfr_length: 20,
            nb_subfr: 2,
            last_lost: false,
            energy: 0,
            energy_shift: 0,
        }
    }

    fn sync_rate(&mut self, fs_khz: usize, frame_length: usize) {
        if self.fs_khz != fs_khz {
            self.fs_khz = fs_khz;
            self.pitch_q8 = (frame_length as i32) << 7;
            self.gains_q16 = [1 << 16; 2];
            self.subfr_length = 20;
            self.nb_subfr = 2;
        }
    }

    /// Remembers what a later loss needs from a correctly decoded frame.
    pub fn update(ch: &mut Channel, ctrl: &Control, signal_type: SignalType) {
        const GAIN_MIN_Q14: i32 = 11469;
        const GAIN_MAX_Q14: i32 = 15565;

        let plc = &mut ch.plc;
        plc.sync_rate(ch.fs_khz, ch.frame_length);
        plc.ltp_q14 = [0; LTP_ORDER];
        if signal_type == SignalType::Voiced {
            // Use the strongest predictor within the last pitch period.
            let mut gain = 0;
            let last_lag = ctrl.pitch[ch.nb_subfr - 1] as usize;
            for k in (0..ch.nb_subfr).rev() {
                if (ch.nb_subfr - 1 - k) * ch.subfr_length >= last_lag {
                    break;
                }
                let g = ctrl.ltp_q14[k].iter().map(|&t| t as i32).sum::<i32>();
                if g > gain {
                    gain = g;
                    plc.pitch_q8 = ctrl.pitch[k] << 8;
                }
            }
            let centre = gain as i16 as i32;
            plc.ltp_q14[LTP_ORDER / 2] = if gain < GAIN_MIN_Q14 {
                let scale_q10 = (GAIN_MIN_Q14 << 10) / gain.max(1);
                smulbb(centre, scale_q10) >> 10
            } else if gain > GAIN_MAX_Q14 {
                let scale_q14 = (GAIN_MAX_Q14 << 14) / gain;
                smulbb(centre, scale_q14) >> 14
            } else {
                centre
            } as i16;
        } else {
            plc.pitch_q8 = (18 * ch.fs_khz as i32) << 8;
        }
        plc.lpc_q12 = ctrl.lpc_q12[1];
        plc.ltp_scale_q14 = ctrl.ltp_scale_q14;
        plc.gains_q16 = [
            ctrl.gains_q16[ch.nb_subfr - 2],
            ctrl.gains_q16[ch.nb_subfr - 1],
        ];
        plc.subfr_length = ch.subfr_length;
        plc.nb_subfr = ch.nb_subfr;
    }

    pub fn conceal(ch: &mut Channel, ctrl: &mut Control, out: &mut [i16]) {
        let plc = &mut ch.plc;
        plc.sync_rate(ch.fs_khz, ch.frame_length);
        let (len, mem, order) = (ch.subfr_length, ch.ltp_mem, ch.order);
        let gains_q10 = plc.gains_q16.map(|g| g >> 6);
        if ch.first_frame {
            plc.lpc_q12 = [0; MAX_ORDER];
        }

        // Draw noise from whichever of the last two subframes is quieter.
        let energy = |k: usize| {
            let mut buf = [0i16; MAX_FRAME_LENGTH / MAX_SUBFR];
            let start = (ch.nb_subfr - 2 + k) * len;
            for (b, &e) in buf.iter_mut().zip(&ch.exc_q14[start..start + len]) {
                *b = sat16(smulww(e, gains_q10[k]) >> 8);
            }
            sum_sqr_shift(&buf[..len])
        };
        let (e1, s1) = energy(0);
        let (e2, s2) = energy(1);
        let end = if (e1 >> s2) < (e2 >> s1) {
            (plc.nb_subfr - 1) * plc.subfr_length
        } else {
            plc.nb_subfr * plc.subfr_length
        };
        let noise = &ch.exc_q14[end.saturating_sub(RAND_BUF)..][..RAND_BUF];

        let att = ch.loss_count.min(1);
        let voiced = ch.prev_signal_type == SignalType::Voiced;
        let harm_gain_q15 = HARMONIC_ATT_Q15[att];
        let mut noise_gain_q15 = if voiced {
            NOISE_ATT_VOICED_Q15[att]
        } else {
            NOISE_ATT_UNVOICED_Q15[att]
        };

        bwexpander(&mut plc.lpc_q12[..order], 64881);
        let a_q12 = plc.lpc_q12;
        let mut noise_scale_q14 = plc.noise_scale_q14;
        if ch.loss_count == 0 {
            noise_scale_q14 = 1 << 14;
            if voiced {
                let taps: i32 = plc.ltp_q14.iter().map(|&t| t as i32).sum();
                noise_scale_q14 = (noise_scale_q14 - taps).max(3277);
                noise_scale_q14 = smulbb(noise_scale_q14, plc.ltp_scale_q14) >> 14;
            } else {
                // Reduce the noise when the LPC filter has a high gain.
                let inv_gain = inverse_pred_gain(&a_q12[..order]);
                let scale = inv_gain.clamp(1 << 22, 1 << 27) << 3;
                noise_gain_q15 = smulwb(scale, noise_gain_q15) >> 14;
            }
        }

        // Rewhiten the history, then run the long-term synthesis.
        let mut lag = rshift_round(plc.pitch_q8, 8);
        let mut sig_q14 = [0i32; MAX_LTP_MEM + MAX_FRAME_LENGTH];
        let inv_gain_q30 = inverse32_varq(plc.gains_q16[1], 46).min(i32::MAX >> 1);
        let from = mem - lag as usize - LTP_ORDER / 2;
        let history = ch.out_buf[from - order..mem].windows(order + 1);
        for (s, hist) in sig_q14[from..mem].iter_mut().zip(history) {
            *s = smulwb(inv_gain_q30, analyze(hist, &a_q12) as i32);
        }
        for sub in 0..ch.nb_subfr {
            for at in mem + sub * len..mem + (sub + 1) * len {
                let pred = ltp_predict(&sig_q14, at - lag as usize, &plc.ltp_q14);
                plc.seed = next_rand(plc.seed);
                let idx = (plc.seed >> 25) as usize & (RAND_BUF - 1);
                sig_q14[at] = smlawb(pred, noise[idx], noise_scale_q14) << 2;
            }
            for t in &mut plc.ltp_q14 {
                *t = (smulbb(harm_gain_q15, *t as i32) >> 15) as i16;
            }
            noise_scale_q14 = smulbb(noise_scale_q14, noise_gain_q15) >> 15;
            plc.pitch_q8 =
                smlawb(plc.pitch_q8, plc.pitch_q8, 655).min((18 * ch.fs_khz as i32) << 8);
            lag = rshift_round(plc.pitch_q8, 8);
        }

        let base = mem - MAX_ORDER;
        sig_q14[base..mem].copy_from_slice(&ch.lpc_state_q14);
        for (i, o) in out.iter_mut().enumerate() {
            let pred = lpc_predict(&sig_q14, base + i, &a_q12, order);
            let s = sig_q14[mem + i].saturating_add(lshift_sat32(pred, 4));
            sig_q14[mem + i] = s;
            *o = sat16(rshift_round(smulww(s, gains_q10[1]), 8));
        }
        let end = base + out.len();
        ch.lpc_state_q14
            .copy_from_slice(&sig_q14[end..end + MAX_ORDER]);
        plc.noise_scale_q14 = noise_scale_q14;
        ctrl.pitch = [lag; MAX_SUBFR];
    }

    /// Ramps the energy up smoothly after concealed frames.
    pub fn glue(&mut self, lost: bool, frame: &mut [i16]) {
        if lost {
            (self.energy, self.energy_shift) = sum_sqr_shift(frame);
            self.last_lost = true;
            return;
        }
        if !std::mem::take(&mut self.last_lost) {
            return;
        }
        let (mut energy, shift) = sum_sqr_shift(frame);
        if shift > self.energy_shift {
            self.energy >>= (shift - self.energy_shift).min(31);
        } else {
            energy >>= (self.energy_shift - shift).min(31);
        }
        if energy <= self.energy {
            return;
        }
        let lz = self.energy.leading_zeros() as i32 - 1;
        self.energy <<= lz;
        energy >>= (24 - lz).max(0);
        let frac_q24 = self.energy / energy.max(1);
        let mut gain_q16 = sqrt_approx(frac_q24) << 4;
        let slope_q16 = (((1 << 16) - gain_q16) / frame.len() as i32) << 2;
        for x in frame {
            *x = smulwb(gain_q16, *x as i32) as i16;
            gain_q16 += slope_q16;
            if gain_q16 > 1 << 16 {
                break;
            }
        }
    }
}
