//! Comfort noise: tracks the background noise and adds it to concealed frames.

use super::channel::{lpc_predict, Channel, Control};
use super::math::*;
use super::nlsf::{nlsf_to_lpc, MAX_ORDER};
use super::{SignalType, MAX_FRAME_LENGTH};

#[derive(Clone)]
pub struct Cng {
    fs_khz: usize,
    exc_q14: [i32; MAX_FRAME_LENGTH],
    nlsf_q15: [i16; MAX_ORDER],
    synth_state: [i32; MAX_ORDER],
    gain_q16: i32,
    seed: i32,
}

impl Cng {
    pub fn new() -> Self {
        Cng {
            fs_khz: 0,
            exc_q14: [0; MAX_FRAME_LENGTH],
            nlsf_q15: [0; MAX_ORDER],
            synth_state: [0; MAX_ORDER],
            gain_q16: 0,
            seed: 0,
        }
    }

    pub fn apply(ch: &mut Channel, ctrl: &Control, frame: &mut [i16]) {
        const GAIN_SMOOTH_Q16: i32 = 4634;
        const GAIN_THRESHOLD_Q16: i32 = 46396;
        const NLSF_SMOOTH_Q16: i32 = 16348;

        let cng = &mut ch.cng;
        let order = ch.order;
        if cng.fs_khz != ch.fs_khz {
            cng.fs_khz = ch.fs_khz;
            let step = i16::MAX / (order as i16 + 1);
            for (i, n) in cng.nlsf_q15[..order].iter_mut().enumerate() {
                *n = step * (i as i16 + 1);
            }
            cng.gain_q16 = 0;
            cng.seed = 3176576;
        }

        if ch.loss_count == 0 {
            if ch.prev_signal_type == SignalType::Inactive {
                for (n, &target) in cng.nlsf_q15[..order].iter_mut().zip(&ch.prev_nlsf) {
                    let diff = target as i32 - *n as i32;
                    *n = (*n as i32 + smulwb(diff, NLSF_SMOOTH_Q16)) as i16;
                }
                // Keep the excitation of the loudest subframe.
                let gains = &ctrl.gains_q16[..ch.nb_subfr];
                let mut loudest = 0;
                for (k, &g) in gains.iter().enumerate() {
                    if g > gains[loudest] {
                        loudest = k;
                    }
                }
                let len = ch.subfr_length;
                cng.exc_q14.copy_within(..(ch.nb_subfr - 1) * len, len);
                cng.exc_q14[..len].copy_from_slice(&ch.exc_q14[loudest * len..][..len]);
                for &g in gains {
                    let step = smulwb(g.wrapping_sub(cng.gain_q16), GAIN_SMOOTH_Q16);
                    cng.gain_q16 += step;
                    if smulww(cng.gain_q16, GAIN_THRESHOLD_Q16) > g {
                        cng.gain_q16 = g;
                    }
                }
            }
            cng.synth_state[..order].fill(0);
            return;
        }

        // Fill up to the tracked noise level, minus what concealment emits.
        let plc_gain = smulww(ch.plc.noise_scale_q14, ch.plc.gains_q16[1]);
        let gain_q16 = if plc_gain >= 1 << 21 || cng.gain_q16 > 1 << 23 {
            let sq = |g: i32| (g >> 16).wrapping_mul(g >> 16);
            sqrt_approx(sq(cng.gain_q16).wrapping_sub(sq(plc_gain) << 5)) << 16
        } else {
            let sq = |g: i32| smulww(g, g);
            sqrt_approx(sq(cng.gain_q16).wrapping_sub(sq(plc_gain) << 5)) << 8
        };
        let gain_q10 = gain_q16 >> 6;

        let mut mask = 255;
        while mask > frame.len() {
            mask >>= 1;
        }
        let mut a_q12 = [0i16; MAX_ORDER];
        nlsf_to_lpc(&cng.nlsf_q15[..order], &mut a_q12);
        let mut sig_q14 = [0i32; MAX_ORDER + MAX_FRAME_LENGTH];
        sig_q14[..MAX_ORDER].copy_from_slice(&cng.synth_state);
        for (i, x) in frame.iter_mut().enumerate() {
            cng.seed = next_rand(cng.seed);
            let exc = cng.exc_q14[(cng.seed >> 24) as usize & mask];
            let pred = lpc_predict(&sig_q14, i, &a_q12, order);
            let s = exc.saturating_add(lshift_sat32(pred, 4));
            sig_q14[MAX_ORDER + i] = s;
            *x = x.saturating_add(sat16(rshift_round(smulww(s, gain_q10), 8)));
        }
        cng.synth_state
            .copy_from_slice(&sig_q14[frame.len()..][..MAX_ORDER]);
    }
}
