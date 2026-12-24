//! Stereo prediction parameters and unmixing (sections 4.2.7.1, 4.2.7.2 and
//! 4.2.8).

use super::math::*;
use super::tables::*;
use crate::range::RangeDecoder;

#[derive(Clone, Default)]
pub struct Stereo {
    pub prev_pred_q13: [i32; 2],
    pub mid: [i16; 2],
    pub side: [i16; 2],
}

pub fn read_pred(rd: &mut RangeDecoder) -> [i32; 2] {
    let joint = rd.icdf(&STEREO_PRED_JOINT_ICDF, 8);
    let mut pred = [joint / 5, joint % 5].map(|coarse| {
        let ix = 3 * coarse + rd.icdf(&UNIFORM3_ICDF, 8);
        let sub = rd.icdf(&UNIFORM5_ICDF, 8) as i32;
        let low = STEREO_PRED_QUANT_Q13[ix];
        let step = smulwb(STEREO_PRED_QUANT_Q13[ix + 1] - low, 6554);
        low + step * (2 * sub + 1)
    });
    pred[0] -= pred[1];
    pred
}

pub fn read_mid_only(rd: &mut RangeDecoder) -> bool {
    rd.icdf(&STEREO_MID_ONLY_ICDF, 8) != 0
}

impl Stereo {
    /// Converts mid/side to left/right in place. Both buffers carry two
    /// samples of history in front; output starts at index 1.
    pub fn unmix(
        &mut self,
        x1: &mut [i16],
        x2: &mut [i16],
        pred_q13: [i32; 2],
        fs_khz: usize,
        n: usize,
    ) {
        x1[..2].copy_from_slice(&self.mid);
        x2[..2].copy_from_slice(&self.side);
        self.mid.copy_from_slice(&x1[n..n + 2]);
        self.side.copy_from_slice(&x2[n..n + 2]);

        let ramp = 8 * fs_khz;
        let denom_q16 = (1 << 16) / ramp as i32;
        let mut pred = self.prev_pred_q13;
        let delta = [0, 1].map(|i| rshift_round(smulbb(pred_q13[i] - pred[i], denom_q16), 16));
        for i in 0..n {
            if i < ramp {
                pred[0] += delta[0];
                pred[1] += delta[1];
            } else {
                pred = pred_q13;
            }
            let mid = x1[i + 1] as i32;
            let low = (x1[i] as i32 + x1[i + 2] as i32 + 2 * mid) << 9;
            let side = smlawb((x2[i + 1] as i32) << 8, low, pred[0]);
            let side = sat16(rshift_round(smlawb(side, mid << 11, pred[1]), 8));
            x2[i + 1] = side;
        }
        self.prev_pred_q13 = pred_q13;

        for (l, r) in x1[1..=n].iter_mut().zip(&mut x2[1..=n]) {
            let (mid, side) = (*l, *r);
            *l = mid.saturating_add(side);
            *r = mid.saturating_sub(side);
        }
    }
}
