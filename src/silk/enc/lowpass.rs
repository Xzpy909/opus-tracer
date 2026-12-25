//! Variable low-pass filter that smooths over changes of the internal rate.

use super::super::math::*;
use super::tables::*;

/// Steps from full bandwidth to the narrowest filter.
const TRANSITION_FRAMES: i32 = 256;

#[derive(Clone, Default)]
pub struct LowPass {
    state: [i32; 2],
    step: i32,
    /// Direction and speed of the transition; 0 when the filter is off.
    pub mode: i32,
    /// Internal rate to resume after a reset, or 0.
    pub saved_khz: usize,
}

impl LowPass {
    pub fn clear(&mut self) {
        self.state = [0; 2];
    }

    pub fn at_start(&self) -> bool {
        self.step <= 0
    }

    pub fn at_end(&self) -> bool {
        self.step >= TRANSITION_FRAMES
    }

    pub fn start_down(&mut self) {
        self.step = TRANSITION_FRAMES;
        self.clear();
    }

    pub fn start_up(&mut self) {
        self.step = 0;
        self.clear();
    }

    pub fn process(&mut self, x: &mut [i16]) {
        if self.mode == 0 {
            return;
        }
        let pos_q16 = (TRANSITION_FRAMES - self.step) << 10;
        let (i, frac) = ((pos_q16 >> 16) as usize, pos_q16 & 0xffff);
        self.step = (self.step + self.mode).clamp(0, TRANSITION_FRAMES);

        fn mix<const N: usize>(table: &[[i32; N]; 5], i: usize, frac: i32) -> [i32; N] {
            let Some(next) = table.get(i + 1) else {
                return table[i];
            };
            core::array::from_fn(|k| {
                let diff = next[k] - table[i][k];
                if frac < 32768 {
                    smlawb(table[i][k], diff, frac)
                } else {
                    smlawb(next[k], diff, frac - 65536)
                }
            })
        }
        let b = mix(&TRANSITION_LP_B_Q28, i, frac);
        let a = mix(&TRANSITION_LP_A_Q28, i, frac).map(|a| -a);
        let s = &mut self.state;
        for x in x {
            let v = *x as i32;
            let out_q14 = smlawb(s[0], b[0], v) << 2;
            let feedback = |a: i32| {
                let low = rshift_round(smulwb(out_q14, a & 0x3fff), 14);
                smlawb(low, out_q14, a >> 14)
            };
            s[0] = smlawb(s[1].wrapping_add(feedback(a[0])), b[1], v);
            s[1] = smlawb(feedback(a[1]), b[2], v);
            *x = sat16(out_q14.wrapping_add((1 << 14) - 1) >> 14);
        }
    }
}
