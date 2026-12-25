//! Voice activity detection from the energy of four bands against a tracked
//! noise floor.

use super::super::math::*;
use super::super::MAX_FRAME_LENGTH;

const BANDS: usize = 4;

#[derive(Clone)]
pub struct Vad {
    filters: [[i32; 2]; 3],
    /// Energy of each band's last subframe, reused in the next frame.
    carry: [i32; BANDS],
    ratio_smooth_q8: [i32; BANDS],
    high_pass: i16,
    noise: [i32; BANDS],
    inv_noise: [i32; BANDS],
    counter: i32,
}

/// Findings for one frame.
#[derive(Clone, Copy, Default)]
pub struct Activity {
    pub speech_q8: i32,
    /// Balance of low against high frequencies.
    pub tilt_q15: i32,
    pub quality_q15: [i32; BANDS],
}

fn bias(band: usize) -> i32 {
    50 / (band as i32 + 1)
}

fn add_pos_sat(a: i32, b: i32) -> i32 {
    (a as u32).wrapping_add(b as u32).min(i32::MAX as u32) as i32
}

/// Splits `x` into two critically sampled bands.
fn split(x: &[i16], s: &mut [i32; 2], low: &mut [i16], high: &mut [i16]) {
    for ((x, lo), hi) in x.chunks_exact(2).zip(low).zip(high) {
        let even = (x[0] as i32) << 10;
        let y = even.wrapping_sub(s[0]);
        let v = smlawb(y, y, -24290);
        let a = s[0].wrapping_add(v);
        s[0] = even.wrapping_add(v);
        let odd = (x[1] as i32) << 10;
        let v = smulwb(odd.wrapping_sub(s[1]), 5394 << 1);
        let b = s[1].wrapping_add(v);
        s[1] = odd.wrapping_add(v);
        *lo = sat16(rshift_round(b.wrapping_add(a), 11));
        *hi = sat16(rshift_round(b.wrapping_sub(a), 11));
    }
}

impl Vad {
    pub fn new() -> Self {
        let noise = core::array::from_fn(|b| 100 * bias(b));
        Vad {
            filters: [[0; 2]; 3],
            carry: [0; BANDS],
            ratio_smooth_q8: [100 * 256; BANDS],
            high_pass: 0,
            noise,
            inv_noise: noise.map(|n| i32::MAX / n),
            counter: 15,
        }
    }

    /// `x` is one frame of 10 or 20 ms at `fs_khz`.
    pub fn analyze(&mut self, x: &[i16], fs_khz: usize) -> Activity {
        const HALF: usize = MAX_FRAME_LENGTH / 2;
        let n = x.len();
        let mut bands = [[0i16; HALF]; BANDS];
        let [b0, b1, b2, b3] = &mut bands;
        let (mut l1, mut l2) = ([0i16; HALF], [0i16; HALF]);
        let [f0, f1, f2] = &mut self.filters;
        split(x, f0, &mut l1[..n / 2], b3);
        split(&l1[..n / 2], f1, &mut l2[..n / 4], b2);
        split(&l2[..n / 4], f2, &mut b0[..n / 8], b1);

        // Differentiate the lowest band.
        for v in &mut b0[..n / 8] {
            let half = *v >> 1;
            *v = half.wrapping_sub(self.high_pass);
            self.high_pass = half;
        }

        let mut nrg = self.carry;
        for (b, (nrg, x)) in nrg.iter_mut().zip(&bands).enumerate() {
            let len = n >> (BANDS - b).min(BANDS - 1) >> 2;
            for (s, x) in x[..4 * len].chunks_exact(len).enumerate() {
                let e = x.iter().fold(0i32, |e, &v| {
                    let v = (v >> 3) as i32;
                    e.wrapping_add(v * v)
                });
                *nrg = add_pos_sat(*nrg, if s < 3 { e } else { e >> 1 });
                self.carry[b] = e;
            }
        }
        self.track_noise(&nrg);

        const TILT_WEIGHTS: [i32; BANDS] = [30000, 6000, -12000, -12000];
        let mut sum_sq = 0i32;
        let mut tilt = 0;
        let mut ratio_q8 = [256; BANDS];
        for b in 0..BANDS {
            let speech = nrg[b] - self.noise[b];
            if speech <= 0 {
                continue;
            }
            ratio_q8[b] = if nrg[b] as u32 & 0xff80_0000 == 0 {
                (nrg[b] << 8) / (self.noise[b] + 1)
            } else {
                nrg[b] / ((self.noise[b] >> 8) + 1)
            };
            let mut snr_q7 = lin2log(ratio_q8[b]) - 8 * 128;
            sum_sq += smulbb(snr_q7, snr_q7);
            if speech < 1 << 20 {
                snr_q7 = smulwb(sqrt_approx(speech) << 6, snr_q7);
            }
            tilt = smlawb(tilt, TILT_WEIGHTS[b], snr_q7);
        }
        let snr_db_q7 = (3 * sqrt_approx(sum_sq / BANDS as i32)) as i16 as i32;
        let mut sa_q15 = sigm_q15(smulwb(45000, snr_db_q7) - 128);

        // Scale down at low power.
        let mut speech = (0..BANDS).fold(0i32, |s, b| {
            s.wrapping_add((b as i32 + 1).wrapping_mul((nrg[b] - self.noise[b]) >> 4))
        });
        if n == 20 * fs_khz {
            speech >>= 1;
        }
        if speech <= 0 {
            sa_q15 >>= 1;
        } else if speech < 16384 {
            sa_q15 = smulwb(32768 + sqrt_approx(speech << 16), sa_q15);
        }

        let mut coef = smulwb(4096, smulwb(sa_q15, sa_q15));
        if n == 10 * fs_khz {
            coef >>= 1;
        }
        let mut quality_q15 = [0; BANDS];
        for b in 0..BANDS {
            let r = &mut self.ratio_smooth_q8[b];
            *r = smlawb(*r, ratio_q8[b].wrapping_sub(*r), coef);
            let snr_q7 = 3 * (lin2log(*r) - 8 * 128);
            quality_q15[b] = sigm_q15((snr_q7 - 16 * 128) >> 4);
        }
        Activity {
            speech_q8: (sa_q15 >> 7).min(255),
            tilt_q15: (sigm_q15(tilt) - 16384) << 1,
            quality_q15,
        }
    }

    fn track_noise(&mut self, nrg: &[i32; BANDS]) {
        // Adapt faster at the start.
        let min_coef = if self.counter < 1000 {
            let c = 32767 / ((self.counter >> 4) + 1);
            self.counter += 1;
            c
        } else {
            0
        };
        for b in 0..BANDS {
            let noise = self.noise[b];
            let e = add_pos_sat(nrg[b], bias(b));
            let inv = i32::MAX / e;
            let coef = if e > noise << 3 {
                1024 >> 3
            } else if e < noise {
                1024
            } else {
                smulwb(smulww(inv, noise), 1024 << 1)
            };
            let inv_noise = &mut self.inv_noise[b];
            *inv_noise = smlawb(*inv_noise, inv - *inv_noise, coef.max(min_coef));
            self.noise[b] = (i32::MAX / *inv_noise).min(0x00ff_ffff);
        }
    }
}
