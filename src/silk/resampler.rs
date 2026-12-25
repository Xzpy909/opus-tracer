//! Resampler between the internal SILK rate and the outer rate.
//!
//! The filters are not normative, but their delay is (section 4.2.9); this
//! follows the reference design so hybrid frames line up with the CELT layer.

use super::enc::tables::{RESAMPLER_1_3, RESAMPLER_1_4, RESAMPLER_1_6};
use super::math::*;
use super::tables::*;

const UP2_HQ_0: [i32; 3] = [1746, 14986, 39083 - 65536];
const UP2_HQ_1: [i32; 3] = [6854, 25769, 55542 - 65536];
const FIR_12_ORDER: usize = 8;
const DOWN_ORDER_FIR0: usize = 18;
const DOWN_ORDER_FIR1: usize = 24;
const DOWN_ORDER_FIR2: usize = 36;
const MAX_FIR_ORDER: usize = DOWN_ORDER_FIR2;
/// Longest input block processed at once when upsampling: 10 ms at 16 kHz.
const MAX_BATCH: usize = 160;
/// The same when downsampling: 10 ms at 48 kHz.
const MAX_DOWN_BATCH: usize = 480;

#[derive(Clone, Copy, PartialEq)]
enum Method {
    Copy,
    Up2,
    /// 2x upsampling followed by polyphase interpolation.
    IirFir,
    /// AR2 filter followed by a polyphase FIR with this many phases.
    DownFir {
        coefs: &'static [i16],
        order: usize,
        phases: i32,
    },
}

#[derive(Clone)]
pub struct Resampler {
    method: Method,
    iir: [i32; 6],
    fir: [i32; MAX_FIR_ORDER],
    delay_buf: [i16; 48],
    delay: usize,
    in_khz: usize,
    out_khz: usize,
    inv_ratio_q16: i32,
}

impl Resampler {
    /// For the decoder: `in_khz` is 8, 12 or 16; `out_khz` is 8, 12, 16, 24 or
    /// 48.
    pub fn new(in_khz: usize, out_khz: usize) -> Self {
        const DELAY: [[usize; 5]; 3] = [[4, 0, 2, 0, 0], [0, 9, 4, 7, 4], [0, 3, 12, 7, 7]];
        let delay = DELAY[in_khz / 4 - 2][rate_index(out_khz)];
        Self::with_delay(in_khz, out_khz, delay)
    }

    /// For the encoder, where the rates swap roles.
    pub fn for_encoder(in_khz: usize, out_khz: usize) -> Self {
        const DELAY: [[usize; 3]; 5] = [[6, 0, 3], [0, 7, 3], [0, 1, 10], [0, 2, 6], [18, 10, 12]];
        let delay = DELAY[rate_index(in_khz)][rate_index(out_khz)];
        Self::with_delay(in_khz, out_khz, delay)
    }

    fn with_delay(in_khz: usize, out_khz: usize, delay: usize) -> Self {
        let down = |coefs, order, phases| Method::DownFir {
            coefs,
            order,
            phases,
        };
        let method = match (in_khz, out_khz) {
            (i, o) if i == o => Method::Copy,
            (i, o) if o == 2 * i => Method::Up2,
            (i, o) if o > i => Method::IirFir,
            (i, o) if 3 * i == 4 * o => down(&RESAMPLER_3_4, DOWN_ORDER_FIR0, 3),
            (i, o) if 2 * i == 3 * o => down(&RESAMPLER_2_3, DOWN_ORDER_FIR0, 2),
            (i, o) if i == 2 * o => down(&RESAMPLER_1_2, DOWN_ORDER_FIR1, 1),
            (i, o) if i == 3 * o => down(&RESAMPLER_1_3, DOWN_ORDER_FIR2, 1),
            (i, o) if i == 4 * o => down(&RESAMPLER_1_4, DOWN_ORDER_FIR2, 1),
            _ => down(&RESAMPLER_1_6, DOWN_ORDER_FIR2, 1),
        };
        let up2x = (method == Method::IirFir) as u32;
        let (fin, fout) = (in_khz as i32 * 1000, out_khz as i32 * 1000);
        let mut inv_ratio_q16 = ((fin << (14 + up2x)) / fout) << 2;
        while smulww(inv_ratio_q16, fout) < fin << up2x {
            inv_ratio_q16 += 1;
        }
        Self {
            method,
            iir: [0; 6],
            fir: [0; MAX_FIR_ORDER],
            delay_buf: [0; 48],
            delay,
            in_khz,
            out_khz,
            inv_ratio_q16,
        }
    }

    /// Resamples a whole number of milliseconds of input.
    pub fn process(&mut self, out: &mut [i16], input: &[i16]) {
        let n = self.in_khz - self.delay;
        let mut first = self.delay_buf;
        first[self.delay..self.in_khz].copy_from_slice(&input[..n]);
        let (head, tail) = out.split_at_mut(self.out_khz);
        self.run(head, &first[..self.in_khz]);
        self.run(tail, &input[n..input.len() - self.delay]);
        self.delay_buf[..self.delay].copy_from_slice(&input[input.len() - self.delay..]);
    }

    fn run(&mut self, out: &mut [i16], input: &[i16]) {
        match self.method {
            Method::Copy => out[..input.len()].copy_from_slice(input),
            Method::Up2 => up2_hq(&mut self.iir, out, input),
            Method::IirFir => self.iir_fir(out, input),
            Method::DownFir {
                coefs,
                order,
                phases,
            } => self.down_fir(out, input, coefs, order, phases),
        }
    }

    fn iir_fir(&mut self, out: &mut [i16], input: &[i16]) {
        let mut buf = [0i16; 2 * MAX_BATCH + FIR_12_ORDER];
        for (b, &s) in buf.iter_mut().zip(&self.fir[..FIR_12_ORDER]) {
            *b = s as i16;
        }
        let mut out = out.iter_mut();
        for block in input.chunks(self.in_khz * 10) {
            let n = 2 * block.len();
            up2_hq(
                &mut self.iir,
                &mut buf[FIR_12_ORDER..FIR_12_ORDER + n],
                block,
            );
            let max = (n as i32) << 16;
            let mut index = 0;
            while index < max {
                let phase = smulwb(index & 0xffff, 12) as usize;
                let x = &buf[(index >> 16) as usize..][..FIR_12_ORDER];
                let (c0, c1) = (
                    &RESAMPLER_FRAC_FIR_12[phase],
                    &RESAMPLER_FRAC_FIR_12[11 - phase],
                );
                let mut acc = 0i32;
                for k in 0..4 {
                    acc = acc.wrapping_add(x[k] as i32 * c0[k] as i32);
                    acc = acc.wrapping_add(x[7 - k] as i32 * c1[k] as i32);
                }
                if let Some(o) = out.next() {
                    *o = sat16(rshift_round(acc, 15));
                }
                index += self.inv_ratio_q16;
            }
            buf.copy_within(n..n + FIR_12_ORDER, 0);
        }
        for (s, &b) in self.fir.iter_mut().zip(&buf[..FIR_12_ORDER]) {
            *s = b as i32;
        }
    }

    fn down_fir(
        &mut self,
        out: &mut [i16],
        input: &[i16],
        coefs: &[i16],
        order: usize,
        phases: i32,
    ) {
        let (ar, fir) = coefs.split_at(2);
        let half = order / 2;
        let mut buf = [0i32; MAX_DOWN_BATCH + MAX_FIR_ORDER];
        buf[..order].copy_from_slice(&self.fir[..order]);
        let mut out = out.iter_mut();
        for block in input.chunks(self.in_khz * 10) {
            let n = block.len();
            for (b, &x) in buf[order..].iter_mut().zip(block) {
                let v = self.iir[0].wrapping_add((x as i32) << 8);
                *b = v;
                let v = v.wrapping_shl(2);
                self.iir[0] = smlawb(self.iir[1], v, ar[0] as i32);
                self.iir[1] = smulwb(v, ar[1] as i32);
            }
            let max = (n as i32) << 16;
            let mut index = 0;
            while index < max {
                let x = &buf[(index >> 16) as usize..][..order];
                let phase = smulwb(index & 0xffff, phases) as usize;
                let c0 = &fir[phase * half..][..half];
                let c1 = &fir[(phases as usize - 1 - phase) * half..][..half];
                let mut acc = 0i32;
                if phases == 1 {
                    for k in 0..half {
                        acc = smlawb(acc, x[k].wrapping_add(x[order - 1 - k]), c0[k] as i32);
                    }
                } else {
                    for k in 0..half {
                        acc = smlawb(acc, x[k], c0[k] as i32);
                        acc = smlawb(acc, x[order - 1 - k], c1[k] as i32);
                    }
                }
                if let Some(o) = out.next() {
                    *o = sat16(rshift_round(acc, 6));
                }
                index += self.inv_ratio_q16;
            }
            buf.copy_within(n..n + order, 0);
        }
        self.fir[..order].copy_from_slice(&buf[..order]);
    }
}

fn rate_index(khz: usize) -> usize {
    match khz {
        8 => 0,
        12 => 1,
        16 => 2,
        24 => 3,
        _ => 4,
    }
}

/// 2x upsampler built from two chains of three first-order allpass sections.
fn up2_hq(s: &mut [i32; 6], out: &mut [i16], input: &[i16]) {
    fn chain(s: &mut [i32], c: &[i32; 3], x: i32) -> i16 {
        let step = |s: &mut i32, x: i32, c: i32, bias: bool| {
            let y = x.wrapping_sub(*s);
            let v = if bias { smlawb(y, y, c) } else { smulwb(y, c) };
            let o = s.wrapping_add(v);
            *s = x.wrapping_add(v);
            o
        };
        let v = step(&mut s[0], x, c[0], false);
        let v = step(&mut s[1], v, c[1], false);
        let v = step(&mut s[2], v, c[2], true);
        sat16(rshift_round(v, 10))
    }
    let (even, odd) = s.split_at_mut(3);
    for (o, &x) in out.chunks_exact_mut(2).zip(input) {
        let x = (x as i32) << 10;
        o[0] = chain(even, &UP2_HQ_0, x);
        o[1] = chain(odd, &UP2_HQ_1, x);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn output_length_and_dc_gain() {
        for fin in [8, 12, 16] {
            for fout in [8, 12, 16, 24, 48] {
                let mut r = Resampler::new(fin, fout);
                let input = vec![10000i16; fin * 20];
                let mut out = vec![0i16; fout * 20];
                r.process(&mut out, &input);
                r.process(&mut out, &input);
                for &v in &out {
                    assert!((v - 10000).abs() < 100, "{fin}->{fout}: {v}");
                }
            }
        }
    }
}
