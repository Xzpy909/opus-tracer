//! Range encoder (RFC 6716, section 5.1).

use crate::range::{ilog, tell_frac};

const CODE_TOP: u32 = 1 << 31;
const CODE_BOT: u32 = CODE_TOP >> 8;
const CODE_SHIFT: u32 = 23;

/// Longest compressed frame.
pub const MAX_FRAME_BYTES: usize = 1275;

/// Entropy coder for one Opus frame.
///
/// Range-coded symbols are written from the front of the buffer and raw bits
/// from the back. Cloning it is cheap enough to try out alternatives.
#[derive(Clone)]
pub struct RangeEncoder {
    buf: [u8; MAX_FRAME_BYTES],
    storage: usize,
    offs: usize,
    end_offs: usize,
    end_window: u64,
    end_bits: u32,
    nbits_total: i32,
    rng: u32,
    val: u32,
    /// Byte held back because a carry may still change it.
    rem: Option<u8>,
    /// Number of 0xff bytes held back after `rem`.
    ext: u32,
    overflow: bool,
}

impl RangeEncoder {
    /// Starts a frame of at most `size` bytes.
    pub fn new(size: usize) -> Self {
        assert!(size <= MAX_FRAME_BYTES);
        RangeEncoder {
            buf: [0; MAX_FRAME_BYTES],
            storage: size,
            offs: 0,
            end_offs: 0,
            end_window: 0,
            end_bits: 0,
            nbits_total: 33,
            rng: CODE_TOP,
            val: 0,
            rem: None,
            ext: 0,
            overflow: false,
        }
    }

    /// Current range, which a decoder in the same state shares.
    pub fn range(&self) -> u32 {
        self.rng
    }

    /// Size in bytes of the frame.
    pub fn storage(&self) -> usize {
        self.storage
    }

    /// True once more was written than fits.
    #[cfg(test)]
    pub fn overflowed(&self) -> bool {
        self.overflow
    }

    /// Bits used so far, rounded up.
    #[inline]
    pub fn tell(&self) -> i32 {
        self.nbits_total - ilog(self.rng)
    }

    /// Bits used so far in 1/8 bit units, rounded up.
    #[inline]
    pub fn tell_frac(&self) -> i32 {
        tell_frac(self.nbits_total, self.rng)
    }

    /// Counts every bit of the frame as used.
    pub fn consume_all(&mut self) {
        self.nbits_total += self.storage as i32 * 8 - self.tell();
    }

    fn write_byte(&mut self, v: u8) {
        if self.offs + self.end_offs < self.storage {
            self.buf[self.offs] = v;
            self.offs += 1;
        } else {
            self.overflow = true;
        }
    }

    fn write_byte_at_end(&mut self, v: u8) {
        if self.offs + self.end_offs < self.storage {
            self.end_offs += 1;
            self.buf[self.storage - self.end_offs] = v;
        } else {
            self.overflow = true;
        }
    }

    /// Outputs a 9-bit symbol whose top bit is a carry.
    fn carry_out(&mut self, c: u32) {
        if c == 0xff {
            self.ext += 1;
            return;
        }
        let carry = (c >> 8) as u8;
        if let Some(rem) = self.rem {
            self.write_byte(rem.wrapping_add(carry));
        }
        for _ in 0..self.ext {
            self.write_byte(0xffu8.wrapping_add(carry));
        }
        self.ext = 0;
        self.rem = Some(c as u8);
    }

    #[inline]
    fn normalize(&mut self) {
        while self.rng <= CODE_BOT {
            self.carry_out(self.val >> CODE_SHIFT);
            self.val = (self.val << 8) & (CODE_TOP - 1);
            self.rng <<= 8;
            self.nbits_total += 8;
        }
    }

    /// Encodes the symbol spanning `[fl, fh)`, in steps of `r`, out of `ft`.
    #[inline]
    fn encode_scaled(&mut self, r: u32, fl: u32, fh: u32, ft: u32) {
        if fl > 0 {
            self.val += self.rng - r * (ft - fl);
            self.rng = r * (fh - fl);
        } else {
            self.rng -= r * (ft - fh);
        }
        self.normalize();
    }

    /// Encodes the symbol spanning `[fl, fh)` out of `ft`.
    #[inline]
    pub fn encode(&mut self, fl: u32, fh: u32, ft: u32) {
        self.encode_scaled(self.rng / ft, fl, fh, ft);
    }

    /// Encodes one bit whose probability of being set is `2^-logp`.
    #[inline]
    pub fn bit_logp(&mut self, bit: bool, logp: u32) {
        let s = self.rng >> logp;
        let r = self.rng - s;
        if bit {
            self.val += r;
            self.rng = s;
        } else {
            self.rng = r;
        }
        self.normalize();
    }

    /// Encodes `sym` with an inverse CDF scaled to `2^ftb`.
    #[inline]
    pub fn icdf(&mut self, sym: usize, icdf: &[u8], ftb: u32) {
        let ft = 1 << ftb;
        let fl = if sym > 0 {
            ft - icdf[sym - 1] as u32
        } else {
            0
        };
        let fh = ft - icdf[sym] as u32;
        self.encode_scaled(self.rng >> ftb, fl, fh, ft);
    }

    /// Encodes `v`, uniformly distributed in `0..ft`, with `ft > 1`.
    pub fn uint(&mut self, v: u32, ft: u32) {
        let max = ft - 1;
        let ftb = ilog(max);
        if ftb > 8 {
            let ftb = (ftb - 8) as u32;
            let hi = v >> ftb;
            self.encode(hi, hi + 1, (max >> ftb) + 1);
            self.bits(v & ((1 << ftb) - 1), ftb);
        } else {
            self.encode(v, v + 1, ft);
        }
    }

    /// Writes `n` raw bits (at most 25) at the end of the frame.
    #[inline]
    pub fn bits(&mut self, v: u32, n: u32) {
        if self.end_bits + n > 32 {
            while self.end_bits >= 8 {
                self.write_byte_at_end(self.end_window as u8);
                self.end_window >>= 8;
                self.end_bits -= 8;
            }
        }
        self.end_window |= (v as u64) << self.end_bits;
        self.end_bits += n;
        self.nbits_total += n as i32;
    }

    /// Overwrites the first `n` bits of the frame, which must have been
    /// encoded with probabilities that are powers of two.
    pub fn patch_initial_bits(&mut self, v: u32, n: u32) {
        let shift = 8 - n;
        let mask = ((1u32 << n) - 1) << shift;
        let patch = |b: u8| (b & !(mask as u8)) | (v << shift) as u8;
        if self.offs > 0 {
            self.buf[0] = patch(self.buf[0]);
        } else if let Some(rem) = self.rem {
            self.rem = Some(patch(rem));
        } else if self.rng <= CODE_TOP >> n {
            self.val = (self.val & !(mask << CODE_SHIFT)) | v << (CODE_SHIFT + shift);
        } else {
            self.overflow = true;
        }
    }

    /// Reduces the size of the frame. What was written must still fit.
    pub fn shrink(&mut self, size: usize) {
        debug_assert!(self.offs + self.end_offs <= size && size <= self.storage);
        let from = self.storage - self.end_offs;
        self.buf
            .copy_within(from..self.storage, size - self.end_offs);
        self.storage = size;
    }

    /// Flushes the coder. The frame is then complete.
    pub fn finish(&mut self) {
        // Output the fewest bits that make the rest irrelevant.
        let mut l = 32 - ilog(self.rng);
        let mut mask = (CODE_TOP - 1) >> l;
        let mut end = self.val.wrapping_add(mask) & !mask;
        if (end | mask) >= self.val + self.rng {
            l += 1;
            mask >>= 1;
            end = (self.val + mask) & !mask;
        }
        while l > 0 {
            self.carry_out(end >> CODE_SHIFT);
            end = (end << 8) & (CODE_TOP - 1);
            l -= 8;
        }
        if self.rem.is_some() || self.ext > 0 {
            self.carry_out(0);
        }
        while self.end_bits >= 8 {
            self.write_byte_at_end(self.end_window as u8);
            self.end_window >>= 8;
            self.end_bits -= 8;
        }
        if self.overflow {
            return;
        }
        self.buf[self.offs..self.storage - self.end_offs].fill(0);
        if self.end_bits > 0 {
            if self.end_offs >= self.storage {
                self.overflow = true;
                return;
            }
            let spare = -l;
            if self.offs + self.end_offs >= self.storage && spare < self.end_bits as i32 {
                self.end_window &= (1 << spare) - 1;
                self.overflow = true;
            }
            self.buf[self.storage - self.end_offs - 1] |= self.end_window as u8;
        }
    }

    /// The frame, valid after [`finish`](Self::finish).
    pub fn bytes(&self) -> &[u8] {
        &self.buf[..self.storage]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::range::RangeDecoder;

    #[test]
    fn decoder_reads_back_random_symbols() {
        const ICDF: [u8; 4] = [200, 90, 3, 0];
        let mut seed = 7u32;
        let mut next = |n: u32| {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (seed >> 8) % n
        };
        for round in 0..200 {
            let mut enc = RangeEncoder::new(400);
            let mut log = Vec::new();
            for _ in 0..200 {
                let (kind, param) = (next(4), next(24) + 1);
                let v = match kind {
                    0 => next(2),
                    1 => next(4),
                    2 => next(param * 5000 + 1),
                    _ => next(1 << (param % 10 + 1)),
                };
                match kind {
                    0 => enc.bit_logp(v != 0, param % 15 + 1),
                    1 => enc.icdf(v as usize, &ICDF, 8),
                    2 => enc.uint(v, param * 5000 + 1),
                    _ => enc.bits(v, param % 10 + 1),
                }
                log.push((kind, param, v, enc.tell(), enc.tell_frac()));
            }
            assert!(!enc.overflowed());
            if round % 2 == 0 {
                enc.shrink(enc.tell() as usize / 8 + 1);
            }
            enc.finish();
            assert!(!enc.overflowed());
            let mut dec = RangeDecoder::new(enc.bytes());
            for (kind, param, v, tell, frac) in log {
                let got = match kind {
                    0 => dec.bit_logp(param % 15 + 1) as u32,
                    1 => dec.icdf(&ICDF, 8) as u32,
                    2 => dec.uint(param * 5000 + 1),
                    _ => dec.bits(param % 10 + 1),
                };
                assert_eq!((got, dec.tell(), dec.tell_frac()), (v, tell, frac));
            }
            assert_eq!(dec.range(), enc.range());
        }
    }

    #[test]
    fn initial_bits_can_be_patched() {
        for extra in 0..6 {
            let mut enc = RangeEncoder::new(20);
            enc.icdf(0, &[192, 0], 8);
            for i in 0..extra {
                enc.uint(i, 1000);
            }
            enc.patch_initial_bits(0b10, 2);
            enc.finish();
            assert_eq!(enc.bytes()[0] >> 6, 0b10);
        }
    }
}
