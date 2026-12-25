//! Range decoder (RFC 6716, section 4.1).

const CODE_TOP: u32 = 1 << 31;
const CODE_BOT: u32 = CODE_TOP >> 8;

/// Entropy decoder for one Opus frame.
///
/// Range-coded symbols are read from the front of the buffer and raw bits from
/// the back. Reads past either end yield zeros, as the specification requires,
/// so decoding never fails.
#[derive(Clone)]
pub struct RangeDecoder<'a> {
    buf: &'a [u8],
    offs: usize,
    end_offs: usize,
    end_window: u64,
    end_bits: u32,
    nbits_total: i32,
    rng: u32,
    val: u32,
    rem: u32,
}

/// Position of the highest set bit plus one; zero for zero.
#[inline]
pub fn ilog(v: u32) -> i32 {
    32 - v.leading_zeros() as i32
}

/// Bits used by a coder in 1/8 bit units, rounded up.
#[inline]
pub fn tell_frac(nbits_total: i32, rng: u32) -> i32 {
    const CORRECTION: [u32; 8] = [35733, 38967, 42495, 46340, 50535, 55109, 60097, 65535];
    let l = ilog(rng);
    let r = rng >> (l - 16);
    let mut b = (r >> 12) - 8;
    b += (r > CORRECTION[b as usize]) as u32;
    (nbits_total << 3) - ((l << 3) + b as i32)
}

impl<'a> RangeDecoder<'a> {
    pub fn new(buf: &'a [u8]) -> Self {
        let mut d = Self {
            buf,
            offs: 0,
            end_offs: 0,
            end_window: 0,
            end_bits: 0,
            nbits_total: 9,
            rng: 128,
            val: 0,
            rem: 0,
        };
        d.rem = d.read_byte();
        d.val = 127 - (d.rem >> 1);
        d.normalize();
        d
    }

    /// Current range; equal to the encoder's final range after a clean decode.
    pub fn range(&self) -> u32 {
        self.rng
    }

    /// Size in bytes of the buffer in use.
    pub fn storage(&self) -> usize {
        self.buf.len()
    }

    /// Drops `n` bytes from the end of the buffer (used for redundant frames).
    pub fn shrink(&mut self, n: usize) {
        self.buf = &self.buf[..self.buf.len().saturating_sub(n)];
    }

    /// Marks every bit of the frame as consumed.
    pub fn consume_all(&mut self) {
        self.nbits_total += self.buf.len() as i32 * 8 - self.tell();
    }

    #[inline]
    fn read_byte(&mut self) -> u32 {
        match self.buf.get(self.offs) {
            Some(&b) => {
                self.offs += 1;
                b as u32
            }
            None => 0,
        }
    }

    #[inline]
    fn read_byte_from_end(&mut self) -> u32 {
        if self.end_offs < self.buf.len() {
            self.end_offs += 1;
            self.buf[self.buf.len() - self.end_offs] as u32
        } else {
            0
        }
    }

    #[inline]
    fn normalize(&mut self) {
        while self.rng <= CODE_BOT {
            self.nbits_total += 8;
            self.rng <<= 8;
            let prev = self.rem;
            self.rem = self.read_byte();
            let sym = ((prev << 8) | self.rem) >> 1;
            self.val = ((self.val << 8) + (255 & !sym)) & (CODE_TOP - 1);
        }
    }

    /// Bits consumed so far, rounded up.
    #[inline]
    pub fn tell(&self) -> i32 {
        self.nbits_total - ilog(self.rng)
    }

    /// Bits consumed so far in 1/8 bit units, rounded up.
    #[inline]
    pub fn tell_frac(&self) -> i32 {
        tell_frac(self.nbits_total, self.rng)
    }

    /// Cumulative frequency of the next symbol in a context with total `ft`.
    /// Must be followed by [`update`](Self::update) with the same `ft`.
    #[inline]
    pub fn decode(&mut self, ft: u32) -> u32 {
        let s = self.val / (self.rng / ft);
        ft - (s + 1).min(ft)
    }

    /// Removes the symbol spanning `[fl, fh)` out of `ft`.
    #[inline]
    pub fn update(&mut self, fl: u32, fh: u32, ft: u32) {
        let ext = self.rng / ft;
        let s = ext * (ft - fh);
        self.val = self.val.wrapping_sub(s);
        self.rng = if fl > 0 {
            ext * (fh - fl)
        } else {
            self.rng - s
        };
        self.normalize();
    }

    /// Decodes one bit whose probability of being set is `2^-logp`.
    #[inline]
    pub fn bit_logp(&mut self, logp: u32) -> bool {
        let s = self.rng >> logp;
        let bit = self.val < s;
        if bit {
            self.rng = s;
        } else {
            self.val -= s;
            self.rng -= s;
        }
        self.normalize();
        bit
    }

    /// Decodes a symbol from an inverse CDF scaled to `2^ftb` and ending in 0.
    #[inline]
    pub fn icdf(&mut self, icdf: &[u8], ftb: u32) -> usize {
        let r = self.rng >> ftb;
        let mut s = self.rng;
        let mut sym = 0;
        loop {
            let t = s;
            s = r * icdf[sym] as u32;
            if self.val >= s {
                self.val -= s;
                self.rng = t - s;
                self.normalize();
                return sym;
            }
            sym += 1;
        }
    }

    /// Decodes a uniformly distributed integer in `0..ft`, with `ft > 1`.
    pub fn uint(&mut self, ft: u32) -> u32 {
        let max = ft - 1;
        let ftb = ilog(max);
        if ftb > 8 {
            let ftb = (ftb - 8) as u32;
            let ft = (max >> ftb) + 1;
            let s = self.decode(ft);
            self.update(s, s + 1, ft);
            let t = (s << ftb) | self.bits(ftb);
            t.min(max)
        } else {
            let s = self.decode(ft);
            self.update(s, s + 1, ft);
            s
        }
    }

    /// Reads `n` raw bits (at most 25) from the end of the frame.
    #[inline]
    pub fn bits(&mut self, n: u32) -> u32 {
        while self.end_bits < n {
            self.end_window |= (self.read_byte_from_end() as u64) << self.end_bits;
            self.end_bits += 8;
        }
        let v = (self.end_window & ((1u64 << n) - 1)) as u32;
        self.end_window >>= n;
        self.end_bits -= n;
        self.nbits_total += n as i32;
        v
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn initial_state_matches_spec() {
        // Two header bits are the top bits of the first byte.
        let mut d = RangeDecoder::new(&[0b1010_0000, 0, 0, 0]);
        assert_eq!(d.tell(), 1);
        assert!(d.bit_logp(1));
        assert!(!d.bit_logp(1));
        assert!(d.bit_logp(1));
        assert_eq!(d.tell(), 4);
    }

    #[test]
    fn raw_bits_come_from_the_end() {
        let mut d = RangeDecoder::new(&[0, 0, 0xAB, 0xCD]);
        assert_eq!(d.bits(4), 0xD);
        assert_eq!(d.bits(12), 0xABC);
    }

    #[test]
    fn empty_buffer_reads_zeros() {
        let mut d = RangeDecoder::new(&[]);
        for _ in 0..100 {
            d.uint(1000);
            assert_eq!(d.bits(7), 0);
        }
    }
}
