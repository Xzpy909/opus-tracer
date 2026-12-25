//! Bit allocation (section 4.3.3 of RFC 6716). All quantities are in 1/8 bit
//! unless noted otherwise.

use super::tables::*;
use super::{BITRES, NB_BANDS};
use crate::range::RangeDecoder;

pub const MAX_FINE_BITS: i32 = 8;
const ALLOC_STEPS: u32 = 6;
const FINE_OFFSET: i32 = 21;

pub struct Allocation {
    /// Shape budget per band.
    pub pulses: [i32; NB_BANDS],
    /// Fine energy bits per channel (whole bits).
    pub fine: [i32; NB_BANDS],
    /// Bands that get leftover bits only in the second pass.
    pub low_priority: [bool; NB_BANDS],
    pub coded_bands: usize,
    pub intensity: usize,
    pub dual_stereo: bool,
    pub balance: i32,
}

pub struct AllocParams<'a> {
    pub start: usize,
    pub end: usize,
    pub channels: usize,
    pub lm: usize,
    pub trim: i32,
    pub total: i32,
    pub boosts: &'a [i32; NB_BANDS],
    pub caps: &'a [i32; NB_BANDS],
}

/// Where the choices made while allocating come from: a decoder reads them,
/// an encoder makes and writes them.
pub trait Choices {
    /// Whether band `coded - 1`, which would get `bits`, is the last one
    /// worth coding.
    fn stop_at(&mut self, coded: usize, bits: i32) -> bool;
    /// First band coded in intensity stereo, `start..=coded`.
    fn intensity(&mut self, start: usize, coded: usize) -> usize;
    fn dual_stereo(&mut self) -> bool;
}

impl Choices for RangeDecoder<'_> {
    fn stop_at(&mut self, _: usize, _: i32) -> bool {
        self.bit_logp(1)
    }

    fn intensity(&mut self, start: usize, coded: usize) -> usize {
        start + self.uint((coded + 1 - start) as u32) as usize
    }

    fn dual_stereo(&mut self) -> bool {
        self.bit_logp(1)
    }
}

pub fn width(j: usize) -> i32 {
    (EBANDS[j + 1] - EBANDS[j]) as i32
}

/// Largest useful allocation for each band.
pub fn caps(lm: usize, channels: usize) -> [i32; NB_BANDS] {
    let row = &CACHE_CAPS[2 * lm + channels - 1];
    std::array::from_fn(|i| ((row[i] as i32 + 64) * channels as i32 * (width(i) << lm)) >> 2)
}

pub fn allocate(choices: &mut impl Choices, p: &AllocParams) -> Allocation {
    let (start, end, lm) = (p.start, p.end, p.lm);
    let c = p.channels as i32;
    let floor = c << BITRES;
    let mut total = p.total.max(0);

    // Set bits aside for the band-skipping, intensity and dual-stereo flags.
    let skip_rsv = if total >= 1 << BITRES { 1 << BITRES } else { 0 };
    total -= skip_rsv;
    let mut intensity_rsv = 0;
    let mut dual_rsv = 0;
    if p.channels == 2 {
        intensity_rsv = LOG2_FRAC_TABLE[end - start];
        if intensity_rsv > total {
            intensity_rsv = 0;
        } else {
            total -= intensity_rsv;
            dual_rsv = if total >= 1 << BITRES { 1 << BITRES } else { 0 };
            total -= dual_rsv;
        }
    }

    let mut thresh = [0i32; NB_BANDS];
    let mut tilt = [0i32; NB_BANDS];
    for j in start..end {
        let n = width(j);
        thresh[j] = floor.max((((3 * n) << lm) << BITRES) >> 4);
        tilt[j] =
            (c * n * (p.trim - 5 - lm as i32) * (end - j - 1) as i32 * (1 << (lm + BITRES))) >> 6;
        if n << lm == 1 {
            tilt[j] -= floor;
        }
    }

    // Total size of an allocation once bands below their threshold are cut.
    let cost = |bits: &dyn Fn(usize) -> i32| {
        let mut sum = 0;
        let mut done = false;
        for j in (start..end).rev() {
            let b = bits(j);
            if b >= thresh[j] || done {
                done = true;
                sum += b.min(p.caps[j]);
            } else if b >= floor {
                sum += floor;
            }
        }
        sum
    };
    let tilted = |q: usize, j: usize| {
        let b = (c * width(j) * ALLOC_VECTORS[q][j] as i32) << lm >> 2;
        if b > 0 {
            (b + tilt[j]).max(0)
        } else {
            0
        }
    };

    // Find the two static allocations that bracket the budget.
    let mut lo = 1usize;
    let mut hi = ALLOC_VECTORS.len() - 1;
    while lo <= hi {
        let mid = (lo + hi) >> 1;
        if cost(&|j| tilted(mid, j) + p.boosts[j]) > total {
            hi = mid - 1;
        } else {
            lo = mid + 1;
        }
    }
    let hi = lo;
    let lo = lo - 1;

    let mut skip_start = start;
    let mut bits1 = [0i32; NB_BANDS];
    let mut bits2 = [0i32; NB_BANDS];
    for j in start..end {
        let mut b1 = tilted(lo, j);
        let mut b2 = if hi >= ALLOC_VECTORS.len() {
            let cap = p.caps[j];
            if cap > 0 {
                (cap + tilt[j]).max(0)
            } else {
                cap
            }
        } else {
            tilted(hi, j)
        };
        if lo > 0 {
            b1 += p.boosts[j];
        }
        b2 += p.boosts[j];
        if p.boosts[j] > 0 {
            skip_start = j;
        }
        bits1[j] = b1;
        bits2[j] = (b2 - b1).max(0);
    }

    // Interpolate between them.
    let mixed = |t: i32, j: usize| bits1[j] + ((t * bits2[j]) >> ALLOC_STEPS);
    let (mut lo, mut hi) = (0, 1 << ALLOC_STEPS);
    for _ in 0..ALLOC_STEPS {
        let mid = (lo + hi) >> 1;
        if cost(&|j| mixed(mid, j)) > total {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    let mut bits = [0i32; NB_BANDS];
    let mut sum = 0;
    let mut done = false;
    for j in (start..end).rev() {
        let mut b = mixed(lo, j);
        if b >= thresh[j] || done {
            done = true;
        } else {
            b = if b >= floor { floor } else { 0 };
        }
        bits[j] = b.min(p.caps[j]);
        sum += bits[j];
    }

    // Skip trailing bands that are too poor to be worth coding.
    let span = |to: usize| (EBANDS[to] - EBANDS[start]) as i32;
    let mut coded = end;
    loop {
        let j = coded - 1;
        if j <= skip_start {
            total += skip_rsv;
            break;
        }
        let left = total - sum;
        let per_bin = left / span(coded);
        let rem = (left - span(coded) * per_bin - span(j)).max(0);
        let mut band_bits = bits[j] + per_bin * width(j) + rem;
        if band_bits >= thresh[j].max(floor + (1 << BITRES)) {
            if choices.stop_at(coded, band_bits) {
                break;
            }
            sum += 1 << BITRES;
            band_bits -= 1 << BITRES;
        }
        sum -= bits[j] + intensity_rsv;
        if intensity_rsv > 0 {
            intensity_rsv = LOG2_FRAC_TABLE[j - start];
        }
        sum += intensity_rsv;
        bits[j] = if band_bits >= floor { floor } else { 0 };
        sum += bits[j];
        coded -= 1;
    }

    let intensity = if intensity_rsv > 0 {
        choices.intensity(start, coded)
    } else {
        0
    };
    if intensity <= start {
        total += dual_rsv;
        dual_rsv = 0;
    }
    let dual_stereo = dual_rsv > 0 && choices.dual_stereo();

    // Spread what is left over the coded bands.
    let mut left = total - sum;
    let per_bin = left / span(coded);
    left -= span(coded) * per_bin;
    for (j, b) in bits.iter_mut().enumerate().take(coded).skip(start) {
        *b += per_bin * width(j);
    }
    for (j, b) in bits.iter_mut().enumerate().take(coded).skip(start) {
        let extra = left.min(width(j));
        *b += extra;
        left -= extra;
    }

    // Split each band between fine energy and shape.
    let stereo = c - 1;
    let mut fine = [0i32; NB_BANDS];
    let mut low_priority = [false; NB_BANDS];
    let mut balance = 0;
    for j in start..coded {
        let n = width(j) << lm;
        let bit = bits[j] + balance;
        let mut excess;
        if n > 1 {
            excess = (bit - p.caps[j]).max(0);
            bits[j] = bit - excess;
            let extra_dof = c == 2 && n > 2 && !dual_stereo && j < intensity;
            let den = c * n + extra_dof as i32;
            let nc_log_n = den * (LOG_N[j] + ((lm as i32) << BITRES));
            let mut offset = (nc_log_n >> 1) - den * FINE_OFFSET;
            if n == 2 {
                offset += den << BITRES >> 2;
            }
            if bits[j] + offset < (den * 2) << BITRES {
                offset += nc_log_n >> 2;
            } else if bits[j] + offset < (den * 3) << BITRES {
                offset += nc_log_n >> 3;
            }
            let mut e = ((bits[j] + offset + (den << (BITRES - 1))).max(0) / den) >> BITRES;
            if c * e > bits[j] >> BITRES {
                e = bits[j] >> stereo >> BITRES;
            }
            fine[j] = e.min(MAX_FINE_BITS);
            low_priority[j] = fine[j] * (den << BITRES) >= bits[j] + offset;
            bits[j] -= (c * fine[j]) << BITRES;
        } else {
            excess = (bit - floor).max(0);
            bits[j] = bit - excess;
            low_priority[j] = true;
        }
        if excess > 0 {
            let extra = (excess >> (stereo + BITRES as i32)).min(MAX_FINE_BITS - fine[j]);
            fine[j] += extra;
            let extra_bits = (extra * c) << BITRES;
            low_priority[j] = extra_bits >= excess - balance;
            excess -= extra_bits;
        }
        balance = excess;
    }
    for j in coded..end {
        fine[j] = bits[j] >> stereo >> BITRES;
        bits[j] = 0;
        low_priority[j] = fine[j] < 1;
    }

    Allocation {
        pulses: bits,
        fine,
        low_priority,
        coded_bands: coded,
        intensity,
        dual_stereo,
        balance,
    }
}

/// Pulse cache of a band; entry 0 is the largest valid index. `lm` may be -1
/// once a band has been split.
fn cache(band: usize, lm: i32) -> &'static [u8] {
    &CACHE_BITS[CACHE_INDEX[(lm + 1) as usize][band] as usize..]
}

/// Largest shape cost a band can use without being split.
pub fn max_pulse_bits(band: usize, lm: i32) -> i32 {
    let cache = cache(band, lm);
    cache[cache[0] as usize] as i32
}

/// Index of the pulse count whose cost is closest to `bits`.
pub fn bits_to_pulses(band: usize, lm: i32, bits: i32) -> usize {
    let cache = cache(band, lm);
    let bits = bits - 1;
    let mut lo = 0;
    let mut hi = cache[0] as usize;
    for _ in 0..6 {
        let mid = (lo + hi + 1) >> 1;
        if cache[mid] as i32 >= bits {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    let lo_bits = if lo == 0 { -1 } else { cache[lo] as i32 };
    if bits - lo_bits <= cache[hi] as i32 - bits {
        lo
    } else {
        hi
    }
}

pub fn pulses_to_bits(band: usize, lm: i32, q: usize) -> i32 {
    if q == 0 {
        0
    } else {
        cache(band, lm)[q] as i32 + 1
    }
}
