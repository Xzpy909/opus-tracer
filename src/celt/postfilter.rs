//! Pitch postfilter (section 4.3.7.1).

use super::mdct::{window, OVERLAP};

const MIN_PERIOD: usize = 15;

#[derive(Clone, Copy, Default, PartialEq)]
pub struct Postfilter {
    pub period: usize,
    pub gain: f32,
    pub tapset: usize,
}

impl Postfilter {
    fn taps(&self) -> [f32; 3] {
        const GAINS: [[f32; 3]; 3] = [
            [0.306_640_62, 0.217_041_02, 0.129_638_67],
            [0.463_867_2, 0.268_066_4, 0.0],
            [0.799_804_7, 0.100_097_656, 0.0],
        ];
        GAINS[self.tapset].map(|g| g * self.gain)
    }

    fn lag(&self) -> usize {
        self.period.max(MIN_PERIOD)
    }
}

/// Weighted sum around `buf[at]`.
#[inline]
fn comb(buf: &[f32], at: usize, g: &[f32; 3]) -> f32 {
    let x: &[f32; 5] = buf[at - 2..at + 3].try_into().unwrap();
    g[0] * x[2] + g[1] * (x[1] + x[3]) + g[2] * (x[0] + x[4])
}

/// Filters `buf[at..at + n]` in place, crossfading from `old` to `new`.
pub fn apply(buf: &mut [f32], at: usize, n: usize, old: &Postfilter, new: &Postfilter) {
    if old.gain == 0.0 && new.gain == 0.0 {
        return;
    }
    let (g0, g1) = (old.taps(), new.taps());
    let (t0, t1) = (old.lag(), new.lag());
    let fade = if (old.gain, t0, old.tapset) == (new.gain, t1, new.tapset) {
        0
    } else {
        OVERLAP.min(n)
    };
    for (i, w) in window()[..fade].iter().enumerate() {
        let f = w * w;
        let p = at + i;
        buf[p] += (1.0 - f) * comb(buf, p - t0, &g0) + f * comb(buf, p - t1, &g1);
    }
    if new.gain != 0.0 {
        for p in at + fade..at + n {
            buf[p] += comb(buf, p - t1, &g1);
        }
    }
}

/// Removes the postfilter from the overlap at `buf[at..]` and folds it, so
/// that a new MDCT block can follow concealed audio.
pub fn unfilter_and_fold(buf: &mut [f32], at: usize, old: &Postfilter, new: &Postfilter) {
    let w = window();
    let (g0, g1) = (old.taps(), new.taps());
    let (t0, t1) = (old.lag(), new.lag());
    let same = (old.gain, t0, old.tapset) == (new.gain, t1, new.tapset);
    let tail: [f32; OVERLAP] = std::array::from_fn(|i| {
        let p = at + i;
        let f = if same { 1.0 } else { w[i] * w[i] };
        buf[p] - (1.0 - f) * comb(buf, p - t0, &g0) - f * comb(buf, p - t1, &g1)
    });
    for i in 0..OVERLAP / 2 {
        buf[at + i] = w[i] * tail[OVERLAP - 1 - i] + w[OVERLAP - 1 - i] * tail[i];
    }
}
