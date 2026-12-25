//! How well the channels of surround sound mask each other.

use super::super::mdct::OVERLAP;
use super::super::{MAX_FRAME, NB_BANDS, SHORT_BLOCK};
use super::analysis::{log2, log_energies};
use super::{band_energies, dot, fft, preemphasize};

/// Where a loudspeaker stands, as far as masking goes.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Place {
    /// Not involved: the subwoofer.
    None,
    Left,
    Centre,
    Right,
}

fn places(channels: usize) -> &'static [Place] {
    use Place::*;
    match channels {
        4 => &[Left, Right, Left, Right],
        3 | 5 | 6 => &[Left, Centre, Right, Left, Right, None][..channels],
        7 => &[Left, Centre, Right, Left, Right, Centre, None],
        8 => &[Left, Centre, Right, Left, Right, Left, Right, None],
        _ => &[],
    }
}

/// Log2 of the sum of two amplitudes given as such, in 6 dB steps.
fn log_sum(a: f32, b: f32) -> f32 {
    const TABLE: [f32; 17] = [
        0.5, 0.2924813, 0.1609640, 0.0849625, 0.0437314, 0.0221971, 0.0111839, 0.0056136,
        0.0028123, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    ];
    let (max, diff) = if a > b { (a, a - b) } else { (b, b - a) };
    if diff.is_nan() || diff >= 8.0 {
        return max;
    }
    let low = (2.0 * diff).floor();
    let frac = 2.0 * diff - low;
    let low = low as usize;
    max + TABLE[low] + frac * (TABLE[low + 1] - TABLE[low])
}

/// Memory of the analysis, for 3 to 8 channels in Vorbis order.
#[derive(Clone)]
pub struct SurroundAnalysis {
    overlap: Vec<[f32; OVERLAP]>,
    preemphasis: Vec<f32>,
}

impl SurroundAnalysis {
    pub fn new(channels: usize) -> Self {
        SurroundAnalysis {
            overlap: vec![[0.0; OVERLAP]; channels],
            preemphasis: vec![0.0; channels],
        }
    }

    /// Loudness of each band of each channel in `pcm`, relative to what the
    /// others mask.
    pub fn analyze(&mut self, pcm: &[f32], upsample: usize) -> Vec<[f32; NB_BANDS]> {
        let channels = self.overlap.len();
        let places = places(channels);
        let len = pcm.len() / channels * upsample;
        let block = len.min(MAX_FRAME);
        let lm = (block / SHORT_BLOCK).ilog2() as usize;
        let mut x = vec![0f32; len + OVERLAP];
        let mut left = [-28f32; NB_BANDS];
        let mut right = left;
        let mut out = Vec::with_capacity(channels);
        for (c, place) in places.iter().enumerate() {
            x[..OVERLAP].copy_from_slice(&self.overlap[c]);
            x[OVERLAP..].fill(0.0);
            let input = pcm[c..].iter().step_by(channels).map(|x| x * 32768.0);
            let mem = &mut self.preemphasis[c];
            preemphasize(input, upsample, &mut x[OVERLAP..], mem);
            let sum = dot(&x, &x);
            if sum.is_nan() || sum >= 1e18 {
                x.fill(0.0);
                *mem = 0.0;
            }
            let mut energy = [[0f32; NB_BANDS]; 2];
            for start in (0..len).step_by(block) {
                let mut spec = [[0f32; MAX_FRAME]; 2];
                fft::mdct(&x[start..start + block + OVERLAP], &mut spec[0], lm, 1);
                let (audible, rest) = spec[0].split_at_mut(block / upsample);
                audible.iter_mut().for_each(|x| *x *= upsample as f32);
                rest.fill(0.0);
                let found = band_energies(&spec, NB_BANDS, 1, lm);
                for (e, f) in energy[0].iter_mut().zip(found[0]) {
                    *e = e.max(f);
                }
            }
            let mut log = log_energies(&energy, NB_BANDS, 1, 0.0)[0];
            for i in 1..NB_BANDS {
                log[i] = log[i].max(log[i - 1] - 1.0);
            }
            for i in (0..NB_BANDS - 1).rev() {
                log[i] = log[i].max(log[i + 1] - 2.0);
            }
            let add = |mask: &mut [f32; NB_BANDS], offset: f32| {
                for (m, l) in mask.iter_mut().zip(&log) {
                    *m = log_sum(*m, l - offset);
                }
            };
            match place {
                Place::None => {}
                Place::Left => add(&mut left, 0.0),
                Place::Right => add(&mut right, 0.0),
                Place::Centre => {
                    add(&mut left, 0.5);
                    add(&mut right, 0.5);
                }
            }
            self.overlap[c].copy_from_slice(&x[len..]);
            out.push(log);
        }

        let offset = 0.5 * log2(2.0 / (channels - 1) as f32);
        for (log, place) in out.iter_mut().zip(places) {
            for (i, l) in log.iter_mut().enumerate() {
                let mask = match place {
                    Place::None => {
                        *l = 0.0;
                        continue;
                    }
                    Place::Left => left[i],
                    Place::Right => right[i],
                    Place::Centre => left[i].min(right[i]),
                };
                *l -= mask + offset;
            }
        }
        out
    }
}
