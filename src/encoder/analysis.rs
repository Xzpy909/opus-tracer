//! Tonality and speech/music analysis, on 20 ms windows every 10 or 20 ms.
//! Steers the choice of mode and bandwidth and the CELT encoder.
// Constants are those of the reference, to choose the same as it does.
#![allow(clippy::approx_constant, clippy::excessive_precision)]

use super::model::*;
use crate::celt::enc::fft::{fft480, Cpx};
use crate::celt::enc::{ToneInfo, LEAK_BANDS};
use std::f64::consts::PI;

const BANDS: usize = 18;
/// Frames of band energies looked at.
const FRAMES: usize = 8;
/// 30 ms at 24 kHz.
const BUFFER: usize = 720;
/// Analysed frames kept, as a ring.
const DETECT: usize = 100;
const TONAL_SKIP: usize = 9;
const TRANSITION_PENALTY: f32 = 10.0;

/// Band edges in 50 Hz bins.
const EDGES: [usize; BANDS + 1] = [
    4, 8, 12, 16, 20, 24, 28, 32, 40, 48, 56, 64, 80, 96, 112, 136, 160, 192, 240,
];

/// Orthonormal cosine transform of 16 bands to 8 coefficients.
const DCT: [f32; 128] = [
    0.25, 0.25, 0.25, 0.25, 0.25, 0.25, 0.25, 0.25, 0.25, 0.25, 0.25, 0.25, 0.25, 0.25, 0.25, 0.25,
    0.351851, 0.33833, 0.311806, 0.2733, 0.224292, 0.166664, 0.102631, 0.034654, -0.034654,
    -0.102631, -0.166664, -0.224292, -0.2733, -0.311806, -0.33833, -0.351851, 0.34676, 0.293969,
    0.196424, 0.068975, -0.068975, -0.196424, -0.293969, -0.34676, -0.34676, -0.293969, -0.196424,
    -0.068975, 0.068975, 0.196424, 0.293969, 0.34676, 0.33833, 0.224292, 0.034654, -0.166664,
    -0.311806, -0.351851, -0.2733, -0.102631, 0.102631, 0.2733, 0.351851, 0.311806, 0.166664,
    -0.034654, -0.224292, -0.33833, 0.326641, 0.135299, -0.135299, -0.326641, -0.326641, -0.135299,
    0.135299, 0.326641, 0.326641, 0.135299, -0.135299, -0.326641, -0.326641, -0.135299, 0.135299,
    0.326641, 0.311806, 0.034654, -0.2733, -0.33833, -0.102631, 0.224292, 0.351851, 0.166664,
    -0.166664, -0.351851, -0.224292, 0.102631, 0.33833, 0.2733, -0.034654, -0.311806, 0.293969,
    -0.068975, -0.34676, -0.196424, 0.196424, 0.34676, 0.068975, -0.293969, -0.293969, 0.068975,
    0.34676, 0.196424, -0.196424, -0.34676, -0.068975, 0.293969, 0.2733, -0.166664, -0.33833,
    0.034654, 0.351851, 0.102631, -0.311806, -0.224292, 0.224292, 0.311806, -0.102631, -0.351851,
    -0.034654, 0.33833, 0.166664, -0.2733,
];

/// Rising half of the window.
const WINDOW: [f32; 240] = [
    4.3e-05, 0.000171, 0.000385, 0.000685, 0.001071, 0.001541, 0.002098, 0.002739, 0.003466,
    0.004278, 0.005174, 0.006156, 0.007222, 0.008373, 0.009607, 0.010926, 0.012329, 0.013815,
    0.015385, 0.017037, 0.018772, 0.02059, 0.02249, 0.024472, 0.026535, 0.028679, 0.030904,
    0.03321, 0.035595, 0.03806, 0.040604, 0.043227, 0.045928, 0.048707, 0.051564, 0.054497,
    0.057506, 0.060591, 0.063752, 0.066987, 0.070297, 0.07368, 0.077136, 0.080665, 0.084265,
    0.087937, 0.091679, 0.095492, 0.099373, 0.103323, 0.107342, 0.111427, 0.115579, 0.119797,
    0.12408, 0.128428, 0.132839, 0.137313, 0.141849, 0.146447, 0.151105, 0.155823, 0.1606,
    0.165435, 0.170327, 0.175276, 0.18028, 0.18534, 0.190453, 0.195619, 0.200838, 0.206107,
    0.211427, 0.216797, 0.222215, 0.22768, 0.233193, 0.238751, 0.244353, 0.25, 0.255689, 0.261421,
    0.267193, 0.273005, 0.278856, 0.284744, 0.29067, 0.296632, 0.302628, 0.308658, 0.314721,
    0.320816, 0.326941, 0.333097, 0.33928, 0.345492, 0.351729, 0.357992, 0.36428, 0.37059,
    0.376923, 0.383277, 0.389651, 0.396044, 0.402455, 0.408882, 0.415325, 0.421783, 0.428254,
    0.434737, 0.441231, 0.447736, 0.454249, 0.46077, 0.467298, 0.473832, 0.48037, 0.486912,
    0.493455, 0.5, 0.506545, 0.513088, 0.51963, 0.526168, 0.532702, 0.53923, 0.545751, 0.552264,
    0.558769, 0.565263, 0.571746, 0.578217, 0.584675, 0.591118, 0.597545, 0.603956, 0.610349,
    0.616723, 0.623077, 0.62941, 0.63572, 0.642008, 0.648271, 0.654508, 0.66072, 0.666903,
    0.673059, 0.679184, 0.685279, 0.691342, 0.697372, 0.703368, 0.70933, 0.715256, 0.721144,
    0.726995, 0.732807, 0.738579, 0.744311, 0.75, 0.755647, 0.761249, 0.766807, 0.77232, 0.777785,
    0.783203, 0.788573, 0.793893, 0.799162, 0.804381, 0.809547, 0.81466, 0.81972, 0.824724,
    0.829673, 0.834565, 0.8394, 0.844177, 0.848895, 0.853553, 0.858151, 0.862687, 0.867161,
    0.871572, 0.87592, 0.880203, 0.884421, 0.888573, 0.892658, 0.896677, 0.900627, 0.904508,
    0.908321, 0.912063, 0.915735, 0.919335, 0.922864, 0.92632, 0.929703, 0.933013, 0.936248,
    0.939409, 0.942494, 0.945503, 0.948436, 0.951293, 0.954072, 0.956773, 0.959396, 0.96194,
    0.964405, 0.96679, 0.969096, 0.971321, 0.973465, 0.975528, 0.97751, 0.97941, 0.981228,
    0.982963, 0.984615, 0.986185, 0.987671, 0.989074, 0.990393, 0.991627, 0.992778, 0.993844,
    0.994826, 0.995722, 0.996534, 0.997261, 0.997902, 0.998459, 0.998929, 0.999315, 0.999615,
    0.999829, 0.999957, 1.0,
];

const FEATURE_BIAS: [f32; 9] = [
    5.684947, 3.475288, 1.770634, 1.599784, 3.773215, 2.163313, 1.260756, 1.116868, 1.918795,
];

/// Result for one window.
#[derive(Clone, Copy, Default)]
pub struct Finding {
    pub valid: bool,
    pub tone: ToneInfo,
}

/// Where the next frame's findings are read from.
#[derive(Clone, Copy, Default)]
pub struct ReadPosition {
    pos: usize,
    /// Units of 2.5 ms.
    subframe: usize,
}

#[derive(Clone)]
struct State {
    initialized: bool,
    down2: [f32; 3],
    input: [f32; BUFFER],
    filled: usize,
    /// Energy above 12 kHz.
    hp_energy: f32,

    angle: [f32; 240],
    d_angle: [f32; 240],
    d2_angle: [f32; 240],
    energy: [[f32; BANDS]; FRAMES],
    log_energy: [[f32; BANDS]; FRAMES],
    energy_at: usize,
    low: [f32; BANDS],
    high: [f32; BANDS],
    mean: [f32; BANDS + 1],
    band_tonality: [f32; BANDS],
    tonality: f32,
    bandwidth: usize,
    count: usize,
    loudness_peak: f32,
    low_count: f32,
    cepstra: [[f32; 8]; 4],
    cepstral_mean: [f32; 4],
    std: [f32; 9],
    rnn: [f32; GRU],

    found: [Finding; DETECT],
    write: usize,
    read: ReadPosition,
}

impl State {
    const NEW: State = State {
        initialized: false,
        down2: [0.0; 3],
        input: [0.0; BUFFER],
        filled: 240,
        hp_energy: 0.0,
        angle: [0.0; 240],
        d_angle: [0.0; 240],
        d2_angle: [0.0; 240],
        energy: [[0.0; BANDS]; FRAMES],
        log_energy: [[0.0; BANDS]; FRAMES],
        energy_at: 0,
        low: [0.0; BANDS],
        high: [0.0; BANDS],
        mean: [0.0; BANDS + 1],
        band_tonality: [0.0; BANDS],
        tonality: 0.0,
        bandwidth: 0,
        count: 0,
        loudness_peak: 0.0,
        low_count: 0.0,
        cepstra: [[0.0; 8]; 4],
        cepstral_mean: [0.0; 4],
        std: [0.0; 9],
        rnn: [0.0; GRU],
        found: [Finding {
            valid: false,
            tone: ToneInfo::NONE,
        }; DETECT],
        write: 0,
        read: ReadPosition {
            pos: 0,
            subframe: 0,
        },
    };
}

#[derive(Clone)]
pub struct Analyzer {
    khz: usize,
    channels: usize,
    st: State,
}

fn next(pos: usize) -> usize {
    (pos + 1) % DETECT
}

fn previous(pos: usize) -> usize {
    (pos + DETECT - 1) % DETECT
}

fn ln(x: f32) -> f32 {
    (x as f64).ln() as f32
}

impl Analyzer {
    /// `khz` must be 16, 24 or 48.
    pub fn new(khz: usize, channels: usize) -> Self {
        Analyzer {
            khz,
            channels,
            st: State::NEW,
        }
    }

    pub fn reset(&mut self) {
        if self.st.initialized {
            self.st = State::NEW;
        }
    }

    pub fn position(&self) -> ReadPosition {
        self.st.read
    }

    pub fn rewind(&mut self, to: ReadPosition) {
        self.st.read = to;
    }

    /// Analyses a packet of interleaved samples.
    pub fn feed(&mut self, pcm: &[f32], lsb_depth: i32) {
        self.st.initialized = true;
        for block in pcm.chunks(20 * self.khz * self.channels) {
            self.feed_block(block, lsb_depth);
        }
    }

    /// Mixes to mono at 24 kHz into the buffer, from sample `at` on. Returns
    /// the energy above 12 kHz.
    fn resample(&mut self, at: usize, pcm: &[f32]) -> f32 {
        let scale = 1.0 / self.channels as f32;
        let mono = pcm
            .chunks_exact(self.channels)
            .map(|x| x.iter().sum::<f32>() * scale);
        let out = &mut self.st.input[at..];
        let s = &mut self.st.down2;
        match self.khz {
            48 => down2(s, out, mono),
            16 => down2(s, out, mono.flat_map(|x| [x; 3])),
            _ => {
                for (o, x) in out.iter_mut().zip(mono) {
                    *o = x;
                }
                0.0
            }
        }
    }

    fn feed_block(&mut self, pcm: &[f32], lsb_depth: i32) {
        let len = pcm.len() / self.channels * 24 / self.khz;
        let filled = self.st.filled;
        let take = len.min(BUFFER - filled);
        let (now, later) = pcm.split_at(take * self.khz / 24 * self.channels);
        self.st.hp_energy += self.resample(filled, now);
        if filled + len < BUFFER {
            self.st.filled += len;
            return;
        }
        let hp_energy = self.st.hp_energy;
        let slot = self.st.write;
        self.st.write = next(slot);
        let silent = is_silent(&self.st.input, lsb_depth);
        let mut windowed = [Cpx::default(); 480];
        let x = &self.st.input;
        for (i, &w) in WINDOW.iter().enumerate() {
            windowed[i].re = w * x[i];
            windowed[i].im = w * x[240 + i];
            windowed[479 - i].re = w * x[479 - i];
            windowed[479 - i].im = w * x[719 - i];
        }
        self.st.input.copy_within(BUFFER - 240.., 0);
        self.st.hp_energy = self.resample(240, later);
        self.st.filled = 240 + len - take;

        if silent {
            self.st.found[slot] = self.st.found[previous(slot)];
            return;
        }
        let spectrum = fft480(&windowed);
        let mut found = self.st.found[slot];
        found.valid = !spectrum[0].re.is_nan()
            && self
                .analyze(&spectrum, hp_energy, lsb_depth, &mut found.tone)
                .is_some();
        self.st.found[slot] = found;
    }

    /// Gives up on signals far out of range.
    fn analyze(
        &mut self,
        spectrum: &[Cpx; 480],
        hp_energy: f32,
        lsb_depth: i32,
        info: &mut ToneInfo,
    ) -> Option<()> {
        let st = &mut self.st;
        let ramp = |n: usize| 1.0 / n.min(1 + st.count) as f32;
        let alpha = ramp(10);
        let alpha_e = ramp(25);
        let alpha_e2 = if st.count <= 1 { 1.0 } else { ramp(100) };

        // Tonality of each bin: how steadily its phase advances.
        let mut tonality = [0f32; 240];
        let mut tonality2 = [0f32; 240];
        let mut noisiness = [0f32; 240];
        let pi4 = (PI * PI * PI * PI) as f32;
        let to_turns = (0.5 / PI) as f32;
        let steadiness = |m: f32| 1.0 / (1.0 + 40.0 * 16.0 * pi4 * m) - 0.015;
        for i in 1..240 {
            let (a, b) = (spectrum[i], spectrum[480 - i]);
            let angle = to_turns * fast_atan2(a.im - b.im, a.re + b.re);
            let d_angle = angle - st.angle[i];
            let d2_angle = d_angle - st.d_angle[i];
            let angle2 = to_turns * fast_atan2(b.re - a.re, a.im + b.im);
            let d_angle2 = angle2 - angle;
            let d2_angle2 = d_angle2 - d_angle;
            let mod1 = d2_angle - d2_angle.round_ties_even();
            let mod2 = d2_angle2 - d2_angle2.round_ties_even();
            noisiness[i] = mod1.abs() + mod2.abs();
            let mod1 = mod1 * mod1;
            let mod1 = mod1 * mod1;
            let mod2 = mod2 * mod2;
            let mod2 = mod2 * mod2;
            tonality[i] = steadiness(0.25 * (st.d2_angle[i] + mod1 + 2.0 * mod2));
            tonality2[i] = steadiness(mod2);
            st.angle[i] = angle2;
            st.d_angle[i] = d_angle2;
            st.d2_angle[i] = mod2;
        }
        for i in 2..239 {
            let around = tonality2[i - 1].max(tonality2[i + 1]);
            tonality[i] = 0.9 * tonality[i].max(tonality2[i].min(around) - 0.1);
        }

        let bin = |i: usize| {
            let (a, b) = (spectrum[i], spectrum[480 - i]);
            a.re * a.re + b.re * b.re + a.im * a.im + b.im * b.im
        };
        let half_log2 = |e: f32| 0.5 * 1.442695 * ln(e + 1e-10);
        info.activity = 0.0;
        if st.count == 0 {
            st.low = [1e10; BANDS];
            st.high = [-1e10; BANDS];
        }
        let mut band_log2 = [0f32; BANDS + 1];
        let dc = (2.0 * spectrum[0].re, 2.0 * spectrum[0].im);
        band_log2[0] = half_log2((1..4).fold(dc.0 * dc.0 + dc.1 * dc.1, |e, i| e + bin(i)));

        let mut energies = [0f32; BANDS];
        let mut log_e = [0f32; BANDS];
        let mut band_tonality = [0f32; BANDS];
        let mut frame_tonality = 0f32;
        let mut max_frame_tonality = 0f32;
        let mut frame_noisiness = 0f32;
        let mut frame_stationarity = 0f32;
        let mut relative = 0f32;
        let mut loudness = 0f32;
        let mut slope = 0f32;
        for b in 0..BANDS {
            let (mut e, mut tonal, mut noise) = (0f32, 0f32, 0f32);
            for i in EDGES[b]..EDGES[b + 1] {
                let bin = bin(i);
                e += bin;
                tonal += bin * tonality[i].max(0.0);
                noise += bin * 2.0 * (0.5 - noisiness[i]);
            }
            if e.is_nan() || e >= 1e9 {
                return None;
            }
            energies[b] = e;
            st.energy[st.energy_at][b] = e;
            frame_noisiness += noise / (1e-15 + e);
            loudness += (e + 1e-10).sqrt();
            let log = ln(e + 1e-10);
            log_e[b] = log;
            band_log2[b + 1] = half_log2(e);
            st.log_energy[st.energy_at][b] = log;

            let (low, high) = (&mut st.low[b], &mut st.high[b]);
            if st.count == 0 {
                (*low, *high) = (log, log);
            }
            if *high as f64 > *low as f64 + 7.5 {
                if *high - log > log - *low {
                    *high -= 0.01;
                } else {
                    *low += 0.01;
                }
            }
            if log > *high {
                *high = log;
                *low = low.max(*high - 15.0);
            } else if log < *low {
                *low = log;
                *high = high.min(*low + 15.0);
            }
            relative += (log - *low) / (1e-5 + (*high - *low));

            let (mut l1, mut l2) = (0f32, 0f32);
            for e in &st.energy {
                l1 += e[b].sqrt();
                l2 += e[b];
            }
            let norm = (1e-15 + (FRAMES as f32 * l2) as f64).sqrt() as f32;
            let stationarity = (l1 / norm).min(0.99);
            let stationarity = stationarity * stationarity;
            let stationarity = stationarity * stationarity;
            frame_stationarity += stationarity;
            band_tonality[b] = (tonal / (1e-15 + e)).max(stationarity * st.band_tonality[b]);
            frame_tonality += band_tonality[b];
            if b >= BANDS - TONAL_SKIP {
                frame_tonality -= band_tonality[b + TONAL_SKIP - BANDS];
            }
            let weight = 1.0 + 0.03 * (b as f32 - BANDS as f32);
            max_frame_tonality = max_frame_tonality.max(weight * frame_tonality);
            slope += band_tonality[b] * (b as f32 - 8.0);
            st.band_tonality[b] = band_tonality[b];
        }

        info.leak_boost = leak_boost(&band_log2);
        let variability = spectral_variability(&st.log_energy);

        // Highest band with content that is neither noise nor masked.
        let mut noise_floor = 5.7e-4 / (1 << (lsb_depth - 8).max(0)) as f32;
        noise_floor *= noise_floor;
        let mut bandwidth = 0;
        let mut mask = 0f32;
        let mut max_e = 0f32;
        let mut masked = [false; BANDS + 1];
        let (mut below_max_pitch, mut above_max_pitch) = (0f32, 0f32);
        for (b, &e) in energies.iter().enumerate() {
            let width = EDGES[b + 1] - EDGES[b];
            max_e = max_e.max(e);
            if EDGES[b] < 64 {
                below_max_pitch += e;
            } else {
                above_max_pitch += e;
            }
            st.mean[b] = ((1.0 - alpha_e2) * st.mean[b]).max(e);
            let em = e.max(st.mean[b]);
            let floor = |f: f32| f * noise_floor * width as f32;
            if e * 1e9 > max_e && (em > floor(3.0) || e > noise_floor * width as f32) {
                bandwidth = b + 1;
            }
            masked[b] = e < if st.bandwidth > b { 0.01 } else { 0.05 } * mask;
            mask = (0.05 * mask).max(e);
        }
        if self.khz == 48 {
            let e = hp_energy * (1.0 / (60.0 * 60.0));
            let was_full = st.bandwidth == 20;
            let ratio = if was_full { 10.0f32 } else { 30.0 };
            above_max_pitch += e;
            st.mean[BANDS] = ((1.0 - alpha_e2) * st.mean[BANDS]).max(e);
            let em = e.max(st.mean[BANDS]);
            if em > 3.0 * ratio * noise_floor * 160.0 || e > ratio * noise_floor * 160.0 {
                bandwidth = 20;
            }
            masked[BANDS] = e < if was_full { 0.01 } else { 0.05 } * mask;
        }
        info.max_pitch_ratio = if above_max_pitch > below_max_pitch {
            below_max_pitch / above_max_pitch
        } else {
            1.0
        };
        if bandwidth == 20 && masked[BANDS] {
            bandwidth -= 2;
        } else if (1..=BANDS).contains(&bandwidth) && masked[bandwidth - 1] {
            bandwidth -= 1;
        }
        if st.count <= 2 {
            bandwidth = 20;
        }

        let loudness = 20.0 * (loudness as f64).log10() as f32;
        st.loudness_peak = (st.loudness_peak - 0.003).max(loudness);
        st.low_count *= 1.0 - alpha_e;
        if loudness < st.loudness_peak - 30.0 {
            st.low_count += alpha_e;
        }
        frame_stationarity /= BANDS as f32;
        relative /= BANDS as f32;
        if st.count < 10 {
            relative = 0.5;
        }
        frame_noisiness /= BANDS as f32;
        info.activity = frame_noisiness + (1.0 - frame_noisiness) * relative;
        let frame_tonality =
            (max_frame_tonality / (BANDS - TONAL_SKIP) as f32).max(st.tonality * 0.8);
        st.tonality = frame_tonality;
        info.tonality_slope = slope / 64.0;
        info.tonality = frame_tonality;
        st.energy_at = (st.energy_at + 1) % FRAMES;
        st.count = (st.count + 1).min(10000);

        // Features for the classifier.
        let cepstrum: [f32; 8] = dct(|b| log_e[b]);
        let middle: [f32; 8] = {
            let (low, high) = (&st.low, &st.high);
            core::array::from_fn(|i| {
                (0..16).fold(0.0, |s, b| s + DCT[16 * i + b] * 0.5 * (high[b] + low[b]))
            })
        };
        let mut f = [0f32; 25];
        let m = &st.cepstra;
        for i in 0..4 {
            f[i] = -0.12299 * (cepstrum[i] + m[3][i])
                + 0.49195 * (m[0][i] + m[2][i])
                + 0.69693 * m[1][i]
                - 1.4349 * st.cepstral_mean[i];
            st.cepstral_mean[i] = (1.0 - alpha) * st.cepstral_mean[i] + alpha * cepstrum[i];
            f[4 + i] = 0.63246 * (cepstrum[i] - m[3][i]) + 0.31623 * (m[0][i] - m[2][i]);
        }
        for i in 0..3 {
            f[8 + i] = 0.53452 * (cepstrum[i] + m[3][i])
                - 0.26726 * (m[0][i] + m[2][i])
                - 0.53452 * m[1][i];
        }
        if st.count > 5 {
            for (s, f) in st.std.iter_mut().zip(&f) {
                *s = (1.0 - alpha) * *s + alpha * f * f;
            }
        }
        for i in 0..4 {
            f[i] = cepstrum[i] - middle[i];
        }
        st.cepstra.rotate_right(1);
        st.cepstra[0] = cepstrum;
        for i in 0..9 {
            f[11 + i] = st.std[i].sqrt() - FEATURE_BIAS[i];
        }
        f[18] = variability - 0.78;
        f[20] = info.tonality - 0.154723;
        f[21] = info.activity - 0.724643;
        f[22] = frame_stationarity - 0.743717;
        f[23] = info.tonality_slope + 0.069216;
        f[24] = st.low_count - 0.067930;
        [info.music_prob, info.activity_probability] = classify(&f, &mut st.rnn);

        info.bandwidth = bandwidth;
        st.bandwidth = bandwidth;
        info.noisiness = frame_noisiness;
        Some(())
    }

    /// Findings for the next frame of `units` times 2.5 ms, taking the audio
    /// already seen beyond it into account.
    pub fn read(&mut self, units: usize) -> Finding {
        let st = &mut self.st;
        let mut pos = st.read.pos;
        let lookahead = (st.write + DETECT - pos) % DETECT;
        st.read.subframe += units;
        st.read.pos = (pos + st.read.subframe / 8) % DETECT;
        st.read.subframe %= 8;

        // On long frames, look at the second window.
        if units > 8 && pos != st.write {
            pos = next(pos);
        }
        if pos == st.write {
            pos = previous(pos);
        }
        let start = pos;
        let mut out = st.found[pos];
        if !out.valid {
            return out;
        }
        let tone = |pos: usize| &st.found[pos].tone;
        let info = &mut out.tone;
        let mut max = info.tonality;
        let mut sum = info.tonality;
        let mut count = 1;
        let mut span = 6;
        for _ in 0..3 {
            pos = next(pos);
            if pos == st.write {
                break;
            }
            max = max.max(tone(pos).tonality);
            sum += tone(pos).tonality;
            count += 1;
            info.bandwidth = info.bandwidth.max(tone(pos).bandwidth);
            span -= 1;
        }
        pos = start;
        for _ in 0..span {
            pos = previous(pos);
            if pos == st.write {
                break;
            }
            info.bandwidth = info.bandwidth.max(tone(pos).bandwidth);
        }
        info.tonality = (sum / count as f32).max(max - 0.2);

        // The probability of music is averaged over the look-ahead, weighted
        // by activity. The bounds tell whether switching now, rather than at
        // a later and quieter moment, is worthwhile.
        let mut mpos = start;
        let mut vpos = start;
        if lookahead > 15 {
            mpos = (mpos + 5) % DETECT;
            vpos = next(vpos);
        }
        let vad = tone(vpos).activity_probability;
        let mut weight = vad.max(0.1);
        let mut avg = vad.max(0.1) * tone(mpos).music_prob;
        let (mut min, mut max) = (1f32, 0f32);
        loop {
            mpos = next(mpos);
            vpos = next(vpos);
            if mpos == st.write || vpos == st.write {
                break;
            }
            let v = tone(vpos).activity_probability;
            min = min.min((avg - TRANSITION_PENALTY * (vad - v)) / weight);
            max = max.max((avg + TRANSITION_PENALTY * (vad - v)) / weight);
            weight += v.max(0.1);
            avg += v.max(0.1) * tone(mpos).music_prob;
        }
        info.music_prob = avg / weight;
        min = min.min(avg / weight).max(0.0);
        max = max.max(avg / weight).min(1.0);
        if lookahead < 10 {
            // Not much to go by: include the past.
            let (mut pmin, mut pmax) = (min, max);
            pos = start;
            for _ in 0..st.count.saturating_sub(1).min(15) {
                pos = previous(pos);
                pmin = pmin.min(tone(pos).music_prob);
                pmax = pmax.max(tone(pos).music_prob);
            }
            pmin = (pmin - 0.1 * vad).max(0.0);
            pmax = (pmax + 0.1 * vad).min(1.0);
            let trust = 1.0 - 0.1 * lookahead as f32;
            min += trust * (pmin - min);
            max += trust * (pmax - max);
        }
        info.music_prob_min = min;
        info.music_prob_max = max;
        out
    }
}

/// True if no sample exceeds the quantization step of the input.
pub fn is_silent(x: &[f32], lsb_depth: i32) -> bool {
    let peak = x.iter().fold(0f32, |m, x| m.max(x.abs()));
    peak <= 1.0 / (1 << lsb_depth) as f32
}

/// Halves the sample rate, returning the energy in the upper half.
fn down2(s: &mut [f32; 3], out: &mut [f32], input: impl Iterator<Item = f32>) -> f32 {
    let mut pending = None;
    let mut out = out.iter_mut();
    let mut energy = 0f64;
    for x in input {
        let Some(first) = pending.take() else {
            pending = Some(x);
            continue;
        };
        // Two all-pass branches; their sum is the lower half, their
        // difference the upper.
        let mut all_pass = |i: usize, coef: f32, x: f32| {
            let state = s[i];
            let t = coef * (x - state);
            s[i] = x + t;
            (state, t)
        };
        let (state, t) = all_pass(0, 0.6074371, first);
        let even = state + t;
        let (state, t) = all_pass(1, 0.15063, x);
        let low = even + state + t;
        let (state, t) = all_pass(2, 0.15063, -x);
        let high = even + state + t;
        energy += high as f64 * high as f64;
        if let Some(o) = out.next() {
            *o = 0.5 * low;
        }
    }
    energy as f32
}

fn fast_atan2(y: f32, x: f32) -> f32 {
    const A: f32 = 0.43157974;
    const B: f32 = 0.67848403;
    const C: f32 = 0.08595542;
    const E: f32 = std::f32::consts::FRAC_PI_2;
    let (x2, y2) = (x * x, y * y);
    let signed = |neg: bool| if neg { -E } else { E };
    if x2 + y2 < 1e-18 {
        0.0
    } else if x2 < y2 {
        let den = (y2 + B * x2) * (y2 + C * x2);
        -x * y * (y2 + A * x2) / den + signed(y < 0.0)
    } else {
        let den = (x2 + B * y2) * (x2 + C * y2);
        x * y * (x2 + A * y2) / den + signed(y < 0.0) - signed(x * y < 0.0)
    }
}

/// How much louder each band must be coded to not disappear under what leaks
/// from its neighbours, or to stop it from leaking itself.
fn leak_boost(band_log2: &[f32; BANDS + 1]) -> [u8; LEAK_BANDS] {
    const OFFSET: f32 = 2.5;
    const SLOPE: f32 = 2.0;
    let mut from = *band_log2;
    let mut to = band_log2.map(|e| e - OFFSET);
    for b in 1..=BANDS {
        let slope = SLOPE * (EDGES[b] - EDGES[b - 1]) as f32 / 4.0;
        from[b] = (from[b - 1] + slope).min(from[b]);
        to[b] = (to[b - 1] - slope).max(to[b]);
    }
    for b in (0..BANDS - 1).rev() {
        let slope = SLOPE * (EDGES[b + 1] - EDGES[b]) as f32 / 4.0;
        from[b] = (from[b + 1] + slope).min(from[b]);
        to[b] = (to[b + 1] - slope).max(to[b]);
    }
    core::array::from_fn(|b| {
        let e = band_log2[b];
        let boost = (to[b] - e).max(0.0) + (e - (from[b] + OFFSET)).max(0.0);
        (0.5 + (64.0 * boost) as f64).floor().min(255.0) as u8
    })
}

/// Distance of each recent frame from the one most like it.
fn spectral_variability(log_energy: &[[f32; BANDS]; FRAMES]) -> f32 {
    let mut sum = 0f32;
    for (i, a) in log_energy.iter().enumerate() {
        let mut nearest = 1e15f32;
        for (j, b) in log_energy.iter().enumerate() {
            if i != j {
                let dist = a.iter().zip(b).fold(0f32, |s, (a, b)| {
                    let d = a - b;
                    s + d * d
                });
                nearest = nearest.min(dist);
            }
        }
        sum += nearest;
    }
    (sum / FRAMES as f32 / BANDS as f32).sqrt()
}

fn dct(x: impl Fn(usize) -> f32) -> [f32; 8] {
    core::array::from_fn(|i| (0..16).fold(0.0, |s, b| s + DCT[16 * i + b] * x(b)))
}

const DENSE: usize = 32;
const GRU: usize = 24;
const WEIGHT_SCALE: f32 = 1.0 / 128.0;

fn tansig(x: f32) -> f32 {
    let x2 = x * x;
    let num = (0.60863042 * x2 + 96.39235687) * x2 + 952.52801514;
    let den = (11.88600922 * x2 + 413.36801147) * x2 + 952.72399902;
    (num * x / den).clamp(-1.0, 1.0)
}

fn sigmoid(x: f32) -> f32 {
    0.5 + 0.5 * tansig(0.5 * x)
}

/// Adds the product of `x` and a matrix whose columns are `stride` apart.
fn accumulate(out: &mut [f32], weights: &[i8], stride: usize, x: &[f32]) {
    for (x, w) in x.iter().zip(weights.chunks(stride)) {
        for (o, &w) in out.iter_mut().zip(w) {
            *o += w as f32 * x;
        }
    }
}

/// Probabilities of music and of activity.
fn classify(features: &[f32; 25], state: &mut [f32; GRU]) -> [f32; 2] {
    let mut dense = DENSE_BIAS.map(|b| b as f32);
    accumulate(&mut dense, &DENSE_WEIGHTS, DENSE, features);
    let dense = dense.map(|x| tansig(x * WEIGHT_SCALE));

    let gate = |k: usize, state: &[f32; GRU]| {
        let mut out: [f32; GRU] = core::array::from_fn(|i| GRU_BIAS[k * GRU + i] as f32);
        accumulate(&mut out, &GRU_WEIGHTS[k * GRU..], 3 * GRU, &dense);
        accumulate(&mut out, &GRU_RECURRENT[k * GRU..], 3 * GRU, state);
        out.map(|x| x * WEIGHT_SCALE)
    };
    let update = gate(0, state).map(sigmoid);
    let reset = gate(1, state).map(sigmoid);
    let candidate = gate(2, &core::array::from_fn(|i| state[i] * reset[i]));
    for i in 0..GRU {
        state[i] = update[i] * state[i] + (1.0 - update[i]) * tansig(candidate[i]);
    }

    let mut out = OUT_BIAS.map(|b| b as f32);
    accumulate(&mut out, &OUT_WEIGHTS, 2, state);
    out.map(|x| sigmoid(x * WEIGHT_SCALE))
}
