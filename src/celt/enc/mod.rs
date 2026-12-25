//! CELT encoder (section 5.3 of RFC 6716).
//!
//! The format leaves every choice to the encoder. The ones made here, and
//! their tuning, follow the reference implementation.
// Constants are those of the reference, to choose the same as it does.
#![allow(clippy::approx_constant, clippy::excessive_precision)]
#![allow(clippy::needless_range_loop)]

mod analysis;
mod bands;
mod energy;
pub mod fft;
mod pitch;
mod pvq;
pub mod surround;
mod tuning;

use super::alloc::{self, AllocParams, Choices};
use super::energy::Energies;
use super::mdct::OVERLAP;
use super::postfilter::{self, Postfilter};
use super::tables::*;
use super::{Spread, BITRES, MAX_FRAME, NB_BANDS, SHORT_BLOCK, SILENCE};
use crate::range::ilog;
use crate::range_encoder::RangeEncoder;
use analysis::{DynallocParams, SpreadState, Transients};
use bands::ShapeParams;
use energy::CoarseParams;
pub use tuning::Tuning;

/// Normalized spectrum of each channel.
type Spectrum = [[f32; MAX_FRAME]; 2];
/// Linear amplitude of each band.
type BandEnergies = [[f32; NB_BANDS]; 2];
/// Changes to the energies that surround sound asks for.
pub type EnergyMask = [[f32; NB_BANDS]; 2];

const MIN_PERIOD: usize = 15;
const MAX_PERIOD: usize = 1024;
/// Largest VBR adaptation count, about 20 s.
const VBR_SETTLED: i32 = 970;

/// Inner product.
#[inline]
fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).fold(0f32, |s, (x, y)| s + x * y)
}

/// Number of bands whose leakage is estimated.
pub const LEAK_BANDS: usize = 19;

/// Findings of the tonality analysis for one frame.
#[derive(Clone, Copy, Default, Debug)]
pub struct ToneInfo {
    pub tonality: f32,
    pub tonality_slope: f32,
    pub noisiness: f32,
    pub activity: f32,
    pub music_prob: f32,
    pub music_prob_min: f32,
    pub music_prob_max: f32,
    /// Number of the highest band with audible content, counted from 1.
    pub bandwidth: usize,
    pub activity_probability: f32,
    pub max_pitch_ratio: f32,
    /// Boost that hides leakage between bands, in 1/64 of 6 dB.
    pub leak_boost: [u8; LEAK_BANDS],
}

impl ToneInfo {
    pub const NONE: ToneInfo = ToneInfo {
        tonality: 0.0,
        tonality_slope: 0.0,
        noisiness: 0.0,
        activity: 0.0,
        music_prob: 0.0,
        music_prob_min: 0.0,
        music_prob_max: 0.0,
        bandwidth: 0,
        activity_probability: 0.0,
        max_pitch_ratio: 0.0,
        leak_boost: [0; LEAK_BANDS],
    };
}

/// What the SILK layer says about a hybrid frame.
#[derive(Clone, Copy, Default)]
pub struct SilkInfo {
    pub voiced: bool,
    pub offset: i32,
}

/// Settings that may change between frames.
#[derive(Clone)]
pub struct CeltParams {
    /// Coded channels.
    pub channels: usize,
    pub start: usize,
    pub end: usize,
    /// Bits per second, or none to use all the space given.
    pub bitrate: Option<i32>,
    pub vbr: bool,
    pub constrained_vbr: bool,
    /// 0 to 10.
    pub complexity: i32,
    /// Expected loss in percent.
    pub loss_rate: i32,
    pub lsb_depth: i32,
    pub lfe: bool,
    pub no_inversion: bool,
    /// Do not depend on the audio of earlier frames.
    pub no_prefilter: bool,
    /// Do not depend on the energies of earlier frames either.
    pub force_intra: bool,
    pub tone: Option<ToneInfo>,
    pub silk: SilkInfo,
    pub energy_mask: Option<EnergyMask>,
}

/// The parts of the encoder's memory that describe the signal so far.
#[derive(Clone)]
struct State {
    rng: u32,
    spread: SpreadState,
    delayed_intra: f32,
    last_coded_bands: usize,
    prefilter: Postfilter,
    consec_transient: u32,
    preemphasis: [f32; 2],
    vbr_reservoir: i32,
    vbr_drift: i32,
    vbr_offset: i32,
    vbr_count: i32,
    overlap_max: f32,
    stereo_saving: f32,
    intensity: usize,
    spec_avg: f32,
    /// Prefiltered input of the last overlap.
    overlap: [[f32; OVERLAP]; 2],
    /// Input before the prefilter.
    history: [[f32; MAX_PERIOD]; 2],
    old_energy: Energies,
    energy_error: Energies,
}

impl State {
    fn new() -> Self {
        State {
            rng: 0,
            spread: SpreadState::new(),
            delayed_intra: 1.0,
            last_coded_bands: 0,
            prefilter: Postfilter::default(),
            consec_transient: 0,
            preemphasis: [0.0; 2],
            vbr_reservoir: 0,
            vbr_drift: 0,
            vbr_offset: 0,
            vbr_count: 0,
            overlap_max: 0.0,
            stereo_saving: 0.0,
            intensity: 0,
            spec_avg: 0.0,
            overlap: [[0.0; OVERLAP]; 2],
            history: [[0.0; MAX_PERIOD]; 2],
            old_energy: [[0.0; NB_BANDS]; 2],
            energy_error: [[0.0; NB_BANDS]; 2],
        }
    }
}

#[derive(Clone)]
pub struct CeltEncoder {
    /// Input channels.
    channels: usize,
    /// Ratio between 48 kHz and the input rate.
    upsample: usize,
    pub params: CeltParams,
    pub tuning: Tuning,
    st: State,
}

/// Choices of the encoder while bits are allocated.
struct Allocator<'a> {
    enc: &'a mut RangeEncoder,
    start: usize,
    lm: usize,
    prev_coded: usize,
    /// Highest band with audible content.
    bandwidth: usize,
    intensity: usize,
    dual_stereo: bool,
    tuning: &'a Tuning,
}

impl Choices for Allocator<'_> {
    fn stop_at(&mut self, coded: usize, bits: i32) -> bool {
        let j = coded - 1;
        // Some hysteresis keeps the bandwidth from flickering.
        let depth = match coded {
            18.. if j < self.prev_coded => self.tuning.skip_hold,
            18.. => self.tuning.skip_start,
            _ => 0.0,
        };
        let enough = bits > (depth * (alloc::width(j) << self.lm << BITRES) as f32 / 16.0) as i32;
        let stop = coded <= self.start + 2 || (enough && j <= self.bandwidth);
        self.enc.bit_logp(stop, 1);
        stop
    }

    fn intensity(&mut self, start: usize, coded: usize) -> usize {
        self.intensity = self.intensity.min(coded);
        self.enc
            .uint((self.intensity - start) as u32, (coded + 1 - start) as u32);
        self.intensity
    }

    fn dual_stereo(&mut self) -> bool {
        self.enc.bit_logp(self.dual_stereo, 1);
        self.dual_stereo
    }
}

/// What the choice of the frame size depends on.
struct VbrParams<'a> {
    base_target: i32,
    lm: usize,
    rate: i32,
    total_boost: i32,
    strength: f32,
    pitch_change: bool,
    max_depth: f32,
    tone: Option<&'a ToneInfo>,
    /// Average change of the energy that surround sound asks for.
    surround: Option<f32>,
    /// Loudness against the recent average.
    temporal: f32,
}

fn max_abs(x: &[f32]) -> f32 {
    let (lo, hi) = x
        .iter()
        .fold((0f32, 0f32), |(lo, hi), &v| (lo.min(v), hi.max(v)));
    hi.max(-lo)
}

impl CeltEncoder {
    pub fn new(channels: usize, upsample: usize) -> Self {
        CeltEncoder {
            channels,
            upsample,
            params: CeltParams {
                channels,
                start: 0,
                end: NB_BANDS,
                bitrate: None,
                vbr: false,
                constrained_vbr: true,
                complexity: 5,
                loss_rate: 0,
                lsb_depth: 24,
                lfe: false,
                no_inversion: false,
                no_prefilter: false,
                force_intra: false,
                tone: None,
                silk: SilkInfo::default(),
                energy_mask: None,
            },
            tuning: Tuning::default(),
            st: State::new(),
        }
    }

    /// Forgets the signal so far, with what other layers found out about it.
    pub fn reset(&mut self) {
        self.params.tone = None;
        self.params.silk = SilkInfo::default();
        self.params.energy_mask = None;
        self.st = State::new();
    }

    /// Encodes a frame of interleaved samples at the input rate, which must
    /// last `120 << lm` samples at 48 kHz. `enc` may hold SILK data already.
    /// It is finished, and with VBR also shrunk to its final size.
    pub fn encode(&mut self, pcm: &[f32], enc: &mut RangeEncoder) {
        let p = self.params.clone();
        let cc = self.channels;
        let c = p.channels;
        let up = self.upsample;
        let n = pcm.len() / cc * up;
        let lm = (n / SHORT_BLOCK).trailing_zeros() as usize;
        debug_assert_eq!(n, SHORT_BLOCK << lm);
        let (start, end) = (p.start, p.end);
        let hybrid = start != 0;
        let tone = p.tone.as_ref();
        let bitres = BITRES as i32;

        // Bits taken by the SILK layer and by padding for its rounding.
        let tell0_frac = enc.tell_frac();
        let mut tell = enc.tell();
        let filled = (tell + 4) >> 3;
        let mut bytes = enc.storage() as i32;
        let mut available = bytes - filled;

        // Settle the size of the frame, or its limit with VBR.
        let mut vbr_rate = 0;
        let mut effective_bytes;
        match p.bitrate {
            Some(rate) if p.vbr => {
                vbr_rate = (rate * n as i32 + 3000) / 6000;
                effective_bytes = vbr_rate >> (3 + bitres);
            }
            _ => {
                if let Some(rate) = p.bitrate {
                    let mut bits = rate * n as i32;
                    if tell > 1 {
                        bits += tell * 48000;
                    }
                    bytes = bytes.min((bits + 4 * 48000) / (8 * 48000)).max(2);
                    enc.shrink(bytes as usize);
                }
                effective_bytes = bytes - filled;
            }
        }
        // Rate that would give similar quality with 20 ms frames.
        let overhead = (40 * c as i32 + 20) * ((400 >> lm) - 50);
        let mut equiv_rate = ((bytes * 8 * 50) << (3 - lm)) - overhead;
        if let Some(rate) = p.bitrate {
            equiv_rate = equiv_rate.min(rate - overhead);
        }
        if vbr_rate > 0 && p.constrained_vbr {
            let max = (2 * vbr_rate - self.st.vbr_reservoir) >> (bitres + 3);
            let max = max.max(if tell == 1 { 2 } else { 0 }).min(available);
            if max < available {
                bytes = filled + max;
                available = max;
                enc.shrink(bytes as usize);
            }
        }
        let mut total_bits = bytes * 8;

        // Silence takes a single flag.
        let split = c * (n - OVERLAP) / up;
        let overlap_max = max_abs(&pcm[split..split + c * OVERLAP / up]);
        let peak = self
            .st
            .overlap_max
            .max(max_abs(&pcm[..split]))
            .max(overlap_max);
        self.st.overlap_max = overlap_max;
        let mut silence = false;
        if tell == 1 {
            silence = peak <= 1.0 / (1u32 << p.lsb_depth) as f32;
            enc.bit_logp(silence, 15);
        }
        if silence {
            if vbr_rate > 0 {
                bytes = bytes.min(filled + 2);
                effective_bytes = bytes;
                total_bits = bytes * 8;
                available = 2;
                enc.shrink(bytes as usize);
            }
            tell = bytes * 8;
            enc.consume_all();
        }

        // Each channel's overlap with the last frame, then the new samples.
        let mut input = [[0f32; MAX_FRAME + OVERLAP]; 2];
        for (ch, input) in input[..cc].iter_mut().enumerate() {
            self.preemphasize(pcm, ch, &mut input[OVERLAP..OVERLAP + n], peak > 65536.0);
        }

        let room = (p.lfe && available > 3) || available > 12 * c as i32;
        let enabled = room && !hybrid && !silence && !p.no_prefilter && p.complexity >= 5;
        let old_filter = self.st.prefilter;
        let (filter, coded_gain) = self.prefilter(&mut input, n, enabled, available, tone);
        let period = filter.period as f64;
        let old_period = old_filter.period.max(MIN_PERIOD) as f64;
        let pitch_change = (filter.gain > 0.4 || old_filter.gain > 0.4)
            && tone.is_none_or(|t| t.tonality as f64 > 0.3)
            && (period > 1.26 * old_period || period < 0.79 * old_period);
        match coded_gain {
            None => {
                if !hybrid && tell + 16 <= total_bits {
                    enc.bit_logp(false, 1);
                }
            }
            Some(gain) => {
                enc.bit_logp(true, 1);
                let period = filter.period as u32 + 1;
                let octave = (ilog(period) - 5) as u32;
                enc.uint(octave, 6);
                enc.bits(period - (16 << octave), 4 + octave);
                enc.bits(gain, 3);
                enc.icdf(filter.tapset, &TAPSET_ICDF, 2);
            }
        }

        // Transform, with short blocks if the signal changes suddenly.
        let mut tr = Transients::default();
        if p.complexity >= 1 && !p.lfe {
            let allow_weak = hybrid && effective_bytes < 15 && !p.silk.voiced;
            let views = [&input[0][..n + OVERLAP], &input[1][..n + OVERLAP]];
            tr = analysis::transients(&views[..cc], allow_weak, &self.tuning);
        }
        let can_switch = lm > 0 && enc.tell() + 3 <= total_bits;
        let mut transient = tr.found && can_switch;
        let mut spec = [[0f32; MAX_FRAME]; 2];
        let mut log_e2 = None;
        if transient && p.complexity >= 8 {
            self.transform(&input, &mut spec, lm, false);
            let energy = band_energies(&spec, end, c, lm);
            log_e2 = Some(analysis::log_energies(&energy, end, c, 0.5 * lm as f32));
        }
        self.transform(&input, &mut spec, lm, transient);
        if cc == 2 && c == 1 {
            tr.channel = 0;
        }
        let mut energy = band_energies(&spec, end, c, lm);
        if p.lfe {
            for i in 2..end {
                energy[0][i] = energy[0][i].min(1e-4 * energy[0][0]).max(1e-15);
            }
        }
        let mut log_e = analysis::log_energies(&energy, end, c, 0.0);

        let mut surround = Surround::default();
        if let Some(mask) = p.energy_mask.as_ref().filter(|_| !hybrid && !p.lfe) {
            surround = Surround::new(mask, self.st.last_coded_bands.max(2), c);
        }

        // Compare the loudness with that of the last few frames.
        let mut temporal = 0.0;
        if !p.lfe {
            let offset = if transient { 0.5 * lm as f32 } else { 0.0 };
            let mut follow = -10f32;
            let mut avg = 0f32;
            for i in start..end {
                follow = (follow - 1.0).max(log_e[0][i] - offset);
                if c == 2 {
                    follow = follow.max(log_e[1][i] - offset);
                }
                avg += follow;
            }
            avg /= (end - start) as f32;
            temporal = (avg - self.st.spec_avg).clamp(-1.5, 3.0);
            self.st.spec_avg += 0.02 * temporal;
        }

        let mut log_e2 = log_e2.unwrap_or(log_e);
        if can_switch
            && !transient
            && p.complexity >= 5
            && !p.lfe
            && !hybrid
            && analysis::energy_jumped(
                &log_e,
                &self.st.old_energy,
                start,
                end,
                c,
                self.tuning.transient_jump,
            )
        {
            transient = true;
            self.transform(&input, &mut spec, lm, true);
            energy = band_energies(&spec, end, c, lm);
            log_e = analysis::log_energies(&energy, end, c, 0.0);
            for e in log_e2[..c].iter_mut().flat_map(|e| &mut e[..end]) {
                *e += 0.5 * lm as f32;
            }
            tr.strength = 0.2;
        }
        if can_switch {
            enc.bit_logp(transient, 3);
        }
        let mut x = spec;
        normalize(&mut x, &energy, end, c, lm);

        let dyn_alloc = analysis::dynalloc(&DynallocParams {
            log_e: &log_e,
            log_e2: &log_e2,
            old_e: &self.st.old_energy,
            start,
            end,
            channels: c,
            lm,
            lsb_depth: p.lsb_depth,
            transient,
            vbr: p.vbr,
            constrained_vbr: p.constrained_vbr,
            effective_bytes,
            lfe: p.lfe,
            surround: &surround.dynalloc,
            tone,
            tuning: &self.tuning,
        });

        let (mut tf_flags, mut tf_select) = ([transient as usize; NB_BANDS], 0);
        if effective_bytes >= 15 * c as i32 && !hybrid && p.complexity >= 2 && !p.lfe {
            let lambda =
                (self.tuning.tf_change_low / effective_bytes + 2).max(self.tuning.tf_change);
            (tf_flags, tf_select) = analysis::time_frequency(
                &x[tr.channel],
                end,
                transient,
                lm,
                lambda,
                tr.strength,
                &dyn_alloc.importance,
                &self.tuning,
            );
        } else if hybrid && tr.weak {
            // Better time resolution is enough for a weak transient.
            tf_flags = [1; NB_BANDS];
        } else if hybrid && effective_bytes < 15 && !p.silk.voiced {
            tf_flags = [0; NB_BANDS];
            tf_select = transient as usize;
        }

        // Energies that hardly change are held, which hides quantization.
        for ch in 0..c {
            for i in start..end {
                if (log_e[ch][i] - self.st.old_energy[ch][i]).abs() < 2.0 {
                    log_e[ch][i] -= self.st.energy_error[ch][i] * self.tuning.energy_hold;
                }
            }
        }
        let mut error = [[0f32; NB_BANDS]; 2];
        energy::code_coarse(
            enc,
            &CoarseParams {
                start,
                end,
                channels: c,
                lm,
                budget: total_bits,
                available_bytes: available as usize,
                force_intra: p.force_intra,
                two_pass: p.complexity >= 4,
                loss_rate: p.loss_rate,
                lfe: p.lfe,
            },
            &log_e,
            &mut self.st.old_energy,
            &mut error,
            &mut self.st.delayed_intra,
        );
        let tf_res = code_tf(enc, start..end, transient, &tf_flags, lm, tf_select);

        if enc.tell() + 4 <= total_bits {
            let spread = &mut self.st.spread;
            if p.lfe {
                spread.tapset = 0;
                spread.decision = Spread::Normal;
            } else if hybrid {
                spread.decision = match p.complexity {
                    0 => Spread::None,
                    _ if transient => Spread::Normal,
                    _ => Spread::Aggressive,
                };
            } else if transient || p.complexity < 3 || available < 10 * c as i32 {
                spread.decision = match p.complexity {
                    0 => Spread::None,
                    _ => Spread::Normal,
                };
            } else {
                let update_tapset = coded_gain.is_some();
                spread.update(
                    &x,
                    update_tapset,
                    end,
                    c,
                    lm,
                    &dyn_alloc.spread_weight,
                    self.tuning.spread_offset,
                );
            }
            enc.icdf(spread.decision as usize, &SPREAD_ICDF, 5);
        }

        // Boosts for bands that stand out.
        let mut offsets = dyn_alloc.offsets;
        if p.lfe {
            offsets[0] = (effective_bytes / 3).min(8);
        }
        let caps = alloc::caps(lm, c);
        total_bits <<= BITRES;
        let total_boost = code_boosts(enc, start..end, c, lm, &caps, &mut offsets, total_bits);
        tell = enc.tell_frac();

        let mut dual_stereo = false;
        if c == 2 {
            if lm != 0 {
                dual_stereo = analysis::prefers_dual_stereo(&x, lm, self.tuning.dual_stereo);
            }
            self.st.intensity = analysis::choose_intensity(
                (equiv_rate as f32 * self.tuning.intensity_rate) as i32,
                self.st.intensity,
            )
            .clamp(start, end);
        }

        let mut trim = 5;
        if tell + (6 << BITRES) <= total_bits - total_boost {
            if start > 0 || p.lfe {
                self.st.stereo_saving = 0.0;
            } else {
                trim = analysis::allocation_trim(
                    &x,
                    &log_e,
                    end,
                    lm,
                    c,
                    tone,
                    &mut self.st.stereo_saving,
                    tr.strength,
                    self.st.intensity,
                    surround.trim,
                    equiv_rate,
                    &self.tuning,
                );
            }
            enc.icdf(trim, &TRIM_ICDF, 7);
            tell = enc.tell_frac();
        }

        if vbr_rate > 0 {
            let lm_diff = 3 - lm;
            bytes = bytes.min(1275 >> lm_diff);
            let mut base = if hybrid {
                (vbr_rate - ((9 * c as i32 + 4) << BITRES)).max(0)
            } else {
                vbr_rate - ((40 * c as i32 + 20) << BITRES)
            };
            if p.constrained_vbr {
                base += self.st.vbr_offset >> lm_diff;
            }
            let mut target = base;
            if hybrid {
                // Tonal noise shaping needs more bits, quiet speech fewer.
                if p.silk.offset < 100 {
                    target += (12 << BITRES) >> lm_diff;
                }
                if p.silk.offset > 100 {
                    target -= (18 << BITRES) >> lm_diff;
                }
                target += ((tr.strength - 0.25) * (50 << BITRES) as f32) as i32;
                // Transients get a minimum.
                if tr.strength > 0.7 {
                    target = target.max(50 << BITRES);
                }
            } else {
                target = self.vbr_target(&VbrParams {
                    base_target: base,
                    lm,
                    rate: equiv_rate,
                    total_boost: dyn_alloc.total_boost,
                    strength: tr.strength,
                    pitch_change,
                    max_depth: dyn_alloc.max_depth,
                    tone,
                    surround: p.energy_mask.as_ref().map(|_| surround.masking),
                    temporal,
                });
            }
            target += tell;
            let round_up = (1 << (BITRES + 3)) - 1;
            let mut min = ((tell + total_boost + round_up) >> (BITRES + 3)) + 2;
            if hybrid {
                // Leave room for the redundancy flag and its data.
                min =
                    min.max((tell0_frac + (37 << BITRES) + total_boost + round_up) >> (BITRES + 3));
            }
            available = ((target + (1 << (BITRES + 2))) >> (BITRES + 3))
                .max(min)
                .min(bytes);
            let mut delta = target - vbr_rate;
            target = available << (BITRES + 3);
            if silence {
                available = 2;
                target = (2 * 8) << BITRES;
                delta = 0;
            }
            let st = &mut self.st;
            let alpha = if st.vbr_count < VBR_SETTLED {
                st.vbr_count += 1;
                1.0 / (st.vbr_count + 20) as f32
            } else {
                0.001
            };
            if p.constrained_vbr {
                // Keep the long-term average on target.
                st.vbr_reservoir += target - vbr_rate;
                let drift = (delta << lm_diff) - st.vbr_offset - st.vbr_drift;
                st.vbr_drift += (alpha * drift as f32) as i32;
                st.vbr_offset = -st.vbr_drift;
                if st.vbr_reservoir < 0 {
                    let adjust = -st.vbr_reservoir / (8 << BITRES);
                    if !silence {
                        available += adjust;
                    }
                    st.vbr_reservoir = 0;
                }
            }
            bytes = bytes.min(available);
            enc.shrink(bytes as usize);
        }

        let mut bits = ((bytes * 8) << BITRES) - enc.tell_frac() - 1;
        let anti_collapse_rsv = if transient && lm >= 2 && bits >= (lm as i32 + 2) << BITRES {
            1 << BITRES
        } else {
            0
        };
        bits -= anti_collapse_rsv;
        let mut bandwidth = end - 1;
        if let Some(tone) = tone {
            let min = match () {
                _ if equiv_rate < 32000 * c as i32 => 13,
                _ if equiv_rate < 48000 * c as i32 => 16,
                _ if equiv_rate < 60000 * c as i32 => 18,
                _ if equiv_rate < 80000 * c as i32 => 19,
                _ => 20,
            };
            bandwidth = tone.bandwidth.max(min);
        }
        if p.lfe {
            bandwidth = 1;
        }
        let alloc = alloc::allocate(
            &mut Allocator {
                enc,
                start,
                lm,
                prev_coded: self.st.last_coded_bands,
                bandwidth,
                intensity: self.st.intensity,
                dual_stereo,
                tuning: &self.tuning,
            },
            &AllocParams {
                start,
                end,
                channels: c,
                lm,
                trim: trim as i32,
                total: bits,
                boosts: &offsets,
                caps: &caps,
            },
        );
        self.st.intensity = alloc.intensity;
        self.st.last_coded_bands = match self.st.last_coded_bands {
            0 => alloc.coded_bands,
            last => alloc.coded_bands.clamp(last - 1, last + 1),
        };

        let old = &mut self.st.old_energy;
        energy::code_fine(enc, old, &mut error, start..end, c, &alloc.fine);
        bands::code_shapes(
            enc,
            &mut x,
            &ShapeParams {
                start,
                end,
                lm,
                channels: c,
                transient,
                spread: self.st.spread.decision,
                tf_res: &tf_res,
                total_bits: ((bytes * 8) << BITRES) - anti_collapse_rsv,
                no_inversion: p.no_inversion,
                energy: &energy,
                thorough: p.complexity >= 8,
            },
            &alloc,
            &mut self.st.rng,
        );
        if anti_collapse_rsv > 0 {
            enc.bits((self.st.consec_transient < 2) as u32, 1);
        }
        let left = bytes * 8 - enc.tell();
        energy::code_final(enc, old, &mut error, start..end, c, &alloc, left);

        // Prepare for the next frame.
        self.st.energy_error = [[0.0; NB_BANDS]; 2];
        for ch in 0..c {
            for i in start..end {
                self.st.energy_error[ch][i] = error[ch][i].clamp(-0.5, 0.5);
            }
        }
        if silence {
            old[..c].fill([SILENCE; NB_BANDS]);
        }
        if cc == 2 && c == 1 {
            old[1] = old[0];
        }
        for old in old {
            old[..start].fill(0.0);
            old[end..].fill(0.0);
        }
        self.st.prefilter = filter;
        if transient || !can_switch {
            self.st.consec_transient += 1;
        } else {
            self.st.consec_transient = 0;
        }
        self.st.rng = enc.range();
        enc.finish();
    }

    /// Scales one channel to 16-bit range, upsamples it with zeros and
    /// flattens its spectrum.
    fn preemphasize(&mut self, pcm: &[f32], ch: usize, out: &mut [f32], clip: bool) {
        let limit = if clip { 65536.0 } else { f32::INFINITY };
        let x = pcm[ch..].iter().step_by(self.channels);
        let x = x.map(|x| (x * 32768.0).clamp(-limit, limit));
        preemphasize(x, self.upsample, out, &mut self.st.preemphasis[ch]);
    }

    /// Attenuates the harmonics of the pitch, which the decoder's postfilter
    /// restores. Returns the filter, and its quantized gain if it is on.
    fn prefilter(
        &mut self,
        input: &mut [[f32; MAX_FRAME + OVERLAP]; 2],
        n: usize,
        enabled: bool,
        available: i32,
        tone: Option<&ToneInfo>,
    ) -> (Postfilter, Option<u32>) {
        let cc = self.channels;
        let st = &mut self.st;
        // The unfiltered signal, with its history.
        let mut pre = [[0f32; MAX_PERIOD + MAX_FRAME]; 2];
        for ((pre, input), hist) in pre.iter_mut().zip(&*input).zip(&st.history).take(cc) {
            pre[..MAX_PERIOD].copy_from_slice(hist);
            pre[MAX_PERIOD..MAX_PERIOD + n].copy_from_slice(&input[OVERLAP..OVERLAP + n]);
        }

        let old = st.prefilter;
        let mut period = MIN_PERIOD;
        let mut gain = 0.0;
        if enabled {
            let mut low = [0f32; (MAX_PERIOD + MAX_FRAME) / 2];
            let low = &mut low[..(MAX_PERIOD + n) / 2];
            let views = [&pre[0][..MAX_PERIOD + n], &pre[1][..MAX_PERIOD + n]];
            pitch::downsample(&views[..cc], low);
            let max = MAX_PERIOD - 3 * MIN_PERIOD;
            let found = MAX_PERIOD - pitch::search(&low[MAX_PERIOD / 2..], low, n, max);
            (period, gain) =
                pitch::remove_doubling(low, MAX_PERIOD, MIN_PERIOD, n, found, old.period, old.gain);
            period = period.min(MAX_PERIOD - 2);
            gain *= 0.7;
            // A filter that reaches across a lost packet does harm.
            if self.params.loss_rate > 2 {
                gain *= 0.5;
            }
            if self.params.loss_rate > 4 {
                gain *= 0.5;
            }
            if self.params.loss_rate > 8 {
                gain = 0.0;
            }
        }
        if let Some(tone) = tone {
            gain *= tone.max_pitch_ratio;
        }

        let mut threshold = 0.2f32;
        if period.abs_diff(old.period) * 10 > period {
            threshold += 0.2;
        }
        if available < 25 {
            threshold += 0.1;
        }
        if available < 35 {
            threshold += 0.1;
        }
        if old.gain > 0.4 {
            threshold -= 0.1;
        }
        if old.gain > 0.55 {
            threshold -= 0.1;
        }
        let mut coded = None;
        if gain < threshold.max(0.2) {
            gain = 0.0;
        } else {
            if (gain - old.gain).abs() < 0.1 {
                gain = old.gain;
            }
            let q = ((0.5 + gain * 32.0 / 3.0).floor() as i32 - 1).clamp(0, 7);
            gain = 0.09375 * (q + 1) as f32;
            coded = Some(q as u32);
        }

        let new = Postfilter {
            period,
            gain,
            tapset: st.spread.tapset,
        };
        for ch in 0..cc {
            let (input, pre) = (&mut input[ch], &pre[ch]);
            input[..OVERLAP].copy_from_slice(&st.overlap[ch]);
            postfilter::remove(
                &mut input[OVERLAP..OVERLAP + n],
                pre,
                MAX_PERIOD,
                &old,
                &new,
            );
            st.overlap[ch].copy_from_slice(&input[n..n + OVERLAP]);
            st.history[ch].copy_from_slice(&pre[n..n + MAX_PERIOD]);
        }
        (new, coded)
    }

    /// Runs the MDCT over every channel, mixing them if fewer are coded.
    fn transform(
        &self,
        input: &[[f32; MAX_FRAME + OVERLAP]; 2],
        out: &mut Spectrum,
        lm: usize,
        short: bool,
    ) {
        let n = SHORT_BLOCK << lm;
        let (blocks, block_lm) = if short { (1 << lm, 0) } else { (1, lm) };
        let size = n / blocks;
        for (input, out) in input.iter().zip(out.iter_mut()).take(self.channels) {
            for b in 0..blocks {
                let x = &input[b * size..(b + 1) * size + OVERLAP];
                fft::mdct(x, &mut out[b..], block_lm, blocks);
            }
        }
        let c = self.params.channels;
        if self.channels == 2 && c == 1 {
            let [a, b] = out;
            for (a, b) in a[..n].iter_mut().zip(b) {
                *a = 0.5 * *a + 0.5 * *b;
            }
        }
        if self.upsample != 1 {
            for out in &mut out[..c] {
                let bound = n / self.upsample;
                for v in &mut out[..bound] {
                    *v *= self.upsample as f32;
                }
                out[bound..n].fill(0.0);
            }
        }
    }

    /// Size a frame should have, in 1/8 bit, given what it contains.
    fn vbr_target(&self, v: &VbrParams) -> i32 {
        let p = &self.params;
        let t = &self.tuning;
        let (c, lm) = (p.channels, v.lm);
        let intensity = self.st.intensity;
        let coded_bands = match self.st.last_coded_bands {
            0 => NB_BANDS,
            n => n,
        };
        let stereo_bands = if c == 2 {
            intensity.min(coded_bands)
        } else {
            0
        };
        let bins = ((EBANDS[coded_bands] + EBANDS[stereo_bands]) << lm) as i32;
        let mut target = v.base_target;
        if let Some(tone) = v.tone {
            if tone.activity < t.vbr_activity {
                target -= ((bins << BITRES) as f32 * (t.vbr_activity - tone.activity)) as i32;
            }
        }
        if c == 2 {
            let dof = (EBANDS[stereo_bands] << lm) as i32 - stereo_bands as i32;
            // At most this share can be saved.
            let max = t.vbr_stereo_max * dof as f32 / bins as f32;
            let saving = self.st.stereo_saving.min(1.0);
            target -= (max * target as f32)
                .min((saving - t.vbr_stereo_offset) * (dof << BITRES) as f32)
                as i32;
        }
        target += v.total_boost - (t.vbr_boost_offset * (1 << lm) as f32) as i32;
        // Transients cost more.
        target +=
            (t.vbr_transient_gain * (v.strength - t.vbr_transient_offset) * target as f32) as i32;
        if let Some(tone) = v.tone.filter(|_| !p.lfe) {
            let tonal = (tone.tonality - t.vbr_tonal_floor).max(0.0) - t.vbr_tonal_offset;
            target += ((bins << BITRES) as f32 * t.vbr_tonal_gain * tonal) as i32;
            if v.pitch_change {
                target += ((bins << BITRES) as f32 * t.vbr_pitch_change) as i32;
            }
        }
        if let Some(masking) = v.surround.filter(|_| !p.lfe) {
            let changed = target + (masking * (bins << BITRES) as f32) as i32;
            target = changed.max(target / 4);
        }
        // Quiet signals do not need more than reaches the noise floor.
        let all_bins = (EBANDS[NB_BANDS - 2] << lm) as i32;
        let floor = (((c as i32 * all_bins) << BITRES) as f32 * v.max_depth) as i32;
        target = target.min(floor.max(target >> 2));

        if (v.surround.is_none() || p.lfe) && p.constrained_vbr {
            target = v.base_target + (t.vbr_constrained * (target - v.base_target) as f32) as i32;
        }
        if v.surround.is_none() && v.strength < 0.2 {
            let amount = t.vbr_temporal * (96000 - v.rate).clamp(0, 32000) as f32;
            target += (v.temporal * amount * target as f32) as i32;
        }
        target.min(2 * v.base_target)
    }
}

/// Effects of the energy mask of surround sound.
struct Surround {
    dynalloc: [f32; NB_BANDS],
    trim: f32,
    masking: f32,
}

impl Default for Surround {
    fn default() -> Self {
        Surround {
            dynalloc: [0.0; NB_BANDS],
            trim: 0.0,
            masking: 0.0,
        }
    }
}

impl Surround {
    fn new(mask: &EnergyMask, end: usize, channels: usize) -> Self {
        let mut out = Surround::default();
        let (mut avg, mut diff) = (0f32, 0f32);
        let mut count = 0;
        for mask in &mask[..channels] {
            for (i, &m) in mask[..end].iter().enumerate() {
                let mut m = m.clamp(-2.0, 0.25);
                if m > 0.0 {
                    m *= 0.5;
                }
                avg += m * alloc::width(i) as f32;
                count += alloc::width(i);
                diff += m * (1 + 2 * i as i32 - end as i32) as f32;
            }
        }
        avg /= count as f32;
        avg += 0.2;
        diff = diff * 6.0 / (channels * (end - 1) * (end + 1) * end) as f32;
        diff *= 0.5;
        // Don't let the slope get too steep.
        diff = diff.clamp(-0.031, 0.031);
        let mid = (0i32..)
            .find(|&b| EBANDS[b as usize + 1] >= EBANDS[end] / 2)
            .unwrap_or(0);
        let mut boosted = 0;
        for i in 0..end {
            let line = avg + diff * (i as i32 - mid) as f32;
            let m = if channels == 2 {
                mask[0][i].max(mask[1][i])
            } else {
                mask[0][i]
            };
            let above = m.min(0.0) - line;
            if above > 0.25 {
                out.dynalloc[i] = above - 0.25;
                boosted += 1;
            }
        }
        if boosted >= 3 {
            // Boosting many bands is better done by raising the rate.
            avg += 0.25;
            if avg > 0.0 {
                avg = 0.0;
                diff = 0.0;
                out.dynalloc = [0.0; NB_BANDS];
            } else {
                for d in &mut out.dynalloc[..end] {
                    *d = (*d - 0.25).max(0.0);
                }
            }
        }
        out.masking = avg + 0.2;
        out.trim = 64.0 * diff;
        out
    }
}

/// Upsamples `x` with zeros into `out` and flattens its spectrum.
fn preemphasize(x: impl Iterator<Item = f32>, upsample: usize, out: &mut [f32], mem: &mut f32) {
    out.iter_mut()
        .step_by(upsample)
        .zip(x)
        .for_each(|(o, x)| *o = x);
    for o in out {
        let x = *o;
        *o = x - *mem;
        *mem = super::PREEMPHASIS * x;
    }
}

fn band_energies(x: &Spectrum, end: usize, channels: usize, lm: usize) -> BandEnergies {
    let mut out = [[0f32; NB_BANDS]; 2];
    for (out, x) in out.iter_mut().zip(x).take(channels) {
        for (i, e) in out[..end].iter_mut().enumerate() {
            let band = &x[EBANDS[i] << lm..EBANDS[i + 1] << lm];
            *e = (1e-27 + dot(band, band)).sqrt();
        }
    }
    out
}

/// Scales every band to unit norm.
fn normalize(x: &mut Spectrum, energy: &BandEnergies, end: usize, channels: usize, lm: usize) {
    for (x, energy) in x.iter_mut().zip(energy).take(channels) {
        for i in 0..end {
            let g = 1.0 / (1e-27 + energy[i]);
            for v in &mut x[EBANDS[i] << lm..EBANDS[i + 1] << lm] {
                *v *= g;
            }
        }
    }
}

/// Codes the time-frequency flags and returns the resolutions they stand for.
fn code_tf(
    enc: &mut RangeEncoder,
    bands: std::ops::Range<usize>,
    transient: bool,
    flags: &[usize; NB_BANDS],
    lm: usize,
    select: usize,
) -> [i32; NB_BANDS] {
    let mut budget = enc.storage() as i32 * 8;
    let mut logp = if transient { 2 } else { 4 };
    let select_rsv = lm > 0 && enc.tell() + logp < budget;
    budget -= select_rsv as i32;
    let mut coded = [0usize; NB_BANDS];
    let mut cur = 0;
    let mut changed = 0;
    for i in bands.clone() {
        if enc.tell() + logp <= budget {
            enc.bit_logp(flags[i] != cur, logp as u32);
            cur = flags[i];
            changed |= cur;
        }
        coded[i] = cur;
        logp = if transient { 4 } else { 5 };
    }
    let row = &TF_SELECT[lm][if transient { 4 } else { 0 }..];
    let mut select = select;
    if select_rsv && row[changed] != row[2 + changed] {
        enc.bit_logp(select != 0, 1);
    } else {
        select = 0;
    }
    let mut out = [0; NB_BANDS];
    for i in bands {
        out[i] = row[2 * select + coded[i]] as i32;
    }
    out
}

/// Codes the number of boosts of each band, replacing them by what they are
/// worth in 1/8 bit. Returns the total.
fn code_boosts(
    enc: &mut RangeEncoder,
    bands: std::ops::Range<usize>,
    channels: usize,
    lm: usize,
    caps: &[i32; NB_BANDS],
    offsets: &mut [i32; NB_BANDS],
    total_bits: i32,
) -> i32 {
    let mut logp = 6;
    let mut total = 0;
    for i in bands {
        let width = (channels as i32 * alloc::width(i)) << lm;
        let quanta = (width << BITRES).min(width.max(6 << BITRES));
        let mut loop_logp = logp;
        let mut boost = 0;
        let mut j = 0;
        while enc.tell_frac() + (loop_logp << BITRES) < total_bits - total && boost < caps[i] {
            let more = j < offsets[i];
            enc.bit_logp(more, loop_logp as u32);
            if !more {
                break;
            }
            boost += quanta;
            total += quanta;
            loop_logp = 1;
            j += 1;
        }
        if j > 0 {
            logp = (logp - 1).max(2);
        }
        offsets[i] = boost;
    }
    total
}
