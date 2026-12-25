//! Encoding of a single frame once its mode and bandwidth are settled.

use super::analysis::Finding;
use super::filter::*;
use super::rate::{redundancy_bytes, silk_share};
use super::{Application, Encoder, Frame};
use crate::celt::enc::{CeltEncoder, SilkInfo};
use crate::packet::{self, Bandwidth, Mode};
use crate::range_encoder::RangeEncoder;
use crate::silk::enc::Prefill;
use crate::silk::math::{log2lin, smlawb};
use crate::Error;

pub const ACTIVITY_THRESHOLD: f32 = 0.1;
/// Ratio of the loudest speech to noise that counts as inactive.
const NOISE_RATIO: f32 = 316.23;
const HYBRID_START: usize = 17;

/// What to do with a frame.
pub struct FrameJob {
    /// Largest size, first byte included.
    pub max_bytes: i32,
    pub bitrate: i32,
    /// The bitrate, corrected for circumstances that cost quality.
    pub rate: i32,
    pub vbr: bool,
    pub lsb_depth: i32,
    pub found: Finding,
    pub silent: bool,
    /// Add a CELT frame that smooths over a change of layers.
    pub redundancy: bool,
    pub celt_to_silk: bool,
    /// The next packet is CELT.
    pub to_celt: bool,
    pub prefill: Option<Prefill>,
}

pub fn mean_energy(pcm: &[f32]) -> f32 {
    pcm.iter().fold(0f32, |s, x| s + x * x) / pcm.len() as f32
}

fn to_i16(x: &f32) -> i16 {
    (x * 32768.0).clamp(-32768.0, 32767.0).round_ties_even() as i16
}

/// Encodes a CELT frame of a fixed size on its own.
fn separate_frame(celt: &mut CeltEncoder, pcm: &[f32], bytes: usize) -> RangeEncoder {
    let mut enc = RangeEncoder::new(bytes);
    celt.encode(pcm, &mut enc);
    enc
}

/// Counts time without activity; true if the frame need not be sent.
fn skip_inactive(active: bool, inactive: &mut i32, half_ms: i32) -> bool {
    const BEFORE: i32 = 10 * 20 * 2;
    const LONGEST: i32 = 20 * 20 * 2;
    if active {
        *inactive = 0;
        return false;
    }
    *inactive += half_ms;
    if *inactive > BEFORE + LONGEST {
        *inactive = BEFORE;
    }
    *inactive > BEFORE
}

impl Encoder {
    pub(super) fn encode_frame(&mut self, pcm: &[f32], job: &FrameJob) -> Result<Frame, Error> {
        let (khz, channels) = (self.khz, self.channels);
        let len = pcm.len() / channels;
        let units = len * 2 / (5 * khz);
        let frame_rate = 400 / units as i32;
        let max_bytes = job.max_bytes;
        if max_bytes < 3 {
            return Err(Error::OutputTooSmall);
        }
        let dtx = self.options.dtx;
        let use_mask = self.energy_mask.is_some();
        let st = &mut self.st;
        let mode = st.mode;
        let hybrid = mode == Mode::Hybrid;
        let stream_channels = st.stream_channels as i32;
        let mut bandwidth = st.bandwidth;
        st.final_range = 0;

        let mut active = None;
        if job.silent {
            active = Some(false);
        } else if job.found.valid {
            active = Some(
                job.found.tone.activity_probability >= ACTIVITY_THRESHOLD
                    || st.peak_energy < NOISE_RATIO * mean_energy(pcm),
            );
        }

        let mut redundancy = job.redundancy;
        let mut celt_to_silk = job.celt_to_silk;
        let mut prefill = job.prefill;
        if core::mem::take(&mut st.bandwidth_switched) {
            redundancy = true;
            celt_to_silk = true;
            prefill = Some(Prefill::KeepTransition);
        }
        let mut extra = 0;
        if redundancy && mode != Mode::Celt {
            extra = redundancy_bytes(max_bytes, job.bitrate, frame_rate, stream_channels);
        }
        redundancy = extra > 0;
        let target = (max_bytes - extra).min(job.bitrate * units as i32 / (400 * 8)) - 1;
        let mut enc = RangeEncoder::new(max_bytes as usize - 1);

        // Filtered input, starting a few milliseconds back to let the CELT
        // layer look ahead.
        let delay = match self.application {
            Application::LowDelay => 0,
            _ => 4 * khz * channels,
        };
        let mut buf = vec![0f32; delay + pcm.len()];
        let history = st.delay.len();
        buf[..delay].copy_from_slice(&st.delay[history - delay..]);
        let target_q15 = if mode == Mode::Celt {
            min_cutoff_q15()
        } else {
            st.silk.high_pass_q15()
        };
        st.cutoff_q15 = smlawb(st.cutoff_q15, target_q15 - st.cutoff_q15, 983);
        let input = &mut buf[delay..];
        if self.application == Application::Voip {
            let cutoff = log2lin(st.cutoff_q15 >> 8);
            high_pass(pcm, input, &mut st.filter_mem, channels, khz, cutoff);
        } else {
            dc_reject(pcm, input, &mut st.filter_mem, channels, khz);
        }
        let energy = input.iter().fold(0f32, |s, x| s + x * x);
        if energy.is_nan() || energy >= 1e9 {
            input.fill(0.0);
            st.filter_mem = [[0.0; 2]; 2];
        }

        let mut high_band_gain = 1.0;
        if mode != Mode::Celt {
            let total = 8 * target * frame_rate;
            let share = |rate: i32| {
                let fec = st.fec;
                silk_share(rate, bandwidth, units == 8, job.vbr, fec, stream_channels)
            };
            let c = &mut st.silk_mode;
            c.bitrate = total;
            if hybrid {
                c.bitrate = share(total);
                if !use_mask {
                    // Fade out a high band that is starved of bits.
                    let celt = -(total - c.bitrate) as f32 * (1.0 / 1024.0);
                    let exp = (std::f64::consts::LN_2 * celt as f64).exp() as f32;
                    high_band_gain = 1.0 - exp;
                }
            }
            if let (Some(mask), true, false) = (&self.energy_mask, job.vbr, self.lfe) {
                c.bitrate += mask_offset(mask, channels, st.bandwidth, c.bitrate);
            }
            c.packet_ms = units * 5 / 2;
            c.api_channels = channels;
            c.channels = st.stream_channels;
            c.api_khz = khz;
            c.complexity = self.options.complexity as i32;
            c.loss_perc = self.options.packet_loss as i32;
            c.lbrr = st.fec;
            c.desired_khz = match bandwidth {
                Bandwidth::Narrow => 8,
                Bandwidth::Medium => 12,
                _ => 16,
            };
            c.min_khz = if hybrid { 16 } else { 8 };
            c.max_khz = 16;
            if mode == Mode::Silk {
                let mut max_rate = frame_rate * max_bytes * 8;
                if frame_rate > 50 {
                    max_rate = max_rate * 2 / 3;
                }
                if max_rate < 8000 {
                    c.max_khz = 12;
                }
                if max_rate < 7000 {
                    c.max_khz = 8;
                }
                c.desired_khz = c.desired_khz.min(c.max_khz);
            }
            c.cbr = !job.vbr;
            c.no_prediction = !self.options.prediction;
            c.max_bits = (max_bytes - 1) * 8;
            if extra >= 2 {
                c.max_bits -= extra * 8 + 1;
                if hybrid {
                    c.max_bits -= 20;
                }
            }
            if hybrid && c.cbr {
                // Let SILK vary; CELT makes up for it.
                let other = (c.max_bits - c.bitrate * units as i32 / 400).max(0);
                c.max_bits = (c.max_bits - other * 3 / 4).max(0);
                c.cbr = false;
            } else if hybrid {
                let max_rate = share(c.max_bits * 400 / units as i32);
                c.max_bits = max_rate * units as i32 / 400;
            }
            let silence = active == Some(false);
            if let Some(prefill) = prefill {
                let fade = (6 * khz - khz * 5 / 2) * channels;
                st.delay[..fade].fill(0.0);
                let end = fade + khz * 5 / 2 * channels;
                gain_fade(&mut st.delay[fade..end], 0.0, 1.0, channels, khz);
                let pcm: Vec<i16> = st.delay.iter().map(to_i16).collect();
                st.silk.prefill(c, &pcm, prefill, silence);
                c.can_switch = false;
            }
            let pcm: Vec<i16> = buf[delay..].iter().map(to_i16).collect();
            let bytes = st.silk.encode(c, &pcm, &mut enc, silence);
            if mode == Mode::Silk {
                bandwidth = match c.internal_khz {
                    8 => Bandwidth::Narrow,
                    12 => Bandwidth::Medium,
                    _ => Bandwidth::Wide,
                };
            }
            c.can_switch = c.switch_ready && !st.more_frames;
            if bytes == 0 {
                return Ok(Frame {
                    toc: packet::toc(mode, bandwidth, units, st.stream_channels),
                    data: vec![],
                    dtx: true,
                });
            }
            if c.can_switch {
                extra = redundancy_bytes(max_bytes, job.bitrate, frame_rate, stream_channels);
                redundancy = extra > 0;
                celt_to_silk = false;
                st.bandwidth_switched = true;
            }
        }

        // Settings that all CELT frames below share.
        let celt = &mut st.celt;
        let p = &mut celt.params;
        p.end = match bandwidth {
            Bandwidth::Narrow => 13,
            Bandwidth::Medium | Bandwidth::Wide => 17,
            Bandwidth::SuperWide => 19,
            Bandwidth::Full => 21,
        };
        p.channels = st.stream_channels;
        p.bitrate = None;
        p.complexity = self.options.complexity as i32;
        p.loss_rate = self.options.packet_loss as i32;
        p.lsb_depth = job.lsb_depth;
        p.no_inversion = !self.options.phase_inversion;
        p.lfe = self.lfe;
        if mode != Mode::Silk {
            p.no_prefilter = !self.options.prediction;
            p.force_intra = !self.options.prediction;
        }

        let short = khz * 5 / 2 * channels;
        let switched = st.prev_mode.is_some_and(|prev| prev != mode);
        let before = (switched && mode != Mode::Silk).then(|| {
            let at = history - delay - short;
            st.delay[at..at + short].to_vec()
        });
        if history > buf.len() {
            st.delay.copy_within(buf.len().., 0);
            st.delay[history - buf.len()..].copy_from_slice(&buf);
        } else {
            st.delay.copy_from_slice(&buf[buf.len() - history..]);
        }

        if st.high_band_gain < 1.0 || high_band_gain < 1.0 {
            gain_fade(
                &mut buf[..pcm.len()],
                st.high_band_gain,
                high_band_gain,
                channels,
                khz,
            );
        }
        st.high_band_gain = high_band_gain;
        let c = &mut st.silk_mode;
        if !hybrid || stream_channels == 1 {
            c.stereo_width_q14 = match job.rate {
                32001.. => 16384,
                ..=15999 => 0,
                r => 16384 - 2048 * (32000 - r) / (r - 14000),
            };
        }
        let width = c.stereo_width_q14;
        if !use_mask && channels == 2 && st.stereo_width_q14.min(width) < 1 << 14 {
            let g = |w: i32| w as f32 * (1.0 / 16384.0);
            stereo_fade(&mut buf[..pcm.len()], g(st.stereo_width_q14), g(width), khz);
            st.stereo_width_q14 = width;
        }

        // Announce the redundant frame if it still fits.
        let room = (max_bytes - 1) * 8;
        let overhead = 17 + 20 * hybrid as i32;
        if mode != Mode::Celt && enc.tell() + overhead <= room {
            if hybrid {
                enc.bit_logp(redundancy, 12);
            }
            if redundancy {
                enc.bit_logp(celt_to_silk, 1);
                let used = enc.tell() + 7 + if hybrid { 11 } else { 0 };
                extra = extra.min(max_bytes - 1 - (used >> 3)).clamp(2, 257);
                if hybrid {
                    enc.uint(extra as u32 - 2, 256);
                }
            }
        } else {
            redundancy = false;
        }
        if !redundancy {
            st.bandwidth_switched = false;
            extra = 0;
        }

        let tell = enc.tell();
        if mode == Mode::Silk {
            enc.finish();
        } else {
            enc.shrink((max_bytes - 1 - extra) as usize);
        }
        if redundancy || mode != Mode::Silk {
            celt.params.tone = job.found.valid.then_some(job.found.tone);
        }
        if hybrid {
            celt.params.silk = SilkInfo {
                voiced: c.voiced,
                offset: c.offset_q10,
            };
        }
        let mut extra_frame = None;
        if redundancy && celt_to_silk {
            celt.params.start = 0;
            celt.params.vbr = false;
            extra_frame = Some(separate_frame(celt, &buf[..2 * short], extra as usize));
            celt.reset();
        }
        if mode != Mode::Silk {
            let p = &mut celt.params;
            p.start = if hybrid { HYBRID_START } else { 0 };
            p.vbr = job.vbr;
            if job.vbr {
                p.constrained_vbr =
                    !hybrid && self.options.rate_control == super::RateControl::Constrained;
                let rate = if hybrid {
                    job.bitrate - c.bitrate
                } else {
                    job.bitrate
                };
                if rate > 500 {
                    p.bitrate = Some(rate.min(260_000 * channels as i32));
                }
            }
            if let Some(before) = before {
                celt.reset();
                separate_frame(celt, &before, 2);
                celt.params.no_prefilter = true;
                celt.params.force_intra = true;
            }
            if enc.tell() <= 8 * enc.storage() as i32 {
                celt.encode(&buf[..pcm.len()], &mut enc);
            } else {
                enc.finish();
            }
        }
        if redundancy && !celt_to_silk {
            celt.reset();
            let p = &mut celt.params;
            p.start = 0;
            p.no_prefilter = true;
            p.force_intra = true;
            p.vbr = false;
            p.bitrate = None;
            let end = pcm.len();
            separate_frame(celt, &buf[end - 3 * short..end - 2 * short], 2);
            extra_frame = Some(separate_frame(
                celt,
                &buf[end - 2 * short..end],
                extra as usize,
            ));
        }

        let extra_range = extra_frame.as_ref().map_or(0, RangeEncoder::range);
        st.final_range = enc.range() ^ extra_range;
        st.prev_mode = Some(if job.to_celt { Mode::Celt } else { mode });
        st.prev_channels = st.stream_channels;
        st.first = false;
        let mut frame = Frame {
            toc: packet::toc(mode, bandwidth, units, st.stream_channels),
            data: vec![],
            dtx: false,
        };
        if let (true, Some(active)) = (dtx, active) {
            if skip_inactive(active, &mut st.inactive, units as i32 * 5) {
                st.final_range = 0;
                frame.dtx = true;
                return Ok(frame);
            }
        } else {
            st.inactive = 0;
        }

        let bytes = enc.bytes();
        if enc.tell().max(tell) > room {
            // Does not fit: have the decoder conceal it.
            frame.data.push(0);
            st.final_range = 0;
        } else if mode == Mode::Silk {
            let mut n = (tell as usize + 7) >> 3;
            while !redundancy && n > 2 && bytes[n - 1] == 0 {
                n -= 1;
            }
            frame.data.extend_from_slice(&bytes[..n]);
        } else {
            frame.data.extend_from_slice(bytes);
        }
        if let Some(extra) = extra_frame {
            frame.data.extend_from_slice(extra.bytes());
        }
        Ok(frame)
    }
}

/// Change of the SILK bitrate that suits the masking by other channels.
fn mask_offset(
    mask: &crate::celt::enc::EnergyMask,
    channels: usize,
    bandwidth: Bandwidth,
    bitrate: i32,
) -> i32 {
    let (end, hz) = match bandwidth {
        Bandwidth::Narrow => (13, 8000.0),
        Bandwidth::Medium => (15, 12000.0),
        _ => (17, 16000.0),
    };
    let mut sum = 0f32;
    for mask in &mask[..channels] {
        for m in &mask[..end] {
            let m = m.clamp(-2.0, 0.5);
            sum += if m > 0.0 { 0.5 * m } else { m };
        }
    }
    let depth = sum / end as f32 * channels as f32 + 0.2;
    let offset = ((hz * depth) as i32).max(-2 * bitrate / 3);
    if bandwidth >= Bandwidth::SuperWide {
        3 * offset / 5
    } else {
        offset
    }
}
