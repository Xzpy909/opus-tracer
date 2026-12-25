//! The SILK encoder. A port of the floating-point encoder of libopus (BSD
//! licence, see `LICENSE-LIBOPUS`), making the same decisions.
// Constants are those of the reference, to choose the same as it does.
#![allow(clippy::approx_constant, clippy::excessive_precision)]
#![allow(clippy::needless_range_loop)]

mod channel;
mod dsp;
mod gains;
mod lowpass;
mod ltp;
mod nlsf;
mod nsq;
mod pitch;
mod shape;
mod stereo;
pub mod tables;
mod vad;
mod write;

use super::math::*;
use super::tables::{LBRR_FLAGS_2_ICDF, LBRR_FLAGS_3_ICDF};
use super::{CondCoding, SignalType, MAX_FRAME_LENGTH, MAX_FS_KHZ};
use crate::range_encoder::RangeEncoder;
use channel::ChannelEncoder;
use stereo::{StereoEncoder, StereoFrame};

const MAX_SHAPE_ORDER: usize = 24;
const MAX_SHAPE_WINDOW: usize = 15 * MAX_FS_KHZ;
const BIT_RESERVOIR_DECAY_MS: i32 = 500;

/// Settings of one packet, and what the encoder reports back.
#[derive(Clone, Debug, Default)]
pub struct SilkControl {
    /// Channels of the input and of the bitstream.
    pub api_channels: usize,
    pub channels: usize,
    /// Rate of the input, and limits for the internal one.
    pub api_khz: usize,
    pub max_khz: usize,
    pub min_khz: usize,
    pub desired_khz: usize,
    /// 10, 20, 40 or 60.
    pub packet_ms: usize,
    pub bitrate: i32,
    pub loss_perc: i32,
    pub complexity: i32,
    /// Send redundancy for the previous packet.
    pub lbrr: bool,
    pub dtx: bool,
    pub cbr: bool,
    /// Make packets independent of earlier ones.
    pub no_prediction: bool,
    pub max_bits: i32,
    /// Fade to mono, ahead of a switch to one channel.
    pub to_mono: bool,
    /// The internal rate may change at once: the caller hides the switch.
    pub can_switch: bool,

    // Results.
    pub internal_khz: usize,
    pub allow_bandwidth_switch: bool,
    pub wideband_unfiltered: bool,
    pub stereo_width_q14: i32,
    /// The encoder waits for `can_switch`.
    pub switch_ready: bool,
    pub voiced: bool,
    pub offset_q10: i32,
}

/// How to treat the 10 ms ahead of the first frame after another codec.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Prefill {
    /// Start over.
    Reset,
    /// Start over, but continue a change of bandwidth.
    KeepTransition,
}

#[derive(Clone)]
pub struct SilkEncoder {
    ch: [ChannelEncoder; 2],
    stereo: StereoEncoder,
    lbrr_bits: i32,
    bits_exceeded: i32,
    channels: usize,
    prev_channels: usize,
    ms_since_switch: i32,
    allow_bandwidth_switch: bool,
    prev_mid_only: bool,
}

impl SilkEncoder {
    pub fn new() -> Self {
        SilkEncoder {
            ch: [ChannelEncoder::new(), ChannelEncoder::new()],
            stereo: StereoEncoder::default(),
            lbrr_bits: 0,
            bits_exceeded: 0,
            channels: 1,
            prev_channels: 0,
            ms_since_switch: 0,
            allow_bandwidth_switch: false,
            prev_mid_only: false,
        }
    }

    /// Smoothed cutoff of the pitch-tracking high-pass, on a log scale.
    pub fn high_pass_q15(&self) -> i32 {
        self.ch[0].high_pass_q15
    }

    /// Feeds 10 ms through the filters only.
    pub fn prefill(&mut self, c: &mut SilkControl, pcm: &[i16], mode: Prefill, silence: bool) {
        let (packet_ms, complexity) = (c.packet_ms, c.complexity);
        self.begin(c);
        let mut low_pass = self.ch[0].low_pass.clone();
        low_pass.saved_khz = self.ch[0].fs_khz;
        for ch in &mut self.ch[..c.channels] {
            *ch = ChannelEncoder::new();
            if mode == Prefill::KeepTransition {
                ch.low_pass = low_pass.clone();
            }
        }
        c.packet_ms = 10;
        c.complexity = 0;
        self.configure(c, true);
        self.buffer_input(c, pcm);
        self.allow_bandwidth_switch = false;
        if self.ch[0].input_len >= self.ch[0].frame_length {
            let rate = self.track_rates(c, 0, None);
            let rates = self.convert_stereo(c, rate, None, silence);
            self.ch[0].detect_activity(silence);
            for (ch, rate) in self.ch[..c.channels].iter_mut().zip(rates) {
                if rate > 0 {
                    ch.prefill_frame();
                }
                ch.input_len = 0;
                ch.frames_encoded += 1;
            }
            self.prev_mid_only = self.stereo.mid_only[0];
        }
        self.report(c);
        c.packet_ms = packet_ms;
        c.complexity = complexity;
        for ch in &mut self.ch[..c.channels] {
            ch.configured = false;
        }
    }

    /// Encodes interleaved `pcm` of one packet, at most `c.packet_ms` long.
    /// Returns the size in bytes so far, or 0 if nothing needs to be sent.
    /// `silence` overrules the voice activity detector.
    pub fn encode(
        &mut self,
        c: &mut SilkControl,
        pcm: &[i16],
        enc: &mut RangeEncoder,
        silence: bool,
    ) -> usize {
        let transition = self.begin(c);
        self.configure(c, transition);
        let blocks_10ms = pcm.len() / (c.api_channels * c.api_khz * 10);
        let blocks = (blocks_10ms / 2).max(1);
        let mut pcm = pcm;
        let mut bytes = 0;
        for block in 0.. {
            pcm = &pcm[self.buffer_input(c, pcm)..];
            self.allow_bandwidth_switch = false;
            if self.ch[0].input_len < self.ch[0].frame_length {
                break;
            }
            let lbrr_bits = if self.ch[0].frames_encoded == 0 {
                self.write_redundancy(c, enc)
            } else {
                0
            };
            let rate = self.track_rates(c, lbrr_bits, Some(enc));
            let rates = self.convert_stereo(c, rate, Some(enc), silence);
            self.ch[0].detect_activity(silence);

            for n in 0..c.channels {
                let mut max_bits = c.max_bits;
                match (blocks, block) {
                    (2, 0) => max_bits = max_bits * 3 / 5,
                    (3, 0) => max_bits = max_bits * 2 / 5,
                    (3, 1) => max_bits = max_bits * 3 / 4,
                    _ => {}
                }
                let mut cbr = c.cbr && block == blocks - 1;
                if c.channels == 2 && n == 0 && rates[1] > 0 {
                    // Leave the rest of the packet to the side channel.
                    cbr = false;
                    max_bits -= c.max_bits / (blocks as i32 * 2);
                }
                if rates[n] > 0 {
                    let cond = if self.ch[0].frames_encoded <= n {
                        CondCoding::Independent
                    } else if n > 0 && self.prev_mid_only {
                        CondCoding::IndependentNoLtpScaling
                    } else {
                        CondCoding::Conditional
                    };
                    let ch = &mut self.ch[n];
                    ch.set_rate(rates[n]);
                    ch.encode_frame(enc, cond, max_bits, cbr);
                    bytes = (enc.tell() as usize + 7) >> 3;
                }
                let ch = &mut self.ch[n];
                ch.configured = false;
                ch.input_len = 0;
                ch.frames_encoded += 1;
            }
            self.prev_mid_only = self.stereo.mid_only[self.ch[0].frames_encoded - 1];
            if bytes > 0 && self.ch[0].frames_encoded == self.ch[0].frames_per_packet {
                bytes = self.finish_packet(c, enc, bytes);
            }
            if pcm.is_empty() {
                break;
            }
        }
        self.report(c);
        bytes
    }

    /// Returns whether the packet format changes.
    fn begin(&mut self, c: &mut SilkControl) -> bool {
        c.switch_ready = false;
        for ch in &mut self.ch {
            ch.first_frame |= c.no_prediction;
            ch.frames_encoded = 0;
        }
        if c.channels > self.channels {
            self.ch[1] = ChannelEncoder::new();
            self.stereo.restart();
        }
        let transition = c.packet_ms != self.ch[0].packet_ms || c.channels != self.channels;
        self.channels = c.channels;
        transition
    }

    fn configure(&mut self, c: &mut SilkControl, transition: bool) {
        for n in 0..c.channels {
            let forced_khz = (n == 1).then_some(self.ch[0].fs_khz);
            let ch = &mut self.ch[n];
            ch.allow_bandwidth_switch = self.allow_bandwidth_switch;
            ch.configure(c, forced_khz);
            if ch.first_frame || transition {
                ch.lbrr_flags = [false; 3];
            }
            ch.in_dtx = ch.dtx;
        }
    }

    /// Resamples input into the channel buffers until a frame is complete.
    /// Returns the number of values consumed.
    fn buffer_input(&mut self, c: &SilkControl, pcm: &[i16]) -> usize {
        let fs = self.ch[0].fs_khz;
        let at = self.ch[0].input_len + 2;
        let ms = (self.ch[0].frame_length - self.ch[0].input_len) / fs;
        let ms = ms.min(pcm.len() / (c.api_channels * c.api_khz));
        let n = ms * c.api_khz;
        let end = at + ms * fs;
        let mut buf = [0i16; 20 * 48];
        let buf = &mut buf[..n];
        let first_of_packet = self.ch[0].frames_encoded == 0;
        let [ch0, ch1] = &mut self.ch;
        if c.api_channels == 2 && c.channels == 2 {
            if self.prev_channels == 1 && first_of_packet {
                ch1.resampler = ch0.resampler.clone();
            }
            for (side, ch) in [&mut *ch0, &mut *ch1].into_iter().enumerate() {
                for (b, x) in buf.iter_mut().zip(pcm.chunks_exact(2)) {
                    *b = x[side];
                }
                ch.resampler.process(&mut ch.input[at..end], buf);
                ch.input_len += ms * fs;
            }
        } else if c.api_channels == 2 {
            for (b, x) in buf.iter_mut().zip(pcm.chunks_exact(2)) {
                *b = rshift_round(x[0] as i32 + x[1] as i32, 1) as i16;
            }
            ch0.resampler.process(&mut ch0.input[at..end], buf);
            if self.prev_channels == 2 && first_of_packet && ch1.fs_khz == fs {
                // Blend with the other resampler to avoid a jump.
                let mut other = [0i16; MAX_FRAME_LENGTH];
                ch1.resampler.process(&mut other[..ms * fs], buf);
                for (x, &o) in ch0.input[at..end].iter_mut().zip(&other) {
                    *x = ((*x as i32 + o as i32) >> 1) as i16;
                }
            }
            ch0.input_len += ms * fs;
        } else {
            buf.copy_from_slice(&pcm[..n]);
            ch0.resampler.process(&mut ch0.input[at..end], buf);
            ch0.input_len += ms * fs;
        }
        n * c.api_channels
    }

    /// Codes the packet header with room for the flags, then the copies of
    /// the last packet's frames. Returns their size.
    fn write_redundancy(&mut self, c: &SilkControl, enc: &mut RangeEncoder) -> i32 {
        let frames = self.ch[0].frames_per_packet;
        let flag_bits = (frames + 1) * c.channels;
        enc.icdf(0, &[(256 - (256 >> flag_bits)) as u8, 0], 8);
        let start = enc.tell();
        for ch in &mut self.ch[..c.channels] {
            let symbol = (0..frames).fold(0, |s, i| s | (ch.lbrr_flags[i] as usize) << i);
            ch.has_lbrr = symbol > 0;
            if symbol > 0 {
                match frames {
                    2 => enc.icdf(symbol - 1, &LBRR_FLAGS_2_ICDF, 8),
                    3 => enc.icdf(symbol - 1, &LBRR_FLAGS_3_ICDF, 8),
                    _ => {}
                }
            }
        }
        for i in 0..frames {
            for n in 0..c.channels {
                if !self.ch[n].lbrr_flags[i] {
                    continue;
                }
                if c.channels == 2 && n == 0 {
                    stereo::write_pred(enc, &self.stereo.indices[i]);
                    if !self.ch[1].lbrr_flags[i] {
                        stereo::write_mid_only(enc, self.stereo.mid_only[i]);
                    }
                }
                self.ch[n].write_redundancy(enc, i);
            }
        }
        for ch in &mut self.ch[..c.channels] {
            ch.lbrr_flags = [false; 3];
        }
        enc.tell() - start
    }

    /// Updates the high-pass cutoff and returns the bitrate of the frame.
    /// `enc` is absent while prefilling.
    fn track_rates(&mut self, c: &SilkControl, lbrr_bits: i32, enc: Option<&RangeEncoder>) -> i32 {
        self.ch[0].track_high_pass();
        let mut bits = c.bitrate.wrapping_mul(c.packet_ms as i32) / 1000;
        if enc.is_some() {
            self.lbrr_bits = if lbrr_bits < 10 {
                0
            } else if self.lbrr_bits < 10 {
                lbrr_bits
            } else {
                (self.lbrr_bits + lbrr_bits) / 2
            };
            bits -= self.lbrr_bits;
        }
        bits /= self.ch[0].frames_per_packet as i32;
        let mut rate = smulbb(bits, if c.packet_ms == 10 { 100 } else { 50 });
        rate -= self.bits_exceeded * 1000 / BIT_RESERVOIR_DECAY_MS;
        let encoded = self.ch[0].frames_encoded as i32;
        if let (Some(enc), 1..) = (enc, encoded) {
            let ahead = enc.tell() - self.lbrr_bits - bits * encoded;
            rate -= ahead * 1000 / BIT_RESERVOIR_DECAY_MS;
        }
        rate.clamp(c.bitrate.min(5000), c.bitrate.max(5000))
    }

    /// Applies mid/side coding if stereo. Returns the bitrate per channel.
    fn convert_stereo(
        &mut self,
        c: &SilkControl,
        rate: i32,
        enc: Option<&mut RangeEncoder>,
        silence: bool,
    ) -> [i32; 2] {
        let [ch0, ch1] = &mut self.ch;
        let n = ch0.frame_length;
        let i = ch0.frames_encoded;
        if c.channels == 1 {
            ch0.input[..2].copy_from_slice(&self.stereo.mid);
            self.stereo.mid.copy_from_slice(&ch0.input[n..n + 2]);
            return [rate, 0];
        }
        let frame = StereoFrame {
            total_rate: rate,
            speech_q8: ch0.activity.speech_q8,
            to_mono: c.to_mono,
            fs_khz: ch0.fs_khz,
            len: n,
        };
        let rates = self.stereo.mix(i, &mut ch0.input, &mut ch1.input, &frame);
        let mid_only = self.stereo.mid_only[i];
        if mid_only {
            ch1.vad_flags[i] = false;
        } else {
            if self.prev_mid_only {
                ch1.clear_history();
            }
            ch1.detect_activity(silence);
        }
        if let Some(enc) = enc {
            stereo::write_pred(enc, &self.stereo.indices[i]);
            if !ch1.vad_flags[i] {
                stereo::write_mid_only(enc, mid_only);
            }
        }
        rates
    }

    /// Fills in the header flags and updates the bit reservoir. Returns the
    /// final size.
    fn finish_packet(&mut self, c: &SilkControl, enc: &mut RangeEncoder, bytes: usize) -> usize {
        let frames = self.ch[0].frames_per_packet;
        let chs = &self.ch[..c.channels];
        let mut flags = 0u32;
        for ch in chs {
            for &active in &ch.vad_flags[..frames] {
                flags = flags << 1 | active as u32;
            }
            flags = flags << 1 | ch.has_lbrr as u32;
        }
        enc.patch_initial_bits(flags, ((frames + 1) * c.channels) as u32);
        let bytes = if chs.iter().all(|ch| ch.in_dtx) {
            0
        } else {
            bytes
        };

        self.bits_exceeded += bytes as i32 * 8;
        self.bits_exceeded -= c.bitrate.wrapping_mul(c.packet_ms as i32) / 1000;
        self.bits_exceeded = self.bits_exceeded.clamp(0, 10000);

        // Wait for a pause to switch bandwidth, but not forever.
        let threshold = smlawb(13, 3188, self.ms_since_switch);
        self.allow_bandwidth_switch = self.ch[0].activity.speech_q8 < threshold;
        if self.allow_bandwidth_switch {
            self.ms_since_switch = 0;
        } else {
            self.ms_since_switch += c.packet_ms as i32;
        }
        bytes
    }

    fn report(&mut self, c: &mut SilkControl) {
        let ch = &self.ch[0];
        self.prev_channels = c.channels;
        c.allow_bandwidth_switch = self.allow_bandwidth_switch;
        c.wideband_unfiltered = ch.fs_khz == 16 && ch.low_pass.mode == 0;
        c.internal_khz = ch.fs_khz;
        c.stereo_width_q14 = if c.to_mono {
            0
        } else {
            self.stereo.smooth_width_q14
        };
        c.voiced = ch.indices.signal_type == SignalType::Voiced;
        c.offset_q10 = nsq::OFFSETS_Q10[c.voiced as usize][ch.indices.quant_offset];
    }
}
