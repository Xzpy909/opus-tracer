//! Encoder for a single Opus stream: choice of mode, bandwidth and channels,
//! and mixing of the SILK and CELT layers. Follows the reference
//! implementation in these choices.

mod analysis;
mod filter;
mod frame;
mod model;
mod rate;

use crate::celt::enc::{CeltEncoder, EnergyMask, Tuning};
use crate::packet::{self, Bandwidth, Mode};
use crate::silk::enc::{Prefill, SilkControl, SilkEncoder};
use crate::Error;
use analysis::{is_silent, Analyzer, Finding};
use filter::StereoWidth;
use frame::FrameJob;
use rate::{blend, Conditions};

/// What the audio is for.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum Application {
    /// Calls: favours intelligible speech and removes rumble.
    Voip,
    /// Music, podcasts, anything that should sound like the original.
    #[default]
    Audio,
    /// Shortest delay. Speech at low bitrates sounds worse.
    LowDelay,
}

/// Target bitrate.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum Bitrate {
    /// Follows from the sample rate, frame size and channel count. 111 kb/s
    /// for stereo at 48 kHz and 20 ms.
    #[default]
    Auto,
    /// As much as fits in the output slice.
    Max,
    /// Bits per second, from 500 to 300000 for each channel.
    Bits(u32),
}

/// How closely packets keep to the bitrate.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum RateControl {
    /// Spends bits where they are needed. Best quality for its size.
    Variable,
    /// Like `Variable`, but a transmission at the target bitrate is never
    /// late by more than about a frame.
    #[default]
    Constrained,
    /// All packets have the same size.
    Constant,
}

/// Kind of content.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum Signal {
    /// Detected while encoding.
    #[default]
    Auto,
    /// Speech.
    Voice,
    /// Music or anything else.
    Music,
}

/// Redundancy that lets a decoder make up for lost packets.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum Fec {
    /// None.
    #[default]
    Off,
    /// Used whenever the expected loss makes it worthwhile. Music may then be
    /// coded like speech.
    On,
    /// Used for speech only; music keeps its quality.
    KeepMusic,
}

/// Settings of an encoder. All may change between packets.
///
/// More may be added, so start from the default and change what matters:
///
/// ```
/// use opus_tracer::{Bitrate, EncoderOptions};
///
/// let mut options = EncoderOptions::default();
/// options.bitrate = Bitrate::Bits(96_000);
/// options.complexity = 5;
/// ```
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct EncoderOptions {
    /// Target bitrate.
    pub bitrate: Bitrate,
    /// How closely to keep to it.
    pub rate_control: RateControl,
    /// Effort from 0 to 10. Higher sounds better and takes longer.
    pub complexity: u8,
    /// Kind of content.
    pub signal: Signal,
    /// Fixed audio bandwidth. By default it follows from the bitrate and the
    /// content.
    pub bandwidth: Option<Bandwidth>,
    /// Limit for the automatic choice.
    pub max_bandwidth: Bandwidth,
    /// Fixed number of coded channels, 1 or 2. By default stereo is mixed
    /// down when the bitrate is too low for it.
    pub coded_channels: Option<usize>,
    /// Redundancy against packet loss.
    pub fec: Fec,
    /// Expected packet loss in percent.
    pub packet_loss: u8,
    /// Sends packets of a single byte, which may as well be left out, during
    /// silence.
    pub dtx: bool,
    /// Significant bits of the input, from 8 to 24.
    pub lsb_depth: u8,
    /// Lets packets depend on earlier ones. Without it, a stream recovers
    /// faster after a loss and sounds worse otherwise.
    pub prediction: bool,
    /// Lets the two channels have opposite phase in stereo coding. Turn it off
    /// if the output is likely to be mixed to mono.
    pub phase_inversion: bool,
}

impl Default for EncoderOptions {
    fn default() -> Self {
        EncoderOptions {
            bitrate: Bitrate::Auto,
            rate_control: RateControl::Constrained,
            complexity: 10,
            signal: Signal::Auto,
            bandwidth: None,
            max_bandwidth: Bandwidth::Full,
            coded_channels: None,
            fec: Fec::Off,
            packet_loss: 0,
            dtx: false,
            lsb_depth: 24,
            prediction: true,
            phase_inversion: true,
        }
    }
}

impl EncoderOptions {
    /// Moves values out of range to the nearest valid one, for an encoder with
    /// `channels` channels and at least `min_bitrate` bits per second.
    pub(crate) fn clamp(&mut self, channels: usize, min_bitrate: u32) {
        self.complexity = self.complexity.min(10);
        self.packet_loss = self.packet_loss.min(100);
        self.lsb_depth = self.lsb_depth.clamp(8, 24);
        self.coded_channels = self.coded_channels.map(|c| c.clamp(1, channels.min(2)));
        if let Bitrate::Bits(b) = &mut self.bitrate {
            *b = (*b).clamp(min_bitrate, 300_000 * channels as u32);
        }
    }
}

/// Largest packet that holds a single frame.
const MAX_SINGLE: usize = 1276;

/// Everything that describes the signal so far, and choices with hysteresis.
#[derive(Clone)]
struct State {
    silk: SilkEncoder,
    silk_mode: SilkControl,
    celt: CeltEncoder,
    analyzer: Analyzer,
    stream_channels: usize,
    stereo_width_q14: i32,
    cutoff_q15: i32,
    high_band_gain: f32,
    filter_mem: [[f32; 2]; 2],
    mode: Mode,
    prev_mode: Option<Mode>,
    prev_channels: usize,
    bandwidth: Bandwidth,
    auto_bandwidth: Bandwidth,
    fec: bool,
    /// SILK changed its rate after the last frame.
    bandwidth_switched: bool,
    first: bool,
    /// More frames of the same packet follow.
    more_frames: bool,
    width: StereoWidth,
    /// The last 10 ms of filtered input.
    delay: Vec<f32>,
    detected_bandwidth: Option<Bandwidth>,
    /// Probability of speech in percent.
    voice_ratio: Option<i32>,
    /// Time without activity in half milliseconds.
    inactive: i32,
    peak_energy: f32,
    final_range: u32,
}

/// Encoder for a mono or stereo Opus stream.
///
/// ```
/// use opus_tracer::{Application, Bitrate, Encoder, EncoderOptions};
///
/// let mut options = EncoderOptions::default();
/// options.bitrate = Bitrate::Bits(96_000);
/// let mut encoder = Encoder::new(48000, 2, Application::Audio, options)?;
/// let audio = [0f32; 2 * 960]; // 20 ms
/// let mut packet = [0u8; opus_tracer::MAX_PACKET_BYTES];
/// let len = encoder.encode(&audio, &mut packet)?;
/// let packet = &packet[..len];
/// # assert!(len > 0);
/// # Ok::<(), opus_tracer::Error>(())
/// ```
#[derive(Clone)]
pub struct Encoder {
    options: EncoderOptions,
    khz: usize,
    channels: usize,
    application: Application,
    /// Set for the streams of surround sound.
    pub(crate) lfe: bool,
    pub(crate) forced_mode: Option<Mode>,
    pub(crate) energy_mask: Option<EnergyMask>,
    st: State,
}

impl Encoder {
    /// Creates an encoder for 1 or 2 `channels`. `sample_rate` must be 8000,
    /// 12000, 16000, 24000 or 48000 Hz.
    pub fn new(
        sample_rate: u32,
        channels: usize,
        application: Application,
        options: EncoderOptions,
    ) -> Result<Self, Error> {
        if !matches!(sample_rate, 8000 | 12000 | 16000 | 24000 | 48000) {
            return Err(Error::UnsupportedSampleRate(sample_rate));
        }
        if !matches!(channels, 1 | 2) {
            return Err(Error::InvalidChannelLayout);
        }
        let khz = sample_rate as usize / 1000;
        let mut encoder = Encoder {
            options: EncoderOptions::default(),
            khz,
            channels,
            application,
            lfe: false,
            forced_mode: None,
            energy_mask: None,
            st: State::new(khz, channels),
        };
        encoder.set_options(options);
        Ok(encoder)
    }

    /// Input sample rate in Hz.
    pub fn sample_rate(&self) -> u32 {
        self.khz as u32 * 1000
    }

    /// Input channel count.
    pub fn channels(&self) -> usize {
        self.channels
    }

    /// Current settings.
    pub fn options(&self) -> &EncoderOptions {
        &self.options
    }

    /// Changes the settings from the next packet on. Values out of range are
    /// moved to the nearest valid one.
    pub fn set_options(&mut self, options: EncoderOptions) {
        self.options = options;
        self.options.clamp(self.channels, 500);
    }

    /// Delay of the encoder in samples per channel. A decoder at the same rate
    /// adds none, so this many samples are to be dropped at the start of its
    /// output, which Ogg Opus calls the pre-skip.
    pub fn lookahead(&self) -> usize {
        let base = self.khz * 5 / 2;
        match self.application {
            Application::LowDelay => base,
            _ => base + self.khz * 4,
        }
    }

    /// Range coder state after the last packet, which a decoder of the packet
    /// must reach too: see [`Decoder::final_range`](crate::Decoder::final_range).
    pub fn final_range(&self) -> u32 {
        self.st.final_range
    }

    /// Forgets the signal so far. Keeps the settings.
    pub fn reset(&mut self) {
        let tuning = self.st.celt.tuning.clone();
        self.st = State::new(self.khz, self.channels);
        self.st.celt.tuning = tuning;
    }

    /// Replaces the constants behind the choices of the encoder.
    #[doc(hidden)]
    pub fn set_tuning(&mut self, tuning: Tuning) {
        self.st.celt.tuning = tuning;
    }

    /// Encodes one packet of interleaved samples into `out`, returning its
    /// size.
    ///
    /// The input must last 2.5, 5, 10, 20, 40, 60, 80, 100 or 120 ms. 20 ms
    /// suits most uses; shorter ones cost quality, longer ones only save
    /// overhead. The length of `out` limits the size of the packet:
    /// [`MAX_PACKET_BYTES`](crate::MAX_PACKET_BYTES) never does.
    pub fn encode(&mut self, pcm: &[f32], out: &mut [u8]) -> Result<usize, Error> {
        let packet = self.encode_packet(pcm, out.len(), self.options.lsb_depth)?;
        let mut data = Vec::with_capacity(out.len().min(4096));
        packet.write(&mut data, false);
        out[..data.len()].copy_from_slice(&data);
        Ok(data.len())
    }

    /// Like [`encode`](Self::encode), for 16-bit samples.
    pub fn encode_i16(&mut self, pcm: &[i16], out: &mut [u8]) -> Result<usize, Error> {
        let pcm: Vec<f32> = pcm.iter().map(|&x| x as f32 / 32768.0).collect();
        let depth = self.options.lsb_depth;
        self.options.lsb_depth = depth.min(16);
        let result = self.encode(&pcm, out);
        self.options.lsb_depth = depth;
        result
    }

    /// Bitrate in effect, for frames of `units` times 2.5 ms.
    fn bitrate(&self, units: i32, max_bytes: i32) -> i32 {
        match self.options.bitrate {
            Bitrate::Auto => 60 * 400 / units + (self.khz * 1000 * self.channels) as i32,
            Bitrate::Max => max_bytes * 8 * 400 / units,
            Bitrate::Bits(b) => b as i32,
        }
    }

    /// Bandwidth that the analysis found any content in.
    fn read_finding(&mut self, found: &Finding) {
        let signal = self.options.signal;
        let st = &mut self.st;
        st.detected_bandwidth = None;
        if !found.valid {
            return;
        }
        if signal == Signal::Auto {
            let prob = match st.prev_mode {
                None => found.tone.music_prob,
                Some(Mode::Celt) => found.tone.music_prob_max,
                Some(_) => found.tone.music_prob_min,
            };
            st.voice_ratio = Some((0.5 + (100.0 * (1.0 - prob)) as f64).floor() as i32);
        }
        st.detected_bandwidth = Some(match found.tone.bandwidth {
            ..=12 => Bandwidth::Narrow,
            13 | 14 => Bandwidth::Medium,
            15 | 16 => Bandwidth::Wide,
            17 | 18 => Bandwidth::SuperWide,
            _ => Bandwidth::Full,
        });
    }

    /// Likelihood of speech, up to 127.
    fn voice_estimate(&self) -> i32 {
        match (self.options.signal, self.st.voice_ratio) {
            (Signal::Voice, _) => 127,
            (Signal::Music, _) => 0,
            (_, Some(ratio)) => {
                let voice = (ratio * 327) >> 8;
                if self.application == Application::Audio {
                    voice.min(115)
                } else {
                    voice
                }
            }
            _ if self.application == Application::Voip => 115,
            _ => 48,
        }
    }

    /// Encodes a packet of at most `out_bytes` bytes.
    pub(crate) fn encode_packet(
        &mut self,
        pcm: &[f32],
        out_bytes: usize,
        lsb_depth: u8,
    ) -> Result<EncodedPacket, Error> {
        let (khz, channels) = (self.khz, self.channels);
        let unit = khz * 5 / 2 * channels;
        let units = pcm.len() / unit;
        if !pcm.len().is_multiple_of(unit)
            || !matches!(units, 1 | 2 | 4 | 8 | 16 | 24 | 32 | 40 | 48)
        {
            return Err(Error::InvalidFrameSize);
        }
        let mut max_bytes = out_bytes.min(MAX_SINGLE) as i32;
        if max_bytes == 0 || (max_bytes == 1 && units == 40) {
            return Err(Error::OutputTooSmall);
        }
        let lsb_depth = lsb_depth as i32;
        let options = self.options.clone();
        let vbr = options.rate_control != RateControl::Constant;
        let frame_rate = 400 / units as i32;
        self.st.final_range = 0;
        self.st.celt.params.energy_mask = self.energy_mask;

        let mut found = Finding::default();
        let mut silent = false;
        let mut analyzed_from = None;
        if options.complexity >= 7 && khz >= 16 {
            silent = is_silent(pcm, lsb_depth);
            let st = &mut self.st;
            analyzed_from = Some(st.analyzer.position());
            st.analyzer.feed(pcm, lsb_depth);
            found = st.analyzer.read(units);
            if !silent && found.tone.activity_probability > frame::ACTIVITY_THRESHOLD {
                st.peak_energy = (0.999 * st.peak_energy).max(frame::mean_energy(pcm));
            }
        } else {
            self.st.analyzer.reset();
        }
        if !silent {
            self.st.voice_ratio = None;
        }
        self.read_finding(&found);

        let stereo_input = channels == 2 && options.coded_channels != Some(1);
        let stereo_width = if stereo_input {
            self.st.width.update(pcm, frame_rate as usize)
        } else {
            0.0
        };
        let mut bitrate = self.bitrate(units as i32, max_bytes);
        let mut cbr_bytes = 0;
        if !vbr {
            // In twelfths, as 60 ms and more is not a whole number per second.
            let rate12 = 12 * 400 / units as i32;
            cbr_bytes = ((12 * bitrate / 8 + rate12 / 2) / rate12).min(max_bytes);
            bitrate = cbr_bytes * rate12 * 8 / 12;
            max_bytes = cbr_bytes.max(1);
        }
        if max_bytes < 3
            || bitrate < 3 * frame_rate * 8
            || (frame_rate < 50 && (max_bytes * frame_rate < 300 || bitrate < 2400))
        {
            return Ok(self.empty_packet(units, out_bytes, max_bytes, vbr));
        }

        let max_rate = frame_rate * max_bytes * 8;
        let conditions = Conditions {
            bitrate,
            frame_rate,
            vbr,
            complexity: options.complexity as i32,
            loss: options.packet_loss as i32,
        };
        let voice = self.voice_estimate();
        let st = &mut self.st;
        st.stream_channels = match options.coded_channels {
            Some(c) if channels == 2 => c,
            _ if channels == 2 => {
                let threshold =
                    blend(voice, 17000, 19000) + if st.stream_channels == 2 { -1000 } else { 1000 };
                1 + (conditions.equivalent_rate(2, None) > threshold) as usize
            }
            _ => 1,
        };
        let rate = conditions.equivalent_rate(st.stream_channels as i32, None);

        // Mode.
        let loss = options.packet_loss as i32;
        let analyzed = found.valid || silent;
        st.silk_mode.dtx = options.dtx && !analyzed;
        st.mode = if self.application == Application::LowDelay {
            Mode::Celt
        } else if let Some(mode) = self.forced_mode {
            mode
        } else {
            let for_voice = ((1.0 - stereo_width) * 64000.0 + stereo_width * 44000.0) as i32;
            let for_music = ((1.0 - stereo_width) * 10000.0 + stereo_width * 10000.0) as i32;
            let mut threshold = blend(voice, for_music, for_voice);
            if self.application == Application::Voip {
                threshold += 8000;
            }
            match st.prev_mode {
                Some(Mode::Celt) => threshold -= 4000,
                Some(_) => threshold += 4000,
                None => {}
            }
            let per_second = if frame_rate > 50 { 9000 } else { 6000 };
            let fec = match options.fec {
                Fec::Off => false,
                Fec::On => true,
                Fec::KeepMusic => voice > 25,
            };
            if max_bytes < per_second * units as i32 / (400 * 8) {
                Mode::Celt
            } else if (fec && loss > (128 - voice) >> 4)
                || (st.silk_mode.dtx && voice > 100)
                || rate < threshold
            {
                Mode::Silk
            } else {
                Mode::Celt
            }
        };
        if units < 4 || self.lfe {
            st.mode = Mode::Celt;
        }

        // A change of layers is smoothed by a short redundant CELT frame.
        let mut redundancy = false;
        let mut celt_to_silk = false;
        let mut to_celt = false;
        if let Some(prev) = st.prev_mode {
            let (is_celt, was_celt) = (st.mode == Mode::Celt, prev == Mode::Celt);
            if is_celt != was_celt {
                celt_to_silk = was_celt;
                redundancy = was_celt || units >= 4;
                if redundancy && is_celt {
                    // Leave after this packet only.
                    st.mode = prev;
                    to_celt = true;
                }
            }
        }
        let was_celt = st.prev_mode == Some(Mode::Celt);
        st.silk_mode.to_mono = st.stream_channels == 1
            && st.prev_channels == 2
            && !st.silk_mode.to_mono
            && st.mode != Mode::Celt
            && !was_celt;
        if st.silk_mode.to_mono {
            // Fade the stereo image out before leaving it.
            st.stream_channels = 2;
        }
        let rate = conditions.equivalent_rate(st.stream_channels as i32, Some(st.mode));
        let mut prefill = None;
        if st.mode != Mode::Celt && was_celt {
            st.silk = SilkEncoder::new();
            prefill = Some(Prefill::Reset);
        }

        self.choose_bandwidth(rate, voice, max_rate);
        let st = &mut self.st;
        st.fec = options.fec != Fec::Off
            && loss > 0
            && st.mode != Mode::Celt
            && rate::choose_fec(rate, loss, st.fec, &mut st.bandwidth);
        if st.mode == Mode::Celt && st.bandwidth == Bandwidth::Medium {
            st.bandwidth = Bandwidth::Wide;
        }
        if self.lfe {
            st.bandwidth = Bandwidth::Narrow;
        }
        if st.mode != Mode::Celt {
            st.mode = if st.bandwidth > Bandwidth::Wide {
                Mode::Hybrid
            } else {
                Mode::Silk
            };
        }

        let mut job = FrameJob {
            max_bytes,
            bitrate,
            rate,
            vbr,
            lsb_depth,
            found,
            silent,
            redundancy,
            celt_to_silk,
            to_celt,
            prefill,
        };
        let long = units > 24 || (units > 8 && st.mode != Mode::Silk);
        if !long {
            let frame = self.encode_frame(pcm, &job)?;
            let pad = !vbr && !frame.dtx;
            return Ok(EncodedPacket {
                pad_to: pad.then_some(max_bytes as usize),
                frames: vec![frame],
            });
        }

        // Split into several frames.
        let frame_units = match (st.mode, units) {
            (Mode::Silk, 32) => 16,
            (Mode::Silk, 48) => 24,
            _ => 8,
        };
        let count = units / frame_units;
        if let Some(position) = analyzed_from {
            st.analyzer.rewind(position);
        }
        let header = if count == 2 {
            3
        } else {
            2 + (count as i32 - 1) * 2
        };
        let limit = if vbr || options.bitrate == Bitrate::Max {
            out_bytes
        } else {
            out_bytes.min(cbr_bytes as usize)
        };
        let max_sum = count as i32 + limit as i32 - header;
        if !st.silk_mode.to_mono {
            st.prev_channels = st.stream_channels;
        }
        let to_mono = core::mem::replace(&mut st.silk_mode.to_mono, false);
        let mut frames: Vec<Frame> = Vec::with_capacity(count);
        let mut total = 0;
        for (i, pcm) in pcm.chunks_exact(frame_units * unit).enumerate() {
            let last = i == count - 1;
            let st = &mut self.st;
            st.silk_mode.to_mono = false;
            st.more_frames = !last;
            job.to_celt = to_celt && last;
            job.redundancy = redundancy && (job.to_celt || (!to_celt && i == 0));
            job.max_bytes = (3 * bitrate / (3 * 8 * 400 / frame_units as i32))
                .min(max_sum / count as i32)
                .min(max_sum - total)
                .min(MAX_SINGLE as i32);
            if analyzed_from.is_some() {
                job.found = st.analyzer.read(frame_units);
            }
            let frame = self.encode_frame(pcm, &job)?;
            total += if vbr || frame.dtx {
                1 + frame.data.len() as i32
            } else {
                job.max_bytes
            };
            frames.push(frame);
        }
        self.st.silk_mode.to_mono = to_mono;
        let pad = !vbr && !frames.iter().all(|f| f.dtx);
        Ok(EncodedPacket {
            frames,
            pad_to: pad.then_some(limit),
        })
    }

    /// Settles the audio bandwidth of a packet.
    fn choose_bandwidth(&mut self, rate: i32, voice: i32, max_rate: i32) {
        let options = &self.options;
        let st = &mut self.st;
        if st.mode == Mode::Celt || st.first || st.silk_mode.allow_bandwidth_switch {
            let previous = (!st.first).then_some(st.auto_bandwidth);
            st.auto_bandwidth = rate::choose_bandwidth(rate, voice, previous);
            st.bandwidth = st.auto_bandwidth;
            // Hybrid needs SILK to have settled at its full rate.
            if !st.first && st.mode != Mode::Celt && !st.silk_mode.wideband_unfiltered {
                st.bandwidth = st.bandwidth.min(Bandwidth::Wide);
            }
        }
        st.bandwidth = st.bandwidth.min(options.max_bandwidth);
        if let Some(bandwidth) = options.bandwidth {
            st.bandwidth = bandwidth;
        }
        if st.mode != Mode::Celt && max_rate < 15000 {
            st.bandwidth = st.bandwidth.min(Bandwidth::Wide);
        }
        st.bandwidth = st.bandwidth.min(match self.khz {
            8 => Bandwidth::Narrow,
            12 => Bandwidth::Medium,
            16 => Bandwidth::Wide,
            24 => Bandwidth::SuperWide,
            _ => Bandwidth::Full,
        });
        if let (Some(detected), None) = (st.detected_bandwidth, options.bandwidth) {
            // Do not trust the detector too much at higher rates.
            let per_channel = |r: i32| rate <= r * st.stream_channels as i32;
            let min = if per_channel(18000) && st.mode == Mode::Celt {
                Bandwidth::Narrow
            } else if per_channel(24000) && st.mode == Mode::Celt {
                Bandwidth::Medium
            } else if per_channel(30000) {
                Bandwidth::Wide
            } else if per_channel(44000) {
                Bandwidth::SuperWide
            } else {
                Bandwidth::Full
            };
            st.bandwidth = st.bandwidth.min(detected.max(min));
        }
    }

    /// Packet without any audio, for when there is no room for it.
    fn empty_packet(
        &self,
        units: usize,
        out_bytes: usize,
        max_bytes: i32,
        vbr: bool,
    ) -> EncodedPacket {
        let mut mode = self.st.mode;
        let (mut count, mut frame_units) = (1, units);
        if units < 4 {
            mode = Mode::Celt;
        }
        if units == 16 && mode != Mode::Silk {
            (count, frame_units) = (2, 8);
        }
        if units >= 24 {
            if out_bytes == 1 || (mode == Mode::Silk && units != 40) {
                mode = Mode::Silk;
                (count, frame_units) = match units {
                    24 => (1, 24),
                    32 => (2, 16),
                    _ => (2, 24),
                };
            } else {
                (count, frame_units) = (units / 8, 8);
            }
        }
        let bandwidth = match (mode, self.st.bandwidth) {
            (Mode::Silk, b) => b.min(Bandwidth::Wide),
            (Mode::Hybrid, b) => b.max(Bandwidth::SuperWide),
            (Mode::Celt, Bandwidth::Medium) => Bandwidth::Narrow,
            (Mode::Celt, b) => b,
        };
        let frame = Frame {
            toc: packet::toc(mode, bandwidth, frame_units, self.st.stream_channels),
            data: vec![],
            dtx: true,
        };
        EncodedPacket {
            frames: vec![frame; count],
            pad_to: (!vbr).then_some(max_bytes as usize),
        }
    }
}

impl State {
    fn new(khz: usize, channels: usize) -> Self {
        State {
            silk: SilkEncoder::new(),
            silk_mode: SilkControl::default(),
            celt: CeltEncoder::new(channels, 48 / khz),
            analyzer: Analyzer::new(khz, channels),
            stream_channels: channels,
            stereo_width_q14: 1 << 14,
            cutoff_q15: filter::min_cutoff_q15(),
            high_band_gain: 1.0,
            filter_mem: [[0.0; 2]; 2],
            mode: Mode::Hybrid,
            prev_mode: None,
            prev_channels: 0,
            bandwidth: Bandwidth::Full,
            auto_bandwidth: Bandwidth::Narrow,
            fec: false,
            bandwidth_switched: false,
            first: true,
            more_frames: false,
            width: StereoWidth::default(),
            delay: vec![0.0; 10 * khz * channels],
            detected_bandwidth: None,
            voice_ratio: None,
            inactive: 0,
            peak_energy: 0.0,
            final_range: 0,
        }
    }
}

/// A compressed frame.
#[derive(Clone)]
struct Frame {
    toc: u8,
    data: Vec<u8>,
    /// Holds nothing: the decoder is to fill in noise.
    dtx: bool,
}

impl AsRef<[u8]> for Frame {
    fn as_ref(&self) -> &[u8] {
        &self.data
    }
}

/// The frames of a packet, before framing.
pub(crate) struct EncodedPacket {
    frames: Vec<Frame>,
    pad_to: Option<usize>,
}

impl EncodedPacket {
    /// Appends the packet to `out`.
    pub fn write(&self, out: &mut Vec<u8>, self_delimited: bool) {
        self.write_padded(out, self_delimited, self.pad_to);
    }

    /// Likewise, with another padded size.
    pub fn write_padded(&self, out: &mut Vec<u8>, self_delimited: bool, pad_to: Option<usize>) {
        packet::pack(
            out,
            self.frames[0].toc,
            &self.frames,
            self_delimited,
            pad_to,
        );
    }
}
