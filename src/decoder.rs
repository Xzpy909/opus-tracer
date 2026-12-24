//! Decoder for a single Opus stream: mode switching and mixing of the SILK
//! and CELT layers (section 4.5 of RFC 6716).

use crate::celt::{self, CeltDecoder, Layout};
use crate::clip::SoftClip;
use crate::packet::{Bandwidth, Mode, Packet};
use crate::range::RangeDecoder;
use crate::silk::{Loss, SilkDecoder, SilkParams};
use crate::Error;

/// First CELT band of a hybrid frame.
const HYBRID_START: usize = 17;
/// 120 ms of stereo at 48 kHz.
const MAX_PACKET: usize = 2 * 5760;
/// 5 ms of stereo at 48 kHz, the length of a mode transition.
const TRANSITION: usize = 2 * 240;

/// Settings of the current packet.
#[derive(Clone, Copy)]
struct Config {
    mode: Mode,
    bandwidth: Bandwidth,
    /// Samples per channel in a frame.
    frame_size: usize,
}

/// Decoder for a mono or stereo Opus stream.
///
/// Any stream can be decoded to either channel count and at any of the
/// supported rates, whatever the encoder's input was. Output is interleaved.
///
/// ```no_run
/// # fn packets() -> Vec<Vec<u8>> { vec![] }
/// let mut decoder = opus_tracer::Decoder::new(48000, 2)?;
/// let mut pcm = [0f32; 2 * opus_tracer::MAX_SAMPLES_PER_PACKET];
/// for packet in packets() {
///     let samples = decoder.decode(&packet, &mut pcm)?;
///     let audio = &pcm[..2 * samples];
/// }
/// # Ok::<(), opus_tracer::Error>(())
/// ```
#[derive(Clone)]
pub struct Decoder {
    sample_rate: usize,
    channels: usize,
    gain: f32,
    silk: SilkDecoder,
    silk_channels: usize,
    silk_khz: usize,
    celt: CeltDecoder,
    celt_end: usize,
    config: Config,
    stream_channels: usize,
    prev_mode: Option<Mode>,
    /// The last frame ended with a CELT frame easing the switch from SILK.
    prev_redundancy: bool,
    final_range: u32,
    clip: SoftClip,
}

impl Decoder {
    /// Creates a decoder with 1 or 2 output `channels`. `sample_rate` must be
    /// 8000, 12000, 16000, 24000 or 48000 Hz.
    pub fn new(sample_rate: u32, channels: usize) -> Result<Self, Error> {
        if !matches!(sample_rate, 8000 | 12000 | 16000 | 24000 | 48000) {
            return Err(Error::UnsupportedSampleRate(sample_rate));
        }
        if !matches!(channels, 1 | 2) {
            return Err(Error::InvalidChannelLayout);
        }
        let rate = sample_rate as usize;
        Ok(Decoder {
            sample_rate: rate,
            channels,
            gain: 1.0,
            silk: SilkDecoder::new(rate / 1000, channels),
            silk_channels: 1,
            silk_khz: 16,
            celt: CeltDecoder::new(channels, 48000 / rate),
            celt_end: celt::NB_BANDS,
            config: Config {
                mode: Mode::Celt,
                bandwidth: Bandwidth::Full,
                frame_size: rate / 400,
            },
            stream_channels: channels,
            prev_mode: None,
            prev_redundancy: false,
            final_range: 0,
            clip: SoftClip::default(),
        })
    }

    /// Output sample rate in Hz.
    pub fn sample_rate(&self) -> u32 {
        self.sample_rate as u32
    }

    /// Output channel count.
    pub fn channels(&self) -> usize {
        self.channels
    }

    /// Scales the output by `gain_q8 / 256` dB, as in the Ogg Opus header.
    pub fn set_gain(&mut self, gain_q8: i16) {
        self.gain = gain_factor(gain_q8);
    }

    /// Forgets the signal history, as needed after a seek. Keeps the gain.
    pub fn reset(&mut self) {
        let gain = self.gain;
        *self = Decoder::new(self.sample_rate as u32, self.channels).expect("valid settings");
        self.gain = gain;
    }

    /// Range coder state after the last frame. An encoder in the same state
    /// reports the same value, so this is a cheap conformance check.
    pub fn final_range(&self) -> u32 {
        self.final_range
    }

    /// Decodes a packet into interleaved `out`, returning the number of
    /// samples per channel. Samples may exceed ±1.0 slightly.
    ///
    /// [`MAX_SAMPLES_PER_PACKET`](crate::MAX_SAMPLES_PER_PACKET) samples per
    /// channel are always enough; [`Packet::samples`] tells the exact need.
    pub fn decode(&mut self, packet: &[u8], out: &mut [f32]) -> Result<usize, Error> {
        self.decode_packet(&Packet::parse(packet)?, out)
    }

    /// Like [`decode`](Self::decode), but converts to 16 bits. Peaks beyond
    /// full scale are smoothed instead of being cut off.
    pub fn decode_i16(&mut self, packet: &[u8], out: &mut [i16]) -> Result<usize, Error> {
        let packet = Packet::parse(packet)?;
        let mut pcm = [0f32; MAX_PACKET];
        let len = packet.samples(self.sample_rate as u32) * self.channels;
        if len > out.len() {
            return Err(Error::InvalidOutputLength);
        }
        let n = self.decode_packet(&packet, &mut pcm[..len])?;
        self.to_i16(&mut pcm[..len], out);
        Ok(n)
    }

    /// Replaces lost audio with an extrapolation of what came before. Fills
    /// all of `out`, which must be a multiple of 2.5 ms long.
    pub fn conceal(&mut self, out: &mut [f32]) -> Result<(), Error> {
        let mut left = self.concealed_len(out.len())?;
        let mut out = out;
        while left > 0 {
            let n = self.decode_frame(None, out, left, false);
            out = &mut out[n * self.channels..];
            left -= n;
        }
        Ok(())
    }

    /// Like [`conceal`](Self::conceal), with 16-bit output.
    pub fn conceal_i16(&mut self, out: &mut [i16]) -> Result<(), Error> {
        self.concealed_len(out.len())?;
        for out in out.chunks_mut(self.sample_rate / 50 * self.channels) {
            let mut pcm = [0f32; 2 * celt::MAX_FRAME];
            let pcm = &mut pcm[..out.len()];
            self.conceal(pcm)?;
            self.to_i16(pcm, out);
        }
        Ok(())
    }

    /// Recovers a lost packet from the one that follows it, `next`, which may
    /// carry a low-bitrate copy. Audio without a copy is concealed.
    ///
    /// Fills all of `out`, whose length must match the duration of the lost
    /// packet. Decode `next` normally afterwards.
    pub fn decode_fec(&mut self, next: &[u8], out: &mut [f32]) -> Result<(), Error> {
        self.decode_fec_packet(&Packet::parse(next)?, out)
    }

    pub(crate) fn decode_fec_packet(&mut self, next: &Packet, out: &mut [f32]) -> Result<(), Error> {
        let total = self.concealed_len(out.len())?;
        let frame_size = next.frame_units() * self.sample_rate / 400;
        if total < frame_size || next.mode() == Mode::Celt || self.config.mode == Mode::Celt {
            return self.conceal(out);
        }
        // Only the end of the gap is covered by the redundant copy.
        let (head, tail) = out.split_at_mut((total - frame_size) * self.channels);
        self.conceal(head)?;
        self.configure(next);
        let frame = next.frames().next().unwrap_or(&[]);
        let mut done = 0;
        while done < frame_size {
            let frame = if done == 0 { frame } else { &[] };
            let out = &mut tail[done * self.channels..];
            done += self.decode_frame(Some(frame), out, frame_size - done, true);
        }
        Ok(())
    }

    fn concealed_len(&self, len: usize) -> Result<usize, Error> {
        let n = len / self.channels;
        if n * self.channels != len || n % (self.sample_rate / 400) != 0 {
            return Err(Error::InvalidOutputLength);
        }
        Ok(n)
    }

    fn to_i16(&mut self, pcm: &mut [f32], out: &mut [i16]) {
        self.clip.apply(pcm, self.channels);
        for (o, &v) in out.iter_mut().zip(&*pcm) {
            *o = (v * 32768.0).round_ties_even() as i16;
        }
    }

    fn configure(&mut self, packet: &Packet) {
        self.config = Config {
            mode: packet.mode(),
            bandwidth: packet.bandwidth(),
            frame_size: packet.frame_units() * self.sample_rate / 400,
        };
        self.stream_channels = packet.channels();
    }

    pub(crate) fn decode_packet(
        &mut self,
        packet: &Packet,
        out: &mut [f32],
    ) -> Result<usize, Error> {
        let total = packet.samples(self.sample_rate as u32);
        if out.len() < total * self.channels {
            return Err(Error::InvalidOutputLength);
        }
        self.configure(packet);
        let size = self.config.frame_size;
        for (frame, out) in packet.frames().zip(out.chunks_mut(size * self.channels)) {
            self.decode_frame(Some(frame), out, size, false);
        }
        Ok(total)
    }

    /// Decodes one frame, or conceals up to `max` samples if it is missing.
    /// Returns the number of samples written per channel.
    fn decode_frame(
        &mut self,
        data: Option<&[u8]>,
        out: &mut [f32],
        max: usize,
        fec: bool,
    ) -> usize {
        // A frame of one byte or less asks for concealment (DTX).
        match data.filter(|d| d.len() > 1) {
            Some(data) => {
                self.decode_coded_frame(data, out, fec);
                self.config.frame_size
            }
            None => {
                let max = if data.is_some() {
                    max.min(self.config.frame_size)
                } else {
                    max
                };
                self.conceal_frame(out, max)
            }
        }
    }

    fn conceal_frame(&mut self, out: &mut [f32], max: usize) -> usize {
        let ch = self.channels;
        let f20 = self.sample_rate / 50;
        self.final_range = 0;
        let mode = if self.prev_redundancy {
            Mode::Celt
        } else if let Some(mode) = self.prev_mode {
            mode
        } else {
            out[..max * ch].fill(0.0);
            return max;
        };
        if max > f20 {
            let mut done = 0;
            while done < max {
                done += self.conceal_frame(&mut out[done * ch..], (max - done).min(f20));
            }
            return max;
        }
        // Round down to a frame size that the mode supports.
        let n = if max >= f20 {
            f20
        } else if max > f20 / 2 {
            f20 / 2
        } else if mode != Mode::Silk && max > f20 / 4 && max < f20 / 2 {
            f20 / 4
        } else {
            max
        };
        let out = &mut out[..n * ch];

        let mut rd = RangeDecoder::new(&[]);
        out.fill(0.0);
        if mode != Mode::Silk {
            let start = if mode == Mode::Celt { 0 } else { HYBRID_START };
            self.celt_frame(None, start, out);
        }
        if mode != Mode::Celt {
            self.add_silk(&mut rd, Loss::Lost, out);
        }
        self.apply_gain(out);
        self.prev_mode = Some(mode);
        self.prev_redundancy = false;
        n
    }

    fn decode_coded_frame(&mut self, data: &[u8], out: &mut [f32], fec: bool) {
        let Config {
            mode,
            bandwidth,
            frame_size,
        } = self.config;
        let ch = self.channels;
        let f5 = self.sample_rate / 200;
        let f2_5 = f5 / 2;
        let out = &mut out[..frame_size * ch];
        let mut rd = RangeDecoder::new(data);
        let prev_celt = self.prev_mode == Some(Mode::Celt);

        // Without redundancy, a mode switch is smoothed by concealing 5 ms
        // with the old mode and fading over.
        let mut transition = match self.prev_mode {
            None => false,
            Some(_) if mode == Mode::Celt => !prev_celt && !self.prev_redundancy,
            Some(_) => prev_celt,
        };
        let mut old_audio = [0f32; TRANSITION];
        let old_audio = &mut old_audio[..f5.min(frame_size) * ch];
        if transition && mode == Mode::Celt {
            self.conceal_frame(old_audio, f5.min(frame_size));
        }

        let mut silk_pcm = [0i16; 2 * 2880];
        let silk_pcm = &mut silk_pcm[..frame_size * ch];
        if mode != Mode::Celt {
            if prev_celt {
                self.silk = SilkDecoder::new(self.sample_rate / 1000, ch);
            }
            self.silk_channels = self.stream_channels;
            self.silk_khz = match bandwidth {
                Bandwidth::Narrow => 8,
                Bandwidth::Medium => 12,
                _ => 16,
            };
            let loss = if fec { Loss::Fec } else { Loss::None };
            self.silk_frame(&mut rd, loss, silk_pcm);
        }

        // Look for an extra CELT frame that eases a mode switch.
        let mut len = data.len();
        let mut redundant: Option<(&[u8], bool)> = None;
        let hybrid = mode == Mode::Hybrid;
        if !fec
            && mode != Mode::Celt
            && rd.tell() + 17 + if hybrid { 20 } else { 0 } <= 8 * len as i32
            && (!hybrid || rd.bit_logp(12))
        {
            let celt_to_silk = rd.bit_logp(1);
            let bytes = if hybrid {
                rd.uint(256) as usize + 2
            } else {
                len - ((rd.tell() + 7) >> 3) as usize
            };
            if bytes * 8 + rd.tell() as usize <= len * 8 {
                len -= bytes;
                rd.shrink(bytes);
                redundant = Some((&data[len..], celt_to_silk));
            } else {
                len = 0;
                rd.shrink(rd.storage());
            }
        }
        if redundant.is_some() {
            transition = false;
        }
        if transition && mode != Mode::Celt {
            self.conceal_frame(old_audio, f5.min(frame_size));
        }

        self.celt_end = match bandwidth {
            Bandwidth::Narrow => 13,
            Bandwidth::Medium | Bandwidth::Wide => 17,
            Bandwidth::SuperWide => 19,
            Bandwidth::Full => 21,
        };
        let mut extra = [0f32; TRANSITION];
        let extra = &mut extra[..f5 * ch];
        let mut extra_range = 0;
        if let Some((data, true)) = redundant {
            self.celt_frame(Some(&mut RangeDecoder::new(data)), 0, extra);
            extra_range = self.celt.final_range();
        }

        out.fill(0.0);
        if mode != Mode::Silk {
            if self.prev_mode.is_some_and(|m| m != mode) && !self.prev_redundancy {
                self.reset_celt();
            }
            let start = if hybrid { HYBRID_START } else { 0 };
            self.celt_frame(if fec { None } else { Some(&mut rd) }, start, out);
        } else if self.prev_mode == Some(Mode::Hybrid)
            && !(matches!(redundant, Some((_, true))) && self.prev_redundancy)
        {
            // Let the high band ring out through a silent frame.
            let mut rd = RangeDecoder::new(&[0xff, 0xff]);
            self.celt_frame(Some(&mut rd), 0, &mut out[..f2_5 * ch]);
        }
        if mode != Mode::Celt {
            for (o, &s) in out.iter_mut().zip(&*silk_pcm) {
                *o += s as f32 / 32768.0;
            }
        }

        match redundant {
            Some((data, false)) => {
                self.reset_celt();
                self.celt_frame(Some(&mut RangeDecoder::new(data)), 0, extra);
                extra_range = self.celt.final_range();
                let tail = &mut out[(frame_size - f2_5) * ch..];
                self.fade(None, &extra[f2_5 * ch..], tail);
            }
            Some((_, true)) if self.prev_mode != Some(Mode::Silk) || self.prev_redundancy => {
                let (head, rest) = out.split_at_mut(f2_5 * ch);
                head.copy_from_slice(&extra[..f2_5 * ch]);
                self.fade(Some(&extra[f2_5 * ch..]), &[], &mut rest[..f2_5 * ch]);
            }
            _ => {}
        }
        if transition {
            if frame_size >= f5 {
                let (head, rest) = out.split_at_mut(f2_5 * ch);
                head.copy_from_slice(&old_audio[..f2_5 * ch]);
                self.fade(Some(&old_audio[f2_5 * ch..]), &[], &mut rest[..f2_5 * ch]);
            } else {
                self.fade(Some(old_audio), &[], out);
            }
        }

        self.apply_gain(out);
        self.final_range = if len <= 1 {
            0
        } else {
            rd.range() ^ extra_range
        };
        self.prev_mode = Some(mode);
        self.prev_redundancy = matches!(redundant, Some((_, false)));
    }

    fn reset_celt(&mut self) {
        self.celt = CeltDecoder::new(self.channels, 48000 / self.sample_rate);
    }

    /// Runs CELT over all of `out`, concealing if there is no data.
    fn celt_frame(&mut self, rd: Option<&mut RangeDecoder>, start: usize, out: &mut [f32]) {
        let units = out.len() / self.channels / (self.sample_rate / 400);
        let lm = units.trailing_zeros() as usize;
        let layout = Layout {
            start,
            end: self.celt_end,
            channels: self.stream_channels,
        };
        match rd {
            Some(rd) => self.celt.decode(rd, lm, layout, out),
            None => self.celt.conceal(lm, layout, out),
        }
    }

    fn silk_frame(&mut self, rd: &mut RangeDecoder, loss: Loss, out: &mut [i16]) {
        let samples = out.len() / self.channels;
        let params = SilkParams {
            channels: self.silk_channels,
            fs_khz: self.silk_khz,
            frame_ms: (samples * 1000 / self.sample_rate).max(10),
        };
        let mut done = 0;
        while done < out.len() {
            let n = self.silk.decode(rd, &params, loss, done == 0, &mut out[done..]);
            done += n * self.channels;
        }
    }

    /// Adds concealed SILK audio to `out`, which may be shorter than the
    /// 10 ms that SILK produces at least.
    fn add_silk(&mut self, rd: &mut RangeDecoder, loss: Loss, out: &mut [f32]) {
        let mut pcm = [0i16; 2 * celt::MAX_FRAME];
        let len = out.len().max(self.sample_rate / 100 * self.channels);
        self.silk_frame(rd, loss, &mut pcm[..len]);
        for (o, &s) in out.iter_mut().zip(&pcm) {
            *o += s as f32 / 32768.0;
        }
    }

    /// Crossfades over `mix` with the CELT window. Whichever of `from` and
    /// `to` is not given is taken from `mix` itself.
    fn fade(&self, from: Option<&[f32]>, to: &[f32], mix: &mut [f32]) {
        let step = 48000 / self.sample_rate;
        let window = celt::window().iter().step_by(step);
        for (i, (frame, w)) in mix.chunks_exact_mut(self.channels).zip(window).enumerate() {
            let w = w * w;
            for (c, m) in frame.iter_mut().enumerate() {
                let at = i * self.channels + c;
                *m = match from {
                    Some(from) => w * *m + (1.0 - w) * from[at],
                    None => w * to[at] + (1.0 - w) * *m,
                };
            }
        }
    }

    fn apply_gain(&self, out: &mut [f32]) {
        if self.gain != 1.0 {
            out.iter_mut().for_each(|v| *v *= self.gain);
        }
    }
}

/// Linear factor for a gain in 1/256 dB.
pub(crate) fn gain_factor(gain_q8: i16) -> f32 {
    10f32.powf(gain_q8 as f32 / (20.0 * 256.0))
}
