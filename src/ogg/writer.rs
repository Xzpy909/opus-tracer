//! Writing of Ogg Opus files.

use super::page::PageWriter;
use super::{OpusHead, OpusTags};
use crate::encoder::{Application, EncoderOptions};
use crate::multistream_encoder::{ChannelLayout, MultistreamEncoder};
use crate::{Error, MAX_PACKET_BYTES};
use std::collections::hash_map::RandomState;
use std::hash::{BuildHasher, Hasher};
use std::io::Write;

/// Packets on a page: one second, as RFC 7845 asks for at most.
const PAGE_PACKETS: usize = 50;
/// Page size that is worth its header and still quick to find by seeking.
const PAGE_BYTES: usize = 32768;

/// Encodes audio into an `.opus` file.
///
/// Takes one or two channels, or up to eight in the order of
/// [`ChannelLayout::Surround`]. Any amount of audio can be passed at a time.
///
/// ```no_run
/// use opus_tracer::{Application, EncoderOptions, OggOpusWriter, OpusTags};
///
/// let mut tags = OpusTags::default();
/// tags.add("TITLE", "Whiplash");
/// let file = std::fs::File::create("song.opus")?;
/// let mut writer = OggOpusWriter::new(
///     file,
///     48000,
///     2,
///     Application::Audio,
///     EncoderOptions::default(),
///     &tags,
/// )?;
/// let audio = vec![0f32; 2 * 48000];
/// writer.write(&audio)?;
/// writer.finish()?;
/// # Ok::<(), opus_tracer::Error>(())
/// ```
pub struct OggOpusWriter<W: Write> {
    pages: PageWriter<W>,
    encoder: MultistreamEncoder,
    /// Values in a frame of 20 ms.
    frame: usize,
    /// Input short of a frame.
    input: Vec<f32>,
    packet: Vec<u8>,
    /// The last packet and its end position, held back because the final one
    /// is special.
    held: Option<(Vec<u8>, u64)>,
    packets_on_page: usize,
    pre_skip: u64,
    /// Samples passed in and encoded for each channel, at 48 kHz.
    received: u64,
    encoded: u64,
}

impl<W: Write> OggOpusWriter<W> {
    /// Starts a file. `sample_rate` must be 8000, 12000, 16000, 24000 or
    /// 48000 Hz. If `tags` names no vendor, this library is put there.
    pub fn new(
        out: W,
        sample_rate: u32,
        channels: usize,
        application: Application,
        options: EncoderOptions,
        tags: &OpusTags,
    ) -> Result<Self, Error> {
        let layout = ChannelLayout::Surround;
        let encoder = MultistreamEncoder::new(sample_rate, channels, layout, application, options)?;
        let khz = sample_rate as usize / 1000;
        let pre_skip = encoder.lookahead() * 48 / khz;
        let head = OpusHead {
            pre_skip: pre_skip as u16,
            input_sample_rate: sample_rate,
            output_gain: 0,
            mapping_family: if channels > 2 {
                layout.mapping_family()
            } else {
                0
            },
            mapping: encoder.mapping().clone(),
        };
        let mut tags = tags.clone();
        if tags.vendor.is_empty() {
            tags.vendor = concat!("opus-tracer ", env!("CARGO_PKG_VERSION")).into();
        }
        // The two headers get pages of their own.
        let mut pages = PageWriter::new(out, RandomState::new().build_hasher().finish() as u32);
        pages.push(&head.to_bytes(), 0)?;
        pages.flush(false)?;
        pages.push(&tags.to_bytes(), 0)?;
        pages.flush(false)?;
        Ok(OggOpusWriter {
            pages,
            frame: 20 * khz * channels,
            input: Vec::new(),
            packet: vec![0; MAX_PACKET_BYTES * encoder.mapping().streams()],
            held: None,
            packets_on_page: 0,
            pre_skip: pre_skip as u64,
            received: 0,
            encoded: 0,
            encoder,
        })
    }

    /// Current settings.
    pub fn options(&self) -> &EncoderOptions {
        self.encoder.options()
    }

    /// Changes the settings for audio from the next frame of 20 ms on.
    pub fn set_options(&mut self, options: EncoderOptions) {
        self.encoder.set_options(options);
    }

    /// Adds interleaved samples. The length must be a multiple of the channel
    /// count.
    pub fn write(&mut self, samples: &[f32]) -> Result<(), Error> {
        let channels = self.encoder.channels();
        if !samples.len().is_multiple_of(channels) {
            return Err(Error::InvalidFrameSize);
        }
        let step = 48000 / self.encoder.sample_rate() as usize;
        self.received += (samples.len() / channels * step) as u64;
        let mut rest = samples;
        if !self.input.is_empty() {
            let missing = (self.frame - self.input.len()).min(rest.len());
            let (now, later) = rest.split_at(missing);
            self.input.extend_from_slice(now);
            rest = later;
            if self.input.len() < self.frame {
                return Ok(());
            }
            let input = std::mem::take(&mut self.input);
            self.encode(&input)?;
        }
        let frames = rest.chunks_exact(self.frame);
        let tail = frames.remainder();
        for frame in frames {
            self.encode(frame)?;
        }
        self.input.extend_from_slice(tail);
        Ok(())
    }

    fn encode(&mut self, frame: &[f32]) -> Result<(), Error> {
        let len = self.encoder.encode(frame, &mut self.packet)?;
        self.encoded += 960;
        let packet = self.packet[..len].to_vec();
        if let Some((packet, end)) = self.held.replace((packet, self.encoded)) {
            self.pages.push(&packet, end)?;
            self.packets_on_page += 1;
            if self.packets_on_page == PAGE_PACKETS || self.pages.pending().1 >= PAGE_BYTES {
                self.pages.flush(false)?;
                self.packets_on_page = 0;
            }
        }
        Ok(())
    }

    /// Encodes what is left and completes the file. Without this call, up to
    /// a second of audio is missing from the end.
    pub fn finish(mut self) -> Result<W, Error> {
        // The decoder drops everything past `end`.
        let end = self.pre_skip + self.received;
        while self.encoded < end || self.held.is_none() {
            let mut input = std::mem::take(&mut self.input);
            input.resize(self.frame, 0.0);
            self.encode(&input)?;
        }
        if let Some((packet, _)) = self.held.take() {
            self.pages.push(&packet, end)?;
        }
        self.pages.flush(true)?;
        self.pages.into_inner()
    }
}
