//! Encoding of surround sound as several Opus streams packed together.

use crate::celt::enc::surround::SurroundAnalysis;
use crate::encoder::{Application, Bitrate, Encoder, EncoderOptions, RateControl};
use crate::multistream::ChannelMapping;
use crate::packet::{Bandwidth, Mode};
use crate::Error;

/// Largest packet of one of the streams.
const MAX_STREAM_BYTES: usize = 6 * 1275 + 12;

/// What the input channels are.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ChannelLayout {
    /// One to eight loudspeakers in Vorbis order: mono; stereo; left, centre,
    /// right; quadraphonic; 5.0; 5.1; 6.1; 7.1. For 5.1 the order is left,
    /// centre, right, rear left, rear right, LFE.
    #[default]
    Surround,
    /// Ambisonics in ACN order with SN3D normalization. The number of
    /// channels is a square of 1 to 15, optionally with two more for a stereo
    /// track that does not turn with the listener.
    Ambisonics,
    /// Up to 255 unrelated channels.
    Discrete,
}

impl ChannelLayout {
    /// Number of this layout in the Ogg Opus header.
    pub fn mapping_family(self) -> u8 {
        match self {
            ChannelLayout::Surround => 1,
            ChannelLayout::Ambisonics => 2,
            ChannelLayout::Discrete => 255,
        }
    }

    fn mapping(self, channels: usize) -> Result<ChannelMapping, Error> {
        let (streams, coupled, table): (_, _, Vec<u8>) = match self {
            ChannelLayout::Surround => {
                let (streams, coupled, table): (_, _, &[u8]) = match channels {
                    1 => (1, 0, &[0]),
                    2 => (1, 1, &[0, 1]),
                    3 => (2, 1, &[0, 2, 1]),
                    4 => (2, 2, &[0, 1, 2, 3]),
                    5 => (3, 2, &[0, 4, 1, 2, 3]),
                    6 => (4, 2, &[0, 4, 1, 2, 3, 5]),
                    7 => (4, 3, &[0, 4, 1, 2, 3, 5, 6]),
                    8 => (5, 3, &[0, 6, 1, 2, 3, 4, 5, 7]),
                    _ => return Err(Error::InvalidChannelLayout),
                };
                (streams, coupled, table.to_vec())
            }
            ChannelLayout::Ambisonics => {
                let mut squares = (1..=15).map(|n| n * n);
                let Some(field) = squares.rfind(|&n| n == channels || n + 2 == channels) else {
                    return Err(Error::InvalidChannelLayout);
                };
                let coupled = (channels > field) as usize;
                let mono = (0..field).map(|i| (i + 2 * coupled) as u8);
                (
                    field + coupled,
                    coupled,
                    mono.chain(0..2 * coupled as u8).collect(),
                )
            }
            ChannelLayout::Discrete => {
                if !(1..=255).contains(&channels) {
                    return Err(Error::InvalidChannelLayout);
                }
                (channels, 0, (0..channels as u8).collect())
            }
        };
        ChannelMapping::new(streams, coupled, &table)
    }
}

/// Encoder for more than two channels.
///
/// Each packet can be decoded with a
/// [`MultistreamDecoder`](crate::MultistreamDecoder) given the
/// [`mapping`](Self::mapping).
#[derive(Clone)]
pub struct MultistreamEncoder {
    encoders: Vec<Encoder>,
    layout: ChannelLayout,
    mapping: ChannelMapping,
    options: EncoderOptions,
    /// Stream that holds the subwoofer.
    lfe: Option<usize>,
    /// Present if channels can mask each other.
    surround: Option<SurroundAnalysis>,
}

impl MultistreamEncoder {
    /// Creates an encoder. `sample_rate` must be 8000, 12000, 16000, 24000 or
    /// 48000 Hz.
    ///
    /// The bitrate in `options` is for all channels together. Bandwidth and
    /// coded channels follow from it for surround sound, whatever the options
    /// say.
    pub fn new(
        sample_rate: u32,
        channels: usize,
        layout: ChannelLayout,
        application: Application,
        options: EncoderOptions,
    ) -> Result<Self, Error> {
        let mapping = layout.mapping(channels)?;
        let surround = layout == ChannelLayout::Surround && channels > 2;
        let lfe = (surround && channels >= 6).then(|| mapping.streams - 1);
        let mut encoders = Vec::with_capacity(mapping.streams);
        for s in 0..mapping.streams {
            let coupled = s < mapping.coupled;
            let mut encoder = Encoder::new(
                sample_rate,
                1 + coupled as usize,
                application,
                options.clone(),
            )?;
            encoder.lfe = lfe == Some(s);
            if (surround && coupled) || layout == ChannelLayout::Ambisonics {
                encoder.forced_mode = Some(Mode::Celt);
            }
            encoders.push(encoder);
        }
        let mut encoder = MultistreamEncoder {
            encoders,
            layout,
            mapping,
            options: options.clone(),
            lfe,
            surround: surround.then(|| SurroundAnalysis::new(channels)),
        };
        encoder.set_options(options);
        Ok(encoder)
    }

    /// Input sample rate in Hz.
    pub fn sample_rate(&self) -> u32 {
        self.encoders[0].sample_rate()
    }

    /// Input channel count.
    pub fn channels(&self) -> usize {
        self.mapping.channels()
    }

    /// How the streams map to channels, as a decoder needs to know.
    pub fn mapping(&self) -> &ChannelMapping {
        &self.mapping
    }

    /// Current settings.
    pub fn options(&self) -> &EncoderOptions {
        &self.options
    }

    /// Changes the settings from the next packet on. Values out of range are
    /// moved to the nearest valid one.
    pub fn set_options(&mut self, options: EncoderOptions) {
        let channels = self.channels() as u32;
        for encoder in &mut self.encoders {
            encoder.set_options(options.clone());
        }
        self.options = options;
        if let Bitrate::Bits(b) = &mut self.options.bitrate {
            *b = (*b).clamp(500 * channels, 300_000 * channels);
        }
    }

    /// Delay of the encoder in samples per channel.
    pub fn lookahead(&self) -> usize {
        self.encoders[0].lookahead()
    }

    /// Forgets the signal so far. Keeps the settings.
    pub fn reset(&mut self) {
        self.encoders.iter_mut().for_each(Encoder::reset);
        if self.surround.is_some() {
            self.surround = Some(SurroundAnalysis::new(self.channels()));
        }
    }

    /// Range coder states after the last packet, combined.
    pub fn final_range(&self) -> u32 {
        self.encoders.iter().fold(0, |r, e| r ^ e.final_range())
    }

    /// Encodes one packet of interleaved samples into `out`, returning its
    /// size. See [`Encoder::encode`] for the valid lengths. A packet never
    /// needs more than [`MAX_PACKET_BYTES`](crate::MAX_PACKET_BYTES) for each
    /// stream.
    pub fn encode(&mut self, pcm: &[f32], out: &mut [u8]) -> Result<usize, Error> {
        self.encode_with(pcm, out, self.options.lsb_depth)
    }

    /// Like [`encode`](Self::encode), for 16-bit samples.
    pub fn encode_i16(&mut self, pcm: &[i16], out: &mut [u8]) -> Result<usize, Error> {
        let pcm: Vec<f32> = pcm.iter().map(|&x| x as f32 / 32768.0).collect();
        self.encode_with(&pcm, out, self.options.lsb_depth.min(16))
    }

    fn encode_with(&mut self, pcm: &[f32], out: &mut [u8], lsb_depth: u8) -> Result<usize, Error> {
        let channels = self.channels();
        let streams = self.encoders.len();
        let khz = self.sample_rate() as usize / 1000;
        let units = pcm.len() / channels / (khz * 5 / 2);
        if units == 0 || pcm.len() != units * (khz * 5 / 2) * channels || units > 48 {
            return Err(Error::InvalidFrameSize);
        }
        // Frames of 100 ms need a longer header.
        let long = units == 40;
        let smallest = streams * 2 - 1 + if long { streams } else { 0 };
        let mut max = out.len();
        if max < smallest {
            return Err(Error::OutputTooSmall);
        }
        let masks = self.surround.as_mut().map(|s| s.analyze(pcm, 48 / khz));
        let frame_rate = 400 / units as i32;
        let (total, rates) = self.share_bitrate(units as i32);
        let vbr = self.options.rate_control != RateControl::Constant;
        if !vbr {
            let size = |rate: i32| (3 * rate as i64 / (3 * 8 * 400 / units as i64)) as usize;
            max = match self.options.bitrate {
                Bitrate::Auto => max.min(size(rates.iter().sum())),
                Bitrate::Bits(b) => max.min(size(b as i32).max(smallest)),
                Bitrate::Max => max,
            };
        }

        let mut data = Vec::with_capacity(max.min(4096));
        for (s, encoder) in self.encoders.iter_mut().enumerate() {
            let last = s == streams - 1;
            let coupled = self.mapping.coupled;
            let source = |i: usize| self.mapping.table.iter().position(|&t| t as usize == i);
            let (left, right) = if s < coupled {
                (source(2 * s), source(2 * s + 1))
            } else {
                (source(s + coupled), None)
            };
            let left = left.ok_or(Error::InvalidChannelLayout)?;
            let input: Vec<f32> = match right {
                Some(right) => pcm
                    .chunks_exact(channels)
                    .flat_map(|x| [x[left], x[right]])
                    .collect(),
                None => pcm.iter().skip(left).step_by(channels).copied().collect(),
            };
            if let Some(masks) = &masks {
                encoder.energy_mask = Some([masks[left], masks[right.unwrap_or(left)]]);
            }

            // Leave the streams that follow at least their smallest packet.
            let after = streams - 1 - s;
            let mut size = max - data.len();
            size -= (2 * after).saturating_sub(1) + if long { after } else { 0 };
            size = size.min(MAX_STREAM_BYTES);
            if !last {
                size -= if size > 253 { 2 } else { 1 };
            }
            let mut options = self.options.clone();
            options.bitrate = Bitrate::Bits(if !vbr && last {
                size as u32 * (8 * 400 / units as u32)
            } else {
                rates[s] as u32
            });
            if self.surround.is_some() {
                let mut rate = total;
                if frame_rate > 50 {
                    rate -= 60 * (frame_rate - 50) * channels as i32;
                }
                let above = |r: i32| rate > r * channels as i32;
                options.bandwidth = Some(if above(10000) {
                    Bandwidth::Full
                } else if above(7000) {
                    Bandwidth::SuperWide
                } else if above(5000) {
                    Bandwidth::Wide
                } else {
                    Bandwidth::Narrow
                });
                if s < coupled {
                    options.coded_channels = Some(2);
                }
            }
            encoder.set_options(options);
            let packet = encoder.encode_packet(&input, size, lsb_depth)?;
            let pad_to = (!vbr && last).then(|| max - data.len());
            packet.write_padded(&mut data, !last, pad_to);
        }
        out[..data.len()].copy_from_slice(&data);
        Ok(data.len())
    }

    /// Splits the bitrate between the streams. Returns the whole, too.
    fn share_bitrate(&self, units: i32) -> (i32, Vec<i32>) {
        let hz = self.sample_rate() as i32;
        let streams = self.mapping.streams as i32;
        let coupled = self.mapping.coupled as i32;
        let frame_rate = 400 / units;
        if self.layout == ChannelLayout::Ambisonics {
            let total = match self.options.bitrate {
                Bitrate::Auto => (streams + coupled) * (hz + 60 * 400 / units) + streams * 15000,
                Bitrate::Max => (streams + coupled) * 320_000,
                Bitrate::Bits(b) => b as i32,
            };
            return (total, vec![(total / streams).max(500); streams as usize]);
        }
        let lfe = self.lfe.is_some() as i32;
        let mono = streams - coupled - lfe;
        let normal = 2 * coupled + mono;
        let per_channel = 40 * frame_rate.max(50);
        let total = match self.options.bitrate {
            Bitrate::Auto => normal * (per_channel + hz + 10000) + 8000 * lfe,
            Bitrate::Max => normal * 300_000 + 128_000 * lfe,
            Bitrate::Bits(b) => b as i32,
        };
        let lfe_base = (total / 20).min(3000) + 15 * frame_rate.max(50);
        let per_stream =
            ((total - per_channel * normal - lfe_base * lfe) / normal / 2).clamp(0, 20000);
        // The rest goes by weight, in 1/256.
        const COUPLED: i32 = 512;
        const LFE: i32 = 32;
        let weights = (mono << 8) + COUPLED * coupled + LFE * lfe;
        let rest = total - lfe_base * lfe - per_stream * (coupled + mono) - per_channel * normal;
        let rest = (256 * rest as i64 / weights as i64) as i32;
        let rates = (0..streams).map(|s| {
            let rate = if s < coupled {
                2 * per_channel + (per_stream + ((rest * COUPLED) >> 8)).max(0)
            } else if self.lfe == Some(s as usize) {
                (lfe_base + ((rest * LFE) >> 8)).max(0)
            } else {
                per_channel + (per_stream + rest).max(0)
            };
            rate.max(500)
        });
        (total, rates.collect())
    }
}
