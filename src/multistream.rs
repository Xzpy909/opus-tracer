//! Several Opus streams packed together, for surround sound.

use crate::packet::Packet;
use crate::{Decoder, Error, MAX_SAMPLES_PER_PACKET};

/// Mapping entry for an output channel that stays silent.
const SILENT: u8 = 255;

/// Which decoded channel feeds each output channel, as described in section
/// 5.1.1 of RFC 7845.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChannelMapping {
    pub(crate) streams: usize,
    pub(crate) coupled: usize,
    pub(crate) table: Vec<u8>,
}

impl ChannelMapping {
    /// Describes `streams` streams, of which the first `coupled` are stereo.
    ///
    /// `table` has one entry per output channel. Entries below `2 * coupled`
    /// name the left (even) or right (odd) channel of a stereo stream, higher
    /// ones a mono stream, and 255 means silence.
    pub fn new(streams: usize, coupled: usize, table: &[u8]) -> Result<Self, Error> {
        let decoded = streams + coupled;
        let valid = |&i: &u8| i == SILENT || (i as usize) < decoded;
        if streams == 0
            || coupled > streams
            || decoded > 255
            || table.is_empty()
            || table.len() > 255
            || !table.iter().all(valid)
        {
            return Err(Error::InvalidChannelLayout);
        }
        Ok(ChannelMapping {
            streams,
            coupled,
            table: table.to_vec(),
        })
    }

    /// Mapping of a plain mono or stereo stream.
    pub(crate) fn simple(channels: usize) -> Self {
        ChannelMapping {
            streams: 1,
            coupled: channels - 1,
            table: (0..channels as u8).collect(),
        }
    }

    /// Number of streams in each packet.
    pub fn streams(&self) -> usize {
        self.streams
    }

    /// Number of output channels.
    pub fn channels(&self) -> usize {
        self.table.len()
    }
}

/// Decoder for packets that hold several streams.
#[derive(Clone)]
pub struct MultistreamDecoder {
    decoders: Vec<Decoder>,
    mapping: ChannelMapping,
    scratch: Vec<f32>,
}

impl MultistreamDecoder {
    /// Creates a decoder. `sample_rate` must be 8000, 12000, 16000, 24000 or
    /// 48000 Hz.
    pub fn new(sample_rate: u32, mapping: ChannelMapping) -> Result<Self, Error> {
        let decoders = (0..mapping.streams)
            .map(|s| Decoder::new(sample_rate, 1 + (s < mapping.coupled) as usize))
            .collect::<Result<_, _>>()?;
        Ok(MultistreamDecoder {
            decoders,
            mapping,
            scratch: vec![0.0; 2 * MAX_SAMPLES_PER_PACKET],
        })
    }

    /// Number of output channels.
    pub fn channels(&self) -> usize {
        self.mapping.channels()
    }

    /// Scales the output by `gain_q8 / 256` dB, as in the Ogg Opus header.
    pub fn set_gain(&mut self, gain_q8: i16) {
        self.decoders.iter_mut().for_each(|d| d.set_gain(gain_q8));
    }

    /// Forgets the signal history, as needed after a seek. Keeps the gain.
    pub fn reset(&mut self) {
        self.decoders.iter_mut().for_each(Decoder::reset);
    }

    /// Decodes a packet into interleaved `out`, returning the number of
    /// samples per channel.
    pub fn decode(&mut self, packet: &[u8], out: &mut [f32]) -> Result<usize, Error> {
        // Check everything first, so that a bad packet changes no state.
        let rate = self.decoders[0].sample_rate();
        let mut rest = packet;
        let mut samples = None;
        for s in 0..self.decoders.len() {
            let packet = self.next_stream(s, &mut rest)?;
            let n = packet.samples(rate);
            if *samples.get_or_insert(n) != n {
                return Err(Error::InvalidPacket);
            }
        }
        let samples = samples.unwrap_or(0);
        if out.len() < samples * self.channels() {
            return Err(Error::InvalidOutputLength);
        }

        let mut rest = packet;
        for s in 0..self.decoders.len() {
            let packet = self.next_stream(s, &mut rest)?;
            self.decoders[s].decode_packet(&packet, &mut self.scratch)?;
            self.route(s, samples, out);
        }
        self.silence(samples, out);
        Ok(samples)
    }

    /// Replaces lost audio with an extrapolation of what came before. Fills
    /// all of `out`, which must be a multiple of 2.5 ms long and at most
    /// 120 ms.
    pub fn conceal(&mut self, out: &mut [f32]) -> Result<(), Error> {
        let samples = out.len() / self.channels();
        if samples * self.channels() != out.len() || samples > MAX_SAMPLES_PER_PACKET {
            return Err(Error::InvalidOutputLength);
        }
        for s in 0..self.decoders.len() {
            let len = samples * self.decoders[s].channels();
            self.decoders[s].conceal(&mut self.scratch[..len])?;
            self.route(s, samples, out);
        }
        self.silence(samples, out);
        Ok(())
    }

    /// All streams but the last are self-delimited.
    fn next_stream<'a>(&self, s: usize, rest: &mut &'a [u8]) -> Result<Packet<'a>, Error> {
        if s + 1 == self.decoders.len() {
            return Packet::parse(rest);
        }
        let (packet, tail) = Packet::parse_self_delimited(rest)?;
        *rest = tail;
        Ok(packet)
    }

    /// Copies the decoded stream `s` to the outputs that use it.
    fn route(&self, s: usize, samples: usize, out: &mut [f32]) {
        let coupled = self.mapping.coupled;
        for (c, &index) in self.mapping.table.iter().enumerate() {
            let index = index as usize;
            let (stream, channel) = if index < 2 * coupled {
                (index / 2, index % 2)
            } else {
                (index - coupled, 0)
            };
            if index == SILENT as usize || stream != s {
                continue;
            }
            let width = self.decoders[s].channels();
            let from = self.scratch[channel..].iter().step_by(width);
            let to = out[c..].iter_mut().step_by(self.channels());
            to.zip(from).take(samples).for_each(|(o, &v)| *o = v);
        }
    }

    fn silence(&self, samples: usize, out: &mut [f32]) {
        let channels = self.channels();
        for (c, _) in self
            .mapping
            .table
            .iter()
            .enumerate()
            .filter(|(_, &i)| i == SILENT)
        {
            let to = out[c..].iter_mut().step_by(channels);
            to.take(samples).for_each(|o| *o = 0.0);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mapping_is_validated() {
        assert!(ChannelMapping::new(1, 0, &[0]).is_ok());
        assert!(ChannelMapping::new(4, 2, &[0, 4, 1, 2, 3, 5]).is_ok());
        assert!(ChannelMapping::new(1, 0, &[1]).is_err());
        assert!(ChannelMapping::new(1, 2, &[0]).is_err());
        assert!(ChannelMapping::new(0, 0, &[255]).is_err());
        assert!(ChannelMapping::new(1, 1, &[]).is_err());
        assert!(ChannelMapping::new(200, 100, &[0]).is_err());
    }

    #[test]
    fn streams_must_agree_on_duration() {
        let mapping = ChannelMapping::new(2, 0, &[0, 1, 255]).unwrap();
        let mut dec = MultistreamDecoder::new(48000, mapping).unwrap();
        let mut out = vec![1.0; 3 * 960];
        // Two empty 20 ms CELT frames, then a 20 ms and a 10 ms one.
        assert_eq!(dec.decode(&[0x98, 0, 0x98], &mut out).unwrap(), 960);
        assert!(out.iter().all(|&v| v == 0.0));
        assert!(matches!(
            dec.decode(&[0x98, 0, 0x90], &mut out),
            Err(Error::InvalidPacket)
        ));
        assert!(matches!(
            dec.decode(&[0x98, 0, 0x98], &mut out[..100]),
            Err(Error::InvalidOutputLength)
        ));
    }
}
