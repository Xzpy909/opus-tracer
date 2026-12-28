//! The two header packets of an Ogg Opus stream (section 5 of RFC 7845).

use crate::multistream::ChannelMapping;
use crate::Error;

/// Identification header of a stream.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct OpusHead {
    /// Samples to drop at the start of the decoder output, at 48 kHz.
    pub pre_skip: u16,
    /// Sample rate of the audio before encoding, for information. 0 if
    /// unknown.
    pub input_sample_rate: u32,
    /// Gain to apply to the output, in 1/256 dB.
    pub output_gain: i16,
    /// Meaning of the channels: 0 for mono and stereo, 1 for surround in
    /// Vorbis order, anything else for channels without a defined meaning.
    pub mapping_family: u8,
    /// How streams map to output channels.
    pub mapping: ChannelMapping,
}

impl OpusHead {
    /// Describes a stream with an unknown input rate and no gain.
    ///
    /// For a stream made here, `pre_skip` is the encoder's `lookahead()`,
    /// converted to 48 kHz.
    pub fn new(mapping_family: u8, mapping: ChannelMapping, pre_skip: u16) -> Self {
        OpusHead {
            pre_skip,
            input_sample_rate: 0,
            output_gain: 0,
            mapping_family,
            mapping,
        }
    }

    /// Parses an `OpusHead` packet, which is also what Matroska and WebM
    /// store as codec private data.
    pub fn parse(data: &[u8]) -> Result<Self, Error> {
        let bad = Error::InvalidOgg;
        let body = data
            .strip_prefix(b"OpusHead")
            .ok_or(bad("not an Opus stream"))?;
        let [version, channels, s0, s1, r0, r1, r2, r3, g0, g1, family, rest @ ..] = body else {
            return Err(bad("identification header too short"));
        };
        if version >> 4 != 0 {
            return Err(bad("unsupported header version"));
        }
        let channels = *channels as usize;
        let max = match family {
            0 => 2,
            1 => 8,
            // Family 3 stores a mixing matrix in place of the table.
            3 => 0,
            _ => 255,
        };
        if channels == 0 || channels > max {
            return Err(Error::InvalidChannelLayout);
        }
        let mapping = if *family == 0 {
            ChannelMapping::simple(channels)
        } else {
            let [streams, coupled, table @ ..] = rest else {
                return Err(bad("identification header too short"));
            };
            let table = table
                .get(..channels)
                .ok_or(bad("identification header too short"))?;
            ChannelMapping::new(*streams as usize, *coupled as usize, table)?
        };
        Ok(OpusHead {
            pre_skip: u16::from_le_bytes([*s0, *s1]),
            input_sample_rate: u32::from_le_bytes([*r0, *r1, *r2, *r3]),
            output_gain: i16::from_le_bytes([*g0, *g1]),
            mapping_family: *family,
            mapping,
        })
    }

    /// The packet that [`parse`](Self::parse) reads.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mapping = &self.mapping;
        let mut out = b"OpusHead\x01".to_vec();
        out.push(mapping.channels() as u8);
        out.extend_from_slice(&self.pre_skip.to_le_bytes());
        out.extend_from_slice(&self.input_sample_rate.to_le_bytes());
        out.extend_from_slice(&self.output_gain.to_le_bytes());
        out.push(self.mapping_family);
        if self.mapping_family != 0 {
            out.extend_from_slice(&[mapping.streams as u8, mapping.coupled as u8]);
            out.extend_from_slice(&mapping.table);
        }
        out
    }

    /// Number of output channels.
    pub fn channels(&self) -> usize {
        self.mapping.channels()
    }
}

fn push_string(out: &mut Vec<u8>, s: &str) {
    out.extend_from_slice(&(s.len() as u32).to_le_bytes());
    out.extend_from_slice(s.as_bytes());
}

/// Metadata of a stream.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct OpusTags {
    /// Software that encoded the stream.
    pub vendor: String,
    /// Comments in file order, normally of the form `NAME=value`.
    pub comments: Vec<String>,
}

impl OpusTags {
    /// Parses an `OpusTags` packet. Invalid UTF-8 is replaced.
    pub fn parse(data: &[u8]) -> Result<Self, Error> {
        let bad = Error::InvalidOgg("damaged comment header");
        let Some(mut rest) = data.strip_prefix(b"OpusTags") else {
            return Err(bad);
        };
        let int = |rest: &mut &[u8]| {
            let (n, tail) = rest.split_first_chunk::<4>()?;
            *rest = tail;
            Some(u32::from_le_bytes(*n) as usize)
        };
        let string = |rest: &mut &[u8]| {
            let len = int(rest)?;
            let (s, tail) = rest.split_at_checked(len)?;
            *rest = tail;
            Some(String::from_utf8_lossy(s).into_owned())
        };
        let mut parse = || {
            let vendor = string(&mut rest)?;
            let (count, tail) = rest.split_first_chunk::<4>()?;
            rest = tail;
            // Growing on demand keeps a bogus count from allocating much.
            let comments = (0..u32::from_le_bytes(*count))
                .map(|_| string(&mut rest))
                .collect::<Option<_>>()?;
            Some(OpusTags { vendor, comments })
        };
        parse().ok_or(bad)
    }

    /// The packet that [`parse`](Self::parse) reads.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = b"OpusTags".to_vec();
        push_string(&mut out, &self.vendor);
        let count = self.comments.len() as u32;
        out.extend_from_slice(&count.to_le_bytes());
        for comment in &self.comments {
            push_string(&mut out, comment);
        }
        out
    }

    /// Adds the comment `name=value`.
    pub fn add(&mut self, name: &str, value: &str) {
        self.comments.push(format!("{name}={value}"));
    }

    /// Value of the first comment called `name`, ignoring ASCII case.
    pub fn get(&self, name: &str) -> Option<&str> {
        self.comments
            .iter()
            .filter_map(|c| c.split_once('='))
            .find(|(n, _)| n.eq_ignore_ascii_case(name))
            .map(|(_, v)| v)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn identification_header() {
        let stereo = b"OpusHead\x01\x02\x38\x01\x80\xbb\0\0\0\xff\0";
        let head = OpusHead::parse(stereo).unwrap();
        assert_eq!((head.channels(), head.pre_skip), (2, 312));
        assert_eq!((head.input_sample_rate, head.output_gain), (48000, -256));
        assert_eq!(head.to_bytes(), stereo);
        let mut made = OpusHead::new(0, ChannelMapping::simple(2), 312);
        made.input_sample_rate = 48000;
        made.output_gain = -256;
        assert_eq!(made, head);
        for n in 0..stereo.len() {
            assert!(OpusHead::parse(&stereo[..n]).is_err());
        }
        let surround = b"OpusHead\x01\x06\0\0\0\0\0\0\0\0\x01\x04\x02\0\x04\x01\x02\x03\x05";
        let head = OpusHead::parse(surround).unwrap();
        assert_eq!(head.channels(), 6);
        assert_eq!(head.to_bytes(), surround);
        assert!(OpusHead::parse(&surround[..surround.len() - 1]).is_err());
        assert!(OpusHead::parse(b"OpusHead\x10\x02\0\0\0\0\0\0\0\0\0").is_err());
        assert!(OpusHead::parse(b"OpusHead\x01\x03\0\0\0\0\0\0\0\0\0").is_err());
    }

    #[test]
    fn comment_header() {
        let data = b"OpusTags\x03\0\0\0abc\x02\0\0\0\x0e\0\0\0TITLE=Whiplash\x01\0\0\0x";
        let tags = OpusTags::parse(data).unwrap();
        assert_eq!(tags.vendor, "abc");
        assert_eq!(tags.to_bytes(), data);
        assert_eq!(tags.get("title"), Some("Whiplash"));
        assert_eq!((tags.get("artist"), tags.comments.len()), (None, 2));
        for n in 0..data.len() {
            assert!(OpusTags::parse(&data[..n]).is_err());
        }
        assert!(OpusTags::parse(b"OpusTags\0\0\0\0\xff\xff\xff\xff").is_err());
    }
}
