use std::fmt;

/// Why a stream could not be decoded or encoded.
#[derive(Debug)]
#[non_exhaustive]
pub enum Error {
    /// The sample rate is not 8000, 12000, 16000, 24000 or 48000 Hz.
    UnsupportedSampleRate(u32),
    /// The channel count or the channel mapping is not valid.
    InvalidChannelLayout,
    /// The packet breaks the framing rules of RFC 6716.
    InvalidPacket,
    /// The output slice cannot hold the packet, or, when concealing, its
    /// length is not a multiple of 2.5 ms.
    InvalidOutputLength,
    /// The input does not last 2.5, 5, 10, 20, 40, 60, 80, 100 or 120 ms.
    InvalidFrameSize,
    /// The output slice is too small for any packet.
    OutputTooSmall,
    /// The Ogg container or one of its Opus headers is damaged.
    InvalidOgg(&'static str),
    /// The underlying reader or writer failed.
    Io(std::io::Error),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        match self {
            Error::UnsupportedSampleRate(rate) => write!(f, "unsupported sample rate: {rate} Hz"),
            Error::InvalidChannelLayout => f.write_str("invalid channel layout"),
            Error::InvalidPacket => f.write_str("invalid Opus packet"),
            Error::InvalidOutputLength => f.write_str("invalid output buffer length"),
            Error::InvalidFrameSize => f.write_str("invalid frame size"),
            Error::OutputTooSmall => f.write_str("output buffer too small for a packet"),
            Error::InvalidOgg(what) => write!(f, "invalid Ogg Opus stream: {what}"),
            Error::Io(e) => e.fmt(f),
        }
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Error::Io(e) => Some(e),
            _ => None,
        }
    }
}

impl From<std::io::Error> for Error {
    fn from(e: std::io::Error) -> Self {
        Error::Io(e)
    }
}
