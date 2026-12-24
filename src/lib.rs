//! An Opus audio decoder in pure Rust, without dependencies.
//!
//! - [`OggOpusReader`] plays `.opus` files.
//! - [`Decoder`] decodes the packets of a mono or stereo stream, from any
//!   container or a network.
//! - [`MultistreamDecoder`] does the same for surround sound.
//!
//! Samples are interleaved `f32` with a nominal range of -1 to 1.
#![forbid(unsafe_code)]
#![warn(missing_docs)]

mod celt;
mod clip;
mod decoder;
mod error;
mod multistream;
mod ogg;
mod packet;
mod range;
mod silk;

pub use decoder::Decoder;
pub use error::Error;
pub use multistream::{ChannelMapping, MultistreamDecoder};
pub use ogg::{Audio, OggOpusReader, OpusHead, OpusTags};
pub use packet::{Bandwidth, Mode, Packet};

/// Longest packet: 120 ms at 48 kHz, in samples per channel.
pub const MAX_SAMPLES_PER_PACKET: usize = 5760;
