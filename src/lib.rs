//! An Opus audio encoder and decoder in pure Rust, without dependencies.
//!
//! - [`OggOpusReader`] plays `.opus` files and [`OggOpusWriter`] makes them.
//! - [`Decoder`] decodes the packets of a mono or stereo stream, from any
//!   container or a network.
//! - [`Encoder`] makes such packets.
//! - [`MultistreamDecoder`] and [`MultistreamEncoder`] do the same for
//!   surround sound.
//!
//! Samples are interleaved `f32` with a nominal range of -1 to 1.
#![forbid(unsafe_code)]
#![warn(missing_docs)]

mod celt;
mod clip;
mod decoder;
mod encoder;
mod error;
mod multistream;
mod multistream_encoder;
mod ogg;
mod packet;
mod range;
mod range_encoder;
mod silk;

#[doc(hidden)]
pub use celt::enc::Tuning;
pub use decoder::Decoder;
pub use encoder::{Application, Bitrate, Encoder, EncoderOptions, Fec, RateControl, Signal};
pub use error::Error;
pub use multistream::{ChannelMapping, MultistreamDecoder};
pub use multistream_encoder::{ChannelLayout, MultistreamEncoder};
pub use ogg::{Audio, OggOpusReader, OggOpusWriter, OpusHead, OpusTags};
pub use packet::{Bandwidth, Mode, Packet};

/// Longest packet: 120 ms at 48 kHz, in samples per channel.
pub const MAX_SAMPLES_PER_PACKET: usize = 5760;
/// Size of an output buffer that never limits the packets of an [`Encoder`].
pub const MAX_PACKET_BYTES: usize = 7662;
