//! An Opus audio decoder in pure Rust, without dependencies.
#![forbid(unsafe_code)]
#![warn(missing_docs)]

mod celt;
mod clip;
mod decoder;
mod error;
mod packet;
mod range;
mod silk;

pub use decoder::Decoder;
pub use error::Error;
pub use packet::{Bandwidth, Mode, Packet};

/// Longest packet: 120 ms at 48 kHz, in samples per channel.
pub const MAX_SAMPLES_PER_PACKET: usize = 5760;
