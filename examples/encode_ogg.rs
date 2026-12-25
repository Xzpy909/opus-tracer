//! Encodes a WAV file to an `.opus` file.
//!
//! Usage: encode_ogg <in.wav> <out.opus> [kb/s]
//!
//! Takes 16, 24 and 32-bit integer and 32-bit float samples at 8, 12, 16, 24
//! or 48 kHz.

mod wav;

use opus_tracer::{Application, Bitrate, EncoderOptions, OggOpusWriter, OpusTags};
use std::error::Error;
use std::fs::File;
use std::io::{BufWriter, Write};
use wav::read_wav;

fn main() -> Result<(), Box<dyn Error>> {
    let mut args = std::env::args().skip(1);
    let (Some(input), Some(output)) = (args.next(), args.next()) else {
        return Err("usage: encode_ogg <in.wav> <out.opus> [kb/s]".into());
    };
    let bitrate = match args.next() {
        Some(kbps) => Bitrate::Bits(kbps.parse::<u32>()?.saturating_mul(1000)),
        None => Bitrate::Auto,
    };
    let wav = read_wav(&std::fs::read(input)?).ok_or("not a WAV file of a supported kind")?;
    let options = EncoderOptions {
        bitrate,
        ..Default::default()
    };
    let mut writer = OggOpusWriter::new(
        BufWriter::new(File::create(output)?),
        wav.rate,
        wav.channels,
        Application::Audio,
        options,
        &OpusTags::default(),
    )?;
    writer.write(&wav.samples)?;
    writer.finish()?.flush()?;
    Ok(())
}
