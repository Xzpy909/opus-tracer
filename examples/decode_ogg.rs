//! Decodes an `.opus` file to raw 32-bit float samples.
//!
//! Usage: decode_ogg <in.opus> <out.f32> [sample rate]

use opus_tracer::OggOpusReader;
use std::error::Error;
use std::fs::File;
use std::io::{BufWriter, Write};

fn main() -> Result<(), Box<dyn Error>> {
    let mut args = std::env::args().skip(1);
    let (Some(input), Some(output)) = (args.next(), args.next()) else {
        return Err("usage: decode_ogg <in.opus> <out.f32> [sample rate]".into());
    };
    let rate = args.next().map_or(Ok(48000), |r| r.parse())?;
    let mut reader = OggOpusReader::with_sample_rate(File::open(input)?, rate)?;
    println!(
        "{} channels, {:.3} s, encoded by {}",
        reader.channels(),
        reader.duration()? as f64 / 48000.0,
        reader.tags().vendor
    );
    let mut out = BufWriter::new(File::create(output)?);
    while let Some(audio) = reader.next_audio()? {
        for v in audio.samples {
            out.write_all(&v.to_le_bytes())?;
        }
    }
    out.flush()?;
    Ok(())
}
