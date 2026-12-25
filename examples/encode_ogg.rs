//! Encodes a WAV file to an `.opus` file.
//!
//! Usage: encode_ogg <in.wav> <out.opus> [kb/s]
//!
//! Takes 16, 24 and 32-bit integer and 32-bit float samples at 8, 12, 16, 24
//! or 48 kHz.

use opus_tracer::{Application, Bitrate, EncoderOptions, OggOpusWriter, OpusTags};
use std::error::Error;
use std::fs::File;
use std::io::{BufWriter, Write};

struct Wav {
    rate: u32,
    channels: usize,
    samples: Vec<f32>,
}

fn u16_at(data: &[u8], at: usize) -> Option<u16> {
    Some(u16::from_le_bytes(data.get(at..at + 2)?.try_into().ok()?))
}

fn u32_at(data: &[u8], at: usize) -> Option<u32> {
    Some(u32::from_le_bytes(data.get(at..at + 4)?.try_into().ok()?))
}

/// Contents of the first chunk called `name`.
fn chunk<'a>(data: &'a [u8], name: &[u8]) -> Option<&'a [u8]> {
    let mut rest = data.get(12..)?;
    loop {
        let size = u32_at(rest, 4)? as usize;
        let body = &rest[8..];
        if rest.starts_with(name) {
            return Some(&body[..size.min(body.len())]);
        }
        rest = body.get(size + size % 2..)?;
    }
}

fn read_wav(data: &[u8]) -> Option<Wav> {
    if !data.starts_with(b"RIFF") || data.get(8..12)? != b"WAVE" {
        return None;
    }
    let format = chunk(data, b"fmt ")?;
    let kind = match u16_at(format, 0)? {
        // The extensible format keeps the real one further on.
        0xfffe => u16_at(format, 24)?,
        kind => kind,
    };
    let body = chunk(data, b"data")?;
    let int = |v: &[u8]| {
        // Left-aligned, so that every size has the same scale.
        let mut b = [0; 4];
        b[4 - v.len()..].copy_from_slice(v);
        i32::from_le_bytes(b) as f32 / 2_147_483_648.0
    };
    let mut samples: Vec<f32> = match (kind, u16_at(format, 14)?) {
        (1, bits @ (16 | 24 | 32)) => body.chunks_exact(bits as usize / 8).map(int).collect(),
        (3, 32) => body
            .chunks_exact(4)
            .map(|v| f32::from_le_bytes([v[0], v[1], v[2], v[3]]))
            .collect(),
        _ => return None,
    };
    let channels = u16_at(format, 2)? as usize;
    samples.truncate(samples.len() - samples.len().checked_rem(channels)?);
    Some(Wav {
        rate: u32_at(format, 4)?,
        channels,
        samples,
    })
}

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
