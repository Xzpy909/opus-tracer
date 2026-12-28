//! Encodes a WAV file, decodes it again and prints the size of the packets,
//! to measure what a change of the encoder's constants does.
//!
//! Usage: round_trip <in.wav> <out.f32> <bit/s> [vbr|cvbr|cbr] [name=value ...]
//!
//! The output has raw 32-bit floats, aligned with the input and as long. The
//! names are those of the fields of `Tuning`; `--list` prints them with their
//! values.

mod wav;

use opus_tracer::{
    Application, Bitrate, Decoder, Encoder, EncoderOptions, RateControl, Tuning, MAX_PACKET_BYTES,
    MAX_SAMPLES_PER_PACKET,
};
use std::error::Error;

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut tuning = Tuning::default();
    if args.first().is_some_and(|a| a == "--list") {
        for (name, value) in tuning.list() {
            println!("{name} {value}");
        }
        return Ok(());
    }
    let [input, output, bitrate, rest @ ..] = &args[..] else {
        return Err(
            "usage: round_trip <in.wav> <out.f32> <bit/s> [vbr|cvbr|cbr] [name=value ...]".into(),
        );
    };
    let mut rate_control = RateControl::Variable;
    for arg in rest {
        match (arg.as_str(), arg.split_once('=')) {
            ("vbr", _) => rate_control = RateControl::Variable,
            ("cvbr", _) => rate_control = RateControl::Constrained,
            ("cbr", _) => rate_control = RateControl::Constant,
            (_, Some((name, value))) if tuning.set(name, value.parse()?) => {}
            _ => return Err(format!("unknown setting {arg}").into()),
        }
    }

    let wav = wav::read_wav(&std::fs::read(input)?).ok_or("not a WAV file of a supported kind")?;
    let mut options = EncoderOptions::default();
    options.bitrate = Bitrate::Bits(bitrate.parse()?);
    options.rate_control = rate_control;
    let mut encoder = Encoder::new(wav.rate, wav.channels, Application::Audio, options)?;
    encoder.set_tuning(tuning);
    let mut decoder = Decoder::new(wav.rate, wav.channels)?;

    // Silence at the end pushes the last samples out of the encoder.
    let skip = encoder.lookahead() * wav.channels;
    let wanted = wav.samples.len();
    let frame = wav.rate as usize / 50 * wav.channels;
    let mut samples = wav.samples;
    samples.resize((wanted + skip).next_multiple_of(frame), 0.0);

    let mut packet = [0u8; MAX_PACKET_BYTES];
    let mut pcm = vec![0f32; MAX_SAMPLES_PER_PACKET * wav.channels];
    let mut decoded = Vec::with_capacity(samples.len());
    let mut bytes = 0;
    for frame in samples.chunks_exact(frame) {
        let len = encoder.encode(frame, &mut packet)?;
        bytes += len;
        let n = decoder.decode(&packet[..len], &mut pcm)?;
        decoded.extend_from_slice(&pcm[..n * wav.channels]);
    }
    let decoded = &decoded[skip..skip + wanted];
    let raw: Vec<u8> = decoded.iter().flat_map(|v| v.to_le_bytes()).collect();
    std::fs::write(output, raw)?;
    println!("{bytes}");
    Ok(())
}
