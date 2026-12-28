<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/opus-tracer-logo-dark.svg">
    <img src="assets/opus-tracer-logo-light.svg" alt="opus-tracer" width="480">
  </picture>
</p>

# opus-tracer

An Opus audio encoder and decoder in Rust, with no dependencies and no unsafe
code.

- The whole codec: SILK, CELT and hybrid modes, mono and stereo, all
  bandwidths and frame sizes, at 8, 12, 16, 24 or 48 kHz.
- Encoding with the sound quality of libopus, its reference implementation:
  constant and variable bitrate, detection of speech and music, in-band error
  correction data (FEC), and silence left out (DTX).
- Concealment of lost packets, and recovery from FEC.
- Surround and other multistream layouts.
- Ogg Opus files, reading and writing: metadata, gain, exact start and end,
  duration, sample-accurate seeking and chained streams.

## Installation

```toml
[dependencies]
opus-tracer = { git = "https://github.com/Xzpy909/opus-tracer", tag = "v1.0.0" }
```

Needs Rust 1.87 or later. Changes are listed in [CHANGELOG.md](CHANGELOG.md).

## Usage

Playing an `.opus` file:

```rust
let file = std::fs::File::open("song.opus")?;
let mut reader = opus_tracer::OggOpusReader::new(file)?;
println!("{} channels", reader.channels());
while let Some(audio) = reader.next_audio()? {
    play(audio.samples); // interleaved f32 at 48 kHz
}
```

The reader does its own buffering, so a plain `File` is fine. `duration()` and
`seek()` need a source that can seek, and work on the stream being read, not
across a chain.

Decoding packets from another container or from the network:

```rust
let mut decoder = opus_tracer::Decoder::new(48000, 2)?;
let mut pcm = vec![0f32; 2 * opus_tracer::MAX_SAMPLES_PER_PACKET];
let samples = decoder.decode(&packet, &mut pcm)?;
```

`conceal` fills in for a lost packet, and `decode_fec` recovers it from the
next one when the encoder included the data. For Matroska and WebM,
`OpusHead::parse` reads the codec private data.

Surround channels come out in Vorbis order. For 5.1 that is left, centre,
right, rear left, rear right, LFE.

Writing an `.opus` file:

```rust
use opus_tracer::{Application, Bitrate, EncoderOptions, OggOpusWriter, OpusTags};

let mut tags = OpusTags::default();
tags.add("TITLE", "Whiplash");
let mut options = EncoderOptions::default();
options.bitrate = Bitrate::Bits(128_000);
let file = std::io::BufWriter::new(std::fs::File::create("song.opus")?);
let mut writer = OggOpusWriter::new(file, 48000, 2, Application::Audio, options, &tags)?;
writer.write(&samples)?; // interleaved f32, any amount at a time
writer.finish()?;
```

The input must be at one of the five rates above. Audio at 44.1 kHz has to be
resampled to 48 kHz first, which this library does not do.

Encoding packets for another container or for the network:

```rust
let mut encoder = opus_tracer::Encoder::new(48000, 2, Application::Voip, options)?;
let mut packet = [0u8; opus_tracer::MAX_PACKET_BYTES];
let len = encoder.encode(&samples, &mut packet)?; // 2.5 to 120 ms
```

Lower `complexity` in the options to encode faster.

There are three command line examples:

```sh
cargo run --release --example encode_ogg song.wav song.opus 128
cargo run --release --example decode_ogg song.opus song.f32
cargo run --release --example decode_bit 48000 2 testvector01.bit out.raw
```

## Conformance

The decoder follows RFC 6716 with the updates of RFC 8251, and RFC 7845 for
Ogg. It passes all 12 official test vectors of RFC 8251 at every output rate,
in mono and stereo, with a quality of 99.8 % or more at 48 kHz stereo and the
encoder's range coder state after every packet. The vectors are at
<https://opus-codec.org/testvectors/>. They are too large to keep here;
`decode_bit` produces the files that the reference `opus_compare` tool checks.

The encoder is a port of the floating-point encoder of libopus 1.5.2. Its
packets were compared with those of libopus built without SIMD code, in 73
combinations of settings on several of the test vectors. 99.3 % of the 25,652
packets were the same byte for byte, and the others had the same size. One
difference is on purpose: surround sound at the highest constant bitrate, not
counted here, keeps its full bandwidth. The tests check that the decoder
reaches the encoder's range coder state.

It takes 1.5 to 1.8 times as long as libopus with SIMD code, which is still
over 40 times faster than real time for stereo on one core. The neural
network extensions of libopus (DRED, deep PLC) are not included.

`tools/measure.py` compares settings of the encoder's constants with the
perceptual metrics Zimtohrli and ViSQOL, at equal size, and `tools/tune.py`
searches for better ones. Both need a folder of music in WAV files.

Ambisonics with a mixing matrix (channel mapping family 3) is not supported.

## Licence

Licensed under either of [Apache License 2.0](LICENSE-APACHE) or
[MIT licence](LICENSE-MIT), at your option.

The tables and algorithms follow libopus, the reference implementation
published with RFC 6716, which is under the 3-clause BSD licence. That licence
applies as well: its text and copyright notice are in
[LICENSE-LIBOPUS](LICENSE-LIBOPUS) and must be kept with copies of this
library.

[NOTICE](NOTICE) names this project and credits the sources it uses. Keep it
with copies too.
