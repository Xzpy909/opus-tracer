<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/opus-tracer-logo-dark.svg">
    <img src="assets/opus-tracer-logo-light.svg" alt="opus-tracer" width="480">
  </picture>
</p>

# opus-tracer

An Opus audio decoder in Rust, with no dependencies and no unsafe code. It
decodes; it does not encode.

- The whole codec: SILK, CELT and hybrid modes, mono and stereo, all
  bandwidths and frame sizes, at 8, 12, 16, 24 or 48 kHz output.
- Concealment of lost packets, and recovery from in-band error correction
  data (FEC).
- Surround and other multistream layouts.
- Ogg Opus files: metadata, gain, exact start and end, duration,
  sample-accurate seeking and chained streams.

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

The reader does its own buffering, so a plain `File` is fine. `duration()` and `seek()` need a source that can seek, and work on
the stream being read, not across a chain.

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

There are two command line examples:

```sh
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

Ambisonics with a mixing matrix (channel mapping family 3) is not supported.

## Licence

Licensed under either of [Apache License 2.0](LICENSE-APACHE) or
[MIT licence](LICENSE-MIT), at your option.

The tables and algorithms follow the BSD-licensed reference implementation
published with RFC 6716 (libopus). Its copyright notice is in
[LICENSE-LIBOPUS](LICENSE-LIBOPUS) and must be kept with copies of this
library.
