# Changelog

Versions follow [semantic versioning](https://semver.org). Items hidden from
the documentation, such as `Tuning`, are not part of the stable interface. A
newer minimum Rust version comes with a new minor version.

## Unreleased

- `NOTICE` names the project and credits the sources it uses. The copyright
  line of the licence files says xzpy.

## 1.0.0

First stable version.

- `Decoder` and `MultistreamDecoder`: all of Opus (RFC 6716 and RFC 8251),
  with concealment of lost packets. `Decoder` also recovers them from FEC.
- `Encoder` and `MultistreamEncoder`: a port of the floating-point encoder of
  libopus 1.5.2, for mono, stereo, surround sound, ambisonics and unrelated
  channels.
- `OggOpusReader` and `OggOpusWriter`: `.opus` files (RFC 7845) with metadata,
  exact length, seeking and chained streams.
- `Packet`, `OpusHead` and `OpusTags` for work with other containers.

Not included: input at 44.1 kHz, DRED, deep PLC and channel mapping family 3.
