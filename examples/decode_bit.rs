//! Decodes the `.bit` files of the official test vectors, as written by
//! `opus_demo`, to raw samples, checking the range coder state of each packet.
//!
//! Usage: decode_bit <rate> <channels> <in.bit> <out.raw> [f32] [loss=N] [fec]
//!
//! `loss=N` drops about one packet in N, and `fec` recovers dropped packets
//! from the following one where possible.

use opus_tracer::{Decoder, Packet};
use std::error::Error;

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [rate, channels, input, output, options @ ..] = &args[..] else {
        return Err(
            "usage: decode_bit <rate> <channels> <in.bit> <out.raw> [f32] [loss=N] [fec]".into(),
        );
    };
    let (rate, channels): (u32, usize) = (rate.parse()?, channels.parse()?);
    let float = options.iter().any(|o| o == "f32");
    let fec = options.iter().any(|o| o == "fec");
    let loss: u32 = match options.iter().find_map(|o| o.strip_prefix("loss=")) {
        Some(n) => n.parse()?,
        None => 0,
    };

    let data = std::fs::read(input)?;
    let mut rest = &data[..];
    let mut decoder = Decoder::new(rate, channels)?;
    let mut out = Vec::new();
    let mut pcm = vec![0f32; opus_tracer::MAX_SAMPLES_PER_PACKET * channels];
    let mut pcm16 = vec![0i16; pcm.len()];
    let mut mismatches = 0;
    let mut packets = 0;
    let mut seed = 1u32;
    let mut lost_len = None;
    let mut push = |pcm: &[f32], pcm16: &[i16]| {
        if float {
            out.extend(pcm.iter().flat_map(|v| v.to_le_bytes()));
        } else {
            out.extend(pcm16.iter().flat_map(|v| v.to_le_bytes()));
        }
    };
    while let [a, b, c, d, e, f, g, h, tail @ ..] = rest {
        let len = u32::from_be_bytes([*a, *b, *c, *d]) as usize;
        let range = u32::from_be_bytes([*e, *f, *g, *h]);
        if len > tail.len() {
            return Err("truncated file".into());
        }
        let (packet, tail) = tail.split_at(len);
        rest = tail;
        packets += 1;
        let samples = Packet::parse(packet)?.samples(rate) * channels;

        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        let lost = loss > 0 && (seed >> 16).is_multiple_of(loss);
        if let Some(n) = lost_len.take() {
            // Only float output supports FEC here.
            if fec && !lost {
                decoder.decode_fec(packet, &mut pcm[..n])?;
            } else if float {
                decoder.conceal(&mut pcm[..n])?;
            } else {
                decoder.conceal_i16(&mut pcm16[..n])?;
            }
            push(&pcm[..n], &pcm16[..n]);
        }
        if lost {
            lost_len = Some(samples);
            continue;
        }
        if float {
            decoder.decode(packet, &mut pcm)?;
        } else {
            decoder.decode_i16(packet, &mut pcm16)?;
        }
        push(&pcm[..samples], &pcm16[..samples]);
        if loss == 0 && decoder.final_range() != range {
            mismatches += 1;
        }
    }
    std::fs::write(output, out)?;
    println!("{packets} packets, {mismatches} range mismatches");
    if mismatches > 0 {
        return Err("decoder state differs from the encoder's".into());
    }
    Ok(())
}
