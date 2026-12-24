//! Decodes small streams made with a different encoder from generated tones.

use opus_tracer::{Decoder, Mode, OggOpusReader, Packet, MAX_SAMPLES_PER_PACKET};
use std::f64::consts::TAU;
use std::io::{Cursor, Read};

const STEREO: &[u8] = include_bytes!("data/stereo.opus");
const SPEECH: &[u8] = include_bytes!("data/speech.opus");
const SURROUND: &[u8] = include_bytes!("data/surround.opus");
/// Packets of random modes, each with its length and final range in front.
const SWITCHING: &[u8] = include_bytes!("data/switching.bit");

fn read_all<R: Read>(reader: &mut OggOpusReader<R>) -> Vec<f32> {
    let mut out = Vec::new();
    while let Some(audio) = reader.next_audio().unwrap() {
        out.extend_from_slice(audio.samples);
    }
    out
}

/// Amplitude of a sine of `freq` Hz in one channel, and the RMS of whatever
/// else is there. The first 0.2 s are left out.
fn tone(pcm: &[f32], channels: usize, channel: usize, rate: usize, freq: f64) -> (f64, f64) {
    let x: Vec<f64> = pcm[channel..]
        .iter()
        .step_by(channels)
        .map(|&v| v as f64)
        .collect();
    let x = &x[rate / 5..rate / 5 + rate / 2];
    let (mut s, mut c) = (0.0, 0.0);
    for (i, v) in x.iter().enumerate() {
        let (sin, cos) = (TAU * freq * i as f64 / rate as f64).sin_cos();
        s += v * sin * 2.0 / x.len() as f64;
        c += v * cos * 2.0 / x.len() as f64;
    }
    let rest = x.iter().enumerate().map(|(i, v)| {
        let (sin, cos) = (TAU * freq * i as f64 / rate as f64).sin_cos();
        (v - s * sin - c * cos).powi(2)
    });
    let rest = (rest.sum::<f64>() / x.len() as f64).sqrt();
    (s.hypot(c), rest)
}

fn assert_tone(pcm: &[f32], channels: usize, channel: usize, rate: usize, freq: f64) {
    let (amplitude, rest) = tone(pcm, channels, channel, rate, freq);
    // The encoder adds noise of its own.
    assert!(
        (amplitude - 0.3).abs() < 0.02 && rest < 0.06,
        "channel {channel} at {rate} Hz: {amplitude} {rest}"
    );
}

#[test]
fn stereo_file_at_every_rate() {
    for rate in [8000, 12000, 16000, 24000, 48000] {
        let mut reader = OggOpusReader::with_sample_rate(STEREO, rate).unwrap();
        assert_eq!(reader.channels(), 2);
        assert_eq!(reader.tags().get("title"), Some("Whiplash"));
        let pcm = read_all(&mut reader);
        assert_eq!(pcm.len(), 2 * rate as usize * 5 / 2);
        assert_tone(&pcm, 2, 0, rate as usize, 440.0);
        assert_tone(&pcm, 2, 1, rate as usize, 660.0);
    }
}

#[test]
fn speech_file() {
    let pcm = read_all(&mut OggOpusReader::new(SPEECH).unwrap());
    assert_eq!(pcm.len(), 120_000);
    assert_tone(&pcm, 1, 0, 48000, 440.0);
}

#[test]
fn surround_channels_are_in_vorbis_order() {
    let mut reader = OggOpusReader::new(SURROUND).unwrap();
    assert_eq!((reader.channels(), reader.head().mapping_family), (6, 1));
    let pcm = read_all(&mut reader);
    // Left, centre, right, rear left, rear right, LFE.
    for (c, freq) in [440.0, 880.0, 660.0, 1100.0, 1320.0, 50.0]
        .into_iter()
        .enumerate()
    {
        assert_tone(&pcm, 6, c, 48000, freq);
    }
}

#[test]
fn seeking_lands_on_the_exact_sample() {
    let mut reader = OggOpusReader::new(Cursor::new(STEREO)).unwrap();
    let full = read_all(&mut reader);
    let duration = reader.duration().unwrap();
    assert_eq!(duration, 120_000);
    for position in [0, 1, 959, 5000, 47_999, 100_001, 119_999] {
        reader.seek(position).unwrap();
        let first = reader.next_audio().unwrap().unwrap().position;
        assert_eq!(first, position);
        reader.seek(position).unwrap();
        let pcm = read_all(&mut reader);
        let expected = &full[2 * position as usize..];
        assert_eq!(pcm.len(), expected.len());
        let close = |(a, b): (&f32, &f32)| (a - b).abs() < 0.001;
        assert!(pcm.iter().zip(expected).all(close), "at {position}");
    }
    reader.seek(duration + 7).unwrap();
    assert!(reader.next_audio().unwrap().is_none());
}

#[test]
fn chained_streams_are_read_through() {
    let chain = [STEREO, SURROUND, SPEECH].concat();
    let mut reader = OggOpusReader::new(&chain[..]).unwrap();
    let mut samples = [0; 7];
    while let Some(audio) = reader.next_audio().unwrap() {
        assert_eq!(audio.position, samples[audio.channels]);
        samples[audio.channels] += (audio.samples.len() / audio.channels) as u64;
    }
    assert_eq!(samples, [0, 120_000, 120_000, 0, 0, 0, 48_000]);
}

/// Splits a `.bit` file into packets and the encoder's final ranges.
fn bit_packets(mut data: &[u8]) -> Vec<(&[u8], u32)> {
    let mut out = Vec::new();
    while let Some((header, rest)) = data.split_first_chunk::<8>() {
        let word = |i| u32::from_be_bytes(header[i..i + 4].try_into().unwrap());
        let (packet, rest) = rest.split_at(word(0) as usize);
        out.push((packet, word(4)));
        data = rest;
    }
    out
}

#[test]
fn final_range_matches_the_encoder_in_every_mode() {
    let packets = bit_packets(SWITCHING);
    let mode = |m| {
        packets
            .iter()
            .any(|(p, _)| Packet::parse(p).unwrap().mode() == m)
    };
    assert!(mode(Mode::Silk) && mode(Mode::Hybrid) && mode(Mode::Celt));
    for channels in [1, 2] {
        let mut decoder = Decoder::new(48000, channels).unwrap();
        let mut pcm = vec![0.0; channels * MAX_SAMPLES_PER_PACKET];
        for (i, (packet, range)) in packets.iter().enumerate() {
            decoder.decode(packet, &mut pcm).unwrap();
            assert_eq!(decoder.final_range(), *range, "packet {i}");
        }
    }
}

#[test]
fn damaged_input_never_panics() {
    let mut seed = 1u32;
    let mut random = |n: usize| {
        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (seed >> 8) as usize % n
    };
    let packets = bit_packets(SWITCHING);
    let mut decoder = Decoder::new(16000, 2).unwrap();
    let mut pcm = vec![0.0; 2 * MAX_SAMPLES_PER_PACKET];
    for _ in 0..3 {
        for (packet, _) in &packets {
            let mut packet = packet[..random(packet.len() + 1)].to_vec();
            for _ in 0..random(4) {
                if !packet.is_empty() {
                    let at = random(packet.len());
                    packet[at] = random(256) as u8;
                }
            }
            if let Ok(samples) = decoder.decode(&packet, &mut pcm) {
                assert!(pcm[..2 * samples].iter().all(|v| v.is_finite()));
            }
            decoder
                .conceal(&mut pcm[..2 * 40 * (1 + random(48))])
                .unwrap();
            let _ = decoder.decode_fec(&packet, &mut pcm[..2 * 320]);
        }
    }
    for round in 0..40 {
        let mut file = SURROUND.to_vec();
        file.truncate(random(file.len()));
        for _ in 0..round % 5 {
            if !file.is_empty() {
                let at = random(file.len());
                file[at] ^= 1 << random(8);
            }
        }
        if let Ok(mut reader) = OggOpusReader::new(Cursor::new(file)) {
            let _ = reader.seek(20_000);
            while let Ok(Some(_)) = reader.next_audio() {}
        }
    }
}
