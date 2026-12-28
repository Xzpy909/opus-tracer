//! Encodes generated audio and decodes it again.

use opus_tracer::*;
use std::f64::consts::TAU;
use std::io::Cursor;

/// A sine of 0.3 for each channel, the first at `freq` Hz and each one after
/// 20 Hz higher.
fn tones(rate: u32, channels: usize, samples: usize, freq: f64) -> Vec<f32> {
    (0..samples * channels)
        .map(|i| {
            let f = freq + 20.0 * (i % channels) as f64;
            (0.3 * (TAU * f * (i / channels) as f64 / rate as f64).sin()) as f32
        })
        .collect()
}

/// Something like speech: buzzing syllables with noise and pauses between.
fn speech(rate: u32, channels: usize, samples: usize) -> Vec<f32> {
    let mut noise = random(1);
    let mut low = [0f64; 2];
    let mut out = Vec::new();
    for i in 0..samples {
        let t = i as f64 / rate as f64;
        let syllable = (TAU * 2.0 * t).sin().max(0.0).powf(0.5);
        let phase = (t * (120.0 + 20.0 * (TAU * 0.7 * t).sin())).fract();
        let buzz = (-phase * 12.0).exp() - 0.08;
        let hiss = (noise(2000) as f64 / 1000.0 - 1.0) * 0.05;
        let x = syllable * buzz + hiss * (TAU * 0.5 * t).sin().max(0.0);
        low[0] += 0.3 * (x - low[0]);
        low[1] += 0.3 * (low[0] - low[1]);
        out.extend((0..channels).map(|c| (low[c % 2] * (0.7 - 0.2 * c as f64)) as f32));
    }
    out
}

fn random(mut seed: u32) -> impl FnMut(usize) -> usize {
    move |n| {
        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (seed >> 8) as usize % n
    }
}

/// Signal to noise ratio in dB, the best over all gains.
fn snr(original: &[f32], decoded: &[f32]) -> f64 {
    let sum =
        |a: &[f32], b: &[f32]| -> f64 { a.iter().zip(b).map(|(&a, &b)| a as f64 * b as f64).sum() };
    let n = original.len().min(decoded.len());
    let (a, b) = (&original[..n], &decoded[..n]);
    let (ab, bb) = (sum(a, b), sum(b, b));
    let noise = sum(a, a) - ab * ab / bb;
    10.0 * (sum(a, a) / noise).log10()
}

fn options(bitrate: u32) -> EncoderOptions {
    let mut options = EncoderOptions::default();
    options.bitrate = Bitrate::Bits(bitrate);
    options
}

/// Encodes in packets of `frame` samples and decodes, checking that both ends
/// agree. Returns the packets and the output without the delay.
fn round_trip(encoder: &mut Encoder, pcm: &[f32], frame: usize) -> (Vec<Vec<u8>>, Vec<f32>) {
    let channels = encoder.channels();
    let mut decoder = Decoder::new(encoder.sample_rate(), channels).unwrap();
    let mut out = vec![0.0; channels * MAX_SAMPLES_PER_PACKET];
    let (mut packets, mut decoded) = (Vec::new(), Vec::new());
    let mut packet = [0; MAX_PACKET_BYTES];
    for (i, input) in pcm.chunks_exact(frame * channels).enumerate() {
        let len = encoder.encode(input, &mut packet).unwrap();
        let samples = decoder.decode(&packet[..len], &mut out).unwrap();
        assert_eq!(samples, frame, "packet {i}");
        if len > 2 {
            assert_eq!(decoder.final_range(), encoder.final_range(), "packet {i}");
        }
        packets.push(packet[..len].to_vec());
        decoded.extend_from_slice(&out[..samples * channels]);
    }
    decoded.drain(..encoder.lookahead() * channels);
    (packets, decoded)
}

fn bitrate(packets: &[Vec<u8>], per_second: usize) -> usize {
    8 * per_second * packets.iter().map(Vec::len).sum::<usize>() / packets.len()
}

#[test]
fn tones_survive_at_every_rate() {
    for rate in [8000, 12000, 16000, 24000, 48000] {
        for channels in [1, 2] {
            let pcm = tones(rate, channels, rate as usize, 440.0);
            let options = options(64_000 * channels as u32);
            let mut encoder = Encoder::new(rate, channels, Application::Audio, options).unwrap();
            let (packets, out) = round_trip(&mut encoder, &pcm, rate as usize / 50);
            let snr = snr(&pcm, &out);
            assert!(snr > 25.0, "{rate} Hz, {channels} channels: {snr} dB");
            assert!(bitrate(&packets, 50) < 72_000 * channels);
        }
    }
}

#[test]
fn more_bits_sound_better() {
    let pcm = speech(48000, 2, 96_000);
    let mut last = 0.0;
    for rate in [32_000, 64_000, 128_000, 256_000] {
        let mut encoder = Encoder::new(48000, 2, Application::Audio, options(rate)).unwrap();
        let snr = snr(&pcm, &round_trip(&mut encoder, &pcm, 960).1);
        assert!(snr > last + 1.0, "{rate} b/s: {snr} dB after {last}");
        last = snr;
    }
    assert!(last > 25.0, "{last}");
}

#[test]
fn modes_follow_from_bitrate_and_content() {
    let pcm = speech(48000, 1, 96_000);
    let mode = |application, rate, signal| {
        let mut options = options(rate);
        options.signal = signal;
        let mut encoder = Encoder::new(48000, 1, application, options).unwrap();
        let (packets, _) = round_trip(&mut encoder, &pcm, 960);
        Packet::parse(packets.last().unwrap()).unwrap().mode()
    };
    assert_eq!(mode(Application::Voip, 12_000, Signal::Voice), Mode::Silk);
    assert_eq!(mode(Application::Voip, 32_000, Signal::Voice), Mode::Hybrid);
    assert_eq!(mode(Application::Audio, 96_000, Signal::Auto), Mode::Celt);
    assert_eq!(mode(Application::Audio, 24_000, Signal::Music), Mode::Celt);
    assert_eq!(
        mode(Application::LowDelay, 12_000, Signal::Voice),
        Mode::Celt
    );
}

#[test]
fn every_packet_duration_in_every_mode() {
    for (application, rate) in [
        (Application::Voip, 14_000),
        (Application::Voip, 36_000),
        (Application::Audio, 96_000),
        (Application::Audio, 510_000),
        (Application::LowDelay, 64_000),
    ] {
        for units in [1, 2, 4, 8, 16, 24, 32, 40, 48] {
            let pcm = speech(48000, 2, 48_000);
            let mut encoder = Encoder::new(48000, 2, application, options(rate)).unwrap();
            round_trip(&mut encoder, &pcm, 120 * units);
        }
    }
}

#[test]
fn a_jump_in_bitrate_keeps_frames_within_the_format() {
    // The packet after the jump still has the mode of the one before. Its two
    // frames of 60 ms would be larger than the 1275 bytes that are allowed.
    let pcm = speech(8000, 2, 960);
    let mut encoder = Encoder::new(8000, 2, Application::Voip, options(12_000)).unwrap();
    let mut decoder = Decoder::new(8000, 2).unwrap();
    let mut packet = [0; MAX_PACKET_BYTES];
    let mut out = [0.0; 2 * 960];
    for rate in [12_000, 190_000, 190_000] {
        encoder.set_options(options(rate));
        let len = encoder.encode(&pcm, &mut packet).unwrap();
        assert_eq!(decoder.decode(&packet[..len], &mut out).unwrap(), 960);
        assert_eq!(decoder.final_range(), encoder.final_range());
    }
}

#[test]
fn settings_can_change_at_any_time() {
    let mut random = random(7);
    let pcm = speech(48000, 2, 240_000);
    for channels in [1, 2] {
        let mut encoder =
            Encoder::new(48000, channels, Application::Voip, options(20_000)).unwrap();
        let mut decoder = Decoder::new(48000, channels).unwrap();
        let mut out = vec![0.0; channels * MAX_SAMPLES_PER_PACKET];
        let mut packet = [0; MAX_PACKET_BYTES];
        let mut rest = &pcm[..];
        let mut seen = [false; 3];
        for i in 0.. {
            let units = [1, 2, 4, 8, 8, 8, 16, 24, 32, 40, 48][random(11)];
            let Some((input, later)) = rest.split_at_checked(120 * units * channels) else {
                break;
            };
            rest = later;
            let mut options = options(6000 + random(90_000) as u32);
            options.rate_control = [
                RateControl::Variable,
                RateControl::Constrained,
                RateControl::Constant,
            ][random(3)];
            options.complexity = random(11) as u8;
            options.fec = [Fec::Off, Fec::On, Fec::KeepMusic][random(3)];
            options.packet_loss = random(30) as u8;
            options.dtx = random(2) == 0;
            options.coded_channels = [None, Some(1), Some(2)][random(3)];
            options.bandwidth = [None, Some(Bandwidth::Wide), Some(Bandwidth::Full)][random(3)];
            options.prediction = random(5) > 0;
            encoder.set_options(options);
            let len = encoder.encode(input, &mut packet).unwrap();
            let samples = decoder.decode(&packet[..len], &mut out).unwrap();
            assert_eq!(samples, 120 * units);
            if len > 2 {
                assert_eq!(decoder.final_range(), encoder.final_range(), "packet {i}");
                seen[Packet::parse(&packet[..len]).unwrap().mode() as usize] = true;
            }
        }
        assert_eq!(seen, [true; 3]);
    }
}

#[test]
fn constant_bitrate_is_constant() {
    let pcm = speech(48000, 2, 96_000);
    for (rate, bytes) in [(16_000, 40), (40_000, 100), (128_000, 320)] {
        let mut options = options(rate);
        options.rate_control = RateControl::Constant;
        let mut encoder = Encoder::new(48000, 2, Application::Audio, options).unwrap();
        let (packets, _) = round_trip(&mut encoder, &pcm, 960);
        assert!(packets.iter().all(|p| p.len() == bytes), "{rate}");
    }
}

#[test]
fn silence_is_left_out_with_dtx() {
    let mut pcm = speech(16000, 1, 16_000);
    pcm.resize(48_000, 0.0);
    let mut options = options(16_000);
    options.dtx = true;
    let mut encoder = Encoder::new(16000, 1, Application::Voip, options).unwrap();
    let (packets, _) = round_trip(&mut encoder, &pcm, 320);
    let left_out = |p: &[Vec<u8>]| p.iter().filter(|p| p.len() <= 2).count();
    assert!(left_out(&packets[..25]) == 0);
    assert!(left_out(&packets[75..]) > 60);
}

#[test]
fn fec_recovers_a_lost_packet() {
    let pcm = speech(16000, 1, 32_000);
    let mut options = options(24_000);
    options.fec = Fec::On;
    options.packet_loss = 20;
    let mut encoder = Encoder::new(16000, 1, Application::Voip, options).unwrap();
    let (packets, complete) = round_trip(&mut encoder, &pcm, 320);
    // Loudest packet, to have something to lose.
    let energy = |i: usize| -> f32 { complete[320 * i..][..320].iter().map(|x| x * x).sum() };
    let lost = (10..90)
        .max_by(|&a, &b| energy(a).total_cmp(&energy(b)))
        .unwrap();
    let run = |fec: bool| {
        let mut decoder = Decoder::new(16000, 1).unwrap();
        let mut out = vec![0.0; 320 * packets.len()];
        for (i, out) in out.chunks_exact_mut(320).enumerate() {
            if i != lost {
                decoder.decode(&packets[i], out).unwrap();
            } else if fec {
                decoder.decode_fec(&packets[i + 1], out).unwrap();
            } else {
                decoder.conceal(out).unwrap();
            }
        }
        let start = encoder.lookahead();
        let around = 320 * (lost - 1)..320 * (lost + 2);
        snr(&complete[around.clone()], &out[start..][around])
    };
    let (with, without) = (run(true), run(false));
    assert!(with > without + 2.0, "{with} dB, {without} without");
}

#[test]
fn surround_keeps_channels_in_place() {
    for (layout, channels) in [
        (ChannelLayout::Surround, 3),
        (ChannelLayout::Surround, 6),
        (ChannelLayout::Surround, 8),
        (ChannelLayout::Ambisonics, 4),
        (ChannelLayout::Ambisonics, 11),
        (ChannelLayout::Discrete, 5),
    ] {
        // Low, for the subwoofer.
        let pcm = tones(48000, channels, 48_000, 40.0);
        let options = options(96_000 * channels as u32);
        let mut encoder =
            MultistreamEncoder::new(48000, channels, layout, Application::Audio, options).unwrap();
        let mut decoder = MultistreamDecoder::new(48000, encoder.mapping().clone()).unwrap();
        let mut packet = vec![0; MAX_PACKET_BYTES * encoder.mapping().streams()];
        let mut frame = vec![0.0; channels * MAX_SAMPLES_PER_PACKET];
        let mut out = Vec::new();
        for input in pcm.chunks_exact(960 * channels) {
            let len = encoder.encode(input, &mut packet).unwrap();
            let samples = decoder.decode(&packet[..len], &mut frame).unwrap();
            assert_eq!(samples, 960);
            out.extend_from_slice(&frame[..samples * channels]);
        }
        out.drain(..encoder.lookahead() * channels);
        for c in 0..channels {
            let channel = |x: &[f32]| -> Vec<f32> {
                let x = x.iter().skip(c).step_by(channels);
                x.copied().collect()
            };
            let snr = snr(&channel(&pcm), &channel(&out));
            assert!(snr > 15.0, "{layout:?}, channel {c} of {channels}: {snr}");
        }
    }
}

fn write_file(pcm: &[f32], rate: u32, channels: usize, piece: usize) -> Vec<u8> {
    let mut tags = OpusTags::default();
    tags.add("TITLE", "Whiplash");
    let options = options(64_000 * channels as u32);
    let mut writer = OggOpusWriter::new(
        Vec::new(),
        rate,
        channels,
        Application::Audio,
        options,
        &tags,
    )
    .unwrap();
    for piece in pcm.chunks(piece * channels) {
        writer.write(piece).unwrap();
    }
    writer.finish().unwrap()
}

#[test]
fn files_keep_length_and_tags() {
    for (rate, channels) in [(48000, 2), (48000, 1), (48000, 6), (16000, 1), (24000, 2)] {
        // Around the ends of packets and pages.
        for samples in [0, 1, 648, 649, 960, 47_999, 48_000, 100_001] {
            let pcm = tones(rate, channels, samples, 60.0);
            let file = write_file(&pcm, rate, channels, 777);
            let mut reader = OggOpusReader::with_sample_rate(Cursor::new(file), rate).unwrap();
            assert_eq!(reader.channels(), channels);
            assert_eq!(reader.tags().get("title"), Some("Whiplash"));
            assert!(reader.tags().vendor.starts_with("opus-tracer"));
            let duration = reader.duration().unwrap();
            assert_eq!(duration, samples as u64 * 48000 / rate as u64);
            let mut out = Vec::new();
            while let Some(audio) = reader.next_audio().unwrap() {
                out.extend_from_slice(audio.samples);
            }
            assert_eq!(out.len(), pcm.len(), "{rate} Hz, {channels} channels");
            if samples > 40_000 {
                let snr = snr(&pcm, &out);
                assert!(snr > 15.0, "{rate} Hz, {channels} channels: {snr}");
            }
        }
    }
}

#[test]
fn files_do_not_depend_on_the_pieces_written() {
    let pcm = speech(48000, 2, 60_000);
    let read = |piece| {
        let file = write_file(&pcm, 48000, 2, piece);
        let mut reader = OggOpusReader::new(&file[..]).unwrap();
        let mut out = Vec::new();
        while let Some(audio) = reader.next_audio().unwrap() {
            out.extend_from_slice(audio.samples);
        }
        out
    };
    let whole = read(60_000);
    assert!(read(1) == whole && read(960) == whole && read(5000) == whole);
}

#[test]
fn invalid_input_is_refused() {
    let new = |rate, channels| Encoder::new(rate, channels, Application::Audio, options(64_000));
    assert!(matches!(
        new(44100, 2),
        Err(Error::UnsupportedSampleRate(44100))
    ));
    assert!(matches!(new(48000, 3), Err(Error::InvalidChannelLayout)));
    assert!(matches!(new(48000, 0), Err(Error::InvalidChannelLayout)));
    let mut encoder = new(48000, 2).unwrap();
    let mut out = [0; MAX_PACKET_BYTES];
    for samples in [0, 100, 121, 360, 959, 6720] {
        let result = encoder.encode(&vec![0.0; 2 * samples], &mut out);
        assert!(matches!(result, Err(Error::InvalidFrameSize)), "{samples}");
    }
    let result = encoder.encode(&[0.0; 1919], &mut out);
    assert!(matches!(result, Err(Error::InvalidFrameSize)));
    let result = encoder.encode(&[0.0; 1920], &mut []);
    assert!(matches!(result, Err(Error::OutputTooSmall)));
    for (layout, channels) in [
        (ChannelLayout::Surround, 9),
        (ChannelLayout::Ambisonics, 5),
        (ChannelLayout::Discrete, 0),
        (ChannelLayout::Discrete, 256),
    ] {
        let options = EncoderOptions::default();
        let result = MultistreamEncoder::new(48000, channels, layout, Application::Audio, options);
        assert!(matches!(result, Err(Error::InvalidChannelLayout)));
    }
}

#[test]
fn settings_out_of_range_are_corrected() {
    let mut wild = options(0);
    wild.complexity = 200;
    wild.packet_loss = 200;
    wild.coded_channels = Some(9);
    let pcm = tones(48000, 6, 960, 60.0);
    let mut out = vec![0; 4 * MAX_PACKET_BYTES];
    for (given, used) in [(0, 8), (24, 24), (32, 24), (255, 24)] {
        wild.lsb_depth = given;
        let (layout, application) = (ChannelLayout::Surround, Application::Audio);
        let mut encoder =
            MultistreamEncoder::new(48000, 6, layout, application, wild.clone()).unwrap();
        let o = encoder.options();
        assert_eq!((o.lsb_depth, o.complexity), (used, 10));
        assert_eq!((o.packet_loss, o.coded_channels), (100, Some(2)));
        assert_eq!(o.bitrate, Bitrate::Bits(3000));
        encoder.encode(&pcm, &mut out).unwrap();
    }

    // A file must not come out silent.
    let mut deep = options(96_000);
    deep.lsb_depth = 32;
    let pcm = tones(48000, 2, 48_000, 440.0);
    let tags = OpusTags::default();
    let mut writer =
        OggOpusWriter::new(Vec::new(), 48000, 2, Application::Audio, deep, &tags).unwrap();
    writer.write(&pcm).unwrap();
    let mut reader = OggOpusReader::new(Cursor::new(writer.finish().unwrap())).unwrap();
    let mut decoded = Vec::new();
    while let Some(audio) = reader.next_audio().unwrap() {
        decoded.extend_from_slice(audio.samples);
    }
    assert!(snr(&pcm, &decoded) > 15.0);
}

#[test]
fn strange_samples_and_small_outputs_never_panic() {
    let mut random = random(3);
    let mut out = [0; MAX_PACKET_BYTES];
    let mut pcm = [0f32; 2 * MAX_SAMPLES_PER_PACKET];
    for application in [Application::Voip, Application::Audio, Application::LowDelay] {
        for rate in [8000, 16000, 48000] {
            let mut encoder = Encoder::new(rate, 2, application, options(6000)).unwrap();
            let mut decoder = Decoder::new(rate, 2).unwrap();
            for _ in 0..150 {
                let units = [1, 2, 4, 8, 16, 24, 32, 40, 48][random(9)];
                let len = 2 * rate as usize / 400 * units;
                let mut input = speech(rate, 2, len / 2);
                let kind = random(8);
                for v in &mut input {
                    match kind {
                        0 if random(50) == 0 => *v = f32::NAN,
                        1 if random(50) == 0 => *v = f32::INFINITY,
                        2 => *v = f32::MAX * (random(3) as f32 - 1.0),
                        3 => *v = [-1.0, 1.0][random(2)],
                        4 => *v *= 1e-38,
                        5 => *v *= 1e6,
                        6 => *v = 1.0,
                        _ => {}
                    }
                }
                let mut o = options(500 + random(200_000) as u32);
                o.rate_control = [RateControl::Variable, RateControl::Constant][random(2)];
                o.complexity = random(11) as u8;
                o.dtx = random(3) == 0;
                encoder.set_options(o);
                let size = [random(12), random(100), MAX_PACKET_BYTES][random(3)];
                if let Ok(n) = encoder.encode(&input, &mut out[..size]) {
                    assert!(n > 0 && n <= size);
                    assert_eq!(decoder.decode(&out[..n], &mut pcm).unwrap(), len / 2);
                }
            }
        }
    }
}

#[test]
fn tuning_changes_packets_and_survives_a_reset() {
    let pcm = speech(48000, 2, 48000);
    let encode = |tuning: &Tuning, reset: bool| {
        let mut encoder = Encoder::new(48000, 2, Application::Audio, options(96_000)).unwrap();
        encoder.set_tuning(tuning.clone());
        if reset {
            encoder.reset();
        }
        round_trip(&mut encoder, &pcm, 960).0
    };
    let mut tuning = Tuning::default();
    let normal = encode(&tuning, false);
    for (name, value) in Tuning::default().list() {
        assert!(tuning.set(name, value));
    }
    assert_eq!(tuning, Tuning::default());
    assert!(!tuning.set("volume", 1.0));

    assert!(tuning.set("trim_high_rate", 8.0));
    let tilted = encode(&tuning, false);
    assert!(tilted != normal);
    assert!(tilted == encode(&tuning, true));
}
