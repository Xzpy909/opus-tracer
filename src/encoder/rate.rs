//! How bitrates are judged and split between the layers.

use crate::packet::{Bandwidth, Mode};
use crate::silk::math::smulwb;

pub const BANDWIDTHS: [Bandwidth; 5] = [
    Bandwidth::Narrow,
    Bandwidth::Medium,
    Bandwidth::Wide,
    Bandwidth::SuperWide,
    Bandwidth::Full,
];

/// Settings that make a bitrate go a longer or shorter way.
#[derive(Clone, Copy)]
pub struct Conditions {
    pub bitrate: i32,
    pub frame_rate: i32,
    pub vbr: bool,
    pub complexity: i32,
    pub loss: i32,
}

impl Conditions {
    /// Bitrate that gives the same quality with 20 ms frames, VBR, full
    /// complexity and no loss.
    pub fn equivalent_rate(&self, channels: i32, mode: Option<Mode>) -> i32 {
        let mut rate = self.bitrate;
        if self.frame_rate > 50 {
            rate -= (40 * channels + 20) * (self.frame_rate - 50);
        }
        if !self.vbr {
            rate -= rate / 12;
        }
        rate = rate * (90 + self.complexity) / 100;
        let loss = self.loss;
        match mode {
            Some(Mode::Celt) => {
                if self.complexity < 5 {
                    rate = rate * 9 / 10;
                }
            }
            Some(_) => {
                if self.complexity < 2 {
                    rate = rate * 4 / 5;
                }
                rate -= rate * loss / (6 * loss + 10);
            }
            None => rate -= rate * loss / (12 * loss + 20),
        }
        rate
    }
}

/// Lowest rate for each bandwidth from medium on, and hysteresis.
const VOICE_BANDWIDTHS: [(i32, i32); 4] = [(9000, 700), (9000, 700), (13500, 1000), (14000, 2000)];
const MUSIC_BANDWIDTHS: [(i32, i32); 4] = [(9000, 700), (9000, 700), (11000, 1000), (12000, 2000)];

/// Interpolates between values for music and for voice; `voice` is up to 127.
pub fn blend(voice: i32, for_music: i32, for_voice: i32) -> i32 {
    for_music + ((voice * voice * (for_voice - for_music)) >> 14)
}

/// Widest band worth coding at a rate.
pub fn choose_bandwidth(rate: i32, voice: i32, previous: Option<Bandwidth>) -> Bandwidth {
    for i in (0..4).rev() {
        let bandwidth = BANDWIDTHS[i + 1];
        let (v, m) = (VOICE_BANDWIDTHS[i], MUSIC_BANDWIDTHS[i]);
        let mut threshold = blend(voice, m.0, v.0);
        let hysteresis = blend(voice, m.1, v.1);
        if let Some(previous) = previous {
            if previous >= bandwidth {
                threshold -= hysteresis;
            } else {
                threshold += hysteresis;
            }
        }
        if rate >= threshold {
            // Medium is not worth it over wide.
            return bandwidth.max(Bandwidth::Wide);
        }
    }
    Bandwidth::Narrow
}

/// Decides whether to send redundant copies of speech frames, if need be at
/// the cost of bandwidth.
pub fn choose_fec(rate: i32, loss: i32, was_on: bool, bandwidth: &mut Bandwidth) -> bool {
    const THRESHOLDS: [i32; 5] = [12000, 14000, 16000, 20000, 22000];
    for i in (0..=*bandwidth as usize).rev() {
        let threshold = THRESHOLDS[i] + if was_on { -1000 } else { 1000 };
        if rate > smulwb(threshold * (125 - loss.min(25)), 655) {
            *bandwidth = BANDWIDTHS[i];
            return true;
        }
        if loss <= 5 {
            break;
        }
    }
    false
}

/// Share of the SILK layer in the bitrate of a hybrid frame.
pub fn silk_share(
    rate: i32,
    bandwidth: Bandwidth,
    frame_20ms: bool,
    vbr: bool,
    fec: bool,
    channels: i32,
) -> i32 {
    // Total, then SILK at 10 and 20 ms, and the same with redundancy.
    const TABLE: [[i32; 5]; 7] = [
        [0, 0, 0, 0, 0],
        [12000, 10000, 10000, 11000, 11000],
        [16000, 13500, 13500, 15000, 15000],
        [20000, 16000, 16000, 18000, 18000],
        [24000, 18000, 18000, 21000, 21000],
        [32000, 22000, 22000, 28000, 28000],
        [64000, 38000, 38000, 50000, 50000],
    ];
    let rate = rate / channels;
    let entry = 1 + frame_20ms as usize + 2 * fec as usize;
    let mut silk = match TABLE[1..].iter().position(|t| t[0] > rate) {
        None => TABLE[6][entry] + (rate - TABLE[6][0]) / 2,
        Some(i) => {
            let (lo, hi) = (TABLE[i], TABLE[i + 1]);
            (lo[entry] * (hi[0] - rate) + hi[entry] * (rate - lo[0])) / (hi[0] - lo[0])
        }
    };
    if !vbr {
        silk += 100;
    }
    if bandwidth == Bandwidth::SuperWide {
        silk += 300;
    }
    silk *= channels;
    if channels == 2 && rate >= 12000 {
        silk -= 1000;
    }
    silk
}

/// Size of the CELT frame that hides a switch between modes, 0 for none.
pub fn redundancy_bytes(max_bytes: i32, bitrate: i32, frame_rate: i32, channels: i32) -> i32 {
    let base_bits = 40 * channels + 20;
    let rate = 3 * (bitrate + base_bits * (200 - frame_rate)) / 2;
    let available = max_bytes * 8 - 2 * base_bits;
    let cap = (available * 240 / (240 + 48000 / frame_rate) + base_bits) / 8;
    let bytes = (rate / 1600).min(cap);
    if bytes > 4 + 8 * channels {
        bytes.min(257)
    } else {
        0
    }
}
