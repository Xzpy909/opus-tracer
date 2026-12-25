//! SILK, the linear-prediction layer used for speech (section 4.2 of RFC 6716).
//!
//! All arithmetic is fixed point and bit-exact.

mod channel;
mod cng;
pub mod enc;
mod indices;
pub mod math;
mod nlsf;
mod plc;
mod resampler;
mod stereo;
mod tables;

use crate::range::RangeDecoder;
use channel::{Channel, FrameContext};
use stereo::Stereo;

const MAX_FS_KHZ: usize = 16;
const MAX_SUBFR: usize = 4;
const MAX_FRAME_LENGTH: usize = 20 * MAX_FS_KHZ;

#[derive(Clone, Copy, Default, PartialEq, Eq)]
enum SignalType {
    #[default]
    Inactive,
    Unvoiced,
    Voiced,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum CondCoding {
    Independent,
    IndependentNoLtpScaling,
    Conditional,
}

/// What is available for the audio being decoded.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Loss {
    /// The packet itself.
    None,
    /// The redundant copy carried in the packet that follows.
    Fec,
    /// Nothing.
    Lost,
}

pub struct SilkParams {
    /// Coded channels.
    pub channels: usize,
    /// Internal rate: 8, 12 or 16 kHz.
    pub fs_khz: usize,
    /// Duration of the Opus frame: 10, 20, 40 or 60 ms.
    pub frame_ms: usize,
}

#[derive(Clone)]
pub struct SilkDecoder {
    api_khz: usize,
    api_channels: usize,
    ch: [Channel; 2],
    stereo: Stereo,
    channels: usize,
    prev_mid_only: bool,
}

impl SilkDecoder {
    pub fn new(api_khz: usize, api_channels: usize) -> Self {
        SilkDecoder {
            api_khz,
            api_channels,
            ch: [Channel::new(), Channel::new()],
            stereo: Stereo::default(),
            channels: 0,
            prev_mid_only: false,
        }
    }

    /// Decodes the next 10 or 20 ms into interleaved `out`, returning the
    /// number of samples per channel. `first` marks the start of a packet.
    pub fn decode(
        &mut self,
        rd: &mut RangeDecoder,
        params: &SilkParams,
        loss: Loss,
        first: bool,
        out: &mut [i16],
    ) -> usize {
        let channels = params.channels;
        if first {
            for ch in &mut self.ch[..channels] {
                ch.frames_decoded = 0;
            }
        }
        if channels > self.channels {
            self.ch[1] = Channel::new();
        }
        let stereo_to_mono =
            channels == 1 && self.channels == 2 && params.fs_khz == self.ch[0].fs_khz;
        if self.ch[0].frames_decoded == 0 {
            let (frames, nb_subfr) = match params.frame_ms {
                10 => (1, 2),
                20 => (1, 4),
                40 => (2, 4),
                _ => (3, 4),
            };
            for ch in &mut self.ch[..channels] {
                ch.frames_per_packet = frames;
                ch.configure(params.fs_khz, self.api_khz, nb_subfr);
            }
        }
        if self.api_channels == 2 && channels == 2 && self.channels == 1 {
            self.stereo.prev_pred_q13 = [0; 2];
            self.stereo.side = [0; 2];
            self.ch[1].resampler = self.ch[0].resampler.clone();
        }
        self.channels = channels;

        if loss != Loss::Lost && self.ch[0].frames_decoded == 0 {
            self.read_header(rd);
            if loss == Loss::None {
                self.skip_redundancy(rd);
            }
        }

        let frame = self.ch[0].frames_decoded;
        let mut mid_only = false;
        let mut pred_q13 = self.stereo.prev_pred_q13;
        if channels == 2 {
            let side_coded = match loss {
                Loss::None => Some(self.ch[1].vad_flags[frame]),
                Loss::Fec if self.ch[0].lbrr_flags[frame] => Some(self.ch[1].lbrr_flags[frame]),
                _ => None,
            };
            if let Some(side_coded) = side_coded {
                pred_q13 = stereo::read_pred(rd);
                if !side_coded {
                    mid_only = stereo::read_mid_only(rd);
                }
            }
            if !mid_only && self.prev_mid_only {
                self.ch[1].clear_history();
            }
        }

        let n = self.ch[0].frame_length;
        let has_side = match loss {
            Loss::None => !mid_only,
            Loss::Fec => !self.prev_mid_only || (channels == 2 && self.ch[1].lbrr_flags[frame]),
            Loss::Lost => !self.prev_mid_only,
        };
        let mut pcm = [[0i16; MAX_FRAME_LENGTH + 2]; 2];
        #[allow(clippy::needless_range_loop)]
        for c in 0..channels {
            if c == 0 || has_side {
                let cond = if frame == 0 {
                    CondCoding::Independent
                } else if loss == Loss::Fec {
                    if self.ch[c].lbrr_flags[frame - 1] {
                        CondCoding::Conditional
                    } else {
                        CondCoding::Independent
                    }
                } else if c == 1 && self.prev_mid_only {
                    CondCoding::IndependentNoLtpScaling
                } else {
                    CondCoding::Conditional
                };
                self.ch[c].decode_frame(rd, &mut pcm[c][2..], FrameContext { loss, cond });
            }
            self.ch[c].frames_decoded += 1;
        }

        let [x1, x2] = &mut pcm;
        if self.api_channels == 2 && channels == 2 {
            self.stereo.unmix(x1, x2, pred_q13, params.fs_khz, n);
        } else {
            x1[..2].copy_from_slice(&self.stereo.mid);
            self.stereo.mid.copy_from_slice(&x1[n..n + 2]);
        }

        let out_len = n / params.fs_khz * self.api_khz;
        let mut tmp = [0i16; 20 * 48];
        let tmp = &mut tmp[..out_len];
        if self.api_channels == 1 {
            self.ch[0]
                .resampler
                .process(&mut out[..out_len], &x1[1..=n]);
        } else {
            for c in 0..2 {
                if c < channels || stereo_to_mono {
                    let src = if channels == 2 && c == 1 { &*x2 } else { &*x1 };
                    self.ch[c].resampler.process(tmp, &src[1..=n]);
                }
                for (o, &t) in out[c..].iter_mut().step_by(2).zip(&*tmp) {
                    *o = t;
                }
            }
        }

        if loss == Loss::Lost {
            for ch in &mut self.ch[..channels] {
                ch.last_gain_index = 10;
            }
        } else {
            self.prev_mid_only = mid_only;
        }
        out_len
    }

    /// Voice activity and redundancy flags (4.2.3 and 4.2.4).
    fn read_header(&mut self, rd: &mut RangeDecoder) {
        let mut has_lbrr = [false; 2];
        for (ch, lbrr) in self.ch[..self.channels].iter_mut().zip(&mut has_lbrr) {
            for flag in &mut ch.vad_flags[..ch.frames_per_packet] {
                *flag = rd.bit_logp(1);
            }
            *lbrr = rd.bit_logp(1);
        }
        for (ch, lbrr) in self.ch[..self.channels].iter_mut().zip(has_lbrr) {
            ch.lbrr_flags = [false; 3];
            if lbrr {
                let bits = match ch.frames_per_packet {
                    1 => 1,
                    2 => rd.icdf(&tables::LBRR_FLAGS_2_ICDF, 8) + 1,
                    _ => rd.icdf(&tables::LBRR_FLAGS_3_ICDF, 8) + 1,
                };
                for (i, flag) in ch.lbrr_flags.iter_mut().enumerate() {
                    *flag = bits >> i & 1 != 0;
                }
            }
        }
    }

    /// Skips the redundant frames, which describe the previous packet.
    fn skip_redundancy(&mut self, rd: &mut RangeDecoder) {
        for i in 0..self.ch[0].frames_per_packet {
            for c in 0..self.channels {
                if !self.ch[c].lbrr_flags[i] {
                    continue;
                }
                if self.channels == 2 && c == 0 {
                    stereo::read_pred(rd);
                    if !self.ch[1].lbrr_flags[i] {
                        stereo::read_mid_only(rd);
                    }
                }
                let cond = if i > 0 && self.ch[c].lbrr_flags[i - 1] {
                    CondCoding::Conditional
                } else {
                    CondCoding::Independent
                };
                self.ch[c].skip_frame(rd, cond);
            }
        }
    }
}
