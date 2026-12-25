//! Encoding of one channel's frames: parameter analysis, rate control and
//! redundancy.

use super::super::channel::{dequantize_gains, LTP_ORDER, MAX_LTP_MEM};
use super::super::indices::{Indices, PrevCoded};
use super::super::math::*;
use super::super::nlsf::{nlsf_to_lpc, Codebook, CODEBOOK_NB_MB, CODEBOOK_WB, MAX_ORDER};
use super::super::resampler::Resampler;
use super::super::tables::LTP_SCALES_Q14;
use super::super::{CondCoding, SignalType, MAX_FRAME_LENGTH, MAX_FS_KHZ, MAX_SUBFR};
use super::dsp::*;
use super::lowpass::LowPass;
use super::nsq::{Nsq, Params, OFFSETS_Q10};
use super::shape::ShapeState;
use super::vad::{Activity, Vad};
use super::write::{write_indices, write_pulses};
use super::{gains, ltp, nlsf, pitch, tables, SilkControl, MAX_SHAPE_ORDER};
use crate::range_encoder::RangeEncoder;

/// Look-ahead of the noise-shaping analysis.
pub const LA_SHAPE_MS: usize = 5;
const LA_PITCH_MS: usize = 2;
const LTP_MEM_MS: usize = 20;
const MAX_FRAMES: usize = 3;
const X_BUF: usize = MAX_LTP_MEM + MAX_FRAME_LENGTH + LA_SHAPE_MS * MAX_FS_KHZ;

/// Unquantized parameters of the frame being encoded.
#[derive(Clone, Default)]
pub struct Control {
    pub gains: [f32; MAX_SUBFR],
    pub lpc_q12: [[i16; MAX_ORDER]; 2],
    pub ltp_q14: [[i16; LTP_ORDER]; MAX_SUBFR],
    pub pitch: [i32; MAX_SUBFR],
    pub shape: [[f32; MAX_SHAPE_ORDER]; MAX_SUBFR],
    pub lf_ma: [f32; MAX_SUBFR],
    pub lf_ar: [f32; MAX_SUBFR],
    pub tilt: [f32; MAX_SUBFR],
    pub harm: [f32; MAX_SUBFR],
    pub lambda: f32,
    pub input_quality: f32,
    pub coding_quality: f32,
    pub pred_gain: f32,
    pub ltp_pred_gain_db: f32,
    residual_energy: [f32; MAX_SUBFR],
    unquantized_gains_q16: [i32; MAX_SUBFR],
    prev_gain_index: i32,
}

#[derive(Clone)]
pub struct ChannelEncoder {
    // Layout, set by the control logic.
    pub fs_khz: usize,
    pub api_khz: usize,
    pub nb_subfr: usize,
    pub frames_per_packet: usize,
    pub packet_ms: usize,
    pub subfr_length: usize,
    pub frame_length: usize,
    pub ltp_mem: usize,
    order: usize,

    // Effort, set by the complexity.
    pitch_complexity: usize,
    pitch_threshold: f32,
    pitch_order: usize,
    pub shape_order: usize,
    pub la_shape: usize,
    pub shape_window: usize,
    states: usize,
    interpolate_nlsf: bool,
    nlsf_survivors: usize,
    pub warping_q16: i32,

    // Settings.
    pub cbr: bool,
    pub dtx: bool,
    pub loss_perc: i32,
    pub snr_db_q7: i32,
    pub allow_bandwidth_switch: bool,
    lbrr_enabled: bool,
    lbrr_gain_increase: i32,
    pub configured: bool,

    // Input.
    pub resampler: Resampler,
    /// Samples at the internal rate, after two of history.
    pub input: [i16; MAX_FRAME_LENGTH + 2],
    pub input_len: usize,
    pub x_buf: [f32; X_BUF],
    pub low_pass: LowPass,

    // Voice activity.
    vad: Vad,
    pub activity: Activity,
    pub vad_flags: [bool; MAX_FRAMES],
    silent_frames: i32,
    pub in_dtx: bool,

    // Coding state.
    pub frames_encoded: usize,
    frame_counter: i32,
    pub first_frame: bool,
    pub indices: Indices,
    pub prev_signal_type: SignalType,
    pub prev_lag: i32,
    prev_nlsf: [i16; MAX_ORDER],
    pub ltp_corr: f32,
    sum_log_gain_q7: i32,
    pub shape: ShapeState,
    nsq: Nsq,
    prev_coded: PrevCoded,
    /// Pitch-tracking high-pass cutoff on a log scale.
    pub high_pass_q15: i32,

    // Redundancy for the next packet.
    pub lbrr_flags: [bool; MAX_FRAMES],
    pub has_lbrr: bool,
    lbrr_prev_gain_index: i32,
    lbrr_indices: [Indices; MAX_FRAMES],
    lbrr_pulses: [[i8; MAX_FRAME_LENGTH]; MAX_FRAMES],
}

/// Snapshot of what coding a frame changes, for the rate control loop.
#[derive(Clone)]
struct Attempt {
    enc: RangeEncoder,
    nsq: Nsq,
}

impl ChannelEncoder {
    pub fn new() -> Self {
        ChannelEncoder {
            fs_khz: 0,
            api_khz: 0,
            nb_subfr: 0,
            frames_per_packet: 0,
            packet_ms: 0,
            subfr_length: 0,
            frame_length: 0,
            ltp_mem: 0,
            order: 0,
            pitch_complexity: 0,
            pitch_threshold: 0.0,
            pitch_order: 0,
            shape_order: 0,
            la_shape: 0,
            shape_window: 0,
            states: 0,
            interpolate_nlsf: false,
            nlsf_survivors: 0,
            warping_q16: 0,
            cbr: false,
            dtx: false,
            loss_perc: 0,
            snr_db_q7: 0,
            allow_bandwidth_switch: false,
            lbrr_enabled: false,
            lbrr_gain_increase: 0,
            configured: false,
            resampler: Resampler::for_encoder(8, 8),
            input: [0; MAX_FRAME_LENGTH + 2],
            input_len: 0,
            x_buf: [0.0; X_BUF],
            low_pass: LowPass::default(),
            vad: Vad::new(),
            activity: Activity::default(),
            vad_flags: [false; MAX_FRAMES],
            silent_frames: 0,
            in_dtx: false,
            frames_encoded: 0,
            frame_counter: 0,
            first_frame: true,
            indices: Indices::default(),
            prev_signal_type: SignalType::Inactive,
            prev_lag: 0,
            prev_nlsf: [0; MAX_ORDER],
            ltp_corr: 0.0,
            sum_log_gain_q7: 0,
            shape: ShapeState::default(),
            nsq: Nsq::new(),
            prev_coded: PrevCoded::default(),
            high_pass_q15: (lin2log(60 << 16) - (16 << 7)) << 8,
            lbrr_flags: [false; MAX_FRAMES],
            has_lbrr: false,
            lbrr_prev_gain_index: 0,
            lbrr_indices: [Indices::default(); MAX_FRAMES],
            lbrr_pulses: [[0; MAX_FRAME_LENGTH]; MAX_FRAMES],
        }
    }

    fn codebook(&self) -> &'static Codebook {
        if self.fs_khz == 16 {
            &CODEBOOK_WB
        } else {
            &CODEBOOK_NB_MB
        }
    }

    /// Applies the settings at the start of a packet. `forced_khz` is the
    /// rate of the other channel, if that has been decided.
    pub fn configure(&mut self, c: &mut SilkControl, forced_khz: Option<usize>) {
        self.dtx = c.dtx;
        self.cbr = c.cbr;
        let prev_api_khz = core::mem::replace(&mut self.api_khz, c.api_khz);
        if self.configured {
            // Only the outer rate may change within a packet.
            if self.api_khz != prev_api_khz && self.fs_khz > 0 {
                self.set_resampler(self.fs_khz, prev_api_khz);
            }
            return;
        }
        let chosen = self.choose_rate(c);
        let fs_khz = forced_khz.unwrap_or(chosen);
        self.set_resampler(fs_khz, prev_api_khz);
        self.set_layout(fs_khz, c.packet_ms);
        self.set_complexity(c.complexity);
        self.loss_perc = c.loss_perc;

        let had_lbrr = core::mem::replace(&mut self.lbrr_enabled, c.lbrr);
        if c.lbrr {
            self.lbrr_gain_increase = if had_lbrr {
                (7 - smulwb(self.loss_perc, 13107)).max(3)
            } else {
                7
            };
        }
        self.configured = true;
    }

    /// Internal rate for the next packet. Changes go through a low-pass
    /// transition, or happen when the caller can hide them.
    fn choose_rate(&mut self, c: &mut SilkControl) -> usize {
        let khz = if self.fs_khz == 0 {
            self.low_pass.saved_khz
        } else {
            self.fs_khz
        };
        if khz == 0 {
            return c.desired_khz.min(self.api_khz);
        }
        if khz > self.api_khz || khz > c.max_khz || khz < c.min_khz {
            return self.api_khz.min(c.max_khz).max(c.min_khz);
        }
        let lp = &mut self.low_pass;
        if lp.at_end() {
            lp.mode = 0;
        }
        if !(self.allow_bandwidth_switch || c.can_switch) {
            return khz;
        }
        let reserve = c.max_bits * 5 / (c.packet_ms as i32 + 5);
        if khz > c.desired_khz {
            if lp.mode == 0 {
                lp.start_down();
            }
            if c.can_switch {
                lp.mode = 0;
                return if khz == 16 { 12 } else { 8 };
            }
            if lp.at_start() {
                // Leave room for the redundancy that hides the switch.
                c.switch_ready = true;
                c.max_bits -= reserve;
            } else {
                lp.mode = -2;
            }
        } else if khz < c.desired_khz {
            if c.can_switch {
                lp.start_up();
                lp.mode = 1;
                return if khz == 8 { 12 } else { 16 };
            }
            if lp.mode == 0 {
                c.switch_ready = true;
                c.max_bits -= reserve;
            } else {
                lp.mode = 1;
            }
        } else if lp.mode < 0 {
            lp.mode = 1;
        }
        khz
    }

    fn set_resampler(&mut self, fs_khz: usize, prev_api_khz: usize) {
        if self.fs_khz == fs_khz && prev_api_khz == self.api_khz {
            return;
        }
        self.resampler = Resampler::for_encoder(self.api_khz, fs_khz);
        if self.fs_khz == 0 {
            return;
        }
        // Convert the buffered signal by way of the outer rate.
        let ms = self.nb_subfr * 10 + LA_SHAPE_MS;
        let old: Vec<i16> = self.x_buf[..ms * self.fs_khz]
            .iter()
            .map(|&x| sat16(round(x)))
            .collect();
        let mut outer = vec![0i16; ms * self.api_khz];
        Resampler::new(self.fs_khz, self.api_khz).process(&mut outer, &old);
        let mut new = vec![0i16; ms * fs_khz];
        self.resampler.process(&mut new, &outer);
        for (x, n) in self.x_buf.iter_mut().zip(new) {
            *x = n as f32;
        }
    }

    fn set_layout(&mut self, fs_khz: usize, packet_ms: usize) {
        if packet_ms != self.packet_ms {
            self.packet_ms = packet_ms;
            self.frames_per_packet = packet_ms.div_ceil(20);
            self.nb_subfr = if packet_ms == 10 { 2 } else { MAX_SUBFR };
        }
        if fs_khz != self.fs_khz {
            self.clear_history();
            self.input_len = 0;
            self.frames_encoded = 0;
            self.fs_khz = fs_khz;
            self.order = if fs_khz == 16 { 16 } else { 10 };
        }
        self.subfr_length = 5 * fs_khz;
        self.frame_length = self.subfr_length * self.nb_subfr;
        self.ltp_mem = LTP_MEM_MS * fs_khz;
    }

    /// Forgets the coded signal, as after a gap.
    pub fn clear_history(&mut self) {
        self.shape = ShapeState::default();
        self.shape.last_gain_index = 10;
        self.nsq = Nsq::new();
        self.prev_nlsf = [0; MAX_ORDER];
        self.low_pass.clear();
        self.prev_lag = 100;
        self.prev_signal_type = SignalType::Inactive;
        self.first_frame = true;
    }

    fn set_complexity(&mut self, complexity: i32) {
        let fs = self.fs_khz;
        let warping = fs as i32 * 983; // 0.015 per kHz
        let (pitch, thr_q16, pitch_order, shape_order, la_ms, states, interp, survivors, warp) =
            match complexity {
                ..=0 => (0, 52429, 6, 12, 3, 1, false, 2, 0),
                1 => (1, 49807, 8, 14, 5, 1, false, 3, 0),
                2 => (0, 52429, 6, 12, 3, 2, false, 2, 0),
                3 => (1, 49807, 8, 14, 5, 2, false, 4, 0),
                4 | 5 => (1, 48497, 10, 16, 5, 2, true, 6, warping),
                6 | 7 => (1, 47186, 12, 20, 5, 3, true, 8, warping),
                _ => (2, 45875, 16, 24, 5, 4, true, 16, warping),
            };
        self.pitch_complexity = pitch;
        self.pitch_threshold = thr_q16 as f32 / 65536.0;
        self.pitch_order = self.order.min(pitch_order);
        self.shape_order = shape_order;
        self.la_shape = la_ms * fs;
        self.shape_window = 5 * fs + 2 * self.la_shape;
        self.states = states;
        self.interpolate_nlsf = interp;
        self.nlsf_survivors = survivors;
        self.warping_q16 = warp;
    }

    /// Sets the quality target for a bitrate.
    pub fn set_rate(&mut self, mut rate: i32) {
        if self.nb_subfr == 2 {
            rate -= 2000 + self.fs_khz as i32 / 16;
        }
        let table: &[u8] = match self.fs_khz {
            8 => &tables::TARGET_RATE_NB,
            12 => &tables::TARGET_RATE_MB,
            _ => &tables::TARGET_RATE_WB,
        };
        let id = ((rate + 200) / 400 - 10).min(table.len() as i32 - 1);
        self.snr_db_q7 = if id <= 0 {
            0
        } else {
            table[id as usize] as i32 * 21
        };
    }

    /// Voice activity of the buffered frame, and with it discontinuous
    /// transmission. `silence` overrules the detector.
    pub fn detect_activity(&mut self, silence: bool) {
        const THRESHOLD_Q8: i32 = 13; // 0.05
        const FRAMES_BEFORE_DTX: i32 = 10;
        const MAX_CONSECUTIVE_DTX: i32 = 20;
        self.activity = self
            .vad
            .analyze(&self.input[1..=self.frame_length], self.fs_khz);
        let speech = &mut self.activity.speech_q8;
        if silence && *speech >= THRESHOLD_Q8 {
            *speech = THRESHOLD_Q8 - 1;
        }
        let active = *speech >= THRESHOLD_Q8;
        self.vad_flags[self.frames_encoded] = active;
        if active {
            self.silent_frames = 0;
            self.in_dtx = false;
            self.indices.signal_type = SignalType::Unvoiced;
        } else {
            self.indices.signal_type = SignalType::Inactive;
            self.silent_frames += 1;
            if self.silent_frames <= FRAMES_BEFORE_DTX {
                self.in_dtx = false;
            } else if self.silent_frames > MAX_CONSECUTIVE_DTX + FRAMES_BEFORE_DTX {
                self.silent_frames = FRAMES_BEFORE_DTX;
                self.in_dtx = false;
            }
        }
    }

    /// Moves the high-pass cutoff towards the pitch frequency.
    pub fn track_high_pass(&mut self) {
        if self.prev_signal_type != SignalType::Voiced {
            return;
        }
        let pitch_hz_q16 = ((self.fs_khz as i32 * 1000) << 16) / self.prev_lag;
        let mut log_q7 = lin2log(pitch_hz_q16) - (16 << 7);
        let quality = self.activity.quality_q15[0];
        let above = log_q7 - (lin2log(60 << 16) - (16 << 7));
        log_q7 = smlawb(log_q7, smulwb(-quality << 2, quality), above);
        let mut delta = log_q7 - (self.high_pass_q15 >> 8);
        if delta < 0 {
            delta *= 3;
        }
        let delta = delta.clamp(-51, 51);
        let step = smulbb(self.activity.speech_q8, delta);
        self.high_pass_q15 =
            smlawb(self.high_pass_q15, step, 6554).clamp(lin2log(60) << 8, lin2log(100) << 8);
    }

    /// Moves the buffered input into the analysis buffer.
    fn take_input(&mut self) {
        let n = self.frame_length;
        self.low_pass.process(&mut self.input[1..=n]);
        let at = self.ltp_mem + LA_SHAPE_MS * self.fs_khz;
        let x = &mut self.x_buf[at..at + n];
        for (x, &i) in x.iter_mut().zip(&self.input[1..]) {
            *x = i as f32;
        }
        // A tiny signal avoids denormals.
        for i in 0..8 {
            x[i * (n >> 3)] += (1 - (i as i32 & 2)) as f32 * 1e-6;
        }
    }

    /// Runs a frame through the input filters without coding it.
    pub fn prefill_frame(&mut self) {
        self.frame_counter = self.frame_counter.wrapping_add(1);
        self.take_input();
        self.advance();
    }

    fn advance(&mut self) {
        let keep = self.ltp_mem + LA_SHAPE_MS * self.fs_khz;
        let n = self.frame_length;
        self.x_buf.copy_within(n..n + keep, 0);
    }

    pub fn write_redundancy(&mut self, enc: &mut RangeEncoder, frame: usize) {
        let cond = if frame > 0 && self.lbrr_flags[frame - 1] {
            CondCoding::Conditional
        } else {
            CondCoding::Independent
        };
        let ix = self.lbrr_indices[frame];
        self.write_side_info(enc, &ix, true, cond);
        let pulses = &self.lbrr_pulses[frame][..self.frame_length];
        write_pulses(enc, pulses, ix.signal_type, ix.quant_offset);
    }

    fn write_side_info(
        &mut self,
        enc: &mut RangeEncoder,
        ix: &Indices,
        redundant: bool,
        cond: CondCoding,
    ) {
        let cb = self.codebook();
        let (fs, nb) = (self.fs_khz, self.nb_subfr);
        write_indices(enc, &mut self.prev_coded, cb, fs, nb, ix, redundant, cond);
    }

    fn write_frame(&mut self, enc: &mut RangeEncoder, pulses: &[i8], cond: CondCoding) -> i32 {
        let ix = self.indices;
        self.write_side_info(enc, &ix, false, cond);
        write_pulses(enc, pulses, ix.signal_type, ix.quant_offset);
        enc.tell()
    }

    /// Encodes one frame in at most `max_bits`, counted from the start of the
    /// packet, or close to that many if `cbr`.
    pub fn encode_frame(
        &mut self,
        enc: &mut RangeEncoder,
        cond: CondCoding,
        max_bits: i32,
        cbr: bool,
    ) {
        self.indices.seed = self.frame_counter & 3;
        self.frame_counter = self.frame_counter.wrapping_add(1);
        self.take_input();

        let mut ctrl = Control::default();
        let mut res = [0f32; 2 * MAX_FRAME_LENGTH + LA_PITCH_MS * MAX_FS_KHZ];
        self.find_pitch(&mut ctrl, &mut res);
        self.analyze_shape(&mut ctrl, &res[self.ltp_mem..]);
        self.find_prediction(&mut ctrl, &res, cond);
        self.quantize_gains(&mut ctrl, cond);
        self.encode_redundancy(&mut ctrl, cond);
        self.fit_rate(enc, &mut ctrl, cond, max_bits, cbr);

        self.advance();
        self.prev_lag = ctrl.pitch[self.nb_subfr - 1];
        self.prev_signal_type = self.indices.signal_type;
        self.first_frame = false;
    }

    /// Whitens the signal into `res`, history included, and searches its
    /// pitch, which also settles whether the frame is voiced.
    fn find_pitch(&mut self, ctrl: &mut Control, res: &mut [f32]) {
        let la = LA_PITCH_MS * self.fs_khz;
        let len = self.ltp_mem + self.frame_length + la;
        let x = &self.x_buf[..len];
        let win = if self.nb_subfr == MAX_SUBFR { 24 } else { 14 } * self.fs_khz;
        let recent = &x[len - win..];
        let mut w = [0f32; 24 * MAX_FS_KHZ];
        let w = &mut w[..win];
        w.copy_from_slice(recent);
        sine_window(&mut w[..la], &recent[..la], true);
        sine_window(&mut w[win - la..], &recent[win - la..], false);

        let order = self.pitch_order;
        let mut ac = [0f32; MAX_ORDER + 1];
        autocorr(&mut ac[..=order], w);
        ac[0] += ac[0] * 1e-3 + 1.0;
        let mut rc = [0f32; MAX_ORDER];
        let nrg = schur(&mut rc[..order], &ac[..=order]);
        ctrl.pred_gain = ac[0] / nrg.max(1.0);
        let mut a = [0f32; MAX_ORDER];
        let a = &mut a[..order];
        reflection_to_lpc(a, &rc[..order]);
        bwexpand(a, 0.99);
        lpc_residual(res, a, x);

        self.indices.lag = 0;
        self.indices.contour = 0;
        if self.indices.signal_type == SignalType::Inactive || self.first_frame {
            self.ltp_corr = 0.0;
            return;
        }
        let mut threshold = 0.6f32;
        threshold -= 0.004 * order as f32;
        threshold -= 0.1 * self.activity.speech_q8 as f32 * (1.0 / 256.0);
        threshold -= 0.15 * (self.prev_signal_type == SignalType::Voiced) as i32 as f32;
        threshold -= 0.1 * self.activity.tilt_q15 as f32 * (1.0 / 32768.0);
        let search = pitch::Search {
            fs_khz: self.fs_khz,
            nb_subfr: self.nb_subfr,
            complexity: self.pitch_complexity,
            threshold_coarse: self.pitch_threshold,
            threshold,
        };
        let found = pitch::analyze(res, &search, self.prev_lag, &mut self.ltp_corr);
        self.indices.signal_type = SignalType::Unvoiced;
        if let Some(p) = found {
            self.indices.signal_type = SignalType::Voiced;
            self.indices.lag = p.lag_index;
            self.indices.contour = p.contour;
            ctrl.pitch = p.lags;
        }
    }

    /// Estimates and quantizes the long- and short-term predictors.
    fn find_prediction(&mut self, ctrl: &mut Control, res: &[f32], cond: CondCoding) {
        let nb = self.nb_subfr;
        let len = self.subfr_length;
        let order = self.order;
        let start = self.ltp_mem - order;
        let mut pre = [0f32; MAX_SUBFR * MAX_ORDER + MAX_FRAME_LENGTH];
        let pre = &mut pre[..nb * (len + order)];

        if self.indices.signal_type == SignalType::Voiced {
            let eqs: [ltp::Normal; MAX_SUBFR] = core::array::from_fn(|k| {
                if k < nb {
                    let at = self.ltp_mem + k * len;
                    ltp::correlate(res, at, len, ctrl.pitch[k] as usize)
                } else {
                    ltp::Normal::default()
                }
            });
            let q = ltp::quantize(&eqs[..nb], len, &mut self.sum_log_gain_q7);
            self.indices.periodicity = q.periodicity;
            self.indices.ltp = q.index;
            ctrl.ltp_q14 = q.taps_q14;
            ctrl.ltp_pred_gain_db = q.pred_gain_db;
            self.choose_ltp_scale(ctrl, cond);
            for (k, out) in pre.chunks_exact_mut(len + order).enumerate() {
                let taps = ctrl.ltp_q14[k].map(|t| t as f32 * (1.0 / 16384.0));
                let lag = ctrl.pitch[k] as usize;
                let inv_gain = 1.0 / ctrl.gains[k];
                ltp::residual(out, &self.x_buf, start + k * len, lag, &taps, inv_gain);
            }
        } else {
            for (k, out) in pre.chunks_exact_mut(len + order).enumerate() {
                let inv_gain = 1.0 / ctrl.gains[k];
                for (o, &x) in out.iter_mut().zip(&self.x_buf[start + k * len..]) {
                    *o = inv_gain * x;
                }
            }
            self.sum_log_gain_q7 = 0;
        }

        let min_inv_gain = if self.first_frame {
            1.0 / 1e2
        } else {
            let g = 2f64.powf((ctrl.ltp_pred_gain_db / 3.0) as f64) as f32 / 1e4;
            g / (0.25 + 0.75 * ctrl.coding_quality)
        };
        let mut nlsf = self.find_lpc(pre, min_inv_gain);
        self.quantize_nlsf(ctrl, &mut nlsf);

        for (half, x) in pre.chunks_exact(2 * (len + order)).enumerate() {
            let a = ctrl.lpc_q12[half].map(|a| a as f32 * (1.0 / 4096.0));
            let mut r = [0f32; MAX_FRAME_LENGTH / 2 + 2 * MAX_ORDER];
            let r = &mut r[..x.len()];
            lpc_residual(r, &a[..order], x);
            for (i, r) in r.chunks_exact(len + order).enumerate() {
                let k = 2 * half + i;
                let g2 = ctrl.gains[k] * ctrl.gains[k];
                ctrl.residual_energy[k] = (g2 as f64 * energy(&r[order..])) as f32;
            }
        }
        self.prev_nlsf = nlsf;
    }

    /// Weakens the prediction from the previous packet if that may get lost.
    fn choose_ltp_scale(&mut self, ctrl: &Control, cond: CondCoding) {
        self.indices.ltp_scale = 0;
        if cond != CondCoding::Independent {
            return;
        }
        let mut loss = self.loss_perc * self.frames_per_packet as i32;
        if self.has_lbrr {
            loss = 2 + smulbb(loss, loss) / 100;
        }
        let risk = smulbb(ctrl.ltp_pred_gain_db as i32, loss);
        for limit in [2900, 3900] {
            self.indices.ltp_scale += (risk > log2lin(limit - self.snr_db_q7)) as usize;
        }
    }

    /// Finds the LPC filter of the frame as LSFs, and whether its first half
    /// is better served by interpolating from the previous frame.
    fn find_lpc(&mut self, x: &[f32], min_inv_gain: f32) -> [i16; MAX_ORDER] {
        let nb = self.nb_subfr;
        let order = self.order;
        let len = self.subfr_length + order;
        let mut nlsf = [0i16; MAX_ORDER];
        let mut a = [0f32; MAX_ORDER];
        let a = &mut a[..order];
        self.indices.nlsf_interp_q2 = 4;
        let mut nrg = burg(a, x, min_inv_gain, nb);
        if self.interpolate_nlsf && !self.first_frame && nb == MAX_SUBFR {
            let mut half = [0f32; MAX_ORDER];
            let half = &mut half[..order];
            nrg -= burg(half, &x[2 * len..], min_inv_gain, 2);
            nlsf::from_lpc(&mut nlsf[..order], half);
            let mut prev = f32::MAX;
            for k in (0..4).rev() {
                let mut mixed = [0i16; MAX_ORDER];
                nlsf::interpolate(&mut mixed, &self.prev_nlsf, &nlsf, k);
                let mut a_q12 = [0i16; MAX_ORDER];
                nlsf_to_lpc(&mixed[..order], &mut a_q12);
                let a = a_q12.map(|a| a as f32 * (1.0 / 4096.0));
                let mut r = [0f32; MAX_FRAME_LENGTH / 2 + 2 * MAX_ORDER];
                let r = &mut r[..2 * len];
                lpc_residual(r, &a[..order], &x[..2 * len]);
                let e = (energy(&r[order..len]) + energy(&r[len + order..])) as f32;
                if e < nrg {
                    nrg = e;
                    self.indices.nlsf_interp_q2 = k;
                } else if e > prev {
                    break;
                }
                prev = e;
            }
        }
        if self.indices.nlsf_interp_q2 == 4 {
            nlsf::from_lpc(&mut nlsf[..order], a);
        }
        nlsf
    }

    fn quantize_nlsf(&mut self, ctrl: &mut Control, nlsf: &mut [i16; MAX_ORDER]) {
        let order = self.order;
        let factor = self.indices.nlsf_interp_q2;
        let mut mu_q20 = smlawb(3146, -268_434, self.activity.speech_q8);
        if self.nb_subfr == 2 {
            mu_q20 += mu_q20 >> 1;
        }
        let mut w = [0i16; MAX_ORDER];
        nlsf::weights(&mut w, &nlsf[..order]);
        let mut mixed = [0i16; MAX_ORDER];
        if factor < 4 {
            nlsf::interpolate(&mut mixed, &self.prev_nlsf, nlsf, factor);
            let mut w0 = [0i16; MAX_ORDER];
            nlsf::weights(&mut w0, &mixed[..order]);
            let sqr_q15 = (factor * factor) << 11;
            for (w, w0) in w.iter_mut().zip(w0) {
                *w = (*w >> 1).wrapping_add((smulbb(w0 as i32, sqr_q15) >> 16) as i16);
            }
        }
        let voiced = self.indices.signal_type == SignalType::Voiced;
        let cb = self.codebook();
        self.indices.nlsf = nlsf::encode(cb, nlsf, &w, mu_q20, self.nlsf_survivors, voiced);
        nlsf_to_lpc(&nlsf[..order], &mut ctrl.lpc_q12[1]);
        ctrl.lpc_q12[0] = ctrl.lpc_q12[1];
        if factor < 4 {
            nlsf::interpolate(&mut mixed, &self.prev_nlsf, nlsf, factor);
            nlsf_to_lpc(&mixed[..order], &mut ctrl.lpc_q12[0]);
        }
    }

    fn quantize_gains(&mut self, ctrl: &mut Control, cond: CondCoding) {
        let nb = self.nb_subfr;
        let voiced = self.indices.signal_type == SignalType::Voiced;
        if voiced {
            let s = 1.0 - 0.5 * sigmoid(0.25 * (ctrl.ltp_pred_gain_db - 12.0));
            for g in &mut ctrl.gains[..nb] {
                *g *= s;
            }
        }
        // Do not code far below the residual's own level.
        let exp = 0.33f32 * (21.0 - self.snr_db_q7 as f32 * (1.0 / 128.0));
        let inv_max = (2f64.powf(exp as f64) / self.subfr_length as f64) as f32;
        let mut q16 = [0i32; MAX_SUBFR];
        for k in 0..nb {
            let g = ctrl.gains[k];
            let g = ((g * g + ctrl.residual_energy[k] * inv_max) as f64).sqrt() as f32;
            q16[k] = (g.min(32767.0) * 65536.0) as i32;
        }
        ctrl.unquantized_gains_q16 = q16;
        ctrl.prev_gain_index = self.shape.last_gain_index;
        let conditional = cond == CondCoding::Conditional;
        self.indices.gains =
            gains::quantize(&mut q16[..nb], &mut self.shape.last_gain_index, conditional);
        ctrl.gains = q16.map(|g| g as f32 / 65536.0);

        let tilt = self.activity.tilt_q15 as f32 * (1.0 / 32768.0);
        if voiced {
            self.indices.quant_offset = (ctrl.ltp_pred_gain_db + tilt <= 1.0) as usize;
        }
        let offset = OFFSETS_Q10[voiced as usize][self.indices.quant_offset] as f32 / 1024.0;
        ctrl.lambda = 1.2
            + -0.05 * self.states as f32
            + -0.2 * self.activity.speech_q8 as f32 * (1.0 / 256.0)
            + -0.1 * ctrl.input_quality
            + -0.2 * ctrl.coding_quality
            + 0.8 * offset;
    }

    /// Converts the parameters to fixed point for the quantizer.
    fn quantizer_params(&self, ctrl: &Control, ix: &Indices) -> Params {
        let q14 = |v: f32| round(v * 16384.0);
        let voiced = ix.signal_type == SignalType::Voiced;
        Params {
            order: self.order,
            shape_order: self.shape_order,
            subfr_length: self.subfr_length,
            nb_subfr: self.nb_subfr,
            ltp_mem: self.ltp_mem,
            warping_q16: self.warping_q16,
            states: self.states,
            lpc_q12: ctrl.lpc_q12,
            ltp_q14: ctrl.ltp_q14,
            shape_q13: ctrl.shape.map(|a| a.map(|a| round(a * 8192.0) as i16)),
            harm_q14: ctrl.harm.map(q14),
            tilt_q14: ctrl.tilt.map(q14),
            lf_q14: core::array::from_fn(|k| {
                (q14(ctrl.lf_ar[k]) << 16) | (q14(ctrl.lf_ma[k]) & 0xffff)
            }),
            gains_q16: ctrl.gains.map(|g| round(g * 65536.0)),
            pitch: ctrl.pitch,
            lambda_q10: round(ctrl.lambda * 1024.0),
            ltp_scale_q14: if voiced {
                LTP_SCALES_Q14[ix.ltp_scale]
            } else {
                0
            },
        }
    }

    fn quantizer_input(&self) -> [i16; MAX_FRAME_LENGTH] {
        let x = &self.x_buf[self.ltp_mem..];
        core::array::from_fn(|i| round(x[i]) as i16)
    }

    /// Codes the frame a second time at lower quality, to be sent along with
    /// the next packet.
    fn encode_redundancy(&mut self, ctrl: &mut Control, cond: CondCoding) {
        const THRESHOLD_Q8: i32 = 77; // 0.3
        if !self.lbrr_enabled || self.activity.speech_q8 <= THRESHOLD_Q8 {
            return;
        }
        let i = self.frames_encoded;
        let nb = self.nb_subfr;
        self.lbrr_flags[i] = true;
        let mut ix = self.indices;
        if i == 0 || !self.lbrr_flags[i - 1] {
            self.lbrr_prev_gain_index = self.shape.last_gain_index;
            ix.gains[0] = (ix.gains[0] + self.lbrr_gain_increase).min(63);
        }
        let mut q16 = [0i32; MAX_SUBFR];
        let conditional = cond == CondCoding::Conditional;
        let prev = &mut self.lbrr_prev_gain_index;
        dequantize_gains(&mut q16[..nb], &ix.gains, prev, conditional);
        let gains = q16.map(|g| g as f32 * (1.0 / 65536.0));
        let gains = core::mem::replace(&mut ctrl.gains, gains);
        let params = self.quantizer_params(ctrl, &ix);
        ctrl.gains = gains;

        let x = self.quantizer_input();
        let n = self.frame_length;
        let pulses = &mut self.lbrr_pulses[i][..n];
        self.nsq.clone().quantize(&params, &mut ix, &x[..n], pulses);
        self.lbrr_indices[i] = ix;
    }

    /// Quantizes and codes the frame, adjusting the gains until it fits.
    fn fit_rate(
        &mut self,
        enc: &mut RangeEncoder,
        ctrl: &mut Control,
        cond: CondCoding,
        max_bits: i32,
        cbr: bool,
    ) {
        const MAX_ITER: usize = 6;
        let nb = self.nb_subfr;
        let n = self.frame_length;
        let conditional = cond == CondCoding::Conditional;
        let margin = if cbr { 5 } else { max_bits / 4 };
        let x = self.quantizer_input();
        let mut pulses = [0i8; MAX_FRAME_LENGTH];
        let pulses = &mut pulses[..n];

        let initial = Attempt {
            enc: enc.clone(),
            nsq: self.nsq.clone(),
        };
        let seed = self.indices.seed;
        let prev_coded = self.prev_coded;

        // Bounds on the gain multiplier: (bits, multiplier, gain indices).
        type Bound = (i32, i32, [i32; MAX_SUBFR]);
        let mut lower: Option<Bound> = None;
        let mut upper: Option<Bound> = None;
        // The last attempt that fit, with its gain index.
        let mut fallback: Option<(Attempt, i32)> = None;
        let mut mult_q8 = 1 << 8;
        let mut locked = [false; MAX_SUBFR];
        let mut best_mult = [0i32; MAX_SUBFR];
        let mut best_sum = [0i32; MAX_SUBFR];

        for iter in 0..=MAX_ITER {
            let ids = self.indices.gains;
            let same = |b: &Option<Bound>| b.filter(|b| b.2[..nb] == ids[..nb]).map(|b| b.0);
            let mut bits;
            if let Some(b) = same(&lower).or(same(&upper)) {
                bits = b;
            } else {
                if iter > 0 {
                    *enc = initial.enc.clone();
                    self.nsq = initial.nsq.clone();
                    self.indices.seed = seed;
                    self.prev_coded = prev_coded;
                }
                let params = self.quantizer_params(ctrl, &self.indices);
                self.nsq
                    .quantize(&params, &mut self.indices, &x[..n], pulses);
                let last_chance = iter == MAX_ITER && lower.is_none();
                bits = self.write_frame(enc, pulses, cond);
                if last_chance && bits > max_bits {
                    // Give up on the excitation and hold the gains.
                    *enc = initial.enc.clone();
                    self.shape.last_gain_index = ctrl.prev_gain_index;
                    self.indices.gains[..nb].fill(4);
                    if !conditional {
                        self.indices.gains[0] = ctrl.prev_gain_index;
                    }
                    self.prev_coded = prev_coded;
                    pulses.fill(0);
                    bits = self.write_frame(enc, pulses, cond);
                }
                if !cbr && iter == 0 && bits <= max_bits {
                    break;
                }
            }

            if iter == MAX_ITER {
                if let Some((attempt, gain_index)) = fallback {
                    if same(&lower).is_some() || bits > max_bits {
                        *enc = attempt.enc;
                        self.nsq = attempt.nsq;
                        self.shape.last_gain_index = gain_index;
                    }
                }
                break;
            }

            if bits > max_bits {
                if lower.is_none() && iter >= 2 {
                    // Higher gains do not help enough: favour small pulses.
                    ctrl.lambda = (ctrl.lambda * 1.5).max(1.5);
                    self.indices.quant_offset = 0;
                    upper = None;
                } else {
                    upper = Some((bits, mult_q8, ids));
                }
            } else if bits < max_bits - margin {
                if same(&lower).is_none() {
                    let attempt = Attempt {
                        enc: enc.clone(),
                        nsq: self.nsq.clone(),
                    };
                    fallback = Some((attempt, self.shape.last_gain_index));
                }
                lower = Some((bits, mult_q8, ids));
            } else {
                break;
            }

            if lower.is_none() && bits > max_bits {
                // Stop raising the gain of subframes that no longer benefit.
                for (k, p) in pulses.chunks_exact(self.subfr_length).enumerate() {
                    let sum = p.iter().map(|&p| (p as i32).abs()).sum();
                    if iter == 0 || (sum < best_sum[k] && !locked[k]) {
                        best_sum[k] = sum;
                        best_mult[k] = mult_q8;
                    } else {
                        locked[k] = true;
                    }
                }
            }

            mult_q8 = match (lower, upper) {
                (Some((lo_bits, lo, _)), Some((hi_bits, hi, _))) => {
                    // Interpolate, but not too close to the ends.
                    let m = lo + (hi - lo) * (max_bits - lo_bits) / (hi_bits - lo_bits);
                    let (a, b) = (lo + ((hi - lo) >> 2), hi - ((hi - lo) >> 2));
                    let m = m as i16 as i32;
                    if m > a {
                        a
                    } else {
                        m.max(b)
                    }
                }
                _ if bits > max_bits => (mult_q8 * 3 / 2).min(1024),
                _ => (mult_q8 * 4 / 5).max(64),
            };
            let mut q16 = [0i32; MAX_SUBFR];
            for k in 0..nb {
                let m = if locked[k] { best_mult[k] } else { mult_q8 };
                q16[k] = lshift_sat32(smulwb(ctrl.unquantized_gains_q16[k], m), 8);
            }
            self.shape.last_gain_index = ctrl.prev_gain_index;
            self.indices.gains =
                gains::quantize(&mut q16[..nb], &mut self.shape.last_gain_index, conditional);
            ctrl.gains = q16.map(|g| g as f32 / 65536.0);
        }
    }
}
