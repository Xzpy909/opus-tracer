//! Noise-shaping quantization of the prediction residual.
//!
//! The quantizer runs the decoder's synthesis filters sample by sample and
//! feeds the shaped quantization error back into its input.

use super::super::channel::{analyze, ltp_predict, LTP_ORDER, MAX_LTP_MEM};
use super::super::indices::Indices;
use super::super::math::*;
use super::super::nlsf::MAX_ORDER;
use super::super::{SignalType, MAX_FRAME_LENGTH, MAX_FS_KHZ, MAX_SUBFR};
use super::MAX_SHAPE_ORDER;

const BUF: usize = MAX_LTP_MEM + MAX_FRAME_LENGTH;
const MAX_SUBFR_LENGTH: usize = 5 * MAX_FS_KHZ;
/// Longest time the delayed-decision quantizer defers a choice.
const DELAY: usize = 40;
pub const MAX_STATES: usize = 4;

/// Quantization offsets in Q10 by voicing and offset type.
pub const OFFSETS_Q10: [[i32; 2]; 2] = [[100, 240], [32, 100]];

/// Quantizer memory carried between frames.
#[derive(Clone)]
pub struct Nsq {
    /// Quantized output: history, then the current frame.
    xq: [i16; BUF],
    /// Shaped quantization noise, laid out the same way.
    noise_q14: [i32; BUF],
    lpc_q14: [i32; MAX_ORDER],
    ar_q14: [i32; MAX_SHAPE_ORDER],
    lf_ar_q14: i32,
    diff_q14: i32,
    lag_prev: i32,
    prev_gain_q16: i32,
}

/// Parameters of one frame, in the fixed-point formats of the quantizer.
pub struct Params {
    pub order: usize,
    pub shape_order: usize,
    pub subfr_length: usize,
    pub nb_subfr: usize,
    pub ltp_mem: usize,
    pub warping_q16: i32,
    pub states: usize,

    pub lpc_q12: [[i16; MAX_ORDER]; 2],
    pub ltp_q14: [[i16; LTP_ORDER]; MAX_SUBFR],
    pub shape_q13: [[i16; MAX_SHAPE_ORDER]; MAX_SUBFR],
    pub harm_q14: [i32; MAX_SUBFR],
    pub tilt_q14: [i32; MAX_SUBFR],
    /// Low-frequency shaping: AR part in the high half, MA part in the low.
    pub lf_q14: [i32; MAX_SUBFR],
    pub gains_q16: [i32; MAX_SUBFR],
    pub pitch: [i32; MAX_SUBFR],
    pub lambda_q10: i32,
    pub ltp_scale_q14: i32,
}

/// Working memory for one frame.
struct Frame {
    ltp_q15: [i32; BUF],
    x_q10: [i32; MAX_SUBFR_LENGTH],
    /// Next positions in the history buffers.
    noise_at: usize,
    ltp_at: usize,
}

/// Constants of one subframe.
struct Subframe<'a> {
    voiced: bool,
    order: usize,
    lpc_q12: &'a [i16; MAX_ORDER],
    ltp_q14: &'a [i16; LTP_ORDER],
    shape_q13: &'a [i16; MAX_SHAPE_ORDER],
    shape_order: usize,
    lag: usize,
    harm_q14: i32,
    tilt_q14: i32,
    lf_q14: i32,
    gain_q16: i32,
    lambda_q10: i32,
    offset_q10: i32,
    warping_q16: i32,
}

/// The two quantization levels around `r_q10` as (level, cost) pairs, the
/// cheaper one not necessarily first.
#[inline(always)]
fn levels(r_q10: i32, offset_q10: i32, lambda_q10: i32) -> [(i32, i32); 2] {
    const ADJUST: i32 = 80;
    let q = r_q10 - offset_q10;
    let mut q0 = q >> 10;
    if lambda_q10 > 2048 {
        // Aggressive rate-distortion optimization when over budget.
        let dead = lambda_q10 / 2 - 512;
        q0 = if q > dead {
            (q - dead) >> 10
        } else if q < -dead {
            (q + dead) >> 10
        } else {
            -((q < 0) as i32)
        };
    }
    let (a, b) = if q0 > 0 {
        let a = (q0 << 10) - ADJUST + offset_q10;
        (a, a + 1024)
    } else if q0 == 0 {
        (offset_q10, offset_q10 + 1024 - ADJUST)
    } else if q0 == -1 {
        (offset_q10 - (1024 - ADJUST), offset_q10)
    } else {
        let a = (q0 << 10) + ADJUST + offset_q10;
        (a, a + 1024)
    };
    [a, b].map(|q| {
        let e = r_q10 - q;
        let rate = smulbb(q.abs(), lambda_q10);
        (q, rate.wrapping_add(smulbb(e, e)))
    })
}

#[inline(always)]
fn lpc_predict(hist: &[i32; MAX_ORDER], a_q12: &[i16; MAX_ORDER], order: usize) -> i32 {
    let mut acc = (order >> 1) as i32;
    for (&x, &a) in hist.iter().rev().zip(a_q12) {
        acc = smlawb(acc, x, a as i32);
    }
    acc
}

/// Harmonic noise shaping from the noise one pitch period back.
#[inline(always)]
fn harmonic_shape(noise: &[i32; BUF], at: usize, harm_q14: i32) -> i32 {
    let outer = noise[at + 1].saturating_add(noise[at - 1]);
    let acc = smulwb(outer, harm_q14 >> 2);
    smlawb(acc, noise[at], harm_q14 >> 1)
}

fn to_output(xq_q14: i32, gain_q10: i32) -> i16 {
    sat16(rshift_round(smulww(xq_q14, gain_q10), 8))
}

impl Nsq {
    pub fn new() -> Self {
        Nsq {
            xq: [0; BUF],
            noise_q14: [0; BUF],
            lpc_q14: [0; MAX_ORDER],
            ar_q14: [0; MAX_SHAPE_ORDER],
            lf_ar_q14: 0,
            diff_q14: 0,
            lag_prev: 100,
            prev_gain_q16: 1 << 16,
        }
    }

    /// Quantizes the frame `x` into `pulses`. May change `ix.seed`.
    pub fn quantize(&mut self, p: &Params, ix: &mut Indices, x: &[i16], pulses: &mut [i8]) {
        let voiced = ix.signal_type == SignalType::Voiced;
        let interpolated = ix.nlsf_interp_q2 < 4;
        let mut f = Frame {
            ltp_q15: [0; BUF],
            x_q10: [0; MAX_SUBFR_LENGTH],
            noise_at: p.ltp_mem,
            ltp_at: p.ltp_mem,
        };
        let mut lag = self.lag_prev;
        let mut trellis = (p.states > 1 || p.warping_q16 > 0)
            .then(|| Trellis::new(self, p, voiced, lag, ix.seed));
        let mut seed = ix.seed;

        let n = p.subfr_length;
        for (k, x) in x.chunks_exact(n).enumerate() {
            let lpc_q12 = &p.lpc_q12[(k >> 1) | !interpolated as usize];
            let start = k * n;
            let mut rewhitened = [0i16; MAX_LTP_MEM];
            let mut rewhite = None;
            if voiced {
                lag = p.pitch[k];
                if k == 0 || (k == 2 && interpolated) {
                    if let (2, Some(t)) = (k, &mut trellis) {
                        t.flush_early(self, &f, p, pulses, start);
                    }
                    // Redo the prediction residual with the new filter.
                    let from = p.ltp_mem - lag as usize - p.order - LTP_ORDER / 2;
                    for i in from + p.order..p.ltp_mem {
                        let hist = &self.xq[start + i - p.order..=start + i];
                        rewhitened[i] = analyze(hist, lpc_q12);
                    }
                    f.ltp_at = p.ltp_mem;
                    rewhite = Some(&rewhitened);
                }
            }
            self.scale(p, &mut f, &mut trellis, k, x, voiced, rewhite);
            let s = Subframe {
                voiced,
                order: p.order,
                lpc_q12,
                ltp_q14: &p.ltp_q14[k],
                shape_q13: &p.shape_q13[k],
                shape_order: p.shape_order,
                lag: lag as usize,
                harm_q14: p.harm_q14[k],
                tilt_q14: p.tilt_q14[k],
                lf_q14: p.lf_q14[k],
                gain_q16: p.gains_q16[k],
                lambda_q10: p.lambda_q10,
                offset_q10: OFFSETS_Q10[voiced as usize][ix.quant_offset],
                warping_q16: p.warping_q16,
            };
            match &mut trellis {
                Some(t) => t.run(self, &mut f, &s, pulses, start, n),
                None => self.run(&mut f, &s, &mut seed, &mut pulses[start..start + n]),
            }
        }

        if let Some(t) = trellis {
            ix.seed = t.finish(self, &f, p, pulses);
        }
        self.lag_prev = p.pitch[p.nb_subfr - 1];
        let len = n * p.nb_subfr;
        self.xq.copy_within(len..len + p.ltp_mem, 0);
        self.noise_q14.copy_within(len..len + p.ltp_mem, 0);
    }

    /// Normalizes the input by the subframe's gain and rescales the state
    /// when the gain changes.
    #[allow(clippy::too_many_arguments)]
    fn scale(
        &mut self,
        p: &Params,
        f: &mut Frame,
        trellis: &mut Option<Trellis>,
        k: usize,
        x: &[i16],
        voiced: bool,
        rewhitened: Option<&[i16; MAX_LTP_MEM]>,
    ) {
        let gain = p.gains_q16[k];
        let mut inv_q31 = inverse32_varq(gain.max(1), 47);
        let inv_q26 = rshift_round(inv_q31, 5);
        for (o, &x) in f.x_q10.iter_mut().zip(x) {
            *o = smulww(x as i32, inv_q26);
        }
        let ltp_from = f.ltp_at.saturating_sub(p.pitch[k] as usize + LTP_ORDER / 2);
        if let Some(w) = rewhitened {
            if k == 0 {
                inv_q31 = smulwb(inv_q31, p.ltp_scale_q14) << 2;
            }
            for (o, &w) in f.ltp_q15[ltp_from..f.ltp_at].iter_mut().zip(&w[ltp_from..]) {
                *o = smulwb(inv_q31, w as i32);
            }
        }
        if gain == self.prev_gain_q16 {
            return;
        }
        let adjust = div32_varq(self.prev_gain_q16, gain, 16);
        let rescale = |v: &mut [i32]| {
            for v in v {
                *v = smulww(adjust, *v);
            }
        };
        rescale(&mut self.noise_q14[f.noise_at - p.ltp_mem..f.noise_at]);
        let pending = trellis.as_ref().map_or(0, |t| t.delay);
        if voiced && rewhitened.is_none() {
            rescale(&mut f.ltp_q15[ltp_from..f.ltp_at - pending]);
        }
        if let Some(t) = trellis {
            for s in &mut t.states[..t.n_states] {
                rescale(core::slice::from_mut(&mut s.lf_ar_q14));
                rescale(core::slice::from_mut(&mut s.diff_q14));
                rescale(&mut s.lpc_q14[..MAX_ORDER]);
                rescale(&mut s.ar_q14);
                for d in &mut s.delayed {
                    d.pred_q15 = smulww(adjust, d.pred_q15);
                    d.noise_q14 = smulww(adjust, d.noise_q14);
                }
            }
        } else {
            rescale(core::slice::from_mut(&mut self.lf_ar_q14));
            rescale(core::slice::from_mut(&mut self.diff_q14));
            rescale(&mut self.lpc_q14);
            rescale(&mut self.ar_q14);
        }
        self.prev_gain_q16 = gain;
    }

    /// Plain scalar quantization of one subframe.
    fn run(&mut self, f: &mut Frame, s: &Subframe, seed: &mut i32, pulses: &mut [i8]) {
        let n = pulses.len();
        let gain_q10 = s.gain_q16 >> 6;
        let mut lpc = [0i32; MAX_SUBFR_LENGTH + MAX_ORDER];
        lpc[..MAX_ORDER].copy_from_slice(&self.lpc_q14);
        for i in 0..n {
            *seed = next_rand(*seed);
            let hist = lpc[i..i + MAX_ORDER].try_into().unwrap();
            let lpc_q10 = lpc_predict(hist, s.lpc_q12, s.order);
            let ltp_q13 = if s.voiced {
                ltp_predict(&f.ltp_q15, f.ltp_at - s.lag, s.ltp_q14)
            } else {
                0
            };

            // Short-term shaping of the past error.
            let mut ar = (s.shape_order >> 1) as i32;
            self.ar_q14[..s.shape_order].rotate_right(1);
            self.ar_q14[0] = self.diff_q14;
            for (&x, &a) in self.ar_q14[..s.shape_order].iter().zip(s.shape_q13) {
                ar = smlawb(ar, x, a as i32);
            }
            let ar_q12 = smlawb(ar << 1, self.lf_ar_q14, s.tilt_q14);
            let lf_q12 = smulwb(self.noise_q14[f.noise_at - 1], s.lf_q14);
            let lf_q12 = smlawt(lf_q12, self.lf_ar_q14, s.lf_q14);

            let pred_q12 = (lpc_q10 << 2).wrapping_sub(ar_q12).wrapping_sub(lf_q12);
            let pred_q10 = if s.lag > 0 {
                let harm = harmonic_shape(&self.noise_q14, f.noise_at - s.lag, s.harm_q14) << 1;
                let sum = ltp_q13.wrapping_sub(harm).wrapping_add(pred_q12 << 1);
                rshift_round(sum, 3)
            } else {
                rshift_round(pred_q12, 2)
            };

            let x_q10 = f.x_q10[i];
            let mut r = x_q10.wrapping_sub(pred_q10);
            if *seed < 0 {
                r = r.wrapping_neg();
            }
            let r = r.clamp(-(31 << 10), 30 << 10);
            let [a, b] = levels(r, s.offset_q10, s.lambda_q10);
            let q = if b.1 < a.1 { b.0 } else { a.0 };
            pulses[i] = rshift_round(q, 10) as i8;

            let exc = if *seed < 0 { -(q << 4) } else { q << 4 };
            let exc = exc.wrapping_add(ltp_q13 << 1);
            let xq = exc.wrapping_add(lpc_q10 << 4);
            self.xq[f.noise_at] = to_output(xq, gain_q10);
            lpc[MAX_ORDER + i] = xq;
            self.diff_q14 = xq.wrapping_sub(x_q10 << 4);
            self.lf_ar_q14 = self.diff_q14.wrapping_sub(ar_q12 << 2);
            self.noise_q14[f.noise_at] = self.lf_ar_q14.wrapping_sub(lf_q12 << 2);
            f.ltp_q15[f.ltp_at] = exc << 1;
            f.noise_at += 1;
            f.ltp_at += 1;
            *seed = seed.wrapping_add(pulses[i] as i32);
        }
        self.lpc_q14.copy_from_slice(&lpc[n..n + MAX_ORDER]);
    }
}

/// One undecided sample.
#[derive(Clone, Copy, Default)]
struct Delayed {
    seed: i32,
    q_q10: i32,
    xq_q14: i32,
    pred_q15: i32,
    noise_q14: i32,
}

/// One surviving path of the trellis.
#[derive(Clone)]
struct State {
    /// History, then the output of the current subframe.
    lpc_q14: [i32; MAX_SUBFR_LENGTH + MAX_ORDER],
    delayed: [Delayed; DELAY],
    ar_q14: [i32; MAX_SHAPE_ORDER],
    lf_ar_q14: i32,
    diff_q14: i32,
    seed: i32,
    seed_init: i32,
    cost_q10: i32,
}

/// A path extended by one candidate for the current sample.
#[derive(Clone, Copy, Default)]
struct Extension {
    q_q10: i32,
    cost_q10: i32,
    xq_q14: i32,
    lf_ar_q14: i32,
    diff_q14: i32,
    noise_q14: i32,
    exc_q14: i32,
}

/// Delayed-decision quantizer.
struct Trellis {
    states: [State; MAX_STATES],
    n_states: usize,
    /// Samples by which decisions lag.
    delay: usize,
    /// Newest entry of the `delayed` rings, which run backwards.
    head: usize,
    gains_q10: [i32; DELAY],
    /// Whether the rings hold `delay` samples of the current segment.
    filled: bool,
}

impl Trellis {
    fn new(nsq: &Nsq, p: &Params, voiced: bool, lag: i32, seed: i32) -> Self {
        let mut delay = DELAY.min(p.subfr_length) as i32;
        let margin = LTP_ORDER as i32 / 2 + 1;
        if voiced {
            for &l in &p.pitch[..p.nb_subfr] {
                delay = delay.min(l - margin);
            }
        } else if lag > 0 {
            delay = delay.min(lag - margin);
        }
        let mut lpc_q14 = [0; MAX_SUBFR_LENGTH + MAX_ORDER];
        lpc_q14[..MAX_ORDER].copy_from_slice(&nsq.lpc_q14);
        let mut delayed = [Delayed::default(); DELAY];
        delayed[0].noise_q14 = nsq.noise_q14[p.ltp_mem - 1];
        Trellis {
            states: core::array::from_fn(|k| {
                let seed = (k as i32 + seed) & 3;
                State {
                    lpc_q14,
                    delayed,
                    ar_q14: nsq.ar_q14,
                    lf_ar_q14: nsq.lf_ar_q14,
                    diff_q14: nsq.diff_q14,
                    seed,
                    seed_init: seed,
                    cost_q10: 0,
                }
            }),
            n_states: p.states,
            delay: delay as usize,
            head: 0,
            gains_q10: [0; DELAY],
            filled: false,
        }
    }

    fn winner(&self) -> usize {
        let mut best = 0;
        for k in 1..self.n_states {
            if self.states[k].cost_q10 < self.states[best].cost_q10 {
                best = k;
            }
        }
        best
    }

    /// Outputs the undecided samples of path `winner`, which end at `end`.
    fn flush(
        &self,
        winner: usize,
        nsq: &mut Nsq,
        f: &Frame,
        pulses: &mut [i8],
        end: usize,
        output: impl Fn(i32) -> i16,
    ) {
        for i in 0..self.delay {
            let d = &self.states[winner].delayed[(self.head + self.delay - 1 - i) % DELAY];
            let back = self.delay - i;
            pulses[end - back] = rshift_round(d.q_q10, 10) as i8;
            nsq.xq[f.noise_at - back] = output(d.xq_q14);
            nsq.noise_q14[f.noise_at - back] = d.noise_q14;
        }
    }

    /// Settles all samples so far, because the next subframe needs them.
    fn flush_early(&mut self, nsq: &mut Nsq, f: &Frame, p: &Params, pulses: &mut [i8], end: usize) {
        let winner = self.winner();
        for (k, s) in self.states[..self.n_states].iter_mut().enumerate() {
            if k != winner {
                s.cost_q10 = s.cost_q10.wrapping_add(i32::MAX >> 4);
            }
        }
        let gain = p.gains_q16[1];
        let output = |xq| sat16(rshift_round(smulww(xq, gain), 14));
        self.flush(winner, nsq, f, pulses, end, output);
        self.filled = false;
    }

    /// Settles the frame and returns the seed that the decoder must use.
    fn finish(self, nsq: &mut Nsq, f: &Frame, p: &Params, pulses: &mut [i8]) -> i32 {
        let winner = self.winner();
        let gain_q10 = p.gains_q16[p.nb_subfr - 1] >> 6;
        let output = |xq| to_output(xq, gain_q10);
        let end = p.subfr_length * p.nb_subfr;
        self.flush(winner, nsq, f, pulses, end, output);
        let s = &self.states[winner];
        nsq.lpc_q14.copy_from_slice(&s.lpc_q14[..MAX_ORDER]);
        nsq.ar_q14 = s.ar_q14;
        nsq.lf_ar_q14 = s.lf_ar_q14;
        nsq.diff_q14 = s.diff_q14;
        s.seed_init
    }

    fn run(
        &mut self,
        nsq: &mut Nsq,
        f: &mut Frame,
        s: &Subframe,
        pulses: &mut [i8],
        start: usize,
        n: usize,
    ) {
        let gain_q10 = s.gain_q16 >> 6;
        let mut ext = [[Extension::default(); 2]; MAX_STATES];
        for i in 0..n {
            let ltp_q14 = if s.voiced {
                ltp_predict(&f.ltp_q15, f.ltp_at - s.lag, s.ltp_q14) << 1
            } else {
                0
            };
            let harm_q14 = if s.lag > 0 {
                let harm = harmonic_shape(&nsq.noise_q14, f.noise_at - s.lag, s.harm_q14);
                ltp_q14.wrapping_sub(harm << 2)
            } else {
                0
            };
            let x_q10 = f.x_q10[i];
            for (st, ext) in self.states[..self.n_states].iter_mut().zip(&mut ext) {
                *ext = st.extend(s, i, x_q10, ltp_q14, harm_q14, self.head);
            }

            self.head = (self.head + DELAY - 1) % DELAY;
            let last = (self.head + self.delay) % DELAY;
            let winner = self.select(&mut ext, i, last);

            if self.filled || i >= self.delay {
                let d = &self.states[winner].delayed[last];
                pulses[start + i - self.delay] = rshift_round(d.q_q10, 10) as i8;
                let at = f.noise_at - self.delay;
                nsq.xq[at] = to_output(d.xq_q14, self.gains_q10[last]);
                nsq.noise_q14[at] = d.noise_q14;
                f.ltp_q15[f.ltp_at - self.delay] = d.pred_q15;
            }
            f.noise_at += 1;
            f.ltp_at += 1;

            for (st, [e, _]) in self.states[..self.n_states].iter_mut().zip(&ext) {
                st.lf_ar_q14 = e.lf_ar_q14;
                st.diff_q14 = e.diff_q14;
                st.lpc_q14[MAX_ORDER + i] = e.xq_q14;
                st.seed = st.seed.wrapping_add(rshift_round(e.q_q10, 10));
                st.delayed[self.head] = Delayed {
                    seed: st.seed,
                    q_q10: e.q_q10,
                    xq_q14: e.xq_q14,
                    pred_q15: e.exc_q14 << 1,
                    noise_q14: e.noise_q14,
                };
                st.cost_q10 = e.cost_q10;
            }
            self.gains_q10[self.head] = gain_q10;
        }
        for st in &mut self.states[..self.n_states] {
            st.lpc_q14.copy_within(n..n + MAX_ORDER, 0);
        }
        self.filled = true;
    }

    /// Picks the path whose oldest sample gets decided, then lets the best
    /// second choice replace the worst first choice if it is better.
    #[inline(always)]
    fn select(&mut self, ext: &mut [[Extension; 2]; MAX_STATES], i: usize, last: usize) -> usize {
        let ext = &mut ext[..self.n_states];
        let mut winner = 0;
        for k in 1..ext.len() {
            if ext[k][0].cost_q10 < ext[winner][0].cost_q10 {
                winner = k;
            }
        }
        // Drop paths that disagree about the sample being decided.
        let seed = self.states[winner].delayed[last].seed;
        for (st, e) in self.states.iter().zip(&mut *ext) {
            if st.delayed[last].seed != seed {
                e[0].cost_q10 = e[0].cost_q10.wrapping_add(i32::MAX >> 4);
                e[1].cost_q10 = e[1].cost_q10.wrapping_add(i32::MAX >> 4);
            }
        }
        let (mut worst, mut spare) = (0, 0);
        for k in 1..ext.len() {
            if ext[k][0].cost_q10 > ext[worst][0].cost_q10 {
                worst = k;
            }
            if ext[k][1].cost_q10 < ext[spare][1].cost_q10 {
                spare = k;
            }
        }
        if ext[spare][1].cost_q10 < ext[worst][0].cost_q10 {
            if spare != worst {
                let [to, from] = self.states.get_disjoint_mut([worst, spare]).unwrap();
                to.replace_with(from, i);
            }
            ext[worst][0] = ext[spare][1];
        }
        winner
    }
}

impl State {
    /// Copies the parts of `from` that are still needed at sample `i`.
    fn replace_with(&mut self, from: &State, i: usize) {
        self.lpc_q14[i..i + MAX_ORDER].copy_from_slice(&from.lpc_q14[i..i + MAX_ORDER]);
        self.delayed = from.delayed;
        self.ar_q14 = from.ar_q14;
        self.seed = from.seed;
        self.seed_init = from.seed_init;
    }

    /// Filters one sample and returns its two best quantizations.
    #[inline(always)]
    fn extend(
        &mut self,
        s: &Subframe,
        i: usize,
        x_q10: i32,
        ltp_q14: i32,
        harm_q14: i32,
        head: usize,
    ) -> [Extension; 2] {
        self.seed = next_rand(self.seed);
        let hist = self.lpc_q14[i..i + MAX_ORDER].try_into().unwrap();
        let lpc_q14 = lpc_predict(hist, s.lpc_q12, s.order) << 4;

        // Warped short-term shaping filter.
        let mut out = smlawb(self.diff_q14, self.ar_q14[0], s.warping_q16);
        let mut ar = (s.shape_order >> 1) as i32;
        let (taps, coefs) = (
            &mut self.ar_q14[..s.shape_order],
            &s.shape_q13[..s.shape_order],
        );
        for j in 0..taps.len() - 1 {
            let next = smlawb(taps[j], taps[j + 1].wrapping_sub(out), s.warping_q16);
            taps[j] = out;
            ar = smlawb(ar, out, coefs[j] as i32);
            out = next;
        }
        taps[s.shape_order - 1] = out;
        ar = smlawb(ar, out, coefs[s.shape_order - 1] as i32);
        let ar_q14 = smlawb(ar << 1, self.lf_ar_q14, s.tilt_q14) << 2;
        let lf = smulwb(self.delayed[head].noise_q14, s.lf_q14);
        let lf_q14 = smlawt(lf, self.lf_ar_q14, s.lf_q14) << 2;

        let shape = ar_q14.saturating_add(lf_q14);
        let pred = harm_q14.wrapping_add(lpc_q14).saturating_sub(shape);
        let mut r = x_q10.wrapping_sub(rshift_round(pred, 4));
        let negate = self.seed < 0;
        if negate {
            r = r.wrapping_neg();
        }
        let r = r.clamp(-(31 << 10), 30 << 10);
        let [a, b] = levels(r, s.offset_q10, s.lambda_q10).map(|(q, cost)| (q, cost >> 10));
        let pair = if a.1 < b.1 { [a, b] } else { [b, a] };
        pair.map(|(q_q10, cost)| {
            let exc = if negate { -(q_q10 << 4) } else { q_q10 << 4 };
            let exc_q14 = exc.wrapping_add(ltp_q14);
            let xq_q14 = exc_q14.wrapping_add(lpc_q14);
            let diff_q14 = xq_q14.wrapping_sub(x_q10 << 4);
            let lf_ar_q14 = diff_q14.wrapping_sub(ar_q14);
            Extension {
                q_q10,
                cost_q10: self.cost_q10.wrapping_add(cost),
                xq_q14,
                lf_ar_q14,
                diff_q14,
                noise_q14: lf_ar_q14.saturating_sub(lf_q14),
                exc_q14,
            }
        })
    }
}
