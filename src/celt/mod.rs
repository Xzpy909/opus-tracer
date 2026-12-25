//! CELT, the MDCT layer used for music and for the upper band of hybrid
//! frames (section 4.3 of RFC 6716).

mod alloc;
mod bands;
pub mod enc;
mod energy;
pub mod mdct;
mod plc;
mod postfilter;
mod pvq;
mod tables;

use crate::range::RangeDecoder;
use alloc::AllocParams;
use bands::{History, ShapeParams};
use energy::Energies;
pub use mdct::window;
pub use mdct::OVERLAP;
use postfilter::Postfilter;
use tables::*;

pub const NB_BANDS: usize = 21;
/// Longest frame: 20 ms at 48 kHz.
pub const MAX_FRAME: usize = 960;
/// Fractional bits of the allocator's budget unit.
const BITRES: usize = 3;
/// Decoded signal kept for the postfilter and for concealment.
const HISTORY: usize = 2048;
const SHORT_BLOCK: usize = 120;
const PREEMPHASIS: f32 = 0.850_006_1;
/// Keeps the recursive filters out of denormal range.
const VERY_SMALL: f32 = 1e-30;
const SILENCE: f32 = -28.0;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Spread {
    None,
    Light,
    Normal,
    Aggressive,
}

fn lcg_rand(seed: u32) -> u32 {
    seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223)
}

#[derive(Clone)]
struct Channel {
    /// `HISTORY` finished samples followed by the overlap of the next block.
    buf: [f32; HISTORY + OVERLAP],
    deemphasis: f32,
    lpc: [f32; plc::LPC_ORDER],
}

#[derive(Clone)]
pub struct CeltDecoder {
    /// Output channels.
    channels: usize,
    /// Ratio between 48 kHz and the output rate.
    downsample: usize,
    ch: [Channel; 2],
    rng: u32,
    last_pitch: usize,
    /// Time since the last received frame, in units of 2.5 ms.
    loss_duration: usize,
    skip_plc: bool,
    fold_pending: bool,
    filter_old: Postfilter,
    filter: Postfilter,
    energy: Energies,
    prev1: Energies,
    prev2: Energies,
    background: Energies,
}

/// Bands and channels coded by a frame.
#[derive(Clone, Copy)]
pub struct Layout {
    pub start: usize,
    pub end: usize,
    pub channels: usize,
}

impl CeltDecoder {
    pub fn new(channels: usize, downsample: usize) -> Self {
        let ch = Channel {
            buf: [0.0; HISTORY + OVERLAP],
            deemphasis: 0.0,
            lpc: [0.0; plc::LPC_ORDER],
        };
        CeltDecoder {
            channels,
            downsample,
            ch: [ch.clone(), ch],
            rng: 0,
            last_pitch: 0,
            loss_duration: 0,
            skip_plc: true,
            fold_pending: false,
            filter_old: Postfilter::default(),
            filter: Postfilter::default(),
            energy: [[0.0; NB_BANDS]; 2],
            prev1: [[SILENCE; NB_BANDS]; 2],
            prev2: [[SILENCE; NB_BANDS]; 2],
            background: [[0.0; NB_BANDS]; 2],
        }
    }

    pub fn final_range(&self) -> u32 {
        self.rng
    }

    /// Decodes a frame of `120 << lm` samples at 48 kHz into interleaved
    /// `out`, which receives samples at the output rate.
    pub fn decode(&mut self, rd: &mut RangeDecoder, lm: usize, layout: Layout, out: &mut [f32]) {
        if rd.storage() <= 1 {
            return self.conceal(lm, layout, out);
        }
        let Layout {
            start,
            end,
            channels,
        } = layout;
        let n = SHORT_BLOCK << lm;
        if self.loss_duration == 0 {
            self.skip_plc = false;
        }
        if channels == 1 {
            let (a, b) = self.energy.split_at_mut(1);
            for (a, &b) in a[0].iter_mut().zip(&b[0]) {
                *a = a.max(b);
            }
        }

        let bits = rd.storage() as i32 * 8;
        let silence = if rd.tell() >= bits {
            true
        } else {
            rd.tell() == 1 && rd.bit_logp(15)
        };
        if silence {
            rd.consume_all();
        }

        let mut filter = Postfilter::default();
        if start == 0 && rd.tell() + 16 <= bits && rd.bit_logp(1) {
            let octave = rd.uint(6);
            filter.period = (16 << octave) + rd.bits(4 + octave) as usize - 1;
            filter.gain = 0.09375 * (rd.bits(3) + 1) as f32;
            if rd.tell() + 2 <= bits {
                filter.tapset = rd.icdf(&TAPSET_ICDF, 2);
            }
        }
        let transient = lm > 0 && rd.tell() + 3 <= bits && rd.bit_logp(3);
        let intra = rd.tell() + 3 <= bits && rd.bit_logp(3);

        if !intra && self.loss_duration != 0 {
            self.predict_energy_after_loss(lm, start..end);
        }
        energy::read_coarse(rd, &mut self.energy, start..end, channels, lm, intra);
        let tf_res = read_tf(rd, start..end, transient, lm);
        let spread = if rd.tell() + 4 <= bits {
            match rd.icdf(&SPREAD_ICDF, 5) {
                0 => Spread::None,
                1 => Spread::Light,
                2 => Spread::Normal,
                _ => Spread::Aggressive,
            }
        } else {
            Spread::Normal
        };

        let caps = alloc::caps(lm, channels);
        let (boosts, total) = read_boosts(rd, layout, lm, &caps, bits << BITRES);
        let trim = if rd.tell_frac() + (6 << BITRES) <= total {
            rd.icdf(&TRIM_ICDF, 7) as i32
        } else {
            5
        };
        let mut budget = (bits << BITRES) - rd.tell_frac() - 1;
        let anti_collapse_rsv = if transient && lm >= 2 && budget >= (lm as i32 + 2) << BITRES {
            1 << BITRES
        } else {
            0
        };
        budget -= anti_collapse_rsv;
        let alloc = alloc::allocate(
            rd,
            &AllocParams {
                start,
                end,
                channels,
                lm,
                trim,
                total: budget,
                boosts: &boosts,
                caps: &caps,
            },
        );
        energy::read_fine(rd, &mut self.energy, start..end, channels, &alloc.fine);

        for ch in &mut self.ch[..self.channels] {
            ch.buf.copy_within(n.., 0);
        }

        let mut x = [[0f32; MAX_FRAME]; 2];
        let shape = ShapeParams {
            start,
            end,
            lm,
            channels,
            transient,
            spread,
            tf_res: &tf_res,
            total_bits: (bits << BITRES) - anti_collapse_rsv,
            // Out-of-phase stereo would cancel out in a mono downmix.
            no_inversion: self.channels == 1,
        };
        let masks = bands::read_shapes(rd, &mut x, &shape, &alloc, &mut self.rng);
        let anti_collapse = anti_collapse_rsv > 0 && rd.bits(1) != 0;
        let left = bits - rd.tell();
        energy::read_final(rd, &mut self.energy, start..end, channels, &alloc, left);
        if anti_collapse {
            let history = History {
                energy: &self.energy,
                prev1: &self.prev1,
                prev2: &self.prev2,
            };
            bands::anti_collapse(&mut x, &masks, &shape, &alloc.pulses, &history, self.rng);
        }
        if silence {
            for e in &mut self.energy[..channels] {
                e.fill(SILENCE);
            }
        }

        if self.fold_pending {
            self.fold(n);
        }
        self.synthesize(&x, layout, lm, transient, silence);
        self.apply_postfilter(filter, lm);
        self.update_energy_history(layout, lm, transient);
        self.rng = rd.range();
        self.output(n, out);
        self.loss_duration = 0;
        self.fold_pending = false;
    }

    /// Conceals a missing frame of `120 << lm` samples.
    pub fn conceal(&mut self, lm: usize, layout: Layout, out: &mut [f32]) {
        let n = SHORT_BLOCK << lm;
        let channels = self.channels;
        let first = self.loss_duration == 0;
        if self.loss_duration >= 40 || layout.start != 0 || self.skip_plc {
            // Fade to noise shaped like the background.
            for ch in &mut self.ch[..channels] {
                ch.buf.copy_within(n.., 0);
            }
            if self.fold_pending {
                self.fold(n);
            }
            let decay = if first { 1.5 } else { 0.5 };
            let mut x = [[0f32; MAX_FRAME]; 2];
            for (c, x) in x[..channels].iter_mut().enumerate() {
                for i in layout.start..layout.end {
                    self.energy[c][i] = self.background[c][i].max(self.energy[c][i] - decay);
                    let band = &mut x[EBANDS[i] << lm..EBANDS[i + 1] << lm];
                    for v in band.iter_mut() {
                        self.rng = lcg_rand(self.rng);
                        *v = (self.rng as i32 >> 20) as f32;
                    }
                    pvq::renormalise(band, 1.0);
                }
            }
            let layout = Layout { channels, ..layout };
            self.synthesize(&x, layout, lm, false, false);
            self.fold_pending = false;
            self.skip_plc = true;
        } else {
            if first {
                let [a, b] = &self.ch;
                self.last_pitch = plc::find_pitch([
                    Some(&a.buf[..HISTORY]),
                    (channels == 2).then_some(&b.buf[..HISTORY]),
                ]);
            }
            for ch in &mut self.ch[..channels] {
                plc::extrapolate(&mut ch.buf, n, self.last_pitch, first, &mut ch.lpc);
            }
            self.fold_pending = true;
        }
        self.output(n, out);
        self.loss_duration = (self.loss_duration + (1 << lm)).min(10000);
    }

    /// Extrapolates the energies used for prediction towards their recent
    /// trend, to limit artifacts in the first frame after a loss.
    fn predict_energy_after_loss(&mut self, lm: usize, bands: std::ops::Range<usize>) {
        let missing = (self.loss_duration >> lm).min(10);
        let safety = match lm {
            0 => 1.5,
            1 => 0.5,
            _ => 0.0,
        };
        for c in 0..2 {
            for i in bands.clone() {
                let (e0, e1, e2) = (self.energy[c][i], self.prev1[c][i], self.prev2[c][i]);
                let e = if e0 < e1.max(e2) {
                    let slope = (e1 - e0).max(0.5 * (e2 - e0));
                    (e0 - ((1 + missing) as f32 * slope).max(0.0)).max(-20.0)
                } else {
                    e0.min(e1).min(e2)
                };
                self.energy[c][i] = e - safety;
            }
        }
    }

    fn fold(&mut self, n: usize) {
        for ch in &mut self.ch[..self.channels] {
            postfilter::unfilter_and_fold(&mut ch.buf, HISTORY - n, &self.filter);
        }
    }

    /// Scales the spectrum by the band energies and runs the inverse MDCT.
    fn synthesize(
        &mut self,
        x: &[[f32; MAX_FRAME]; 2],
        layout: Layout,
        lm: usize,
        transient: bool,
        silence: bool,
    ) {
        let n = SHORT_BLOCK << lm;
        let mut freq = [[0f32; MAX_FRAME]; 2];
        if !silence {
            let bound = n / self.downsample;
            for c in 0..layout.channels {
                for i in layout.start..layout.end {
                    let gain = (self.energy[c][i] + E_MEANS[i]).min(32.0).exp2();
                    let band = (EBANDS[i] << lm).min(bound)..(EBANDS[i + 1] << lm).min(bound);
                    for (f, &x) in freq[c][band.clone()].iter_mut().zip(&x[c][band]) {
                        *f = gain * x;
                    }
                }
            }
        }
        if self.channels == 1 && layout.channels == 2 {
            let (a, b) = freq.split_at_mut(1);
            for (a, &b) in a[0].iter_mut().zip(&b[0]) {
                *a = 0.5 * *a + 0.5 * b;
            }
        }

        let (blocks, block_lm) = if transient { (1 << lm, 0) } else { (1, lm) };
        for (c, ch) in self.ch[..self.channels].iter_mut().enumerate() {
            let freq = &freq[c.min(layout.channels - 1)];
            for b in 0..blocks {
                let at = HISTORY - n + b * SHORT_BLOCK;
                mdct::inverse(&freq[b..], blocks, block_lm, &mut ch.buf[at..]);
            }
        }
    }

    fn apply_postfilter(&mut self, next: Postfilter, lm: usize) {
        let n = SHORT_BLOCK << lm;
        for ch in &mut self.ch[..self.channels] {
            let at = HISTORY - n;
            postfilter::apply(&mut ch.buf, at, SHORT_BLOCK, &self.filter_old, &self.filter);
            if lm != 0 {
                let at = at + SHORT_BLOCK;
                postfilter::apply(&mut ch.buf, at, n - SHORT_BLOCK, &self.filter, &next);
            }
        }
        self.filter_old = if lm != 0 { next } else { self.filter };
        self.filter = next;
    }

    fn update_energy_history(&mut self, layout: Layout, lm: usize, transient: bool) {
        if layout.channels == 1 {
            self.energy[1] = self.energy[0];
        }
        if transient {
            for (p, e) in self
                .prev1
                .iter_mut()
                .flatten()
                .zip(self.energy.as_flattened())
            {
                *p = p.min(*e);
            }
        } else {
            self.prev2 = self.prev1;
            self.prev1 = self.energy;
        }
        let rise = (self.loss_duration + (1 << lm)).min(160) as f32 * 0.001;
        for (b, e) in self
            .background
            .iter_mut()
            .flatten()
            .zip(self.energy.as_flattened())
        {
            *b = (*b + rise).min(*e);
        }
        for c in 0..2 {
            for i in (0..layout.start).chain(layout.end..NB_BANDS) {
                self.energy[c][i] = 0.0;
                self.prev1[c][i] = SILENCE;
                self.prev2[c][i] = SILENCE;
            }
        }
    }

    /// De-emphasizes, decimates and scales the last `n` samples.
    fn output(&mut self, n: usize, out: &mut [f32]) {
        for (c, ch) in self.ch[..self.channels].iter_mut().enumerate() {
            let mut mem = ch.deemphasis;
            let mut out = out[c..].iter_mut().step_by(self.channels);
            for group in ch.buf[HISTORY - n..HISTORY].chunks_exact(self.downsample) {
                for (i, &x) in group.iter().enumerate() {
                    let v = x + VERY_SMALL + mem;
                    mem = PREEMPHASIS * v;
                    if i == 0 {
                        if let Some(o) = out.next() {
                            *o = v / 32768.0;
                        }
                    }
                }
            }
            ch.deemphasis = mem;
        }
    }
}

/// Time-frequency resolution of each band (4.3.4.5).
fn read_tf(
    rd: &mut RangeDecoder,
    bands: std::ops::Range<usize>,
    transient: bool,
    lm: usize,
) -> [i32; NB_BANDS] {
    let mut budget = rd.storage() as i32 * 8;
    let mut logp = if transient { 2 } else { 4 };
    let select_rsv = lm > 0 && rd.tell() + logp < budget;
    budget -= select_rsv as i32;
    let mut flags = [0usize; NB_BANDS];
    let mut cur = false;
    let mut changed = false;
    for f in &mut flags[bands.clone()] {
        if rd.tell() + logp <= budget {
            cur ^= rd.bit_logp(logp as u32);
            changed |= cur;
        }
        *f = cur as usize;
        logp = if transient { 4 } else { 5 };
    }
    let row = &TF_SELECT[lm][if transient { 4 } else { 0 }..];
    let changed = changed as usize;
    let select = select_rsv && row[changed] != row[2 + changed] && rd.bit_logp(1);
    let mut out = [0; NB_BANDS];
    for i in bands {
        out[i] = row[2 * select as usize + flags[i]] as i32;
    }
    out
}

/// Per-band boosts to the static allocation. Returns them with the budget
/// that remains.
fn read_boosts(
    rd: &mut RangeDecoder,
    layout: Layout,
    lm: usize,
    caps: &[i32; NB_BANDS],
    mut total: i32,
) -> ([i32; NB_BANDS], i32) {
    let mut boosts = [0; NB_BANDS];
    let mut logp = 6;
    for i in layout.start..layout.end {
        let width = ((layout.channels * (EBANDS[i + 1] - EBANDS[i])) << lm) as i32;
        let quanta = (width << BITRES).min(width.max(6 << BITRES));
        let mut loop_logp = logp;
        while rd.tell_frac() + (loop_logp << BITRES) < total && boosts[i] < caps[i] {
            if !rd.bit_logp(loop_logp as u32) {
                break;
            }
            boosts[i] += quanta;
            total -= quanta;
            loop_logp = 1;
        }
        if boosts[i] > 0 {
            logp = (logp - 1).max(2);
        }
    }
    (boosts, total)
}
