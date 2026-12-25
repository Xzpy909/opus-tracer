//! Signal analysis behind the encoder's choices. None of this is normative;
//! it follows the tuning of the reference encoder.

use super::super::alloc::width;
use super::super::bands::haar;
use super::super::tables::*;
use super::super::{Spread, BITRES, MAX_FRAME, NB_BANDS, SILENCE};
use super::{dot, Energies, Spectrum, ToneInfo, Tuning};

/// Result of [`transients`].
#[derive(Default)]
pub struct Transients {
    pub found: bool,
    /// Too weak to be worth switching blocks for.
    pub weak: bool,
    /// How much the signal varies in time, 0 to about 1.
    pub strength: f32,
    /// Channel in which it varies the most.
    pub channel: usize,
}

/// Looks for sudden energy changes that long blocks would smear.
pub fn transients(input: &[&[f32]], allow_weak: bool, tuning: &Tuning) -> Transients {
    /// 6 * 64 / x, trading precision for speed.
    #[rustfmt::skip]
    const INVERSE: [u8; 128] = [
        255, 255, 156, 110, 86, 70, 59, 51, 45, 40, 37, 33, 31, 28, 26, 25,
        23, 22, 21, 20, 19, 18, 17, 16, 16, 15, 15, 14, 13, 13, 12, 12,
        12, 12, 11, 11, 11, 10, 10, 10, 9, 9, 9, 9, 9, 9, 8, 8,
        8, 8, 8, 7, 7, 7, 7, 7, 7, 6, 6, 6, 6, 6, 6, 6,
        6, 6, 6, 6, 6, 6, 6, 6, 6, 5, 5, 5, 5, 5, 5, 5,
        5, 5, 5, 5, 5, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4,
        4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 3, 3,
        3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 2,
    ];
    let forward_decay = if allow_weak {
        0.03125
    } else {
        tuning.transient_forward
    };
    let backward_decay = tuning.transient_backward;
    let mut out = Transients::default();
    let mut metric = 0;
    for (c, x) in input.iter().enumerate() {
        let len = x.len();
        let mut tmp = vec![0f32; len];
        // High-pass filter.
        let (mut mem0, mut mem1) = (0f32, 0f32);
        for (t, &x) in tmp.iter_mut().zip(*x) {
            let y = mem0 + x;
            let old = mem0;
            mem0 = mem0 - x + 0.5 * mem1;
            mem1 = x - old;
            *t = y;
        }
        tmp[..12].fill(0.0);

        // Forward and backward masking of the energy of sample pairs.
        let half = len / 2;
        let mut mean = 0f32;
        let mut mem = 0f32;
        for i in 0..half {
            let e = tmp[2 * i] * tmp[2 * i] + tmp[2 * i + 1] * tmp[2 * i + 1];
            mean += e;
            mem = e + (1.0 - forward_decay) * mem;
            tmp[i] = forward_decay * mem;
        }
        let mut max = 0f32;
        mem = 0.0;
        for t in tmp[..half].iter_mut().rev() {
            mem = *t + (1.0 - backward_decay) * mem;
            *t = backward_decay * mem;
            max = max.max(*t);
        }

        // Harmonic mean of the masking threshold against its overall level.
        let mean = ((mean * max) as f64 * 0.5 * half as f64).sqrt() as f32;
        let norm = half as f32 / (1e-15 + mean);
        let unmask: i32 = tmp[12..half - 5]
            .iter()
            .step_by(4)
            .map(|t| {
                let id = (64.0 * norm * (t + 1e-15)).floor().clamp(0.0, 127.0);
                INVERSE[id as usize] as i32
            })
            .sum();
        let unmask = 64 * unmask * 4 / (6 * (half as i32 - 17));
        if unmask > metric {
            out.channel = c;
            metric = unmask;
        }
    }
    out.found = metric > tuning.transient_threshold;
    if allow_weak && out.found && metric < 600 {
        out.found = false;
        out.weak = true;
    }
    let max = (((27 * metric) as f64).sqrt() as f32 - tuning.transient_floor).max(0.0);
    out.strength = ((0.0069f32 * max.min(163.0)) as f64 - 0.139)
        .max(0.0)
        .sqrt() as f32;
    out
}

/// Second chance to find a transient, from a jump in the band energies.
pub fn energy_jumped(
    new: &Energies,
    old: &Energies,
    start: usize,
    end: usize,
    channels: usize,
    threshold: f32,
) -> bool {
    let mut spread = [0f32; NB_BANDS];
    let old_max = |i: usize| {
        if channels == 1 {
            old[0][i]
        } else {
            old[0][i].max(old[1][i])
        }
    };
    spread[start] = old_max(start);
    for i in start + 1..end {
        spread[i] = (spread[i - 1] - 1.0).max(old_max(i));
    }
    for i in (start..end - 1).rev() {
        spread[i] = spread[i].max(spread[i + 1] - 1.0);
    }
    let first = start.max(2);
    let mut diff = 0f32;
    for new in &new[..channels] {
        for i in first..end - 1 {
            diff += (new[i].max(0.0) - spread[i].max(0.0)).max(0.0);
        }
    }
    diff / (channels * (end - 1 - first)) as f32 > threshold
}

fn l1_metric(x: &[f32], lm: i32, bias: f32) -> f32 {
    let l1 = x.iter().fold(0f32, |s, v| s + v.abs());
    l1 + lm as f32 * bias * l1
}

/// Chooses the time-frequency resolution of each band with a Viterbi search.
/// Returns the flags and which of two tables they refer to.
#[allow(clippy::too_many_arguments)]
pub fn time_frequency(
    x: &[f32; MAX_FRAME],
    end: usize,
    transient: bool,
    lm: usize,
    lambda: i32,
    strength: f32,
    importance: &[i32; NB_BANDS],
    tuning: &Tuning,
) -> ([usize; NB_BANDS], usize) {
    let bias = tuning.tf_bias * (tuning.tf_center - strength).max(-0.25);
    let mut metric = [0i32; NB_BANDS];
    for (i, metric) in metric[..end].iter_mut().enumerate() {
        let narrow = width(i) == 1;
        let mut tmp = x[EBANDS[i] << lm..EBANDS[i + 1] << lm].to_vec();
        let mut best = l1_metric(&tmp, if transient { lm as i32 } else { 0 }, bias);
        let mut level = 0;
        if transient && !narrow {
            let mut tmp = tmp.clone();
            haar(&mut tmp, 1 << lm);
            let l1 = l1_metric(&tmp, lm as i32 + 1, bias);
            if l1 < best {
                best = l1;
                level = -1;
            }
        }
        let steps = lm + !(transient || narrow) as usize;
        for k in 0..steps {
            let b = if transient {
                lm as i32 - k as i32 - 1
            } else {
                k as i32 + 1
            };
            haar(&mut tmp, 1 << k);
            let l1 = l1_metric(&tmp, b, bias);
            if l1 < best {
                best = l1;
                level = k as i32 + 1;
            }
        }
        // In half steps, so that ties can be broken.
        *metric = if transient { 2 * level } else { -2 * level };
        if narrow && (*metric == 0 || *metric == -2 * lm as i32) {
            *metric -= 1;
        }
    }

    let row = &TF_SELECT[lm][if transient { 4 } else { 0 }..];
    let cost = |i: usize, select: usize, flag: usize| {
        importance[i] * (metric[i] - 2 * row[2 * select + flag] as i32).abs()
    };
    let first = |select| {
        let change = if transient { 0 } else { lambda };
        [cost(0, select, 0), cost(0, select, 1) + change]
    };
    let total = |select| {
        let mut c = first(select);
        for i in 1..end {
            c = [
                c[0].min(c[1] + lambda) + cost(i, select, 0),
                (c[0] + lambda).min(c[1]) + cost(i, select, 1),
            ];
        }
        c[0].min(c[1])
    };
    let select = (transient && total(1) < total(0)) as usize;

    let mut path = [[0usize; 2]; NB_BANDS];
    let mut c = first(select);
    for i in 1..end {
        let from = [[c[0], c[1] + lambda], [c[0] + lambda, c[1]]];
        for flag in 0..2 {
            path[i][flag] = (from[flag][0] >= from[flag][1]) as usize;
            c[flag] = from[flag][path[i][flag]] + cost(i, select, flag);
        }
    }
    let mut flags = [0usize; NB_BANDS];
    flags[end - 1] = (c[0] >= c[1]) as usize;
    for i in (0..end - 1).rev() {
        flags[i] = path[i + 1][flags[i + 1]];
    }
    (flags, select)
}

/// Chooses the tilt of the bit allocation. Updates the estimate of how much
/// joint stereo saves.
#[allow(clippy::too_many_arguments)]
pub fn allocation_trim(
    x: &Spectrum,
    log_e: &Energies,
    end: usize,
    lm: usize,
    channels: usize,
    tone: Option<&ToneInfo>,
    stereo_saving: &mut f32,
    strength: f32,
    intensity: usize,
    surround_trim: f32,
    rate: i32,
    tuning: &Tuning,
) -> usize {
    let (low, high) = (tuning.trim_low_rate, tuning.trim_high_rate);
    let mut trim = if rate < 64000 {
        low
    } else if rate < 80000 {
        low + (high - low) / 16.0 * ((rate - 64000) >> 10) as f32
    } else {
        high
    };
    if channels == 2 {
        // Correlated channels leave less to code in the low bands.
        let corr = |i: usize| {
            let band = EBANDS[i] << lm..EBANDS[i + 1] << lm;
            dot(&x[0][band.clone()], &x[1][band])
        };
        let sum = (0..8).fold(0f32, |s, i| s + corr(i));
        let sum = (1.0 / 8.0 * sum).abs().min(1.0);
        let min = (8..intensity).fold(sum, |m, i| m.min(corr(i).abs()));
        let min = min.abs().min(1.0);
        let log_xc = log2(1.001 - sum * sum);
        let log_xc2 = (0.5 * log_xc).max(log2(1.001 - min * min));
        trim += (tuning.trim_stereo * log_xc).max(-4.0);
        *stereo_saving = (*stereo_saving + 0.25).min(-(0.5 * log_xc2));
    }
    let mut diff = 0f32;
    for log_e in &log_e[..channels] {
        for (i, e) in log_e[..end - 1].iter().enumerate() {
            diff += e * (2 + 2 * i as i32 - end as i32) as f32;
        }
    }
    diff /= (channels * (end - 1)) as f32;
    trim -= ((diff + tuning.trim_slope_offset) / tuning.trim_slope)
        .clamp(-tuning.trim_slope_max, tuning.trim_slope_max);
    trim -= surround_trim;
    trim -= tuning.trim_transient * strength;
    if let Some(tone) = tone {
        trim -=
            (tuning.trim_tonal * (tone.tonality_slope + tuning.trim_tonal_offset)).clamp(-2.0, 2.0);
    }
    ((0.5 + trim).floor() as i32).clamp(0, 10) as usize
}

pub fn log2(x: f32) -> f32 {
    (std::f64::consts::LOG2_E * (x as f64).ln()) as f32
}

fn exp2(x: f32) -> f32 {
    (std::f64::consts::LN_2 * x as f64).exp() as f32
}

/// Whether coding left and right separately is cheaper than mid and side.
pub fn prefers_dual_stereo(x: &Spectrum, lm: usize, bias: f32) -> bool {
    let (mut lr, mut ms) = (1e-15f32, 1e-15f32);
    let n = EBANDS[13] << lm;
    for (&l, &r) in x[0][..n].iter().zip(&x[1][..n]) {
        lr += l.abs() + r.abs();
        ms += (l + r).abs() + (l - r).abs();
    }
    ms *= bias;
    // Mid and side need extra bits for the split angles.
    let thetas = if lm <= 1 { 5 } else { 13 };
    (2 * n + thetas) as f32 * ms > (2 * n) as f32 * lr
}

fn median_of_5(x: &[f32]) -> f32 {
    let sort = |a: f32, b: f32| if a > b { (b, a) } else { (a, b) };
    let (mut t0, mut t1) = sort(x[0], x[1]);
    let (mut t3, mut t4) = sort(x[3], x[4]);
    let t2 = x[2];
    if t0 > t3 {
        std::mem::swap(&mut t0, &mut t3);
        std::mem::swap(&mut t1, &mut t4);
    }
    if t2 > t1 {
        if t1 < t3 {
            t2.min(t3)
        } else {
            t4.min(t1)
        }
    } else if t2 < t3 {
        t1.min(t3)
    } else {
        t2.min(t4)
    }
}

fn median_of_3(x: &[f32]) -> f32 {
    let (lo, hi) = if x[0] > x[1] {
        (x[1], x[0])
    } else {
        (x[0], x[1])
    };
    x[2].clamp(lo, hi)
}

pub struct DynallocParams<'a> {
    pub log_e: &'a Energies,
    /// Energies measured with long blocks, for better resolution.
    pub log_e2: &'a Energies,
    pub old_e: &'a Energies,
    pub start: usize,
    pub end: usize,
    pub channels: usize,
    pub lm: usize,
    pub lsb_depth: i32,
    pub transient: bool,
    pub vbr: bool,
    pub constrained_vbr: bool,
    pub effective_bytes: i32,
    pub lfe: bool,
    pub surround: &'a [f32; NB_BANDS],
    pub tone: Option<&'a ToneInfo>,
    pub tuning: &'a Tuning,
}

/// Bands that stand out and deserve more bits than the static allocation.
pub struct Dynalloc {
    pub offsets: [i32; NB_BANDS],
    pub importance: [i32; NB_BANDS],
    pub spread_weight: [i32; NB_BANDS],
    pub total_boost: i32,
    /// Level of the loudest band above the noise floor.
    pub max_depth: f32,
}

pub fn dynalloc(p: &DynallocParams) -> Dynalloc {
    let (start, end, lm) = (p.start, p.end, p.lm);
    let tuning = p.tuning;
    let mut out = Dynalloc {
        offsets: [0; NB_BANDS],
        importance: [13; NB_BANDS],
        spread_weight: [0; NB_BANDS],
        total_boost: 0,
        max_depth: -31.9,
    };
    // What the precision of the input and the preemphasis make inaudible.
    let mut floor = [0f32; NB_BANDS];
    for (i, f) in floor[..end].iter_mut().enumerate() {
        *f = 0.0625 * LOG_N[i] as f32 + 0.5 + (9 - p.lsb_depth) as f32 - E_MEANS[i]
            + 0.0062 * ((i + 5) * (i + 5)) as f32;
    }
    for log_e in &p.log_e[..p.channels] {
        for i in 0..end {
            out.max_depth = out.max_depth.max(log_e[i] - floor[i]);
        }
    }

    // Weigh the bands by how far they rise above a simple masking curve.
    let mut mask = [0f32; NB_BANDS];
    for i in 0..end {
        mask[i] = p.log_e[0][i] - floor[i];
        if p.channels == 2 {
            mask[i] = mask[i].max(p.log_e[1][i] - floor[i]);
        }
    }
    let sig = mask;
    for i in 1..end {
        mask[i] = mask[i].max(mask[i - 1] - tuning.mask_up);
    }
    for i in (0..end - 1).rev() {
        mask[i] = mask[i].max(mask[i + 1] - tuning.mask_down);
    }
    for i in 0..end {
        let smr = sig[i] - (out.max_depth - tuning.mask_range).max(0.0).max(mask[i]);
        let shift = (-((0.5 + smr).floor() as i32)).clamp(0, 5);
        out.spread_weight[i] = 32 >> shift;
    }

    if p.effective_bytes < 30 + 5 * lm as i32 || p.lfe {
        return out;
    }
    // Follow the spectrum from below; what sticks out is worth boosting.
    let mut follower = [[0f32; NB_BANDS]; 2];
    let mut last = 0;
    for (c, f) in follower[..p.channels].iter_mut().enumerate() {
        let mut e = p.log_e2[c];
        if lm == 0 {
            // The lowest bands of 2.5 ms frames are too noisy on their own.
            for (e, &old) in e[..end.min(8)].iter_mut().zip(&p.old_e[c]) {
                *e = e.max(old);
            }
        }
        f[0] = e[0];
        for i in 1..end {
            // The last band to be at least 3 dB above the previous one.
            if e[i] > e[i - 1] + 0.5 {
                last = i;
            }
            f[i] = (f[i - 1] + tuning.boost_rise).min(e[i]);
        }
        for i in (0..last).rev() {
            f[i] = f[i].min((f[i + 1] + tuning.boost_fall).min(e[i]));
        }
        // Median filters keep single bands from triggering it needlessly.
        for i in 2..end - 2 {
            f[i] = f[i].max(median_of_5(&e[i - 2..]) - tuning.boost_median);
        }
        let low = median_of_3(&e) - tuning.boost_median;
        f[0] = f[0].max(low);
        f[1] = f[1].max(low);
        let high = median_of_3(&e[end - 3..]) - tuning.boost_median;
        f[end - 2] = f[end - 2].max(high);
        f[end - 1] = f[end - 1].max(high);
        for i in 0..end {
            f[i] = f[i].max(floor[i]);
        }
    }
    let [f, g] = &mut follower;
    for i in start..end {
        let excess = p.log_e[0][i];
        f[i] = if p.channels == 2 {
            // Channels mask each other, though less than bands.
            g[i] = g[i].max(f[i] - tuning.boost_cross);
            f[i] = f[i].max(g[i] - tuning.boost_cross);
            0.5 * ((excess - f[i]).max(0.0) + (p.log_e[1][i] - g[i]).max(0.0))
        } else {
            (excess - f[i]).max(0.0)
        };
        f[i] = f[i].max(p.surround[i]);
        out.importance[i] = (0.5 + 13.0 * exp2(f[i].min(4.0))).floor() as i32;
    }
    let strict = !p.vbr || (p.constrained_vbr && !p.transient);
    for i in start..end {
        if (!p.vbr || p.constrained_vbr) && !p.transient {
            f[i] *= tuning.boost_constrained;
        }
        f[i] *= match i {
            0..8 => tuning.boost_low,
            8..12 => tuning.boost_mid,
            _ => tuning.boost_high,
        };
        if let Some(tone) = p.tone {
            if let Some(&boost) = tone.leak_boost.get(i) {
                f[i] += tuning.boost_leak / 64.0 * boost as f32;
            }
        }
    }
    for i in start..end {
        let f = f[i].min(tuning.boost_max);
        let width = (p.channels as i32 * width(i)) << lm;
        let (boost, bits) = if width < 6 {
            let boost = f as i32;
            (boost, (boost * width) << BITRES)
        } else if width > 48 {
            let boost = (f * 8.0) as i32;
            (boost, ((boost * width) << BITRES) / 8)
        } else {
            let boost = (f * width as f32 / 6.0) as i32;
            (boost, (boost * 6) << BITRES)
        };
        // Limit it to two thirds of the frame unless VBR can absorb it.
        let limit = 2 * p.effective_bytes / 3;
        if strict && (out.total_boost + bits) >> BITRES >> 3 > limit {
            let cap = limit << BITRES << 3;
            out.offsets[i] = cap - out.total_boost;
            out.total_boost = cap;
            break;
        }
        out.offsets[i] = boost;
        out.total_boost += bits;
    }
    out
}

/// State of [`choose_spread`].
#[derive(Clone)]
pub struct SpreadState {
    pub decision: Spread,
    tonal_average: i32,
    hf_average: i32,
    pub tapset: usize,
}

impl SpreadState {
    pub fn new() -> Self {
        SpreadState {
            decision: Spread::Normal,
            tonal_average: 256,
            hf_average: 0,
            tapset: 0,
        }
    }

    /// Chooses how much to spread pulses, from how peaky the bands are.
    #[allow(clippy::too_many_arguments)]
    pub fn update(
        &mut self,
        x: &Spectrum,
        update_tapset: bool,
        end: usize,
        channels: usize,
        lm: usize,
        weights: &[i32; NB_BANDS],
        offset: i32,
    ) {
        if width(end - 1) << lm <= 8 {
            self.decision = Spread::None;
            return;
        }
        let (mut sum, mut total, mut hf_sum) = (0, 0, 0);
        for x in &x[..channels] {
            for i in 0..end {
                let n = width(i) << lm;
                if n <= 8 {
                    continue;
                }
                // Rough distribution of the magnitudes.
                let mut count = [0; 3];
                for v in &x[EBANDS[i] << lm..EBANDS[i + 1] << lm] {
                    let e = v * v * n as f32;
                    count[0] += (e < 0.25) as i32;
                    count[1] += (e < 0.0625) as i32;
                    count[2] += (e < 0.015625) as i32;
                }
                if i > NB_BANDS - 4 {
                    hf_sum += 32 * (count[1] + count[0]) / n;
                }
                let score: i32 = count.iter().map(|&c| (2 * c >= n) as i32).sum();
                sum += score * weights[i];
                total += weights[i];
            }
        }
        if update_tapset {
            if hf_sum != 0 {
                hf_sum /= (channels * (4 + end - NB_BANDS)) as i32;
            }
            self.hf_average = (self.hf_average + hf_sum) >> 1;
            let hf = self.hf_average
                + match self.tapset {
                    2 => 4,
                    0 => -4,
                    _ => 0,
                };
            self.tapset = match hf {
                23.. => 2,
                19.. => 1,
                _ => 0,
            };
        }
        let sum = ((sum << 8) / total + self.tonal_average) >> 1;
        self.tonal_average = sum;
        // Hysteresis.
        let sum = (3 * sum + (((3 - self.decision as i32) << 7) + 64) + 2) >> 2;
        let sum = sum + offset;
        self.decision = match sum {
            i32::MIN..80 => Spread::Aggressive,
            80..256 => Spread::Normal,
            256..384 => Spread::Light,
            _ => Spread::None,
        };
    }
}

/// First band to code in intensity stereo at `rate` bit/s.
pub fn choose_intensity(rate: i32, prev: usize) -> usize {
    const THRESHOLDS: [f32; 21] = [
        1., 2., 3., 4., 5., 6., 7., 8., 16., 24., 36., 44., 50., 56., 62., 67., 72., 79., 88.,
        106., 134.,
    ];
    const HYSTERESIS: [f32; 21] = [
        1., 1., 1., 1., 1., 1., 1., 2., 2., 2., 2., 2., 2., 2., 3., 3., 4., 5., 6., 8., 8.,
    ];
    let rate = (rate / 1000) as f32;
    let i = THRESHOLDS.iter().position(|&t| rate < t).unwrap_or(21);
    let up = i > prev && rate < THRESHOLDS[prev] + HYSTERESIS[prev];
    let down = i < prev && rate > THRESHOLDS[prev - 1] - HYSTERESIS[prev - 1];
    if up || down {
        prev
    } else {
        i
    }
}

/// Log2 amplitude of each band, relative to its mean.
pub fn log_energies(
    energy: &[[f32; NB_BANDS]; 2],
    end: usize,
    channels: usize,
    offset: f32,
) -> Energies {
    let mut out = [[SILENCE; NB_BANDS]; 2];
    for (out, energy) in out.iter_mut().zip(energy).take(channels) {
        for i in 0..end {
            out[i] = log2(energy[i]) - E_MEANS[i] + offset;
        }
    }
    out
}
