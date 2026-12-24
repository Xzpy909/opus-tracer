//! Smooth limiting of peaks beyond full scale.

/// Bends overshooting half-waves with a parabola, so that clipping adds no
/// sharp corners. Carries the curve across calls, per channel.
#[derive(Clone, Default)]
pub struct SoftClip {
    curve: [f32; 2],
}

fn bend(x: f32, a: f32) -> f32 {
    x + a * x * x
}

impl SoftClip {
    pub fn apply(&mut self, pcm: &mut [f32], channels: usize) {
        if pcm.iter().all(|v| v.abs() <= 1.0) && self.curve == [0.0; 2] {
            return;
        }
        for v in &mut *pcm {
            *v = v.clamp(-2.0, 2.0);
        }
        for (c, curve) in self.curve[..channels].iter_mut().enumerate() {
            *curve = clip_channel(pcm, c, channels, *curve);
        }
    }
}

fn clip_channel(pcm: &mut [f32], c: usize, stride: usize, prev: f32) -> f32 {
    let n = pcm.len() / stride;
    let at = |i: usize| i * stride + c;
    // Finish the half-wave that was bent at the end of the last call.
    for i in 0..n {
        let x = &mut pcm[at(i)];
        if *x * prev >= 0.0 {
            break;
        }
        *x = bend(*x, prev);
    }

    let first = pcm[at(0)];
    let mut cur = 0;
    loop {
        let Some(over) = (cur..n).find(|&i| pcm[at(i)].abs() > 1.0) else {
            return 0.0;
        };
        // Extent and peak of the half-wave between two zero crossings.
        let level = pcm[at(over)];
        let mut start = over;
        while start > 0 && level * pcm[at(start - 1)] >= 0.0 {
            start -= 1;
        }
        let mut end = over;
        let mut peak = over;
        let mut max = level.abs();
        while end < n && level * pcm[at(end)] >= 0.0 {
            if pcm[at(end)].abs() > max {
                max = pcm[at(end)].abs();
                peak = end;
            }
            end += 1;
        }
        let from_edge = start == 0 && level * pcm[at(0)] >= 0.0;

        // Map the peak to exactly 1, erring towards slightly less.
        let mut a = (max - 1.0) / (max * max);
        a += a * 2.4e-7;
        if level > 0.0 {
            a = -a;
        }
        for i in start..end {
            pcm[at(i)] = bend(pcm[at(i)], a);
        }
        if from_edge && peak >= 2 {
            // The start was already output unbent; ramp from there.
            let mut offset = first - pcm[at(0)];
            let delta = offset / peak as f32;
            for i in cur..peak {
                offset -= delta;
                let x = &mut pcm[at(i)];
                *x = (*x + offset).clamp(-1.0, 1.0);
            }
        }
        cur = end;
        if cur == n {
            return a;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn output_is_bounded_and_quiet_audio_untouched() {
        let mut clip = SoftClip::default();
        for block in 0..4 {
            let mut x: Vec<f32> = (0..480)
                .map(|i| 1.7 * ((block * 480 + i) as f32 * 0.031).sin())
                .collect();
            clip.apply(&mut x, 1);
            assert!(x.iter().all(|v| v.abs() <= 1.0));
        }
        let quiet = vec![0.5f32, -0.9, 1.0, -1.0];
        let mut x = quiet.clone();
        SoftClip::default().apply(&mut x, 2);
        assert_eq!(x, quiet);
    }
}
