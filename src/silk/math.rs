//! Fixed-point helpers. Names follow the usual DSP mnemonics: `w` is a 32-bit
//! operand and `b` the low 16 bits of one. Overflow wraps.

#[inline]
pub fn smulwb(a: i32, b: i32) -> i32 {
    ((a as i64 * b as i16 as i64) >> 16) as i32
}

#[inline]
pub fn smlawb(acc: i32, a: i32, b: i32) -> i32 {
    acc.wrapping_add(smulwb(a, b))
}

#[inline]
pub fn smulww(a: i32, b: i32) -> i32 {
    ((a as i64 * b as i64) >> 16) as i32
}

#[inline]
pub fn smmul(a: i32, b: i32) -> i32 {
    ((a as i64 * b as i64) >> 32) as i32
}

#[inline]
pub fn smulbb(a: i32, b: i32) -> i32 {
    a as i16 as i32 * b as i16 as i32
}

/// Arithmetic right shift with rounding, `s >= 1`.
#[inline]
pub fn rshift_round(a: i32, s: u32) -> i32 {
    if s == 1 {
        (a >> 1) + (a & 1)
    } else {
        ((a >> (s - 1)) + 1) >> 1
    }
}

#[inline]
pub fn rshift_round64(a: i64, s: u32) -> i64 {
    if s == 1 {
        (a >> 1) + (a & 1)
    } else {
        ((a >> (s - 1)) + 1) >> 1
    }
}

#[inline]
pub fn sat16(a: i32) -> i16 {
    a.clamp(-32768, 32767) as i16
}

#[inline]
pub fn lshift_sat32(a: i32, s: u32) -> i32 {
    a.clamp(i32::MIN >> s, i32::MAX >> s) << s
}

/// One step of the pseudorandom generator from section 4.2.7.8.6.
#[inline]
pub fn next_rand(seed: i32) -> i32 {
    seed.wrapping_mul(196_314_165).wrapping_add(907_633_515)
}

fn norm(a: i32) -> i32 {
    a.unsigned_abs().leading_zeros() as i32 - 1
}

fn to_q(result: i32, lshift: i32) -> i32 {
    if lshift <= 0 {
        lshift_sat32(result, (-lshift).min(31) as u32)
    } else if lshift < 32 {
        result >> lshift
    } else {
        0
    }
}

/// Approximates `(1 << q) / b`, with `b != 0`.
pub fn inverse32_varq(b: i32, q: i32) -> i32 {
    let headroom = norm(b);
    let b_nrm = b << headroom;
    let b_inv = (i32::MAX >> 2) / (b_nrm >> 16);
    let approx = b_inv << 16;
    let err = (1i32 << 29).wrapping_sub(smulwb(b_nrm, b_inv)) << 3;
    let result = approx.wrapping_add(smulww(err, b_inv));
    to_q(result, 61 - headroom - q)
}

/// Approximates `(a << q) / b`, with `b != 0`.
pub fn div32_varq(a: i32, b: i32, q: i32) -> i32 {
    if a == 0 {
        return 0;
    }
    let a_headroom = norm(a);
    let a_nrm = a << a_headroom;
    let b_headroom = norm(b);
    let b_nrm = b << b_headroom;
    let b_inv = (i32::MAX >> 2) / (b_nrm >> 16);
    let approx = smulwb(a_nrm, b_inv);
    let residual = a_nrm.wrapping_sub(smmul(b_nrm, approx) << 3);
    let result = smlawb(approx, residual, b_inv);
    to_q(result, 29 + a_headroom - b_headroom - q)
}

/// Approximate square root.
pub fn sqrt_approx(x: i32) -> i32 {
    if x <= 0 {
        return 0;
    }
    let lz = x.leading_zeros() as i32;
    let frac = ((x as u32).rotate_right((24 - lz).rem_euclid(32) as u32) & 0x7f) as i32;
    let y = if lz & 1 != 0 { 32768 } else { 46214 } >> (lz >> 1);
    smlawb(y, y, smulbb(213, frac))
}

/// Approximates `2^(x / 128)`.
pub fn log2lin(x: i32) -> i32 {
    if x < 0 {
        return 0;
    }
    if x >= 3967 {
        return i32::MAX;
    }
    let out = 1i32 << (x >> 7);
    let f = x & 0x7f;
    let frac = smlawb(f, smulbb(f, 128 - f), -174);
    if x < 2048 {
        out + ((out * frac) >> 7)
    } else {
        out + (out >> 7) * frac
    }
}

/// Energy of `x` as `(mantissa, shift)`, leaving two bits of headroom.
pub fn sum_sqr_shift(x: &[i16]) -> (i32, i32) {
    let run = |init: u32, shift: u32| {
        x.chunks(2).fold(init, |acc, c| {
            let e = c
                .iter()
                .fold(0u32, |e, &v| e.wrapping_add((v as i32 * v as i32) as u32));
            acc.wrapping_add(e >> shift)
        })
    };
    let first = 31 - (x.len() as u32).leading_zeros();
    let bound = run(x.len() as u32, first);
    let shift = (first as i32 + 3 - bound.leading_zeros() as i32).max(0);
    (run(0, shift as u32) as i32, shift)
}

/// Accumulates `a` times the high half of `b`.
#[inline]
pub fn smlawt(acc: i32, a: i32, b: i32) -> i32 {
    acc.wrapping_add(((a as i64 * (b >> 16) as i64) >> 16) as i32)
}

/// Approximates `128 * log2(x)`.
pub fn lin2log(x: i32) -> i32 {
    let lz = x.leading_zeros() as i32;
    let frac = ((x as u32).rotate_right((24 - lz).rem_euclid(32) as u32) & 0x7f) as i32;
    smlawb(frac, frac * (128 - frac), 179) + ((31 - lz) << 7)
}

/// Logistic function: Q5 in, Q15 out.
pub fn sigm_q15(x_q5: i32) -> i32 {
    const SLOPE_Q10: [i32; 6] = [237, 153, 73, 30, 12, 7];
    const POS_Q15: [i32; 6] = [16384, 23955, 28861, 31213, 32178, 32548];
    const NEG_Q15: [i32; 6] = [16384, 8812, 3906, 1554, 589, 219];
    let abs = x_q5.abs();
    let i = (abs >> 5) as usize;
    match (x_q5 < 0, i < 6) {
        (true, false) => 0,
        (true, true) => NEG_Q15[i] - SLOPE_Q10[i] * (abs & 31),
        (false, false) => 32767,
        (false, true) => POS_Q15[i] + SLOPE_Q10[i] * (abs & 31),
    }
}
