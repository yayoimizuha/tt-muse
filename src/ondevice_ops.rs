// FP32 L1 ABI. Zero the two 64-byte barrier slots before first use.
pub const X: usize = 0x20000;
pub const Y: usize = 0x30000;
pub const W: usize = 0x40000;
pub const PRE: usize = 0x50000;
pub const SYNC: usize = 0x110800;
pub const H: usize = 6656;
pub const fn width(t: usize) -> usize {
    19968 / 120 + ((t < 19968 % 120) as usize)
}
#[derive(Clone, Copy)]
pub enum Norm {
    Scaleless,
    Centered,
    Post,
    Direct,
}

#[cfg(target_arch = "riscv32")]
pub use crate::tt_bare::trisc2::fp::{add, less, madd, mul, sub};
#[cfg(not(target_arch = "riscv32"))]
mod host_fp {
    pub fn add(x: f32, y: f32) -> f32 {
        x + y
    }
    pub fn sub(x: f32, y: f32) -> f32 {
        x - y
    }
    pub fn mul(x: f32, y: f32) -> f32 {
        x * y
    }
    pub fn less(x: f32, y: f32) -> bool {
        x < y
    }
    pub fn madd(x: f32, y: f32, z: f32) -> f32 {
        x.mul_add(y, z)
    }
}
#[cfg(not(target_arch = "riscv32"))]
pub use host_fp::*;
// Positive normal denominators in the model range. Each Newton step
// squares the relative error of the bit-level reciprocal estimate.
#[inline(always)]
fn reciprocal(y: f32) -> f32 {
    let mut r = f32::from_bits(0x7ef311c3u32.wrapping_sub(y.to_bits()));
    for _ in 0..4 {
        r = madd(r, madd(-y, r, 1.), r)
    }
    r
}
#[inline(always)]
pub fn div(x: f32, y: f32) -> f32 {
    let r = reciprocal(y);
    let q = mul(x, r);
    madd(r, madd(-q, y, x), q)
}
fn root(x: f32) -> f32 {
    let mut r = f32::from_bits(0x5f375a86 - (x.to_bits() >> 1));
    for _ in 0..4 {
        r = mul(r, madd(mul(-0.5, x), mul(r, r), 1.5))
    }
    let s = mul(x, r);
    madd(mul(0.5, r), madd(-s, s, x), s)
}

// Fixed-width vector partial sums for complete 32-lane groups.
#[inline(never)]
pub fn dot(x: &[f32], y: &[f32]) -> f32 {
    assert!(x.len() == y.len());
    #[cfg(not(target_arch = "riscv32"))]
    {
        x.iter().zip(y).map(|(a, b)| a * b).sum()
    }
    #[cfg(target_arch = "riscv32")]
    unsafe {
        if !x.is_empty() && x.len() % 32 == 0 {
            return crate::tt_bare::trisc2::rvv::dot_32(x, y);
        }
        crate::tt_bare::trisc2::rvv::dot(x, y)
    }
}
#[inline(never)]
pub fn norm(x: &mut [f32], w: &[f32], kind: Norm) {
    apply_norm_slice(x, w, inverse_rms(sum_sq_slice(x), x.len(), kind), kind)
}

pub fn sum_sq_slice(x: &[f32]) -> f32 {
    #[cfg(not(target_arch = "riscv32"))]
    {
        dot(x, x)
    }
    #[cfg(target_arch = "riscv32")]
    unsafe {
        // Keep inactive lanes undisturbed in the last partial vector.
        crate::tt_bare::trisc2::rvv::sum_sq(x)
    }
}

/// Centered RMSNorm with disjoint input and projection buffers.
/// Preserve the input for the residual path without a separate copy.
#[cfg(target_arch = "riscv32")]
#[inline(never)]
pub fn centered_into(x: &[f32], w: &[f32], y: &mut [f32], inv: f32) {
    debug_assert!(x.len() == w.len() && x.len() == y.len() && x.len().is_multiple_of(32));
    unsafe {
        rvv::centered_into(x, w, y, inv);
    }
}

/// Use the globally reduced sum and total width on every participant.
pub fn inverse_rms(sum: f32, width: usize, kind: Norm) -> f32 {
    let eps = if matches!(kind, Norm::Post) {
        1e-8
    } else {
        1e-5
    };
    div(1., root(add(div(sum, width as f32), eps)))
}

pub fn apply_norm_slice(x: &mut [f32], w: &[f32], inv_rms: f32, kind: Norm) {
    let inv = inv_rms;
    let weighted = !matches!(kind, Norm::Scaleless);
    let offset = if matches!(kind, Norm::Direct) {
        0f32
    } else {
        1.
    };
    assert!(!weighted || w.len() >= x.len());
    #[cfg(not(target_arch = "riscv32"))]
    for (i, a) in x.iter_mut().enumerate() {
        *a *= inv;
        if weighted {
            *a *= offset + w[i]
        }
    }
    #[cfg(target_arch = "riscv32")]
    unsafe {
        rvv::apply_norm(x, w, weighted, inv, offset);
    }
}
pub fn residual_add(dst: &mut [f32], src: &[f32]) {
    assert!(dst.len() == src.len());
    #[cfg(not(target_arch = "riscv32"))]
    for (a, b) in dst.iter_mut().zip(src) {
        *a += b
    }
    #[cfg(target_arch = "riscv32")]
    unsafe {
        crate::tt_bare::trisc2::rvv::add_in_place(dst, src);
    }
}

// Split ln(2) so the high product is exact. Scale twice at the
// exponent limits to allow gradual underflow and avoid premature overflow.
pub(crate) const HI: f32 = 0.6933594;
pub(crate) const LO: f32 = -0.00021219444;
pub(crate) const POLY: [f32; 8] = [
    1. / 5040.,
    1. / 720.,
    1. / 120.,
    1. / 24.,
    1. / 6.,
    0.5,
    1.,
    1.,
];
pub fn exp(x: f32) -> f32 {
    attention_exp::<false>(x)
}

pub fn attention_exp<const COMPACT: bool>(x: f32) -> f32 {
    if x.to_bits() << 1 == 0 {
        return 1.;
    }
    if less(x, -104.) {
        return 0.;
    }
    if less(89., x) {
        return f32::INFINITY;
    }
    let t = mul(x, core::f32::consts::LOG2_E);
    // Round to nearest with the FP32 unit spacing at 2^23.
    let rounded = add(t, 12582912.);
    let k = sub(rounded, 12582912.);
    let r = madd(-k, LO, madd(-k, HI, x));
    let mut p = POLY[0];
    // Keep the polynomial loop compact in the shared attention image.
    let coefficients = &POLY[1..];
    let coefficients = if COMPACT {
        core::hint::black_box(coefficients)
    } else {
        coefficients
    };
    for &c in coefficients {
        p = madd(p, r, c)
    }
    let e = rounded.to_bits() as i32 - 0x4b400000;
    let pow = |n: i32| f32::from_bits(((127 + n) as u32) << 23);
    let a = e.clamp(-126, 127);
    mul(mul(p, pow(e - a)), pow(a))
}
pub fn sigmoid(x: f32) -> f32 {
    let e = exp(-x.abs());
    div(if x < 0. { e } else { 1. }, add(1., e))
}
pub fn tanh(x: f32) -> f32 {
    if x.abs() < 0.25 {
        let z = mul(x, x);
        let mut p = -1382. / 155925.;
        for c in [62. / 2835., -17. / 315., 2. / 15., -1. / 3., 1.] {
            p = madd(p, z, c)
        }
        mul(x, p)
    } else {
        let e = exp(mul(-2., x.abs()));
        div(sub(1., e), add(1., e)).copysign(x)
    }
}
// Host model of the vector pipeline including its separate multiply/add
// rounding and Newton reciprocal. Exercise it in all CPU integration tests.
#[cfg(not(target_arch = "riscv32"))]
fn gate_lane(x: f32) -> f32 {
    let x = (-x).clamp(-80., 80.);
    let k = (x * core::f32::consts::LOG2_E).round_ties_even();
    let r = (-k).mul_add(LO, (-k).mul_add(HI, x));
    let p = POLY[1..].iter().fold(POLY[0], |p, c| p * r + c);
    reciprocal(1. + p * f32::from_bits(((127 + k as i32) as u32) << 23))
}
pub fn softcap_logits(logits: &mut [f32]) {
    #[cfg(target_arch = "riscv32")]
    unsafe {
        gated(logits, None, None, 1., true)
    }
    #[cfg(not(target_arch = "riscv32"))]
    for x in logits {
        *x = 20. * (2. * gate_lane(*x * (0.19611613 / 10.)) - 1.)
    }
}
pub fn swiglu(g: &mut [f32], u: &[f32]) {
    assert!(g.len() == u.len());
    #[cfg(not(target_arch = "riscv32"))]
    for (a, b) in g.iter_mut().zip(u) {
        *a = *a * gate_lane(*a) * b
    }
    #[cfg(target_arch = "riscv32")]
    unsafe {
        gated(g, None, Some(u), 1., false)
    }
}
pub fn gate_output(x: &mut [f32], gate: &[f32], denom: f32) {
    assert!(x.len() == gate.len());
    #[cfg(not(target_arch = "riscv32"))]
    for (a, b) in x.iter_mut().zip(gate) {
        *a = *a * div(1., denom) * gate_lane(*b)
    }
    #[cfg(target_arch = "riscv32")]
    unsafe {
        gated(x, Some(gate), None, denom, false)
    }
}
// v0 = -gate, v8 = k, v24 = r, v16 = exp polynomial.
// Saturate outside the normal exponent range for the sigmoid only.
#[cfg(target_arch = "riscv32")]
#[inline(never)]
unsafe fn gated(dst: &mut [f32], gate: Option<&[f32]>, up: Option<&[f32]>, denom: f32, cap: bool) {
    let n = dst.len();
    let dst = dst.as_mut_ptr();
    let gate = gate.map_or(dst.cast_const(), |g| g.as_ptr());
    let up = up.map_or(core::ptr::null(), |u| u.as_ptr());
    // tanh(t) = 2 sigmoid(2t) - 1. Other modes use an unscaled gate.
    let constants = [
        80.,
        core::f32::consts::LOG2_E,
        HI,
        LO,
        1.,
        div(1., denom),
        if cap { 0.19611613 / 10. } else { 1. },
        20.,
    ];
    unsafe {
        rvv::gated_silu_or_softcap(dst, n, gate, up, cap, &constants, &POLY);
    }
}
#[cfg(target_arch = "riscv32")]
pub unsafe fn buf<'a>(a: usize, n: usize) -> &'a mut [f32] {
    unsafe { core::slice::from_raw_parts_mut(a as *mut f32, n) }
}
#[cfg(target_arch = "riscv32")]
pub fn barrier() -> super::tt::Barrier {
    use super::tt;
    let s = |a| unsafe { tt::Semaphore::new(tt::Local::new(a, 64).unwrap()).unwrap() };
    tt::Barrier::new(s(SYNC as u32), s(SYNC as u32 + 64), 2).unwrap()
}
// Modes 0..3 normalize X with W, 4 overwrites gate X with SwiGLU(X,Y).
// Mode 5 adds post-normalized Y to X and emits pre-normalized X in Y.
// Modes 6 and 7 add Y to X and softcap X respectively (H elements).
#[cfg(not(target_arch = "riscv32"))]
#[tt_bare::tile(module = "src/ondevice_ops.rs")]
pub mod fused {
    #[trisc2]
    fn nonlinear(t: u32, a: u32) -> u32 {
        use ondevice_ops::*;
        unsafe {
            if a == 4 {
                let n = width(t as usize);
                swiglu(buf(X, n), buf(Y, n))
            } else if a == 5 {
                let inv = inverse_rms(sum_sq_slice(buf(Y, H)), H, Norm::Post);
                apply_post_norm_residual_slice(buf(X, H), buf(Y, H), buf(W, H), inv);
                buf(Y, H).copy_from_slice(buf(X, H));
                norm(buf(Y, H), buf(PRE, H), Norm::Centered)
            } else if a == 6 {
                residual_add(buf(X, H), buf(Y, H))
            } else if a == 7 {
                softcap_logits(buf(X, H))
            } else {
                norm(
                    buf(X, H),
                    buf(W, H),
                    match a {
                        0 => Norm::Scaleless,
                        1 => Norm::Centered,
                        2 => Norm::Post,
                        _ => Norm::Direct,
                    },
                )
            }
        }
        t
    }
}
#[test]
fn compare_norm_and_gate() {
    use crate::cpu_ref::reference_norm;
    let v: Vec<_> = (0..H).map(|i| (i as f32 - 3333.) / 500.).collect();
    for kind in [Norm::Scaleless, Norm::Centered, Norm::Post, Norm::Direct] {
        let mut x = v.clone();
        let mut y = v.clone();
        norm(&mut x, &v, kind);
        reference_norm(
            &mut y,
            if matches!(kind, Norm::Scaleless) {
                &[]
            } else {
                &v
            },
            if matches!(kind, Norm::Direct) { 0. } else { 1. },
            if matches!(kind, Norm::Post) {
                1e-8
            } else {
                1e-5
            },
        );
        assert_eq!(x, y)
    }
    assert_eq!((0..120).map(width).sum::<usize>(), 19968);
    let mut g = v.clone();
    swiglu(&mut g, &v);
    for (a, b) in g.into_iter().zip(v) {
        assert!((a - b * (1. / (1. + (-b).exp())) * b).abs() < 1e-5)
    }
}

#[test]
fn elementary_accuracy() {
    for i in -100000..=88000 {
        let x = i as f32 / 1000.;
        let expected = x.exp();
        let actual = exp(x);
        // Relative accuracy is quantization limited below the normal range.
        if expected.is_normal() {
            assert!(
                (actual / expected - 1.).abs() < 1e-6,
                "exp {x}: {actual} vs {expected}"
            );
        } else {
            assert!(actual.to_bits().abs_diff(expected.to_bits()) <= 1)
        }
        assert!(
            (sigmoid(x) - 1. / (1. + (-x).exp())).abs() < 1e-6,
            "sigmoid {x}"
        );
        assert!((gate_lane(x) - sigmoid(x)).abs() < 1e-6);
        let t = x.tanh();
        assert!((tanh(x) - t).abs() <= t.abs() * 9.99e-7, "tanh {x}");
    }
    let mut logits: Vec<_> = (-20000..=20000).map(|i| i as f32 / 10.).collect();
    let orig = logits.clone();
    softcap_logits(&mut logits);
    for (&x, &y) in orig.iter().zip(&logits) {
        assert!(
            (20. * (x * 0.19611613 / 20.).tanh() - y).abs() < 1e-5,
            "softcap {x} {y}"
        );
    }
    let capped = logits.clone();
    residual_add(&mut logits, &orig);
    for ((&x, &y), z) in orig.iter().zip(&logits).zip(capped) {
        assert_eq!(y, x + z);
    }
}

pub fn apply_post_norm_residual_slice(r: &mut [f32], y: &[f32], w: &[f32], inv_rms: f32) {
    assert!(r.len() == y.len() && w.len() >= r.len());
    #[cfg(not(target_arch = "riscv32"))]
    for ((a, b), c) in r.iter_mut().zip(y).zip(w) {
        *a += b * inv_rms * (1. + c)
    }
    #[cfg(target_arch = "riscv32")]
    unsafe {
        rvv::apply_post_norm_residual(r, y, w, inv_rms);
    }
}

/// Convert finite values with ties to even. Source and destination are contiguous.
pub fn pack_bf16(x: &[f32], out: &mut [u16]) {
    assert_eq!(x.len(), out.len());
    #[cfg(not(target_arch = "riscv32"))]
    for (a, b) in x.iter().zip(out) {
        let u = a.to_bits();
        *b = (u.wrapping_add(0x7fff + ((u >> 16) & 1)) >> 16) as u16;
    }
    #[cfg(target_arch = "riscv32")]
    unsafe {
        crate::tt_bare::trisc2::rvv::pack_bf16_rne(x, out);
    }
}

/// Row-major K x 64 to headerless Right, ordered by 16x16 faces.
pub fn pack_bf16_right_panel(x: &[f32], out: &mut [u16]) {
    assert!(
        x.len() == out.len() && x.len().is_multiple_of(1024) && (1024..=65536).contains(&x.len())
    );
    for (src, dst) in x
        .as_chunks::<1024>()
        .0
        .iter()
        .zip(out.as_chunks_mut::<1024>().0.iter_mut())
    {
        for (r, row) in src.as_chunks::<64>().0.iter().enumerate() {
            for (c, face) in row.as_chunks::<16>().0.iter().enumerate() {
                let i = c * 256 + r * 16;
                pack_bf16(face, &mut dst[i..i + 16]);
            }
        }
    }
}

#[test]
fn distributed_norm() {
    use crate::cpu_ref::reference_norm;
    let x: Vec<_> = (0..H).map(|i| (i % 51) as f32 / 13. - 2.).collect();
    let w: Vec<_> = x.iter().map(|a| a * 0.21).collect();
    for size in [208, 416, 197] {
        for kind in [Norm::Post, Norm::Centered, Norm::Direct, Norm::Scaleless] {
            let mut expected = x.clone();
            let weights = if matches!(kind, Norm::Scaleless) {
                &[][..]
            } else {
                &w
            };
            reference_norm(
                &mut expected,
                weights,
                if matches!(kind, Norm::Direct) { 0. } else { 1. },
                if matches!(kind, Norm::Post) {
                    1e-8
                } else {
                    1e-5
                },
            );
            let inv = inverse_rms(x.chunks(size).map(sum_sq_slice).sum(), H, kind);
            let mut actual = x.clone();
            for (i, a) in actual.chunks_mut(size).enumerate() {
                if matches!(kind, Norm::Post) {
                    let y = &x[i * size..i * size + a.len()];
                    apply_post_norm_residual_slice(a, y, &w[i * size..], inv);
                    residual_add(&mut expected[i * size..i * size + y.len()], y);
                } else {
                    apply_norm_slice(a, &w[i * size..], inv, kind)
                }
            }
            assert!(crate::cpu_ref::compare(&actual, &expected).0 < 2e-5);
        }
    }
}

#[test]
fn right_faces_and_ties() {
    use tt_bare::{dataflow::Local, matrix::*};
    for k in [16, 64, 128, 512, 1024] {
        let loc = |a| Local::new(a, Format::Bf16.bytes(k)).unwrap();
        let t = Tile::new(
            Format::Bf16,
            Fidelity::HiFi2,
            k,
            Left::new(loc(0x20000)),
            Right::new(loc(0x40000)),
            Output::new(Local::new(0x60000, 16384).unwrap()),
        )
        .unwrap();
        let x: Vec<_> = (0..k * 64)
            .map(|i| {
                f32::from_bits(
                    (0x3000 + i % 8192) << 16
                        | [32767, 32768, 32768, 32769][i as usize % 4]
                        | (i >> 13 & 1) << 31,
                )
            })
            .collect();
        let mut dst = vec![0; x.len()];
        pack_bf16_right_panel(&x, &mut dst);
        for (i, a) in x.iter().enumerate() {
            let bits = a.to_bits();
            let hi = bits >> 16;
            let lo = bits & 65535;
            assert_eq!(
                dst[t.right_index(i as u32 / 64, i as u32 % 64)],
                (hi + u32::from(lo > 32768 || lo == 32768 && hi % 2 == 1)) as u16
            );
        }
    }
}

/// Pack up to 64 token-major vectors directly into a K x 64 Right
/// panel. Use K=64 for Phase 3 activation strips and K=128 for K^T.
/// Zero padding makes the tail safe to feed to a full-width product.
pub fn pack_bf16_token_panel(x: &[f32], depth: usize, out: &mut [u16]) {
    assert!((16..=1024).contains(&depth) && depth.is_multiple_of(16));
    assert!(out.len() == depth * 64 && x.len() <= out.len() && x.len().is_multiple_of(depth));
    if x.len() < out.len() {
        out.fill(0)
    }
    for (col, token) in x.chunks_exact(depth).enumerate() {
        for (face, src) in token.as_chunks::<16>().0.iter().enumerate() {
            let i = face * 1024 + col / 16 * 256 + col % 16;
            #[cfg(not(target_arch = "riscv32"))]
            {
                let mut bits = [0; 16];
                pack_bf16(src, &mut bits);
                for (k, u) in bits.into_iter().enumerate() {
                    out[i + 16 * k] = u
                }
            }
            #[cfg(target_arch = "riscv32")]
            unsafe {
                // One 16-lane vector per face column. Stride is in bytes.
                crate::tt_bare::trisc2::rvv::pack_bf16_strided(src, out, i, 32);
            }
        }
    }
}

#[test]
fn token_strips() {
    for (k, b) in [(64, 1), (64, 31), (128, 64), (512, 49)] {
        let x: Vec<_> = (0..b * k).map(|i| i as f32 - 213.).collect();
        let mut transposed = vec![0.; 64 * k];
        for (i, &a) in x.iter().enumerate() {
            transposed[i % k * 64 + i / k] = a
        }
        let mut expected = vec![0; 64 * k];
        let mut got = vec![u16::MAX; 64 * k];
        pack_bf16_right_panel(&transposed, &mut expected);
        pack_bf16_token_panel(&x, k, &mut got);
        assert_eq!(got, expected);
    }
}

// Standalone packer. Stage depth x 64 FP32 at X and read BF16 at
// 0x60000. The launch argument is the depth (16..=1024, step 16).
// For token-major input, OR the live token count into bits 16..22.
#[cfg(not(target_arch = "riscv32"))]
#[tt_bare::tile(module = "src/ondevice_ops.rs")]
pub mod bf16_panel {
    #[trisc2]
    fn pack(tile: u32, arg: u32) -> u32 {
        let depth = arg & 65535;
        let tokens = (arg >> 16) as usize;
        assert!(tokens <= 64);
        assert!((16..=1024).contains(&depth) && depth % 16 == 0);
        let n = depth as usize * 64;
        unsafe {
            let dst = core::slice::from_raw_parts_mut(0x60000 as *mut u16, n);
            if tokens == 0 {
                ondevice_ops::pack_bf16_right_panel(ondevice_ops::buf(ondevice_ops::X, n), dst)
            } else {
                ondevice_ops::pack_bf16_token_panel(
                    ondevice_ops::buf(ondevice_ops::X, tokens * depth as usize),
                    depth as usize,
                    dst,
                )
            }
        }
        tile
    }
}

// Compact Newton loops for the batched resident images.
#[cfg(any(test, target_arch = "riscv32"))]
#[inline(never)]
pub fn small_inverse(sum: f32, width: usize, kind: Norm) -> f32 {
    #[inline(never)]
    fn quotient(x: f32, y: f32) -> f32 {
        let mut r = f32::from_bits(0x7ef311c3u32.wrapping_sub(y.to_bits()));
        for _ in 0..core::hint::black_box(4) {
            r = madd(r, madd(-y, r, 1.), r)
        }
        let q = mul(x, r);
        madd(r, madd(-q, y, x), q)
    }
    let x = add(
        quotient(sum, width as f32),
        if matches!(kind, Norm::Post) {
            1e-8
        } else {
            1e-5
        },
    );
    let mut r = f32::from_bits(0x5f375a86 - (x.to_bits() >> 1));
    for _ in 0..core::hint::black_box(4) {
        r = mul(r, madd(mul(-0.5, x), mul(r, r), 1.5))
    }
    let s = mul(x, r);
    quotient(1., madd(mul(0.5, r), madd(-s, s, x), s))
}

#[test]
fn compact_norm_rounding() {
    for width in [128, 6656] {
        for kind in [Norm::Post, Norm::Centered, Norm::Scaleless] {
            for sum in [0., 1e-10, 1., 47.5, 65536., 1e10] {
                assert_eq!(
                    small_inverse(sum, width, kind).to_bits(),
                    inverse_rms(sum, width, kind).to_bits()
                );
            }
        }
    }
}

/// Muse-Glimmer TRISC2 RVV kernels separated from tt_bare's generic hardware SDK.
#[cfg(target_arch = "riscv32")]
pub mod rvv {
    #[inline(always)]
    pub unsafe fn gather_faces(src: u32, dst: u32) {
        unsafe {
            core::arch::asm!(
                ".option push", ".option arch,+zve32x",
                "vsetivli zero,16,e32,m4,ta,ma",
                ".rept 4","vle32.v v4,({src})","vse32.v v4,({dst})",
                "addi {src},{src},512","addi {dst},{dst},64",".endr",".option pop",
                src=inout(reg) src=>_,
                dst=inout(reg) dst=>_,
                out("v4") _, out("v5") _, out("v6") _, out("v7") _,);
        }
    }
    #[inline(always)]
    pub unsafe fn apply_post_norm_residual(r: &mut [f32], y: &[f32], w: &[f32], inv_rms: f32) {
        unsafe {
            core::arch::asm!(
                ".option push",".option arch,+f,+zve32f",
                "fmv.w.x ft0,{inv}","fmv.w.x ft1,{one}",
                "2:","vsetvli {vl},{n},e32,m8,ta,ma",
                "vle32.v v8,({y})","vle32.v v16,({w})","vle32.v v24,({r})",
                "vfmul.vf v8,v8,ft0","vfadd.vf v16,v16,ft1","vfmul.vv v8,v8,v16",
                "vfadd.vv v24,v24,v8","vse32.v v24,({r})",
                "sub {n},{n},{vl}","slli {vl},{vl},2","add {r},{r},{vl}",
                "add {w},{w},{vl}","add {y},{y},{vl}","bnez {n},2b",".option pop",
                vl=out(reg)_,inv=in(reg)inv_rms.to_bits(),one=in(reg)1f32.to_bits(),
                r=inout(reg)r.as_mut_ptr()=>_,y=inout(reg)y.as_ptr()=>_,
                w=inout(reg)w.as_ptr()=>_,n=inout(reg)r.len()=>_,
                out("ft0") _, out("ft1") _, out("v8") _, out("v9") _, out("v10") _, out("v11") _, out("v12") _, out("v13") _,
                out("v14") _, out("v15") _, out("v16") _, out("v17") _, out("v18") _, out("v19") _, out("v20") _, out("v21") _,
                out("v22") _, out("v23") _, out("v24") _, out("v25") _, out("v26") _, out("v27") _, out("v28") _, out("v29") _,
                out("v30") _, out("v31") _,);
        }
    }
    /// Gate may equal dst. A non-null up projection selects SwiGLU.
    /// Constants: clamp, log2(e), ln2 high/low, one, inverse denominator,
    /// input scale and output scale.
    #[inline(always)]
    pub unsafe fn gated_silu_or_softcap(
        dst: *mut f32,
        n: usize,
        gate: *const f32,
        up: *const f32,
        cap: bool,
        constants: &[f32; 8],
        poly: &[f32; 8],
    ) {
        let poly = poly.as_ptr();
        unsafe {
            core::arch::asm!(
                ".option push",".option arch,+f,+zve32f",
                "flw ft0,0({c})","flw ft1,4({c})","flw ft2,8({c})","flw ft3,12({c})",
                "flw ft4,16({c})","flw ft5,20({c})","fneg.s ft6,ft0","flw fa0,24({c})","flw fa1,28({c})",
                "2:","vsetvli {vl},{n},e32,m8,ta,ma","vle32.v v0,({gate})",
                "vfneg.v v0,v0","vfmul.vf v0,v0,fa0","vfmin.vf v0,v0,ft0","vfmax.vf v24,v0,ft6",
                "vfmul.vf v8,v24,ft1","vfcvt.x.f.v v8,v8","vfcvt.f.x.v v0,v8",
                "vfnmsac.vf v24,ft2,v0","vfnmsac.vf v24,ft3,v0",
                "li {tmp},127","vadd.vx v8,v8,{tmp}","vsll.vi v8,v8,23",
                "flw ft7,0({poly})","vfmv.v.f v16,ft7","addi {tmp},{poly},4",
                "3:","flw ft7,0({tmp})","vfmul.vv v16,v16,v24","vfadd.vf v16,v16,ft7",
                "addi {tmp},{tmp},4","bne {tmp},{end},3b",
                "vfmul.vv v16,v16,v8","vfadd.vf v16,v16,ft4",
                "li {tmp},0x7ef311c3","vrsub.vx v8,v16,{tmp}","li {tmp},4",
                "5:","vfmv.v.f v24,ft4","vfnmsac.vv v24,v16,v8","vfmacc.vv v8,v24,v8",
                "addi {tmp},{tmp},-1","bnez {tmp},5b",
                "beqz {cap},6f",
                "vfadd.vv v0,v8,v8","vfsub.vf v0,v0,ft4","vfmul.vf v0,v0,fa1","j 4f",
                "6:","vle32.v v0,({dst})","vfmul.vf v0,v0,ft5","vfmul.vv v0,v0,v8",
                "beqz {up},4f","vle32.v v24,({up})","vfmul.vv v0,v0,v24",
                "slli {tmp},{vl},2","add {up},{up},{tmp}",
                "4:","vse32.v v0,({dst})","sub {n},{n},{vl}","slli {vl},{vl},2",
                "add {dst},{dst},{vl}","add {gate},{gate},{vl}","bnez {n},2b",".option pop",
                cap=in(reg)cap as u32,c=in(reg)constants.as_ptr(),poly=in(reg)poly,end=in(reg)poly.add(8),
                vl=out(reg)_,tmp=out(reg)_,gate=inout(reg)gate=>_,dst=inout(reg)dst=>_,
                up=inout(reg)up=>_,n=inout(reg)n=>_,
                out("ft0") _, out("ft1") _, out("ft2") _, out("ft3") _, out("ft4") _, out("ft5") _, out("ft6") _, out("ft7") _,
                out("fa0") _, out("fa1") _, out("v0") _, out("v1") _, out("v2") _, out("v3") _, out("v4") _, out("v5") _,
                out("v6") _, out("v7") _, out("v8") _, out("v9") _, out("v10") _, out("v11") _, out("v12") _, out("v13") _,
                out("v14") _, out("v15") _, out("v16") _, out("v17") _, out("v18") _, out("v19") _, out("v20") _, out("v21") _,
                out("v22") _, out("v23") _, out("v24") _, out("v25") _, out("v26") _, out("v27") _, out("v28") _, out("v29") _,
                out("v30") _, out("v31") _,
            );
        }
    }
    /// Weights are read only when weighted is true.
    #[inline(always)]
    pub unsafe fn apply_norm(x: &mut [f32], w: &[f32], weighted: bool, inv: f32, offset: f32) {
        unsafe {
            core::arch::asm!(
                ".option push",".option arch,+f,+zve32f",
                "fmv.w.x ft0,{inv}","fmv.w.x ft1,{offset}",
                "2:","vsetvli {vl},{n},e32,m8,ta,ma","vle32.v v8,({x})","vfmul.vf v8,v8,ft0",
                "beqz {weighted},3f","vle32.v v16,({w})","vfadd.vf v16,v16,ft1","vfmul.vv v8,v8,v16",
                "3:","vse32.v v8,({x})","sub {n},{n},{vl}","slli {vl},{vl},2",
                "add {x},{x},{vl}","add {w},{w},{vl}","bnez {n},2b",".option pop",
                vl=out(reg)_,x=inout(reg)x.as_mut_ptr()=>_,w=inout(reg)w.as_ptr()=>_,
                n=inout(reg)x.len()=>_,weighted=in(reg)weighted as u32,
                inv=in(reg)inv.to_bits(),offset=in(reg)offset.to_bits(),
                out("ft0") _, out("ft1") _, out("v8") _, out("v9") _, out("v10") _, out("v11") _, out("v12") _, out("v13") _,
                out("v14") _, out("v15") _, out("v16") _, out("v17") _, out("v18") _, out("v19") _, out("v20") _, out("v21") _,
                out("v22") _, out("v23") _,
            );
        }
    }
    /// Centered RMS normalization in blocks of 32 floats.
    #[inline(always)]
    pub unsafe fn centered_into(x: &[f32], w: &[f32], y: &mut [f32], inv: f32) {
        unsafe {
            core::arch::asm!(
                ".option push",".option arch,+f,+zve32f",
                "fmv.w.x ft0,{inv}","fmv.w.x ft1,{one}",
                "vsetvli t0,zero,e32,m8,ta,ma","2:",
                "vle32.v v8,({x})","vle32.v v16,({w})",
                "vfmul.vf v8,v8,ft0","vfadd.vf v16,v16,ft1","vfmul.vv v8,v8,v16",
                "vse32.v v8,({y})","addi {x},{x},128","addi {w},{w},128","addi {y},{y},128",
                "bne {x},{end},2b",".option pop",
                inv=in(reg)inv.to_bits(),one=in(reg)1f32.to_bits(),
                x=inout(reg)x.as_ptr()=>_,w=inout(reg)w.as_ptr()=>_,y=inout(reg)y.as_mut_ptr()=>_,
                end=in(reg)x.as_ptr().add(x.len()),out("t0") _,
                out("ft0") _, out("ft1") _, out("v8") _, out("v9") _, out("v10") _, out("v11") _, out("v12") _, out("v13") _,
                out("v14") _, out("v15") _, out("v16") _, out("v17") _, out("v18") _, out("v19") _, out("v20") _, out("v21") _,
                out("v22") _, out("v23") _,);
        }
    }
    #[inline(always)]
    pub unsafe fn scale_gate_128(scale: f32, x: u32, g: u32) {
        unsafe {
            core::arch::asm!(
                ".option push",".option arch,+f,+zve32f",
                "fmv.w.x ft0,{scale}","li {n},128","2:","vsetvli {vl},{n},e32,m8,ta,ma",
                "vle32.v v8,({x})","vle32.v v16,({g})","vfmul.vf v8,v8,ft0","vfmul.vv v8,v8,v16","vse32.v v8,({x})",
                "sub {n},{n},{vl}","slli {vl},{vl},2","add {x},{x},{vl}","add {g},{g},{vl}","bnez {n},2b",".option pop",
                scale=in(reg)scale.to_bits(),x=inout(reg)x=>_,g=inout(reg)g=>_,n=out(reg)_,vl=out(reg)_,
                out("ft0") _, out("v8") _, out("v9") _, out("v10") _, out("v11") _, out("v12") _, out("v13") _, out("v14") _,
                out("v15") _, out("v16") _, out("v17") _, out("v18") _, out("v19") _, out("v20") _, out("v21") _, out("v22") _,
                out("v23") _,);
        }
    }
    #[inline(always)]
    pub unsafe fn accumulate_4x16(y: *mut f32, d: *const f32, alpha: f32) {
        unsafe {
            core::arch::asm!(
                ".option push",".option arch,+f,+zve32f",
                "fmv.w.x ft0,{alpha}","vsetivli zero,16,e32,m4,ta,ma",
                ".rept 4","vle32.v v4,({y})","vle32.v v8,({d})",
                "vfmacc.vf v8,ft0,v4","vse32.v v8,({y})",
                "addi {y},{y},64","addi {d},{d},512",".endr",".option pop",
                y=inout(reg)y=>_,d=inout(reg)d=>_,alpha=in(reg)alpha.to_bits(),
                out("ft0") _, out("v4") _, out("v5") _, out("v6") _, out("v7") _, out("v8") _, out("v9") _, out("v10") _,
                out("v11") _,);
        }
    }
    #[inline(always)]
    pub unsafe fn rescale_pv(state: u32, q: u32) {
        unsafe {
            core::arch::asm!(
                ".option push",".option arch,+f,+zve32f",
                "vsetivli zero,16,e32,m4,ta,ma",
                "2:","lw {x},8({s})","beq {x},{one},5f","fmv.w.x ft0,{x}",
                "li {h},2","mv {p},{q}",
                "3:",".rept 2",
                "vle32.v v4,({p})","addi {n},{p},512","vle32.v v8,({n})",
                "vfmul.vf v4,v4,ft0","vfmul.vf v8,v8,ft0",
                "vse32.v v4,({p})","vse32.v v8,({n})","addi {p},{p},1024",".endr",
                "add {p},{p},{skip}","addi {h},{h},-1","bnez {h},3b",
                "5:","addi {s},{s},12","addi {q},{q},64","andi {x},{q},511",
                "bnez {x},6f","addi {q},{q},1536","6:","bne {s},{end},2b",
                "fence rw,rw",".option pop",
                s=inout(reg)state=>_,end=in(reg)state+768,q=inout(reg)q=>_,
                one=in(reg)1f32.to_bits(),skip=in(reg)14336,x=out(reg)_,p=out(reg)_,h=out(reg)_,n=out(reg)_,
                out("ft0") _, out("v4") _, out("v5") _, out("v6") _, out("v7") _, out("v8") _, out("v9") _, out("v10") _,
                out("v11") _,);
        }
    }
    /// Update 64 packed 12-byte row states from Dst. Poly has eight coefficients.
    #[inline(always)]
    pub unsafe fn softmax_prefill(constants: &[f32; 7], poly: *const f32, state: u32) {
        unsafe {
            core::arch::asm!(
                ".option push",".option arch,+f,+zve32f",
                "flw ft0,0({c})","flw ft1,4({c})","flw ft2,8({c})","flw ft3,12({c})",
                "flw ft4,16({c})","flw ft5,20({c})","flw ft6,24({c})",
                "vsetivli zero,16,e32,m4,ta,ma",
                "2:","vlse32.v v4,({d}),{ds}","vlse32.v v8,({s}),{ss}",
                "vfmul.vf v4,v4,ft0","vfsub.vv v12,v4,v8","vmflt.vv v0,v4,v8",
                "vfmax.vv v4,v4,v8","vsse32.v v4,({s}),{ss}",
                "vfabs.v v12,v12","vfneg.v v12,v12","vfmax.vf v12,v12,ft5",
                "vfmul.vf v16,v12,ft1","vfadd.vf v16,v16,ft2","vsll.vi v20,v16,23",
                "vfsub.vf v16,v16,ft2","vfnmsac.vf v12,ft3,v16","vfnmsac.vf v12,ft4,v16",
                "flw ft7,0({p})","vfmv.v.f v16,ft7",
                " .set pf_coeff,4",".rept 7","flw ft7,pf_coeff({p})","vfmv.v.f v24,ft7",
                "vfmadd.vv v16,v12,v24",".set pf_coeff,pf_coeff+4",".endr",
                "vadd.vv v16,v16,v20","vfmv.v.f v8,ft6",
                "vmerge.vvm v12,v8,v16,v0","vmerge.vvm v4,v16,v8,v0",
                "addi {s},{s},4","vlse32.v v20,({s}),{ss}","vlse32.v v24,({sum}),{ds}",
                "vfmul.vv v24,v24,v12","vfmacc.vv v24,v20,v4","vsse32.v v24,({s}),{ss}",
                "addi {s},{s},4","vsse32.v v4,({s}),{ss}",
                ".rept 8","vsse32.v v12,({d}),{ds}","addi {d},{d},8",".endr",
                "addi {d},{d},960","addi {s},{s},184","addi {sum},{sum},1024","bne {s},{end},2b",
                "fence rw,rw",".option pop",
                c=in(reg)constants.as_ptr(),p=in(reg)poly,ds=in(reg)64,ss=in(reg)12,
                d=inout(reg)0xffbdc000u32=>_,sum=inout(reg)0xffbdd000u32=>_,s=inout(reg)state=>_,end=in(reg)state+768,
                out("ft0") _, out("ft1") _, out("ft2") _, out("ft3") _, out("ft4") _, out("ft5") _, out("ft6") _, out("ft7") _,
                out("v0") _, out("v4") _, out("v5") _, out("v6") _, out("v7") _, out("v8") _, out("v9") _, out("v10") _,
                out("v11") _, out("v12") _, out("v13") _, out("v14") _, out("v15") _, out("v16") _, out("v17") _, out("v18") _,
                out("v19") _, out("v20") _, out("v21") _, out("v22") _, out("v23") _, out("v24") _, out("v25") _, out("v26") _,
                out("v27") _,);
        }
    }
    /// Update n nonempty 12-byte row states from Dst. Poly has eight coefficients.
    #[inline(always)]
    pub unsafe fn softmax_block(constants: &[f32; 7], poly: *const f32, state: u32, n: usize) {
        unsafe {
            core::arch::asm!(
                ".option push",".option arch,+f",
                "flw ft0,0({c})","flw ft1,4({c})","flw ft2,8({c})","flw ft3,12({c})",
                "flw ft4,16({c})","flw ft5,20({c})","flw ft6,24({c})",
                "2:","flw fa0,0({d})","flw fa1,0({s})","flw fa2,4({s})",
                "fmul.s fa0,fa0,ft0","fsub.s fa3,fa0,fa1","fmax.s fa4,fa0,fa1",
                "flt.s {lt},fa0,fa1","fsgnjn.s fa3,fa3,ft6","fmax.s fa3,fa3,ft5",
                "fmul.s fa5,fa3,ft1","fadd.s fa5,fa5,ft2","fmv.x.w {k},fa5",
                "fsub.s fa5,fa5,ft2","slli {k},{k},23",
                "fnmsub.s fa3,fa5,ft3,fa3","fnmsub.s fa3,fa5,ft4,fa3",
                "flw ft7,0({p})",".set ci,4",".rept 7","flw fa6,ci({p})","fmadd.s ft7,ft7,fa3,fa6",".set ci,ci+4",".endr",
                "fmv.x.w {v},ft7","add {v},{v},{k}","fmv.w.x ft7,{v}",
                "flw fa7,0({sum})","fmv.s fa5,ft6","beqz {lt},3f","fmv.s fa5,ft7","fmv.s ft7,ft6",
                "3:","fmul.s fa7,fa7,fa5","fmadd.s fa2,fa2,ft7,fa7","fsw fa4,0({s})","fsw fa2,4({s})","fsw ft7,8({s})",
                ".set lane,0",".rept 8","fsw fa5,lane({d})",".set lane,lane+8",".endr",
                "addi {s},{s},12","addi {d},{d},64","addi {sum},{sum},64","bne {s},{end},2b",".option pop",
                c=in(reg)constants.as_ptr(),p=in(reg)poly,lt=out(reg)_,v=out(reg)_,k=out(reg)_,
                d=inout(reg)0xffbdc000u32=>_,sum=inout(reg)0xffbdd000u32=>_,s=inout(reg)state=>_,end=in(reg)state+n as u32*12,
                out("ft0") _, out("ft1") _, out("ft2") _, out("ft3") _, out("ft4") _, out("ft5") _, out("ft6") _, out("ft7") _,
                out("fa0") _, out("fa1") _, out("fa2") _, out("fa3") _, out("fa4") _, out("fa5") _, out("fa6") _, out("fa7") _,);
        }
    }
    /// Read four 16-float faces spaced 512 bytes apart. Output BF16 faces
    /// are 2048 bytes apart. Decode uses a cubic, prefill a degree-seven polynomial.
    #[inline(always)]
    pub unsafe fn softmax_full_row<const DECODE: bool>(
        scores: *const f32,
        dst: *mut u16,
        c: &[f32; 5],
        p: *const f32,
        old: f32,
    ) -> (f32, f32) {
        let mut max = old.to_bits();
        let sum;
        unsafe {
            core::arch::asm!(
                ".option push",".option arch,+f,+zve32f",
                "flw ft0,0({c})","flw ft1,4({c})","flw ft2,8({c})","flw ft3,12({c})","flw ft4,16({c})",
                "vsetivli zero,16,e32,m4,ta,ma","vmv.s.x v0,{max}",
                "mv {x},{scores}","vmv.v.x v24,{max}",
                ".rept 4","vle32.v v4,({x})","vfmul.vf v4,v4,ft0","vfmax.vv v24,v4,v24","addi {x},{x},512",".endr",
                "vfredmax.vs v0,v24,v0","vmv.v.i v24,0","vmv.x.s {max},v0","fmv.w.x ft5,{max}","vmv.s.x v0,zero",
                "mv {x},{scores}","li {tmp},127",
                ".if {decode}","flw ft6,12({p})","vfmv.v.f v28,ft6",".endif",
                "2:","vsetivli zero,16,e32,m4,ta,ma","vle32.v v4,({x})",
                "vfmul.vf v4,v4,ft0","vfsub.vf v4,v4,ft5","vfmax.vf v12,v4,ft4",
                ".if {decode}","vfmul.vf v12,v12,ft1","vfadd.vf v8,v12,ft2",
                "vfsub.vf v4,v8,ft2","vfsub.vv v12,v12,v4",".else",
                "vfmul.vf v8,v12,ft1","vfcvt.x.f.v v8,v8","vfcvt.f.x.v v4,v8",
                "vfnmsac.vf v12,ft2,v4","vfnmsac.vf v12,ft3,v4",
                "vadd.vx v8,v8,{tmp}",".endif","vsll.vi v8,v8,23",
                "flw ft6,0({p})","vfmv.v.f v16,ft6",
                ".set coeff,4",".rept {degree}","flw ft6,coeff({p})","vfmv.v.f v20,ft6","vfmadd.vv v16,v12,v20",".set coeff,coeff+4",".endr",
                ".if {decode}","vfmadd.vv v16,v12,v28","vadd.vv v16,v16,v8",
                ".else","vfmul.vv v16,v16,v8",".endif",
                ".if {decode}","vfadd.vv v24,v16,v24",".else","vfredosum.vs v0,v16,v0",".endif",
                "vsrl.vi v8,v16,16","vand.vi v8,v8,1","vadd.vx v16,v16,{bias}","vadd.vv v16,v16,v8",
                "vsetivli zero,16,e16,m2,ta,ma","vnsrl.wi v12,v16,16","vse16.v v12,({dst})",
                "addi {x},{x},512","add {dst},{dst},{stride}","bne {x},{end},2b",
                "vsetivli zero,16,e32,m4,ta,ma",".if {decode}","vfredosum.vs v0,v24,v0",".endif",
                "vmv.x.s {sum},v0",".option pop",
                degree=const if DECODE {2} else {7},decode=const DECODE as u32,scores=in(reg)scores,end=in(reg)scores.wrapping_add(512),dst=inout(reg)dst=>_,stride=in(reg)2048,bias=in(reg)32767,
                c=in(reg)c.as_ptr(),p=in(reg)p,max=inout(reg)max,sum=lateout(reg)sum,x=out(reg)_,tmp=out(reg)_,
                out("ft0") _, out("ft1") _, out("ft2") _, out("ft3") _, out("ft4") _, out("ft5") _, out("ft6") _, out("v0") _,
                out("v4") _, out("v5") _, out("v6") _, out("v7") _, out("v8") _, out("v9") _, out("v10") _, out("v11") _,
                out("v12") _, out("v13") _, out("v14") _, out("v15") _, out("v16") _, out("v17") _, out("v18") _, out("v19") _,
                out("v20") _, out("v21") _, out("v22") _, out("v23") _, out("v24") _, out("v25") _, out("v26") _, out("v27") _,
                out("v28") _, out("v29") _, out("v30") _, out("v31") _,);
        }
        (f32::from_bits(max), f32::from_bits(sum))
    }
    /// Scale and exponentiate a nonempty row in place.
    #[inline(always)]
    pub unsafe fn softmax_weights(
        x: &mut [f32],
        c: &[f32; 5],
        p: *const f32,
        old: f32,
    ) -> (f32, f32) {
        let mut max = old.to_bits();
        let sum;
        unsafe {
            core::arch::asm!(
                ".option push",".option arch,+f,+zve32f",
                "flw ft0,0({c})","flw ft1,4({c})","flw ft2,8({c})","flw ft3,12({c})","flw ft4,16({c})",
                "vsetivli zero,1,e32,m4,ta,ma","vmv.s.x v0,{max}",
                "mv {a},{x}","mv {n},{len}",
                "2:","vsetvli {vl},{n},e32,m4,ta,ma","vle32.v v4,({a})",
                "vfmul.vf v4,v4,ft0","vfredmax.vs v0,v4,v0",
                "sub {n},{n},{vl}","slli {vl},{vl},2","add {a},{a},{vl}","bnez {n},2b",
                "vmv.x.s {max},v0","fmv.w.x ft5,{max}","vmv.s.x v0,zero",
                "mv {a},{x}","mv {n},{len}",
                "3:","vsetvli {vl},{n},e32,m4,ta,ma","vle32.v v4,({a})",
                "vfmul.vf v4,v4,ft0","vfsub.vf v4,v4,ft5","vfmax.vf v12,v4,ft4",
                "vfmul.vf v8,v12,ft1","vfcvt.x.f.v v8,v8","vfcvt.f.x.v v4,v8",
                "vfnmsac.vf v12,ft2,v4","vfnmsac.vf v12,ft3,v4",
                "li {tmp},127","vadd.vx v8,v8,{tmp}","vsll.vi v8,v8,23",
                "flw ft6,0({p})","vfmv.v.f v16,ft6","addi {tmp},{p},4",
                "4:","flw ft6,0({tmp})","vfmv.v.f v20,ft6","vfmadd.vv v16,v12,v20",
                "addi {tmp},{tmp},4","bne {tmp},{end},4b",
                "vfmul.vv v16,v16,v8","vfredosum.vs v0,v16,v0","vse32.v v16,({a})",
                "sub {n},{n},{vl}","slli {vl},{vl},2","add {a},{a},{vl}","bnez {n},3b",
                "vmv.x.s {sum},v0",".option pop",
                x=in(reg)x.as_mut_ptr(),len=in(reg)x.len(),c=in(reg)c.as_ptr(),
                p=in(reg)p,end=in(reg)p.add(8),max=inout(reg)max,sum=lateout(reg)sum,
                a=out(reg)_,n=out(reg)_,vl=out(reg)_,tmp=out(reg)_,
                out("ft0") _, out("ft1") _, out("ft2") _, out("ft3") _, out("ft4") _, out("ft5") _, out("ft6") _, out("v0") _,
                out("v4") _, out("v5") _, out("v6") _, out("v7") _, out("v8") _, out("v9") _, out("v10") _, out("v11") _,
                out("v12") _, out("v13") _, out("v14") _, out("v15") _, out("v16") _, out("v17") _, out("v18") _, out("v19") _,
                out("v20") _, out("v21") _, out("v22") _, out("v23") _,);
        }
        (f32::from_bits(max), f32::from_bits(sum))
    }
    /// Rotate two 64-float halves using 64 sine and 64 cosine values.
    #[inline(always)]
    pub unsafe fn rope_rotate(addr: u32, table: u32) {
        unsafe {
            core::arch::asm!(
                ".option push",".option arch,+f,+zve32f",
                "vsetivli zero,16,e32,m4,ta,ma",
                "2:","vle32.v v0,({x})","vle32.v v4,({y})",
                "vle32.v v8,({s})","vle32.v v12,({c})",
                "vfmul.vv v16,v0,v12","vfmul.vv v20,v4,v8",
                "vfsub.vv v16,v16,v20",
                "vfmul.vv v20,v0,v8","vfmul.vv v24,v4,v12",
                "vfadd.vv v20,v20,v24",
                "vse32.v v16,({x})","vse32.v v20,({y})",
                "addi {x},{x},64","addi {y},{y},64",
                "addi {s},{s},64","addi {c},{c},64","bne {x},{end},2b",".option pop",
                x=inout(reg)addr=>_,y=inout(reg)addr+256=>_,end=in(reg)addr+256,
                s=inout(reg)table=>_,c=inout(reg)table+256=>_,
                out("v0") _, out("v1") _, out("v2") _, out("v3") _, out("v4") _, out("v5") _, out("v6") _, out("v7") _,
                out("v8") _, out("v9") _, out("v10") _, out("v11") _, out("v12") _, out("v13") _, out("v14") _, out("v15") _,
                out("v16") _, out("v17") _, out("v18") _, out("v19") _, out("v20") _, out("v21") _, out("v22") _, out("v23") _,
                out("v24") _, out("v25") _, out("v26") _, out("v27") _,);
        }
    }
    #[inline(always)]
    pub unsafe fn norm_sfploadi_bf16(r: u32, w: u32, y: u32, inv: f32) {
        unsafe {
            core::arch::asm!(
                ".option push",".option arch,+f,+zve32f",
                "fmv.w.x ft0,{inv}","fmv.w.x ft1,{one}",
                "vsetvli t0,zero,e32,m8,ta,ma","2:",
                "vle32.v v8,({r})","vle32.v v16,({w})",
                "vfmul.vf v8,v8,ft0","vfadd.vf v16,v16,ft1","vfmul.vv v8,v8,v16",
                "vsrl.vi v16,v8,16","vand.vi v16,v16,1","vadd.vv v8,v8,v16","vadd.vx v8,v8,{round}",
                "vsrl.vi v8,v8,16","vor.vx v8,v8,{op}","vse32.v v8,({y})",
                "addi {r},{r},128","addi {w},{w},128","addi {y},{y},128",
                "bne {r},{end},2b",".option pop",
                r=inout(reg)r=>_,w=inout(reg)w=>_,y=inout(reg)y=>_,end=in(reg)r+1024,
                inv=in(reg)inv.to_bits(),one=in(reg)1f32.to_bits(),
                round=in(reg)32767u32,op=in(reg)0x71400000u32,out("t0") _,
                out("ft0") _, out("ft1") _, out("v8") _, out("v9") _, out("v10") _, out("v11") _, out("v12") _, out("v13") _,
                out("v14") _, out("v15") _, out("v16") _, out("v17") _, out("v18") _, out("v19") _, out("v20") _, out("v21") _,
                out("v22") _, out("v23") _,);
        }
    }
    #[inline(always)]
    pub unsafe fn sum_26_strided(sums: u32) -> f32 {
        let bits;
        unsafe {
            core::arch::asm!(
                ".option push",".option arch,+f","fmv.w.x ft0,zero",
                ".set norm_off,0",".rept 13",
                "flw ft1,norm_off({base})","flw ft2,norm_off+64({base})",
                "fadd.s ft0,ft0,ft1","fadd.s ft0,ft0,ft2",
                ".set norm_off,norm_off+128",".endr",
                "fmv.x.w {bits},ft0",".option pop",
                bits=out(reg)bits,base=in(reg)sums,
                out("ft0") _, out("ft1") _, out("ft2") _,);
        }
        f32::from_bits(bits)
    }
    /// Gather four 16-float rows at 512-byte spacing into 64 contiguous floats.
    #[inline(always)]
    pub unsafe fn untilize_4x16_f32(base: u32, dst: u32) {
        unsafe {
            core::arch::asm!(
                ".option push",".option arch,+zve32x",
                "vsetivli zero,16,e32,m4,ta,ma",
                "vle32.v v4,({a})","addi {a},{a},512",
                "vle32.v v8,({a})","addi {a},{a},512",
                "vle32.v v12,({a})","addi {a},{a},512",
                "vle32.v v16,({a})",
                "vse32.v v4,({d})","addi {d},{d},64",
                "vse32.v v8,({d})","addi {d},{d},64",
                "vse32.v v12,({d})","addi {d},{d},64",
                "vse32.v v16,({d})",".option pop",
                a=inout(reg)base=>_,d=inout(reg)dst=>_,
                out("v4") _, out("v5") _, out("v6") _, out("v7") _, out("v8") _, out("v9") _, out("v10") _, out("v11") _,
                out("v12") _, out("v13") _, out("v14") _, out("v15") _, out("v16") _, out("v17") _, out("v18") _, out("v19") _,);
        }
    }
    /// Write 32 strided 16-element faces from 512 floats or zero when inactive.
    #[inline(always)]
    pub unsafe fn pack_bf16_faces(live: bool, src: u32, dst: u32, stride: u32) {
        unsafe {
            core::arch::asm!(
                ".option push",".option arch,+zve32x",
                "vsetivli zero,16,e16,m2,ta,ma","vmv.v.i v12,0",
                "2:","beqz {live},3f",
                "vsetivli zero,16,e32,m4,ta,ma","vle32.v v4,({src})",
                "vsrl.vi v8,v4,16","vand.vi v8,v8,1","vadd.vx v4,v4,{bias}",
                "vadd.vv v4,v4,v8","vsetivli zero,16,e16,m2,ta,ma",
                "vnsrl.wi v12,v4,16",
                "3:","vse16.v v12,({dst})","addi {src},{src},64",
                "add {dst},{dst},{stride}","bne {src},{end},2b",".option pop",
                live=in(reg)live as u32,src=inout(reg)src=>_,end=in(reg)src+2048,
                dst=inout(reg)dst=>_,stride=in(reg)stride,bias=in(reg)32767,
                out("v4") _, out("v5") _, out("v6") _, out("v7") _, out("v8") _, out("v9") _, out("v10") _, out("v11") _,
                out("v12") _, out("v13") _,);
        }
    }
    /// Widen two 128-element BF16 vectors spaced 512 bytes apart.
    #[inline(always)]
    pub unsafe fn unpack_bf16_pair_to_f32(src: u32, kv: u32) {
        unsafe {
            core::arch::asm!(
                ".option push",".option arch,+zve32x",
                "vsetvli t0,zero,e16,m4,ta,ma","2:",
                "vle16.v v4,({a})","vle16.v v8,({b})",
                "vsetvli zero,zero,e32,m8,ta,ma",
                "vzext.vf2 v16,v4","vzext.vf2 v24,v8",
                "vsll.vi v16,v16,16","vsll.vi v24,v24,16",
                "vse32.v v16,({k})","vse32.v v24,({v})",
                "addi {a},{a},64","addi {b},{b},64","addi {k},{k},128","addi {v},{v},128",
                "vsetvli zero,zero,e16,m4,ta,ma","bne {a},{end},2b",".option pop",
                a=inout(reg)src=>_,b=inout(reg)src+512=>_,end=in(reg)src+256,
                k=inout(reg)kv=>_,v=inout(reg)kv+512=>_,out("t0") _,
                out("v4") _, out("v5") _, out("v6") _, out("v7") _, out("v8") _, out("v9") _, out("v10") _, out("v11") _,
                out("v16") _, out("v17") _, out("v18") _, out("v19") _, out("v20") _, out("v21") _, out("v22") _, out("v23") _,
                out("v24") _, out("v25") _, out("v26") _, out("v27") _, out("v28") _, out("v29") _, out("v30") _, out("v31") _,);
        }
    }
    /// Round n floats in blocks of 32 and form SFPLOADI words in place.
    #[inline(always)]
    pub unsafe fn encode_sfploadi_bf16(a: u32, n: u32) {
        unsafe {
            core::arch::asm!(
                ".option push",".option arch,+f,+zve32f",
                "vsetvli t0,zero,e32,m8,ta,ma","2:",
                "vle32.v v8,({a})","vsrl.vi v16,v8,16","vand.vi v16,v16,1","vadd.vv v8,v8,v16","vadd.vx v8,v8,{round}",
                "vsrl.vi v8,v8,16","vor.vx v8,v8,{op}","vse32.v v8,({a})",
                "addi {a},{a},128","bne {a},{end},2b",".option pop",
                a=inout(reg)a=>_,end=in(reg)a+n*4,
                round=in(reg)32767u32,op=in(reg)0x71400000u32,out("t0") _,
                out("v8") _, out("v9") _, out("v10") _, out("v11") _, out("v12") _, out("v13") _, out("v14") _, out("v15") _,
                out("v16") _, out("v17") _, out("v18") _, out("v19") _, out("v20") _, out("v21") _, out("v22") _, out("v23") _,);
        }
    }
    #[inline(always)]
    pub unsafe fn update_128(acc: &mut [f32], v: &[f32], a: f32, b: f32) {
        unsafe {
            core::arch::asm!(
                ".option push",".option arch,+f,+zve32f",
                "vsetvli t0,zero,e32,m8,ta,ma","fmv.w.x ft0,{a}","fmv.w.x ft1,{b}",
                "2:","vle32.v v8,({x})","vle32.v v16,({y})",
                "vfmul.vf v8,v8,ft0","vfmacc.vf v8,ft1,v16","vse32.v v8,({x})",
                "addi {x},{x},128","addi {y},{y},128","bne {x},{end},2b",".option pop",
                out("t0") _,x=inout(reg)acc.as_mut_ptr()=>_,y=inout(reg)v.as_ptr()=>_,
                end=in(reg)acc.as_ptr().add(128),a=in(reg)a.to_bits(),b=in(reg)b.to_bits(),
                out("ft0") _, out("ft1") _, out("v8") _, out("v9") _, out("v10") _, out("v11") _, out("v12") _, out("v13") _,
                out("v14") _, out("v15") _, out("v16") _, out("v17") _, out("v18") _, out("v19") _, out("v20") _, out("v21") _,
                out("v22") _, out("v23") _,
            );
        }
    }
}
