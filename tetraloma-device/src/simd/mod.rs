//! A feature check grants an architecture token once per chunk. Only its
//! module can construct it. Creating a vector from scratch requires that
//! token, so arithmetic on existing vectors needs no further checks.

mod scalar;
use scalar::{Scalar, Single};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SimdTier {
    Scalar,
    Neon,
    Avx2Fma,
    Avx512,
}

impl SimdTier {
    pub(crate) fn register_bits(self) -> usize {
        match self {
            Self::Scalar => 64,
            Self::Neon => 128,
            Self::Avx2Fma => 256,
            Self::Avx512 => 512,
        }
    }

    pub(crate) fn lanes<F>(self) -> usize {
        match self {
            Self::Scalar => 1,
            _ => self.register_bits() / 8 / size_of::<F>(),
        }
    }

    fn supported(self) -> bool {
        match self {
            Self::Scalar => true,
            #[cfg(target_arch = "aarch64")]
            Self::Neon => std::arch::is_aarch64_feature_detected!("neon"),
            #[cfg(target_arch = "x86_64")]
            Self::Avx512 => {
                is_x86_feature_detected!("avx512f")
                    && is_x86_feature_detected!("avx512bw")
                    && is_x86_feature_detected!("avx512dq")
                    && is_x86_feature_detected!("avx512vl")
            }
            #[cfg(target_arch = "x86_64")]
            Self::Avx2Fma => is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma"),
            _ => false,
        }
    }

    pub(crate) fn dispatch<C: Chunk>(self, chunk: C) -> C::Output {
        assert!(self.supported(), "unsupported SIMD tier {self:?}");
        match self {
            Self::Scalar => chunk.run(Scalar),
            #[cfg(target_arch = "aarch64")]
            // SAFETY: supported() checked NEON above.
            Self::Neon => unsafe { neon::run(chunk) },
            #[cfg(target_arch = "x86_64")]
            // SAFETY: supported() checked AVX2 and FMA above.
            Self::Avx2Fma => unsafe { avx2::run(chunk) },
            #[cfg(target_arch = "x86_64")]
            // SAFETY: supported() checked AVX-512 F, BW, DQ and VL above.
            Self::Avx512 => unsafe { avx512::run(chunk) },
            _ => unreachable!(),
        }
    }
}

pub(crate) fn active_tier() -> SimdTier {
    use SimdTier::*;
    [Avx512, Avx2Fma, Neon]
        .into_iter()
        .find(|t| t.supported())
        .unwrap_or(Scalar)
}

/// Use `#[inline(always)]` on `run` implementations and their SIMD helpers
/// to keep the loop and its registers inside the target-feature function.
pub(crate) trait Chunk {
    type Output;
    fn run<A: SimdArch>(self, arch: A) -> Self::Output;
}

pub(crate) trait SimdArch: Copy {
    type F32: SimdVec<f32, Arch = Self>;
    type F64: SimdVec<f64, Arch = Self>;
}

/// Ranges within one QuadField tile, including a possibly short last step.
pub(crate) fn tile_steps(
    tile: usize,
    lanes: usize,
    len: usize,
) -> impl Iterator<Item = std::ops::Range<usize>> {
    assert!(crate::policy::is_vector_size(tile) && len <= tile);
    let step = tile.min(lanes);
    (0..len).step_by(step).map(move |i| i..len.min(i + step))
}

pub(crate) trait SimdVec<F: Copy + Default>: Copy {
    type Arch: SimdArch;
    type Mask: Copy;
    const LANES: usize;

    fn splat(arch: Self::Arch, value: F) -> Self;
    fn load(arch: Self::Arch, src: &[F]) -> Self;
    fn store(self, dst: &mut [F]);

    /// A short slice supplies just the active prefix. Pad with positive zero.
    #[inline(always)]
    fn load_masked(arch: Self::Arch, src: &[F]) -> Self {
        assert!(src.len() <= Self::LANES);
        if src.len() == Self::LANES {
            return Self::load(arch, src);
        }
        let mut tmp = [F::default(); 16];
        tmp[..src.len()].copy_from_slice(src);
        Self::load(arch, &tmp)
    }

    #[inline(always)]
    fn store_masked(self, dst: &mut [F]) {
        assert!(dst.len() <= Self::LANES);
        if dst.len() == Self::LANES {
            return self.store(dst);
        }
        let mut tmp = [F::default(); 16];
        self.store(&mut tmp);
        dst.copy_from_slice(&tmp[..dst.len()]);
    }

    fn add(self, b: Self) -> Self;
    fn sub(self, b: Self) -> Self;
    fn mul(self, b: Self) -> Self;
    fn div(self, b: Self) -> Self;
    fn fma(self, b: Self, c: Self) -> Self;
    fn sqrt(self) -> Self;
    fn abs(self) -> Self;
    fn bit_and(self, b: Self) -> Self;
    fn bit_or(self, b: Self) -> Self;
    fn cmp_lt(self, b: Self) -> Self::Mask;
    fn cmp_le(self, b: Self) -> Self::Mask;
    fn cmp_eq(self, b: Self) -> Self::Mask;
    fn mask_and(_: Self::Arch, a: Self::Mask, b: Self::Mask) -> Self::Mask;
    fn mask_or(_: Self::Arch, a: Self::Mask, b: Self::Mask) -> Self::Mask;
    fn select(mask: Self::Mask, yes: Self, no: Self) -> Self;

    // Prefer the number if just one operand is NaN. Equal numbers have
    // identical bits except ±0, where OR picks -0 and AND picks +0.
    #[inline(always)]
    fn min(self, b: Self) -> Self {
        let ordered = Self::select(self.cmp_lt(b), self, b);
        let unequal = Self::select(b.cmp_eq(b), ordered, self);
        Self::select(self.cmp_eq(b), self.bit_or(b), unequal)
    }

    #[inline(always)]
    fn max(self, b: Self) -> Self {
        let ordered = Self::select(b.cmp_lt(self), self, b);
        let unequal = Self::select(b.cmp_eq(b), ordered, self);
        Self::select(self.cmp_eq(b), self.bit_and(b), unequal)
    }

    // Continue a left fold from the preceding register. No padding or
    // synthetic identity participates, even for a single negative zero.
    #[inline(always)]
    fn fold(self, valid: usize, seed: Option<F>, f: impl Fn(F, F) -> F) -> Option<F> {
        assert!(valid <= Self::LANES);
        let mut tmp = [F::default(); 16];
        self.store(&mut tmp);
        seed.into_iter()
            .chain(tmp[..valid].iter().copied())
            .reduce(f)
    }

    #[inline(always)]
    fn reduce_add(self, valid: usize, seed: Option<F>) -> Option<F>
    where
        F: std::ops::Add<Output = F>,
    {
        self.fold(valid, seed, |x, y| x + y)
    }

    #[inline(always)]
    fn reduce_min(self, valid: usize, seed: Option<F>) -> Option<F>
    where
        Single<F>: SimdVec<F>,
    {
        self.fold(valid, seed, |x, y| Single(x).min(Single(y)).0)
    }

    #[inline(always)]
    fn reduce_max(self, valid: usize, seed: Option<F>) -> Option<F>
    where
        Single<F>: SimdVec<F>,
    {
        self.fold(valid, seed, |x, y| Single(x).max(Single(y)).0)
    }
}

// These macros expand inside the private ISA modules. Neither the token
// nor the register wrappers have public constructors.
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
macro_rules! architecture {
    ($features:literal) => {
        use super::{Chunk, SimdArch, SimdVec};

        #[derive(Clone, Copy)]
        pub(super) struct Arch(());
        impl SimdArch for Arch {
            type F32 = F32;
            type F64 = F64;
        }

        #[target_feature(enable = $features)]
        pub(super) unsafe fn run<C: Chunk>(chunk: C) -> C::Output {
            chunk.run(Arch(()))
        }
    };
}

#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
macro_rules! binary {
    ($method:ident, $op:ident) => {
        #[inline(always)]
        fn $method(self, b: Self) -> Self {
            // SAFETY: both registers originate from a checked Arch token.
            Self(unsafe { $op(self.0, b.0) })
        }
    };
}

#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
macro_rules! vector {
    ($name:ident, $f:ty, $n:literal, $reg:ty, $mask:ty,
     $splat:ident, $load:ident, $store:ident,
     $add:ident, $sub:ident, $mul:ident, $div:ident, $sqrt:ident,
     $($extra:tt)*) => {
        #[derive(Clone, Copy)]
        pub(super) struct $name($reg);

        impl SimdVec<$f> for $name {
            type Arch = Arch;
            type Mask = $mask;
            const LANES: usize = $n;

            #[inline(always)]
            fn splat(_: Arch, value: $f) -> Self {
                // SAFETY: Arch certifies the required CPU features.
                Self(unsafe { $splat(value) })
            }

            #[inline(always)]
            fn load(_: Arch, src: &[$f]) -> Self {
                assert!(src.len() >= Self::LANES);
                // SAFETY: Arch certifies the features and the slice holds a
                // whole register. This load needs no extra alignment.
                Self(unsafe { $load(src.as_ptr()) })
            }

            #[inline(always)]
            fn store(self, dst: &mut [$f]) {
                assert!(dst.len() >= Self::LANES);
                // SAFETY: self requires a checked Arch and the exclusive
                // slice holds a whole register, even if unaligned.
                unsafe { $store(dst.as_mut_ptr(), self.0) }
            }

            binary!(add, $add);
            binary!(sub, $sub);
            binary!(mul, $mul);
            binary!(div, $div);

            #[inline(always)]
            fn sqrt(self) -> Self {
                // SAFETY: self originates from a checked Arch token.
                Self(unsafe { $sqrt(self.0) })
            }

            $($extra)*
        }
    };
}

#[cfg(target_arch = "aarch64")]
mod neon;

#[cfg(target_arch = "x86_64")]
macro_rules! x86_ops {
    ($fma:ident, $and:ident, $or:ident, $cmp:ident) => {
        binary!(bit_and, $and);
        binary!(bit_or, $or);

        #[inline(always)]
        fn fma(self, b: Self, c: Self) -> Self {
            // SAFETY: self certifies AVX2+FMA or AVX-512F.
            Self(unsafe { $fma(self.0, b.0, c.0) })
        }

        #[inline(always)]
        fn cmp_lt(self, b: Self) -> Self::Mask {
            // SAFETY: self certifies the ISA. Use quiet ordered comparisons.
            unsafe { $cmp::<_CMP_LT_OQ>(self.0, b.0) }
        }
        #[inline(always)]
        fn cmp_le(self, b: Self) -> Self::Mask {
            // SAFETY: self certifies the ISA.
            unsafe { $cmp::<_CMP_LE_OQ>(self.0, b.0) }
        }
        #[inline(always)]
        fn cmp_eq(self, b: Self) -> Self::Mask {
            // SAFETY: self certifies the ISA.
            unsafe { $cmp::<_CMP_EQ_OQ>(self.0, b.0) }
        }
    };
}

#[cfg(target_arch = "x86_64")]
mod avx2;
#[cfg(target_arch = "x86_64")]
mod avx512;

#[cfg(feature = "testing")]
#[doc(hidden)]
pub mod simd_test {
    use super::{Chunk, SimdArch, SimdTier, SimdVec, tile_steps};

    #[derive(Debug, Copy, Clone)]
    pub enum Op {
        Splat,
        LoadStore,
        Add,
        Sub,
        Mul,
        Div,
        Fma,
        MulThenAdd,
        Sqrt,
        Min,
        Max,
        Abs,
        Lt,
        Le,
        Eq,
        Select,
        MaskAnd,
        MaskOr,
        ReduceAdd,
        ReduceMin,
        ReduceMax,
    }

    pub fn active_tier() -> &'static str {
        match super::active_tier() {
            SimdTier::Scalar => "scalar",
            SimdTier::Neon => "neon",
            SimdTier::Avx2Fma => "avx2-fma",
            SimdTier::Avx512 => "avx512",
        }
    }

    pub fn lanes(element_bytes: usize) -> usize {
        match element_bytes {
            4 => super::active_tier().lanes::<f32>(),
            8 => super::active_tier().lanes::<f64>(),
            _ => panic!("expected f32 or f64"),
        }
    }

    struct Eval<F> {
        op: Op,
        data: [[F; 3]; 16],
        tile: usize,
        len: usize,
    }

    // Mask the last register of each tile. Scalar and any narrower ISA
    // evaluate the same logical prefix with their own physical steps.
    macro_rules! entry {
        ($name:ident, $t:ty, $v:ident) => {
            pub fn $name(
                tier: &str,
                op: Op,
                data: &[[$t; 3]; 16],
                tile: usize,
                valid: usize,
            ) -> [$t; 16] {
                let tier = match tier {
                    "scalar" => SimdTier::Scalar,
                    "neon" => SimdTier::Neon,
                    "avx2-fma" => SimdTier::Avx2Fma,
                    "avx512" => SimdTier::Avx512,
                    _ => panic!("unknown SIMD tier {tier}"),
                };
                let step = tile.min(super::active_tier().lanes::<$t>());
                assert!(crate::policy::is_vector_size(tile) && valid <= step);
                tier.dispatch(Eval {
                    op,
                    data: *data,
                    tile,
                    len: tile - step + valid,
                })
            }

            impl Chunk for Eval<$t> {
                type Output = [$t; 16];

                #[inline(always)]
                fn run<A: SimdArch>(self, arch: A) -> Self::Output {
                    use Op::*;
                    let [x, y, z] = [0, 1, 2].map(|j| self.data.map(|row| row[j]));
                    let mut out = [0.; 16];
                    for base in (0..16).step_by(self.tile) {
                        let mut acc = None;
                        for step in tile_steps(self.tile, A::$v::LANES, self.len) {
                            let n = step.len();
                            let r = base + step.start..base + step.end;
                            let load = |col: &[$t; 16]| A::$v::load_masked(arch, &col[r.clone()]);
                            let (a, b, c) = (load(&x), load(&y), load(&z));
                            let splat = |val| A::$v::splat(arch, val);
                            let flag = |m| A::$v::select(m, splat(1.), splat(0.));
                            let result = match self.op {
                                Splat => splat(x[base]),
                                LoadStore => a,
                                Add => a.add(b),
                                Sub => a.sub(b),
                                Mul => a.mul(b),
                                Div => a.div(b),
                                Fma => a.fma(b, c),
                                MulThenAdd => a.mul(b).add(c),
                                Sqrt => a.sqrt(),
                                Min => a.min(b),
                                Max => a.max(b),
                                Abs => a.abs(),
                                Lt => flag(a.cmp_lt(b)),
                                Le => flag(a.cmp_le(b)),
                                Eq => flag(a.cmp_eq(b)),
                                Select => A::$v::select(a.cmp_lt(b), c, b),
                                MaskAnd => flag(A::$v::mask_and(arch, a.cmp_lt(b), b.cmp_le(c))),
                                MaskOr => flag(A::$v::mask_or(arch, a.cmp_lt(b), b.cmp_le(c))),
                                ReduceAdd => {
                                    acc = a.reduce_add(n, acc);
                                    continue;
                                }
                                ReduceMin => {
                                    acc = a.reduce_min(n, acc);
                                    continue;
                                }
                                ReduceMax => {
                                    acc = a.reduce_max(n, acc);
                                    continue;
                                }
                            };
                            result.store_masked(&mut out[r]);
                        }
                        if let Some(value) = acc {
                            out[base..base + self.len].fill(value);
                        }
                    }
                    out
                }
            }
        };
    }
    entry!(eval_f32, f32, F32);
    entry!(eval_f64, f64, F64);
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    struct Probe(SimdTier);

    impl Chunk for Probe {
        type Output = ();

        #[inline(always)]
        fn run<A: SimdArch>(self, arch: A) {
            macro_rules! check {
                ($f:ty, $v:ident) => {{
                    let lanes = A::$v::LANES;
                    assert_eq!(lanes, self.0.lanes::<$f>());
                    let splat = |x| A::$v::splat(arch, x);
                    let mut full = [0. as $f; 16];
                    let mut check_all = |v: A::$v, expected: $f| {
                        v.store(&mut full);
                        for &value in &full[..lanes] {
                            assert_eq!(value.to_bits(), expected.to_bits());
                        }
                    };
                    let eps = <$f>::EPSILON;
                    let a = splat(1. + eps);
                    let b = splat(1. - eps);
                    let c = splat(-1.);
                    check_all(a.fma(b, c), -eps * eps);
                    check_all(a.mul(b).add(c), 0.);
                    let tiny = <$f>::from_bits(1);
                    check_all(splat(tiny).add(splat(tiny)), 2. * tiny);
                    check_all(splat(-0.).mul(splat(1.)), -0.);
                    check_all(splat(-0.).bit_or(splat(1.)), -1.);
                    check_all(splat(-1.).bit_and(splat(-0.)), -0.);
                    check_all(splat(<$f>::NAN).min(c), -1.);
                    check_all(c.min(splat(<$f>::NAN)), -1.);
                    check_all(splat(<$f>::NAN).max(c), -1.);
                    check_all(c.max(splat(<$f>::NAN)), -1.);
                    let inf = splat(<$f>::INFINITY);
                    let ninf = splat(<$f>::NEG_INFINITY);
                    let nan = splat(<$f>::NAN);
                    let one = splat(1.);
                    let zero = splat(0.);
                    // Infinities and ordered NaN comparisons, selection and extrema.
                    check_all(A::$v::select(ninf.cmp_lt(inf), one, zero), 1.);
                    check_all(
                        A::$v::select(inf.cmp_lt(ninf), nan, ninf),
                        <$f>::NEG_INFINITY,
                    );
                    check_all(A::$v::select(inf.cmp_eq(inf), one, zero), 1.);
                    check_all(A::$v::select(nan.cmp_lt(inf), one, zero), 0.);
                    check_all(A::$v::select(nan.cmp_le(inf), one, zero), 0.);
                    check_all(A::$v::select(nan.cmp_eq(nan), one, zero), 0.);
                    check_all(A::$v::select(inf.cmp_lt(nan), one, c), -1.);
                    check_all(nan.min(ninf), <$f>::NEG_INFINITY);
                    check_all(inf.max(nan), <$f>::INFINITY);
                    check_all(ninf.abs(), <$f>::INFINITY);
                    assert!(nan.reduce_min(lanes, None).unwrap().is_nan());
                    assert!(nan.reduce_max(lanes, None).unwrap().is_nan());
                    assert!(nan.reduce_add(lanes, None).unwrap().is_nan());
                    assert_eq!(
                        nan.reduce_min(lanes, Some(<$f>::INFINITY))
                            .unwrap()
                            .to_bits(),
                        <$f>::INFINITY.to_bits()
                    );
                    assert_eq!(
                        nan.reduce_max(lanes, Some(<$f>::NEG_INFINITY))
                            .unwrap()
                            .to_bits(),
                        <$f>::NEG_INFINITY.to_bits()
                    );
                    let src: [$f; 17] = std::array::from_fn(|i| i as $f + 1.);
                    for n in 0..=lanes {
                        // Deliberately offset the slice by one element. Check
                        // the full register and both sides of a short store.
                        let v = A::$v::load_masked(arch, &src[1..1 + n]);
                        v.store(&mut full);
                        assert_eq!(&full[..n], &src[1..1 + n]);
                        assert!(full[n..lanes].iter().all(|x| x.to_bits() == 0));
                        let mut dst = [-42.; 18];
                        v.store_masked(&mut dst[1..1 + n]);
                        assert_eq!(dst[0], -42.);
                        assert_eq!(&dst[1..1 + n], &src[1..1 + n]);
                        assert!(dst[1 + n..].iter().all(|&x| x == -42.));
                        assert_eq!(v.reduce_min(n, None), src[1..1 + n].first().copied());
                        assert_eq!(v.reduce_max(n, None), src[1..1 + n].last().copied());
                        assert_eq!(v.reduce_add(n, Some(1.)), Some(src[..1 + n].iter().sum()));
                    }
                }};
            }
            check!(f32, F32);
            check!(f64, F64);
        }
    }

    #[test]
    fn every_available_tier_checks_both_precisions_and_mask_boundaries() {
        use SimdTier::*;
        for tier in [Scalar, Neon, Avx2Fma, Avx512] {
            if tier.supported() {
                tier.dispatch(Probe(tier));
            } else {
                assert!(std::panic::catch_unwind(|| tier.dispatch(Probe(tier))).is_err());
            }
        }
    }

    #[test]
    fn simd_test_entry_runs_active_tier() {
        let tier = simd_test::active_tier();
        let lanes = active_tier().lanes::<f32>();
        let out = simd_test::eval_f32(tier, simd_test::Op::Add, &[[2., 3., 0.]; 16], 16, lanes);
        assert_eq!(out, [5.; 16]);
    }

    proptest! {
        #[test]
        fn tile_steps_cover_exactly_the_active_prefix(
            tile_log in 0..=4u32, lane_log in 0..=4u32, tail in 0..=16usize
        ) {
            let tile = 1 << tile_log;
            let lanes = 1 << lane_log;
            let len = tail.min(tile);
            let steps: Vec<_> = tile_steps(tile, lanes, len).collect();
            prop_assert_eq!(steps.len(), len.div_ceil(lanes.min(tile)));
            for (i, r) in steps.iter().enumerate() {
                prop_assert_eq!(r.start, i * lanes.min(tile));
                prop_assert!(r.len() <= lanes && !r.is_empty());
            }
            prop_assert!(steps.into_iter().flatten().eq(0..len));
        }

        #[test]
        fn mixed_lane_results_match_elementwise_math(data in prop::array::uniform16(
            prop::array::uniform3(-1024.0f64..1024.0)
        )) {
            macro_rules! compare {
                ($t:ty, $eval:ident) => {{
                    use simd_test::Op::*;
                    let inputs = data.map(|row| row.map(|v| v as $t));
                    let lanes = active_tier().lanes::<$t>();
                    for op in [Add, Sub, Mul, Fma, MulThenAdd, Abs, Lt, Le, Eq, MaskOr, MaskAnd, Sqrt, Div] {
                        let mut rows = inputs;
                        for [a, b, _] in &mut rows {
                            if matches!(op, Sqrt) { *a = a.abs(); }
                            if matches!(op, Div) && *b == 0. { *b = 1.; }
                        }
                        let out = simd_test::$eval(simd_test::active_tier(), op, &rows, 16, lanes);
                        for ([a, b, c], value) in rows.into_iter().zip(out) {
                            let flag = |v: bool| v as u8 as $t;
                            let expected = match op {
                                Add => a + b, Sub => a - b, Mul => a * b,
                                Fma => a.mul_add(b, c), MulThenAdd => a * b + c,
                                Abs => a.abs(), Lt => flag(a < b), Le => flag(a <= b), Eq => flag(a == b),
                                MaskOr => flag(a < b || b <= c), MaskAnd => flag(a < b && b <= c),
                                Sqrt => a.sqrt(), Div => a / b,
                                _ => unreachable!(),
                            };
                            prop_assert_eq!(value.to_bits(), expected.to_bits(), "{:?}", op);
                        }
                    }
                }};
            }
            compare!(f32, eval_f32);
            compare!(f64, eval_f64);
        }
    }
}
