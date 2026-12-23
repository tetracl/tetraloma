use core::arch::aarch64::*;

architecture!("neon");

macro_rules! neon_ops {
    ($fma:ident, $abs:ident, $neg:ident, $lt:ident, $le:ident, $eq:ident, $select:ident,
     $bits:ident, $float:ident, $and:ident, $or:ident, $xor:ident, $ones:expr) => {
        #[inline(always)]
        fn fma(self, b: Self, c: Self) -> Self {
            // SAFETY: self certifies NEON. The addend comes first on ARM.
            Self(unsafe { $fma(c.0, self.0, b.0) })
        }
        #[inline(always)]
        fn abs(self) -> Self {
            // SAFETY: self certifies NEON.
            Self(unsafe { $abs(self.0) })
        }
        #[inline(always)]
        fn neg(self) -> Self {
            // SAFETY: self certifies NEON.
            Self(unsafe { $neg(self.0) })
        }
        #[inline(always)]
        fn bit_and(self, b: Self) -> Self {
            // SAFETY: self certifies NEON. The casts preserve lane widths.
            Self(unsafe { $float($and($bits(self.0), $bits(b.0))) })
        }
        #[inline(always)]
        fn bit_or(self, b: Self) -> Self {
            // SAFETY: self certifies NEON. The casts preserve lane widths.
            Self(unsafe { $float($or($bits(self.0), $bits(b.0))) })
        }
        #[inline(always)]
        fn cmp_lt(self, b: Self) -> Self::Mask {
            // SAFETY: self certifies NEON.
            unsafe { $lt(self.0, b.0) }
        }
        #[inline(always)]
        fn cmp_le(self, b: Self) -> Self::Mask {
            // SAFETY: self certifies NEON.
            unsafe { $le(self.0, b.0) }
        }
        #[inline(always)]
        fn cmp_eq(self, b: Self) -> Self::Mask {
            // SAFETY: self certifies NEON.
            unsafe { $eq(self.0, b.0) }
        }
        #[inline(always)]
        fn mask_and(_: Arch, a: Self::Mask, b: Self::Mask) -> Self::Mask {
            // SAFETY: Arch certifies NEON.
            unsafe { $and(a, b) }
        }
        #[inline(always)]
        fn mask_or(_: Arch, a: Self::Mask, b: Self::Mask) -> Self::Mask {
            // SAFETY: Arch certifies NEON.
            unsafe { $or(a, b) }
        }
        #[inline(always)]
        fn mask_not(_: Arch, a: Self::Mask) -> Self::Mask {
            // SAFETY: Arch certifies NEON. A mask lane is all ones or all zeros.
            unsafe { $xor(a, $ones) }
        }
        #[inline(always)]
        fn select(mask: Self::Mask, yes: Self, no: Self) -> Self {
            // SAFETY: yes and no certify NEON.
            Self(unsafe { $select(mask, yes.0, no.0) })
        }
    };
}

vector!(F32, f32, 4, float32x4_t, uint32x4_t,
    vdupq_n_f32, vld1q_f32, vst1q_f32,
    vaddq_f32, vsubq_f32, vmulq_f32, vdivq_f32, vsqrtq_f32,
    neon_ops!(vfmaq_f32, vabsq_f32, vnegq_f32, vcltq_f32, vcleq_f32, vceqq_f32, vbslq_f32,
        vreinterpretq_u32_f32, vreinterpretq_f32_u32, vandq_u32, vorrq_u32,
        veorq_u32, vdupq_n_u32(u32::MAX));
);
vector!(F64, f64, 2, float64x2_t, uint64x2_t,
    vdupq_n_f64, vld1q_f64, vst1q_f64,
    vaddq_f64, vsubq_f64, vmulq_f64, vdivq_f64, vsqrtq_f64,
    neon_ops!(vfmaq_f64, vabsq_f64, vnegq_f64, vcltq_f64, vcleq_f64, vceqq_f64, vbslq_f64,
        vreinterpretq_u64_f64, vreinterpretq_f64_u64, vandq_u64, vorrq_u64,
        veorq_u64, vdupq_n_u64(u64::MAX));
);
