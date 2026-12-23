use core::arch::x86_64::*;

architecture!("avx2,fma");

macro_rules! avx2_ops {
    ($splat:ident, $andnot:ident, $and:ident, $or:ident, $xor:ident, $blend:ident,
     $ones:expr) => {
        #[inline(always)]
        fn abs(self) -> Self {
            // SAFETY: self certifies AVX2. Clear just the sign bits.
            Self(unsafe { $andnot($splat(-0.0), self.0) })
        }
        #[inline(always)]
        fn neg(self) -> Self {
            // SAFETY: self certifies AVX2. Flip just the sign bits.
            Self(unsafe { $xor(self.0, $splat(-0.0)) })
        }
        #[inline(always)]
        fn mask_and(_: Arch, a: Self::Mask, b: Self::Mask) -> Self::Mask {
            // SAFETY: Arch certifies AVX2.
            unsafe { $and(a, b) }
        }
        #[inline(always)]
        fn mask_or(_: Arch, a: Self::Mask, b: Self::Mask) -> Self::Mask {
            // SAFETY: Arch certifies AVX2.
            unsafe { $or(a, b) }
        }
        #[inline(always)]
        fn mask_not(_: Arch, a: Self::Mask) -> Self::Mask {
            // SAFETY: Arch certifies AVX2. A mask lane is all ones or all zeros.
            unsafe { $xor(a, $ones) }
        }
        #[inline(always)]
        fn select(mask: Self::Mask, yes: Self, no: Self) -> Self {
            // SAFETY: yes and no certify AVX2.
            Self(unsafe { $blend(no.0, yes.0, mask) })
        }
    };
}

vector!(F32, f32, 8, __m256, __m256,
    _mm256_set1_ps, _mm256_loadu_ps, _mm256_storeu_ps,
    _mm256_add_ps, _mm256_sub_ps, _mm256_mul_ps, _mm256_div_ps, _mm256_sqrt_ps,
    x86_ops!(_mm256_fmadd_ps, _mm256_and_ps, _mm256_or_ps, _mm256_cmp_ps);
    avx2_ops!(_mm256_set1_ps, _mm256_andnot_ps, _mm256_and_ps, _mm256_or_ps, _mm256_xor_ps,
        _mm256_blendv_ps, _mm256_castsi256_ps(_mm256_set1_epi32(-1)));
);
vector!(F64, f64, 4, __m256d, __m256d,
    _mm256_set1_pd, _mm256_loadu_pd, _mm256_storeu_pd,
    _mm256_add_pd, _mm256_sub_pd, _mm256_mul_pd, _mm256_div_pd, _mm256_sqrt_pd,
    x86_ops!(_mm256_fmadd_pd, _mm256_and_pd, _mm256_or_pd, _mm256_cmp_pd);
    avx2_ops!(_mm256_set1_pd, _mm256_andnot_pd, _mm256_and_pd, _mm256_or_pd, _mm256_xor_pd,
        _mm256_blendv_pd, _mm256_castsi256_pd(_mm256_set1_epi32(-1)));
);
