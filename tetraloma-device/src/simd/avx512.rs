use core::arch::x86_64::*;

architecture!("avx512f,avx512bw,avx512dq,avx512vl");

macro_rules! avx512_ops {
    ($abs:ident, $splat:ident, $xor:ident, $blend:ident) => {
        #[inline(always)]
        fn abs(self) -> Self {
            // SAFETY: self certifies AVX-512F.
            Self(unsafe { $abs(self.0) })
        }
        #[inline(always)]
        fn neg(self) -> Self {
            // SAFETY: self certifies AVX-512DQ. Flip just the sign bits.
            Self(unsafe { $xor(self.0, $splat(-0.0)) })
        }
        #[inline(always)]
        fn mask_and(_: Arch, a: Self::Mask, b: Self::Mask) -> Self::Mask {
            a & b
        }
        #[inline(always)]
        fn mask_or(_: Arch, a: Self::Mask, b: Self::Mask) -> Self::Mask {
            a | b
        }
        #[inline(always)]
        fn mask_not(_: Arch, a: Self::Mask) -> Self::Mask {
            !a
        }
        #[inline(always)]
        fn select(mask: Self::Mask, yes: Self, no: Self) -> Self {
            // SAFETY: yes and no certify AVX-512F.
            Self(unsafe { $blend(mask, no.0, yes.0) })
        }
    };
}

vector!(F32, f32, 16, __m512, __mmask16,
    _mm512_set1_ps, _mm512_loadu_ps, _mm512_storeu_ps,
    _mm512_add_ps, _mm512_sub_ps, _mm512_mul_ps, _mm512_div_ps, _mm512_sqrt_ps,
    x86_ops!(_mm512_fmadd_ps, _mm512_and_ps, _mm512_or_ps, _mm512_cmp_ps_mask);
    avx512_ops!(_mm512_abs_ps, _mm512_set1_ps, _mm512_xor_ps, _mm512_mask_blend_ps);
);
vector!(F64, f64, 8, __m512d, __mmask8,
    _mm512_set1_pd, _mm512_loadu_pd, _mm512_storeu_pd,
    _mm512_add_pd, _mm512_sub_pd, _mm512_mul_pd, _mm512_div_pd, _mm512_sqrt_pd,
    x86_ops!(_mm512_fmadd_pd, _mm512_and_pd, _mm512_or_pd, _mm512_cmp_pd_mask);
    avx512_ops!(_mm512_abs_pd, _mm512_set1_pd, _mm512_xor_pd, _mm512_mask_blend_pd);
);
