use super::{SimdArch, SimdVec};

#[derive(Clone, Copy)]
pub struct Scalar;

impl SimdArch for Scalar {
    type F32 = Single<f32>;
    type F64 = Single<f64>;
}

/// One value as a vector of one lane.
#[derive(Clone, Copy)]
pub struct Single<F>(pub(super) F);

macro_rules! scalar {
    ($f:ty, $bits:ty) => {
        impl SimdVec<$f> for Single<$f> {
            type Arch = Scalar;
            type Mask = bool;
            const LANES: usize = 1;

            fn splat(_: Scalar, x: $f) -> Self {
                Self(x)
            }
            fn load(_: Scalar, src: &[$f]) -> Self {
                Self(src[0])
            }
            fn store(self, dst: &mut [$f]) {
                dst[0] = self.0;
            }
            fn add(self, b: Self) -> Self {
                Self(self.0 + b.0)
            }
            fn sub(self, b: Self) -> Self {
                Self(self.0 - b.0)
            }
            fn mul(self, b: Self) -> Self {
                Self(self.0 * b.0)
            }
            fn div(self, b: Self) -> Self {
                Self(self.0 / b.0)
            }
            fn fma(self, b: Self, c: Self) -> Self {
                Self(self.0.mul_add(b.0, c.0))
            }
            fn sqrt(self) -> Self {
                Self(self.0.sqrt())
            }
            fn abs(self) -> Self {
                Self(self.0.abs())
            }
            fn neg(self) -> Self {
                // Rust 1.99 folds the negation of a `mul_add` into AArch64's FNMADD, −a·b − c,
                // which gives +0 where −(a·b + c) and the vector tiers give −0.
                Self(-std::hint::black_box(self.0))
            }
            fn bit_and(self, b: Self) -> Self {
                Self(<$f>::from_bits(self.0.to_bits() & b.0.to_bits()))
            }
            fn bit_or(self, b: Self) -> Self {
                Self(<$f>::from_bits(self.0.to_bits() | b.0.to_bits()))
            }
            fn cmp_lt(self, b: Self) -> bool {
                self.0 < b.0
            }
            fn cmp_le(self, b: Self) -> bool {
                self.0 <= b.0
            }
            fn cmp_eq(self, b: Self) -> bool {
                self.0 == b.0
            }
            fn mask_and(_: Self::Arch, a: bool, b: bool) -> bool {
                a & b
            }
            fn mask_or(_: Self::Arch, a: bool, b: bool) -> bool {
                a | b
            }
            fn mask_not(_: Self::Arch, a: bool) -> bool {
                !a
            }
            fn select(mask: bool, yes: Self, no: Self) -> Self {
                let bits = (mask as $bits).wrapping_neg();
                Self(<$f>::from_bits(
                    (yes.0.to_bits() & bits) | (no.0.to_bits() & !bits),
                ))
            }
        }
    };
}
scalar!(f32, u32);
scalar!(f64, u64);
