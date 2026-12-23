//! Logical leaves and scan tiles are independent of the scheduler's block
//! size. A block may contain many leaves, but never changes the sum tree.
use super::{reduce::host_identity, sealed::Sealed};
use crate::{
    DeviceBuffer, DeviceError, DeviceScalar, KernelKind, ReduceOp, Result, VECTOR_PAD,
    native_exec::{Access, NativePlan, borrow},
    simd::{Chunk, SimdArch, SimdVec},
};

const TILE: usize = 128;

macro_rules! integer {
    ($t:ty) => {
        impl Sealed for $t {
            fn native_combine(self, other: Self, op: ReduceOp) -> Self {
                match op {
                    ReduceOp::Sum => self.wrapping_add(other),
                    ReduceOp::Min => self.min(other),
                    ReduceOp::Max => self.max(other),
                }
            }

            fn native_leaf(input: &[Self], op: ReduceOp, _: &NativePlan) -> Self {
                input
                    .iter()
                    .copied()
                    .fold(host_identity::<Self>(op), |a, b| a.native_combine(b, op))
            }
        }
    };
}
integer!(u32);
integer!(i32);

struct Leaf<'a, F>(&'a [F], ReduceOp, usize);

macro_rules! float {
    ($t:ty, $vector:ident) => {
        impl Sealed for $t {
            fn native_combine(self, other: Self, op: ReduceOp) -> Self {
                match op {
                    ReduceOp::Sum => self + other,
                    // Match SimdVec on equal numbers, including opposite
                    // signs of zero, through tails and pairwise merges.
                    ReduceOp::Min if self == other => {
                        Self::from_bits(self.to_bits() | other.to_bits())
                    }
                    ReduceOp::Max if self == other => {
                        Self::from_bits(self.to_bits() & other.to_bits())
                    }
                    ReduceOp::Min => self.min(other),
                    ReduceOp::Max => self.max(other),
                }
            }

            fn native_leaf(input: &[Self], op: ReduceOp, plan: &NativePlan) -> Self {
                if plan.vector_size() == 1 {
                    return input
                        .iter()
                        .copied()
                        .fold(host_identity::<Self>(op), |a, b| a.native_combine(b, op));
                }
                plan.dispatch_simd(Leaf(input, op, plan.vector_size()))
            }
        }

        impl Chunk for Leaf<'_, $t> {
            type Output = $t;

            #[inline(always)]
            fn run<A: SimdArch>(self, arch: A) -> $t {
                let Self(input, op, width) = self;
                let lanes = width.min(A::$vector::LANES);
                let mut acc = A::$vector::splat(arch, host_identity::<$t>(op));
                let mut groups = input.chunks_exact(lanes);
                for group in &mut groups {
                    let v = A::$vector::load_masked(arch, group);
                    acc = match op {
                        ReduceOp::Sum => acc.add(v),
                        ReduceOp::Min => acc.min(v),
                        ReduceOp::Max => acc.max(v),
                    };
                }
                // Finish the short tail separately: zero padding is not
                // an identity for min/max.
                let seed = acc
                    .fold(lanes, None, |a, b| a.native_combine(b, op))
                    .unwrap();
                groups
                    .remainder()
                    .iter()
                    .copied()
                    .fold(seed, |a, b| a.native_combine(b, op))
            }
        }
    };
}
float!(f32, F32);
float!(f64, F64);

pub(super) fn reduce<T: DeviceScalar>(
    x: &DeviceBuffer<T>,
    op: ReduceOp,
) -> Result<DeviceBuffer<T>> {
    u32::try_from(x.len()).map_err(|_| DeviceError::TooLarge)?;
    let plan = NativePlan::elementwise(
        x.client(),
        KernelKind::Reduce,
        x.len(),
        size_of::<T>(),
        VECTOR_PAD,
        2,
    )?;
    let mut out = DeviceBuffer::uninit(x.client(), 1)?;
    let [src, mut dst] = borrow([Access::read(x)?, Access::write(&mut out)?])?;
    let values = &src.slice::<T>()[..x.len()];
    let mut partials = vec![host_identity::<T>(op); values.len().div_ceil(TILE)];
    plan.for_each_grain_mut(
        &mut partials,
        plan.chunk_size().div_ceil(TILE),
        |start, block| {
            for (p, leaf) in block.iter_mut().zip(values[start * TILE..].chunks(TILE)) {
                *p = T::native_leaf(leaf, op, &plan);
            }
        },
    );
    let mut n = partials.len();
    while n > 1 {
        for i in 0..n / 2 {
            partials[i] = partials[2 * i].native_combine(partials[2 * i + 1], op);
        }
        if n % 2 == 1 {
            partials[n / 2] = partials[n - 1];
        }
        n = n.div_ceil(2);
    }
    dst.slice_mut::<T>()[0] = partials[0];
    drop((src, dst));
    Ok(out)
}

pub(super) fn scan<T: DeviceScalar>(
    x: &DeviceBuffer<T>,
    items: usize,
    exclusive: bool,
) -> Result<DeviceBuffer<T>> {
    u32::try_from(x.len()).map_err(|_| DeviceError::TooLarge)?;
    let plan = NativePlan::elementwise(
        x.client(),
        KernelKind::ScanTile,
        items,
        size_of::<T>(),
        VECTOR_PAD,
        3,
    )?;
    let mut out = DeviceBuffer::uninit(x.client(), items)?;
    let [src, mut dst] = borrow([Access::read(x)?, Access::write(&mut out)?])?;
    let result = &mut dst.slice_mut::<T>()[..items];
    let zero = host_identity::<T>(ReduceOp::Sum);
    if exclusive {
        result[0] = zero;
    }
    prefix(
        &plan,
        &src.slice::<T>()[..x.len()],
        &mut result[usize::from(exclusive)..],
        zero,
    );
    drop((src, dst));
    Ok(out)
}

// Inclusive prefix. Scan the tile sums recursively so even very long
// prefixes have bounded rounding depth. One leading zero shifts this to
// the CSR convention for exclusive scans.
fn prefix<T: DeviceScalar>(plan: &NativePlan, input: &[T], output: &mut [T], zero: T) {
    let tiles = input.len().div_ceil(TILE);
    let grain = plan.chunk_size().div_ceil(TILE);
    let add = |a: T, b| a.native_combine(b, ReduceOp::Sum);
    let mut offsets = vec![zero; tiles];
    if tiles > 1 {
        let mut sums = vec![zero; tiles - 1];
        plan.for_each_grain_mut(&mut sums, grain, |start, chunk| {
            for (sum, tile) in chunk.iter_mut().zip(input[start * TILE..].chunks(TILE)) {
                *sum = tile.iter().copied().fold(zero, add);
            }
        });
        prefix(plan, &sums, &mut offsets[1..], zero);
    }

    plan.for_each_grain_mut(output, grain * TILE, |start, block| {
        for (i, tile) in block.chunks_mut(TILE).enumerate() {
            let offset = offsets[start / TILE + i];
            let mut sum = zero;
            let mut values = input[start + i * TILE..].iter();
            for group in tile.chunks_mut(plan.vector_size()) {
                for x in group {
                    sum = add(sum, *values.next().unwrap());
                    *x = add(offset, sum);
                }
            }
        }
    });
}
