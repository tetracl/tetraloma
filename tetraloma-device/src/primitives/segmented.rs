//! Segmented reduce (scalar): one unit per segment, combined sequentially in index order.

use cubecl::prelude::*;

use super::reduce::{Op, combine, identity};
use crate::device_error::{DeviceError, Result};
use crate::plan::debug_assert_bindings;
use crate::{DeviceBuffer, DeviceScalar, KernelKind, LaunchPlan, ReduceOp};

/// `out[s]` combines `values[lo..hi]` in index order, with `lo` and `hi` the offsets of
/// segment s clamped to `len`; an empty or decreasing pair gives the identity.
// Kernel code indexes slices; it cannot iterate over them.
#[allow(clippy::needless_range_loop)]
#[cube(launch_unchecked)]
fn segmented_kernel<T: Numeric>(
    values: &[T],
    offsets: &[u32],
    out: &mut [T],
    len: u32,
    num_segments: u32,
    items_per_unit: u32,
    #[comptime] op: Op,
) {
    let first = ABSOLUTE_POS * items_per_unit as usize;
    for i in 0..items_per_unit as usize {
        let s = first + i;
        if s < num_segments as usize {
            let lo = min(offsets[s], len) as usize;
            let hi = min(offsets[s + 1], len) as usize;
            let mut acc = identity::<T>(op);
            for j in lo..hi {
                acc = combine::<T>(acc, values[j], op);
            }
            out[s] = acc;
        }
    }
}

/// The sum, minimum or maximum of each segment `values[offsets[s]..offsets[s + 1]]`, combined
/// in index order: one value per segment.
///
/// `offsets` has one entry more than there are segments (fewer than two entries give no segments).
/// Offsets are clamped to `[0, values.len()]`; a decreasing pair gives an empty segment, whose
/// value is the identity of `op`, as for [`reduce`](crate::reduce). The reverse halo exchange
/// combines each owner's value with its ghosts' values this way, so its sums are the same on every
/// run ([Precision](https://tetracl.github.io/tetraloma/concepts/precision.html#determinism)).
///
/// # Errors
///
/// `TooLarge` if `values` has 2^32 or more elements, or if there are 2^32 or more segments;
/// device errors.
///
/// # Example
///
/// ```
/// use tetraloma_device::{DeviceBuffer, ReduceOp, segmented_reduce};
///
/// // A client from `tetraloma_device::Device::from(cubecl::Device::cpu()?).client()?`.
/// # let client = tetraloma_testing_base::test_client();
/// let values = DeviceBuffer::from_host(&client, &[1u32, 2, 3, 4, 5]).unwrap();
/// let offsets = DeviceBuffer::from_host(&client, &[0u32, 2, 2, 5]).unwrap();
/// let sums = segmented_reduce(&values, &offsets, ReduceOp::Sum).unwrap();
/// assert_eq!(sums.to_host().unwrap(), vec![3, 0, 12]);
/// ```
pub fn segmented_reduce<T: DeviceScalar>(
    values: &DeviceBuffer<T>,
    offsets: &DeviceBuffer<u32>,
    op: ReduceOp,
) -> Result<DeviceBuffer<T>> {
    values.client().check_buffer(offsets)?;
    let client = values.client();
    let segments = offsets.len().saturating_sub(1);
    let mut out = DeviceBuffer::<T>::uninit(client, segments)?;
    if segments == 0 {
        return Ok(out);
    }
    let len = u32::try_from(values.len()).map_err(|_| DeviceError::TooLarge)?;
    let num_segments = u32::try_from(segments).map_err(|_| DeviceError::TooLarge)?;
    if client.is_native_cpu() {
        use crate::native_exec::{Access, NativePlan, borrow};
        let plan =
            NativePlan::elementwise(client, KernelKind::Scalar, segments, size_of::<T>(), 1, 1)?;
        let [input, indices, mut result] = borrow([
            Access::read(values)?,
            Access::read(offsets)?,
            Access::write(&mut out)?,
        ])?;
        let values = input.slice::<T>();
        let offsets = indices.slice::<u32>();
        plan.for_each_mut(&mut result.slice_mut::<T>()[..segments], |start, chunk| {
            for (x, pair) in chunk.iter_mut().zip(offsets[start..].windows(2)) {
                let hi = pair[1].min(len) as usize;
                let lo = (pair[0] as usize).min(hi);
                *x = values[lo..hi]
                    .iter()
                    .copied()
                    .fold(super::reduce::host_identity::<T>(op), |a, b| {
                        a.native_combine(b, op)
                    });
            }
        });
        drop((input, indices, result));
        return Ok(out);
    }
    let plan = LaunchPlan::elementwise(client, KernelKind::Scalar, segments, size_of::<T>(), 1, 1)?;
    debug_assert_bindings(client, 3);
    // SAFETY: the kernel reads offsets[s] and offsets[s + 1] only for s < num_segments, so
    // below offsets.len(); values[j] only for j < min(offset, len) <= values.len(); and writes
    // out[s] only for s < num_segments = out.len().
    unsafe {
        segmented_kernel::launch_unchecked::<T>(
            client.cubecl()?,
            plan.cube_count,
            plan.cube_dim,
            values.as_cubecl()?.arg(),
            offsets.as_cubecl()?.arg(),
            out.as_cubecl()?.arg(),
            len,
            num_segments,
            plan.items_per_unit,
            Op::from(op),
        );
        crate::native_exec::record_cubecl_launch();
    }
    Ok(out)
}
