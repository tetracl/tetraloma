//! Shared crate-internal validation, halo-reduction and scalar launch helpers for
//! `tetraloma-function`.

use std::any::Any;
use tetraloma_device::DeviceError::UnsupportedBackend;

use cubecl::prelude::*;
use tetraloma_device::Client;
use tetraloma_device::{
    DeviceBuffer, DeviceStrided, KernelKind, LaunchPlan, Real, debug_assert_bindings,
};
use tetraloma_parallel::{CommDyn, ReverseOp, Scatterer};
use tetraloma_topology::{GridError, Result};

use crate::native;

/// Zeroes `values[start .. start + count]` on the device with `+0.0`.
#[cube(launch_unchecked)]
fn zero_tail_kernel<F: Float>(values: &mut [F], start: u32, count: u32, items_per_unit: u32) {
    let first = ABSOLUTE_POS * items_per_unit as usize;
    let start_u = start as usize;
    let count_u = count as usize;
    let zero = F::from_int(0);
    for k in 0..items_per_unit as usize {
        let i = first + k;
        if i < count_u {
            values[start_u + i] = zero;
        }
    }
}

fn reverse_add_inner<F: Real>(
    scatterer: &Scatterer,
    agree_comm: Option<&dyn CommDyn>,
    values: &mut DeviceBuffer<F>,
) -> Result<()> {
    let any: &mut dyn Any = values;
    if let Some(buf) = any.downcast_mut::<DeviceBuffer<f32>>() {
        match agree_comm {
            Some(comm) => scatterer.reverse_agreed(comm, buf, ReverseOp::Add)?,
            None => scatterer.reverse(buf, ReverseOp::Add)?,
        }
    } else if let Some(buf) = any.downcast_mut::<DeviceBuffer<f64>>() {
        match agree_comm {
            Some(comm) => scatterer.reverse_agreed(comm, buf, ReverseOp::Add)?,
            None => scatterer.reverse(buf, ReverseOp::Add)?,
        }
    } else {
        return Err(GridError::UnsupportedPrecision {
            scalar: std::any::type_name::<F>(),
            device: values.client().name(),
        });
    }
    Ok(())
}

/// Dispatches `Scatterer::reverse(..., ReverseOp::Add)` over sealed `Real` (`f32`/`f64`).
pub(crate) fn reverse_add<F: Real>(
    scatterer: &Scatterer,
    values: &mut DeviceBuffer<F>,
) -> Result<()> {
    reverse_add_inner(scatterer, None, values)
}

/// Dispatches [`Scatterer::reverse_agreed`] (`ReverseOp::Add`) over sealed `Real` (`f32`/`f64`).
pub(crate) fn reverse_add_agreed<F: Real>(
    scatterer: &Scatterer,
    comm: &dyn CommDyn,
    values: &mut DeviceBuffer<F>,
) -> Result<()> {
    reverse_add_inner(scatterer, Some(comm), values)
}

/// Drains queued work on `buf`'s client and checks `buf` for any buffer-attached launch failure
/// without pulling data to the host.
pub(crate) fn sync_buffer<F: Real>(buf: &DeviceBuffer<F>) -> Result<()> {
    buf.client().sync_buffer(buf).map_err(GridError::from)
}

/// Zeroes the ghost tail (`num_owned * width .. (num_owned + num_ghosts) * width`) of `values`
/// on the device with `+0.0`.
pub(crate) fn zero_ghosts<F: Real>(
    values: &mut DeviceBuffer<F>,
    num_owned: usize,
    num_ghosts: usize,
    width: usize,
) -> Result<()> {
    if num_ghosts == 0 {
        return Ok(());
    }
    let start = num_owned.checked_mul(width).ok_or(GridError::TooLarge)?;
    let count = num_ghosts.checked_mul(width).ok_or(GridError::TooLarge)?;
    let end = start.checked_add(count).ok_or(GridError::TooLarge)?;
    fit_u32(end)?;
    if end != values.len() {
        return Err(GridError::LengthMismatch {
            expected: end,
            found: values.len(),
        });
    }
    let start_u32 = fit_u32(start)?;
    let count_u32 = fit_u32(count)?;
    if values.client().is_native_cpu() {
        return native::dofs::zero_tail(values, start, count);
    }
    let client = values.client();
    let plan = scalar_plan(client, count, size_of::<F>())?;
    debug_assert_bindings(client, 1);
    // SAFETY: `start + count == end == values.len() <= u32::MAX` and `values` is padded to
    // `VECTOR_PAD`; the kernel writes only `values[start + i]` for `i < count`, and `plan` is a
    // scalar launch over `count`.
    unsafe {
        zero_tail_kernel::launch_unchecked::<F>(
            client.as_cubecl().ok_or(UnsupportedBackend("CubeCL"))?,
            plan.cube_count,
            plan.cube_dim,
            values.as_cubecl()?.arg(),
            start_u32,
            count_u32,
            plan.items_per_unit,
        );
        tetraloma_device::native_exec::record_cubecl_launch();
    }
    Ok(())
}

/// Converts `n` to `u32`, returning `GridError::TooLarge` on overflow.
pub(crate) fn fit_u32(n: usize) -> Result<u32> {
    u32::try_from(n).map_err(|_| GridError::TooLarge)
}

/// Builds a scalar elementwise [`LaunchPlan`] (`vector_size = 1`, `live = 1`) for `len` items
/// of `elem_bytes` bytes each.
pub(crate) fn scalar_plan(client: &Client, len: usize, elem_bytes: usize) -> Result<LaunchPlan> {
    Ok(LaunchPlan::elementwise(
        client,
        KernelKind::Scalar,
        len,
        elem_bytes,
        1,
        1,
    )?)
}

/// A point set allocates tabulations on its own client, even for value-only evaluation.
pub(crate) fn check_point_set_client(client: &Client, points: &Client) -> Result<()> {
    if client.is_native_cpu() != points.is_native_cpu() {
        return Err(GridError::BackendMismatch);
    }
    if !client.same_backend_domain(points) {
        return Err(GridError::SpaceMismatch(
            "point set does not belong to the grid's device",
        ));
    }
    Ok(())
}

/// Validates that a real/complex scalar part count is 1 (real) or 2 (complex).
pub(crate) fn check_parts(parts: usize) -> Result<()> {
    if parts == 1 || parts == 2 {
        Ok(())
    } else {
        Err(GridError::SpaceMismatch("parts must be 1 or 2"))
    }
}

// Defensive shape check so `launch_unchecked` `SAFETY` preconditions are enforced in release
// builds as well as debug builds.
pub(crate) fn check_strided(
    buf: &DeviceStrided<u32>,
    rows: usize,
    min_stride: usize,
    msg: &'static str,
) -> Result<()> {
    let stride = buf.stride as usize;
    if stride < min_stride {
        return Err(GridError::SpaceMismatch(msg));
    }
    let required = rows.checked_mul(stride).ok_or(GridError::TooLarge)?;
    if buf.data.len() < required {
        return Err(GridError::SpaceMismatch(msg));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use tetraloma_device::{DeviceBuffer, DeviceStrided};
    use tetraloma_topology::GridError;

    use super::{check_parts, check_strided, fit_u32, scalar_plan};

    #[test]
    fn fit_u32_accepts_bounds_and_rejects_overflow() {
        assert_eq!(fit_u32(0).unwrap(), 0);
        assert_eq!(fit_u32(u32::MAX as usize).unwrap(), u32::MAX);
        if usize::BITS > u32::BITS {
            assert!(matches!(
                fit_u32((u32::MAX as usize) + 1),
                Err(GridError::TooLarge)
            ));
        }
    }

    #[test]
    fn check_parts_accepts_real_and_complex_only() {
        assert!(check_parts(1).is_ok());
        assert!(check_parts(2).is_ok());
        for bad in [0, 3, usize::MAX] {
            assert!(matches!(
                check_parts(bad),
                Err(GridError::SpaceMismatch("parts must be 1 or 2"))
            ));
        }
    }

    #[test]
    fn check_strided_validates_stride_length_and_overflow() {
        let client = tetraloma_testing::test_client();
        let data = DeviceBuffer::<u32>::zeros(&client, 12).unwrap();
        let ok = DeviceStrided { data, stride: 4 };
        assert!(check_strided(&ok, 3, 4, "bad").is_ok());
        assert!(check_strided(&ok, 3, 2, "bad").is_ok());
        assert!(check_strided(&ok, 0, 4, "bad").is_ok());
        assert!(matches!(
            check_strided(&ok, 3, 5, "short stride"),
            Err(GridError::SpaceMismatch("short stride"))
        ));
        assert!(matches!(
            check_strided(&ok, 4, 4, "short data"),
            Err(GridError::SpaceMismatch("short data"))
        ));
        assert!(matches!(
            check_strided(&ok, usize::MAX, 4, "overflow"),
            Err(GridError::TooLarge)
        ));
    }

    #[test]
    fn scalar_plan_uses_vector_size_one() {
        let client = tetraloma_testing::test_client();
        let plan = scalar_plan(&client, 64, size_of::<u32>()).unwrap();
        assert_eq!(plan.vector_size, 1);
        assert!(plan.items_per_unit >= 1);
    }

    #[test]
    fn check_point_set_client_distinguishes_mixed_backends_and_foreign_servers() {
        use tetraloma_device::{Client, testing::foreign_client};
        use tetraloma_testing::cubecl_reference_client;

        let cubecl = cubecl_reference_client();
        let other_cubecl = foreign_client();
        let native = Client::cpu().unwrap();
        let native_other = Client::cpu_with_threads(2).unwrap();

        assert!(super::check_point_set_client(&cubecl, &cubecl).is_ok());
        assert!(super::check_point_set_client(&native, &native_other).is_ok());
        assert!(matches!(
            super::check_point_set_client(&cubecl, &native),
            Err(GridError::BackendMismatch)
        ));
        assert!(matches!(
            super::check_point_set_client(&native, &cubecl),
            Err(GridError::BackendMismatch)
        ));
        assert!(matches!(
            super::check_point_set_client(&cubecl, &other_cubecl),
            Err(GridError::SpaceMismatch(
                "point set does not belong to the grid's device"
            ))
        ));
    }
}
