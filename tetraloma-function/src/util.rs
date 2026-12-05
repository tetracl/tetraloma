//! Shared crate-internal validation and scalar launch helpers for `tetraloma-function`.

use cubecl::prelude::Client;
use tetraloma_device::{DeviceStrided, KernelKind, LaunchPlan};
use tetraloma_topology::{GridError, Result};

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
}
