// Design: "Multilevel partitioning on devices", Quality & Limits; ADR-0090.
//! Shared crate-private validation helpers for `tetraloma-graph`.

use std::sync::Arc;

use tetraloma_device::{Client, CubeElement, DeviceBuffer};

use crate::{DeviceGraph, GraphError, Result};

/// Maximum number of parts supported by `tetraloma-graph` (16 KiB shared-memory budget).
pub(crate) const MAX_PARTS: usize = 4096;

/// Verifies that `found == expected`, returning [`GraphError::LengthMismatch`] otherwise.
pub(crate) fn check_len(expected: usize, found: usize) -> Result<()> {
    if found == expected {
        Ok(())
    } else {
        Err(GraphError::LengthMismatch { expected, found })
    }
}

/// Validates `1 <= nparts <= MAX_PARTS` (`LengthMismatch { expected: 1, found: 0 }` / `TooLarge`).
pub(crate) fn validate_nparts(nparts: usize) -> Result<()> {
    if nparts == 0 {
        return Err(GraphError::LengthMismatch {
            expected: 1,
            found: 0,
        });
    }
    if nparts > MAX_PARTS {
        return Err(GraphError::TooLarge);
    }
    Ok(())
}

/// Verifies that `buf` lives on the same compute server as `client`, returning
/// [`GraphError::Server`] (`ServerError::ForeignHandle`) without launching work otherwise.
pub(crate) fn check_same_device<T: CubeElement>(
    client: &Client,
    buf: &DeviceBuffer<T>,
) -> Result<()> {
    if !Arc::ptr_eq(
        &client.properties_shared(),
        &buf.client().properties_shared(),
    ) || client.service_id() != buf.client().service_id()
    {
        client.check([buf.handle()])?;
    }
    Ok(())
}

/// Verifies that `g` lives on a single-rank communicator (`comm.size() == 1`) with no ghosts and
/// owns every global vertex.
#[cfg_attr(not(any(test, feature = "testing")), allow(dead_code))]
pub(crate) fn validate_single_device(g: &DeviceGraph) -> Result<()> {
    check_len(1, g.comm().size())?;
    let im = g.index_map();
    check_len(im.num_owned(), im.num_local())?;
    check_len(
        im.num_owned(),
        usize::try_from(im.size_global()).unwrap_or(usize::MAX),
    )?;
    Ok(())
}
