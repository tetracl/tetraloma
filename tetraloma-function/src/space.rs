// Design: section 28, Listing F1; ADR-0071, ADR-0074, ADR-0085.
//! `FunctionSpace` and `DofMap` (unhidden and documented in M14.T4b).

use std::cell::OnceCell;
use std::sync::Arc;

use cubecl::prelude::*;
use tetraloma_device::{
    DeviceBuffer, DeviceStrided, KernelKind, LaunchPlan, debug_assert_bindings,
};
use tetraloma_dims::{CellType, Dim};
use tetraloma_element::Element;
use tetraloma_geometry::DeviceGrid;
use tetraloma_parallel::{IndexMap, Scatterer, agree};
use tetraloma_topology::{ConnKey, GridError, Result};

use crate::family::{Continuity, ElementFamily, validate_space_args};
use crate::numbering;

/// Fills discontinuous cell-block DOF indices on the device from `owned_offset` (owned cells,
/// `idx < owned_entries`) and `ghost_offset` (ghost cells, `idx >= owned_entries`).
#[cube(launch_unchecked)]
fn fill_dg_dofs_kernel(
    out: &mut [u32],
    len: u32,
    owned_entries: u32,
    owned_offset: u32,
    ghost_offset: u32,
    items_per_unit: u32,
) {
    let first = ABSOLUTE_POS * items_per_unit as usize;
    for k in 0..items_per_unit as usize {
        let i = first + k;
        if i < len as usize {
            let idx = i as u32;
            if idx < owned_entries {
                out[i] = owned_offset + idx;
            } else {
                out[i] = ghost_offset + (idx - owned_entries);
            }
        }
    }
}

/// Fills discontinuous cell-block writer bitsets on the device: bits `0..dim` set on owned cells
/// (`idx < owned_words`), zero on ghost cells and unused high bits.
#[cube(launch_unchecked)]
fn fill_dg_writers_kernel(
    out: &mut [u32],
    len: u32,
    owned_words: u32,
    w_stride: u32,
    last_mask: u32,
    items_per_unit: u32,
) {
    let first = ABSOLUTE_POS * items_per_unit as usize;
    for k in 0..items_per_unit as usize {
        let i = first + k;
        if i < len as usize {
            let idx = i as u32;
            if idx < owned_words {
                let word = idx % w_stride;
                if word + 1 == w_stride {
                    out[i] = last_mask;
                } else {
                    out[i] = 0xFFFF_FFFFu32;
                }
            } else {
                out[i] = 0u32;
            }
        }
    }
}

fn build_dg_dofs(
    client: &Client,
    num_cells: usize,
    num_owned: usize,
    dim: usize,
    owned_offset: u32,
    ghost_offset: u32,
) -> Result<DeviceStrided<u32>> {
    let stride = u32::try_from(dim).map_err(|_| GridError::TooLarge)?;
    let len = num_cells.checked_mul(dim).ok_or(GridError::TooLarge)?;
    let out = DeviceBuffer::<u32>::uninit(client, len)?;
    if len > 0 {
        let n = u32::try_from(len).map_err(|_| GridError::TooLarge)?;
        let owned_entries = num_owned
            .checked_mul(dim)
            .and_then(|v| u32::try_from(v).ok())
            .ok_or(GridError::TooLarge)?;
        let plan =
            LaunchPlan::elementwise(client, KernelKind::Scalar, len, size_of::<u32>(), 1, 1)?;
        debug_assert_bindings(client, 1);
        // SAFETY: `out` holds `len` u32 words (padded to VECTOR_PAD); the kernel writes only
        // indices `i < len`, and `plan` is a scalar launch covering `len` items.
        unsafe {
            fill_dg_dofs_kernel::launch_unchecked(
                client,
                plan.cube_count,
                plan.cube_dim,
                out.arg(),
                n,
                owned_entries,
                owned_offset,
                ghost_offset,
                plan.items_per_unit,
            );
        }
    }
    Ok(DeviceStrided { data: out, stride })
}

fn build_dg_writers(
    client: &Client,
    num_cells: usize,
    num_owned: usize,
    dim: usize,
) -> Result<DeviceStrided<u32>> {
    let words_per_cell = dim.div_ceil(32);
    let w_stride = u32::try_from(words_per_cell).map_err(|_| GridError::TooLarge)?;
    let w_len = num_cells
        .checked_mul(words_per_cell)
        .ok_or(GridError::TooLarge)?;
    let out = DeviceBuffer::<u32>::uninit(client, w_len)?;
    if w_len > 0 {
        let n = u32::try_from(w_len).map_err(|_| GridError::TooLarge)?;
        let owned_words = num_owned
            .checked_mul(words_per_cell)
            .and_then(|v| u32::try_from(v).ok())
            .ok_or(GridError::TooLarge)?;
        let rem = dim % 32;
        let last_mask = if rem == 0 {
            u32::MAX
        } else {
            (1_u32 << rem) - 1
        };
        let plan =
            LaunchPlan::elementwise(client, KernelKind::Scalar, w_len, size_of::<u32>(), 1, 1)?;
        debug_assert_bindings(client, 1);
        // SAFETY: `out` holds `w_len` u32 words (padded to VECTOR_PAD); the kernel writes only
        // indices `i < w_len`, `w_stride >= 1` because `w_len > 0`, and `plan` covers `w_len`.
        unsafe {
            fill_dg_writers_kernel::launch_unchecked(
                client,
                plan.cube_count,
                plan.cube_dim,
                out.arg(),
                n,
                owned_words,
                w_stride,
                last_mask,
                plan.items_per_unit,
            );
        }
    }
    Ok(DeviceStrided {
        data: out,
        stride: w_stride,
    })
}

#[doc(hidden)]
pub struct DofMap {
    pub element: Arc<Element>,
    pub dofs: DeviceStrided<u32>,
    pub signs: Option<DeviceStrided<u32>>,
    pub writers: DeviceStrided<u32>,
    pub dense_transforms: bool,
}

#[doc(hidden)]
pub struct FunctionSpace<'g, G: DeviceGrid> {
    grid: &'g G,
    family: ElementFamily,
    continuity: Continuity,
    block_shape: Vec<usize>,
    block_size: usize,
    dofmaps: Vec<DofMap>,
    index_map: IndexMap,
    #[allow(dead_code)] // used by GridFunction halo exchange in M14.T6
    real_scatterer: OnceCell<Scatterer>,
    #[allow(dead_code)] // used by GridFunction halo exchange in M14.T6
    complex_scatterer: OnceCell<Scatterer>,
}

impl<'g, G: DeviceGrid> FunctionSpace<'g, G> {
    #[doc(hidden)]
    pub fn new(
        grid: &'g G,
        family: ElementFamily,
        continuity: Continuity,
        block_shape: &[usize],
    ) -> Result<Self> {
        let comm = grid.comm();
        let cell_blocks = grid.cell_blocks();
        let cell_types: Vec<CellType> = cell_blocks.iter().map(|b| b.cell.into()).collect();
        let elements = agree(
            comm,
            validate_space_args(family, continuity, block_shape, &cell_types),
        )?;

        let needed_dims = family.dof_dimensions(&cell_types, continuity);
        let check_dims = (|| -> Result<()> {
            for &d in &needed_dims {
                grid.entity_blocks(d)?;
                let key = ConnKey {
                    from: G::TD::N as u8,
                    to: d as u8,
                };
                match grid.connectivity(key) {
                    Ok(_) => {}
                    Err(GridError::ConnectivityNotCreated(_)) => {
                        return Err(GridError::EntitiesNotCreated(d));
                    }
                    Err(e) => return Err(e),
                }
            }
            Ok(())
        })();
        agree(comm, check_dims)?;

        if continuity == Continuity::Continuous {
            return Err(GridError::NotYetImplemented("continuous FunctionSpace"));
        }

        let specs: Vec<(&IndexMap, usize)> = cell_blocks
            .iter()
            .zip(&elements)
            .map(|(cb, el)| (&cb.index_map, el.dim()))
            .collect();
        let (carriers, index_map) = numbering::build_index_map(comm, &specs)?;

        let client = grid.client();
        let build_blocks = (|| -> Result<Vec<DofMap>> {
            let mut dofmaps = Vec::with_capacity(cell_blocks.len());
            for ((cb, element), carrier) in cell_blocks.iter().zip(elements).zip(&carriers) {
                let dim = element.dim();
                let num_cells = cb.index_map.num_local();
                let num_owned = cb.index_map.num_owned();
                let dofs = build_dg_dofs(
                    client,
                    num_cells,
                    num_owned,
                    dim,
                    carrier.owned_dof_offset,
                    carrier.ghost_dof_offset,
                )?;
                let writers = build_dg_writers(client, num_cells, num_owned, dim)?;
                dofmaps.push(DofMap {
                    element,
                    dofs,
                    signs: None,
                    writers,
                    dense_transforms: false,
                });
            }
            Ok(dofmaps)
        })();
        let dofmaps = agree(comm, build_blocks)?;

        let block_size = block_shape.iter().copied().product();
        Ok(FunctionSpace {
            grid,
            family,
            continuity,
            block_shape: block_shape.to_vec(),
            block_size,
            dofmaps,
            index_map,
            real_scatterer: OnceCell::new(),
            complex_scatterer: OnceCell::new(),
        })
    }

    #[doc(hidden)]
    pub fn geometry(_grid: &'g G) -> Result<Self> {
        unimplemented!("pending M14.T3")
    }

    #[doc(hidden)]
    pub fn grid(&self) -> &'g G {
        self.grid
    }

    #[doc(hidden)]
    pub fn family(&self) -> ElementFamily {
        self.family
    }

    #[doc(hidden)]
    pub fn continuity(&self) -> Continuity {
        self.continuity
    }

    #[doc(hidden)]
    pub fn block_shape(&self) -> &[usize] {
        &self.block_shape
    }

    #[doc(hidden)]
    pub fn block_size(&self) -> usize {
        self.block_size
    }

    #[doc(hidden)]
    pub fn dofmap(&self, b: usize) -> &DofMap {
        &self.dofmaps[b]
    }

    #[doc(hidden)]
    pub fn index_map(&self) -> &IndexMap {
        &self.index_map
    }

    #[doc(hidden)]
    pub fn num_global_dofs(&self) -> u64 {
        self.index_map.size_global() as u64
    }
}
