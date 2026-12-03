// Design: section 28, Listing F1; ADR-0071, ADR-0074, ADR-0085.
//! `FunctionSpace` and `DofMap` (unhidden and documented in M14.T4b).

use std::cell::OnceCell;
use std::sync::Arc;

use cubecl::prelude::*;
use tetraloma_device::{
    DeviceBuffer, DeviceStrided, KernelKind, LaunchPlan, debug_assert_bindings,
};
use tetraloma_dims::{CellType, Dim};
use tetraloma_element::{Element, Family, Variant};
use tetraloma_geometry::DeviceGrid;
use tetraloma_parallel::{IndexMap, Scatterer, agree};
use tetraloma_refcell::{NodeFamily, sub_entity_types};
use tetraloma_topology::{ConnKey, Connectivity, EntityBlock, GridError, Result};

use crate::dofmap::{SubEntityDimInput, build_continuous_block};
use crate::family::{Continuity, ElementFamily, validate_space_args};
use crate::numbering;
use crate::transpose::{TransposedBlock, WriterBlockInput, build_transposed_block, build_writers};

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

struct RawDofBlock {
    element: Arc<Element>,
    dofs: DeviceStrided<u32>,
    signs: Option<DeviceStrided<u32>>,
    dense_transforms: bool,
    num_cells: usize,
    num_owned_cells: usize,
}

/// Builds per-block transposed dofmaps and owned-first writer bitsets for `blocks`.
fn finalize_blocks(
    client: &Client,
    blocks: Vec<RawDofBlock>,
    num_local_dofs: usize,
    num_owned_dofs: usize,
) -> Result<(Vec<DofMap>, Vec<TransposedBlock>)> {
    let mut transposed = Vec::with_capacity(blocks.len());
    for b in &blocks {
        transposed.push(build_transposed_block(
            client,
            &b.dofs,
            b.signs.as_ref(),
            b.num_cells,
            b.element.dim(),
            num_local_dofs,
        )?);
    }
    let writer_inputs: Vec<WriterBlockInput<'_>> = blocks
        .iter()
        .zip(&transposed)
        .map(|(b, tb)| WriterBlockInput {
            dofs: &b.dofs,
            transposed: tb,
            num_cells: b.num_cells,
            num_owned_cells: b.num_owned_cells,
            dim: b.element.dim(),
        })
        .collect();
    let writers = build_writers(client, &writer_inputs, num_local_dofs, num_owned_dofs)?;
    let dofmaps = blocks
        .into_iter()
        .zip(writers)
        .map(|(b, writers)| DofMap {
            element: b.element,
            dofs: b.dofs,
            signs: b.signs,
            writers,
            dense_transforms: b.dense_transforms,
        })
        .collect();
    Ok((dofmaps, transposed))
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
    #[allow(dead_code)] // read by FunctionAccumulate in M14.T5
    transposed: Vec<TransposedBlock>,
    index_map: IndexMap,
    #[allow(dead_code)] // used by GridFunction halo exchange in M14.T6
    real_scatterer: OnceCell<Scatterer>,
    #[allow(dead_code)] // used by GridFunction halo exchange in M14.T6
    complex_scatterer: OnceCell<Scatterer>,
}

struct DimEntities<'a> {
    dim: usize,
    entity_blocks: &'a [EntityBlock],
    downward: &'a [DeviceStrided<u32>],
}

struct ContinuousCarrierSpecs<'a> {
    specs: Vec<(&'a IndexMap, usize)>,
    dim_starts: Vec<usize>,
    cell_start: usize,
}

fn dofs_per_entity_type(elements: &[Arc<Element>], d: usize, e_ty: CellType) -> Result<usize> {
    let mut found: Option<usize> = None;
    for el in elements {
        let cell_ty = el.key().cell;
        for (le, &sub_ty) in sub_entity_types(cell_ty, d).iter().enumerate() {
            if sub_ty == e_ty {
                let k = el.entity_dofs(d, le).len();
                if let Some(prev) = found
                    && prev != k
                {
                    return Err(GridError::SpaceMismatch(
                        "elements disagree on DOF count for shared entity type",
                    ));
                }
                found = Some(k);
            }
        }
    }
    Ok(found.unwrap_or(0))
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
        let check_dims = (|| -> Result<Vec<DimEntities<'_>>> {
            let mut dim_data = Vec::with_capacity(needed_dims.len());
            for &d in &needed_dims {
                let ebs = grid.entity_blocks(d)?;
                let key = ConnKey {
                    from: G::TD::N as u8,
                    to: d as u8,
                };
                match grid.connectivity(key) {
                    Ok(Connectivity::Downward(down)) => {
                        if down.len() != cell_blocks.len() {
                            return Err(GridError::SpaceMismatch(
                                "downward connectivity block count does not match cell blocks",
                            ));
                        }
                        dim_data.push(DimEntities {
                            dim: d,
                            entity_blocks: ebs,
                            downward: down.as_slice(),
                        });
                    }
                    Ok(Connectivity::Upward(_)) => {
                        return Err(GridError::SpaceMismatch(
                            "expected downward cell-to-entity connectivity",
                        ));
                    }
                    Err(GridError::ConnectivityNotCreated(_)) => {
                        return Err(GridError::EntitiesNotCreated(d));
                    }
                    Err(e) => return Err(e),
                }
            }
            Ok(dim_data)
        })();
        let dim_data = agree(comm, check_dims)?;

        let client = grid.client();
        let (index_map, dofmaps, transposed) = match continuity {
            Continuity::Discontinuous => {
                let specs: Vec<(&IndexMap, usize)> = cell_blocks
                    .iter()
                    .zip(&elements)
                    .map(|(cb, el)| (&cb.index_map, el.dim()))
                    .collect();
                let (carriers, index_map) = numbering::build_index_map(comm, &specs)?;
                let build_blocks = (|| -> Result<(Vec<DofMap>, Vec<TransposedBlock>)> {
                    let mut raw = Vec::with_capacity(cell_blocks.len());
                    for ((cb, element), carrier) in cell_blocks.iter().zip(elements).zip(&carriers)
                    {
                        let dim = element.dim();
                        let num_cells = cb.index_map.num_local();
                        let num_owned_cells = cb.index_map.num_owned();
                        let dofs = build_dg_dofs(
                            client,
                            num_cells,
                            num_owned_cells,
                            dim,
                            carrier.owned_dof_offset,
                            carrier.ghost_dof_offset,
                        )?;
                        raw.push(RawDofBlock {
                            element,
                            dofs,
                            signs: None,
                            dense_transforms: false,
                            num_cells,
                            num_owned_cells,
                        });
                    }
                    finalize_blocks(client, raw, index_map.num_local(), index_map.num_owned())
                })();
                let (dofmaps, transposed) = agree(comm, build_blocks)?;
                (index_map, dofmaps, transposed)
            }
            Continuity::Continuous => {
                let carrier_specs = agree(
                    comm,
                    (|| -> Result<ContinuousCarrierSpecs<'_>> {
                        let mut specs = Vec::new();
                        let k_vertex = dofs_per_entity_type(&elements, 0, CellType::Point)?;
                        specs.push((grid.vertex_index_map(), k_vertex));
                        let mut dim_starts = Vec::with_capacity(dim_data.len());
                        for de in &dim_data {
                            dim_starts.push(specs.len());
                            for eb in de.entity_blocks {
                                let k = dofs_per_entity_type(&elements, de.dim, eb.cell)?;
                                specs.push((&eb.index_map, k));
                            }
                        }
                        let cell_start = specs.len();
                        for (cb, el) in cell_blocks.iter().zip(&elements) {
                            specs.push((&cb.index_map, el.entity_dofs(G::TD::N, 0).len()));
                        }
                        Ok(ContinuousCarrierSpecs {
                            specs,
                            dim_starts,
                            cell_start,
                        })
                    })(),
                )?;
                let (carriers, index_map) = numbering::build_index_map(comm, &carrier_specs.specs)?;
                let build_blocks = (|| -> Result<(Vec<DofMap>, Vec<TransposedBlock>)> {
                    let mut raw = Vec::with_capacity(cell_blocks.len());
                    for (b, (cb, element)) in cell_blocks.iter().zip(elements).enumerate() {
                        let num_cells = cb.index_map.num_local();
                        let num_owned_cells = cb.index_map.num_owned();
                        let sub_dims: Vec<SubEntityDimInput<'_>> = dim_data
                            .iter()
                            .zip(&carrier_specs.dim_starts)
                            .map(|(de, &c_start)| SubEntityDimInput {
                                dim: de.dim,
                                entity_blocks: de.entity_blocks,
                                carriers: &carriers[c_start..c_start + de.entity_blocks.len()],
                                downward: &de.downward[b],
                            })
                            .collect();
                        let assembled = build_continuous_block(
                            client,
                            &element,
                            &cb.vertices,
                            grid.permutation_info(b),
                            num_cells,
                            num_owned_cells,
                            &carriers[0],
                            &sub_dims,
                            &carriers[carrier_specs.cell_start + b],
                        )?;
                        raw.push(RawDofBlock {
                            element,
                            dofs: assembled.dofs,
                            signs: assembled.signs,
                            dense_transforms: assembled.dense_transforms,
                            num_cells,
                            num_owned_cells,
                        });
                    }
                    finalize_blocks(client, raw, index_map.num_local(), index_map.num_owned())
                })();
                let (dofmaps, transposed) = agree(comm, build_blocks)?;
                (index_map, dofmaps, transposed)
            }
        };

        let block_size = block_shape.iter().copied().product();
        Ok(FunctionSpace {
            grid,
            family,
            continuity,
            block_shape: block_shape.to_vec(),
            block_size,
            dofmaps,
            transposed,
            index_map,
            real_scatterer: OnceCell::new(),
            complex_scatterer: OnceCell::new(),
        })
    }

    #[doc(hidden)]
    pub fn geometry(grid: &'g G) -> Result<Self> {
        let comm = grid.comm();
        let cell_blocks = grid.cell_blocks();
        let index_map = grid.node_index_map().clone();

        let validate = (|| -> Result<(ElementFamily, Vec<Arc<Element>>)> {
            u32::try_from(index_map.num_local()).map_err(|_| GridError::TooLarge)?;
            let mut degree_family: Option<(u32, NodeFamily)> = None;
            for (b, cb) in cell_blocks.iter().enumerate() {
                let gb = grid.geometry_block(b);
                if gb.element.cell != cb.cell {
                    return Err(GridError::SpaceMismatch(
                        "geometry block cell type does not match cell block",
                    ));
                }
                let df = (gb.element.degree, gb.element.family);
                match degree_family {
                    None => degree_family = Some(df),
                    Some(prev) if prev != df => {
                        return Err(GridError::SpaceMismatch(
                            "FunctionSpace::geometry requires uniform degree and node family across geometry blocks",
                        ));
                    }
                    Some(_) => {}
                }
            }
            let (degree, node_family) = degree_family.unwrap_or((1, NodeFamily::Equispaced));
            let family = ElementFamily {
                family: Family::Lagrange,
                degree,
                variant: Variant::Nodal(node_family),
                map: None,
            };
            let mut elements = Vec::with_capacity(cell_blocks.len());
            for (b, cb) in cell_blocks.iter().enumerate() {
                let el = family.element(cb.cell.into())?;
                let gb = grid.geometry_block(b);
                let expected_len = cb
                    .index_map
                    .num_local()
                    .checked_mul(el.dim())
                    .ok_or(GridError::TooLarge)?;
                if gb.dofmap.stride as usize != el.dim() || gb.dofmap.data.len() != expected_len {
                    return Err(GridError::SpaceMismatch(
                        "geometry block dofmap shape does not match coordinate element",
                    ));
                }
                elements.push(el);
            }
            Ok((family, elements))
        })();
        let (family, elements) = agree(comm, validate)?;

        let client = grid.client();
        let build_blocks = {
            let mut raw = Vec::with_capacity(cell_blocks.len());
            for (b, (cb, element)) in cell_blocks.iter().zip(elements).enumerate() {
                let gb = grid.geometry_block(b);
                raw.push(RawDofBlock {
                    element,
                    dofs: DeviceStrided {
                        data: gb.dofmap.data.share(),
                        stride: gb.dofmap.stride,
                    },
                    signs: None,
                    dense_transforms: false,
                    num_cells: cb.index_map.num_local(),
                    num_owned_cells: cb.index_map.num_owned(),
                });
            }
            finalize_blocks(client, raw, index_map.num_local(), index_map.num_owned())
        };
        let (dofmaps, transposed) = agree(comm, build_blocks)?;

        Ok(FunctionSpace {
            grid,
            family,
            continuity: Continuity::Continuous,
            block_shape: vec![G::GD::N],
            block_size: G::GD::N,
            dofmaps,
            transposed,
            index_map,
            real_scatterer: OnceCell::new(),
            complex_scatterer: OnceCell::new(),
        })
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

    #[allow(dead_code)] // read by FunctionAccumulate in M14.T5
    pub(crate) fn transposed(&self, b: usize) -> &TransposedBlock {
        &self.transposed[b]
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
