// Design: section 28, Listing F1; ADR-0071, ADR-0074, ADR-0085.
//! Function spaces and per-block degree-of-freedom maps.

use std::cell::OnceCell;
use std::sync::Arc;
use tetraloma_device::DeviceError::UnsupportedBackend;

use cubecl::prelude::*;
use tetraloma_device::Client;
use tetraloma_device::{DeviceBuffer, DeviceStrided, debug_assert_bindings};
use tetraloma_dims::{CellType, Dim};
use tetraloma_element::{Element, Family, Variant};
use tetraloma_geometry::{DeviceGrid, QuadRule};
use tetraloma_parallel::{IndexMap, Scatterer, agree};
use tetraloma_refcell::{NodeFamily, sub_entity_types};
use tetraloma_topology::{ConnKey, Connectivity, EntityBlock, GridError, Result};

use crate::dofmap::{
    SubEntityDimInput, ValidatedContinuousInputs, assemble_continuous_block,
    validate_continuous_inputs,
};
use crate::family::{Continuity, ElementFamily, validate_space_args};
use crate::native::{self, dofs::Numbering};
use crate::numbering;
use crate::transpose::{TransposedBlock, WriterBlockInput, build_transposed_block, build_writers};
use crate::util::{check_parts, fit_u32, scalar_plan};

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
    let stride = fit_u32(dim)?;
    let len = num_cells.checked_mul(dim).ok_or(GridError::TooLarge)?;
    let n = fit_u32(len)?;
    let owned_entries = fit_u32(num_owned.checked_mul(dim).ok_or(GridError::TooLarge)?)?;
    let out = DeviceBuffer::<u32>::uninit(client, len)?;
    if len > 0 && client.is_native_cpu() {
        let entries = Numbering {
            num_owned: owned_entries,
            owned_base: owned_offset,
            ghost_base: ghost_offset,
        };
        native::dofs::fill_dg_dofs(client, &out, len, entries)?;
    } else if len > 0 {
        let plan = scalar_plan(client, len, size_of::<u32>())?;
        debug_assert_bindings(client, 1);
        // SAFETY: `out` holds `len` u32 words (padded to VECTOR_PAD); the kernel writes only
        // indices `i < len`, and `plan` is a scalar launch covering `len` items.
        unsafe {
            fill_dg_dofs_kernel::launch_unchecked(
                client.as_cubecl().ok_or(UnsupportedBackend("CubeCL"))?,
                plan.cube_count,
                plan.cube_dim,
                out.as_cubecl()?.arg(),
                n,
                owned_entries,
                owned_offset,
                ghost_offset,
                plan.items_per_unit,
            );
            tetraloma_device::native_exec::record_cubecl_launch();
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

// Design: section 28, Listing F1; ADR-0085.
/// Degree-of-freedom map, folded sign bits, writer bits and dense-transformation flag for one
/// cell block of a [`FunctionSpace`].
///
/// Every cell in the block has `element.dim()` local DOF slots stored contiguously on the device
/// in [`dofs`](Self::dofs). For continuous spaces, signed-permutation DOF transformations of shared
/// edges and faces are folded into `dofs` and [`signs`](Self::signs) once when the space is built;
/// sub-entities whose transformations are dense keep canonical entity order and set
/// [`dense_transforms`](Self::dense_transforms) so evaluation applies their dense blocks in a
/// separate pass. See [Dofmaps and writer bits].
///
/// # Example
///
/// ```
/// use tetraloma::prelude::*;
///
/// // `mesh`: a 2×2 triangular unit square on the test device; see "Building a mesh".
/// # let client = tetraloma_testing::test_client();
/// # let mut mesh = tetraloma_testing::square_box(Cell2::Triangle, 2, 1).build::<f32, D2, D2>(&client)?;
/// let p2 = ElementFamily {
///     family: Family::Lagrange,
///     degree: 2,
///     variant: Variant::Nodal(NodeFamily::Equispaced),
///     map: None,
/// };
/// mesh.create_entities_for(&p2, Continuity::Continuous)?;
/// let space = FunctionSpace::new(&mesh, p2, Continuity::Continuous, &[])?;
/// let dm: &DofMap = space.dofmap(0);
/// assert_eq!(dm.element.dim(), 6);
/// assert_eq!(dm.dofs.stride, 6);
/// assert!(dm.signs.is_none());
/// assert!(!dm.dense_transforms);
/// assert_eq!(dm.writers.stride, 1);
/// # Ok::<(), GridError>(())
/// ```
///
/// [Dofmaps and writer bits]: https://tetracl.github.io/tetraloma/fem/function-spaces.html#dofmaps-and-writer-bits
pub struct DofMap {
    /// The reference finite element of this cell block.
    pub element: Arc<Element>,
    /// Local DOF indices on the device, with stride `element.dim()` per cell (`cells × dim`);
    /// signed-permutation transformations are already folded in for continuous spaces.
    pub dofs: DeviceStrided<u32>,
    /// Packed `u32` sign bitset per cell (stride `⌈element.dim() / 32⌉` words per cell; bit
    /// `k % 32` of word `c * stride + k / 32` is `1` when slot `k` of cell `c` carries a negative
    /// sign, and unused high bits are `0`). `None` for discontinuous spaces, geometry spaces and
    /// elements whose signed-permutation base transformations have no negative signs.
    pub signs: Option<DeviceStrided<u32>>,
    /// Packed `u32` writer bitset per cell (stride `⌈element.dim() / 32⌉` words per cell; unused
    /// high bits `0`). Across all cell blocks on a rank, exactly one slot on an owned cell is set
    /// for each owned DOF (`0..index_map.num_owned()`), and no slot is set for ghost DOFs.
    pub writers: DeviceStrided<u32>,
    /// `true` when at least one sub-entity of this block requires a dense DOF transformation
    /// (such as tetrahedral `N1curl` or `RaviartThomas` triangular faces at degree 2 or higher).
    /// Always `false` for discontinuous spaces and geometry spaces; can be `true` only in
    /// continuous spaces.
    pub dense_transforms: bool,
}

// Design: section 28, Listing F1; ADR-0071, ADR-0085.
/// A finite-element function space over a [`DeviceGrid`]: one [`DofMap`] per cell block and a
/// distributed [`IndexMap`] numbering the owned and ghost degrees of freedom.
///
/// Build an entity-numbered space with [`FunctionSpace::new`] (after creating any intermediate
/// mesh entities returned by [`ElementFamily::dof_dimensions`], for example through
/// `Mesh::create_entities_for`), or wrap the mesh's own coordinate dofmaps without copying via
/// [`FunctionSpace::geometry`]. See [Building a function space], [Dofmaps and writer bits] and
/// [Geometry spaces].
///
/// # Example
///
/// ```
/// use tetraloma::prelude::*;
///
/// // `mesh`: a 2×2 triangular unit square on the test device; see "Building a mesh".
/// # let client = tetraloma_testing::test_client();
/// # let mut mesh = tetraloma_testing::square_box(Cell2::Triangle, 2, 1).build::<f32, D2, D2>(&client)?;
/// let p2 = ElementFamily {
///     family: Family::Lagrange,
///     degree: 2,
///     variant: Variant::Nodal(NodeFamily::Equispaced),
///     map: None,
/// };
/// mesh.create_entities_for(&p2, Continuity::Continuous)?;
/// let space = FunctionSpace::new(&mesh, p2, Continuity::Continuous, &[])?;
/// // A 2×2 grid of P2 triangles has (2·2 + 1)² = 25 global DOFs.
/// assert_eq!(space.num_global_dofs(), 25);
/// assert_eq!(space.block_size(), 1);
/// # Ok::<(), GridError>(())
/// ```
///
/// [Building a function space]: https://tetracl.github.io/tetraloma/fem/function-spaces.html#building-a-function-space
/// [Dofmaps and writer bits]: https://tetracl.github.io/tetraloma/fem/function-spaces.html#dofmaps-and-writer-bits
/// [Geometry spaces]: https://tetracl.github.io/tetraloma/fem/function-spaces.html#geometry-spaces
pub struct FunctionSpace<'g, G: DeviceGrid> {
    grid: &'g G,
    family: ElementFamily,
    continuity: Continuity,
    block_shape: Vec<usize>,
    block_size: usize,
    is_geometry: bool,
    dofmaps: Vec<DofMap>,
    transposed: Vec<TransposedBlock>,
    dense_transform_caches: Vec<OnceCell<crate::dof_transform::DenseTransformCache<G::F>>>,
    element_coeffs_caches: Vec<OnceCell<DeviceBuffer<G::F>>>,
    index_map: IndexMap,
    real_scatterer: OnceCell<Scatterer>,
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
    validated_blocks: Vec<ValidatedContinuousInputs<'a>>,
}

fn check_total_dofmap_entries(
    block_shapes: impl IntoIterator<Item = (usize, usize)>,
) -> Result<()> {
    let mut total = 0_usize;
    for (num_cells, dim) in block_shapes {
        let entries = num_cells.checked_mul(dim).ok_or(GridError::TooLarge)?;
        total = total.checked_add(entries).ok_or(GridError::TooLarge)?;
    }
    // Matches `build_writers`, which reserves `u32::MAX` as the `ReduceOp::Min` sentinel.
    if total >= u32::MAX as usize {
        return Err(GridError::TooLarge);
    }
    Ok(())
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
    // Design: section 28, Listing F1; ADR-0071, ADR-0085.
    /// Builds an entity-numbered function space on `grid` with the given `family`, `continuity`
    /// and `block_shape`.
    ///
    /// This constructor is collective on distributed meshes: every rank agrees on validation and
    /// device errors, and exchanges only per-block DOF offsets over one neighbourhood exchange
    /// (zero per-DOF communication). Entity creation stays explicit: for
    /// [`Continuity::Continuous`], every intermediate dimension `d` reported by
    /// [`ElementFamily::dof_dimensions`] (and its downward cell-to-entity connectivity) must
    /// already exist on `grid` (for example after `Mesh::create_entities_for`).
    /// [`Continuity::Discontinuous`] spaces use only the cell blocks and require no created
    /// entities.
    ///
    /// `block_shape` attaches a tensor block of components to each scalar DOF: `&[]` for scalar
    /// spaces (`block_size() == 1`), `&[d]` for vector spaces, or `&[r, c]` for matrix spaces,
    /// with rank 0, 1 or 2 and extents in `1..=3`. See [Building a function space] and
    /// [Element families and continuity].
    ///
    /// # Errors
    ///
    /// - [`GridError::SpaceMismatch`] if `block_shape` has rank > 2 or any extent outside `1..=3`,
    ///   if `family.map` is an unsupported override, if a discontinuous-only element or
    ///   `Some(MapType::L2Piola)` is requested with [`Continuity::Continuous`], or if cell blocks
    ///   disagree on the DOF count of a shared entity type.
    /// - [`GridError::UnsupportedElement`] if `family` is not supported on one of `grid`'s cell
    ///   types.
    /// - [`GridError::EntitiesNotCreated`] for the first required intermediate dimension `d`
    ///   missing from `grid`.
    /// - [`GridError::BackendMismatch`] if continuous vertex, downward-connectivity or
    ///   permutation buffers and the grid mix native CPU and CubeCL, or [`GridError::Server`] with
    ///   `ServerError::ForeignHandle` for distinct CubeCL servers. These checks include empty
    ///   blocks.
    /// - [`GridError::RemoteFailure`] on ranks without a local error if another rank fails.
    /// - [`GridError::TooLarge`] if the local DOF count exceeds `u32::MAX`, the total local
    ///   dofmap entries across all cell blocks (`Σ num_cells · element.dim()`) reaches
    ///   `u32::MAX`, or the global count reaches `2⁶³`.
    /// - Communication and device allocation errors.
    ///
    /// # Example
    ///
    /// ```
    /// use tetraloma::prelude::*;
    ///
    /// // `mesh`: a 2×2 triangular unit square on the test device; see "Building a mesh".
    /// # let client = tetraloma_testing::test_client();
    /// # let mut mesh = tetraloma_testing::square_box(Cell2::Triangle, 2, 1).build::<f32, D2, D2>(&client)?;
    /// let p2 = ElementFamily {
    ///     family: Family::Lagrange,
    ///     degree: 2,
    ///     variant: Variant::Nodal(NodeFamily::Equispaced),
    ///     map: None,
    /// };
    /// mesh.create_entities_for(&p2, Continuity::Continuous)?;
    /// // A 2D vector-valued P2 Lagrange space (block shape [2]).
    /// let space = FunctionSpace::new(&mesh, p2, Continuity::Continuous, &[2])?;
    /// assert_eq!(space.num_global_dofs(), 25);
    /// assert_eq!(space.block_shape(), &[2]);
    /// assert_eq!(space.block_size(), 2);
    /// # Ok::<(), GridError>(())
    /// ```
    ///
    /// [Building a function space]: https://tetracl.github.io/tetraloma/fem/function-spaces.html#building-a-function-space
    /// [Element families and continuity]: https://tetracl.github.io/tetraloma/fem/function-spaces.html#element-families-and-continuity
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
            validate_space_args(family, continuity, block_shape, &cell_types).and_then(|els| {
                check_total_dofmap_entries(
                    cell_blocks
                        .iter()
                        .zip(&els)
                        .map(|(cb, el)| (cb.index_map.num_local(), el.dim())),
                )?;
                Ok(els)
            }),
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
                        let mut validated_blocks = Vec::with_capacity(cell_blocks.len());
                        let mut downward_dims = Vec::with_capacity(dim_data.len());
                        for (b, (cb, el)) in cell_blocks.iter().zip(&elements).enumerate() {
                            specs.push((&cb.index_map, el.entity_dofs(G::TD::N, 0).len()));
                            downward_dims.clear();
                            for de in &dim_data {
                                downward_dims.push((de.dim, &de.downward[b]));
                            }
                            // Keep each block's exact permutation_info view through validation and
                            // dofmap assembly.
                            let perm_info = grid.permutation_info(b);
                            validated_blocks.push(validate_continuous_inputs(
                                client,
                                el,
                                &cb.vertices,
                                perm_info,
                                cb.index_map.num_local(),
                                &downward_dims,
                            )?);
                        }
                        Ok(ContinuousCarrierSpecs {
                            specs,
                            dim_starts,
                            cell_start,
                            validated_blocks,
                        })
                    })(),
                )?;
                let (carriers, index_map) = numbering::build_index_map(comm, &carrier_specs.specs)?;
                let build_blocks = (|| -> Result<(Vec<DofMap>, Vec<TransposedBlock>)> {
                    let mut raw = Vec::with_capacity(cell_blocks.len());
                    for (b, ((cb, element), validated)) in cell_blocks
                        .iter()
                        .zip(elements)
                        .zip(carrier_specs.validated_blocks)
                        .enumerate()
                    {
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
                        let assembled = assemble_continuous_block(
                            client,
                            &element,
                            validated,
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
        let dense_transform_caches = (0..dofmaps.len()).map(|_| OnceCell::new()).collect();
        let element_coeffs_caches = (0..dofmaps.len()).map(|_| OnceCell::new()).collect();
        Ok(FunctionSpace {
            grid,
            family,
            continuity,
            block_shape: block_shape.to_vec(),
            block_size,
            is_geometry: false,
            dofmaps,
            transposed,
            dense_transform_caches,
            element_coeffs_caches,
            index_map,
            real_scatterer: OnceCell::new(),
            complex_scatterer: OnceCell::new(),
        })
    }

    // Design: section 28, Listing F1; ADR-0085.
    /// Wraps `grid`'s coordinate geometry as a continuous vector Lagrange function space of block
    /// shape `[GD]` without copying the geometry dofmaps.
    ///
    /// Each block's [`DofMap::dofs`] shares the underlying device allocation of the matching
    /// `GeometryBlock::dofmap`, the space's [`IndexMap`] is cloned from `grid.node_index_map()`,
    /// `signs` is `None` and `dense_transforms` is `false`. No intermediate mesh entities are
    /// required. On an empty mesh (zero cell blocks), the family defaults to degree-1 equispaced
    /// Lagrange. This constructor is collective on distributed meshes. See [Geometry spaces].
    ///
    /// # Errors
    ///
    /// - [`GridError::SpaceMismatch`] if geometry blocks differ in polynomial degree or node
    ///   family, or if a geometry block does not match its cell block or coordinate element.
    /// - [`GridError::BackendMismatch`] if a dofmap and the grid mix native CPU and CubeCL,
    ///   or [`GridError::Server`] with `ServerError::ForeignHandle` for distinct CubeCL servers.
    ///   These checks include empty blocks.
    /// - [`GridError::RemoteFailure`] on ranks without a local error if another rank fails.
    /// - [`GridError::UnsupportedElement`] if a geometry block's coordinate element is outside the
    ///   supported Lagrange table.
    /// - [`GridError::TooLarge`] if the local node count exceeds `u32::MAX` or the total local
    ///   dofmap entries across all cell blocks (`Σ num_cells · element.dim()`) reaches
    ///   `u32::MAX`.
    /// - Communication and device allocation errors.
    ///
    /// # Example
    ///
    /// ```
    /// use tetraloma::prelude::*;
    ///
    /// // `mesh`: a 2×2 triangular unit square with degree-2 geometry on the test device; see "Building a mesh".
    /// # let client = tetraloma_testing::test_client();
    /// # let mesh = tetraloma_testing::square_box(Cell2::Triangle, 2, 2).build::<f32, D2, D2>(&client)?;
    /// let geom = FunctionSpace::geometry(&mesh)?;
    /// assert_eq!(geom.continuity(), Continuity::Continuous);
    /// assert_eq!(geom.family().degree, 2);
    /// assert_eq!(geom.block_shape(), &[2]);
    /// // A 2×2 grid of P2 triangles has (2·2 + 1)² = 25 geometry nodes.
    /// assert_eq!(geom.num_global_dofs(), 25);
    /// assert_eq!(geom.num_global_dofs(), mesh.node_index_map().size_global() as u64);
    /// # Ok::<(), GridError>(())
    /// ```
    ///
    /// [Geometry spaces]: https://tetracl.github.io/tetraloma/fem/function-spaces.html#geometry-spaces
    pub fn geometry(grid: &'g G) -> Result<Self> {
        let comm = grid.comm();
        let client = grid.client();
        let cell_blocks = grid.cell_blocks();
        let index_map = grid.node_index_map().clone();

        let validate = (|| -> Result<(ElementFamily, Vec<RawDofBlock>)> {
            fit_u32(index_map.num_local())?;
            let mut degree_family: Option<(u32, NodeFamily)> = None;
            // Keep the exact views supplied by a custom grid through validation and sharing.
            let mut dofmaps = Vec::with_capacity(cell_blocks.len());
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
                dofmaps.push(&gb.dofmap);
            }
            let (degree, node_family) = degree_family.unwrap_or((1, NodeFamily::Equispaced));
            let family = ElementFamily {
                family: Family::Lagrange,
                degree,
                variant: Variant::Nodal(node_family),
                map: None,
            };
            let mut raw = Vec::with_capacity(cell_blocks.len());
            for (cb, dofmap) in cell_blocks.iter().zip(dofmaps) {
                let element = family.element(cb.cell.into())?;
                let num_cells = cb.index_map.num_local();
                let expected_len = num_cells
                    .checked_mul(element.dim())
                    .ok_or(GridError::TooLarge)?;
                if dofmap.stride as usize != element.dim() || dofmap.data.len() != expected_len {
                    return Err(GridError::SpaceMismatch(
                        "geometry block dofmap shape does not match coordinate element",
                    ));
                }
                client.check_buffer(&dofmap.data)?;
                raw.push(RawDofBlock {
                    element,
                    dofs: DeviceStrided {
                        data: dofmap.data.share(),
                        stride: dofmap.stride,
                    },
                    signs: None,
                    dense_transforms: false,
                    num_cells,
                    num_owned_cells: cb.index_map.num_owned(),
                });
            }
            check_total_dofmap_entries(raw.iter().map(|b| (b.num_cells, b.element.dim())))?;
            Ok((family, raw))
        })();
        let (family, raw) = agree(comm, validate)?;
        let build_blocks =
            finalize_blocks(client, raw, index_map.num_local(), index_map.num_owned());
        let (dofmaps, transposed) = agree(comm, build_blocks)?;

        let dense_transform_caches = (0..dofmaps.len()).map(|_| OnceCell::new()).collect();
        let element_coeffs_caches = (0..dofmaps.len()).map(|_| OnceCell::new()).collect();
        Ok(FunctionSpace {
            grid,
            family,
            continuity: Continuity::Continuous,
            block_shape: vec![G::GD::N],
            block_size: G::GD::N,
            is_geometry: true,
            dofmaps,
            transposed,
            dense_transform_caches,
            element_coeffs_caches,
            index_map,
            real_scatterer: OnceCell::new(),
            complex_scatterer: OnceCell::new(),
        })
    }

    // Design: section 28, Listing F1.
    /// The underlying mesh over which this function space is defined.
    ///
    /// See [Building a function space].
    ///
    /// # Example
    ///
    /// ```
    /// use tetraloma::prelude::*;
    ///
    /// // `mesh`: a 2×2 triangular unit square on the test device; see "Building a mesh".
    /// # let client = tetraloma_testing::test_client();
    /// # let mesh = tetraloma_testing::square_box(Cell2::Triangle, 2, 1).build::<f32, D2, D2>(&client)?;
    /// let space = FunctionSpace::geometry(&mesh)?;
    /// assert_eq!(space.grid().cell_blocks().len(), 1);
    /// # Ok::<(), GridError>(())
    /// ```
    ///
    /// [Building a function space]: https://tetracl.github.io/tetraloma/fem/function-spaces.html#building-a-function-space
    pub fn grid(&self) -> &'g G {
        self.grid
    }

    // Design: section 28, Listing F1.
    /// The [`ElementFamily`] of this function space.
    ///
    /// See [Building a function space].
    ///
    /// # Example
    ///
    /// ```
    /// use tetraloma::prelude::*;
    ///
    /// // `mesh`: a 2×2 triangular unit square on the test device; see "Building a mesh".
    /// # let client = tetraloma_testing::test_client();
    /// # let mesh = tetraloma_testing::square_box(Cell2::Triangle, 2, 1).build::<f32, D2, D2>(&client)?;
    /// let p1 = ElementFamily {
    ///     family: Family::Lagrange,
    ///     degree: 1,
    ///     variant: Variant::Nodal(NodeFamily::Equispaced),
    ///     map: None,
    /// };
    /// let space = FunctionSpace::new(&mesh, p1, Continuity::Continuous, &[])?;
    /// assert_eq!(space.family(), p1);
    /// # Ok::<(), GridError>(())
    /// ```
    ///
    /// [Building a function space]: https://tetracl.github.io/tetraloma/fem/function-spaces.html#building-a-function-space
    pub fn family(&self) -> ElementFamily {
        self.family
    }

    // Design: section 28, Listing F1.
    /// Whether degrees of freedom are shared across neighbouring cells ([`Continuity::Continuous`])
    /// or kept independent per cell ([`Continuity::Discontinuous`]).
    ///
    /// See [Element families and continuity] and [Building a function space].
    ///
    /// # Example
    ///
    /// ```
    /// use tetraloma::prelude::*;
    ///
    /// // `mesh`: a 2×2 triangular unit square on the test device; see "Building a mesh".
    /// # let client = tetraloma_testing::test_client();
    /// # let mesh = tetraloma_testing::square_box(Cell2::Triangle, 2, 1).build::<f32, D2, D2>(&client)?;
    /// let dg1 = ElementFamily {
    ///     family: Family::Lagrange,
    ///     degree: 1,
    ///     variant: Variant::Legendre,
    ///     map: None,
    /// };
    /// let space = FunctionSpace::new(&mesh, dg1, Continuity::Discontinuous, &[])?;
    /// assert_eq!(space.continuity(), Continuity::Discontinuous);
    /// # Ok::<(), GridError>(())
    /// ```
    ///
    /// [Element families and continuity]: https://tetracl.github.io/tetraloma/fem/function-spaces.html#element-families-and-continuity
    /// [Building a function space]: https://tetracl.github.io/tetraloma/fem/function-spaces.html#building-a-function-space
    pub fn continuity(&self) -> Continuity {
        self.continuity
    }

    // Design: section 28, Listing F1.
    /// Tensor block shape attached to each scalar degree of freedom (`&[]` for scalar spaces,
    /// `&[d]` for vector spaces, `&[r, c]` for matrix spaces).
    ///
    /// See [Building a function space].
    ///
    /// # Example
    ///
    /// ```
    /// use tetraloma::prelude::*;
    ///
    /// // `mesh`: a 2×2 triangular unit square on the test device; see "Building a mesh".
    /// # let client = tetraloma_testing::test_client();
    /// # let mesh = tetraloma_testing::square_box(Cell2::Triangle, 2, 1).build::<f32, D2, D2>(&client)?;
    /// let p1 = ElementFamily {
    ///     family: Family::Lagrange,
    ///     degree: 1,
    ///     variant: Variant::Nodal(NodeFamily::Equispaced),
    ///     map: None,
    /// };
    /// let space = FunctionSpace::new(&mesh, p1, Continuity::Continuous, &[2, 2])?;
    /// assert_eq!(space.block_shape(), &[2, 2]);
    /// # Ok::<(), GridError>(())
    /// ```
    ///
    /// [Building a function space]: https://tetracl.github.io/tetraloma/fem/function-spaces.html#building-a-function-space
    pub fn block_shape(&self) -> &[usize] {
        &self.block_shape
    }

    // Design: section 28, Listing F1.
    /// Product of [`block_shape`](Self::block_shape) (`1` for scalar spaces).
    ///
    /// See [Building a function space].
    ///
    /// # Example
    ///
    /// ```
    /// use tetraloma::prelude::*;
    ///
    /// // `mesh`: a 2×2 triangular unit square on the test device; see "Building a mesh".
    /// # let client = tetraloma_testing::test_client();
    /// # let mesh = tetraloma_testing::square_box(Cell2::Triangle, 2, 1).build::<f32, D2, D2>(&client)?;
    /// let p1 = ElementFamily {
    ///     family: Family::Lagrange,
    ///     degree: 1,
    ///     variant: Variant::Nodal(NodeFamily::Equispaced),
    ///     map: None,
    /// };
    /// let space = FunctionSpace::new(&mesh, p1, Continuity::Continuous, &[2, 3])?;
    /// assert_eq!(space.block_size(), 6);
    /// # Ok::<(), GridError>(())
    /// ```
    ///
    /// [Building a function space]: https://tetracl.github.io/tetraloma/fem/function-spaces.html#building-a-function-space
    pub fn block_size(&self) -> usize {
        self.block_size
    }

    // Design: section 28, Listing F1.
    /// The [`DofMap`] of cell block `b`, indexed like `self.grid().cell_blocks()`.
    ///
    /// See [Dofmaps and writer bits].
    ///
    /// # Panics
    ///
    /// Panics if `b >= self.grid().cell_blocks().len()`.
    ///
    /// # Example
    ///
    /// ```
    /// use tetraloma::prelude::*;
    ///
    /// // `mesh`: a 2×2 triangular unit square on the test device; see "Building a mesh".
    /// # let client = tetraloma_testing::test_client();
    /// # let mut mesh = tetraloma_testing::square_box(Cell2::Triangle, 2, 1).build::<f32, D2, D2>(&client)?;
    /// let n1 = ElementFamily {
    ///     family: Family::N1curl,
    ///     degree: 1,
    ///     variant: Variant::Legendre,
    ///     map: None,
    /// };
    /// mesh.create_entities_for(&n1, Continuity::Continuous)?;
    /// let space = FunctionSpace::new(&mesh, n1, Continuity::Continuous, &[])?;
    /// let dm = space.dofmap(0);
    /// assert_eq!(dm.element.dim(), 3);
    /// assert!(dm.signs.is_some());
    /// # Ok::<(), GridError>(())
    /// ```
    ///
    /// [Dofmaps and writer bits]: https://tetracl.github.io/tetraloma/fem/function-spaces.html#dofmaps-and-writer-bits
    pub fn dofmap(&self, b: usize) -> &DofMap {
        &self.dofmaps[b]
    }

    pub(crate) fn transposed(&self, b: usize) -> &TransposedBlock {
        &self.transposed[b]
    }

    pub(crate) fn scatterer(&self, parts: usize) -> Result<&Scatterer> {
        check_parts(parts)?;
        let cell = if parts == 1 {
            &self.real_scatterer
        } else {
            &self.complex_scatterer
        };
        if let Some(s) = cell.get() {
            return Ok(s);
        }
        let width = self
            .block_size
            .checked_mul(parts)
            .ok_or(GridError::TooLarge)?;
        let fresh = self.index_map.scatterer(self.grid.client(), width)?;
        Ok(cell.get_or_init(|| fresh))
    }

    // Design: section 28, Listing F1.
    /// The distributed [`IndexMap`] numbering `[owned | ghost]` degrees of freedom on this rank
    /// (one entry per DOF, not per block component).
    ///
    /// See [Building a function space] and [Index maps].
    ///
    /// # Example
    ///
    /// ```
    /// use tetraloma::prelude::*;
    ///
    /// // `mesh`: a 2×2 triangular unit square on the test device; see "Building a mesh".
    /// # let client = tetraloma_testing::test_client();
    /// # let mesh = tetraloma_testing::square_box(Cell2::Triangle, 2, 1).build::<f32, D2, D2>(&client)?;
    /// let p1 = ElementFamily {
    ///     family: Family::Lagrange,
    ///     degree: 1,
    ///     variant: Variant::Nodal(NodeFamily::Equispaced),
    ///     map: None,
    /// };
    /// let space = FunctionSpace::new(&mesh, p1, Continuity::Continuous, &[])?;
    /// // 3×3 vertices on the 2×2 square, all owned on a single rank.
    /// assert_eq!(space.index_map().owned_range(), (0, 9));
    /// assert!(space.index_map().ghosts().is_empty());
    /// # Ok::<(), GridError>(())
    /// ```
    ///
    /// [Building a function space]: https://tetracl.github.io/tetraloma/fem/function-spaces.html#building-a-function-space
    /// [Index maps]: https://tetracl.github.io/tetraloma/tutorials/halo-exchange.html#index-maps
    pub fn index_map(&self) -> &IndexMap {
        &self.index_map
    }

    // Design: section 28, Listing F1; ADR-0085.
    /// Total number of degrees of freedom across all ranks (`index_map().size_global() as u64`),
    /// independent of [`block_shape`](Self::block_shape).
    ///
    /// For a blocked space, the total number of scalar coefficients across all ranks is
    /// `num_global_dofs() * block_size() as u64`. See [Building a function space].
    ///
    /// # Example
    ///
    /// ```
    /// use tetraloma::prelude::*;
    ///
    /// // `mesh`: a 2×2 triangular unit square on the test device; see "Building a mesh".
    /// # let client = tetraloma_testing::test_client();
    /// # let mesh = tetraloma_testing::square_box(Cell2::Triangle, 2, 1).build::<f32, D2, D2>(&client)?;
    /// let p1 = ElementFamily {
    ///     family: Family::Lagrange,
    ///     degree: 1,
    ///     variant: Variant::Nodal(NodeFamily::Equispaced),
    ///     map: None,
    /// };
    /// let space = FunctionSpace::new(&mesh, p1, Continuity::Continuous, &[3])?;
    /// assert_eq!(space.num_global_dofs(), 9);
    /// assert_eq!(space.block_size(), 3);
    /// # Ok::<(), GridError>(())
    /// ```
    ///
    /// [Building a function space]: https://tetracl.github.io/tetraloma/fem/function-spaces.html#building-a-function-space
    pub fn num_global_dofs(&self) -> u64 {
        self.index_map.size_global() as u64
    }

    // Design: section 29, Listing F2; ADR-0087.
    /// Integrates `values` against `op` applied to the basis functions of this space over owned
    /// cells, returning an L-vector `[dof][component][part]` on the device with owned DOF entries
    /// assembled across ranks and ghost entries zeroed.
    ///
    /// For every owned degree of freedom `i`, the assembled entry is
    ///
    /// ```text
    /// b_i = Σ_K Σ_q w_q · |det J(ξ_q)| · values(x_q) · op(φ_i)(x_q)
    /// ```
    ///
    /// summed in a deterministic order over owned cells (`0..cell_block.index_map.num_owned()`) so
    /// distributed meshes never double-count ghost cells, then reverse-scattered from ghost DOFs to
    /// their owners (`ReverseOp::Add`) and ghost entries zeroed with `+0.0`. Whether `values` is
    /// real (`PARTS = 1`) or complex (`PARTS = 2`) is inferred from `values.components()`
    /// (`block_size() * op_val_size` or twice that). On oriented 3D surfaces, Piola push-forwards
    /// use the signed surface determinant detₛ J while the quadrature measure stays positive
    /// `|det J|`, so the adjoint identity `⟨Bu, v⟩ = ⟨u, Bᵀv⟩` holds across all map types.
    ///
    /// Collective over the mesh's communicator; every rank must pass consistent `rule`, `values`,
    /// and `op`. Local validation, integration, allocation, and reverse-scatter preparation errors
    /// agree across ranks before the reverse halo exchange, and post-exchange errors agree before
    /// returning, so an error on one rank returns [`GridError::RemoteFailure`] on the other ranks
    /// instead of deadlocking. See [Integrating against the basis].
    ///
    /// # Errors
    ///
    /// - [`GridError::SpaceMismatch`] if `op` is not supported for this space's map type and mesh
    ///   dimensions, if `values.tile()` is invalid, or if a geometric factor's tile width does not
    ///   match `values.tile()`.
    /// - [`GridError::CellNotInRule`] if `rule` omits a cell type present in the mesh.
    /// - [`GridError::BackendMismatch`] if the grid, field chunks or rule's point sets mix
    ///   native CPU and CubeCL. On a different CubeCL server, point sets give
    ///   [`GridError::SpaceMismatch`] and field chunks give [`GridError::Server`] with
    ///   `ServerError::ForeignHandle`.
    /// - [`GridError::LengthMismatch`] if `values.components()` is neither `block_size * op_val_size`
    ///   nor `2 * block_size * op_val_size`, if `rule` has a non-empty weightless point set, or if
    ///   `values` has mismatched block/cell/point counts or invalid chunk metadata.
    /// - [`GridError::RemoteFailure`] if another rank failed during local validation, integration,
    ///   allocation, reverse-scatter preparation or completion, or ghost zeroing (unaffected ranks
    ///   report the lowest failing rank).
    /// - [`GridError::TooLarge`] or device/communication errors.
    ///
    /// # Example
    ///
    /// ```
    /// use tetraloma::prelude::*;
    ///
    /// // `mesh`: a 2×2 triangular unit square on the test device; see "Building a mesh".
    /// # let client = tetraloma_testing::test_client();
    /// # let mesh = tetraloma_testing::square_box(Cell2::Triangle, 2, 1).build::<f32, D2, D2>(&client)?;
    /// let p1 = ElementFamily {
    ///     family: Family::Lagrange,
    ///     degree: 1,
    ///     variant: Variant::Nodal(NodeFamily::Equispaced),
    ///     map: None,
    /// };
    /// let space = FunctionSpace::new(&mesh, p1, Continuity::Continuous, &[])?;
    /// let rule = QuadRule::for_grid(&mesh, 2)?;
    /// let mut ones = FunctionFields::uninit(&mesh, &rule, 1)?;
    /// for chunk in ones.block_mut(0) {
    ///     chunk.data.write_host(&vec![1.0f32; chunk.data.len()])?;
    /// }
    /// let b = space.integrate_basis(&rule, &ones, Op::Value)?.to_host()?;
    /// // Because P1 Lagrange basis functions form a partition of unity, Σ_i b_i = |Ω| = 1.
    /// let sum: f64 = b.iter().map(|&v| f64::from(v)).sum();
    /// assert!((sum - 1.0).abs() < 1e-5);
    /// # Ok::<(), GridError>(())
    /// ```
    ///
    /// [Integrating against the basis]: https://tetracl.github.io/tetraloma/fem/evaluation.html#integrating-against-the-basis
    pub fn integrate_basis(
        &self,
        rule: &QuadRule<G::F, G::TD>,
        values: &crate::FunctionFields<G::F>,
        op: crate::Op,
    ) -> Result<DeviceBuffer<G::F>> {
        crate::integrate::integrate_basis(self, rule, values, op)
    }

    pub(crate) fn is_geometry(&self) -> bool {
        self.is_geometry
    }

    #[allow(dead_code)] // used by DofTransform (M15.T1b+)
    pub(crate) fn dense_transform_cache(
        &self,
        b: usize,
    ) -> &OnceCell<crate::dof_transform::DenseTransformCache<G::F>> {
        &self.dense_transform_caches[b]
    }

    pub(crate) fn element_coeffs_cache(&self, b: usize) -> &OnceCell<DeviceBuffer<G::F>> {
        &self.element_coeffs_caches[b]
    }

    #[cfg(test)]
    pub(crate) fn with_test_index_map(mut self, index_map: IndexMap) -> Self {
        self.index_map = index_map;
        self
    }
}

#[cfg(test)]
mod continuous_tests;
#[cfg(test)]
mod geometry_tests;

#[cfg(test)]
mod tests {
    use tetraloma_testing::test_client;
    use tetraloma_topology::GridError;

    use super::{build_dg_dofs, check_total_dofmap_entries};

    /// M14 gate G4: discontinuous dofmap entry count `num_cells * dim > u32::MAX` and total rank
    /// dofmap entries `Σ num_cells * dim >= u32::MAX` return `TooLarge` before allocation.
    #[test]
    fn build_dg_dofs_rejects_entries_above_u32_max() {
        if usize::BITS <= u32::BITS {
            return;
        }
        assert!(check_total_dofmap_entries([(u32::MAX as usize - 1, 1)]).is_ok());
        assert!(matches!(
            check_total_dofmap_entries([(1_usize << 31, 1), (1_usize << 31, 1)]),
            Err(GridError::TooLarge)
        ));
        assert!(matches!(
            check_total_dofmap_entries([(u32::MAX as usize, 1)]),
            Err(GridError::TooLarge)
        ));
        let client = test_client();
        assert!(matches!(
            build_dg_dofs(&client, (u32::MAX as usize) + 1, 0, 1, 0, 0),
            Err(GridError::TooLarge)
        ));
        assert!(matches!(
            build_dg_dofs(&client, (1_usize << 31) + 1, 0, 2, 0, 0),
            Err(GridError::TooLarge)
        ));
    }
}
