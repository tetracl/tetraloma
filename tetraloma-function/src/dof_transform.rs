// Design: section 26 (DOF transformations), section 29 (Pipeline, DofTransform); ADR-0071,
// ADR-0077, ADR-0085, ADR-0087.
//! Separate dense DOF-transformation pass (`DofTransform`) for continuous tetrahedral `N1curl`
//! and `RaviartThomas` elements at `p >= 2`, generic over the CubeCL vector size `N: Size`.

use std::cell::OnceCell;
use tetraloma_device::DeviceError::UnsupportedBackend;

use cubecl::prelude::*;
use tetraloma_device::Client;
use tetraloma_device::{
    DeviceBuffer, KernelKind, LaunchPlan, Real, VECTOR_PAD, debug_assert_bindings,
};
use tetraloma_dims::CellType;
use tetraloma_element::{BaseTransformation, Element, Generator};
use tetraloma_geometry::{DeviceGrid, QuadChunk, policy::Strategy, shared_mem};
use tetraloma_refcell::{num_sub_entities, sub_entity_types};
use tetraloma_topology::{GridError, Result};

use crate::FunctionSpace;
use crate::kernels::FunctionEVector;
use crate::native;
use crate::policy::{DIRECT_MAX_DEGREE, FunctionStrategyFamily, choose, record_launch};
use crate::util::{check_parts, fit_u32};

pub(crate) const TET_NUM_EDGES: u32 = 6;
pub(crate) const TET_NUM_FACES: usize = 4;
const FACE_ORIENTS: usize = 8;
const TRI_MAX_ROT: u32 = 3;

/// Direction of a dense DOF transformation on a cell's E-vector.
#[allow(dead_code)] // called by evaluation (T2), integrate_basis (T4) and evaluate_at (T5)
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum TransformDirection {
    /// Forward map `M_c = M_R^rot M_S^refl` (`u_local = M_c u_global`).
    Forward,
    /// Transpose map `M_cᵀ` (adjoint pass used by `integrate_basis`).
    Transpose,
}

/// Cached per-block device buffers for dense tetrahedral triangular-face DOF transformations.
///
/// Uploaded lazily on first use per [`FunctionSpace`] block (section 22 upload list). Both
/// `face_slots` and the `matrices` buffers append `k_face + 1` trailing zeroed sentinel entries
/// for Mesa lavapipe C27 predicated loop-exit safety.
#[allow(dead_code)] // populated lazily on first dense transform of a FunctionSpace block
pub(crate) struct DenseTransformCache<F: Real> {
    k_face: usize,
    face_slots: DeviceBuffer<u32>,
    forward: OnceCell<DeviceBuffer<F>>,
    transpose: OnceCell<DeviceBuffer<F>>,
}

fn left_mul_bt(bt: &BaseTransformation, m: &[f64], k: usize) -> Result<Vec<f64>> {
    let mut out = vec![0.0; k * k];
    match bt {
        BaseTransformation::SignedPermutation { perm, negate } => {
            if perm.len() != k || negate.len() != k {
                return Err(GridError::SpaceMismatch(
                    "face base transformation size mismatch",
                ));
            }
            for i in 0..k {
                let src = perm[i] as usize;
                if src >= k {
                    return Err(GridError::SpaceMismatch(
                        "face base transformation permutation index out of range",
                    ));
                }
                let s = if negate[i] { -1.0 } else { 1.0 };
                for j in 0..k {
                    out[i * k + j] = s * m[src * k + j];
                }
            }
        }
        BaseTransformation::Dense { n, matrix } => {
            if *n != k || matrix.len() != k * k {
                return Err(GridError::SpaceMismatch(
                    "dense face base transformation size mismatch",
                ));
            }
            for i in 0..k {
                for j in 0..k {
                    out[i * k + j] = (0..k).map(|l| matrix[i * k + l] * m[l * k + j]).sum();
                }
            }
        }
    }
    Ok(out)
}

fn upload_face_matrices<F: Real>(
    client: &Client,
    el: &Element,
    k_face: usize,
    dir: TransformDirection,
) -> Result<DeviceBuffer<F>> {
    let bt_s = el.base_transformation(CellType::Triangle, Generator::Reflection);
    let bt_r = el.base_transformation(CellType::Triangle, Generator::Rotation);
    let k2 = k_face.checked_mul(k_face).ok_or(GridError::TooLarge)?;
    let table_len = FACE_ORIENTS.checked_mul(k2).ok_or(GridError::TooLarge)?;
    let total = table_len
        .checked_add(k_face + 1)
        .ok_or(GridError::TooLarge)?;
    fit_u32(total)?;

    let mut flat = Vec::with_capacity(total);
    for field in 0..FACE_ORIENTS as u32 {
        let (rot, refl) = (field & 3, (field >> 2) & 1 != 0);
        let mut m: Vec<f64> = (0..k2)
            .map(|idx| {
                if idx / k_face == idx % k_face {
                    1.0
                } else {
                    0.0
                }
            })
            .collect();
        // Unused triangle orientation slots 3 and 7 keep identity.
        if rot < TRI_MAX_ROT {
            if refl && let Some(bs) = bt_s {
                m = left_mul_bt(bs, &m, k_face)?;
            }
            if let Some(br) = bt_r {
                for _ in 0..rot {
                    m = left_mul_bt(br, &m, k_face)?;
                }
            }
        }
        match dir {
            TransformDirection::Forward => flat.extend(m.into_iter().map(F::narrow)),
            TransformDirection::Transpose => {
                for i in 0..k_face {
                    for j in 0..k_face {
                        flat.push(F::narrow(m[j * k_face + i]));
                    }
                }
            }
        }
    }
    flat.resize(total, F::narrow(0.0)); // C27 trailing sentinels
    Ok(DeviceBuffer::from_host(client, &flat)?)
}

#[allow(dead_code)]
impl<F: Real> DenseTransformCache<F> {
    pub(crate) fn new(client: &Client, el: &Element) -> Result<Self> {
        let cell = el.key().cell;
        if cell != CellType::Tetrahedron
            || num_sub_entities(cell, 1) != TET_NUM_EDGES as usize
            || sub_entity_types(cell, 2) != [CellType::Triangle; TET_NUM_FACES]
        {
            return Err(GridError::SpaceMismatch(
                "dense DOF transformations require tetrahedral triangular faces",
            ));
        }
        let bt_s = el.base_transformation(CellType::Triangle, Generator::Reflection);
        let bt_r = el.base_transformation(CellType::Triangle, Generator::Rotation);
        if !matches!(bt_s, Some(BaseTransformation::Dense { .. }))
            && !matches!(bt_r, Some(BaseTransformation::Dense { .. }))
        {
            return Err(GridError::SpaceMismatch(
                "element has no dense triangular-face base transformation",
            ));
        }

        let dim = el.dim();
        let k_face = el.entity_dofs(2, 0).len();
        if k_face == 0 {
            return Err(GridError::SpaceMismatch(
                "dense element has zero DOFs per triangular face",
            ));
        }
        let total_slots = TET_NUM_FACES
            .checked_mul(k_face)
            .and_then(|n| n.checked_add(k_face + 1))
            .ok_or(GridError::TooLarge)?;
        fit_u32(total_slots)?;

        let mut seen = vec![false; dim];
        let mut slots = Vec::with_capacity(total_slots);
        for face in 0..TET_NUM_FACES {
            let f_slots = el.entity_dofs(2, face);
            if f_slots.len() != k_face {
                return Err(GridError::SpaceMismatch(
                    "tetrahedral faces disagree on DOF count",
                ));
            }
            for &s in f_slots {
                if s >= dim || seen[s] {
                    return Err(GridError::SpaceMismatch(
                        "face DOF slot out of range or duplicated",
                    ));
                }
                seen[s] = true;
                slots.push(fit_u32(s)?);
            }
        }
        slots.resize(total_slots, 0u32); // C27 trailing sentinels (slot 0 < dim)
        let face_slots = DeviceBuffer::from_host(client, &slots)?;
        Ok(Self {
            k_face,
            face_slots,
            forward: OnceCell::new(),
            transpose: OnceCell::new(),
        })
    }

    fn matrices(
        &self,
        client: &Client,
        el: &Element,
        dir: TransformDirection,
    ) -> Result<&DeviceBuffer<F>> {
        let cell = match dir {
            TransformDirection::Forward => &self.forward,
            TransformDirection::Transpose => &self.transpose,
        };
        if let Some(buf) = cell.get() {
            return Ok(buf);
        }
        let fresh = upload_face_matrices::<F>(client, el, self.k_face, dir)?;
        Ok(cell.get_or_init(|| fresh))
    }
}

/// Local face-DOF buffer capacity for `loops`/`shared`: power of two strictly above `k_face`
/// (`>= 4`) so few compiled kernels serve every degree and C27 exit passes stay in bounds.
fn loops_x_capacity(k_face: usize) -> Result<usize> {
    k_face
        .checked_add(1)
        .and_then(usize::checked_next_power_of_two)
        .map(|c| c.max(4))
        .ok_or(GridError::TooLarge)
}

/// Loads one `Vector<F, N>` of matrix entries at per-lane base `mat_base + off`, clamped to
/// `last_mat`. Initialised from lane 0 (no literal `0.0`, avoiding C16 fold divergence).
#[cube]
fn load_mat<F: Float, N: Size>(
    matrices: &[F],
    mat_base: Vector<u32, N>,
    off: u32,
    last_mat: u32,
) -> Vector<F, N> {
    let lanes = N::value();
    let idx0 = min(mat_base.extract(0usize) + off, last_mat) as usize;
    let mut v = Vector::<F, N>::broadcast(matrices[idx0]);
    #[unroll]
    for lane in 1..lanes {
        let idx = min(mat_base.extract(lane) + off, last_mat) as usize;
        v.insert(lane, matrices[idx]);
    }
    v
}

#[cube]
fn load_perm_vec<N: Size>(
    perm_info: &[u32],
    first_cell: u32,
    last_cell: u32,
    v_safe: u32,
) -> Vector<u32, N> {
    let lanes = N::value();
    let base = first_cell + v_safe * lanes as u32;
    let mut v = Vector::<u32, N>::broadcast(perm_info[min(base, last_cell) as usize]);
    #[unroll]
    for lane in 1..lanes {
        v.insert(lane, perm_info[min(base + lane as u32, last_cell) as usize]);
    }
    v
}

#[cube]
fn face_mat_base<N: Size>(perm_vec: Vector<u32, N>, shift: u32, k2: u32) -> Vector<u32, N> {
    let lanes = N::value();
    let mut v = Vector::<u32, N>::broadcast(((perm_vec.extract(0usize) >> shift) & 7u32) * k2);
    #[unroll]
    for lane in 1..lanes {
        v.insert(lane, ((perm_vec.extract(lane) >> shift) & 7u32) * k2);
    }
    v
}

/// Shared body for `loops` (global `matrices`) and `shared` (shared-memory `matrices`).
/// Four buffers; C16-safe (initialises dot products from `j = 0`, zero via `F::from_int(0)`) and
/// C27-safe (uniform lookup-table loops with clamped read-only lanes; mutable `e_chunk` loads and
/// stores guarded by `active` so inactive lanes never race with lane `0`).
#[cube]
#[allow(clippy::too_many_arguments)]
fn dof_transform_loops_body<F: Float, N: Size>(
    e_chunk: &mut [Vector<F, N>],
    perm_info: &[u32],
    matrices: &[F],
    face_slots: &[u32],
    first_cell: u32,
    last_cell: u32,
    width: u32,
    k_face: u32,
    last_mat: u32,
    stride_vectors: u32,
    num_vectors: u32,
    items_per_unit: u32,
    #[comptime] x_cap: usize,
) {
    let (k_u, k2, width_u, last_w, s_vec) = (
        k_face as usize,
        k_face * k_face,
        width as usize,
        width - 1u32,
        stride_vectors as usize,
    );
    let zero_vec = Vector::<F, N>::broadcast(F::from_int(0));
    let mut x = Array::<Vector<F, N>>::new(x_cap);
    let first = ABSOLUTE_POS * items_per_unit as usize;
    for it in 0..items_per_unit as usize {
        let v = first + it;
        let active = v < num_vectors as usize;
        let v_safe_u32 = select(active, v as u32, 0u32);
        let v_safe = v_safe_u32 as usize;
        let perm_vec = load_perm_vec::<N>(perm_info, first_cell, last_cell, v_safe_u32);
        for face in 0..TET_NUM_FACES {
            let mat_base = face_mat_base::<N>(perm_vec, TET_NUM_EDGES + 3u32 * face as u32, k2);
            let slot_base = face * k_u;
            for w in 0..width_u {
                let w_safe = min(w as u32, last_w) as usize;
                for j in 0..k_u {
                    let slot = face_slots[slot_base + j] as usize;
                    if active {
                        x[j] = e_chunk[(slot * width_u + w_safe) * s_vec + v_safe];
                    } else {
                        x[j] = zero_vec;
                    }
                }
                for i in 0..k_u {
                    let row_off = (i as u32) * k_face;
                    let mut acc = load_mat::<F, N>(matrices, mat_base, row_off, last_mat) * x[0];
                    for j in 1..k_u {
                        let mj = load_mat::<F, N>(matrices, mat_base, row_off + j as u32, last_mat);
                        acc += mj * x[j];
                    }
                    let slot_i = face_slots[slot_base + i] as usize;
                    if active {
                        e_chunk[(slot_i * width_u + w_safe) * s_vec + v_safe] = acc;
                    }
                }
            }
        }
    }
}

/// `loops` strategy for `DofTransform`. Four buffers.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn dof_transform_loops_kernel<F: Float, N: Size>(
    e_chunk: &mut [Vector<F, N>],
    perm_info: &[u32],
    matrices: &[F],
    face_slots: &[u32],
    first_cell: u32,
    last_cell: u32,
    width: u32,
    k_face: u32,
    last_mat: u32,
    stride_vectors: u32,
    num_vectors: u32,
    items_per_unit: u32,
    #[comptime] x_cap: usize,
) {
    dof_transform_loops_body::<F, N>(
        e_chunk,
        perm_info,
        matrices,
        face_slots,
        first_cell,
        last_cell,
        width,
        k_face,
        last_mat,
        stride_vectors,
        num_vectors,
        items_per_unit,
        x_cap,
    );
}

/// `shared` strategy for `DofTransform`: stages the `8 * k_face²` face matrix table once per cube
/// via [`shared_mem::stage`], then runs [`dof_transform_loops_body`]. Four buffers.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn dof_transform_shared_kernel<F: Float, N: Size>(
    e_chunk: &mut [Vector<F, N>],
    perm_info: &[u32],
    matrices: &[F],
    face_slots: &[u32],
    first_cell: u32,
    last_cell: u32,
    width: u32,
    k_face: u32,
    table_len: u32,
    last_mat: u32,
    stride_vectors: u32,
    num_vectors: u32,
    items_per_unit: u32,
    #[comptime] x_cap: usize,
    #[comptime] shared_cap: usize,
) {
    let staged = shared_mem::stage::<F>(matrices, table_len, shared_cap);
    dof_transform_loops_body::<F, N>(
        e_chunk,
        perm_info,
        &staged,
        face_slots,
        first_cell,
        last_cell,
        width,
        k_face,
        last_mat,
        stride_vectors,
        num_vectors,
        items_per_unit,
        x_cap,
    );
}

/// `direct` strategy for `DofTransform` (`p <= 4`, `k_face <= 12`): unrolls the `k_face × k_face`
/// face matvec while keeping the 4-face loop uniform to bound `SimpleCSEPass` compile time (C20).
/// Four buffers; C16-safe (`F::from_int(0)`) and C27-safe (uniform lookup-table loads; mutable
/// `e_chunk` loads and stores guarded by `active` so inactive lanes never race with lane `0`).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn dof_transform_direct_kernel<F: Float, N: Size>(
    e_chunk: &mut [Vector<F, N>],
    perm_info: &[u32],
    matrices: &[F],
    face_slots: &[u32],
    first_cell: u32,
    last_cell: u32,
    width: u32,
    last_mat: u32,
    stride_vectors: u32,
    num_vectors: u32,
    items_per_unit: u32,
    #[comptime] k_face: usize,
) {
    let k2 = comptime!((k_face * k_face) as u32);
    let (width_u, last_w, s_vec) = (width as usize, width - 1u32, stride_vectors as usize);
    let zero_vec = Vector::<F, N>::broadcast(F::from_int(0));
    let mut x = Array::<Vector<F, N>>::new(k_face);
    let first = ABSOLUTE_POS * items_per_unit as usize;
    for it in 0..items_per_unit as usize {
        let v = first + it;
        let active = v < num_vectors as usize;
        let v_safe_u32 = select(active, v as u32, 0u32);
        let v_safe = v_safe_u32 as usize;
        let perm_vec = load_perm_vec::<N>(perm_info, first_cell, last_cell, v_safe_u32);
        for face in 0..TET_NUM_FACES {
            let mat_base = face_mat_base::<N>(perm_vec, TET_NUM_EDGES + 3u32 * face as u32, k2);
            let slot_base = face * k_face;
            for w in 0..width_u {
                let w_safe = min(w as u32, last_w) as usize;
                #[unroll]
                for j in 0..k_face {
                    let slot = face_slots[slot_base + j] as usize;
                    if active {
                        x[j] = e_chunk[(slot * width_u + w_safe) * s_vec + v_safe];
                    } else {
                        x[j] = zero_vec;
                    }
                }
                #[unroll]
                for i in 0..k_face {
                    let row_off = comptime!((i * k_face) as u32);
                    let mut acc = load_mat::<F, N>(matrices, mat_base, row_off, last_mat) * x[0];
                    #[unroll]
                    for j in 1..k_face {
                        let off = comptime!((i * k_face + j) as u32);
                        acc += load_mat::<F, N>(matrices, mat_base, off, last_mat) * x[j];
                    }
                    let slot_i = face_slots[slot_base + i] as usize;
                    if active {
                        e_chunk[(slot_i * width_u + w_safe) * s_vec + v_safe] = acc;
                    }
                }
            }
        }
    }
}

fn validate_chunks<F: Real>(
    client: &Client,
    chunks: &[QuadChunk<F>],
    num_block_cells: usize,
    dim: usize,
    width: usize,
) -> Result<bool> {
    let per_cell = dim.checked_mul(width).ok_or(GridError::TooLarge)?;
    let mut has_cells = false;
    for ch in chunks {
        let end_cell = ch
            .first_cell
            .checked_add(ch.num_cells)
            .ok_or(GridError::TooLarge)?;
        if end_cell > num_block_cells {
            return Err(GridError::SpaceMismatch(
                "E-vector chunk cell range exceeds cell block size",
            ));
        }
        fit_u32(end_cell)?;
        let padded = ch
            .num_cells
            .checked_next_multiple_of(VECTOR_PAD)
            .ok_or(GridError::TooLarge)?;
        let want_len = padded.checked_mul(per_cell).ok_or(GridError::TooLarge)?;
        if ch.data.len() != want_len {
            return Err(GridError::SpaceMismatch(
                "E-vector chunk buffer length does not match cell count and width",
            ));
        }
        fit_u32(want_len)?;
        client.check_buffer(&ch.data)?;
        has_cells |= ch.num_cells > 0;
    }
    Ok(has_cells)
}

pub(crate) fn validate_perm_info<'a>(
    client: &Client,
    perm_info: Option<&'a DeviceBuffer<u32>>,
    num_block_cells: usize,
) -> Result<&'a DeviceBuffer<u32>> {
    let perm_info = perm_info.ok_or(GridError::SpaceMismatch(
        "missing permutation_info for dense DOF transformation",
    ))?;
    if perm_info.len() < num_block_cells {
        return Err(GridError::SpaceMismatch(
            "permutation_info length smaller than cell block size",
        ));
    }
    client.check_buffer(perm_info)?;
    Ok(perm_info)
}

fn validate_dof_transform_inputs<F: Real>(
    client: &Client,
    el: &Element,
    perm_info: &DeviceBuffer<u32>,
    chunks: &[QuadChunk<F>],
    num_block_cells: usize,
    width: usize,
) -> Result<bool> {
    if width == 0 {
        return Err(GridError::SpaceMismatch("E-vector width must be positive"));
    }
    validate_perm_info(client, Some(perm_info), num_block_cells)?;
    validate_chunks(client, chunks, num_block_cells, el.dim(), width)
}

/// Applies the dense DOF transformation (`M_c` or `M_cᵀ`) in-place to every block of `e_vec`
/// whose `DofMap::dense_transforms` is `true`, reusing per-block `permutation_info` buffers
/// already captured by the caller.
pub(crate) fn apply_dof_transform_with_perms<G: DeviceGrid>(
    space: &FunctionSpace<'_, G>,
    e_vec: &mut FunctionEVector<G::F>,
    perm_infos: &[Option<&DeviceBuffer<u32>>],
    parts: usize,
    direction: TransformDirection,
) -> Result<()> {
    check_parts(parts)?;
    let cell_blocks = space.grid().cell_blocks();
    if e_vec.blocks.len() != cell_blocks.len() || perm_infos.len() != cell_blocks.len() {
        return Err(GridError::SpaceMismatch(
            "E-vector block count does not match function space",
        ));
    }
    let width = space
        .block_size()
        .checked_mul(parts)
        .ok_or(GridError::TooLarge)?;
    let client = space.grid().client();
    let mut prepared = Vec::with_capacity(cell_blocks.len());
    for (b, chunks) in e_vec.blocks.iter().enumerate() {
        let dm = space.dofmap(b);
        if !dm.dense_transforms {
            prepared.push(None);
            continue;
        }
        let num_block_cells = cell_blocks[b].index_map.num_local();
        let perm_info = validate_perm_info(client, perm_infos[b], num_block_cells)?;
        let has_cells = validate_dof_transform_inputs(
            client,
            &dm.element,
            perm_info,
            chunks,
            num_block_cells,
            width,
        )?;
        prepared.push(has_cells.then_some((perm_info, num_block_cells)));
    }
    for (b, (chunks, prep)) in e_vec.blocks.iter_mut().zip(prepared).enumerate() {
        let Some((perm_info, num_block_cells)) = prep else {
            continue;
        };
        let dm = space.dofmap(b);
        dispatch_dof_transform_chunks(
            client,
            &dm.element,
            space.dense_transform_cache(b),
            perm_info,
            chunks,
            num_block_cells,
            width,
            direction,
        )?;
    }
    Ok(())
}

/// Applies the dense DOF transformation (`M_c` or `M_cᵀ`) in-place to every block of `e_vec`
/// whose `DofMap::dense_transforms` is `true`.
#[allow(dead_code)] // called by benchmark hooks and tests
pub(crate) fn apply_dof_transform<G: DeviceGrid>(
    space: &FunctionSpace<'_, G>,
    e_vec: &mut FunctionEVector<G::F>,
    parts: usize,
    direction: TransformDirection,
) -> Result<()> {
    let cell_blocks = space.grid().cell_blocks();
    if e_vec.blocks.len() != cell_blocks.len() {
        return Err(GridError::SpaceMismatch(
            "E-vector block count does not match function space",
        ));
    }
    let perm_infos: Vec<Option<&DeviceBuffer<u32>>> = (0..cell_blocks.len())
        .map(|b| {
            if space.dofmap(b).dense_transforms {
                space.grid().permutation_info(b)
            } else {
                None
            }
        })
        .collect();
    apply_dof_transform_with_perms(space, e_vec, &perm_infos, parts, direction)
}

/// Applies the dense DOF transformation (`M_c` or `M_cᵀ`) in-place to the E-vector chunks of
/// cell block `b`, reusing a `permutation_info` buffer already captured by the caller.
pub(crate) fn apply_block_dof_transform_with_perm<G: DeviceGrid>(
    space: &FunctionSpace<'_, G>,
    b: usize,
    perm_info: Option<&DeviceBuffer<u32>>,
    chunks: &mut [QuadChunk<G::F>],
    width: usize,
    direction: TransformDirection,
) -> Result<()> {
    let cell_blocks = space.grid().cell_blocks();
    if b >= cell_blocks.len() {
        return Err(GridError::SpaceMismatch("cell block index out of range"));
    }
    if width == 0 {
        return Err(GridError::SpaceMismatch("E-vector width must be positive"));
    }
    let dm = space.dofmap(b);
    if !dm.dense_transforms {
        return Ok(());
    }
    let num_block_cells = cell_blocks[b].index_map.num_local();
    let perm_info = validate_perm_info(space.grid().client(), perm_info, num_block_cells)?;
    apply_dof_transform_chunks(
        space.grid().client(),
        &dm.element,
        space.dense_transform_cache(b),
        perm_info,
        chunks,
        num_block_cells,
        width,
        direction,
    )
}

/// Applies the dense DOF transformation (`M_c` or `M_cᵀ`) in-place to the E-vector chunks of
/// cell block `b` (no-op when `!space.dofmap(b).dense_transforms`).
#[allow(dead_code)] // called by tests
pub(crate) fn apply_block_dof_transform<G: DeviceGrid>(
    space: &FunctionSpace<'_, G>,
    b: usize,
    chunks: &mut [QuadChunk<G::F>],
    width: usize,
    direction: TransformDirection,
) -> Result<()> {
    let cell_blocks = space.grid().cell_blocks();
    if b >= cell_blocks.len() {
        return Err(GridError::SpaceMismatch("cell block index out of range"));
    }
    if width == 0 {
        return Err(GridError::SpaceMismatch("E-vector width must be positive"));
    }
    let dm = space.dofmap(b);
    if !dm.dense_transforms {
        return Ok(());
    }
    let perm_info = space.grid().permutation_info(b);
    apply_block_dof_transform_with_perm(space, b, perm_info, chunks, width, direction)
}

#[allow(clippy::too_many_arguments)]
fn apply_dof_transform_chunks<F: Real>(
    client: &Client,
    el: &Element,
    cache_cell: &OnceCell<DenseTransformCache<F>>,
    perm_info: &DeviceBuffer<u32>,
    chunks: &mut [QuadChunk<F>],
    num_block_cells: usize,
    width: usize,
    direction: TransformDirection,
) -> Result<()> {
    if !validate_dof_transform_inputs(client, el, perm_info, chunks, num_block_cells, width)? {
        return Ok(());
    }
    dispatch_dof_transform_chunks(
        client,
        el,
        cache_cell,
        perm_info,
        chunks,
        num_block_cells,
        width,
        direction,
    )
}

#[allow(clippy::too_many_arguments)]
fn dispatch_dof_transform_chunks<F: Real>(
    client: &Client,
    el: &Element,
    cache_cell: &OnceCell<DenseTransformCache<F>>,
    perm_info: &DeviceBuffer<u32>,
    chunks: &mut [QuadChunk<F>],
    _num_block_cells: usize,
    width: usize,
    direction: TransformDirection,
) -> Result<()> {
    let cache = match cache_cell.get() {
        Some(c) => c,
        None => {
            let fresh = DenseTransformCache::new(client, el)?;
            cache_cell.get_or_init(|| fresh)
        }
    };
    let width_u32 = fit_u32(width)?;
    let k_face = cache.k_face;
    let k_face_u32 = fit_u32(k_face)?;
    let table_len = FACE_ORIENTS
        .checked_mul(k_face)
        .and_then(|v| v.checked_mul(k_face))
        .ok_or(GridError::TooLarge)?;
    let table_len_u32 = fit_u32(table_len)?;
    let last_mat = fit_u32(table_len - 1)?;
    let matrices = cache.matrices(client, el, direction)?;

    let strategy = choose(
        client,
        FunctionStrategyFamily::DofTransform,
        el.key().cell,
        el.key().degree,
        size_of::<F>(),
        || Ok(Some(table_len)),
    )?;
    let live = k_face.saturating_add(4);
    let x_cap = loops_x_capacity(k_face)?;

    for ch in chunks.iter_mut() {
        if ch.num_cells == 0 {
            continue;
        }
        let padded = ch
            .num_cells
            .checked_next_multiple_of(VECTOR_PAD)
            .ok_or(GridError::TooLarge)?;
        let first_cell = fit_u32(ch.first_cell)?;
        let last_cell = fit_u32(ch.first_cell + ch.num_cells - 1)?;
        if client.is_native_cpu() {
            let faces = native::evector::FaceTransforms {
                perm_info,
                matrices,
                slots: &cache.face_slots,
                k_face,
            };
            native::evector::transform(client, &faces, ch, width, live)?;
            record_launch(FunctionStrategyFamily::DofTransform, strategy);
            continue;
        }
        let (plan, shared_cap) = match strategy {
            Strategy::Shared => shared_mem::plan(
                client,
                KernelKind::DofTransform,
                padded,
                size_of::<F>(),
                VECTOR_PAD,
                live,
                table_len,
            )?,
            _ => (
                LaunchPlan::elementwise(
                    client,
                    KernelKind::DofTransform,
                    padded,
                    size_of::<F>(),
                    VECTOR_PAD,
                    live,
                )?,
                0,
            ),
        };
        let n = plan.vector_size;
        let stride_vectors = fit_u32(padded / n)?;
        if plan.num_vectors != stride_vectors {
            return Err(GridError::TooLarge);
        }
        debug_assert_bindings(client, 4);

        match strategy {
            Strategy::Direct => {
                debug_assert!(el.key().degree <= DIRECT_MAX_DEGREE);
                // SAFETY: `ch.data` holds `padded * dim * width` elements with `n | VECTOR_PAD |
                // padded` and `num_vectors = stride_vectors >= 1`; `perm_info` has at least
                // `num_block_cells > last_cell` u32s; `matrices` holds `table_len + k_face + 1`
                // entries clamped to `last_mat = table_len - 1`; `face_slots` holds
                // `4 * k_face + k_face + 1` entries `< dim` with trailing `0` sentinels; both
                // loads and stores on mutable `e_chunk` are guarded by `active` so inactive lanes
                // never alias lane `0`.
                unsafe {
                    dof_transform_direct_kernel::launch_unchecked::<F>(
                        client.as_cubecl().ok_or(UnsupportedBackend("CubeCL"))?,
                        plan.cube_count,
                        plan.cube_dim,
                        n,
                        ch.data.as_cubecl()?.vector_arg(n),
                        perm_info.as_cubecl()?.arg(),
                        matrices.as_cubecl()?.arg(),
                        cache.face_slots.as_cubecl()?.arg(),
                        first_cell,
                        last_cell,
                        width_u32,
                        last_mat,
                        stride_vectors,
                        plan.num_vectors,
                        plan.items_per_unit,
                        k_face,
                    );
                    tetraloma_device::native_exec::record_cubecl_launch();
                }
            }
            Strategy::Shared => {
                // SAFETY: as above; `shared_cap >= table_len` fits shared memory per
                // `shared_mem::plan`, `shared_mem::stage` copies `matrices[..table_len]` in
                // uniform control flow behind `sync_cube`, and `x_cap > k_face`.
                unsafe {
                    dof_transform_shared_kernel::launch_unchecked::<F>(
                        client.as_cubecl().ok_or(UnsupportedBackend("CubeCL"))?,
                        plan.cube_count,
                        plan.cube_dim,
                        n,
                        ch.data.as_cubecl()?.vector_arg(n),
                        perm_info.as_cubecl()?.arg(),
                        matrices.as_cubecl()?.arg(),
                        cache.face_slots.as_cubecl()?.arg(),
                        first_cell,
                        last_cell,
                        width_u32,
                        k_face_u32,
                        table_len_u32,
                        last_mat,
                        stride_vectors,
                        plan.num_vectors,
                        plan.items_per_unit,
                        x_cap,
                        shared_cap,
                    );
                    tetraloma_device::native_exec::record_cubecl_launch();
                }
            }
            _ => {
                // SAFETY: as above; `x_cap > k_face` keeps all local `x[j]` accesses in bounds.
                unsafe {
                    dof_transform_loops_kernel::launch_unchecked::<F>(
                        client.as_cubecl().ok_or(UnsupportedBackend("CubeCL"))?,
                        plan.cube_count,
                        plan.cube_dim,
                        n,
                        ch.data.as_cubecl()?.vector_arg(n),
                        perm_info.as_cubecl()?.arg(),
                        matrices.as_cubecl()?.arg(),
                        cache.face_slots.as_cubecl()?.arg(),
                        first_cell,
                        last_cell,
                        width_u32,
                        k_face_u32,
                        last_mat,
                        stride_vectors,
                        plan.num_vectors,
                        plan.items_per_unit,
                        x_cap,
                    );
                    tetraloma_device::native_exec::record_cubecl_launch();
                }
            }
        }
        record_launch(FunctionStrategyFamily::DofTransform, strategy);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use tetraloma::{Cell3, D3, Mesh, NodeFamily};
    use tetraloma_device::Client;
    use tetraloma_device::{
        DeviceBuffer, KernelKind, Real, VECTOR_PAD, VectorSizeOverride, copy,
        testing::{record_plans, with_kind_vector_size, with_properties},
    };
    use tetraloma_dims::CellType;
    use tetraloma_element::{BaseTransformation, Element, Family, Generator, Variant};
    use tetraloma_geometry::{
        DeviceGrid, QuadChunk, alloc_chunks, chunk_cells,
        policy::{Strategy, StrategyOverride},
    };
    use tetraloma_testing::{
        TOL_F32, TOL_F64, bitwise_device, cube_box, supports, test_client, with_permuted_vertices,
    };
    use tetraloma_topology::GridError;

    use super::{
        DenseTransformCache, TransformDirection, apply_block_dof_transform, apply_dof_transform,
        apply_dof_transform_chunks,
    };
    use crate::kernels::{FunctionEVector, gather_to_evector};
    use crate::policy::{FunctionStrategyFamily, hook, runs_as};
    use crate::{Continuity, ElementFamily, FunctionSpace};

    fn ef(family: Family, degree: u32, variant: Variant) -> ElementFamily {
        ElementFamily {
            family,
            degree,
            variant,
            map: None,
        }
    }

    fn random_vec<F: Real>(len: usize, seed: &mut u64) -> Vec<F> {
        (0..len)
            .map(|_| {
                *seed = seed
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                F::narrow(2.0 * ((*seed >> 11) as f64 / (1u64 << 53) as f64) - 1.0)
            })
            .collect()
    }

    fn vector_sizes(client: &Client, elem_bytes: usize) -> Vec<usize> {
        let widest = client
            .properties()
            .io_optimized_vector_sizes(elem_bytes)
            .next()
            .unwrap_or(1)
            .min(client.properties().hardware.max_vector_size)
            .min(VECTOR_PAD);
        let mut sizes = vec![1];
        sizes.extend([2, 4, 8, 16].into_iter().filter(|&n| n <= widest));
        sizes
    }

    /// Independent host `f64` reference transform (`M_c` or `M_cᵀ`) on flat `[k][w][cell]` chunks.
    fn host_apply_chunks<F: Real>(
        el: &Element,
        perm_info: &[u32],
        chunks: &[(usize, usize, Vec<F>)],
        width: usize,
        dir: TransformDirection,
    ) -> Vec<f64> {
        let slots: Vec<Vec<usize>> = (0..4).map(|f| el.entity_dofs(2, f).to_vec()).collect();
        let k = slots[0].len();
        let (bt_s, bt_r) = (
            el.base_transformation(CellType::Triangle, Generator::Reflection),
            el.base_transformation(CellType::Triangle, Generator::Rotation),
        );
        let lmul = |bt: &BaseTransformation, m: &[f64]| -> Vec<f64> {
            let mut out = vec![0.0; k * k];
            match bt {
                BaseTransformation::SignedPermutation { perm, negate } => {
                    for i in 0..k {
                        let (src, s) = (perm[i] as usize, if negate[i] { -1.0 } else { 1.0 });
                        for j in 0..k {
                            out[i * k + j] = s * m[src * k + j];
                        }
                    }
                }
                BaseTransformation::Dense { matrix, .. } => {
                    for i in 0..k {
                        for j in 0..k {
                            out[i * k + j] = (0..k).map(|l| matrix[i * k + l] * m[l * k + j]).sum();
                        }
                    }
                }
            }
            out
        };
        let mats: Vec<Vec<f64>> = (0..8u32)
            .map(|f| {
                let (rot, refl) = (f & 3, (f >> 2) & 1 != 0);
                let mut m: Vec<f64> = (0..k * k)
                    .map(|idx| if idx / k == idx % k { 1.0 } else { 0.0 })
                    .collect();
                if rot < 3 {
                    if refl && let Some(bs) = bt_s {
                        m = lmul(bs, &m);
                    }
                    if let Some(br) = bt_r {
                        for _ in 0..rot {
                            m = lmul(br, &m);
                        }
                    }
                }
                if dir == TransformDirection::Transpose {
                    (0..k * k).map(|idx| m[(idx % k) * k + (idx / k)]).collect()
                } else {
                    m
                }
            })
            .collect();

        let mut out = Vec::new();
        let mut tmp = vec![0.0; k];
        for (first_cell, num_cells, data) in chunks {
            let padded = num_cells.next_multiple_of(VECTOR_PAD);
            let mut buf: Vec<f64> = data.iter().map(|&v| v.widen()).collect();
            for local_c in 0..padded {
                let word = perm_info[(*first_cell + local_c).min(*first_cell + num_cells - 1)];
                for (face, f_slots) in slots.iter().enumerate() {
                    let mat = &mats[((word >> (6 + 3 * face)) & 7) as usize];
                    for w in 0..width {
                        for (i, &s) in f_slots.iter().enumerate() {
                            tmp[i] = buf[(s * width + w) * padded + local_c];
                        }
                        for (i, &s) in f_slots.iter().enumerate() {
                            buf[(s * width + w) * padded + local_c] =
                                (0..k).map(|j| mat[i * k + j] * tmp[j]).sum();
                        }
                    }
                }
            }
            out.extend(buf);
        }
        out
    }

    fn flatten_chunks<F: Real>(chunks: &[QuadChunk<F>]) -> Vec<F> {
        chunks
            .iter()
            .flat_map(|ch| ch.data.to_host().unwrap())
            .collect()
    }

    fn clone_chunks<F: Real>(client: &Client, src: &[QuadChunk<F>]) -> Vec<QuadChunk<F>> {
        src.iter()
            .map(|ch| {
                let mut dst = DeviceBuffer::<F>::uninit(client, ch.data.len()).unwrap();
                copy(&ch.data, &mut dst).unwrap();
                QuadChunk {
                    first_cell: ch.first_cell,
                    num_cells: ch.num_cells,
                    data: dst,
                }
            })
            .collect()
    }

    fn assert_close_f64<F: Real>(got: &[F], want: &[f64], what: &str) {
        assert_eq!(got.len(), want.len(), "{what}: length mismatch");
        let tol = if size_of::<F>() == 4 {
            TOL_F32
        } else {
            TOL_F64
        };
        let scale = want
            .iter()
            .map(|v| v.abs())
            .fold(0.0_f64, f64::max)
            .max(1.0);
        let mut max_err = 0.0_f64;
        for (i, (g, &w)) in got.iter().zip(want).enumerate() {
            let gv = g.widen();
            assert!(gv.is_finite(), "{what} [{i}]: non-finite value {gv}");
            max_err = max_err.max((gv - w).abs());
        }
        assert!(
            max_err <= tol * scale,
            "{what}: {max_err:.3e} > {:.3e}",
            tol * scale
        );
    }

    fn assert_slices_match<F: Real>(got: &[F], want: &[F], what: &str) {
        assert_eq!(got.len(), want.len(), "{what}: length mismatch");
        if bitwise_device() {
            for (i, (g, w)) in got.iter().zip(want).enumerate() {
                assert_eq!(g.widen().to_bits(), w.widen().to_bits(), "{what} [{i}]");
            }
        } else {
            let want_f64: Vec<f64> = want.iter().map(|&v| v.widen()).collect();
            assert_close_f64(got, &want_f64, what);
        }
    }

    fn build_tet_mesh<F: Real>(
        client: &Client,
        n: usize,
        seed: u64,
        limit: Option<usize>,
    ) -> Mesh<F, D3, D3> {
        let mut host = with_permuted_vertices(&cube_box(Cell3::Tetrahedron, n, 1), seed);
        if let Some(k) = limit {
            host = host.first_cells(k);
        }
        let mut mesh: Mesh<F, D3, D3> = host.build(client).unwrap();
        mesh.create_entities(1).unwrap();
        mesh.create_entities(2).unwrap();
        mesh
    }

    fn assert_all_six_face_orients(perm_host: &[u32], what: &str) {
        let mut seen = [false; 8];
        for &w in perm_host {
            for face in 0..4 {
                seen[((w >> (6 + 3 * face)) & 7) as usize] = true;
            }
        }
        for valid in [0usize, 1, 2, 4, 5, 6] {
            assert!(seen[valid], "{what}: missing face orientation {valid}");
        }
        assert!(!seen[3] && !seen[7], "{what}: invalid triangle orientation");
    }

    fn run_reference_and_adjoint<F: Real>(client: &Client) {
        let mesh = build_tet_mesh::<F>(client, 2, 0x15b0, None);
        let mesh_p8 = build_tet_mesh::<F>(client, 2, 0x15b0, Some(16));
        let perm_all = mesh.permutation_info(0).unwrap().to_host().unwrap();
        let perm_p8 = mesh_p8.permutation_info(0).unwrap().to_host().unwrap();
        assert_all_six_face_orients(&perm_all, "mesh");
        assert_all_six_face_orients(&perm_p8, "mesh_p8");

        let mut seed = 0xd0f7_0001u64;
        for family in [Family::N1curl, Family::RaviartThomas] {
            for &degree in &[2u32, 3, 4, 5, 6, 8] {
                let (m, perm_m) = if degree == 8 {
                    (&mesh_p8, &perm_p8)
                } else {
                    (&mesh, &perm_all)
                };
                let block_shapes: &[&[usize]] = if degree == 2 { &[&[], &[2]] } else { &[&[]] };
                let parts_list: &[usize] = if degree <= 3 { &[1, 2] } else { &[1] };
                for &bs in block_shapes {
                    let sp = FunctionSpace::new(
                        m,
                        ef(family, degree, Variant::Legendre),
                        Continuity::Continuous,
                        bs,
                    )
                    .unwrap();
                    assert!(sp.dofmap(0).dense_transforms);
                    let el = &sp.dofmap(0).element;
                    let (dim, k_face) = (el.dim(), el.entity_dofs(2, 0).len());
                    let mut is_face = vec![false; dim];
                    for f in 0..4 {
                        for &s in el.entity_dofs(2, f) {
                            is_face[s] = true;
                        }
                    }

                    for &parts in parts_list {
                        let width = sp.block_size() * parts;
                        let u = DeviceBuffer::from_host(
                            client,
                            &random_vec::<F>(sp.index_map().num_local() * width, &mut seed),
                        )
                        .unwrap();
                        let base_ev = gather_to_evector(&sp, &u, parts).unwrap();
                        let base_host: Vec<_> = base_ev.blocks[0]
                            .iter()
                            .map(|ch| (ch.first_cell, ch.num_cells, ch.data.to_host().unwrap()))
                            .collect();
                        let want_fwd = host_apply_chunks(
                            el,
                            perm_m,
                            &base_host,
                            width,
                            TransformDirection::Forward,
                        );
                        let want_tr = host_apply_chunks(
                            el,
                            perm_m,
                            &base_host,
                            width,
                            TransformDirection::Transpose,
                        );

                        // Run `Loops` first so both `Direct` and `Shared` are compared against it.
                        let strategies: &[Strategy] = if degree <= super::DIRECT_MAX_DEGREE {
                            &[Strategy::Loops, Strategy::Direct, Strategy::Shared]
                        } else {
                            &[Strategy::Loops, Strategy::Shared]
                        };
                        let mut loops_out = [None, None];
                        for &strat in strategies {
                            let want_strat = if strat == Strategy::Shared
                                && !tetraloma_geometry::shared_mem::fits(
                                    client,
                                    8 * k_face * k_face,
                                    size_of::<F>(),
                                ) {
                                Strategy::Loops
                            } else {
                                strat
                            };
                            for (idx, (dir, want)) in [
                                (TransformDirection::Forward, &want_fwd),
                                (TransformDirection::Transpose, &want_tr),
                            ]
                            .into_iter()
                            .enumerate()
                            {
                                let mut ev = FunctionEVector {
                                    blocks: vec![clone_chunks(client, &base_ev.blocks[0])],
                                };
                                let (res, ran) = hook::recording(|| {
                                    hook::with(
                                        FunctionStrategyFamily::DofTransform,
                                        StrategyOverride::Fixed(strat),
                                        || apply_dof_transform(&sp, &mut ev, parts, dir),
                                    )
                                });
                                res.unwrap();
                                assert_eq!(
                                    ran,
                                    vec![(
                                        FunctionStrategyFamily::DofTransform,
                                        runs_as(client, want_strat)
                                    )]
                                );
                                let got = flatten_chunks(&ev.blocks[0]);
                                let lbl = format!(
                                    "{family:?} p={degree} bs={bs:?} parts={parts} {strat:?} {dir:?}"
                                );
                                assert_close_f64(&got, want, &lbl);

                                // Non-face DOFs remain bitwise untouched.
                                let mut off = 0usize;
                                for (_, num_cells, raw) in &base_host {
                                    let padded = num_cells.next_multiple_of(VECTOR_PAD);
                                    for (s, &face_slot) in is_face.iter().enumerate() {
                                        if !face_slot {
                                            for w in 0..width {
                                                let row = (s * width + w) * padded;
                                                for c in 0..padded {
                                                    assert_eq!(
                                                        got[off + row + c].widen().to_bits(),
                                                        raw[row + c].widen().to_bits(),
                                                        "{lbl}: non-face slot {s} modified"
                                                    );
                                                }
                                            }
                                        }
                                    }
                                    off += raw.len();
                                }
                                if strat == Strategy::Loops {
                                    loops_out[idx] = Some(got);
                                } else if let Some(ref l) = loops_out[idx] {
                                    assert_slices_match(&got, l, &format!("{lbl} vs loops"));
                                }
                            }
                        }

                        // Adjoint identity: <M_c x, y> = <x, M_c^T y>.
                        let total_len: usize = base_host.iter().map(|(_, _, d)| d.len()).sum();
                        let y_host = random_vec::<F>(total_len, &mut seed);
                        let (mut y_chunks, mut pos) = (Vec::new(), 0usize);
                        for (fc, nc, raw) in &base_host {
                            y_chunks.push(QuadChunk {
                                first_cell: *fc,
                                num_cells: *nc,
                                data: DeviceBuffer::from_host(
                                    client,
                                    &y_host[pos..pos + raw.len()],
                                )
                                .unwrap(),
                            });
                            pos += raw.len();
                        }
                        let mut mx_ev = FunctionEVector {
                            blocks: vec![clone_chunks(client, &base_ev.blocks[0])],
                        };
                        let mut mty_ev = FunctionEVector {
                            blocks: vec![y_chunks],
                        };
                        apply_dof_transform(&sp, &mut mx_ev, parts, TransformDirection::Forward)
                            .unwrap();
                        apply_dof_transform(&sp, &mut mty_ev, parts, TransformDirection::Transpose)
                            .unwrap();
                        let (mx, mty) = (
                            flatten_chunks(&mx_ev.blocks[0]),
                            flatten_chunks(&mty_ev.blocks[0]),
                        );
                        let (mut lhs, mut rhs, mut nx, mut ny, mut nmx, mut nmty) =
                            (0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
                        let mut chunk_off = 0usize;
                        for (_, num_cells, raw_x) in &base_host {
                            let padded = num_cells.next_multiple_of(VECTOR_PAD);
                            for k_idx in 0..dim {
                                for w in 0..width {
                                    let row = (k_idx * width + w) * padded;
                                    for c in 0..*num_cells {
                                        let i = chunk_off + row + c;
                                        let (xv, yv, mxv, mtyv) = (
                                            raw_x[row + c].widen(),
                                            y_host[i].widen(),
                                            mx[i].widen(),
                                            mty[i].widen(),
                                        );
                                        lhs += mxv * yv;
                                        rhs += xv * mtyv;
                                        nx += xv * xv;
                                        ny += yv * yv;
                                        nmx += mxv * mxv;
                                        nmty += mtyv * mtyv;
                                    }
                                }
                            }
                            chunk_off += raw_x.len();
                        }
                        let tol = if size_of::<F>() == 4 {
                            TOL_F32
                        } else {
                            TOL_F64
                        };
                        let scale =
                            (lhs.abs() + nmx.sqrt() * ny.sqrt() + nx.sqrt() * nmty.sqrt()).max(1.0);
                        assert!(
                            (lhs - rhs).abs() <= tol * scale,
                            "{family:?} p={degree} adjoint err {:.3e} > {:.3e}",
                            (lhs - rhs).abs(),
                            tol * scale
                        );
                    }
                    // Verify S_3 group relations on the cached forward face matrices:
                    // R^3 = I (slot 1 * slot 2), S^2 = I (slot 4^2), (R S)^2 = I (slot 5^2),
                    // and unused slots 3 and 7 equal I.
                    let cache = sp.dense_transform_cache(0).get().expect("populated cache");
                    let fwd_host: Vec<f64> = cache
                        .matrices(client, el, TransformDirection::Forward)
                        .unwrap()
                        .to_host()
                        .unwrap()
                        .into_iter()
                        .map(Real::widen)
                        .collect();
                    let k2 = k_face * k_face;
                    let slot_mat = |s: usize| &fwd_host[s * k2..(s + 1) * k2];
                    let mul_mm = |a: &[f64], b: &[f64]| -> Vec<f64> {
                        (0..k2)
                            .map(|idx| {
                                let (r, c) = (idx / k_face, idx % k_face);
                                (0..k_face)
                                    .map(|l| a[r * k_face + l] * b[l * k_face + c])
                                    .sum()
                            })
                            .collect()
                    };
                    let eye: Vec<f64> = (0..k2)
                        .map(|idx| {
                            if idx / k_face == idx % k_face {
                                1.0
                            } else {
                                0.0
                            }
                        })
                        .collect();
                    let tol = if size_of::<F>() == 4 {
                        TOL_F32
                    } else {
                        TOL_F64
                    };
                    for (name, got_m) in [
                        ("slot0=I", slot_mat(0).to_vec()),
                        ("slot3=I", slot_mat(3).to_vec()),
                        ("slot7=I", slot_mat(7).to_vec()),
                        ("R^3=I", mul_mm(slot_mat(1), slot_mat(2))),
                        ("S^2=I", mul_mm(slot_mat(4), slot_mat(4))),
                        ("(RS)^2=I", mul_mm(slot_mat(5), slot_mat(5))),
                    ] {
                        let mut err = 0.0_f64;
                        for (a, b) in got_m.iter().zip(&eye) {
                            assert!(a.is_finite(), "{family:?} p={degree} {name}: non-finite");
                            err = err.max((a - b).abs());
                        }
                        assert!(
                            err <= tol,
                            "{family:?} p={degree} {name}: err {err:.3e} > {tol:.3e}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn dof_transform_matches_host_reference_and_adjoint() {
        let client = test_client();
        run_reference_and_adjoint::<f32>(&client);
        if supports::<f64>(&client) {
            run_reference_and_adjoint::<f64>(&client);
        }
    }

    fn run_fallbacks_noops_and_validation<F: Real>(client: &Client) {
        let mesh = build_tet_mesh::<F>(client, 2, 0x15b1, None);
        let mut seed = 0xf00d_1234u64;

        // Direct falls back at p = 5; Cooperative falls back; Shared falls back under 0 shared mem.
        let sp5 = FunctionSpace::new(
            &mesh,
            ef(Family::N1curl, 5, Variant::Legendre),
            Continuity::Continuous,
            &[],
        )
        .unwrap();
        let u5 = DeviceBuffer::from_host(
            client,
            &random_vec::<F>(sp5.index_map().num_local(), &mut seed),
        )
        .unwrap();
        for forced in [Strategy::Direct, Strategy::Cooperative] {
            let mut ev = gather_to_evector(&sp5, &u5, 1).unwrap();
            let (res, ran) = hook::recording(|| {
                hook::with(
                    FunctionStrategyFamily::DofTransform,
                    StrategyOverride::Fixed(forced),
                    || apply_dof_transform(&sp5, &mut ev, 1, TransformDirection::Forward),
                )
            });
            res.unwrap();
            assert_eq!(
                ran,
                vec![(FunctionStrategyFamily::DofTransform, Strategy::Loops)]
            );
        }

        let sp2 = FunctionSpace::new(
            &mesh,
            ef(Family::N1curl, 2, Variant::Legendre),
            Continuity::Continuous,
            &[],
        )
        .unwrap();
        let u2 = DeviceBuffer::from_host(
            client,
            &random_vec::<F>(sp2.index_map().num_local(), &mut seed),
        )
        .unwrap();
        let mut ev2 = gather_to_evector(&sp2, &u2, 1).unwrap();
        let mut tiny = client.properties().clone();
        tiny.hardware.max_shared_memory_size = 0;
        let (res, ran) = hook::recording(|| {
            with_properties(tiny, || {
                hook::with(
                    FunctionStrategyFamily::DofTransform,
                    StrategyOverride::Fixed(Strategy::Shared),
                    || apply_dof_transform(&sp2, &mut ev2, 1, TransformDirection::Forward),
                )
            })
        });
        res.unwrap();
        assert_eq!(
            ran,
            vec![(FunctionStrategyFamily::DofTransform, Strategy::Loops)]
        );
        assert!(sp2.dense_transform_cache(0).get().is_some());

        // Non-dense spaces make zero DofTransform launches.
        for (fam, cont) in [
            (
                ef(Family::Lagrange, 2, Variant::Nodal(NodeFamily::Equispaced)),
                Continuity::Continuous,
            ),
            (
                ef(Family::N1curl, 1, Variant::Legendre),
                Continuity::Continuous,
            ),
            (
                ef(Family::RaviartThomas, 1, Variant::Legendre),
                Continuity::Continuous,
            ),
            (
                ef(Family::N1curl, 2, Variant::Legendre),
                Continuity::Discontinuous,
            ),
        ] {
            let sp = FunctionSpace::new(&mesh, fam, cont, &[]).unwrap();
            assert!(!sp.dofmap(0).dense_transforms);
            let u = DeviceBuffer::from_host(
                client,
                &random_vec::<F>(sp.index_map().num_local(), &mut seed),
            )
            .unwrap();
            let mut ev = gather_to_evector(&sp, &u, 1).unwrap();
            let (res, plans) =
                record_plans(|| apply_dof_transform(&sp, &mut ev, 1, TransformDirection::Forward));
            res.unwrap();
            assert!(!plans.iter().any(|(k, _)| *k == KernelKind::DofTransform));
        }

        // Multi-chunk (1 vs 7 chunks) agreement.
        let mesh_big = build_tet_mesh::<F>(client, 3, 0x15b2, Some(100));
        let sp_big = FunctionSpace::new(
            &mesh_big,
            ef(Family::N1curl, 2, Variant::Legendre),
            Continuity::Continuous,
            &[],
        )
        .unwrap();
        let u_big = DeviceBuffer::from_host(
            client,
            &random_vec::<F>(sp_big.index_map().num_local(), &mut seed),
        )
        .unwrap();
        let mut ev_one = gather_to_evector(&sp_big, &u_big, 1).unwrap();
        assert_eq!(ev_one.blocks[0].len(), 1);
        apply_dof_transform(&sp_big, &mut ev_one, 1, TransformDirection::Forward).unwrap();
        let dim = sp_big.dofmap(0).element.dim();
        let mut small_page = client.properties().clone();
        small_page.memory.max_page_size = (VECTOR_PAD * dim * size_of::<F>()) as u64;
        let mut ev_many =
            with_properties(small_page, || gather_to_evector(&sp_big, &u_big, 1)).unwrap();
        assert_eq!(ev_many.blocks[0].len(), 7);
        apply_dof_transform(&sp_big, &mut ev_many, 1, TransformDirection::Forward).unwrap();
        let one_host = ev_one.blocks[0][0].data.to_host().unwrap();
        let one_padded = 100usize.next_multiple_of(VECTOR_PAD);
        for ch in &ev_many.blocks[0] {
            let (ch_host, ch_padded) = (
                ch.data.to_host().unwrap(),
                ch.num_cells.next_multiple_of(VECTOR_PAD),
            );
            let (mut got_c, mut ref_c) = (Vec::new(), Vec::new());
            for k in 0..dim {
                for local_c in 0..ch.num_cells {
                    got_c.push(ch_host[k * ch_padded + local_c]);
                    ref_c.push(one_host[k * one_padded + ch.first_cell + local_c]);
                }
            }
            assert_slices_match(&got_c, &ref_c, "multi-chunk 1 vs 7");
        }

        // Validation errors.
        let mut empty_ev = FunctionEVector::<F> { blocks: Vec::new() };
        assert!(matches!(
            apply_dof_transform(&sp2, &mut empty_ev, 1, TransformDirection::Forward),
            Err(GridError::SpaceMismatch(_))
        ));
        assert!(matches!(
            apply_dof_transform(&sp2, &mut ev2, 3, TransformDirection::Forward),
            Err(GridError::SpaceMismatch(_))
        ));
        assert!(matches!(
            apply_block_dof_transform(&sp2, 1, &mut [], 1, TransformDirection::Forward),
            Err(GridError::SpaceMismatch(_))
        ));
        assert!(matches!(
            apply_block_dof_transform(&sp2, 0, &mut [], 0, TransformDirection::Forward),
            Err(GridError::SpaceMismatch(_))
        ));
        let mut bad_len = vec![QuadChunk {
            first_cell: 0,
            num_cells: 4,
            data: DeviceBuffer::<F>::zeros(client, VECTOR_PAD).unwrap(),
        }];
        assert!(matches!(
            apply_block_dof_transform(&sp2, 0, &mut bad_len, 1, TransformDirection::Forward),
            Err(GridError::SpaceMismatch(_))
        ));
        let mut bad_range = vec![QuadChunk {
            first_cell: mesh.cell_blocks()[0].index_map.num_local(),
            num_cells: 1,
            data: DeviceBuffer::<F>::zeros(client, VECTOR_PAD * sp2.dofmap(0).element.dim())
                .unwrap(),
        }];
        assert!(matches!(
            apply_block_dof_transform(&sp2, 0, &mut bad_range, 1, TransformDirection::Forward),
            Err(GridError::SpaceMismatch(_))
        ));
    }

    #[test]
    fn dof_transform_strategy_fallbacks_noops_and_validation() {
        let client = test_client();
        run_fallbacks_noops_and_validation::<f32>(&client);
        if supports::<f64>(&client) {
            run_fallbacks_noops_and_validation::<f64>(&client);
        }
    }

    fn run_at_size<R>(n: usize, expect_launch: bool, f: impl FnOnce() -> R) -> R {
        let (res, plans) = record_plans(|| {
            with_kind_vector_size(KernelKind::DofTransform, VectorSizeOverride::Fixed(n), f)
        });
        let matching: Vec<_> = plans
            .iter()
            .filter(|(k, _)| *k == KernelKind::DofTransform)
            .collect();
        if expect_launch {
            assert!(!matching.is_empty(), "expected DofTransform launch");
            for (_, plan) in matching {
                assert_eq!(plan.vector_size, n, "expected vector_size {n}");
            }
        } else {
            assert!(matching.is_empty(), "empty input launched DofTransform");
        }
        res
    }

    #[allow(clippy::too_many_arguments)]
    fn check_chunks_invariance<F: Real>(
        client: &Client,
        el: &Element,
        cache_cell: &std::cell::OnceCell<DenseTransformCache<F>>,
        perm_info: &DeviceBuffer<u32>,
        src_chunks: &[QuadChunk<F>],
        num_cells: usize,
        width: usize,
        sizes: &[usize],
        what: &str,
    ) {
        let expect_launch = num_cells > 0;
        for strat in [Strategy::Direct, Strategy::Loops, Strategy::Shared] {
            for dir in [TransformDirection::Forward, TransformDirection::Transpose] {
                let mut ref_host: Option<Vec<F>> = None;
                for &n in sizes {
                    let mut work = clone_chunks(client, src_chunks);
                    let (res, ran) = hook::recording(|| {
                        hook::with(
                            FunctionStrategyFamily::DofTransform,
                            StrategyOverride::Fixed(strat),
                            || {
                                run_at_size(n, expect_launch, || {
                                    apply_dof_transform_chunks(
                                        client, el, cache_cell, perm_info, &mut work, num_cells,
                                        width, dir,
                                    )
                                })
                            },
                        )
                    });
                    res.unwrap();
                    if expect_launch {
                        let n_chunks = work.iter().filter(|c| c.num_cells > 0).count();
                        assert_eq!(
                            ran,
                            vec![
                                (FunctionStrategyFamily::DofTransform, runs_as(client, strat));
                                n_chunks
                            ],
                            "{what} {strat:?} {dir:?} N={n}"
                        );
                    }
                    let got = flatten_chunks(&work);
                    if let Some(ref r) = ref_host {
                        assert_slices_match(&got, r, &format!("{what} {strat:?} {dir:?} N={n}"));
                    } else {
                        ref_host = Some(got);
                    }
                }
            }
        }
    }

    fn run_vector_size_invariance<F: Real>(client: &Client) {
        let sizes = vector_sizes(client, size_of::<F>());
        let mut seed = 0x15b9_2026u64;
        let n1_p2 = ef(Family::N1curl, 2, Variant::Legendre);

        for len in [0usize, 1, 15, 16, 17] {
            let mesh = build_tet_mesh::<F>(client, 2, 0x15b3 + len as u64, Some(len));
            let sp = FunctionSpace::new(&mesh, n1_p2, Continuity::Continuous, &[]).unwrap();
            let u = DeviceBuffer::from_host(
                client,
                &random_vec::<F>(sp.index_map().num_local(), &mut seed),
            )
            .unwrap();
            let src_ev = gather_to_evector(&sp, &u, 1).unwrap();
            let el = &sp.dofmap(0).element;
            check_chunks_invariance(
                client,
                el,
                sp.dense_transform_cache(0),
                mesh.permutation_info(0).unwrap(),
                &src_ev.blocks[0],
                len,
                1,
                &sizes,
                &format!("p2 len={len}"),
            );
        }

        // Cover the remaining distinct `direct` kernel sizes (`RT` p = 2 k_face = 3, p = 4
        // k_face = 10) at 17 cells across every offered vector size.
        for degree in [2u32, 4] {
            let mesh = build_tet_mesh::<F>(client, 2, 0x15c0 + degree as u64, Some(17));
            let sp = FunctionSpace::new(
                &mesh,
                ef(Family::RaviartThomas, degree, Variant::Legendre),
                Continuity::Continuous,
                &[],
            )
            .unwrap();
            let u = DeviceBuffer::from_host(
                client,
                &random_vec::<F>(sp.index_map().num_local(), &mut seed),
            )
            .unwrap();
            let src_ev = gather_to_evector(&sp, &u, 1).unwrap();
            check_chunks_invariance(
                client,
                &sp.dofmap(0).element,
                sp.dense_transform_cache(0),
                mesh.permutation_info(0).unwrap(),
                &src_ev.blocks[0],
                17,
                1,
                &sizes,
                &format!("rt p={degree} len=17"),
            );
        }

        let valid_orients: [u32; 6] = [0, 1, 2, 4, 5, 6];
        let make_perm = |count: usize| -> DeviceBuffer<u32> {
            let host: Vec<u32> = (0..count)
                .map(|c| {
                    let mut w = (c as u32) & 0x3f;
                    for face in 0..4 {
                        w |= valid_orients[(c + face) % 6] << (6 + 3 * face);
                    }
                    w
                })
                .collect();
            DeviceBuffer::from_host(client, &host).unwrap()
        };

        // p = 2 at 10^6 + 3 cells (`N1curl` p = 2, k_face = 2, dim = 20).
        {
            let count = 1_000_003usize;
            let el = n1_p2.element(CellType::Tetrahedron).unwrap();
            let cache_cell = std::cell::OnceCell::new();
            let perm = make_perm(count);
            let per_chunk = chunk_cells::<F>(client, el.dim(), VECTOR_PAD).unwrap();
            let mut src_chunks =
                alloc_chunks::<F>(client, count, el.dim(), VECTOR_PAD, per_chunk).unwrap();
            for ch in &mut src_chunks {
                let host: Vec<F> = (0..ch.data.len())
                    .map(|i| F::narrow(((i.wrapping_mul(17) ^ 0x55) % 1021) as f64 / 512.0 - 1.0))
                    .collect();
                ch.data = DeviceBuffer::from_host(client, &host).unwrap();
            }
            check_chunks_invariance(
                client,
                &el,
                &cache_cell,
                &perm,
                &src_chunks,
                count,
                1,
                &sizes,
                "p2 len=1000003",
            );
        }

        // p = 3 (`k_face = 6`, `x_cap = 8`) and p = 4 (`k_face = 12`, `x_cap = 16`, largest
        // `direct` kernel) at 16k + 3 cells with lowered `max_page_size` so E-vector spans >= 3
        // chunks.
        for degree in [3u32, 4] {
            let count = 16 * 1024 + 3;
            let el = ef(Family::N1curl, degree, Variant::Legendre)
                .element(CellType::Tetrahedron)
                .unwrap();
            let cache_cell = std::cell::OnceCell::new();
            let perm = make_perm(count);
            let mut props = client.properties().clone();
            props.memory.max_page_size = (5120 * el.dim() * size_of::<F>()) as u64;
            let src_chunks = with_properties(props, || {
                let per_chunk = chunk_cells::<F>(client, el.dim(), VECTOR_PAD).unwrap();
                let mut chunks =
                    alloc_chunks::<F>(client, count, el.dim(), VECTOR_PAD, per_chunk).unwrap();
                for ch in &mut chunks {
                    let host: Vec<F> = (0..ch.data.len())
                        .map(|i| {
                            F::narrow(((i.wrapping_mul(31) ^ 0x33) % 997) as f64 / 500.0 - 1.0)
                        })
                        .collect();
                    ch.data = DeviceBuffer::from_host(client, &host).unwrap();
                }
                chunks
            });
            assert!(src_chunks.len() >= 3);
            check_chunks_invariance(
                client,
                &el,
                &cache_cell,
                &perm,
                &src_chunks,
                count,
                1,
                &sizes,
                &format!("p{degree} len=16387 multi-chunk"),
            );
        }
    }

    /// Section 8 & 16 vector-size invariance for `DofTransform` (`direct`, `loops`, `shared`;
    /// forward `M_c` and transpose `M_cᵀ`) at lengths `0, 1, 15, 16, 17`, `10^6 + 3` (`p = 2`)
    /// and `16k + 3` (`p = 3`, multi-chunk).
    #[test]
    fn dof_transform_vector_size_invariance() {
        let client = test_client();
        run_vector_size_invariance::<f32>(&client);
        if supports::<f64>(&client) {
            run_vector_size_invariance::<f64>(&client);
        }
    }

    /// M15 gate G2: overprovisioned partial launches (fewer active vectors than cube units,
    /// repeated across `direct`, `loops` and `shared`, forward `M_c` and transpose `M_cᵀ`) must
    /// match the host reference on every cell, including vector 0.
    #[test]
    fn dof_transform_partial_launch_matches_host() {
        fn run<F: Real>(client: &Client) {
            let el = ef(Family::N1curl, 3, Variant::Legendre)
                .element(CellType::Tetrahedron)
                .unwrap();
            let cache_cell = std::cell::OnceCell::new();
            let sizes = vector_sizes(client, size_of::<F>());
            let valid_orients: [u32; 6] = [0, 1, 2, 4, 5, 6];
            for count in [1usize, 3, 17] {
                let perm: Vec<u32> = (0..count)
                    .map(|c| {
                        let mut w = (c as u32) & 0x3f;
                        for face in 0..4 {
                            w |= valid_orients[(c + face) % 6] << (6 + 3 * face);
                        }
                        w
                    })
                    .collect();
                let perm_buf = DeviceBuffer::from_host(client, &perm).unwrap();
                let padded = count.next_multiple_of(VECTOR_PAD);
                let width = 2usize;
                let src_host: Vec<F> = (0..el.dim() * width * padded)
                    .map(|i| F::narrow(((i.wrapping_mul(17) ^ 0x5a) % 997) as f64 / 500.0 - 1.0))
                    .collect();
                for dir in [TransformDirection::Forward, TransformDirection::Transpose] {
                    let expected =
                        host_apply_chunks(&el, &perm, &[(0, count, src_host.clone())], width, dir);
                    for strat in [Strategy::Direct, Strategy::Loops, Strategy::Shared] {
                        for &n in &sizes {
                            let mut chunks = vec![QuadChunk {
                                first_cell: 0,
                                num_cells: count,
                                data: DeviceBuffer::from_host(client, &src_host).unwrap(),
                            }];
                            hook::with(
                                FunctionStrategyFamily::DofTransform,
                                StrategyOverride::Fixed(strat),
                                || {
                                    with_kind_vector_size(
                                        KernelKind::DofTransform,
                                        VectorSizeOverride::Fixed(n),
                                        || {
                                            apply_dof_transform_chunks(
                                                client,
                                                &el,
                                                &cache_cell,
                                                &perm_buf,
                                                &mut chunks,
                                                count,
                                                width,
                                                dir,
                                            )
                                            .unwrap();
                                        },
                                    );
                                },
                            );
                            let got = chunks[0].data.to_host().unwrap();
                            let tol = if size_of::<F>() == 4 { 1e-5 } else { 1e-12 };
                            for r in 0..el.dim() * width {
                                for c in 0..count {
                                    let idx = r * padded + c;
                                    let diff = (got[idx].widen() - expected[idx]).abs();
                                    let scale = expected[idx].abs().max(1.0);
                                    assert!(
                                        diff <= tol * scale,
                                        "G2 partial launch count={count} {dir:?} {strat:?} N={n} r={r} c={c}: diff={diff:e}"
                                    );
                                }
                            }
                        }
                    }
                }
            }
        }
        let client = test_client();
        run::<f32>(&client);
        if supports::<f64>(&client) {
            run::<f64>(&client);
        }
    }

    #[test]
    fn dof_transform_failed_conversion_and_invalid_args_record_no_strategy() {
        use tetraloma_device::testing::{record_backend_launches, record_plans};

        let native = Client::cpu().unwrap();
        let el = ef(Family::N1curl, 2, Variant::Legendre)
            .element(CellType::Tetrahedron)
            .unwrap();
        let count = 3usize;
        let padded = count.next_multiple_of(VECTOR_PAD);
        let perm_buf = DeviceBuffer::<u32>::zeros(&native, count).unwrap();
        let cache_cell = std::cell::OnceCell::new();
        let mut chunks = vec![QuadChunk {
            first_cell: 0,
            num_cells: count,
            data: DeviceBuffer::<f32>::zeros(&native, el.dim() * padded).unwrap(),
        }];

        for strat in [Strategy::Direct, Strategy::Loops, Strategy::Shared] {
            let (((res, plans), counts), ran) = hook::recording(|| {
                record_backend_launches(|| {
                    record_plans(|| {
                        hook::with(
                            FunctionStrategyFamily::DofTransform,
                            StrategyOverride::Fixed(strat),
                            || {
                                apply_dof_transform_chunks(
                                    &native,
                                    &el,
                                    &cache_cell,
                                    &perm_buf,
                                    &mut chunks,
                                    count,
                                    1,
                                    TransformDirection::Forward,
                                )
                            },
                        )
                    })
                })
            });
            res.unwrap();
            assert!(!plans.is_empty(), "{strat:?}: plans");
            let family = FunctionStrategyFamily::DofTransform;
            assert_eq!(ran, [(family, Strategy::Loops)], "{strat:?}");
            assert!(counts.native > 0 && counts.cubecl == 0, "{counts:?}");
        }

        // Invalid launch arguments leave strategy records and backend counts empty.
        let short_perm = DeviceBuffer::<u32>::zeros(&native, count - 1).unwrap();
        for (res, counts, ran) in [
            {
                let ((res, counts), ran) = hook::recording(|| {
                    record_backend_launches(|| {
                        apply_dof_transform_chunks(
                            &native,
                            &el,
                            &cache_cell,
                            &perm_buf,
                            &mut chunks,
                            count,
                            0,
                            TransformDirection::Forward,
                        )
                    })
                });
                (res, counts, ran)
            },
            {
                let ((res, counts), ran) = hook::recording(|| {
                    record_backend_launches(|| {
                        apply_dof_transform_chunks(
                            &native,
                            &el,
                            &cache_cell,
                            &short_perm,
                            &mut chunks,
                            count,
                            1,
                            TransformDirection::Forward,
                        )
                    })
                });
                (res, counts, ran)
            },
        ] {
            assert!(res.is_err());
            assert!(ran.is_empty());
            assert_eq!((counts.native, counts.cubecl), (0, 0));
        }
    }

    #[test]
    fn dof_transform_validates_perm_and_chunks_before_cache_and_dispatch() {
        use std::cell::{Cell, OnceCell};
        use tetraloma::{CommDyn, GhostMode, MeshBuilder};
        use tetraloma_device::ServerError;
        use tetraloma_device::testing::{foreign_client, record_backend_launches};
        use tetraloma_geometry::{CoordinateElement, EVector, GeometryBlock};
        use tetraloma_parallel::IndexMap;
        use tetraloma_testing::cubecl_cpu_client;
        use tetraloma_topology::{CellBlock, ConnKey, Connectivity, EntityBlock};

        let el = ef(Family::N1curl, 2, Variant::Legendre)
            .element(CellType::Tetrahedron)
            .unwrap();
        let selected = test_client();
        let cube = if selected.is_native_cpu() {
            cubecl_cpu_client()
        } else {
            selected
        };
        let native = Client::cpu_with_threads(1).unwrap();
        let native_other = Client::cpu_with_threads(2).unwrap();
        let foreign = foreign_client();

        // 1. Direct `apply_dof_transform_chunks` audit: empty (&[] and 0-cell chunk) + populated.
        for (client, other, is_foreign) in [
            (&native, &cube, false),
            (&cube, &native, false),
            (&cube, &foreign, true),
        ] {
            for mode in 0..3 {
                // mode 0: empty slice `&[]` with bad perm
                // mode 1: 0-cell chunk with bad perm or bad chunk
                // mode 2: 1-cell chunk with bad perm or bad chunk
                let num_block_cells = usize::from(mode == 2);
                let bad_targets: &[usize] = if mode == 0 { &[0] } else { &[0, 1] };
                for &bad in bad_targets {
                    let perm_src = if bad == 0 { other } else { client };
                    let chunk_src = if bad == 1 { other } else { client };
                    let perm = DeviceBuffer::<u32>::zeros(perm_src, num_block_cells).unwrap();
                    let mut chunks: Vec<QuadChunk<f32>> = match mode {
                        0 => vec![],
                        1 => vec![QuadChunk {
                            first_cell: 0,
                            num_cells: 0,
                            data: DeviceBuffer::<f32>::uninit(chunk_src, 0).unwrap(),
                        }],
                        _ => vec![QuadChunk {
                            first_cell: 0,
                            num_cells: 1,
                            data: DeviceBuffer::<f32>::zeros(chunk_src, el.dim() * VECTOR_PAD)
                                .unwrap(),
                        }],
                    };
                    let cache_cell: OnceCell<DenseTransformCache<f32>> = OnceCell::new();
                    let ((res, plans), counts) = record_backend_launches(|| {
                        record_plans(|| {
                            apply_dof_transform_chunks(
                                client,
                                &el,
                                &cache_cell,
                                &perm,
                                &mut chunks,
                                num_block_cells,
                                1,
                                TransformDirection::Forward,
                            )
                        })
                    });
                    if is_foreign {
                        assert!(
                            matches!(
                                res,
                                Err(GridError::Server(ServerError::ForeignHandle { .. }))
                            ),
                            "mode={mode} bad={bad}: {res:?}"
                        );
                    } else {
                        assert!(
                            matches!(res, Err(GridError::BackendMismatch)),
                            "mode={mode} bad={bad}: {res:?}"
                        );
                    }
                    assert!(cache_cell.get().is_none(), "cache must not be written");
                    assert!(plans.is_empty(), "must fail before planning");
                    assert_eq!((counts.native, counts.cubecl), (0, 0));
                }
            }
        }

        // 2. Compatible distinct native clients: an empty chunk needs no cache; a populated one is transformed.
        let empty_perm = DeviceBuffer::<u32>::zeros(&native_other, 0).unwrap();
        let mut zero_chunk = vec![QuadChunk {
            first_cell: 0,
            num_cells: 0,
            data: DeviceBuffer::<f32>::uninit(&native_other, 0).unwrap(),
        }];
        let cache_empty: OnceCell<DenseTransformCache<f32>> = OnceCell::new();
        let (res, counts) = record_backend_launches(|| {
            apply_dof_transform_chunks(
                &native,
                &el,
                &cache_empty,
                &empty_perm,
                &mut zero_chunk,
                0,
                1,
                TransformDirection::Forward,
            )
        });
        assert!(res.is_ok(), "{res:?}");
        assert!(cache_empty.get().is_none());
        assert_eq!((counts.native, counts.cubecl), (0, 0));

        let pop_perm = DeviceBuffer::<u32>::zeros(&native_other, 1).unwrap();
        let mut pop_chunk = vec![QuadChunk {
            first_cell: 0,
            num_cells: 1,
            data: DeviceBuffer::<f32>::zeros(&native_other, el.dim() * VECTOR_PAD).unwrap(),
        }];
        let cache_pop: OnceCell<DenseTransformCache<f32>> = OnceCell::new();
        let (res, counts) = record_backend_launches(|| {
            apply_dof_transform_chunks(
                &native,
                &el,
                &cache_pop,
                &pop_perm,
                &mut pop_chunk,
                1,
                1,
                TransformDirection::Forward,
            )
        });
        res.unwrap();
        assert!(counts.native > 0 && counts.cubecl == 0, "{counts:?}");

        // 3. Custom DeviceGrid that swaps `permutation_info(0)` after FunctionSpace construction.
        struct SwappingPermGrid {
            mesh: Mesh<f32, D3, D3>,
            bad_perm: DeviceBuffer<u32>,
            swap: Cell<bool>,
        }
        impl DeviceGrid for SwappingPermGrid {
            type F = f32;
            type TD = D3;
            type GD = D3;
            fn client(&self) -> &Client {
                self.mesh.client()
            }
            fn comm(&self) -> &dyn CommDyn {
                self.mesh.comm()
            }
            fn cell_blocks(&self) -> &[CellBlock<D3>] {
                self.mesh.cell_blocks()
            }
            fn geometry_block(&self, b: usize) -> &GeometryBlock<D3> {
                self.mesh.geometry_block(b)
            }
            fn nodes(&self) -> &DeviceBuffer<f32> {
                self.mesh.nodes()
            }
            fn origin(&self) -> [f64; 3] {
                self.mesh.origin()
            }
            fn evector(&self, b: usize) -> tetraloma_topology::Result<&EVector<f32>> {
                self.mesh.evector(b)
            }
            fn node_index_map(&self) -> &IndexMap {
                self.mesh.node_index_map()
            }
            fn vertex_index_map(&self) -> &IndexMap {
                self.mesh.vertex_index_map()
            }
            fn vertex_origin_ids(&self) -> &DeviceBuffer<u32> {
                self.mesh.vertex_origin_ids()
            }
            fn entity_blocks(&self, dim: usize) -> tetraloma_topology::Result<&[EntityBlock]> {
                self.mesh.entity_blocks(dim)
            }
            fn connectivity(&self, key: ConnKey) -> tetraloma_topology::Result<&Connectivity> {
                self.mesh.connectivity(key)
            }
            fn permutation_info(&self, b: usize) -> Option<&DeviceBuffer<u32>> {
                if self.swap.get() {
                    Some(&self.bad_perm)
                } else {
                    self.mesh.permutation_info(b)
                }
            }
        }

        let elem = CoordinateElement {
            cell: Cell3::Tetrahedron,
            degree: 1,
            family: NodeFamily::Equispaced,
        };
        let mut mesh = MeshBuilder::new(&cube)
            .nodes(
                &[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
                None,
            )
            .cell_block(elem, &[0, 1, 2, 3], None)
            .ghosts(GhostMode::None)
            .build()
            .unwrap();
        mesh.create_entities(1).unwrap();
        mesh.create_entities(2).unwrap();
        let grid = SwappingPermGrid {
            bad_perm: DeviceBuffer::<u32>::zeros(&foreign, 1).unwrap(),
            mesh,
            swap: Cell::new(false),
        };
        let space = FunctionSpace::new(
            &grid,
            ef(Family::N1curl, 2, Variant::Legendre),
            Continuity::Continuous,
            &[],
        )
        .unwrap();
        assert!(space.dofmap(0).dense_transforms);
        let u = DeviceBuffer::<f32>::zeros(&cube, space.index_map().num_local()).unwrap();
        let mut ev = gather_to_evector(&space, &u, 1).unwrap();
        grid.swap.set(true);
        let (res, counts) = record_backend_launches(|| {
            apply_dof_transform(&space, &mut ev, 1, TransformDirection::Forward)
        });
        assert!(matches!(
            res,
            Err(GridError::Server(ServerError::ForeignHandle { .. }))
        ));
        assert!(space.dense_transform_cache(0).get().is_none());
        assert_eq!((counts.native, counts.cubecl), (0, 0));
    }
}
