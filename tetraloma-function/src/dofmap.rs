// Design: section 26 (DOF transformations), section 28 (Signs and transformations), Appendix A.6;
// ADR-0077, ADR-0085.
//! Continuous `DofMap` device assembly with host-composed per-sub-entity signed-permutation
//! folding (`dofs`, `signs`, `dense_transforms`).

use std::collections::HashMap;
use tetraloma_device::DeviceError::UnsupportedBackend;

use cubecl::prelude::*;
use tetraloma_device::Client;
use tetraloma_device::{DeviceBuffer, DeviceStrided, debug_assert_bindings};
use tetraloma_dims::CellType;
use tetraloma_element::{BaseTransformation, Element, Generator};
use tetraloma_refcell::{num_sub_entities, sub_entity_types, tdim};
use tetraloma_topology::{EntityBlock, GridError, Result};

use crate::native::{
    self,
    dofs::{DofRecord, DofSource, Numbering},
};
use crate::numbering::Carrier;
use crate::transpose::{SIGN_BIT_SHIFT, SLOT_INDEX_MASK};
use crate::util::{check_strided, fit_u32, scalar_plan};

/// Field offsets and stride for each active sub-entity record in `sub_meta`.
const META_LE: usize = 0;
const META_K: usize = 1;
const META_EB_OFFSET: usize = 2;
const META_EB_NUM_OWNED: usize = 3;
const META_OWNED_DOF_OFFSET: usize = 4;
const META_GHOST_DOF_OFFSET: usize = 5;
const META_BIT_SHIFT: usize = 6;
const META_SLOT_BASE: usize = 7;
const META_PERM_BASE: usize = 8;
const SUB_META_STRIDE: usize = 9;

/// Per-dimension entity blocks, carriers and cell-block downward connectivity for one intermediate
/// dimension `1 <= d < tdim`.
pub(crate) struct SubEntityDimInput<'a> {
    pub(crate) dim: usize,
    pub(crate) entity_blocks: &'a [EntityBlock],
    pub(crate) carriers: &'a [Carrier<'a>],
    pub(crate) downward: &'a DeviceStrided<u32>,
}

/// Assembled device `dofs`, optional `signs` bitset and `dense_transforms` flag for one cell block.
pub(crate) struct AssembledDofBlock {
    pub(crate) dofs: DeviceStrided<u32>,
    pub(crate) signs: Option<DeviceStrided<u32>>,
    pub(crate) dense_transforms: bool,
}

fn pack_perm_entry(p: u32, neg: bool) -> Result<u32> {
    if p >= (1_u32 << SIGN_BIT_SHIFT) {
        return Err(GridError::TooLarge);
    }
    Ok(p | (u32::from(neg) << SIGN_BIT_SHIFT))
}

fn apply_sp(perm: &mut [u32], negate: &mut [bool], sp: &[u32], sn: &[bool]) -> Result<()> {
    let k = perm.len();
    if sp.len() != k || sn.len() != k {
        return Err(GridError::SpaceMismatch(
            "base transformation size does not match sub-entity DOF count",
        ));
    }
    let old_p = perm.to_vec();
    let old_n = negate.to_vec();
    for i in 0..k {
        let j = sp[i] as usize;
        if j >= k {
            return Err(GridError::SpaceMismatch(
                "base transformation permutation index out of range",
            ));
        }
        perm[i] = old_p[j];
        negate[i] = sn[i] ^ old_n[j];
    }
    Ok(())
}

struct ComposedSubEntity {
    table: Vec<u32>,
    has_signs: bool,
    is_dense: bool,
}

// Design: section 26, Appendix A.6; ADR-0085.
/// Composes `M_c = M_R^rot M_S^refl` across every orientation slot (`2` for edges, `8` for faces
/// indexed by the 3-bit field `(refl << 2) | rot`; unused triangle slots `3, 7` hold identity).
/// Dense sub-entities store identity `(i, 0)` and report `is_dense = true`.
fn compose_subentity_table(
    el: &Element,
    d: usize,
    e_ty: CellType,
    k: usize,
) -> Result<ComposedSubEntity> {
    let identity_table = |n_orients: usize| -> Result<Vec<u32>> {
        let mut table = Vec::with_capacity(n_orients * k);
        for _ in 0..n_orients {
            for i in 0..k {
                table.push(pack_perm_entry(fit_u32(i)?, false)?);
            }
        }
        Ok(table)
    };

    match d {
        1 => {
            let bt = el.base_transformation(CellType::Interval, Generator::Reversal);
            if matches!(bt, Some(BaseTransformation::Dense { .. })) {
                return Ok(ComposedSubEntity {
                    table: identity_table(2)?,
                    has_signs: false,
                    is_dense: true,
                });
            }
            let mut table = Vec::with_capacity(2 * k);
            for i in 0..k {
                table.push(pack_perm_entry(fit_u32(i)?, false)?);
            }
            let mut has_signs = false;
            if let Some(BaseTransformation::SignedPermutation { perm, negate }) = bt {
                if perm.len() != k || negate.len() != k {
                    return Err(GridError::SpaceMismatch(
                        "edge base transformation size does not match edge DOF count",
                    ));
                }
                for (&p, &n) in perm.iter().zip(negate) {
                    if p as usize >= k {
                        return Err(GridError::SpaceMismatch(
                            "edge base transformation index out of range",
                        ));
                    }
                    has_signs |= n;
                    table.push(pack_perm_entry(p, n)?);
                }
            } else {
                for i in 0..k {
                    table.push(pack_perm_entry(fit_u32(i)?, false)?);
                }
            }
            Ok(ComposedSubEntity {
                table,
                has_signs,
                is_dense: false,
            })
        }
        2 => {
            let max_rot = match e_ty {
                CellType::Triangle => 3u32,
                CellType::Quadrilateral => 4u32,
                _ => {
                    return Err(GridError::SpaceMismatch(
                        "unsupported 2D face cell type for DOF transformation",
                    ));
                }
            };
            let bt_s = el.base_transformation(e_ty, Generator::Reflection);
            let bt_r = el.base_transformation(e_ty, Generator::Rotation);
            if matches!(bt_s, Some(BaseTransformation::Dense { .. }))
                || matches!(bt_r, Some(BaseTransformation::Dense { .. }))
            {
                return Ok(ComposedSubEntity {
                    table: identity_table(8)?,
                    has_signs: false,
                    is_dense: true,
                });
            }
            let mut table = Vec::with_capacity(8 * k);
            let mut has_signs = false;
            for field in 0..8u32 {
                let rot = field & 3;
                let refl = (field >> 2) & 1 != 0;
                if rot >= max_rot {
                    for i in 0..k {
                        table.push(pack_perm_entry(fit_u32(i)?, false)?);
                    }
                    continue;
                }
                let mut perm: Vec<u32> = (0..k).map(|i| i as u32).collect();
                let mut negate = vec![false; k];
                if refl
                    && let Some(BaseTransformation::SignedPermutation {
                        perm: sp,
                        negate: sn,
                    }) = bt_s
                {
                    apply_sp(&mut perm, &mut negate, sp, sn)?;
                }
                if rot > 0
                    && let Some(BaseTransformation::SignedPermutation {
                        perm: rp,
                        negate: rn,
                    }) = bt_r
                {
                    for _ in 0..rot {
                        apply_sp(&mut perm, &mut negate, rp, rn)?;
                    }
                }
                for (&p, &n) in perm.iter().zip(&negate) {
                    has_signs |= n;
                    table.push(pack_perm_entry(p, n)?);
                }
            }
            Ok(ComposedSubEntity {
                table,
                has_signs,
                is_dense: false,
            })
        }
        _ => Err(GridError::SpaceMismatch(
            "intermediate sub-entity dimension must be 1 or 2",
        )),
    }
}

struct PreparedSubEntityDim<'a> {
    downward: &'a DeviceStrided<u32>,
    orient_mask: u32,
    num_active_subs: usize,
    sub_meta: Vec<u32>,
    perm_and_slots: Vec<u32>,
    has_signs: bool,
    is_dense: bool,
}

fn prepare_subentity_dim<'a>(
    el: &Element,
    cell_ty: CellType,
    input: &SubEntityDimInput<'a>,
) -> Result<PreparedSubEntityDim<'a>> {
    let d = input.dim;
    let orient_mask = match d {
        1 => 1u32,
        2 => 7u32,
        _ => {
            return Err(GridError::SpaceMismatch(
                "intermediate sub-entity dimension must be 1 or 2",
            ));
        }
    };
    let num_edges = num_sub_entities(cell_ty, 1);
    let sub_types = sub_entity_types(cell_ty, d);
    let mut sub_meta = Vec::new();
    let mut perm_and_slots = Vec::new();
    let mut perm_bases: HashMap<CellType, u32> = HashMap::new();
    let mut num_active_subs = 0usize;
    let mut has_signs = false;
    let mut is_dense = false;

    for (le, &e_ty) in sub_types.iter().enumerate() {
        let slots = el.entity_dofs(d, le);
        let k = slots.len();
        if k == 0 {
            continue;
        }
        let eb_idx = input
            .entity_blocks
            .iter()
            .position(|eb| eb.cell == e_ty)
            .ok_or(GridError::SpaceMismatch(
                "missing entity block for sub-entity type",
            ))?;
        let eb = &input.entity_blocks[eb_idx];
        let carrier = &input.carriers[eb_idx];
        if carrier.dofs_per_entity != k {
            return Err(GridError::SpaceMismatch(
                "sub-entity DOF count does not match carrier dofs_per_entity",
            ));
        }

        let perm_base = match perm_bases.get(&e_ty) {
            Some(&base) => base,
            None => {
                let composed = compose_subentity_table(el, d, e_ty, k)?;
                has_signs |= composed.has_signs;
                is_dense |= composed.is_dense;
                let base = fit_u32(perm_and_slots.len())?;
                perm_and_slots.extend_from_slice(&composed.table);
                perm_bases.insert(e_ty, base);
                base
            }
        };

        let slot_base = fit_u32(perm_and_slots.len())?;
        for &slot in slots {
            if slot >= el.dim() {
                return Err(GridError::SpaceMismatch("element DOF slot out of range"));
            }
            perm_and_slots.push(fit_u32(slot)?);
        }

        let bit_shift = if d == 1 {
            fit_u32(le)?
        } else {
            fit_u32(num_edges + 3 * le)?
        };
        let mut rec = [0u32; SUB_META_STRIDE];
        rec[META_LE] = fit_u32(le)?;
        rec[META_K] = fit_u32(k)?;
        rec[META_EB_OFFSET] = eb.offset;
        rec[META_EB_NUM_OWNED] = fit_u32(eb.index_map.num_owned())?;
        rec[META_OWNED_DOF_OFFSET] = carrier.owned_dof_offset;
        rec[META_GHOST_DOF_OFFSET] = carrier.ghost_dof_offset;
        rec[META_BIT_SHIFT] = bit_shift;
        rec[META_SLOT_BASE] = slot_base;
        rec[META_PERM_BASE] = perm_base;
        sub_meta.extend_from_slice(&rec);
        num_active_subs += 1;
    }

    Ok(PreparedSubEntityDim {
        downward: input.downward,
        orient_mask,
        num_active_subs,
        sub_meta,
        perm_and_slots,
        has_signs,
        is_dense,
    })
}

/// Writes `d = 0` (vertex) DOF indices into `dofs` (one unit per cell, 3 buffers).
#[cube(launch_unchecked)]
fn fill_vertex_dofs_kernel(
    vertices: &[u32],
    slot_map: &[u32],
    dofs: &mut [u32],
    num_cells: u32,
    dim: u32,
    verts_stride: u32,
    num_verts: u32,
    k_v: u32,
    num_owned_verts: u32,
    owned_offset: u32,
    ghost_offset: u32,
    items_per_unit: u32,
) {
    let first = ABSOLUTE_POS * items_per_unit as usize;
    for j in 0..items_per_unit as usize {
        let c = first + j;
        let active = c < num_cells as usize;
        // Clamp inactive lanes to cell 0 (`num_cells > 0` at launch) so the inner uniform loops
        // stay in uniform control flow; Mesa lavapipe 25.2.8's AVX-512 JIT otherwise lowers
        // uniform storage-buffer loads inside a divergent `if` to an unmasked scalar load with
        // stale offsets on zero-mask waves.
        let c_safe = if active { c } else { 0usize };
        let v_row = c_safe * verts_stride as usize;
        let d_row = c_safe * dim as usize;
        for v in 0..num_verts {
            let vid = vertices[v_row + v as usize];
            let dof_base = if vid < num_owned_verts {
                owned_offset + vid * k_v
            } else {
                ghost_offset + (vid - num_owned_verts) * k_v
            };
            let s_base = v * k_v;
            for i in 0..k_v {
                let slot = slot_map[(s_base + i) as usize];
                if active {
                    dofs[d_row + slot as usize] = dof_base + i;
                }
            }
        }
    }
}

/// Writes `1 <= d < tdim` (edge/face) DOF indices and optional folded sign bits into `dofs` and
/// `signs` (one unit per cell, 6 buffers, zero atomics).
#[cube(launch_unchecked)]
fn fill_subentity_dofs_kernel(
    downward: &[u32],
    perm_info: &[u32],
    sub_meta: &[u32],
    perm_and_slots: &[u32],
    dofs: &mut [u32],
    signs: &mut [u32],
    num_cells: u32,
    dim: u32,
    down_stride: u32,
    signs_stride: u32,
    num_active_subs: u32,
    orient_mask: u32,
    items_per_unit: u32,
    #[comptime] has_signs: bool,
) {
    let first = ABSOLUTE_POS * items_per_unit as usize;
    for j in 0..items_per_unit as usize {
        let c = first + j;
        let active = c < num_cells as usize;
        // Clamp inactive lanes to cell 0 (`num_cells > 0` at launch) so `for m` and `for i` stay
        // in uniform control flow; see `fill_vertex_dofs_kernel` for the Mesa lavapipe 25.2.8
        // AVX-512 JIT unmasked-load bug.
        let c_safe = if active { c } else { 0usize };
        let word = perm_info[c_safe];
        let down_row = c_safe * down_stride as usize;
        let dof_row = c_safe * dim as usize;
        let sign_row = c_safe * signs_stride as usize;
        for m in 0..num_active_subs as usize {
            let meta = m * SUB_META_STRIDE;
            let le = sub_meta[meta + META_LE] as usize;
            let k = sub_meta[meta + META_K];
            let eb_offset = sub_meta[meta + META_EB_OFFSET];
            let eb_num_owned = sub_meta[meta + META_EB_NUM_OWNED];
            let owned_dof_offset = sub_meta[meta + META_OWNED_DOF_OFFSET];
            let ghost_dof_offset = sub_meta[meta + META_GHOST_DOF_OFFSET];
            let bit_shift = sub_meta[meta + META_BIT_SHIFT];
            let slot_base = sub_meta[meta + META_SLOT_BASE] as usize;
            let perm_base = sub_meta[meta + META_PERM_BASE] as usize;

            let e_local = downward[down_row + le] - eb_offset;
            let dof_base = if e_local < eb_num_owned {
                owned_dof_offset + e_local * k
            } else {
                ghost_dof_offset + (e_local - eb_num_owned) * k
            };
            let orient = (word >> bit_shift) & orient_mask;
            let orient_base = perm_base + (orient * k) as usize;
            for i in 0..k as usize {
                let slot = perm_and_slots[slot_base + i];
                let packed = perm_and_slots[orient_base + i];
                let p = packed & SLOT_INDEX_MASK;
                if active {
                    dofs[dof_row + slot as usize] = dof_base + p;
                    if has_signs {
                        let neg = (packed >> SIGN_BIT_SHIFT) & 1u32;
                        if neg != 0u32 {
                            let w_idx = sign_row + (slot >> 5u32) as usize;
                            let prev = signs[w_idx];
                            signs[w_idx] = prev | (1u32 << (slot & 31u32));
                        }
                    }
                }
            }
        }
    }
}

/// Writes `d = tdim` (cell interior) DOF indices into `dofs` (one unit per cell, 2 buffers).
#[cube(launch_unchecked)]
fn fill_interior_dofs_kernel(
    slot_map: &[u32],
    dofs: &mut [u32],
    num_cells: u32,
    dim: u32,
    k_int: u32,
    num_owned_cells: u32,
    owned_offset: u32,
    ghost_offset: u32,
    items_per_unit: u32,
) {
    let first = ABSOLUTE_POS * items_per_unit as usize;
    for j in 0..items_per_unit as usize {
        let c = first + j;
        let active = c < num_cells as usize;
        // Clamp inactive lanes to cell 0 (`num_cells > 0` at launch) so `for i` stays in uniform
        // control flow; see `fill_vertex_dofs_kernel`.
        let c_safe = if active { c } else { 0usize };
        let cell = c_safe as u32;
        let dof_base = if cell < num_owned_cells {
            owned_offset + cell * k_int
        } else {
            ghost_offset + (cell - num_owned_cells) * k_int
        };
        let dof_row = c_safe * dim as usize;
        for i in 0..k_int {
            let slot = slot_map[i as usize];
            if active {
                dofs[dof_row + slot as usize] = dof_base + i;
            }
        }
    }
}

/// Validated external inputs for one continuous cell block.
pub(crate) struct ValidatedContinuousInputs<'a> {
    pub(crate) vertices: &'a DeviceStrided<u32>,
    pub(crate) permutation_info: Option<&'a DeviceBuffer<u32>>,
}

/// Validates external grid buffers (`vertices`, intermediate downward connectivity and
/// `permutation_info`) for one continuous cell block before allocation, numbering exchange or
/// dispatch. Shape checks run before client checks so shape errors stay `SpaceMismatch`.
pub(crate) fn validate_continuous_inputs<'a>(
    client: &Client,
    el: &Element,
    vertices: &'a DeviceStrided<u32>,
    permutation_info: Option<&'a DeviceBuffer<u32>>,
    num_cells: usize,
    downward_dims: &[(usize, &DeviceStrided<u32>)],
) -> Result<ValidatedContinuousInputs<'a>> {
    let cell_ty = el.key().cell;
    let num_verts = num_sub_entities(cell_ty, 0);
    let has_vertex_dofs = (0..num_verts).any(|v| !el.entity_dofs(0, v).is_empty());
    if has_vertex_dofs {
        check_strided(
            vertices,
            num_cells,
            num_verts,
            "cell block vertices stride or length mismatch",
        )?;
    }
    client.check_buffer(&vertices.data)?;

    let mut needs_perm = false;
    for &(d, downward) in downward_dims {
        let n_sub = num_sub_entities(cell_ty, d);
        let has_active = (0..n_sub).any(|le| !el.entity_dofs(d, le).is_empty());
        if has_active {
            check_strided(
                downward,
                num_cells,
                n_sub,
                "downward connectivity stride or length mismatch",
            )?;
            needs_perm = true;
        }
        client.check_buffer(&downward.data)?;
    }

    if needs_perm {
        let perm_info = permutation_info.ok_or(GridError::SpaceMismatch(
            "missing permutation_info for cell block",
        ))?;
        if perm_info.len() < num_cells {
            return Err(GridError::SpaceMismatch(
                "permutation_info length does not cover cell block",
            ));
        }
        client.check_buffer(perm_info)?;
    } else if let Some(perm_info) = permutation_info {
        client.check_buffer(perm_info)?;
    }
    Ok(ValidatedContinuousInputs {
        vertices,
        permutation_info,
    })
}

/// Assembles continuous `dofs`, optional `signs` bitset and `dense_transforms` flag for one cell
/// block on the device after validating its external inputs.
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn build_continuous_block(
    client: &Client,
    el: &Element,
    vertices: &DeviceStrided<u32>,
    permutation_info: Option<&DeviceBuffer<u32>>,
    num_cells: usize,
    num_owned_cells: usize,
    vertex_carrier: &Carrier<'_>,
    sub_dims: &[SubEntityDimInput<'_>],
    cell_carrier: &Carrier<'_>,
) -> Result<AssembledDofBlock> {
    let downward_dims: Vec<(usize, &DeviceStrided<u32>)> =
        sub_dims.iter().map(|s| (s.dim, s.downward)).collect();
    let validated = validate_continuous_inputs(
        client,
        el,
        vertices,
        permutation_info,
        num_cells,
        &downward_dims,
    )?;
    assemble_continuous_block(
        client,
        el,
        validated,
        num_cells,
        num_owned_cells,
        vertex_carrier,
        sub_dims,
        cell_carrier,
    )
}

/// Assembles continuous `dofs`, optional `signs` bitset and `dense_transforms` flag for one cell
/// block on the device from inputs already checked by [`validate_continuous_inputs`].
#[allow(clippy::too_many_arguments)]
pub(crate) fn assemble_continuous_block(
    client: &Client,
    el: &Element,
    inputs: ValidatedContinuousInputs<'_>,
    num_cells: usize,
    num_owned_cells: usize,
    vertex_carrier: &Carrier<'_>,
    sub_dims: &[SubEntityDimInput<'_>],
    cell_carrier: &Carrier<'_>,
) -> Result<AssembledDofBlock> {
    let vertices = inputs.vertices;
    let permutation_info = inputs.permutation_info;
    let cell_ty = el.key().cell;
    let td = tdim(cell_ty);
    let dim = el.dim();
    if dim > (1_usize << SIGN_BIT_SHIFT) {
        return Err(GridError::TooLarge);
    }
    let dim_u32 = fit_u32(dim)?;
    let num_cells_u32 = fit_u32(num_cells)?;
    let dofs_len = num_cells.checked_mul(dim).ok_or(GridError::TooLarge)?;
    let words_per_cell = dim.div_ceil(32);
    let signs_stride = fit_u32(words_per_cell)?;
    let signs_len = num_cells
        .checked_mul(words_per_cell)
        .ok_or(GridError::TooLarge)?;

    let mut prepared_dims = Vec::with_capacity(sub_dims.len());
    let mut block_has_signs = false;
    let mut dense_transforms = false;
    for sub in sub_dims {
        let prep = prepare_subentity_dim(el, cell_ty, sub)?;
        block_has_signs |= prep.has_signs;
        dense_transforms |= prep.is_dense;
        prepared_dims.push(prep);
    }

    // Validate vertex and interior slot tables and confirm every slot `0..dim` is covered.
    let num_verts = num_sub_entities(cell_ty, 0);
    let k_v = vertex_carrier.dofs_per_entity;
    let mut vertex_slots = Vec::with_capacity(num_verts * k_v);
    for v in 0..num_verts {
        let slots = el.entity_dofs(0, v);
        if slots.len() != k_v {
            return Err(GridError::SpaceMismatch(
                "vertex DOF count does not match vertex carrier",
            ));
        }
        for &s in slots {
            if s >= dim {
                return Err(GridError::SpaceMismatch("vertex DOF slot out of range"));
            }
            vertex_slots.push(fit_u32(s)?);
        }
    }
    let interior_slice = el.entity_dofs(td, 0);
    let k_int = interior_slice.len();
    if k_int != cell_carrier.dofs_per_entity {
        return Err(GridError::SpaceMismatch(
            "interior DOF count does not match cell carrier",
        ));
    }
    let mut interior_slots = Vec::with_capacity(k_int);
    for &s in interior_slice {
        if s >= dim {
            return Err(GridError::SpaceMismatch("interior DOF slot out of range"));
        }
        interior_slots.push(fit_u32(s)?);
    }

    // Verify unconditionally that vertex, sub-entity and interior slots partition `0..dim`
    // without duplicates or gaps so every entry of `dofs` (allocated uninit) is written.
    {
        let mut covered = vec![false; dim];
        for &s in &vertex_slots {
            if covered[s as usize] {
                return Err(GridError::SpaceMismatch("duplicate vertex DOF slot"));
            }
            covered[s as usize] = true;
        }
        for prep in &prepared_dims {
            for m in 0..prep.num_active_subs {
                let k = prep.sub_meta[m * SUB_META_STRIDE + META_K] as usize;
                let sb = prep.sub_meta[m * SUB_META_STRIDE + META_SLOT_BASE] as usize;
                for &s in &prep.perm_and_slots[sb..sb + k] {
                    if covered[s as usize] {
                        return Err(GridError::SpaceMismatch("duplicate sub-entity DOF slot"));
                    }
                    covered[s as usize] = true;
                }
            }
        }
        for &s in &interior_slots {
            if covered[s as usize] {
                return Err(GridError::SpaceMismatch("duplicate interior DOF slot"));
            }
            covered[s as usize] = true;
        }
        if !covered.iter().all(|&c| c) {
            return Err(GridError::SpaceMismatch(
                "element sub-entity slots do not cover all DOFs",
            ));
        }
    }

    let needs_permutations = prepared_dims.iter().any(|p| p.num_active_subs > 0);
    if num_cells > 0 && needs_permutations && permutation_info.is_none() {
        return Err(GridError::SpaceMismatch(
            "missing permutation_info for cell block",
        ));
    }

    let dofs = DeviceBuffer::<u32>::uninit(client, dofs_len)?;
    let signs = if block_has_signs {
        Some(DeviceBuffer::<u32>::zeros(client, signs_len)?)
    } else {
        None
    };

    if client.is_native_cpu() {
        let mut records = Vec::new();
        let vertex_numbering = Numbering {
            num_owned: fit_u32(vertex_carrier.index_map.num_owned())?,
            owned_base: vertex_carrier.owned_dof_offset,
            ghost_base: vertex_carrier.ghost_dof_offset,
        };
        if k_v > 0 {
            for (v, slots) in vertex_slots.chunks_exact(k_v).enumerate() {
                records.push(DofRecord {
                    source: DofSource::Entity {
                        table: vertices,
                        column: v,
                        offset: 0,
                        shift: 0,
                        mask: 0,
                        permutations: &[],
                    },
                    slots,
                    numbering: vertex_numbering,
                });
            }
        }
        for prep in &prepared_dims {
            for meta in prep.sub_meta.as_chunks::<SUB_META_STRIDE>().0 {
                let at = |field: usize| meta[field] as usize;
                let k = at(META_K);
                let rows = (prep.orient_mask as usize + 1) * k;
                records.push(DofRecord {
                    source: DofSource::Entity {
                        table: prep.downward,
                        column: at(META_LE),
                        offset: meta[META_EB_OFFSET],
                        shift: meta[META_BIT_SHIFT],
                        mask: prep.orient_mask,
                        permutations: &prep.perm_and_slots[at(META_PERM_BASE)..][..rows],
                    },
                    slots: &prep.perm_and_slots[at(META_SLOT_BASE)..][..k],
                    numbering: Numbering {
                        num_owned: meta[META_EB_NUM_OWNED],
                        owned_base: meta[META_OWNED_DOF_OFFSET],
                        ghost_base: meta[META_GHOST_DOF_OFFSET],
                    },
                });
            }
        }
        if k_int > 0 {
            records.push(DofRecord {
                source: DofSource::Cell,
                slots: &interior_slots,
                numbering: Numbering {
                    num_owned: fit_u32(num_owned_cells)?,
                    owned_base: cell_carrier.owned_dof_offset,
                    ghost_base: cell_carrier.ghost_dof_offset,
                },
            });
        }
        native::dofs::fill_continuous_dofs(
            client,
            &records,
            permutation_info,
            (&dofs, dim),
            signs.as_ref().map(|s| (s, words_per_cell)),
            num_cells,
        )?;
    } else if num_cells > 0 {
        let elem_bytes = dim
            .max(1)
            .checked_mul(size_of::<u32>())
            .ok_or(GridError::TooLarge)?;
        let plan = scalar_plan(client, num_cells, elem_bytes)?;

        // 1. d = 0 (vertices).
        if k_v > 0 {
            // Pad by `k_v + 1` trailing zeros: Mesa lavapipe 25.2.8's AVX-512 JIT runs one
            // predicated exit pass of `for v` (`v == num_verts`) and `for i` (`i == k_v`) with
            // `exec_mask == 0` while lowering uniform `slot_map` loads to unmasked scalar reads.
            vertex_slots.resize((num_verts + 1) * k_v + 1, 0);
            let slot_buf = DeviceBuffer::from_host(client, &vertex_slots)?;
            debug_assert_bindings(client, 3);
            // SAFETY: `num_cells > 0` so `c_safe < num_cells` for every lane; `vertices.data`
            // holds at least `num_cells * vertices.stride` u32s with `num_verts <= vertices.stride`,
            // `slot_buf` holds `(num_verts + 1) * k_v + 1` words (the first `num_verts * k_v`
            // slots each `< dim`, followed by `k_v + 1` sentinel zeros), and `dofs` holds
            // `num_cells * dim` u32s (written only when `c < num_cells`).
            unsafe {
                fill_vertex_dofs_kernel::launch_unchecked(
                    client.as_cubecl().ok_or(UnsupportedBackend("CubeCL"))?,
                    plan.cube_count.clone(),
                    plan.cube_dim,
                    vertices.data.as_cubecl()?.arg(),
                    slot_buf.as_cubecl()?.arg(),
                    dofs.as_cubecl()?.arg(),
                    num_cells_u32,
                    dim_u32,
                    vertices.stride,
                    fit_u32(num_verts)?,
                    fit_u32(k_v)?,
                    fit_u32(vertex_carrier.index_map.num_owned())?,
                    vertex_carrier.owned_dof_offset,
                    vertex_carrier.ghost_dof_offset,
                    plan.items_per_unit,
                );
                tetraloma_device::native_exec::record_cubecl_launch();
            }
        }

        // 2. 1 <= d < tdim (edges / faces).
        let mut dummy_signs: Option<DeviceBuffer<u32>> = None;
        for prep in &mut prepared_dims {
            if prep.num_active_subs == 0 {
                continue;
            }
            let perm_info = permutation_info.ok_or(GridError::SpaceMismatch(
                "missing permutation_info for cell block",
            ))?;
            // Append one zeroed sentinel record to `sub_meta` and one trailing zero to
            // `perm_and_slots`: Mesa lavapipe 25.2.8's AVX-512 JIT runs one predicated exit pass
            // of `for m` (`m == num_active_subs`) and `for i` (`i == k`) with `exec_mask == 0`
            // while lowering uniform storage-buffer loads to unmasked scalar reads; without the
            // zeroed sentinel, `sub_meta[num_active_subs * SUB_META_STRIDE + META_SLOT_BASE]`
            // reads stale bytes from adjacent allocations in CubeCL's memory pool and jumps out of
            // bounds in `perm_and_slots`.
            prep.sub_meta.extend_from_slice(&[0u32; SUB_META_STRIDE]);
            prep.perm_and_slots.push(0);
            let sub_meta_buf = DeviceBuffer::from_host(client, &prep.sub_meta)?;
            let perm_slots_buf = DeviceBuffer::from_host(client, &prep.perm_and_slots)?;
            let (signs_buf, dim_has_signs) = if prep.has_signs {
                let s = signs.as_ref().ok_or(GridError::SpaceMismatch(
                    "signs buffer missing for signed sub-entity dimension",
                ))?;
                (s, true)
            } else {
                let d_buf = match &dummy_signs {
                    Some(b) => b,
                    None => dummy_signs.insert(DeviceBuffer::<u32>::uninit(client, 1)?),
                };
                (d_buf, false)
            };
            debug_assert_bindings(client, 6);
            // SAFETY: `num_cells > 0` so `c_safe < num_cells` for every lane; `prep.downward.data`
            // covers `num_cells * down_stride` with `le < n_sub <= down_stride`, `perm_info` has at
            // least `num_cells` words, `sub_meta_buf` holds `(num_active_subs + 1) * SUB_META_STRIDE`
            // words (trailing zeroed sentinel record), every `slot_base + i` (including `i == k`
            // and the sentinel's `0 + k_prev`) and `perm_base + orient * k + i` lies inside
            // `perm_slots_buf` (with `orient <= orient_mask`), every active slot is `< dim`, `dofs`
            // holds `num_cells * dim` u32s, and when `dim_has_signs` is true `signs_buf` holds
            // `num_cells * signs_stride` u32s with `slot / 32 < signs_stride` (writes guarded by
            // `c < num_cells`).
            unsafe {
                fill_subentity_dofs_kernel::launch_unchecked(
                    client.as_cubecl().ok_or(UnsupportedBackend("CubeCL"))?,
                    plan.cube_count.clone(),
                    plan.cube_dim,
                    prep.downward.data.as_cubecl()?.arg(),
                    perm_info.as_cubecl()?.arg(),
                    sub_meta_buf.as_cubecl()?.arg(),
                    perm_slots_buf.as_cubecl()?.arg(),
                    dofs.as_cubecl()?.arg(),
                    signs_buf.as_cubecl()?.arg(),
                    num_cells_u32,
                    dim_u32,
                    prep.downward.stride,
                    signs_stride,
                    fit_u32(prep.num_active_subs)?,
                    prep.orient_mask,
                    plan.items_per_unit,
                    dim_has_signs,
                );
                tetraloma_device::native_exec::record_cubecl_launch();
            }
        }

        // 3. d = tdim (cell interiors).
        if k_int > 0 {
            // Trailing zero for Mesa lavapipe 25.2.8's `i == k_int` predicated exit pass.
            interior_slots.push(0);
            let slot_buf = DeviceBuffer::from_host(client, &interior_slots)?;
            debug_assert_bindings(client, 2);
            // SAFETY: `num_cells > 0` so `c_safe < num_cells` for every lane; `slot_buf` holds
            // `k_int + 1` words (`k_int` slots each `< dim` plus one trailing sentinel zero), and
            // `dofs` holds `num_cells * dim` u32s (written only when `c < num_cells`).
            unsafe {
                fill_interior_dofs_kernel::launch_unchecked(
                    client.as_cubecl().ok_or(UnsupportedBackend("CubeCL"))?,
                    plan.cube_count.clone(),
                    plan.cube_dim,
                    slot_buf.as_cubecl()?.arg(),
                    dofs.as_cubecl()?.arg(),
                    num_cells_u32,
                    dim_u32,
                    fit_u32(k_int)?,
                    fit_u32(num_owned_cells)?,
                    cell_carrier.owned_dof_offset,
                    cell_carrier.ghost_dof_offset,
                    plan.items_per_unit,
                );
                tetraloma_device::native_exec::record_cubecl_launch();
            }
        }
    }

    Ok(AssembledDofBlock {
        dofs: DeviceStrided {
            data: dofs,
            stride: dim_u32,
        },
        signs: signs.map(|data| DeviceStrided {
            data,
            stride: signs_stride,
        }),
        dense_transforms,
    })
}

#[cfg(test)]
mod tests {
    use tetraloma_dims::CellType;
    use tetraloma_element::{Element, ElementKey, Family, Variant};
    use tetraloma_refcell::NodeFamily;

    use super::*;

    #[test]
    fn compose_subentity_table_classifies_lagrange_n1curl_rt_and_dense() {
        let eq = Variant::Nodal(NodeFamily::Equispaced);
        let leg = Variant::Legendre;

        // P4 Tetrahedron: edges (k = 3) and triangular faces (k = 3) are unsigned permutations.
        let p4 = Element::get(ElementKey {
            family: Family::Lagrange,
            cell: CellType::Tetrahedron,
            degree: 4,
            variant: eq,
        })
        .unwrap();
        let e = compose_subentity_table(&p4, 1, CellType::Interval, 3).unwrap();
        assert!(!e.has_signs && !e.is_dense);
        assert_eq!(e.table, vec![0, 1, 2, 2, 1, 0]);
        let f = compose_subentity_table(&p4, 2, CellType::Triangle, 3).unwrap();
        assert!(!f.has_signs && !f.is_dense && f.table.len() == 24);
        // Pin all 6 valid triangle orientations (M_R^rot M_S^refl) and unused slots 3 and 7:
        // M_S = [0, 2, 1], M_R = [2, 0, 1] -> M_R M_S = [1, 0, 2] != M_S M_R = [2, 1, 0].
        assert_eq!(&f.table[0..3], &[0, 1, 2]); // rot=0, refl=0
        assert_eq!(&f.table[3..6], &[2, 0, 1]); // rot=1, refl=0
        assert_eq!(&f.table[6..9], &[1, 2, 0]); // rot=2, refl=0
        assert_eq!(&f.table[9..12], &[0, 1, 2]); // unused slot 3
        assert_eq!(&f.table[12..15], &[0, 2, 1]); // rot=0, refl=1
        assert_eq!(&f.table[15..18], &[1, 0, 2]); // rot=1, refl=1 (M_R * M_S)
        assert_eq!(&f.table[18..21], &[2, 1, 0]); // rot=2, refl=1 (M_R^2 * M_S)
        assert_eq!(&f.table[21..24], &[0, 1, 2]); // unused slot 7

        // Tet N1curl p = 2: edges are signed permutations (has_signs = true), faces are Dense.
        let tet_curl2 = Element::get(ElementKey {
            family: Family::N1curl,
            cell: CellType::Tetrahedron,
            degree: 2,
            variant: leg,
        })
        .unwrap();
        let e_c = compose_subentity_table(&tet_curl2, 1, CellType::Interval, 2).unwrap();
        assert!(e_c.has_signs && !e_c.is_dense);
        let f_c = compose_subentity_table(&tet_curl2, 2, CellType::Triangle, 2).unwrap();
        assert!(!f_c.has_signs && f_c.is_dense);
        assert_eq!(f_c.table, [0, 1].repeat(8));

        // Tet RT p = 1: triangular faces (k = 1) are signed permutations (reflection negates).
        let tet_rt1 = Element::get(ElementKey {
            family: Family::RaviartThomas,
            cell: CellType::Tetrahedron,
            degree: 1,
            variant: leg,
        })
        .unwrap();
        let f_rt1 = compose_subentity_table(&tet_rt1, 2, CellType::Triangle, 1).unwrap();
        assert!(f_rt1.has_signs && !f_rt1.is_dense);
        // Reflection bit set (slots 4, 5, 6) negates; slots 0, 1, 2 and unused 3, 7 do not.
        for field in 0..8usize {
            let neg = (f_rt1.table[field] >> SIGN_BIT_SHIFT) != 0;
            assert_eq!(neg, matches!(field, 4..=6), "field {field}");
        }

        // Hex N1curl p = 2: edges and quad faces are both signed permutations (not dense).
        let hex_curl2 = Element::get(ElementKey {
            family: Family::N1curl,
            cell: CellType::Hexahedron,
            degree: 2,
            variant: leg,
        })
        .unwrap();
        let e_hc = compose_subentity_table(&hex_curl2, 1, CellType::Interval, 2).unwrap();
        let f_hc = compose_subentity_table(&hex_curl2, 2, CellType::Quadrilateral, 4).unwrap();
        assert!(e_hc.has_signs && !e_hc.is_dense);
        assert!(f_hc.has_signs && !f_hc.is_dense);
    }

    fn check_continuous_transposed_signs<F: tetraloma::Real>(client: &Client) {
        use tetraloma::{Cell3, D3, Mesh};
        use tetraloma_geometry::DeviceGrid;
        use tetraloma_testing::{cube_box, with_permuted_vertices};

        use crate::{Continuity, ElementFamily, FunctionSpace};

        let mut mesh: Mesh<F, D3, D3> =
            with_permuted_vertices(&cube_box(Cell3::Hexahedron, 2, 1), 71)
                .build(client)
                .unwrap();
        mesh.create_entities(1).unwrap();
        mesh.create_entities(2).unwrap();
        let f = ElementFamily {
            family: Family::N1curl,
            degree: 2,
            variant: Variant::Legendre,
            map: None,
        };
        let sp = FunctionSpace::new(&mesh, f, Continuity::Continuous, &[]).unwrap();
        let dm = sp.dofmap(0);
        let tb = sp.transposed(0);
        let (dim, n_cells) = (
            dm.element.dim(),
            mesh.cell_blocks()[0].index_map.num_local(),
        );
        let dofs = dm.dofs.data.to_host().unwrap();
        let signs = dm.signs.as_ref().unwrap();
        let (ss, s_host) = (signs.stride as usize, signs.data.to_host().unwrap());
        let (offsets, cells, slots) = (
            tb.offsets.to_host().unwrap(),
            tb.cells.to_host().unwrap(),
            tb.slots.to_host().unwrap(),
        );
        let mut neg_count = 0usize;
        for dof in 0..sp.index_map().num_local() {
            for idx in offsets[dof] as usize..offsets[dof + 1] as usize {
                let c = cells[idx] as usize;
                let k = (slots[idx] & SLOT_INDEX_MASK) as usize;
                let packed_neg = (slots[idx] >> SIGN_BIT_SHIFT) != 0;
                assert!(c < n_cells && k < dim);
                assert_eq!(dofs[c * dim + k] as usize, dof);
                let want_neg = ((s_host[c * ss + k / 32] >> (k % 32)) & 1) != 0;
                assert_eq!(packed_neg, want_neg);
                if packed_neg {
                    neg_count += 1;
                }
            }
        }
        assert!(neg_count > 0);
    }

    #[test]
    fn continuous_transposed_slots_carry_folded_signs() {
        let client = tetraloma_testing::test_client();
        check_continuous_transposed_signs::<f32>(&client);
        if tetraloma_testing::supports::<f64>(&client) {
            check_continuous_transposed_signs::<f64>(&client);
        }
    }

    #[test]
    fn build_continuous_block_validates_external_buffers_even_when_empty() {
        use tetraloma_device::ServerError;
        use tetraloma_device::testing::{foreign_client, record_backend_launches};
        use tetraloma_parallel::{IndexMap, Serial};
        use tetraloma_testing::{cubecl_cpu_client, test_client};

        let el = Element::get(ElementKey {
            family: Family::Lagrange,
            cell: CellType::Triangle,
            degree: 2,
            variant: Variant::Nodal(NodeFamily::Equispaced),
        })
        .unwrap();

        let selected = test_client();
        let cube = if selected.is_native_cpu() {
            cubecl_cpu_client()
        } else {
            selected
        };
        let native = Client::cpu_with_threads(1).unwrap();
        let native_other = Client::cpu_with_threads(2).unwrap();

        let run_case =
            |client: &Client, v_src: &Client, d_src: &Client, p_src: &Client, num_cells: usize| {
                let v_map = IndexMap::new(&Serial, if num_cells == 0 { 0 } else { 3 }).unwrap();
                let e_map = IndexMap::new(&Serial, if num_cells == 0 { 0 } else { 3 }).unwrap();
                let c_map = IndexMap::new(&Serial, num_cells).unwrap();
                let v_carrier = Carrier {
                    index_map: &v_map,
                    dofs_per_entity: 1,
                    owned_dof_offset: 0,
                    ghost_dof_offset: v_map.num_owned() as u32,
                };
                let e_carrier = Carrier {
                    index_map: &e_map,
                    dofs_per_entity: 1,
                    owned_dof_offset: v_map.num_owned() as u32,
                    ghost_dof_offset: (v_map.num_owned() + e_map.num_owned()) as u32,
                };
                let c_carrier = Carrier {
                    index_map: &c_map,
                    dofs_per_entity: 0,
                    owned_dof_offset: 0,
                    ghost_dof_offset: 0,
                };
                let verts = DeviceStrided {
                    data: DeviceBuffer::<u32>::zeros(v_src, num_cells * 3).unwrap(),
                    stride: 3,
                };
                let down = DeviceStrided {
                    data: DeviceBuffer::<u32>::zeros(d_src, num_cells * 3).unwrap(),
                    stride: 3,
                };
                let perm = DeviceBuffer::<u32>::zeros(p_src, num_cells).unwrap();
                let eb = [EntityBlock {
                    cell: CellType::Interval,
                    index_map: e_map.clone(),
                    vertices: DeviceStrided {
                        data: DeviceBuffer::<u32>::zeros(client, e_map.num_local() * 2).unwrap(),
                        stride: 2,
                    },
                    offset: 0,
                }];
                let sub = [SubEntityDimInput {
                    dim: 1,
                    entity_blocks: &eb,
                    carriers: &[e_carrier],
                    downward: &down,
                }];
                record_backend_launches(|| {
                    build_continuous_block(
                        client,
                        &el,
                        &verts,
                        Some(&perm),
                        num_cells,
                        num_cells,
                        &v_carrier,
                        &sub,
                        &c_carrier,
                    )
                })
            };

        let foreign = foreign_client();
        for num_cells in [0usize, 1usize] {
            for (client, other, is_foreign) in [
                (&native, &cube, false),
                (&cube, &native, false),
                (&cube, &foreign, true),
            ] {
                for which in 0..3 {
                    let v_src = if which == 0 { other } else { client };
                    let d_src = if which == 1 { other } else { client };
                    let p_src = if which == 2 { other } else { client };
                    let (res, counts) = run_case(client, v_src, d_src, p_src, num_cells);
                    if is_foreign {
                        assert!(
                            matches!(
                                res,
                                Err(GridError::Server(ServerError::ForeignHandle { .. }))
                            ),
                            "num_cells={num_cells} which={which}"
                        );
                    } else {
                        assert!(
                            matches!(res, Err(GridError::BackendMismatch)),
                            "num_cells={num_cells} which={which}"
                        );
                    }
                    assert_eq!((counts.native, counts.cubecl), (0, 0));
                }
            }
        }

        // Distinct compatible native clients are accepted, empty or populated.
        let (res_empty, counts) = run_case(&native, &native_other, &native_other, &native_other, 0);
        assert!(res_empty.is_ok());
        assert_eq!((counts.native, counts.cubecl), (0, 0));
        let (res_pop, counts) = run_case(&native, &native_other, &native_other, &native_other, 1);
        assert!(res_pop.is_ok());
        assert!(counts.native > 0 && counts.cubecl == 0, "{counts:?}");
    }
}
