// Design: sections 26 and 29, Listing F2; ADR-0087.
//! Transpose evaluation / basis integration pipeline (`Q → E` `FunctionEval` /
//! `FunctionEvalComplex` transpose kernel → optional `DofTransform(M_cᵀ)` → owned-cell
//! `FunctionAccumulate` → collective `reverse_add` + `zero_ghosts`).

use cubecl::prelude::*;
use tetraloma_device::Client;
use tetraloma_device::DeviceError::UnsupportedBackend;
use tetraloma_device::{
    DeviceBuffer, KernelKind, LaunchPlan, Real, VECTOR_PAD, VectorPolicy, debug_assert_bindings,
};
use tetraloma_dims::{CellType, Dim, TopoDim};
use tetraloma_geometry::{
    DeviceGrid, PointSet, QuadChunk, QuadRule, alloc_chunks, chunk_cells, chunk_pairs_raw, coop,
    detj_block, jacobians_block, policy::Strategy, pseudo_inverse_block, shared_mem,
};
use tetraloma_parallel::{Scatterer, agree};
use tetraloma_topology::{GridError, Result};

#[cfg(test)]
use crate::dof_transform::apply_block_dof_transform;
use crate::dof_transform::{
    TransformDirection, apply_block_dof_transform_with_perm, validate_perm_info,
};
use crate::eval::{
    EvalLayout, EvalMode, effective_map_type, load_flip_bit, load_mat, tab_at,
    validate_eval_chunks, validate_values_chunks,
};
use crate::kernels::accumulate_owned_block_into;
use crate::native::{self, eval::part};
use crate::policy::{DIRECT_MAX_DEGREE, FunctionStrategyFamily, choose, record_launch};
use crate::util::{
    check_parts, fit_u32, reverse_add_agreed, scalar_plan, sync_buffer, zero_ghosts,
};
use crate::{FunctionFields, FunctionSpace, Op};

/// Whether `integrate_basis` needs `detj_block` for `layout`:
/// - `IdentityValue`, `IdentityGrad`, `CovariantValue`: always need `|det J|`.
/// - The 5 Piola modes that divide by `det_s J`: in codimension 0 (`td == gd`) need `sign(det J)`;
///   on codim-1 surfaces (`td == 2, gd == 3`), `|det J| / det_s J = s_c` comes from `flags`; on
///   embedded curves (`td == 1, gd > 1`), `|det J| / det_s J = +1`.
const fn needs_detj_for_integrate(layout: EvalLayout) -> bool {
    !layout.mode.needs_detj() || layout.tdim == layout.gdim
}

/// Live vector count estimate for the transpose kernel (accounts for both `v_phys` (`gd` or `3`)
/// and transformed `v_tilde` (`td`) alongside geometric factor matrices).
const fn integrate_live_vectors(mode: EvalMode, td: usize, gd: usize) -> usize {
    match mode {
        EvalMode::IdentityValue => 3,
        EvalMode::L2PiolaValue | EvalMode::CovariantCurl2d | EvalMode::ContravariantDiv => 4,
        EvalMode::IdentityGrad | EvalMode::CovariantValue => td + gd + td * gd + 2,
        EvalMode::CovariantCurl3d => 3 + 3 + 9 + 3,
        EvalMode::ContravariantValue => td + gd + td * gd + 3,
    }
}

#[cube]
#[allow(clippy::too_many_arguments)]
fn load_abs_detj<F: Float, N: Size>(
    detj: &[Vector<F, N>],
    detj_tile: usize,
    nq: usize,
    q: usize,
    vpt: usize,
    lane: usize,
) -> Vector<F, N> {
    let raw = detj[(detj_tile * nq + q) * vpt + lane];
    let z = Vector::<F, N>::broadcast(F::from_int(0));
    select_many(raw.less_than(&z), -raw, raw)
}

#[cube]
#[allow(clippy::too_many_arguments)]
fn load_raw_det_if_codim0<F: Float, N: Size>(
    detj: &[Vector<F, N>],
    detj_tile: usize,
    nq: usize,
    q: usize,
    vpt: usize,
    lane: usize,
    #[comptime] codim0: bool,
) -> Vector<F, N> {
    if comptime!(codim0) {
        detj[(detj_tile * nq + q) * vpt + lane]
    } else {
        Vector::<F, N>::broadcast(F::from_int(0))
    }
}

#[cube]
#[allow(clippy::too_many_arguments)]
fn apply_det_sign<F: Float, N: Size>(
    val: Vector<F, N>,
    raw_det: Vector<F, N>,
    flip_bit: Vector<u32, N>,
    #[comptime] surface_signed: bool,
    #[comptime] codim0: bool,
) -> Vector<F, N> {
    if comptime!(surface_signed) {
        select_many(
            flip_bit.equal(&Vector::<u32, N>::broadcast(1u32)),
            -val,
            val,
        )
    } else if comptime!(codim0) {
        select_many(
            raw_det.less_than(&Vector::<F, N>::broadcast(F::from_int(0))),
            -val,
            val,
        )
    } else {
        val
    }
}

#[cube]
#[allow(clippy::too_many_arguments)]
fn load_v_vec<F: Float, N: Size>(
    values: &[Vector<F, N>],
    v_bc_part: usize,
    vpt: usize,
    lane: usize,
    #[comptime] op_vs: usize,
    #[comptime] parts: usize,
) -> Array<Vector<F, N>> {
    let mut v = Array::<Vector<F, N>>::new(op_vs);
    #[unroll]
    for g in 0..op_vs {
        v[g] = values[(v_bc_part + g * parts) * vpt + lane];
    }
    v
}

/// Computes `|det J| · (K v)` where `K` is column-major `TD × GD` (`K[t, g] = m[g * td + t]`).
#[cube]
fn apply_k_scaled<F: Float, N: Size>(
    m: &Array<Vector<F, N>>,
    v_phys: &Array<Vector<F, N>>,
    abs_detj: Vector<F, N>,
    #[comptime] td: usize,
    #[comptime] gd: usize,
) -> Array<Vector<F, N>> {
    let mut out = Array::<Vector<F, N>>::new(td);
    #[unroll]
    for t in 0..td {
        let mut s = m[t] * v_phys[0];
        #[unroll]
        for g in 1..gd {
            s += m[g * td + t] * v_phys[g];
        }
        out[t] = abs_detj * s;
    }
    out
}

/// Computes `σ · (Jᵀ v)` where `J` is column-major `GD × TD` (`J[g, t] = m[t * gd + g]`).
#[cube]
#[allow(clippy::too_many_arguments)]
fn apply_jt_signed<F: Float, N: Size>(
    m: &Array<Vector<F, N>>,
    v_phys: &Array<Vector<F, N>>,
    raw_det: Vector<F, N>,
    flip_bit: Vector<u32, N>,
    #[comptime] td: usize,
    #[comptime] gd: usize,
    #[comptime] surface_signed: bool,
    #[comptime] codim0: bool,
) -> Array<Vector<F, N>> {
    let mut out = Array::<Vector<F, N>>::new(td);
    #[unroll]
    for t in 0..td {
        let mut s = m[t * gd] * v_phys[0];
        #[unroll]
        for g in 1..gd {
            s += m[t * gd + g] * v_phys[g];
        }
        out[t] = apply_det_sign::<F, N>(s, raw_det, flip_bit, surface_signed, codim0);
    }
    out
}

/// Stores `term` at `q == 0` or accumulates `e_chunk[e_idx] += term` for `q > 0`, guarded by
/// `active` (C16-safe: no literal `0.0`; C27-safe: `k` clamped to `last_k`).
#[cube]
#[allow(clippy::too_many_arguments)]
fn store_or_add_e<F: Float, N: Size>(
    e_chunk: &mut [Vector<F, N>],
    k: usize,
    last_k: u32,
    w: usize,
    width: usize,
    e_str: usize,
    e_off: usize,
    v: usize,
    term: Vector<F, N>,
    q: usize,
    active: bool,
) {
    let k_safe = min(k as u32, last_k) as usize;
    let e_idx = (k_safe * width + w) * e_str + e_off + v;
    if active {
        if q == 0usize {
            e_chunk[e_idx] = term;
        } else {
            let prev = e_chunk[e_idx];
            e_chunk[e_idx] = prev + term;
        }
    }
}

/// Scalar transpose scatter `e_k += v_tilde * w_tab[q_base + k]` over `k in 0..dim`.
#[cube]
#[allow(clippy::too_many_arguments)]
fn scatter_scalar<F: Float, N: Size>(
    e_chunk: &mut [Vector<F, N>],
    w_tab: &[F],
    v_tilde: Vector<F, N>,
    q_base: usize,
    dim_u: usize,
    last_k: u32,
    last_tab: u32,
    w: usize,
    width: usize,
    e_str: usize,
    e_off: usize,
    v: usize,
    q: usize,
    active: bool,
    #[comptime] direct_dim: usize,
) {
    if comptime!(direct_dim > 0) {
        #[unroll]
        for k in 0..direct_dim {
            let term =
                v_tilde * Vector::<F, N>::broadcast(tab_at::<F>(w_tab, q_base + k, last_tab));
            store_or_add_e::<F, N>(
                e_chunk, k, last_k, w, width, e_str, e_off, v, term, q, active,
            );
        }
    } else {
        for k in 0..dim_u {
            let term =
                v_tilde * Vector::<F, N>::broadcast(tab_at::<F>(w_tab, q_base + k, last_tab));
            store_or_add_e::<F, N>(
                e_chunk, k, last_k, w, width, e_str, e_off, v, term, q, active,
            );
        }
    }
}

/// Reference gradient transpose scatter `e_k += Σ_t v_tilde[t] * ∂_t φ_k`.
#[cube]
#[allow(clippy::too_many_arguments)]
fn scatter_ref_grad<F: Float, N: Size>(
    e_chunk: &mut [Vector<F, N>],
    w_tab: &[F],
    v_tilde: &Array<Vector<F, N>>,
    q_base: usize,
    d_stride: usize,
    dim_u: usize,
    last_k: u32,
    last_tab: u32,
    w: usize,
    width: usize,
    e_str: usize,
    e_off: usize,
    v: usize,
    q: usize,
    active: bool,
    #[comptime] td: usize,
    #[comptime] direct_dim: usize,
) {
    if comptime!(direct_dim > 0) {
        #[unroll]
        for k in 0..direct_dim {
            let mut term = v_tilde[0]
                * Vector::<F, N>::broadcast(tab_at::<F>(w_tab, d_stride + q_base + k, last_tab));
            #[unroll]
            for t in 1..td {
                term += v_tilde[t]
                    * Vector::<F, N>::broadcast(tab_at::<F>(
                        w_tab,
                        (1 + t) * d_stride + q_base + k,
                        last_tab,
                    ));
            }
            store_or_add_e::<F, N>(
                e_chunk, k, last_k, w, width, e_str, e_off, v, term, q, active,
            );
        }
    } else {
        for k in 0..dim_u {
            let mut term = v_tilde[0]
                * Vector::<F, N>::broadcast(tab_at::<F>(w_tab, d_stride + q_base + k, last_tab));
            #[unroll]
            for t in 1..td {
                term += v_tilde[t]
                    * Vector::<F, N>::broadcast(tab_at::<F>(
                        w_tab,
                        (1 + t) * d_stride + q_base + k,
                        last_tab,
                    ));
            }
            store_or_add_e::<F, N>(
                e_chunk, k, last_k, w, width, e_str, e_off, v, term, q, active,
            );
        }
    }
}

/// Vector-valued reference transpose scatter `e_k += Σ_t v_tilde[t] * φ_{k,t}`.
#[cube]
#[allow(clippy::too_many_arguments)]
fn scatter_vec_val<F: Float, N: Size>(
    e_chunk: &mut [Vector<F, N>],
    w_tab: &[F],
    v_tilde: &Array<Vector<F, N>>,
    q_base: usize,
    dim_u: usize,
    last_k: u32,
    last_tab: u32,
    w: usize,
    width: usize,
    e_str: usize,
    e_off: usize,
    v: usize,
    q: usize,
    active: bool,
    #[comptime] td: usize,
    #[comptime] direct_dim: usize,
) {
    if comptime!(direct_dim > 0) {
        #[unroll]
        for k in 0..direct_dim {
            let tk = q_base + comptime!(k * td);
            let mut term = v_tilde[0] * Vector::<F, N>::broadcast(tab_at::<F>(w_tab, tk, last_tab));
            #[unroll]
            for t in 1..td {
                term +=
                    v_tilde[t] * Vector::<F, N>::broadcast(tab_at::<F>(w_tab, tk + t, last_tab));
            }
            store_or_add_e::<F, N>(
                e_chunk, k, last_k, w, width, e_str, e_off, v, term, q, active,
            );
        }
    } else {
        for k in 0..dim_u {
            let tk = q_base + k * td;
            let mut term = v_tilde[0] * Vector::<F, N>::broadcast(tab_at::<F>(w_tab, tk, last_tab));
            #[unroll]
            for t in 1..td {
                term +=
                    v_tilde[t] * Vector::<F, N>::broadcast(tab_at::<F>(w_tab, tk + t, last_tab));
            }
            store_or_add_e::<F, N>(
                e_chunk, k, last_k, w, width, e_str, e_off, v, term, q, active,
            );
        }
    }
}

/// 2D / surface curl transpose scatter `e_k += v_tilde * (∂_0 φ_{k,1} - ∂_1 φ_{k,0})`.
#[cube]
#[allow(clippy::too_many_arguments)]
fn scatter_curl_2d<F: Float, N: Size>(
    e_chunk: &mut [Vector<F, N>],
    w_tab: &[F],
    v_tilde: Vector<F, N>,
    d1: usize,
    d2: usize,
    dim_u: usize,
    last_k: u32,
    last_tab: u32,
    w: usize,
    width: usize,
    e_str: usize,
    e_off: usize,
    v: usize,
    q: usize,
    active: bool,
    #[comptime] direct_dim: usize,
) {
    if comptime!(direct_dim > 0) {
        #[unroll]
        for k in 0..direct_dim {
            let k2 = comptime!(k * 2usize);
            let wk = tab_at::<F>(w_tab, d1 + k2 + 1usize, last_tab)
                - tab_at::<F>(w_tab, d2 + k2, last_tab);
            let term = v_tilde * Vector::<F, N>::broadcast(wk);
            store_or_add_e::<F, N>(
                e_chunk, k, last_k, w, width, e_str, e_off, v, term, q, active,
            );
        }
    } else {
        for k in 0..dim_u {
            let k2 = k * 2usize;
            let wk = tab_at::<F>(w_tab, d1 + k2 + 1usize, last_tab)
                - tab_at::<F>(w_tab, d2 + k2, last_tab);
            let term = v_tilde * Vector::<F, N>::broadcast(wk);
            store_or_add_e::<F, N>(
                e_chunk, k, last_k, w, width, e_str, e_off, v, term, q, active,
            );
        }
    }
}

/// 3D curl transpose scatter `e_k += v_tilde · (∇̂ × φ_k)`.
#[cube]
#[allow(clippy::too_many_arguments)]
fn scatter_curl_3d<F: Float, N: Size>(
    e_chunk: &mut [Vector<F, N>],
    w_tab: &[F],
    v_tilde: &Array<Vector<F, N>>,
    d1: usize,
    d2: usize,
    d3: usize,
    dim_u: usize,
    last_k: u32,
    last_tab: u32,
    w: usize,
    width: usize,
    e_str: usize,
    e_off: usize,
    v: usize,
    q: usize,
    active: bool,
    #[comptime] direct_dim: usize,
) {
    if comptime!(direct_dim > 0) {
        #[unroll]
        for k in 0..direct_dim {
            let k3 = comptime!(k * 3usize);
            let c0 = tab_at::<F>(w_tab, d2 + k3 + 2usize, last_tab)
                - tab_at::<F>(w_tab, d3 + k3 + 1usize, last_tab);
            let c1 = tab_at::<F>(w_tab, d3 + k3, last_tab)
                - tab_at::<F>(w_tab, d1 + k3 + 2usize, last_tab);
            let c2 = tab_at::<F>(w_tab, d1 + k3 + 1usize, last_tab)
                - tab_at::<F>(w_tab, d2 + k3, last_tab);
            let mut term = v_tilde[0] * Vector::<F, N>::broadcast(c0);
            term += v_tilde[1] * Vector::<F, N>::broadcast(c1);
            term += v_tilde[2] * Vector::<F, N>::broadcast(c2);
            store_or_add_e::<F, N>(
                e_chunk, k, last_k, w, width, e_str, e_off, v, term, q, active,
            );
        }
    } else {
        for k in 0..dim_u {
            let k3 = k * 3usize;
            let c0 = tab_at::<F>(w_tab, d2 + k3 + 2usize, last_tab)
                - tab_at::<F>(w_tab, d3 + k3 + 1usize, last_tab);
            let c1 = tab_at::<F>(w_tab, d3 + k3, last_tab)
                - tab_at::<F>(w_tab, d1 + k3 + 2usize, last_tab);
            let c2 = tab_at::<F>(w_tab, d1 + k3 + 1usize, last_tab)
                - tab_at::<F>(w_tab, d2 + k3, last_tab);
            let mut term = v_tilde[0] * Vector::<F, N>::broadcast(c0);
            term += v_tilde[1] * Vector::<F, N>::broadcast(c1);
            term += v_tilde[2] * Vector::<F, N>::broadcast(c2);
            store_or_add_e::<F, N>(
                e_chunk, k, last_k, w, width, e_str, e_off, v, term, q, active,
            );
        }
    }
}

/// Divergence transpose scatter `e_k += v_tilde * Σ_t ∂_t φ_{k,t}`.
#[cube]
#[allow(clippy::too_many_arguments)]
fn scatter_div<F: Float, N: Size>(
    e_chunk: &mut [Vector<F, N>],
    w_tab: &[F],
    v_tilde: Vector<F, N>,
    q_base: usize,
    d_stride: usize,
    dim_u: usize,
    last_k: u32,
    last_tab: u32,
    w: usize,
    width: usize,
    e_str: usize,
    e_off: usize,
    v: usize,
    q: usize,
    active: bool,
    #[comptime] td: usize,
    #[comptime] direct_dim: usize,
) {
    if comptime!(direct_dim > 0) {
        #[unroll]
        for k in 0..direct_dim {
            let tk = q_base + comptime!(k * td);
            let mut wk = tab_at::<F>(w_tab, d_stride + tk, last_tab);
            #[unroll]
            for t in 1..td {
                wk += tab_at::<F>(w_tab, (1 + t) * d_stride + tk + t, last_tab);
            }
            let term = v_tilde * Vector::<F, N>::broadcast(wk);
            store_or_add_e::<F, N>(
                e_chunk, k, last_k, w, width, e_str, e_off, v, term, q, active,
            );
        }
    } else {
        for k in 0..dim_u {
            let tk = q_base + k * td;
            let mut wk = tab_at::<F>(w_tab, d_stride + tk, last_tab);
            #[unroll]
            for t in 1..td {
                wk += tab_at::<F>(w_tab, (1 + t) * d_stride + tk + t, last_tab);
            }
            let term = v_tilde * Vector::<F, N>::broadcast(wk);
            store_or_add_e::<F, N>(
                e_chunk, k, last_k, w, width, e_str, e_off, v, term, q, active,
            );
        }
    }
}

/// Shared transpose body for `loops` (global `w_tab`, `direct_dim = 0`), `shared` (shared-memory
/// `w_tab`, `direct_dim = 0`), and `direct` (global `w_tab`, comptime unrolled
/// `direct_dim = dim > 0`).
/// At most 6 buffers: `values`, `w_tab`, `mat` (`J` or `K`), `detj`, `flags`, `e_chunk`.
/// C16-safe: no float constant `0`/`1` enters arithmetic (sums initialise from `q = 0`/`g = 0`/
/// `t = 0`; `F::from_int(0)` is used only for sign comparison `< 0`).
/// C27-safe: inactive lanes clamp `v` to `0`, `q` and `w` clamp to valid ranges, all inner loops
/// stay in uniform control flow, `w_tab` reads clamp to `last_tab`, `k` clamps to `last_k`, and
/// only `e_chunk` updates are guarded by `if active`.
#[cube]
#[allow(clippy::too_many_arguments)]
pub(crate) fn function_integrate_body<F: Float, N: Size>(
    values: &[Vector<F, N>],
    w_tab: &[F],
    mat: &[Vector<F, N>],
    detj: &[Vector<F, N>],
    flags: &[u32],
    e_chunk: &mut [Vector<F, N>],
    e_offset: u32,
    e_stride: u32,
    val_first_tile: u32,
    mat_first_tile: u32,
    detj_first_tile: u32,
    first_cell: u32,
    last_cell: u32,
    last_tab: u32,
    dim: u32,
    num_points: u32,
    block_size: u32,
    num_vectors: u32,
    items_per_unit: u32,
    #[comptime] l: EvalLayout,
    #[comptime] direct_dim: usize,
) {
    let vpt = comptime!(l.tile) / N::value();
    let td = comptime!(l.tdim);
    let gd = comptime!(l.gdim);
    let parts = comptime!(l.parts);
    let op_vs = comptime!(l.mode.op_val_size(l.gdim));
    let ref_vs = comptime!(l.ref_vs());
    let mat_len = comptime!(l.tdim * l.gdim);
    let surface_signed = comptime!(l.surface_signed());
    let codim0 = comptime!(l.tdim == l.gdim);

    let dim_u = dim as usize;
    let last_k = dim - 1u32;
    let nq = num_points as usize;
    let last_q = num_points - 1u32;
    let bs_u = block_size as usize;
    let width = bs_u * parts;
    let last_w = (width as u32) - 1u32;
    let val_comps = bs_u * op_vs * parts;
    let e_off = e_offset as usize;
    let e_str = e_stride as usize;
    let d_stride = nq * dim_u * ref_vs;

    let first = ABSOLUTE_POS * items_per_unit as usize;
    for it in 0..items_per_unit as usize {
        let v_raw = first + it;
        let active = v_raw < num_vectors as usize;
        let v = select(active, v_raw as u32, 0u32) as usize;
        // `v - (v / vpt) * vpt` avoids CubeCL's `x % 1` folding bug (C3).
        let local_tile = v / vpt;
        let lane = v - local_tile * vpt;
        let val_tile = val_first_tile as usize + local_tile;
        let mat_tile = mat_first_tile as usize + local_tile;
        let detj_tile = detj_first_tile as usize + local_tile;
        let flip_bit = if comptime!(surface_signed) {
            load_flip_bit::<N>(flags, first_cell, last_cell, v)
        } else {
            Vector::<u32, N>::broadcast(0u32)
        };

        for q in 0..nq {
            let q_safe = min(q as u32, last_q) as usize;
            let val_base = (val_tile * nq + q_safe) * val_comps;
            match comptime!(l.mode) {
                EvalMode::IdentityValue => {
                    let abs_detj = load_abs_detj::<F, N>(detj, detj_tile, nq, q_safe, vpt, lane);
                    let q_base = q_safe * dim_u;
                    for w in 0..width {
                        let w_safe = min(w as u32, last_w) as usize;
                        let v_tilde = values[(val_base + w_safe) * vpt + lane] * abs_detj;
                        scatter_scalar::<F, N>(
                            e_chunk, w_tab, v_tilde, q_base, dim_u, last_k, last_tab, w_safe,
                            width, e_str, e_off, v, q, active, direct_dim,
                        );
                    }
                }
                EvalMode::L2PiolaValue => {
                    let raw_det = load_raw_det_if_codim0::<F, N>(
                        detj, detj_tile, nq, q_safe, vpt, lane, codim0,
                    );
                    let q_base = q_safe * dim_u;
                    for w in 0..width {
                        let w_safe = min(w as u32, last_w) as usize;
                        let v_tilde = apply_det_sign::<F, N>(
                            values[(val_base + w_safe) * vpt + lane],
                            raw_det,
                            flip_bit,
                            surface_signed,
                            codim0,
                        );
                        scatter_scalar::<F, N>(
                            e_chunk, w_tab, v_tilde, q_base, dim_u, last_k, last_tab, w_safe,
                            width, e_str, e_off, v, q, active, direct_dim,
                        );
                    }
                }
                EvalMode::IdentityGrad => {
                    let m = load_mat::<F, N>(mat, mat_tile, nq, q_safe, vpt, lane, mat_len);
                    let abs_detj = load_abs_detj::<F, N>(detj, detj_tile, nq, q_safe, vpt, lane);
                    let q_base = q_safe * dim_u;
                    for w in 0..width {
                        let w_safe = min(w as u32, last_w) as usize;
                        let v_bc_part = if comptime!(parts == 1) {
                            val_base + w_safe * gd
                        } else {
                            val_base + (w_safe >> 1) * (gd * 2usize) + (w_safe & 1usize)
                        };
                        let v_phys = load_v_vec::<F, N>(values, v_bc_part, vpt, lane, gd, parts);
                        let v_tilde = apply_k_scaled::<F, N>(&m, &v_phys, abs_detj, td, gd);
                        scatter_ref_grad::<F, N>(
                            e_chunk, w_tab, &v_tilde, q_base, d_stride, dim_u, last_k, last_tab,
                            w_safe, width, e_str, e_off, v, q, active, td, direct_dim,
                        );
                    }
                }
                EvalMode::CovariantValue => {
                    let m = load_mat::<F, N>(mat, mat_tile, nq, q_safe, vpt, lane, mat_len);
                    let abs_detj = load_abs_detj::<F, N>(detj, detj_tile, nq, q_safe, vpt, lane);
                    let q_base = q_safe * dim_u * td;
                    for w in 0..width {
                        let w_safe = min(w as u32, last_w) as usize;
                        let v_bc_part = if comptime!(parts == 1) {
                            val_base + w_safe * gd
                        } else {
                            val_base + (w_safe >> 1) * (gd * 2usize) + (w_safe & 1usize)
                        };
                        let v_phys = load_v_vec::<F, N>(values, v_bc_part, vpt, lane, gd, parts);
                        let v_tilde = apply_k_scaled::<F, N>(&m, &v_phys, abs_detj, td, gd);
                        scatter_vec_val::<F, N>(
                            e_chunk, w_tab, &v_tilde, q_base, dim_u, last_k, last_tab, w_safe,
                            width, e_str, e_off, v, q, active, td, direct_dim,
                        );
                    }
                }
                EvalMode::CovariantCurl2d => {
                    let raw_det = load_raw_det_if_codim0::<F, N>(
                        detj, detj_tile, nq, q_safe, vpt, lane, codim0,
                    );
                    let q_off = q_safe * dim_u * 2usize;
                    let d1 = d_stride + q_off;
                    let d2 = 2usize * d_stride + q_off;
                    for w in 0..width {
                        let w_safe = min(w as u32, last_w) as usize;
                        let v_tilde = apply_det_sign::<F, N>(
                            values[(val_base + w_safe) * vpt + lane],
                            raw_det,
                            flip_bit,
                            surface_signed,
                            codim0,
                        );
                        scatter_curl_2d::<F, N>(
                            e_chunk, w_tab, v_tilde, d1, d2, dim_u, last_k, last_tab, w_safe,
                            width, e_str, e_off, v, q, active, direct_dim,
                        );
                    }
                }
                EvalMode::CovariantCurl3d => {
                    let m = load_mat::<F, N>(mat, mat_tile, nq, q_safe, vpt, lane, mat_len);
                    let raw_det = load_raw_det_if_codim0::<F, N>(
                        detj, detj_tile, nq, q_safe, vpt, lane, codim0,
                    );
                    let q_off = q_safe * dim_u * 3usize;
                    let d1 = d_stride + q_off;
                    let d2 = 2usize * d_stride + q_off;
                    let d3 = 3usize * d_stride + q_off;
                    for w in 0..width {
                        let w_safe = min(w as u32, last_w) as usize;
                        let v_bc_part = if comptime!(parts == 1) {
                            val_base + w_safe * 3usize
                        } else {
                            val_base + (w_safe >> 1) * 6usize + (w_safe & 1usize)
                        };
                        let v_phys =
                            load_v_vec::<F, N>(values, v_bc_part, vpt, lane, 3usize, parts);
                        let v_tilde = apply_jt_signed::<F, N>(
                            &m,
                            &v_phys,
                            raw_det,
                            flip_bit,
                            3usize,
                            3usize,
                            surface_signed,
                            codim0,
                        );
                        scatter_curl_3d::<F, N>(
                            e_chunk, w_tab, &v_tilde, d1, d2, d3, dim_u, last_k, last_tab, w_safe,
                            width, e_str, e_off, v, q, active, direct_dim,
                        );
                    }
                }
                EvalMode::ContravariantValue => {
                    let m = load_mat::<F, N>(mat, mat_tile, nq, q_safe, vpt, lane, mat_len);
                    let raw_det = load_raw_det_if_codim0::<F, N>(
                        detj, detj_tile, nq, q_safe, vpt, lane, codim0,
                    );
                    let q_base = q_safe * dim_u * td;
                    for w in 0..width {
                        let w_safe = min(w as u32, last_w) as usize;
                        let v_bc_part = if comptime!(parts == 1) {
                            val_base + w_safe * gd
                        } else {
                            val_base + (w_safe >> 1) * (gd * 2usize) + (w_safe & 1usize)
                        };
                        let v_phys = load_v_vec::<F, N>(values, v_bc_part, vpt, lane, gd, parts);
                        let v_tilde = apply_jt_signed::<F, N>(
                            &m,
                            &v_phys,
                            raw_det,
                            flip_bit,
                            td,
                            gd,
                            surface_signed,
                            codim0,
                        );
                        scatter_vec_val::<F, N>(
                            e_chunk, w_tab, &v_tilde, q_base, dim_u, last_k, last_tab, w_safe,
                            width, e_str, e_off, v, q, active, td, direct_dim,
                        );
                    }
                }
                EvalMode::ContravariantDiv => {
                    let raw_det = load_raw_det_if_codim0::<F, N>(
                        detj, detj_tile, nq, q_safe, vpt, lane, codim0,
                    );
                    let q_base = q_safe * dim_u * td;
                    for w in 0..width {
                        let w_safe = min(w as u32, last_w) as usize;
                        let v_tilde = apply_det_sign::<F, N>(
                            values[(val_base + w_safe) * vpt + lane],
                            raw_det,
                            flip_bit,
                            surface_signed,
                            codim0,
                        );
                        scatter_div::<F, N>(
                            e_chunk, w_tab, v_tilde, q_base, d_stride, dim_u, last_k, last_tab,
                            w_safe, width, e_str, e_off, v, q, active, td, direct_dim,
                        );
                    }
                }
            }
        }
    }
}

/// `loops` strategy transpose kernel for `FunctionEval` (`parts = 1`) and `FunctionEvalComplex`
/// (`parts = 2`).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn function_integrate_loops_kernel<F: Float, N: Size>(
    values: &[Vector<F, N>],
    w_tab: &[F],
    mat: &[Vector<F, N>],
    detj: &[Vector<F, N>],
    flags: &[u32],
    e_chunk: &mut [Vector<F, N>],
    e_offset: u32,
    e_stride: u32,
    val_first_tile: u32,
    mat_first_tile: u32,
    detj_first_tile: u32,
    first_cell: u32,
    last_cell: u32,
    last_tab: u32,
    dim: u32,
    num_points: u32,
    block_size: u32,
    num_vectors: u32,
    items_per_unit: u32,
    #[comptime] l: EvalLayout,
) {
    function_integrate_body::<F, N>(
        values,
        w_tab,
        mat,
        detj,
        flags,
        e_chunk,
        e_offset,
        e_stride,
        val_first_tile,
        mat_first_tile,
        detj_first_tile,
        first_cell,
        last_cell,
        last_tab,
        dim,
        num_points,
        block_size,
        num_vectors,
        items_per_unit,
        l,
        0usize,
    );
}

/// `direct` strategy (`p <= 4`) transpose kernel for `FunctionEval` (`parts = 1`) and
/// `FunctionEvalComplex` (`parts = 2`): unrolls `0..dim` at compile time. At most 6 buffers.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn function_integrate_direct_kernel<F: Float, N: Size>(
    values: &[Vector<F, N>],
    w_tab: &[F],
    mat: &[Vector<F, N>],
    detj: &[Vector<F, N>],
    flags: &[u32],
    e_chunk: &mut [Vector<F, N>],
    e_offset: u32,
    e_stride: u32,
    val_first_tile: u32,
    mat_first_tile: u32,
    detj_first_tile: u32,
    first_cell: u32,
    last_cell: u32,
    last_tab: u32,
    num_points: u32,
    block_size: u32,
    num_vectors: u32,
    items_per_unit: u32,
    #[comptime] l: EvalLayout,
    #[comptime] dim: usize,
) {
    function_integrate_body::<F, N>(
        values,
        w_tab,
        mat,
        detj,
        flags,
        e_chunk,
        e_offset,
        e_stride,
        val_first_tile,
        mat_first_tile,
        detj_first_tile,
        first_cell,
        last_cell,
        last_tab,
        comptime!(dim as u32),
        num_points,
        block_size,
        num_vectors,
        items_per_unit,
        l,
        dim,
    );
}

/// `shared` strategy transpose kernel for `FunctionEval` (`parts = 1`) and `FunctionEvalComplex`
/// (`parts = 2`): stages `w_tab[..tab_len]` in shared memory once per cube via
/// [`shared_mem::stage`], then runs [`function_integrate_body`]. At most 6 buffers.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn function_integrate_shared_kernel<F: Float, N: Size>(
    values: &[Vector<F, N>],
    w_tab: &[F],
    mat: &[Vector<F, N>],
    detj: &[Vector<F, N>],
    flags: &[u32],
    e_chunk: &mut [Vector<F, N>],
    e_offset: u32,
    e_stride: u32,
    val_first_tile: u32,
    mat_first_tile: u32,
    detj_first_tile: u32,
    first_cell: u32,
    last_cell: u32,
    tab_len: u32,
    last_tab: u32,
    dim: u32,
    num_points: u32,
    block_size: u32,
    num_vectors: u32,
    items_per_unit: u32,
    #[comptime] l: EvalLayout,
    #[comptime] shared_cap: usize,
) {
    let staged = shared_mem::stage::<F>(w_tab, tab_len, shared_cap);
    function_integrate_body::<F, N>(
        values,
        &staged,
        mat,
        detj,
        flags,
        e_chunk,
        e_offset,
        e_stride,
        val_first_tile,
        mat_first_tile,
        detj_first_tile,
        first_cell,
        last_cell,
        last_tab,
        dim,
        num_points,
        block_size,
        num_vectors,
        items_per_unit,
        l,
        0usize,
    );
}

/// Evaluates one quadrature-point contribution to `(k_safe, w_safe)` for the transpose
/// `cooperative` strategy (C16-safe; C27-safe clamping of `q` to `last_q` and `w_tab` to
/// `last_tab`).
#[cube]
#[allow(clippy::too_many_arguments)]
fn integrate_coop_term<F: Float, N: Size>(
    values: &[Vector<F, N>],
    w_tab: &[F],
    mat: &[Vector<F, N>],
    detj: &[Vector<F, N>],
    flip_bit: Vector<u32, N>,
    val_tile: usize,
    mat_tile: usize,
    detj_tile: usize,
    vpt: usize,
    lane: usize,
    q_raw: usize,
    last_q: u32,
    nq: usize,
    dim_u: usize,
    d_stride: usize,
    val_comps: usize,
    k_safe: usize,
    w_safe: usize,
    last_tab: u32,
    #[comptime] l: EvalLayout,
) -> Vector<F, N> {
    let td = comptime!(l.tdim);
    let gd = comptime!(l.gdim);
    let parts = comptime!(l.parts);
    let op_vs = comptime!(l.mode.op_val_size(l.gdim));
    let mat_len = comptime!(l.tdim * l.gdim);
    let surface_signed = comptime!(l.surface_signed());
    let codim0 = comptime!(l.tdim == l.gdim);

    let q_safe = min(q_raw as u32, last_q) as usize;
    let val_base = (val_tile * nq + q_safe) * val_comps;

    match comptime!(l.mode) {
        EvalMode::IdentityValue => {
            let abs_detj = load_abs_detj::<F, N>(detj, detj_tile, nq, q_safe, vpt, lane);
            let v_tilde = values[(val_base + w_safe) * vpt + lane] * abs_detj;
            v_tilde
                * Vector::<F, N>::broadcast(tab_at::<F>(w_tab, q_safe * dim_u + k_safe, last_tab))
        }
        EvalMode::L2PiolaValue => {
            let raw_det =
                load_raw_det_if_codim0::<F, N>(detj, detj_tile, nq, q_safe, vpt, lane, codim0);
            let v_tilde = apply_det_sign::<F, N>(
                values[(val_base + w_safe) * vpt + lane],
                raw_det,
                flip_bit,
                surface_signed,
                codim0,
            );
            v_tilde
                * Vector::<F, N>::broadcast(tab_at::<F>(w_tab, q_safe * dim_u + k_safe, last_tab))
        }
        EvalMode::IdentityGrad => {
            let m = load_mat::<F, N>(mat, mat_tile, nq, q_safe, vpt, lane, mat_len);
            let abs_detj = load_abs_detj::<F, N>(detj, detj_tile, nq, q_safe, vpt, lane);
            let v_bc_part = if comptime!(parts == 1) {
                val_base + w_safe * op_vs
            } else {
                val_base + (w_safe >> 1) * (op_vs * 2usize) + (w_safe & 1usize)
            };
            let v_phys = load_v_vec::<F, N>(values, v_bc_part, vpt, lane, gd, parts);
            let v_tilde = apply_k_scaled::<F, N>(&m, &v_phys, abs_detj, td, gd);
            let qk = q_safe * dim_u + k_safe;
            let mut term =
                v_tilde[0] * Vector::<F, N>::broadcast(tab_at::<F>(w_tab, d_stride + qk, last_tab));
            #[unroll]
            for t in 1..td {
                term += v_tilde[t]
                    * Vector::<F, N>::broadcast(tab_at::<F>(
                        w_tab,
                        (1 + t) * d_stride + qk,
                        last_tab,
                    ));
            }
            term
        }
        EvalMode::CovariantValue => {
            let m = load_mat::<F, N>(mat, mat_tile, nq, q_safe, vpt, lane, mat_len);
            let abs_detj = load_abs_detj::<F, N>(detj, detj_tile, nq, q_safe, vpt, lane);
            let v_bc_part = if comptime!(parts == 1) {
                val_base + w_safe * op_vs
            } else {
                val_base + (w_safe >> 1) * (op_vs * 2usize) + (w_safe & 1usize)
            };
            let v_phys = load_v_vec::<F, N>(values, v_bc_part, vpt, lane, gd, parts);
            let v_tilde = apply_k_scaled::<F, N>(&m, &v_phys, abs_detj, td, gd);
            let tk = (q_safe * dim_u + k_safe) * td;
            let mut term = v_tilde[0] * Vector::<F, N>::broadcast(tab_at::<F>(w_tab, tk, last_tab));
            #[unroll]
            for t in 1..td {
                term +=
                    v_tilde[t] * Vector::<F, N>::broadcast(tab_at::<F>(w_tab, tk + t, last_tab));
            }
            term
        }
        EvalMode::CovariantCurl2d => {
            let raw_det =
                load_raw_det_if_codim0::<F, N>(detj, detj_tile, nq, q_safe, vpt, lane, codim0);
            let v_tilde = apply_det_sign::<F, N>(
                values[(val_base + w_safe) * vpt + lane],
                raw_det,
                flip_bit,
                surface_signed,
                codim0,
            );
            let qk2 = (q_safe * dim_u + k_safe) * 2usize;
            let wk = tab_at::<F>(w_tab, d_stride + qk2 + 1usize, last_tab)
                - tab_at::<F>(w_tab, 2usize * d_stride + qk2, last_tab);
            v_tilde * Vector::<F, N>::broadcast(wk)
        }
        EvalMode::CovariantCurl3d => {
            let m = load_mat::<F, N>(mat, mat_tile, nq, q_safe, vpt, lane, mat_len);
            let raw_det =
                load_raw_det_if_codim0::<F, N>(detj, detj_tile, nq, q_safe, vpt, lane, codim0);
            let v_bc_part = if comptime!(parts == 1) {
                val_base + w_safe * 3usize
            } else {
                val_base + (w_safe >> 1) * 6usize + (w_safe & 1usize)
            };
            let v_phys = load_v_vec::<F, N>(values, v_bc_part, vpt, lane, 3usize, parts);
            let v_tilde = apply_jt_signed::<F, N>(
                &m,
                &v_phys,
                raw_det,
                flip_bit,
                3usize,
                3usize,
                surface_signed,
                codim0,
            );
            let qk3 = (q_safe * dim_u + k_safe) * 3usize;
            let d1 = d_stride + qk3;
            let d2 = 2usize * d_stride + qk3;
            let d3 = 3usize * d_stride + qk3;
            let c0 = tab_at::<F>(w_tab, d2 + 2usize, last_tab)
                - tab_at::<F>(w_tab, d3 + 1usize, last_tab);
            let c1 = tab_at::<F>(w_tab, d3, last_tab) - tab_at::<F>(w_tab, d1 + 2usize, last_tab);
            let c2 = tab_at::<F>(w_tab, d1 + 1usize, last_tab) - tab_at::<F>(w_tab, d2, last_tab);
            let mut term = v_tilde[0] * Vector::<F, N>::broadcast(c0);
            term += v_tilde[1] * Vector::<F, N>::broadcast(c1);
            term += v_tilde[2] * Vector::<F, N>::broadcast(c2);
            term
        }
        EvalMode::ContravariantValue => {
            let m = load_mat::<F, N>(mat, mat_tile, nq, q_safe, vpt, lane, mat_len);
            let raw_det =
                load_raw_det_if_codim0::<F, N>(detj, detj_tile, nq, q_safe, vpt, lane, codim0);
            let v_bc_part = if comptime!(parts == 1) {
                val_base + w_safe * op_vs
            } else {
                val_base + (w_safe >> 1) * (op_vs * 2usize) + (w_safe & 1usize)
            };
            let v_phys = load_v_vec::<F, N>(values, v_bc_part, vpt, lane, gd, parts);
            let v_tilde = apply_jt_signed::<F, N>(
                &m,
                &v_phys,
                raw_det,
                flip_bit,
                td,
                gd,
                surface_signed,
                codim0,
            );
            let tk = (q_safe * dim_u + k_safe) * td;
            let mut term = v_tilde[0] * Vector::<F, N>::broadcast(tab_at::<F>(w_tab, tk, last_tab));
            #[unroll]
            for t in 1..td {
                term +=
                    v_tilde[t] * Vector::<F, N>::broadcast(tab_at::<F>(w_tab, tk + t, last_tab));
            }
            term
        }
        EvalMode::ContravariantDiv => {
            let raw_det =
                load_raw_det_if_codim0::<F, N>(detj, detj_tile, nq, q_safe, vpt, lane, codim0);
            let v_tilde = apply_det_sign::<F, N>(
                values[(val_base + w_safe) * vpt + lane],
                raw_det,
                flip_bit,
                surface_signed,
                codim0,
            );
            let tk = (q_safe * dim_u + k_safe) * td;
            let mut wk = tab_at::<F>(w_tab, d_stride + tk, last_tab);
            #[unroll]
            for t in 1..td {
                wk += tab_at::<F>(w_tab, (1 + t) * d_stride + tk + t, last_tab);
            }
            v_tilde * Vector::<F, N>::broadcast(wk)
        }
    }
}

/// Pairwise reduction of unit `u`'s `g.leaves / g.units` leaves over quadrature points `0..nq`.
#[cube]
#[allow(clippy::too_many_arguments)]
fn integrate_coop_unit_sum<F: Float, N: Size>(
    values: &[Vector<F, N>],
    w_tab: &[F],
    mat: &[Vector<F, N>],
    detj: &[Vector<F, N>],
    flip_bit: Vector<u32, N>,
    val_tile: usize,
    mat_tile: usize,
    detj_tile: usize,
    vpt: usize,
    lane: usize,
    last_q: u32,
    nq: usize,
    dim_u: usize,
    d_stride: usize,
    val_comps: usize,
    k_safe: usize,
    w_safe: usize,
    last_tab: u32,
    u: usize,
    #[comptime] l: EvalLayout,
    #[comptime] g: coop::Group,
) -> Array<Vector<F, N>> {
    let per_unit = comptime!(g.leaves / g.units);
    let mut stack = Array::<Vector<F, N>>::new(comptime!(coop::stack_levels(g)));
    let mut leaf = Array::<Vector<F, N>>::new(1usize);
    for i in 0..per_unit {
        let first = u * per_unit + i;
        leaf[0] = integrate_coop_term::<F, N>(
            values, w_tab, mat, detj, flip_bit, val_tile, mat_tile, detj_tile, vpt, lane, first,
            last_q, nq, dim_u, d_stride, val_comps, k_safe, w_safe, last_tab, l,
        );
        let mut q = first + g.leaves;
        while q < nq {
            leaf[0] += integrate_coop_term::<F, N>(
                values, w_tab, mat, detj, flip_bit, val_tile, mat_tile, detj_tile, vpt, lane, q,
                last_q, nq, dim_u, d_stride, val_comps, k_safe, w_safe, last_tab, l,
            );
            q += g.leaves;
        }
        coop::unit_tree::<F, N>(&mut stack, &mut leaf, i, 1usize);
    }
    coop::unit_partial::<F, N>(&stack, 1usize, g)
}

/// `cooperative` strategy transpose kernel for `FunctionEval` (`parts = 1`) and
/// `FunctionEvalComplex` (`parts = 2`): fixed-leaf pairwise reduction over quadrature points
/// `0..num_points` via [`tetraloma_geometry::coop`]. At most 6 buffers.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn function_integrate_cooperative_kernel<F: Float, N: Size>(
    values: &[Vector<F, N>],
    w_tab: &[F],
    mat: &[Vector<F, N>],
    detj: &[Vector<F, N>],
    flags: &[u32],
    e_chunk: &mut [Vector<F, N>],
    e_offset: u32,
    e_stride: u32,
    val_first_tile: u32,
    mat_first_tile: u32,
    detj_first_tile: u32,
    first_cell: u32,
    last_cell: u32,
    last_tab: u32,
    dim: u32,
    num_points: u32,
    block_size: u32,
    num_vectors: u32,
    items_per_unit: u32,
    #[comptime] l: EvalLayout,
    #[comptime] g: coop::Group,
) {
    let vpt = comptime!(l.tile) / N::value();
    let parts = comptime!(l.parts);
    let op_vs = comptime!(l.mode.op_val_size(l.gdim));
    let ref_vs = comptime!(l.ref_vs());
    let surface_signed = comptime!(l.surface_signed());

    let dim_u = dim as usize;
    let last_k = dim - 1u32;
    let nq = num_points as usize;
    let last_q = num_points - 1u32;
    let bs_u = block_size as usize;
    let width = bs_u * parts;
    let last_w = (width as u32) - 1u32;
    let val_comps = bs_u * op_vs * parts;
    let e_off = e_offset as usize;
    let e_str = e_stride as usize;
    let d_stride = nq * dim_u * ref_vs;

    let (slot, u) = coop::position(g);
    let num_vectors_u = num_vectors as usize;
    let last_v = num_vectors_u - 1usize;
    let items = items_per_unit as usize;
    let first = (CUBE_POS * g.slots + slot) * items;
    // Uniform loop trip count across all slots of a cube when `g.units > 1` so every unit reaches
    // every `sync_cube` inside `coop::group_sum`.
    let mut from = CUBE_POS * g.slots * items;
    if comptime!(g.units == 1) {
        from = first;
    }
    let count = min(items, num_vectors_u - min(from, num_vectors_u));

    for it in 0..count {
        let v_raw = first + it;
        let active = v_raw < num_vectors_u;
        let v = min(v_raw, last_v);
        let store = active && u == 0usize;
        // `v - (v / vpt) * vpt` avoids CubeCL's `x % 1` folding bug (C3).
        let local_tile = v / vpt;
        let lane = v - local_tile * vpt;
        let val_tile = val_first_tile as usize + local_tile;
        let mat_tile = mat_first_tile as usize + local_tile;
        let detj_tile = detj_first_tile as usize + local_tile;
        let flip_bit = if comptime!(surface_signed) {
            load_flip_bit::<N>(flags, first_cell, last_cell, v)
        } else {
            Vector::<u32, N>::broadcast(0u32)
        };

        for k in 0..dim_u {
            let k_safe = min(k as u32, last_k) as usize;
            for w in 0..width {
                let w_safe = min(w as u32, last_w) as usize;
                let part = integrate_coop_unit_sum::<F, N>(
                    values, w_tab, mat, detj, flip_bit, val_tile, mat_tile, detj_tile, vpt, lane,
                    last_q, nq, dim_u, d_stride, val_comps, k_safe, w_safe, last_tab, u, l, g,
                );
                let total = coop::group_sum::<F, N>(&part, u, 1usize, g);
                if store {
                    let e_idx = (k_safe * width + w_safe) * e_str + e_off + v;
                    e_chunk[e_idx] = total[0];
                }
            }
        }
    }
}

/// Replicates the last owned cell (`num_cells - 1`) across the trailing `num_cells..padded`
/// padding lanes of every `[k][w]` row in an E-vector chunk so every padding lane is defined and
/// matches across vector sizes (1 buffer; C16/C27-safe).
#[cube(launch_unchecked)]
fn pad_evector_tail_kernel<F: Float>(
    e_chunk: &mut [F],
    padded: u32,
    num_cells: u32,
    tail: u32,
    total_pad: u32,
    items_per_unit: u32,
) {
    let first = ABSOLUTE_POS * items_per_unit as usize;
    let tail_u = tail as usize;
    let padded_u = padded as usize;
    let last_u = (num_cells - 1u32) as usize;
    let num_cells_u = num_cells as usize;
    for it in 0..items_per_unit as usize {
        let idx = first + it;
        if idx < total_pad as usize {
            let row = idx / tail_u;
            let t = idx % tail_u;
            let base = row * padded_u;
            e_chunk[base + num_cells_u + t] = e_chunk[base + last_u];
        }
    }
}

/// Launches the transpose `FunctionEval` / `FunctionEvalComplex` (`direct`, `loops`, `shared`, or
/// `cooperative`) over owned cells `0..num_owned` of one cell block, filling `e_chunks`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn integrate_block<F: Real>(
    client: &Client,
    cell: CellType,
    degree: u32,
    dim: usize,
    layout: EvalLayout,
    block_size: usize,
    num_owned: usize,
    num_local: usize,
    num_points: usize,
    values_chunks: &[QuadChunk<F>],
    w_tab: &DeviceBuffer<F>,
    mat_chunks: Option<&[QuadChunk<F>]>,
    detj_chunks: Option<&[QuadChunk<F>]>,
    flags: Option<&DeviceBuffer<u32>>,
    e_chunks: &mut [QuadChunk<F>],
) -> Result<()> {
    if num_owned > num_local {
        return Err(GridError::SpaceMismatch(
            "num_owned exceeds num_local in basis integration",
        ));
    }
    if layout.surface_signed() && num_owned > 0 {
        match flags {
            Some(fl) if fl.len() >= num_owned => {}
            _ => {
                return Err(GridError::SpaceMismatch(
                    "missing or short cell flags for codimension-1 surface integration",
                ));
            }
        }
    }
    if let Some(fl) = flags {
        client.check_buffer(fl)?;
    }
    if num_owned == 0 || num_points == 0 || dim == 0 {
        return Ok(());
    }
    check_parts(layout.parts)?;
    if layout.tile == 0 || !layout.tile.is_power_of_two() || !VECTOR_PAD.is_multiple_of(layout.tile)
    {
        return Err(GridError::SpaceMismatch("invalid integration tile width"));
    }
    let n_deriv_blocks = if layout.mode.nderivs() == 0 {
        1
    } else {
        1usize + layout.tdim
    };
    let want_tab = n_deriv_blocks
        .checked_mul(num_points)
        .and_then(|v| v.checked_mul(dim))
        .and_then(|v| v.checked_mul(layout.ref_vs()))
        .ok_or(GridError::TooLarge)?;
    if w_tab.len() < want_tab {
        return Err(GridError::LengthMismatch {
            expected: want_tab,
            found: w_tab.len(),
        });
    }
    fit_u32(w_tab.len())?;

    let tile = layout.tile;
    if block_size == 0 {
        return Err(GridError::SpaceMismatch("block_size must be positive"));
    }
    let width = block_size
        .checked_mul(layout.parts)
        .ok_or(GridError::TooLarge)?;
    let e_per_cell = dim.checked_mul(width).ok_or(GridError::TooLarge)?;
    let val_comps = block_size
        .checked_mul(layout.mode.op_val_size(layout.gdim))
        .and_then(|v| v.checked_mul(layout.parts))
        .ok_or(GridError::TooLarge)?;
    let val_per_cell = num_points
        .checked_mul(val_comps)
        .ok_or(GridError::TooLarge)?;

    validate_eval_chunks(
        e_chunks,
        num_owned,
        e_per_cell,
        VECTOR_PAD,
        tile,
        "invalid E-vector chunks for basis integration",
    )?;
    validate_values_chunks(values_chunks, num_local, val_per_cell, tile)?;

    let needs_mat = layout.mode.needs_jac() || layout.mode.needs_pinv();
    let needs_detj = needs_detj_for_integrate(layout);
    if needs_mat {
        let mc = mat_chunks.ok_or(GridError::SpaceMismatch(
            "missing Jacobian/pseudo-inverse chunks for basis integration",
        ))?;
        let mat_per_cell = num_points
            .checked_mul(layout.tdim * layout.gdim)
            .ok_or(GridError::TooLarge)?;
        validate_eval_chunks(
            mc,
            num_local,
            mat_per_cell,
            tile,
            tile,
            "invalid Jacobian/pseudo-inverse chunks for basis integration",
        )?;
    }
    if needs_detj {
        let dc = detj_chunks.ok_or(GridError::SpaceMismatch(
            "missing det J chunks for basis integration",
        ))?;
        validate_eval_chunks(
            dc,
            num_local,
            num_points,
            tile,
            tile,
            "invalid det J chunks for basis integration",
        )?;
    }

    let (family, kernel_kind) = if layout.parts == 1 {
        (
            FunctionStrategyFamily::FunctionEval,
            KernelKind::FunctionEval,
        )
    } else {
        (
            FunctionStrategyFamily::FunctionEvalComplex,
            KernelKind::FunctionEvalComplex,
        )
    };
    let strategy = choose(client, family, cell, degree, size_of::<F>(), || {
        Ok(Some(want_tab))
    })?;

    // Reuse the caller-supplied `cb.flags` (non-empty on every real mesh) when `!surface_signed()`;
    // only direct unit tests that pass `flags: None` fall back to a 1-element placeholder.
    let fallback_flags = match flags {
        Some(fl) if fl.len() > 0 => None,
        _ if client.is_native_cpu() => None,
        _ => Some(DeviceBuffer::<u32>::uninit(client, 1)?),
    };

    let mut slices: [&[QuadChunk<F>]; 4] = [&*e_chunks, values_chunks, &[], &[]];
    let mut n_slices = 2usize;
    let mat_idx = mat_chunks.filter(|_| needs_mat).map(|mc| {
        let i = n_slices;
        slices[i] = mc;
        n_slices += 1;
        i
    });
    let detj_idx = detj_chunks.filter(|_| needs_detj).map(|dc| {
        let i = n_slices;
        slices[i] = dc;
        n_slices += 1;
        i
    });
    let ranges = chunk_pairs_raw(&slices[..n_slices], tile, Some(num_owned));

    if client.is_native_cpu() {
        for r in &ranges {
            native::eval::Launch {
                client,
                kind: kernel_kind,
                live: integrate_live_vectors(layout.mode, layout.tdim, layout.gdim),
                l: layout,
                dim,
                num_points,
                block_size,
                first_cell: r.first_cell,
                padded_cells: r.padded_cells,
                last_cell: num_owned - 1,
                e: part(e_chunks, &r, 0),
                e_stride: e_chunks[r.chunks()[0]]
                    .num_cells
                    .next_multiple_of(VECTOR_PAD),
                values: part(values_chunks, &r, 1),
                tab: w_tab,
                mat: mat_chunks
                    .zip(mat_idx)
                    .map(|(chunks, i)| part(chunks, &r, i)),
                det: detj_chunks
                    .zip(detj_idx)
                    .map(|(chunks, i)| part(chunks, &r, i)),
                flags: flags.filter(|_| layout.surface_signed()),
            }
            .integrate()?;
            record_launch(family, strategy);
        }
        for ch in e_chunks
            .iter()
            .filter(|ch| !ch.num_cells.is_multiple_of(VECTOR_PAD))
        {
            native::evector::pad_tail(client, ch)?;
        }
        return Ok(());
    }

    let dim_u32 = fit_u32(dim)?;
    let nq_u32 = fit_u32(num_points)?;
    let bs_u32 = fit_u32(block_size)?;
    let last_cell = fit_u32(num_owned - 1)?;
    let tab_len = fit_u32(want_tab)?;
    let last_tab = fit_u32(want_tab - 1)?;
    let live = integrate_live_vectors(layout.mode, layout.tdim, layout.gdim);
    let flags_buf = flags
        .filter(|fl| fl.len() > 0)
        .unwrap_or_else(|| fallback_flags.as_ref().unwrap());

    let mut prev_e_chunk: Option<usize> = None;
    for r in &ranges {
        let chunks = r.chunks();
        if let Some(prev) = prev_e_chunk
            && prev == chunks[0]
        {
            // Check deferred errors on this E-vector chunk before a second write-only subrange
            // launch on the same handle can clear an earlier subrange's failure flag.
            sync_buffer(&e_chunks[prev].data)?;
        }
        prev_e_chunk = Some(chunks[0]);
        let e_ch = &mut e_chunks[chunks[0]];
        let val_ch = &values_chunks[chunks[1]];
        let e_stride_cells = e_ch
            .num_cells
            .checked_next_multiple_of(VECTOR_PAD)
            .ok_or(GridError::TooLarge)?;

        let (mat_buf, mat_first_tile) = match (mat_chunks, mat_idx) {
            (Some(mc), Some(idx)) => {
                let ch = &mc[chunks[idx]];
                (&ch.data, fit_u32((r.first_cell - ch.first_cell) / tile)?)
            }
            // Comptime-dead binding when `!needs_mat`: reuse read-only `val_ch.data` (non-empty
            // and `tile`-aligned) instead of allocating a dummy buffer per block.
            _ => (&val_ch.data, 0u32),
        };
        let (detj_buf, detj_first_tile) = match (detj_chunks, detj_idx) {
            (Some(dc), Some(idx)) => {
                let ch = &dc[chunks[idx]];
                (&ch.data, fit_u32((r.first_cell - ch.first_cell) / tile)?)
            }
            // Comptime-dead binding when `!needs_detj`: reuse read-only `val_ch.data`.
            _ => (&val_ch.data, 0u32),
        };

        let (plan, shared_cap, group) = match strategy {
            Strategy::Shared => {
                let (p, cap) = shared_mem::plan(
                    client,
                    kernel_kind,
                    r.padded_cells,
                    size_of::<F>(),
                    tile,
                    live,
                    want_tab,
                )?;
                (p, cap, coop::Group::NONE)
            }
            Strategy::Cooperative => {
                let (p, g) = coop::plan(
                    client,
                    kernel_kind,
                    r.padded_cells,
                    size_of::<F>(),
                    tile,
                    live + coop::tree_live(1),
                    num_points,
                    1,
                )?;
                (p, 0, g)
            }
            _ => (
                LaunchPlan::elementwise(
                    client,
                    kernel_kind,
                    r.padded_cells,
                    size_of::<F>(),
                    tile,
                    live,
                )?,
                0,
                coop::Group::NONE,
            ),
        };
        let n = plan.vector_size;
        let e_offset = fit_u32((r.first_cell - e_ch.first_cell) / n)?;
        let e_stride = fit_u32(e_stride_cells / n)?;
        let val_first_tile = fit_u32((r.first_cell - val_ch.first_cell) / tile)?;
        let first_cell = fit_u32(r.first_cell)?;
        let num_vectors = fit_u32(r.padded_cells / n)?;
        if plan.num_vectors < num_vectors {
            return Err(GridError::TooLarge);
        }

        debug_assert_bindings(client, 6);
        match strategy {
            Strategy::Direct => {
                debug_assert!(degree <= DIRECT_MAX_DEGREE);
                // SAFETY: `validate_eval_chunks` and `validate_values_chunks` enforced every
                // chunk's contiguous tile-aligned layout and exact padded buffer length in release
                // builds; `n` divides `tile`, which divides `VECTOR_PAD` and `r.padded_cells`.
                // Inactive lanes clamp `v` to `0` (`num_vectors >= 1`), `q` and `w` clamp to valid
                // ranges, `w_tab` reads clamp to `last_tab = want_tab - 1 < w_tab.len()`, `k`
                // clamps to `last_k = dim - 1`, and only `e_chunk` updates are guarded by `active`.
                unsafe {
                    function_integrate_direct_kernel::launch_unchecked::<F>(
                        client.as_cubecl().ok_or(UnsupportedBackend("CubeCL"))?,
                        plan.cube_count,
                        plan.cube_dim,
                        n,
                        val_ch.data.as_cubecl()?.vector_arg(n),
                        w_tab.as_cubecl()?.arg(),
                        mat_buf.as_cubecl()?.vector_arg(n),
                        detj_buf.as_cubecl()?.vector_arg(n),
                        flags_buf.as_cubecl()?.arg(),
                        e_ch.data.as_cubecl()?.vector_arg(n),
                        e_offset,
                        e_stride,
                        val_first_tile,
                        mat_first_tile,
                        detj_first_tile,
                        first_cell,
                        last_cell,
                        last_tab,
                        nq_u32,
                        bs_u32,
                        num_vectors,
                        plan.items_per_unit,
                        layout,
                        dim,
                    );
                    tetraloma_device::native_exec::record_cubecl_launch();
                }
            }
            Strategy::Shared => {
                // SAFETY: as above; `shared_cap >= want_tab` fits shared memory per
                // `shared_mem::plan`, `shared_mem::stage` copies `w_tab[..want_tab]` into shared
                // memory in uniform control flow behind `sync_cube`, and all `tab_at` reads clamp
                // to `last_tab = want_tab - 1 < shared_cap`.
                unsafe {
                    function_integrate_shared_kernel::launch_unchecked::<F>(
                        client.as_cubecl().ok_or(UnsupportedBackend("CubeCL"))?,
                        plan.cube_count,
                        plan.cube_dim,
                        n,
                        val_ch.data.as_cubecl()?.vector_arg(n),
                        w_tab.as_cubecl()?.arg(),
                        mat_buf.as_cubecl()?.vector_arg(n),
                        detj_buf.as_cubecl()?.vector_arg(n),
                        flags_buf.as_cubecl()?.arg(),
                        e_ch.data.as_cubecl()?.vector_arg(n),
                        e_offset,
                        e_stride,
                        val_first_tile,
                        mat_first_tile,
                        detj_first_tile,
                        first_cell,
                        last_cell,
                        tab_len,
                        last_tab,
                        dim_u32,
                        nq_u32,
                        bs_u32,
                        num_vectors,
                        plan.items_per_unit,
                        layout,
                        shared_cap,
                    );
                    tetraloma_device::native_exec::record_cubecl_launch();
                }
            }
            Strategy::Cooperative => {
                // SAFETY: as above; `coop::plan` checked shared memory (`group.shared_len()`
                // vectors per cube) and ensured `group.units` divides `group.leaves <= num_points`.
                // Every unit in a cube runs the same `count`, `dim` and `width` trip counts so
                // `sync_cube` inside `coop::group_sum` is reached uniformly; inactive slots clamp
                // `v` to `num_vectors - 1`, `q` clamps to `num_points - 1`, `k` clamps to
                // `dim - 1`, `w_tab` reads clamp to `last_tab`, and only `u == 0 && active` writes
                // to `e_chunk`.
                unsafe {
                    function_integrate_cooperative_kernel::launch_unchecked::<F>(
                        client.as_cubecl().ok_or(UnsupportedBackend("CubeCL"))?,
                        plan.cube_count,
                        plan.cube_dim,
                        n,
                        val_ch.data.as_cubecl()?.vector_arg(n),
                        w_tab.as_cubecl()?.arg(),
                        mat_buf.as_cubecl()?.vector_arg(n),
                        detj_buf.as_cubecl()?.vector_arg(n),
                        flags_buf.as_cubecl()?.arg(),
                        e_ch.data.as_cubecl()?.vector_arg(n),
                        e_offset,
                        e_stride,
                        val_first_tile,
                        mat_first_tile,
                        detj_first_tile,
                        first_cell,
                        last_cell,
                        last_tab,
                        dim_u32,
                        nq_u32,
                        bs_u32,
                        num_vectors,
                        plan.items_per_unit,
                        layout,
                        group,
                    );
                    tetraloma_device::native_exec::record_cubecl_launch();
                }
            }
            _ => {
                // SAFETY: as above for `loops` with runtime `dim_u32` and global `w_tab`.
                unsafe {
                    function_integrate_loops_kernel::launch_unchecked::<F>(
                        client.as_cubecl().ok_or(UnsupportedBackend("CubeCL"))?,
                        plan.cube_count,
                        plan.cube_dim,
                        n,
                        val_ch.data.as_cubecl()?.vector_arg(n),
                        w_tab.as_cubecl()?.arg(),
                        mat_buf.as_cubecl()?.vector_arg(n),
                        detj_buf.as_cubecl()?.vector_arg(n),
                        flags_buf.as_cubecl()?.arg(),
                        e_ch.data.as_cubecl()?.vector_arg(n),
                        e_offset,
                        e_stride,
                        val_first_tile,
                        mat_first_tile,
                        detj_first_tile,
                        first_cell,
                        last_cell,
                        last_tab,
                        dim_u32,
                        nq_u32,
                        bs_u32,
                        num_vectors,
                        plan.items_per_unit,
                        layout,
                    );
                    tetraloma_device::native_exec::record_cubecl_launch();
                }
            }
        }
        record_launch(family, strategy);
    }

    // Populate trailing `ch.num_cells..padded` lanes (both partial-tile ghost/junk slots and
    // uninitialised `VECTOR_PAD` tail slots) with copies of `ch.num_cells - 1` so downstream
    // `DofTransform` and raw-chunk checks never observe undefined or ghost-dependent data.
    for ch in e_chunks.iter_mut() {
        if ch.num_cells == 0 {
            continue;
        }
        let padded = ch
            .num_cells
            .checked_next_multiple_of(VECTOR_PAD)
            .ok_or(GridError::TooLarge)?;
        let tail = padded - ch.num_cells;
        if tail == 0 {
            continue;
        }
        let total_pad = e_per_cell.checked_mul(tail).ok_or(GridError::TooLarge)?;
        let padded_u32 = fit_u32(padded)?;
        let num_cells_u32 = fit_u32(ch.num_cells)?;
        let tail_u32 = fit_u32(tail)?;
        let total_pad_u32 = fit_u32(total_pad)?;
        let plan = scalar_plan(client, total_pad, size_of::<F>())?;
        debug_assert_bindings(client, 1);
        // SAFETY: `validate_eval_chunks` enforced `ch.data.len() == padded * e_per_cell` and
        // `fit_u32`; `0 < ch.num_cells < padded` gives `tail >= 1`, disjoint source
        // (`ch.num_cells - 1`) and destination (`ch.num_cells..padded`) columns, and a bijective
        // `(row, t)` destination for every active `idx < total_pad`.
        unsafe {
            pad_evector_tail_kernel::launch_unchecked::<F>(
                client.as_cubecl().ok_or(UnsupportedBackend("CubeCL"))?,
                plan.cube_count,
                plan.cube_dim,
                ch.data.as_cubecl()?.arg(),
                padded_u32,
                num_cells_u32,
                tail_u32,
                total_pad_u32,
                plan.items_per_unit,
            );
            tetraloma_device::native_exec::record_cubecl_launch();
        }
    }
    Ok(())
}

/// Rank-local phase of [`integrate_basis_points`]: validation, owned-cell integration, dense DOF
/// transforms, local accumulation into `l_vec`, and scatterer construction.
fn integrate_basis_points_local<'s, 'p, G: DeviceGrid>(
    space: &'s FunctionSpace<'_, G>,
    point_sets: impl Fn(<G::TD as TopoDim>::Cell) -> Result<&'p PointSet<G::F, G::TD>>,
    values: &FunctionFields<G::F>,
    op: Op,
) -> Result<(DeviceBuffer<G::F>, &'s Scatterer, usize)> {
    let grid = space.grid();
    let client = grid.client();
    let (td, gd) = (<G::TD as Dim>::N, <G::GD as Dim>::N);
    let map_type = effective_map_type(space);
    let mode = EvalMode::from_map_op(map_type, op, td, gd)?;

    let op_vs = mode.op_val_size(gd);
    let real_comps = space
        .block_size()
        .checked_mul(op_vs)
        .ok_or(GridError::TooLarge)?;
    let complex_comps = real_comps.checked_mul(2).ok_or(GridError::TooLarge)?;
    let comps = values.components();
    let parts = if comps == real_comps {
        1usize
    } else if comps == complex_comps {
        2usize
    } else {
        return Err(GridError::LengthMismatch {
            expected: real_comps,
            found: comps,
        });
    };

    let tile = values.tile();
    if tile == 0 || !tile.is_power_of_two() || !VECTOR_PAD.is_multiple_of(tile) {
        return Err(GridError::SpaceMismatch(
            "invalid FunctionFields tile width",
        ));
    }

    let cell_blocks = grid.cell_blocks();
    if values.num_blocks() != cell_blocks.len() {
        return Err(GridError::LengthMismatch {
            expected: cell_blocks.len(),
            found: values.num_blocks(),
        });
    }

    let layout = EvalLayout {
        tdim: td,
        gdim: gd,
        tile,
        parts,
        mode,
    };
    let needs_detj = needs_detj_for_integrate(layout);
    let needs_geom = mode.needs_jac() || mode.needs_pinv() || needs_detj;
    let surface_signed = mode.needs_detj() && td == 2 && gd == 3;
    if needs_geom {
        client.check_buffer(grid.nodes())?;
    }

    // Validate every block's rule entry, quadrature weights, grid buffers, cell/point counts and
    // chunk metadata upfront before allocating or launching any kernel.
    let mut sets = Vec::with_capacity(cell_blocks.len());
    let mut perm_infos = Vec::with_capacity(cell_blocks.len());
    for (b, cb) in cell_blocks.iter().enumerate() {
        let ps = point_sets(cb.cell)?;
        crate::util::check_point_set_client(client, ps.client())?;
        let num_local = cb.index_map.num_local();
        if surface_signed && cb.flags.len() < cb.index_map.num_owned() {
            return Err(GridError::SpaceMismatch(
                "missing or short cell flags for codimension-1 surface integration",
            ));
        }
        client.check_buffer(&cb.flags)?;
        if needs_geom {
            client.check_buffer(&grid.geometry_block(b).dofmap.data)?;
        }
        let perm_info = if space.dofmap(b).dense_transforms {
            Some(validate_perm_info(
                client,
                grid.permutation_info(b),
                num_local,
            )?)
        } else {
            None
        };
        if ps.weights().len() != ps.len() {
            return Err(GridError::LengthMismatch {
                expected: ps.len(),
                found: ps.weights().len(),
            });
        }
        if values.num_cells(b) != num_local {
            return Err(GridError::LengthMismatch {
                expected: num_local,
                found: values.num_cells(b),
            });
        }
        let nq = ps.len();
        if values.num_points(b) != nq {
            return Err(GridError::LengthMismatch {
                expected: nq,
                found: values.num_points(b),
            });
        }
        let per_cell = nq.checked_mul(comps).ok_or(GridError::TooLarge)?;
        for chunk in values.block(b) {
            client.check_buffer(&chunk.data)?;
        }
        validate_values_chunks(values.block(b), num_local, per_cell, tile)?;
        sets.push(ps);
        perm_infos.push(perm_info);
    }

    let any_active_block = cell_blocks
        .iter()
        .zip(&sets)
        .enumerate()
        .any(|(b, (cb, ps))| {
            cb.index_map.num_owned() > 0 && !ps.is_empty() && space.dofmap(b).element.dim() > 0
        });
    if any_active_block
        && needs_geom
        && VectorPolicy::for_client(client).quad_tile(size_of::<G::F>()) != tile
    {
        return Err(GridError::SpaceMismatch(
            "geometric factor tile width does not match FunctionFields tile width",
        ));
    }

    let width = space
        .block_size()
        .checked_mul(parts)
        .ok_or(GridError::TooLarge)?;
    let l_len = space
        .index_map()
        .num_local()
        .checked_mul(width)
        .ok_or(GridError::TooLarge)?;
    fit_u32(l_len)?;
    let mut l_vec = DeviceBuffer::<G::F>::zeros(client, l_len)?;

    for (b, ((cb, ps), perm_info)) in cell_blocks.iter().zip(sets).zip(perm_infos).enumerate() {
        let num_owned = cb.index_map.num_owned();
        let num_local = cb.index_map.num_local();
        let nq = ps.len();
        let dm = space.dofmap(b);
        let dim = dm.element.dim();
        if num_owned == 0 || nq == 0 || dim == 0 {
            continue;
        }
        let w_tab = ps.tabulate_element_weighted(&dm.element, mode.nderivs())?;
        let jac = mode
            .needs_jac()
            .then(|| jacobians_block(grid, b, ps))
            .transpose()?;
        let pinv = mode
            .needs_pinv()
            .then(|| pseudo_inverse_block(grid, b, ps))
            .transpose()?;
        let detj = needs_detj.then(|| detj_block(grid, b, ps)).transpose()?;

        if jac.as_ref().is_some_and(|f| f.tile() != tile)
            || pinv.as_ref().is_some_and(|f| f.tile() != tile)
            || detj.as_ref().is_some_and(|f| f.tile() != tile)
        {
            return Err(GridError::SpaceMismatch(
                "geometric factor tile width does not match FunctionFields tile width",
            ));
        }

        let e_per_cell = dim.checked_mul(width).ok_or(GridError::TooLarge)?;
        let per_chunk = chunk_cells::<G::F>(client, e_per_cell, VECTOR_PAD)?;
        let mut e_chunks =
            alloc_chunks::<G::F>(client, num_owned, e_per_cell, VECTOR_PAD, per_chunk)?;

        let mat_chunks = jac
            .as_ref()
            .map(|f| f.chunks())
            .or_else(|| pinv.as_ref().map(|f| f.chunks()));
        let detj_chunks = detj.as_ref().map(|f| f.chunks());
        // Always pass `&cb.flags` so `integrate_block` reuses it as the unread `u32` binding when
        // `!layout.surface_signed()` instead of allocating a dummy buffer.
        let flags = Some(&cb.flags);

        integrate_block(
            client,
            dm.element.key().cell,
            dm.element.key().degree,
            dim,
            layout,
            space.block_size(),
            num_owned,
            num_local,
            nq,
            values.block(b),
            &w_tab,
            mat_chunks,
            detj_chunks,
            flags,
            &mut e_chunks,
        )?;
        apply_block_dof_transform_with_perm(
            space,
            b,
            perm_info,
            &mut e_chunks,
            width,
            TransformDirection::Transpose,
        )?;
        accumulate_owned_block_into(space, b, &e_chunks, parts, &mut l_vec)?;
    }

    let scatterer = space.scatterer(parts)?;
    Ok((l_vec, scatterer, width))
}

/// Shared driver for [`FunctionSpace::integrate_basis`] over a per-cell-type [`PointSet`] lookup.
fn integrate_basis_points<'p, G: DeviceGrid>(
    space: &FunctionSpace<'_, G>,
    point_sets: impl Fn(<G::TD as TopoDim>::Cell) -> Result<&'p PointSet<G::F, G::TD>>,
    values: &FunctionFields<G::F>,
    op: Op,
) -> Result<DeviceBuffer<G::F>> {
    let comm = space.grid().comm();
    // Agree on rank-local validation, integration, allocation and scatterer construction errors
    // before entering the collective reverse scatter (design section 7 / ADR-0026).
    let local = integrate_basis_points_local(space, point_sets, values, op);
    let (mut l_vec, scatterer, width) = agree(comm, local)?;

    // Collective reverse scatter (ghosts -> owners, Add) with agreed pre-exchange preparation and
    // agreed post-exchange completion, followed by agreed ghost zeroing (checking buffer-attached
    // launch errors via `sync_buffer` before agreeing on multi-rank runs).
    reverse_add_agreed(scatterer, comm, &mut l_vec)?;
    let im = space.index_map();
    let post = zero_ghosts(&mut l_vec, im.num_owned(), im.num_ghosts(), width).and_then(|()| {
        if comm.size() > 1 {
            sync_buffer(&l_vec)?;
        }
        Ok(())
    });
    agree(comm, post)?;
    Ok(l_vec)
}

/// Implements [`FunctionSpace::integrate_basis`].
pub(crate) fn integrate_basis<G: DeviceGrid>(
    space: &FunctionSpace<'_, G>,
    rule: &QuadRule<G::F, G::TD>,
    values: &FunctionFields<G::F>,
    op: Op,
) -> Result<DeviceBuffer<G::F>> {
    integrate_basis_points(space, |cell| rule.get(cell), values, op)
}

#[cfg(test)]
mod tests {
    use std::f64::consts::PI;
    use tetraloma_testing::cubecl_reference_client;

    use num_complex::Complex;
    use tetraloma::{
        Cell1, Cell2, Cell3, D1, D2, D3, DeviceGrid, GhostMode, Mesh, MeshBuilder, NodeFamily,
        OrientationRule, PlanarMesh, PointSet, QuadRule, QuadratureType,
    };
    use tetraloma_device::Client;
    use tetraloma_device::{
        DeviceBuffer, DeviceClass, FieldScalar, KernelKind, LaunchPlan, Real, VECTOR_PAD,
        VectorSizeOverride,
        testing::{
            record_plans, with_kind_vector_size, with_properties, with_quad_tile, with_vector_size,
        },
    };
    use tetraloma_dims::{CellType, Dim, EmbeddedIn, TopoDim};
    use tetraloma_element::{Family, MapType, Variant};
    use tetraloma_geometry::{
        QuadChunk, alloc_chunks, chunk_cells, coop,
        policy::{Strategy, StrategyOverride},
    };
    use tetraloma_parallel::{CommDyn, CommExt};
    use tetraloma_testing::{
        TOL_F32, TOL_F64, ThreadComm, bitwise_device, circle, cube_box, interval_box,
        mixed_surface, reference, sphere, square_box, supports, taint_buffer, test_client,
        with_permuted_vertices,
    };
    use tetraloma_topology::GridError;

    use super::{EvalLayout, EvalMode, integrate_basis_points, integrate_block};
    use crate::policy::{FunctionStrategyFamily, hook, runs_as};
    use crate::{Continuity, ElementFamily, FunctionFields, FunctionSpace, GridFunction, Op};

    fn ef(family: Family, degree: u32, variant: Variant, map: Option<MapType>) -> ElementFamily {
        ElementFamily {
            family,
            degree,
            variant,
            map,
        }
    }

    fn bits<F: Real>(xs: &[F]) -> Vec<u64> {
        xs.iter().map(|v| v.widen().to_bits()).collect()
    }

    fn tol_for<F: Real>() -> f64 {
        if size_of::<F>() == 4 {
            TOL_F32
        } else {
            TOL_F64
        }
    }

    fn assert_slices_close<F: Real>(label: &str, got: &[F], want: &[F]) {
        assert_eq!(got.len(), want.len(), "{label}: length mismatch");
        let scale = want
            .iter()
            .fold(0.0_f64, |acc, x| acc.max(x.widen().abs()))
            .max(1.0);
        let tol = tol_for::<F>() * scale;
        for (i, (g, w)) in got.iter().zip(want).enumerate() {
            let err = (g.widen() - w.widen()).abs();
            assert!(
                err <= tol,
                "{label}[{i}]: got {}, want {}, err {err:.3e} > tol {tol:.3e}",
                g.widen(),
                w.widen()
            );
        }
    }

    fn assert_slices_match<F: Real>(label: &str, got: &[F], want: &[F]) {
        assert_eq!(got.len(), want.len(), "{label}: length mismatch");
        if bitwise_device() {
            assert_eq!(bits(got), bits(want), "{label}: bitwise mismatch");
        } else {
            assert_slices_close(label, got, want);
        }
    }

    fn assert_strategy_vs_loops<F: Real>(label: &str, strategy: Strategy, got: &[F], want: &[F]) {
        if strategy == Strategy::Cooperative {
            // Fixed-leaf pairwise reduction sums in a different order than `Loops`.
            assert_slices_close(label, got, want);
        } else {
            assert_slices_match(label, got, want);
        }
    }

    fn det_vec<F: Real>(len: usize, seed: u64) -> Vec<F> {
        let mut s = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
        (0..len)
            .map(|_| {
                s = s
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let u = ((s >> 11) as f64) / ((1u64 << 53) as f64);
                F::narrow(2.0 * u - 1.0)
            })
            .collect()
    }

    fn fill_fields_det<F: Real>(fields: &mut FunctionFields<F>, seed: u64) {
        for b in 0..fields.num_blocks() {
            for (ci, ch) in fields.block_mut(b).iter_mut().enumerate() {
                let host = det_vec::<F>(ch.data.len(), seed + (b as u64) * 101 + ci as u64);
                ch.data.write_host(&host).unwrap();
            }
        }
    }

    fn build_mesh_with_entities<F: Real, TD: TopoDim + EmbeddedIn<GD>, GD: Dim>(
        host: tetraloma_testing::HostMesh,
        client: &Client,
    ) -> Mesh<F, TD, GD> {
        let mut mesh = host.build::<F, TD, GD>(client).unwrap();
        for d in 1..TD::N {
            mesh.create_entities(d).unwrap();
        }
        mesh
    }

    fn vector_sizes(client: &Client, elem_bytes: usize) -> Vec<usize> {
        let mut sizes: Vec<usize> = client
            .properties()
            .io_optimized_vector_sizes(elem_bytes)
            .filter(|&n| n.is_power_of_two() && n <= 16)
            .collect();
        sizes.push(1);
        sizes.sort_unstable();
        sizes.dedup();
        sizes
    }

    fn run_eval_at_size_with_strategy_plans<R>(
        kind: KernelKind,
        strategy: Strategy,
        n: usize,
        expect_launch: bool,
        f: impl FnOnce() -> R,
    ) -> (R, Vec<LaunchPlan>) {
        let family = if kind == KernelKind::FunctionEval {
            FunctionStrategyFamily::FunctionEval
        } else {
            FunctionStrategyFamily::FunctionEvalComplex
        };
        let ov = StrategyOverride::Fixed(strategy);
        let ((res, plans), ran) = hook::recording(|| {
            hook::with(family, ov, || {
                record_plans(|| with_kind_vector_size(kind, VectorSizeOverride::Fixed(n), f))
            })
        });
        let matching: Vec<LaunchPlan> = plans
            .into_iter()
            .filter_map(|(k, p)| (k == kind).then_some(p))
            .collect();
        let fam_ran: Vec<_> = ran.into_iter().filter(|(fam, _)| *fam == family).collect();
        if expect_launch {
            assert!(!matching.is_empty(), "expected {kind:?} launch at N={n}");
            for plan in &matching {
                assert_eq!(plan.vector_size, n, "expected {kind:?} vector_size {n}");
            }
            assert!(
                !fam_ran.is_empty(),
                "expected {family:?} record for {strategy:?}"
            );
            for (_, got) in fam_ran {
                assert_eq!(
                    got,
                    runs_as(&test_client(), strategy),
                    "expected {family:?} strategy {strategy:?} at N={n}"
                );
            }
        } else {
            assert!(matching.is_empty(), "empty input launched {kind:?}");
            assert!(fam_ran.is_empty(), "empty input recorded {fam_ran:?}");
        }
        (res, matching)
    }

    fn run_eval_at_size_with_strategy<R>(
        kind: KernelKind,
        strategy: Strategy,
        n: usize,
        expect_launch: bool,
        f: impl FnOnce() -> R,
    ) -> R {
        run_eval_at_size_with_strategy_plans(kind, strategy, n, expect_launch, f).0
    }

    fn check_validation_flipped_and_multichunk<F: Real + FieldScalar<Real = F>>(client: &Client)
    where
        Complex<F>: FieldScalar<Real = F>,
    {
        let m2 = build_mesh_with_entities::<F, D2, D2>(square_box(Cell2::Triangle, 2, 1), client);
        let r2 = QuadRule::for_grid(&m2, 2).unwrap();
        let sp = FunctionSpace::new(
            &m2,
            ef(
                Family::Lagrange,
                1,
                Variant::Nodal(NodeFamily::Equispaced),
                None,
            ),
            Continuity::Continuous,
            &[],
        )
        .unwrap();

        // Invalid (MapType, Op) returns SpaceMismatch.
        let v_ok = FunctionFields::uninit(&m2, &r2, 1).unwrap();
        for bad_op in [Op::Curl, Op::Div] {
            assert!(matches!(
                sp.integrate_basis(&r2, &v_ok, bad_op),
                Err(GridError::SpaceMismatch(_))
            ));
        }

        // Invalid values.components() returns LengthMismatch (neither real_comps nor 2*real_comps).
        for bad_c in [0usize, 3, 4] {
            let v_bad = FunctionFields::uninit(&m2, &r2, bad_c).unwrap();
            assert!(matches!(
                sp.integrate_basis(&r2, &v_bad, Op::Value),
                Err(GridError::LengthMismatch {
                    expected: 1,
                    found
                }) if found == bad_c
            ));
        }

        // Mismatched block count, cell count, point count and missing rule cell type.
        let m2_small =
            build_mesh_with_entities::<F, D2, D2>(square_box(Cell2::Triangle, 1, 1), client);
        let v_cells = FunctionFields::uninit(&m2_small, &r2, 1).unwrap();
        assert!(matches!(
            sp.integrate_basis(&r2, &v_cells, Op::Value),
            Err(GridError::LengthMismatch {
                expected: 8,
                found: 2
            })
        ));
        let r2_hi = QuadRule::for_grid(&m2, 5).unwrap();
        let v_pts = FunctionFields::uninit(&m2, &r2_hi, 1).unwrap();
        assert!(matches!(
            sp.integrate_basis(&r2, &v_pts, Op::Value),
            Err(GridError::LengthMismatch { .. })
        ));
        let empty: PlanarMesh<F> = MeshBuilder::new(client).build().unwrap();
        let r_empty = QuadRule::<F, D2>::for_grid(&empty, 1).unwrap();
        let v_blocks = FunctionFields::uninit(&empty, &r_empty, 1).unwrap();
        assert!(matches!(
            sp.integrate_basis(&r2, &v_blocks, Op::Value),
            Err(GridError::LengthMismatch {
                expected: 1,
                found: 0
            })
        ));
        let quad_only =
            QuadRule::<F, D2>::new(client, &[Cell2::Quadrilateral], 1, QuadratureType::Default)
                .unwrap();
        assert!(matches!(
            sp.integrate_basis(&quad_only, &v_ok, Op::Value),
            Err(GridError::CellNotInRule(_))
        ));

        // Weightless non-empty point set returns LengthMismatch.
        let weightless_ps =
            PointSet::<F, D2>::from_points(client, Cell2::Triangle, vec![0.25, 0.25], vec![])
                .unwrap();
        let v_wl = FunctionFields::<F>::uninit_with_shapes(client, &[(8, 1)], 1).unwrap();
        assert!(matches!(
            integrate_basis_points(&sp, |_| Ok(&weightless_ps), &v_wl, Op::Value),
            Err(GridError::LengthMismatch {
                expected: 1,
                found: 0
            })
        ));

        // Mutated `block_mut` chunk metadata is caught with LengthMismatch before launch_unchecked.
        {
            let mut v = FunctionFields::uninit(&m2, &r2, 1).unwrap();
            v.block_mut(0)[0].first_cell = 1;
            assert!(matches!(
                sp.integrate_basis(&r2, &v, Op::Value),
                Err(GridError::LengthMismatch { .. })
            ));

            let mut v = FunctionFields::uninit(&m2, &r2, 1).unwrap();
            v.block_mut(0)[0].num_cells = 4;
            assert!(matches!(
                sp.integrate_basis(&r2, &v, Op::Value),
                Err(GridError::LengthMismatch { .. })
            ));

            let mut v = FunctionFields::uninit(&m2, &r2, 1).unwrap();
            v.block_mut(0)[0].data = DeviceBuffer::<F>::zeros(client, 1).unwrap();
            assert!(matches!(
                sp.integrate_basis(&r2, &v, Op::Value),
                Err(GridError::LengthMismatch { .. })
            ));
        }

        // Multi-chunk `block_mut` non-tile-aligned boundary check.
        {
            let mut props = client.properties().clone();
            let nq = r2.get(Cell2::Triangle).unwrap().len();
            // 32 triangles in a 4x4 grid; cap each chunk to 1 tile (4 cells) so `v_multi` has >= 2 chunks.
            let min_elems = (4 * nq).next_multiple_of(VECTOR_PAD);
            props.memory.max_page_size = (min_elems * size_of::<F>()) as u64;
            let m2_big =
                build_mesh_with_entities::<F, D2, D2>(square_box(Cell2::Triangle, 4, 1), client);
            let sp_big = FunctionSpace::new(
                &m2_big,
                ef(
                    Family::Lagrange,
                    1,
                    Variant::Nodal(NodeFamily::Equispaced),
                    None,
                ),
                Continuity::Continuous,
                &[],
            )
            .unwrap();
            let mut v_multi = with_quad_tile(4, || {
                with_properties(props, || FunctionFields::uninit(&m2_big, &r2, 1).unwrap())
            });
            assert!(v_multi.block(0).len() >= 2);
            // Break tile alignment on chunk 0 -> chunk 1 boundary while keeping sum == num_cells.
            let c0 = v_multi.block(0)[0].num_cells;
            let c1 = v_multi.block(0)[1].num_cells;
            v_multi.block_mut(0)[0].num_cells = c0 - 1;
            v_multi.block_mut(0)[1].first_cell = c0 - 1;
            v_multi.block_mut(0)[1].num_cells = c1 + 1;
            assert!(matches!(
                sp_big.integrate_basis(&r2, &v_multi, Op::Value),
                Err(GridError::LengthMismatch { .. })
            ));
        }

        // Empty mesh, 0-cell block, and 0-point rule launch zero eval/transform/accumulate kernels
        // and return zeros.
        {
            let no_integrate_kernels = |plans: &[(KernelKind, tetraloma_device::LaunchPlan)]| {
                plans.iter().all(|(k, _)| {
                    !matches!(
                        k,
                        KernelKind::FunctionEval
                            | KernelKind::FunctionEvalComplex
                            | KernelKind::DofTransform
                            | KernelKind::FunctionAccumulate
                    )
                })
            };
            let sp_empty = FunctionSpace::new(
                &empty,
                ef(
                    Family::Lagrange,
                    1,
                    Variant::Nodal(NodeFamily::Equispaced),
                    None,
                ),
                Continuity::Continuous,
                &[2],
            )
            .unwrap();
            let v_e = FunctionFields::uninit(&empty, &r_empty, 2).unwrap();
            let (res, plans) = record_plans(|| sp_empty.integrate_basis(&r_empty, &v_e, Op::Value));
            assert!(res.unwrap().to_host().unwrap().is_empty());
            assert!(no_integrate_kernels(&plans));

            let zero_cell = build_mesh_with_entities::<F, D2, D2>(
                square_box(Cell2::Triangle, 1, 1).first_cells(0),
                client,
            );
            let zsp = FunctionSpace::new(
                &zero_cell,
                ef(
                    Family::Lagrange,
                    1,
                    Variant::Nodal(NodeFamily::Equispaced),
                    None,
                ),
                Continuity::Continuous,
                &[],
            )
            .unwrap();
            let zv = FunctionFields::uninit(&zero_cell, &r2, 1).unwrap();
            let (res, plans) = record_plans(|| zsp.integrate_basis(&r2, &zv, Op::Value));
            assert!(
                res.unwrap()
                    .to_host()
                    .unwrap()
                    .iter()
                    .all(|v| v.widen() == 0.0)
            );
            assert!(no_integrate_kernels(&plans));

            let empty_ps =
                PointSet::<F, D2>::from_points(client, Cell2::Triangle, vec![], vec![]).unwrap();
            let v_zp = FunctionFields::<F>::uninit_with_shapes(client, &[(8, 0)], 1).unwrap();
            let (res, plans) =
                record_plans(|| integrate_basis_points(&sp, |_| Ok(&empty_ps), &v_zp, Op::Value));
            let host = res.unwrap().to_host().unwrap();
            assert_eq!(host.len(), sp.index_map().num_local());
            assert!(host.iter().all(|v| v.widen() == 0.0));
            assert!(no_integrate_kernels(&plans));
        }

        // Strategy dispatch and fallbacks: `Direct` (p <= 4), `Shared` (when `w_tab` fits), and
        // `Cooperative` (when `coop::fits`) run and agree with `Loops`; `Direct` at p = 5,
        // `Shared` under tiny `max_shared_memory_size`, `Cooperative` under tiny GPU shared
        // memory, and `SumFactorised` fall back to and record `Strategy::Loops`.
        {
            let mut vr = FunctionFields::uninit(&m2, &r2, 1).unwrap();
            let mut vc = FunctionFields::uninit(&m2, &r2, 2).unwrap();
            fill_fields_det(&mut vr, 11);
            fill_fields_det(&mut vc, 12);
            let loops_r = hook::with(
                FunctionStrategyFamily::FunctionEval,
                StrategyOverride::Fixed(Strategy::Loops),
                || {
                    sp.integrate_basis(&r2, &vr, Op::Value)
                        .unwrap()
                        .to_host()
                        .unwrap()
                },
            );
            let loops_c = hook::with(
                FunctionStrategyFamily::FunctionEvalComplex,
                StrategyOverride::Fixed(Strategy::Loops),
                || {
                    sp.integrate_basis(&r2, &vc, Op::Value)
                        .unwrap()
                        .to_host()
                        .unwrap()
                },
            );
            let want_coop = if coop::fits(client, size_of::<F>()) {
                Strategy::Cooperative
            } else {
                Strategy::Loops
            };
            for (forced, expected) in [
                (Strategy::Direct, Strategy::Direct),
                (Strategy::Shared, Strategy::Shared),
                (Strategy::Cooperative, want_coop),
                (Strategy::SumFactorised, Strategy::Loops),
            ] {
                let expected = runs_as(client, expected);
                let ov = StrategyOverride::Fixed(forced);
                let ((hr, hc), ran) = hook::recording(|| {
                    hook::with(FunctionStrategyFamily::FunctionEval, ov, || {
                        hook::with(FunctionStrategyFamily::FunctionEvalComplex, ov, || {
                            (
                                sp.integrate_basis(&r2, &vr, Op::Value)
                                    .unwrap()
                                    .to_host()
                                    .unwrap(),
                                sp.integrate_basis(&r2, &vc, Op::Value)
                                    .unwrap()
                                    .to_host()
                                    .unwrap(),
                            )
                        })
                    })
                });
                assert_eq!(
                    ran,
                    vec![
                        (FunctionStrategyFamily::FunctionEval, expected),
                        (FunctionStrategyFamily::FunctionAccumulate, Strategy::Loops),
                        (FunctionStrategyFamily::FunctionEvalComplex, expected),
                        (FunctionStrategyFamily::FunctionAccumulate, Strategy::Loops),
                    ],
                    "forced {forced:?} expected {expected:?}"
                );
                assert_strategy_vs_loops(
                    &format!("integrate real {forced:?} vs Loops"),
                    expected,
                    &hr,
                    &loops_r,
                );
                assert_strategy_vs_loops(
                    &format!("integrate cx {forced:?} vs Loops"),
                    expected,
                    &hc,
                    &loops_c,
                );
            }

            // `Cooperative` on GPU-class properties falls back to `Loops` when shared memory is 0
            // or 1 byte short of one component per cube unit, and runs `Cooperative` at the exact
            // byte boundary `coop_need`.
            {
                let orig = client.properties();
                let own = 1u32
                    << orig
                        .hardware
                        .max_units_per_cube
                        .min(orig.hardware.max_cube_dim.0)
                        .ilog2();
                let cube = own.min(8);
                let max_vec = orig.hardware.max_vector_size.clamp(1, VECTOR_PAD);
                let coop_need = (cube as usize) * max_vec * size_of::<F>();
                let boundary_cases = [
                    (0usize, Strategy::Loops),
                    (coop_need - 1, Strategy::Loops),
                    (
                        coop_need.min(orig.hardware.max_shared_memory_size),
                        if coop_need <= orig.hardware.max_shared_memory_size {
                            Strategy::Cooperative
                        } else {
                            Strategy::Loops
                        },
                    ),
                ];
                for (limit, expected) in boundary_cases {
                    let expected = runs_as(client, expected);
                    let mut props = orig.clone();
                    props.hardware.num_cpu_cores = None;
                    props.hardware.max_units_per_cube = cube;
                    props.hardware.max_cube_dim.0 = cube;
                    props.hardware.max_shared_memory_size = limit;
                    let ov = StrategyOverride::Fixed(Strategy::Cooperative);
                    let ((hr, hc), ran) = hook::recording(|| {
                        with_quad_tile(vr.tile(), || {
                            with_properties(props, || {
                                hook::with(FunctionStrategyFamily::FunctionEval, ov, || {
                                    hook::with(
                                        FunctionStrategyFamily::FunctionEvalComplex,
                                        ov,
                                        || {
                                            (
                                                sp.integrate_basis(&r2, &vr, Op::Value)
                                                    .unwrap()
                                                    .to_host()
                                                    .unwrap(),
                                                sp.integrate_basis(&r2, &vc, Op::Value)
                                                    .unwrap()
                                                    .to_host()
                                                    .unwrap(),
                                            )
                                        },
                                    )
                                })
                            })
                        })
                    });
                    assert_eq!(
                        ran,
                        vec![
                            (FunctionStrategyFamily::FunctionEval, expected),
                            (FunctionStrategyFamily::FunctionAccumulate, Strategy::Loops),
                            (FunctionStrategyFamily::FunctionEvalComplex, expected),
                            (FunctionStrategyFamily::FunctionAccumulate, Strategy::Loops),
                        ],
                        "cooperative boundary at limit={limit}"
                    );
                    assert_strategy_vs_loops(
                        &format!("integrate coop boundary real limit={limit}"),
                        expected,
                        &hr,
                        &loops_r,
                    );
                    assert_strategy_vs_loops(
                        &format!("integrate coop boundary cx limit={limit}"),
                        expected,
                        &hc,
                        &loops_c,
                    );
                }
            }

            // `Shared` falls back to `Loops` when `max_shared_memory_size` is 0 or 1 byte short,
            // and runs `Shared` at the exact byte boundary `want_bytes`.
            let ps2 = r2.get(Cell2::Triangle).unwrap();
            let want_bytes = ps2.len() * sp.dofmap(0).element.dim() * size_of::<F>();
            for (limit, expected) in [
                (0usize, Strategy::Loops),
                (want_bytes - 1, Strategy::Loops),
                (want_bytes, Strategy::Shared),
            ] {
                let expected = runs_as(client, expected);
                let mut props = client.properties().clone();
                props.hardware.max_shared_memory_size = limit;
                let ov = StrategyOverride::Fixed(Strategy::Shared);
                let ((hr, hc), ran) = hook::recording(|| {
                    with_properties(props, || {
                        hook::with(FunctionStrategyFamily::FunctionEval, ov, || {
                            hook::with(FunctionStrategyFamily::FunctionEvalComplex, ov, || {
                                (
                                    sp.integrate_basis(&r2, &vr, Op::Value)
                                        .unwrap()
                                        .to_host()
                                        .unwrap(),
                                    sp.integrate_basis(&r2, &vc, Op::Value)
                                        .unwrap()
                                        .to_host()
                                        .unwrap(),
                                )
                            })
                        })
                    })
                });
                assert_eq!(
                    ran,
                    vec![
                        (FunctionStrategyFamily::FunctionEval, expected),
                        (FunctionStrategyFamily::FunctionAccumulate, Strategy::Loops),
                        (FunctionStrategyFamily::FunctionEvalComplex, expected),
                        (FunctionStrategyFamily::FunctionAccumulate, Strategy::Loops),
                    ],
                    "shared boundary at limit={limit}"
                );
                assert_slices_match(
                    &format!("integrate shared boundary real limit={limit}"),
                    &hr,
                    &loops_r,
                );
                assert_slices_match(
                    &format!("integrate shared boundary cx limit={limit}"),
                    &hc,
                    &loops_c,
                );
            }

            // `Direct` runs at p = 4 and falls back to `Loops` at p = 5.
            let sp_p4 = FunctionSpace::new(
                &m2,
                ef(Family::Lagrange, 4, Variant::Nodal(NodeFamily::Gll), None),
                Continuity::Continuous,
                &[],
            )
            .unwrap();
            let mut vg = FunctionFields::uninit(&m2, &r2, 2).unwrap();
            fill_fields_det(&mut vg, 19);
            let r4_loops = hook::with(
                FunctionStrategyFamily::FunctionEval,
                StrategyOverride::Fixed(Strategy::Loops),
                || {
                    sp_p4
                        .integrate_basis(&r2, &vg, Op::Grad)
                        .unwrap()
                        .to_host()
                        .unwrap()
                },
            );
            let (r4_dir, ran4) = hook::recording(|| {
                hook::with(
                    FunctionStrategyFamily::FunctionEval,
                    StrategyOverride::Fixed(Strategy::Direct),
                    || {
                        sp_p4
                            .integrate_basis(&r2, &vg, Op::Grad)
                            .unwrap()
                            .to_host()
                            .unwrap()
                    },
                )
            });
            assert_eq!(
                ran4,
                vec![
                    (
                        FunctionStrategyFamily::FunctionEval,
                        runs_as(client, Strategy::Direct)
                    ),
                    (FunctionStrategyFamily::FunctionAccumulate, Strategy::Loops),
                ]
            );
            assert_slices_match("integrate p=4 direct vs loops", &r4_dir, &r4_loops);

            let sp_p5 = FunctionSpace::new(
                &m2,
                ef(Family::Lagrange, 5, Variant::Nodal(NodeFamily::Gll), None),
                Continuity::Continuous,
                &[],
            )
            .unwrap();
            let r5_loops = hook::with(
                FunctionStrategyFamily::FunctionEval,
                StrategyOverride::Fixed(Strategy::Loops),
                || {
                    sp_p5
                        .integrate_basis(&r2, &vr, Op::Value)
                        .unwrap()
                        .to_host()
                        .unwrap()
                },
            );
            let (r5_dir, ran5) = hook::recording(|| {
                hook::with(
                    FunctionStrategyFamily::FunctionEval,
                    StrategyOverride::Fixed(Strategy::Direct),
                    || {
                        sp_p5
                            .integrate_basis(&r2, &vr, Op::Value)
                            .unwrap()
                            .to_host()
                            .unwrap()
                    },
                )
            });
            assert_eq!(
                ran5,
                vec![
                    (FunctionStrategyFamily::FunctionEval, Strategy::Loops),
                    (FunctionStrategyFamily::FunctionAccumulate, Strategy::Loops),
                ]
            );
            assert_slices_match("integrate p=5 direct fallback vs loops", &r5_dir, &r5_loops);

            // Worst-case `p = 4` `Direct` transpose compile/launch check: `Hexahedron` `N1curl`
            // `p = 4` (`dim = 300`, `Op::Curl`, real & complex), explicitly fixed at `N = 1` so
            // the gate's `TETRALOMA_VECTOR_SIZE=widest` does not hit C20 (`SimpleCSEPass`).
            let hex1 =
                build_mesh_with_entities::<F, D3, D3>(cube_box(Cell3::Hexahedron, 1, 1), client);
            let r_hex = QuadRule::for_grid(&hex1, 1).unwrap();
            let sp_hex4 = FunctionSpace::new(
                &hex1,
                ef(Family::N1curl, 4, Variant::Legendre, None),
                Continuity::Continuous,
                &[],
            )
            .unwrap();
            assert_eq!(sp_hex4.dofmap(0).element.dim(), 300);
            let mut vh_r = FunctionFields::uninit(&hex1, &r_hex, 3).unwrap();
            let mut vh_c = FunctionFields::uninit(&hex1, &r_hex, 6).unwrap();
            fill_fields_det(&mut vh_r, 65);
            fill_fields_det(&mut vh_c, 67);
            with_kind_vector_size(
                KernelKind::FunctionEval,
                VectorSizeOverride::Fixed(1),
                || {
                    with_kind_vector_size(
                        KernelKind::FunctionEvalComplex,
                        VectorSizeOverride::Fixed(1),
                        || {
                            let hr_l = hook::with(
                                FunctionStrategyFamily::FunctionEval,
                                StrategyOverride::Fixed(Strategy::Loops),
                                || {
                                    sp_hex4
                                        .integrate_basis(&r_hex, &vh_r, Op::Curl)
                                        .unwrap()
                                        .to_host()
                                        .unwrap()
                                },
                            );
                            let hc_l = hook::with(
                                FunctionStrategyFamily::FunctionEvalComplex,
                                StrategyOverride::Fixed(Strategy::Loops),
                                || {
                                    sp_hex4
                                        .integrate_basis(&r_hex, &vh_c, Op::Curl)
                                        .unwrap()
                                        .to_host()
                                        .unwrap()
                                },
                            );
                            let ((hr_d, hc_d), ran_h) = hook::recording(|| {
                                hook::with(
                                    FunctionStrategyFamily::FunctionEval,
                                    StrategyOverride::Fixed(Strategy::Direct),
                                    || {
                                        hook::with(
                                            FunctionStrategyFamily::FunctionEvalComplex,
                                            StrategyOverride::Fixed(Strategy::Direct),
                                            || {
                                                (
                                                    sp_hex4
                                                        .integrate_basis(&r_hex, &vh_r, Op::Curl)
                                                        .unwrap()
                                                        .to_host()
                                                        .unwrap(),
                                                    sp_hex4
                                                        .integrate_basis(&r_hex, &vh_c, Op::Curl)
                                                        .unwrap()
                                                        .to_host()
                                                        .unwrap(),
                                                )
                                            },
                                        )
                                    },
                                )
                            });
                            assert_eq!(
                                ran_h,
                                vec![
                                    (
                                        FunctionStrategyFamily::FunctionEval,
                                        runs_as(client, Strategy::Direct)
                                    ),
                                    (FunctionStrategyFamily::FunctionAccumulate, Strategy::Loops),
                                    (
                                        FunctionStrategyFamily::FunctionEvalComplex,
                                        runs_as(client, Strategy::Direct)
                                    ),
                                    (FunctionStrategyFamily::FunctionAccumulate, Strategy::Loops),
                                ]
                            );
                            assert_slices_match(
                                "integrate hex N1curl p=4 direct real vs loops",
                                &hr_d,
                                &hr_l,
                            );
                            assert_slices_match(
                                "integrate hex N1curl p=4 direct cx vs loops",
                                &hc_d,
                                &hc_l,
                            );
                        },
                    )
                },
            );
        }

        // Flipped codimension-0 cells (`det J < 0` on half the triangles): verify adjoint identity
        // across all four MapTypes (Identity, L2Piola, CovariantPiola, ContravariantPiola).
        {
            let flipped = build_mesh_with_entities::<F, D2, D2>(
                square_box(Cell2::Triangle, 2, 1).with_flipped_cells(17, 0.5),
                client,
            );
            let rf = QuadRule::for_grid(&flipped, 3).unwrap();
            let detj_host =
                reference::detj(&flipped, 0, rf.get(Cell2::Triangle).unwrap().points()).unwrap();
            assert!(
                detj_host.iter().any(|&d| d < 0.0) && detj_host.iter().any(|&d| d > 0.0),
                "expected both positive and negative det J on flipped 2D mesh"
            );
            let cases = [
                (
                    ef(Family::Lagrange, 2, Variant::Nodal(NodeFamily::Gll), None),
                    Continuity::Continuous,
                    Op::Value,
                ),
                (
                    ef(Family::Lagrange, 2, Variant::Nodal(NodeFamily::Gll), None),
                    Continuity::Continuous,
                    Op::Grad,
                ),
                (
                    ef(
                        Family::Lagrange,
                        2,
                        Variant::Legendre,
                        Some(MapType::L2Piola),
                    ),
                    Continuity::Discontinuous,
                    Op::Value,
                ),
                (
                    ef(Family::N1curl, 2, Variant::Legendre, None),
                    Continuity::Continuous,
                    Op::Value,
                ),
                (
                    ef(Family::N1curl, 2, Variant::Legendre, None),
                    Continuity::Continuous,
                    Op::Curl,
                ),
                (
                    ef(Family::RaviartThomas, 2, Variant::Legendre, None),
                    Continuity::Continuous,
                    Op::Value,
                ),
                (
                    ef(Family::RaviartThomas, 2, Variant::Legendre, None),
                    Continuity::Continuous,
                    Op::Div,
                ),
            ];
            let ps = rf.get(Cell2::Triangle).unwrap();
            let (nq, weights) = (ps.len(), ps.weights());
            for (idx, (fam, cont, op)) in cases.into_iter().enumerate() {
                let sp_f = FunctionSpace::new(&flipped, fam, cont, &[]).unwrap();
                let u_host = det_vec::<F>(sp_f.index_map().num_local(), 800 + idx as u64);
                let u = GridFunction::<_, F>::from_coefficients(
                    &sp_f,
                    DeviceBuffer::from_host(client, &u_host).unwrap(),
                )
                .unwrap();
                let bu = u.evaluate(&rf, op).unwrap();
                let comps = bu.components();
                let mut v = FunctionFields::uninit(&flipped, &rf, comps).unwrap();
                fill_fields_det(&mut v, 900 + idx as u64);
                let btv = sp_f
                    .integrate_basis(&rf, &v, op)
                    .unwrap()
                    .to_host()
                    .unwrap();
                let bu_h = bu.to_host_cell_major(0).unwrap();
                let v_h = v.to_host_cell_major(0).unwrap();
                let nc = flipped.cell_blocks()[0].index_map.num_owned();
                let (mut lhs, mut rhs, mut norm) = (0.0_f64, 0.0_f64, 0.0_f64);
                for c in 0..nc {
                    for q in 0..nq {
                        let wj = weights[q] * detj_host[c * nq + q].abs();
                        let base = (c * nq + q) * comps;
                        for k in 0..comps {
                            let (a, bv) = (bu_h[base + k].widen(), v_h[base + k].widen());
                            lhs += wj * a * bv;
                            norm += wj * (a * a + bv * bv);
                        }
                    }
                }
                for (ui, bi) in u_host.iter().zip(&btv) {
                    rhs += ui.widen() * bi.widen();
                }
                let tol = tol_for::<F>() * (lhs.abs() + norm + 1.0);
                assert!(
                    (lhs - rhs).abs() <= tol,
                    "flipped codim0 {fam:?} {op:?}: lhs={lhs:e} rhs={rhs:e} tol={tol:e}"
                );
            }
        }

        // Multi-chunk stress test: differing chunk boundaries between values/J and E-vector on a
        // flipped curved 3D surface (RT Value, complex).
        {
            let mut surf = build_mesh_with_entities::<F, D2, D3>(
                mixed_surface(3, 2).with_flipped_cells(13, 0.5),
                client,
            );
            surf.orient(OrientationRule::AwayFrom([0.5, 0.5, -2.0]))
                .unwrap();
            let srule = QuadRule::for_grid(&surf, 4).unwrap();
            let sp_rt = FunctionSpace::new(
                &surf,
                ef(Family::RaviartThomas, 2, Variant::Legendre, None),
                Continuity::Continuous,
                &[],
            )
            .unwrap();
            let comps = 3 * 2; // GD=3, complex
            let mut v_single =
                with_quad_tile(4, || FunctionFields::uninit(&surf, &srule, comps).unwrap());
            fill_fields_det(&mut v_single, 73);
            let single = with_quad_tile(4, || {
                sp_rt
                    .integrate_basis(&srule, &v_single, Op::Value)
                    .unwrap()
                    .to_host()
                    .unwrap()
            });

            let mut props = client.properties().clone();
            let max_nq = surf
                .cell_blocks()
                .iter()
                .map(|cb| srule.get(cb.cell).unwrap().len())
                .max()
                .unwrap();
            // Must fit the unchunked L-vector (`num_local * 2`) and one tile of every chunked
            // buffer, while still splitting `v_multi` (and `J`) into >= 2 chunks on both blocks.
            let l_elems = sp_rt.index_map().num_local() * 2;
            let min_elems = l_elems
                .max(VECTOR_PAD * 27)
                .max(4 * max_nq * comps)
                .next_multiple_of(VECTOR_PAD);
            props.memory.max_page_size = (min_elems * size_of::<F>()) as u64;
            let mut v_multi = with_quad_tile(4, || {
                with_properties(props.clone(), || {
                    FunctionFields::uninit(&surf, &srule, comps).unwrap()
                })
            });
            assert!(v_multi.block(0).len() >= 2 && v_multi.block(1).len() >= 2);
            // Copy cell-major values from `v_single` into `v_multi`'s chunk layout so inputs match.
            for b in 0..surf.cell_blocks().len() {
                let plain = v_single.to_host_cell_major(b).unwrap();
                let nq = v_multi.num_points(b);
                let tile = v_multi.tile();
                for ch in v_multi.block_mut(b) {
                    let mut tiled = vec![F::narrow(0.0); ch.data.len()];
                    for lc in 0..ch.num_cells {
                        let gc = ch.first_cell + lc;
                        for q in 0..nq {
                            for k in 0..comps {
                                let dst =
                                    ((lc / tile) * nq * comps + q * comps + k) * tile + lc % tile;
                                tiled[dst] = plain[(gc * nq + q) * comps + k];
                            }
                        }
                    }
                    ch.data.write_host(&tiled).unwrap();
                }
            }
            let multi = with_quad_tile(4, || {
                with_properties(props, || {
                    sp_rt
                        .integrate_basis(&srule, &v_multi, Op::Value)
                        .unwrap()
                        .to_host()
                        .unwrap()
                })
            });
            assert_slices_match("multi-chunk surface RT integrate_basis", &multi, &single);
        }

        // Embedded curves (TD = 1, GD = 2 circle and TD = 1, GD = 3 helix): verify adjoint
        // identity for Identity (Value, Grad) and L2Piola (Value) in real and complex.
        {
            fn check_curve<F, T, GD>(
                client: &Client,
                mesh: &Mesh<F, D1, GD>,
                fam: ElementFamily,
                cont: Continuity,
                op: Op,
                seed: u64,
                label: &str,
            ) where
                F: Real + FieldScalar<Real = F>,
                T: FieldScalar<Real = F>,
                D1: EmbeddedIn<GD>,
                GD: Dim,
            {
                let rule = QuadRule::for_grid(mesh, 4).unwrap();
                let sp = FunctionSpace::new(mesh, fam, cont, &[]).unwrap();
                let u_host = det_vec::<F>(sp.index_map().num_local() * T::PARTS, seed);
                let u = GridFunction::<_, T>::from_coefficients(
                    &sp,
                    DeviceBuffer::from_host(client, &u_host).unwrap(),
                )
                .unwrap();
                let bu = u.evaluate(&rule, op).unwrap();
                let comps = bu.components();
                let mut v = FunctionFields::uninit(mesh, &rule, comps).unwrap();
                fill_fields_det(&mut v, seed + 41);
                let btv = sp
                    .integrate_basis(&rule, &v, op)
                    .unwrap()
                    .to_host()
                    .unwrap();
                let bu_h = bu.to_host_cell_major(0).unwrap();
                let v_h = v.to_host_cell_major(0).unwrap();
                let ps = rule.get(Cell1::Interval).unwrap();
                let detj = reference::detj(mesh, 0, ps.points()).unwrap();
                let (nc, nq) = (mesh.cell_blocks()[0].index_map.num_owned(), ps.len());
                let (mut lhs, mut norm) = (0.0_f64, 0.0_f64);
                for c in 0..nc {
                    for q in 0..nq {
                        let wj = ps.weights()[q] * detj[c * nq + q].abs();
                        let base = (c * nq + q) * comps;
                        for k in 0..comps {
                            let (a, bv) = (bu_h[base + k].widen(), v_h[base + k].widen());
                            lhs += wj * a * bv;
                            norm += wj * (a * a + bv * bv);
                        }
                    }
                }
                let rhs: f64 = u_host
                    .iter()
                    .zip(&btv)
                    .map(|(a, b)| a.widen() * b.widen())
                    .sum();
                let tol = tol_for::<F>() * (lhs.abs() + norm + 1.0);
                assert!(
                    lhs.abs() + norm > 0.0 && (lhs - rhs).abs() <= tol,
                    "{label} {fam:?} {op:?} parts={}: lhs={lhs:e} rhs={rhs:e} tol={tol:e}",
                    T::PARTS
                );
            }

            let c2 = build_mesh_with_entities::<F, D1, D2>(circle(4, 2), client);
            let helix = interval_box(4, 2).mapped(3, |x| {
                let t = 2.0 * PI * x[0];
                vec![t.cos(), t.sin(), 0.5 * x[0]]
            });
            let c3 = build_mesh_with_entities::<F, D1, D3>(helix, client);
            let lag = ef(Family::Lagrange, 3, Variant::Nodal(NodeFamily::Gll), None);
            let l2p = ef(
                Family::Lagrange,
                2,
                Variant::Legendre,
                Some(MapType::L2Piola),
            );
            for (idx, (fam, cont, op)) in [
                (lag, Continuity::Continuous, Op::Value),
                (lag, Continuity::Continuous, Op::Grad),
                (l2p, Continuity::Discontinuous, Op::Value),
            ]
            .into_iter()
            .enumerate()
            {
                check_curve::<F, F, D2>(client, &c2, fam, cont, op, 1100 + idx as u64, "circle");
                check_curve::<F, Complex<F>, D2>(
                    client,
                    &c2,
                    fam,
                    cont,
                    op,
                    1200 + idx as u64,
                    "circle",
                );
                check_curve::<F, F, D3>(client, &c3, fam, cont, op, 1300 + idx as u64, "helix");
                check_curve::<F, Complex<F>, D3>(
                    client,
                    &c3,
                    fam,
                    cont,
                    op,
                    1400 + idx as u64,
                    "helix",
                );
            }
        }
    }

    #[test]
    fn integrate_basis_validation_flipped_and_multichunk() {
        let client = test_client();
        check_validation_flipped_and_multichunk::<f32>(&client);
        if supports::<f64>(&client) {
            check_validation_flipped_and_multichunk::<f64>(&client);
        }
    }

    fn run_threadcomm_distributed<F: Real + FieldScalar<Real = F>>()
    where
        Complex<F>: FieldScalar<Real = F>,
    {
        // Test continuous Lagrange (2D), N1curl with dense tet faces (3D p=2), and RT (2D)
        // across 1..=4 ranks with SharedFacet ghosts: verifies owned-cell-only integration
        // (poisoning ghost cells of `values` with NaN must not affect output), zeroed ghost tail,
        // and global distributed adjoint identity.
        let tri_host = with_permuted_vertices(&square_box(Cell2::Triangle, 4, 1), 23);
        let tet_host = with_permuted_vertices(&cube_box(Cell3::Tetrahedron, 2, 1), 29);

        for ranks in [1usize, 2, 3, 4] {
            ThreadComm::run(ranks, |comm| {
                let c = test_client();
                let mut tchunk = tri_host.chunk(comm.rank(), comm.size());
                tchunk.tags.clear();
                tchunk.tag_names.clear();
                let mut tmesh = tchunk
                    .builder::<F, D2, D2>(&c)
                    .unwrap()
                    .ghosts(GhostMode::SharedFacet)
                    .build_on(comm.clone())
                    .unwrap();
                tmesh.create_entities(1).unwrap();
                let trule = QuadRule::for_grid(&tmesh, 2).unwrap();

                let sp_rt = FunctionSpace::new(
                    &tmesh,
                    ef(Family::RaviartThomas, 2, Variant::Legendre, None),
                    Continuity::Continuous,
                    &[],
                )
                .unwrap();
                let owned_dofs = sp_rt.index_map().num_owned();
                let local_dofs = sp_rt.index_map().num_local();
                let (g0, _) = sp_rt.index_map().owned_range();
                let mut u_init = vec![F::narrow(0.0); local_dofs * 2];
                for i in 0..owned_dofs {
                    let g = g0 as u64 + i as u64;
                    u_init[2 * i] = F::narrow(((g * 17 + 3) % 97) as f64 / 50.0 - 1.0);
                    u_init[2 * i + 1] = F::narrow(((g * 31 + 7) % 89) as f64 / 45.0 - 1.0);
                }
                let mut u = GridFunction::<_, Complex<F>>::from_coefficients(
                    &sp_rt,
                    DeviceBuffer::from_host(&c, &u_init).unwrap(),
                )
                .unwrap();
                u.update_ghosts().unwrap();
                let bu = u.evaluate(&trule, Op::Value).unwrap();
                let comps = bu.components();

                // Populate owned cells of `v` deterministically and poison ghost cells with NaN.
                let mut v = FunctionFields::uninit(&tmesh, &trule, comps).unwrap();
                let cb = &tmesh.cell_blocks()[0];
                let num_owned = cb.index_map.num_owned();
                let nq = v.num_points(0);
                let tile = v.tile();
                for ch in v.block_mut(0) {
                    let mut tiled = vec![F::narrow(f64::NAN); ch.data.len()];
                    for lc in 0..ch.num_cells {
                        let gc = ch.first_cell + lc;
                        if gc < num_owned {
                            for q in 0..nq {
                                for k in 0..comps {
                                    let dst = ((lc / tile) * nq * comps + q * comps + k) * tile
                                        + lc % tile;
                                    let val = ((gc * 13 + q * 7 + k * 5 + comm.rank() * 3) % 73)
                                        as f64
                                        / 36.0
                                        - 1.0;
                                    tiled[dst] = F::narrow(val);
                                }
                            }
                        }
                    }
                    ch.data.write_host(&tiled).unwrap();
                }

                let btv = sp_rt
                    .integrate_basis(&trule, &v, Op::Value)
                    .unwrap()
                    .to_host()
                    .unwrap();
                assert!(
                    btv.iter().all(|x| x.widen().is_finite()),
                    "NaN leaked from ghost cell"
                );
                assert!(
                    bits(&btv[owned_dofs * 2..]).iter().all(|&w| w == 0),
                    "ghost tail not bitwise +0.0 on rank {}",
                    comm.rank()
                );

                // Distributed global adjoint check: Σ_r ⟨Bu, v⟩_{owned_cells} == Σ_r ⟨u, Bᵀv⟩_{owned_dofs}.
                let bu_h = bu.to_host_cell_major(0).unwrap();
                let v_h = v.to_host_cell_major(0).unwrap();
                let ps = trule.get(Cell2::Triangle).unwrap();
                let detj = reference::detj(&tmesh, 0, ps.points()).unwrap();
                let mut local_lhs = 0.0_f64;
                let mut local_norm = 0.0_f64;
                for cell_i in 0..num_owned {
                    for q in 0..nq {
                        let wj = ps.weights()[q] * detj[cell_i * nq + q].abs();
                        let base = (cell_i * nq + q) * comps;
                        for k in 0..comps {
                            let (a, bv) = (bu_h[base + k].widen(), v_h[base + k].widen());
                            local_lhs += wj * a * bv;
                            local_norm += wj * (a * a + bv * bv);
                        }
                    }
                }
                let u_h = u.coefficients().to_host().unwrap();
                let mut local_rhs = 0.0_f64;
                for i in 0..owned_dofs * 2 {
                    local_rhs += u_h[i].widen() * btv[i].widen();
                }
                let global_lhs = comm.sum(local_lhs);
                let global_rhs = comm.sum(local_rhs);
                let global_norm = comm.sum(local_norm);
                let tol = tol_for::<F>() * (global_lhs.abs() + global_norm + 1.0);
                assert!(
                    (global_lhs - global_rhs).abs() <= tol,
                    "ThreadComm RT2 ranks={ranks}: lhs={global_lhs:e} rhs={global_rhs:e} tol={tol:e}"
                );

                // Also test 3D tet N1curl p=2 (dense transforms + ghosts) on 2 ranks.
                if ranks == 2 {
                    let mut c3 = tet_host.chunk(comm.rank(), comm.size());
                    c3.tags.clear();
                    c3.tag_names.clear();
                    let mut m3 = c3
                        .builder::<F, D3, D3>(&c)
                        .unwrap()
                        .ghosts(GhostMode::SharedFacet)
                        .build_on(comm.clone())
                        .unwrap();
                    m3.create_entities(1).unwrap();
                    m3.create_entities(2).unwrap();
                    let r3 = QuadRule::for_grid(&m3, 2).unwrap();
                    let sp3 = FunctionSpace::new(
                        &m3,
                        ef(Family::N1curl, 2, Variant::Legendre, None),
                        Continuity::Continuous,
                        &[],
                    )
                    .unwrap();
                    assert!(sp3.dofmap(0).dense_transforms);
                    let od3 = sp3.index_map().num_owned();
                    let ld3 = sp3.index_map().num_local();
                    let (g3, _) = sp3.index_map().owned_range();
                    let mut u3_init = vec![F::narrow(0.0); ld3];
                    for (i, slot) in u3_init.iter_mut().enumerate().take(od3) {
                        let g = g3 as u64 + i as u64;
                        *slot = F::narrow(((g * 19 + 5) % 83) as f64 / 40.0 - 1.0);
                    }
                    let mut u3 = GridFunction::<_, F>::from_coefficients(
                        &sp3,
                        DeviceBuffer::from_host(&c, &u3_init).unwrap(),
                    )
                    .unwrap();
                    u3.update_ghosts().unwrap();
                    let bu3 = u3.evaluate(&r3, Op::Curl).unwrap();
                    let mut v3 = FunctionFields::uninit(&m3, &r3, 3).unwrap();
                    fill_fields_det(&mut v3, 313 + comm.rank() as u64);
                    let btv3 = sp3
                        .integrate_basis(&r3, &v3, Op::Curl)
                        .unwrap()
                        .to_host()
                        .unwrap();
                    assert!(bits(&btv3[od3..]).iter().all(|&w| w == 0));
                    let bu3_h = bu3.to_host_cell_major(0).unwrap();
                    let v3_h = v3.to_host_cell_major(0).unwrap();
                    let ps3 = r3.get(Cell3::Tetrahedron).unwrap();
                    let detj3 = reference::detj(&m3, 0, ps3.points()).unwrap();
                    let no3 = m3.cell_blocks()[0].index_map.num_owned();
                    let nq3 = ps3.len();
                    let mut l3 = 0.0_f64;
                    let mut n3 = 0.0_f64;
                    for ci in 0..no3 {
                        for q in 0..nq3 {
                            let wj = ps3.weights()[q] * detj3[ci * nq3 + q].abs();
                            let base = (ci * nq3 + q) * 3;
                            for k in 0..3 {
                                let (a, bv) = (bu3_h[base + k].widen(), v3_h[base + k].widen());
                                l3 += wj * a * bv;
                                n3 += wj * (a * a + bv * bv);
                            }
                        }
                    }
                    let u3_h = u3.coefficients().to_host().unwrap();
                    let r3_loc: f64 = (0..od3).map(|i| u3_h[i].widen() * btv3[i].widen()).sum();
                    let (gl3, gr3, gn3) = (comm.sum(l3), comm.sum(r3_loc), comm.sum(n3));
                    let tol3 = tol_for::<F>() * (gl3.abs() + gn3 + 1.0);
                    assert!(
                        (gl3 - gr3).abs() <= tol3,
                        "ThreadComm tet N1curl2 Curl: lhs={gl3:e} rhs={gr3:e} tol={tol3:e}"
                    );
                }
            });
        }
    }

    #[test]
    fn integrate_basis_threadcomm_owned_only_and_ghost_zeroing() {
        let client = test_client();
        run_threadcomm_distributed::<f32>();
        if supports::<f64>(&client) {
            run_threadcomm_distributed::<f64>();
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn check_block_invariance<F: Real>(
        client: &Client,
        cell: CellType,
        degree: u32,
        dim: usize,
        layout: EvalLayout,
        block_size: usize,
        num_cells: usize,
        num_points: usize,
        values_chunks: &[QuadChunk<F>],
        w_tab: &DeviceBuffer<F>,
        mat_chunks: Option<&[QuadChunk<F>]>,
        detj_chunks: Option<&[QuadChunk<F>]>,
        flags: Option<&DeviceBuffer<u32>>,
        sizes: &[usize],
        min_e_chunks: usize,
        strategy: Strategy,
        label: &str,
    ) {
        let kind = if layout.parts == 1 {
            KernelKind::FunctionEval
        } else {
            KernelKind::FunctionEvalComplex
        };
        let e_per_cell = dim * block_size * layout.parts;
        let mut ref_host: Option<Vec<F>> = None;
        for &n in sizes {
            let mut e_chunks = {
                let per_chunk = chunk_cells::<F>(client, e_per_cell, VECTOR_PAD).unwrap();
                alloc_chunks::<F>(client, num_cells, e_per_cell, VECTOR_PAD, per_chunk).unwrap()
            };
            assert!(
                e_chunks.len() >= min_e_chunks,
                "{label}: expected >= {min_e_chunks} E-vector chunks, got {}",
                e_chunks.len()
            );
            let (_, plans) =
                run_eval_at_size_with_strategy_plans(kind, strategy, n, num_cells > 0, || {
                    integrate_block(
                        client,
                        cell,
                        degree,
                        dim,
                        layout,
                        block_size,
                        num_cells,
                        num_cells,
                        num_points,
                        values_chunks,
                        w_tab,
                        mat_chunks,
                        detj_chunks,
                        flags,
                        &mut e_chunks,
                    )
                    .unwrap();
                });
            if strategy == Strategy::Cooperative
                && num_cells > 0
                && num_points >= 2
                && DeviceClass::for_client(client) == DeviceClass::Gpu
            {
                assert!(
                    plans.iter().all(|p| p.units_per_group > 1),
                    "{label}: expected cooperative units_per_group > 1 on GPU for nq={num_points}: {plans:?}"
                );
            }
            // Verify the full padded E-vector (including last-cell VECTOR_PAD tail copies, G6).
            let mut got = Vec::new();
            let width = block_size * layout.parts;
            for ch in &e_chunks {
                let raw = ch.data.to_host().unwrap();
                let padded = ch.num_cells.next_multiple_of(VECTOR_PAD);
                if ch.num_cells > 0 {
                    for r in 0..dim * width {
                        let last_val = raw[r * padded + (ch.num_cells - 1)];
                        for c in ch.num_cells..padded {
                            assert_eq!(
                                raw[r * padded + c].widen().to_bits(),
                                last_val.widen().to_bits(),
                                "{label} {strategy:?} N={n}: padding cell {c} != last cell {} in row {r}",
                                ch.num_cells - 1
                            );
                        }
                    }
                }
                got.extend_from_slice(&raw);
            }
            if let Some(ref want) = ref_host {
                assert_slices_match(&format!("{label} {strategy:?} N={n}"), &got, want);
            } else {
                ref_host = Some(got);
            }
        }
    }

    fn run_strategy_vector_size_invariance<F: Real + FieldScalar<Real = F>>(
        client: &Client,
        strategy: Strategy,
    ) where
        Complex<F>: FieldScalar<Real = F>,
    {
        let sizes = vector_sizes(client, size_of::<F>());
        let tile = 16usize;

        // 1) Section 16 small lengths: 0, 1, 15, 16, 17 across real & complex, all 8 EvalModes,
        //    including tetrahedral dense transforms and flipped 3D surfaces.
        for len in [0usize, 1, 15, 16, 17] {
            let m2 = build_mesh_with_entities::<F, D2, D2>(
                square_box(Cell2::Triangle, 3, 2)
                    .perturbed(0.03)
                    .first_cells(len),
                client,
            );
            let r2 = QuadRule::for_grid(&m2, 2).unwrap();
            let sp2 = FunctionSpace::new(
                &m2,
                ef(Family::Lagrange, 2, Variant::Nodal(NodeFamily::Gll), None),
                Continuity::Continuous,
                &[2],
            )
            .unwrap();
            for op in [Op::Value, Op::Grad] {
                let op_vs = if op == Op::Value { 1 } else { 2 };
                let mut vr = with_quad_tile(tile, || {
                    FunctionFields::uninit(&m2, &r2, 2 * op_vs).unwrap()
                });
                let mut vc = with_quad_tile(tile, || {
                    FunctionFields::uninit(&m2, &r2, 4 * op_vs).unwrap()
                });
                fill_fields_det(&mut vr, 100 + len as u64);
                fill_fields_det(&mut vc, 200 + len as u64);
                let mut ref_r: Option<Vec<F>> = None;
                let mut ref_c: Option<Vec<F>> = None;
                for &n in &sizes {
                    let hr = with_quad_tile(tile, || {
                        run_eval_at_size_with_strategy(
                            KernelKind::FunctionEval,
                            strategy,
                            n,
                            len > 0,
                            || {
                                sp2.integrate_basis(&r2, &vr, op)
                                    .unwrap()
                                    .to_host()
                                    .unwrap()
                            },
                        )
                    });
                    let hc = with_quad_tile(tile, || {
                        run_eval_at_size_with_strategy(
                            KernelKind::FunctionEvalComplex,
                            strategy,
                            n,
                            len > 0,
                            || {
                                sp2.integrate_basis(&r2, &vc, op)
                                    .unwrap()
                                    .to_host()
                                    .unwrap()
                            },
                        )
                    });
                    if let Some(ref w) = ref_r {
                        assert_slices_match(
                            &format!("2D real {strategy:?} len={len} {op:?} N={n}"),
                            &hr,
                            w,
                        );
                    } else {
                        ref_r = Some(hr);
                    }
                    if let Some(ref w) = ref_c {
                        assert_slices_match(
                            &format!("2D cx {strategy:?} len={len} {op:?} N={n}"),
                            &hc,
                            w,
                        );
                    } else {
                        ref_c = Some(hc);
                    }
                }
                if len == 17 {
                    let plain = vr.to_host_cell_major(0).unwrap();
                    let mut vr1 =
                        with_quad_tile(1, || FunctionFields::uninit(&m2, &r2, 2 * op_vs).unwrap());
                    vr1.block_mut(0)[0].data.write_host(&plain).unwrap();
                    let t1 = with_quad_tile(1, || {
                        run_eval_at_size_with_strategy(
                            KernelKind::FunctionEval,
                            strategy,
                            1,
                            true,
                            || {
                                sp2.integrate_basis(&r2, &vr1, op)
                                    .unwrap()
                                    .to_host()
                                    .unwrap()
                            },
                        )
                    });
                    assert_slices_match(
                        &format!("2D {strategy:?} tile=1 vs 16 {op:?}"),
                        &t1,
                        ref_r.as_ref().unwrap(),
                    );
                    if strategy != Strategy::Loops {
                        let lr = with_quad_tile(tile, || {
                            run_eval_at_size_with_strategy(
                                KernelKind::FunctionEval,
                                Strategy::Loops,
                                1,
                                true,
                                || {
                                    sp2.integrate_basis(&r2, &vr, op)
                                        .unwrap()
                                        .to_host()
                                        .unwrap()
                                },
                            )
                        });
                        let lc = with_quad_tile(tile, || {
                            run_eval_at_size_with_strategy(
                                KernelKind::FunctionEvalComplex,
                                Strategy::Loops,
                                1,
                                true,
                                || {
                                    sp2.integrate_basis(&r2, &vc, op)
                                        .unwrap()
                                        .to_host()
                                        .unwrap()
                                },
                            )
                        });
                        assert_strategy_vs_loops(
                            &format!("2D real {strategy:?} vs Loops {op:?}"),
                            strategy,
                            ref_r.as_ref().unwrap(),
                            &lr,
                        );
                        assert_strategy_vs_loops(
                            &format!("2D cx {strategy:?} vs Loops {op:?}"),
                            strategy,
                            ref_c.as_ref().unwrap(),
                            &lc,
                        );
                    }
                }
            }
            if len == 17 {
                let extra_cases = [
                    (
                        ef(
                            Family::Lagrange,
                            0,
                            Variant::Nodal(NodeFamily::Equispaced),
                            None,
                        ),
                        Continuity::Discontinuous,
                        Op::Value,
                        1usize,
                        "2D DG0 Value",
                    ),
                    (
                        ef(Family::N1curl, 2, Variant::Legendre, None),
                        Continuity::Continuous,
                        Op::Value,
                        2usize,
                        "2D N1curl Value",
                    ),
                    (
                        ef(Family::N1curl, 2, Variant::Legendre, None),
                        Continuity::Continuous,
                        Op::Curl,
                        1usize,
                        "2D N1curl Curl",
                    ),
                    (
                        ef(
                            Family::Lagrange,
                            2,
                            Variant::Legendre,
                            Some(MapType::L2Piola),
                        ),
                        Continuity::Discontinuous,
                        Op::Value,
                        1usize,
                        "2D L2Piola Value",
                    ),
                    (
                        ef(Family::RaviartThomas, 2, Variant::Legendre, None),
                        Continuity::Continuous,
                        Op::Value,
                        2usize,
                        "2D RT Value",
                    ),
                    (
                        ef(Family::RaviartThomas, 2, Variant::Legendre, None),
                        Continuity::Continuous,
                        Op::Div,
                        1usize,
                        "2D RT Div",
                    ),
                ];
                for (idx, (fam, cont, op, op_vs, tag)) in extra_cases.into_iter().enumerate() {
                    let sp = FunctionSpace::new(&m2, fam, cont, &[]).unwrap();
                    let mut vr =
                        with_quad_tile(tile, || FunctionFields::uninit(&m2, &r2, op_vs).unwrap());
                    let mut vc = with_quad_tile(tile, || {
                        FunctionFields::uninit(&m2, &r2, op_vs * 2).unwrap()
                    });
                    fill_fields_det(&mut vr, 400 + idx as u64);
                    fill_fields_det(&mut vc, 500 + idx as u64);
                    let (mut rr, mut rc): (Option<Vec<F>>, Option<Vec<F>>) = (None, None);
                    for &n in &sizes {
                        let hr = with_quad_tile(tile, || {
                            run_eval_at_size_with_strategy(
                                KernelKind::FunctionEval,
                                strategy,
                                n,
                                true,
                                || sp.integrate_basis(&r2, &vr, op).unwrap().to_host().unwrap(),
                            )
                        });
                        let hc = with_quad_tile(tile, || {
                            run_eval_at_size_with_strategy(
                                KernelKind::FunctionEvalComplex,
                                strategy,
                                n,
                                true,
                                || sp.integrate_basis(&r2, &vc, op).unwrap().to_host().unwrap(),
                            )
                        });
                        if let Some(ref w) = rr {
                            assert_slices_match(&format!("{tag} {strategy:?} real N={n}"), &hr, w);
                        } else {
                            rr = Some(hr);
                        }
                        if let Some(ref w) = rc {
                            assert_slices_match(&format!("{tag} {strategy:?} cx N={n}"), &hc, w);
                        } else {
                            rc = Some(hc);
                        }
                    }
                    if strategy != Strategy::Loops {
                        let lr = with_quad_tile(tile, || {
                            run_eval_at_size_with_strategy(
                                KernelKind::FunctionEval,
                                Strategy::Loops,
                                1,
                                true,
                                || sp.integrate_basis(&r2, &vr, op).unwrap().to_host().unwrap(),
                            )
                        });
                        let lc = with_quad_tile(tile, || {
                            run_eval_at_size_with_strategy(
                                KernelKind::FunctionEvalComplex,
                                Strategy::Loops,
                                1,
                                true,
                                || sp.integrate_basis(&r2, &vc, op).unwrap().to_host().unwrap(),
                            )
                        });
                        assert_strategy_vs_loops(
                            &format!("{tag} {strategy:?} vs Loops real"),
                            strategy,
                            rr.as_ref().unwrap(),
                            &lr,
                        );
                        assert_strategy_vs_loops(
                            &format!("{tag} {strategy:?} vs Loops cx"),
                            strategy,
                            rc.as_ref().unwrap(),
                            &lc,
                        );
                    }
                }
            }
        }

        // Tet N1curl p = 2 Curl (dense M_cᵀ) and flipped 3D surface RT p = 2 Value/Div at len = 17.
        {
            let tet = build_mesh_with_entities::<F, D3, D3>(
                cube_box(Cell3::Tetrahedron, 2, 1).first_cells(17),
                client,
            );
            let r3 = QuadRule::for_grid(&tet, 2).unwrap();
            let sp3 = FunctionSpace::new(
                &tet,
                ef(Family::N1curl, 2, Variant::Legendre, None),
                Continuity::Continuous,
                &[],
            )
            .unwrap();
            let mut v3c = with_quad_tile(tile, || FunctionFields::uninit(&tet, &r3, 6).unwrap());
            fill_fields_det(&mut v3c, 301);
            let mut ref_c: Option<Vec<F>> = None;
            for &n in &sizes {
                let hc = with_quad_tile(tile, || {
                    run_eval_at_size_with_strategy(
                        KernelKind::FunctionEvalComplex,
                        strategy,
                        n,
                        true,
                        || {
                            sp3.integrate_basis(&r3, &v3c, Op::Curl)
                                .unwrap()
                                .to_host()
                                .unwrap()
                        },
                    )
                });
                if let Some(ref w) = ref_c {
                    assert_slices_match(&format!("tet curl {strategy:?} cx N={n}"), &hc, w);
                } else {
                    ref_c = Some(hc);
                }
            }
            if strategy != Strategy::Loops {
                let lc = with_quad_tile(tile, || {
                    run_eval_at_size_with_strategy(
                        KernelKind::FunctionEvalComplex,
                        Strategy::Loops,
                        1,
                        true,
                        || {
                            sp3.integrate_basis(&r3, &v3c, Op::Curl)
                                .unwrap()
                                .to_host()
                                .unwrap()
                        },
                    )
                });
                assert_strategy_vs_loops(
                    &format!("tet curl {strategy:?} vs Loops cx"),
                    strategy,
                    ref_c.as_ref().unwrap(),
                    &lc,
                );
            }

            let mut surf = build_mesh_with_entities::<F, D2, D3>(
                sphere(1, 2).with_flipped_cells(5, 0.5).first_cells(17),
                client,
            );
            surf.orient(OrientationRule::AwayFrom([0.0, 0.0, 0.0]))
                .unwrap();
            let rs = QuadRule::for_grid(&surf, 2).unwrap();
            let sps = FunctionSpace::new(
                &surf,
                ef(Family::RaviartThomas, 2, Variant::Legendre, None),
                Continuity::Continuous,
                &[],
            )
            .unwrap();
            for (op, op_vs) in [(Op::Value, 3usize), (Op::Div, 1usize)] {
                let mut vs =
                    with_quad_tile(tile, || FunctionFields::uninit(&surf, &rs, op_vs).unwrap());
                fill_fields_det(&mut vs, 311 + op_vs as u64);
                let mut ref_r: Option<Vec<F>> = None;
                for &n in &sizes {
                    let hr = with_quad_tile(tile, || {
                        run_eval_at_size_with_strategy(
                            KernelKind::FunctionEval,
                            strategy,
                            n,
                            true,
                            || {
                                sps.integrate_basis(&rs, &vs, op)
                                    .unwrap()
                                    .to_host()
                                    .unwrap()
                            },
                        )
                    });
                    if let Some(ref w) = ref_r {
                        assert_slices_match(&format!("surf RT {strategy:?} {op:?} N={n}"), &hr, w);
                    } else {
                        ref_r = Some(hr);
                    }
                }
                if strategy != Strategy::Loops {
                    let lr = with_quad_tile(tile, || {
                        run_eval_at_size_with_strategy(
                            KernelKind::FunctionEval,
                            Strategy::Loops,
                            1,
                            true,
                            || {
                                sps.integrate_basis(&rs, &vs, op)
                                    .unwrap()
                                    .to_host()
                                    .unwrap()
                            },
                        )
                    });
                    assert_strategy_vs_loops(
                        &format!("surf RT {strategy:?} vs Loops {op:?}"),
                        strategy,
                        ref_r.as_ref().unwrap(),
                        &lr,
                    );
                }
            }
        }

        // 2) Section 16 large length: 10^6 + 3 cells at p = 1 (Value) and p = 2 (Grad), real & complex.
        let make_synth_chunks = |count: usize, per_cell: usize, align: usize, salt: usize| {
            let per_chunk = chunk_cells::<F>(client, per_cell, align).unwrap();
            let mut chunks = alloc_chunks::<F>(client, count, per_cell, align, per_chunk).unwrap();
            for (ci, ch) in chunks.iter_mut().enumerate() {
                let host: Vec<F> = (0..ch.data.len())
                    .map(|i| {
                        let v =
                            ((i.wrapping_mul(29) ^ (ci * 131 + salt)) % 1009) as f64 / 500.0 - 1.0;
                        F::narrow(v)
                    })
                    .collect();
                ch.data = DeviceBuffer::from_host(client, &host).unwrap();
            }
            chunks
        };
        {
            let count = 1_000_003usize;
            // For `Cooperative`, use a multi-point rule (`nq = 3`, `leaves = 2`) so the transpose
            // reduction tree and `group_sum` (`units_per_group > 1` on GPU) run at scale.
            let rule = if strategy == Strategy::Cooperative {
                QuadRule::<F, D2>::new(client, &[Cell2::Triangle], 2, QuadratureType::Default)
                    .unwrap()
            } else {
                QuadRule::<F, D2>::gauss(client, &[Cell2::Triangle], 1).unwrap()
            };
            let ps = rule.get(Cell2::Triangle).unwrap();
            let nq = ps.len();
            if strategy == Strategy::Cooperative {
                assert!(
                    nq >= 2,
                    "expected multi-point rule for cooperative transpose"
                );
            }
            let el1 = ef(
                Family::Lagrange,
                1,
                Variant::Nodal(NodeFamily::Equispaced),
                None,
            )
            .element(CellType::Triangle)
            .unwrap();
            let wtab1 = ps.tabulate_element_weighted(&el1, 0).unwrap();
            let el2 = ef(Family::Lagrange, 2, Variant::Nodal(NodeFamily::Gll), None)
                .element(CellType::Triangle)
                .unwrap();
            let wtab2 = ps.tabulate_element_weighted(&el2, 1).unwrap();
            let pinv_chunks = make_synth_chunks(count, nq * 4, tile, 0x201);
            // Mix positive and negative det J to exercise `abs_detj` sign handling at scale.
            let det_chunks = make_synth_chunks(count, nq, tile, 0x205);
            for parts in [1usize, 2] {
                let v1 = make_synth_chunks(count, nq * parts, tile, 0x100 + parts);
                check_block_invariance(
                    client,
                    CellType::Triangle,
                    1,
                    el1.dim(),
                    EvalLayout {
                        tdim: 2,
                        gdim: 2,
                        tile,
                        parts,
                        mode: EvalMode::IdentityValue,
                    },
                    1,
                    count,
                    nq,
                    &v1,
                    &wtab1,
                    None,
                    Some(&det_chunks),
                    None,
                    &sizes,
                    1,
                    strategy,
                    &format!("p1 Value 1e6+3 parts={parts}"),
                );
                let v2 = make_synth_chunks(count, nq * 2 * parts, tile, 0x200 + parts);
                check_block_invariance(
                    client,
                    CellType::Triangle,
                    2,
                    el2.dim(),
                    EvalLayout {
                        tdim: 2,
                        gdim: 2,
                        tile,
                        parts,
                        mode: EvalMode::IdentityGrad,
                    },
                    1,
                    count,
                    nq,
                    &v2,
                    &wtab2,
                    Some(&pinv_chunks),
                    Some(&det_chunks),
                    None,
                    &sizes,
                    1,
                    strategy,
                    &format!("p2 Grad 1e6+3 parts={parts}"),
                );
            }
        }

        // 3) Section 16 p = 3 length: 16k + 3 cells (`Tetrahedron` N1curl p = 3, Op::Curl) with
        //    lowered `max_page_size` so E-vector spans >= 3 chunks, real & complex.
        {
            let count = 16 * 1024 + 3;
            let rule = if strategy == Strategy::Cooperative {
                QuadRule::<F, D3>::new(client, &[Cell3::Tetrahedron], 3, QuadratureType::Default)
                    .unwrap()
            } else {
                QuadRule::<F, D3>::gauss(client, &[Cell3::Tetrahedron], 1).unwrap()
            };
            let ps = rule.get(Cell3::Tetrahedron).unwrap();
            let nq = ps.len();
            if strategy == Strategy::Cooperative {
                assert!(
                    nq >= 2,
                    "expected multi-point rule for cooperative transpose"
                );
            }
            let el3 = ef(Family::N1curl, 3, Variant::Legendre, None)
                .element(CellType::Tetrahedron)
                .unwrap();
            let wtab3 = ps.tabulate_element_weighted(&el3, 1).unwrap();
            for parts in [1usize, 2] {
                let mut props = client.properties().clone();
                props.memory.max_page_size = (5120 * el3.dim() * parts * size_of::<F>()) as u64;
                with_properties(props, || {
                    let v3 = make_synth_chunks(count, nq * 3 * parts, tile, 0x300 + parts);
                    let jac3 = make_synth_chunks(count, nq * 9, tile, 0x310);
                    let det3 = make_synth_chunks(count, nq, tile, 0x320);
                    check_block_invariance(
                        client,
                        CellType::Tetrahedron,
                        3,
                        el3.dim(),
                        EvalLayout {
                            tdim: 3,
                            gdim: 3,
                            tile,
                            parts,
                            mode: EvalMode::CovariantCurl3d,
                        },
                        1,
                        count,
                        nq,
                        &v3,
                        &wtab3,
                        Some(&jac3),
                        Some(&det3),
                        None,
                        &sizes,
                        3,
                        strategy,
                        &format!("p3 Curl 16k+3 parts={parts}"),
                    );
                });
            }
        }
    }

    /// Section 8 & 16 vector-size invariance for transpose `FunctionEval` (`PARTS = 1`) and
    /// `FunctionEvalComplex` (`PARTS = 2`) under `loops` at lengths `0, 1, 15, 16, 17`,
    /// `10^6 + 3` (`p = 1–2`) and `16k + 3` (`p = 3`, multi-chunk).
    #[test]
    fn integrate_basis_loops_vector_size_invariance() {
        let client = test_client();
        run_strategy_vector_size_invariance::<f32>(&client, Strategy::Loops);
        if supports::<f64>(&client) {
            run_strategy_vector_size_invariance::<f64>(&client, Strategy::Loops);
        }
    }

    /// Section 8 & 16 vector-size invariance for transpose `FunctionEval` (`PARTS = 1`) and
    /// `FunctionEvalComplex` (`PARTS = 2`) under `direct` (`p <= 4`) at lengths `0, 1, 15, 16, 17`,
    /// `10^6 + 3` (`p = 1–2`) and `16k + 3` (`p = 3`, multi-chunk).
    #[test]
    fn integrate_basis_direct_vector_size_invariance() {
        let client = test_client();
        run_strategy_vector_size_invariance::<f32>(&client, Strategy::Direct);
        if supports::<f64>(&client) {
            run_strategy_vector_size_invariance::<f64>(&client, Strategy::Direct);
        }
    }

    /// Section 8 & 16 vector-size invariance for transpose `FunctionEval` (`PARTS = 1`) and
    /// `FunctionEvalComplex` (`PARTS = 2`) under `shared` at lengths `0, 1, 15, 16, 17`,
    /// `10^6 + 3` (`p = 1–2`) and `16k + 3` (`p = 3`, multi-chunk).
    #[test]
    fn integrate_basis_shared_vector_size_invariance() {
        let client = test_client();
        run_strategy_vector_size_invariance::<f32>(&client, Strategy::Shared);
        if supports::<f64>(&client) {
            run_strategy_vector_size_invariance::<f64>(&client, Strategy::Shared);
        }
    }

    /// Section 8 & 16 vector-size invariance for transpose `FunctionEval` (`PARTS = 1`) and
    /// `FunctionEvalComplex` (`PARTS = 2`) under `cooperative` at lengths `0, 1, 15, 16, 17`,
    /// `10^6 + 3` (`p = 1–2`) and `16k + 3` (`p = 3`, multi-chunk).
    #[test]
    fn integrate_basis_cooperative_vector_size_invariance() {
        let client = test_client();
        run_strategy_vector_size_invariance::<f32>(&client, Strategy::Cooperative);
        if supports::<f64>(&client) {
            run_strategy_vector_size_invariance::<f64>(&client, Strategy::Cooperative);
        }
    }

    /// Transpose `cooperative` invariance across `units_per_group ∈ {1, 2, 4, 8}` (capped by the
    /// device's cube unit limit for C21 safety) and multi-slot cubes with inactive trailing slots,
    /// real and complex.
    #[test]
    fn integrate_basis_cooperative_units_per_group_invariance() {
        fn run<F: Real + FieldScalar<Real = F>>(client: &Client)
        where
            Complex<F>: FieldScalar<Real = F>,
        {
            let orig = client.properties();
            let own = 1u32
                << orig
                    .hardware
                    .max_units_per_cube
                    .min(orig.hardware.max_cube_dim.0)
                    .ilog2();
            // Curved 3D tetrahedra (17 cells) with Gauss degree 5 (`nq = 27` -> `L = 16` leaves).
            let tet = build_mesh_with_entities::<F, D3, D3>(
                cube_box(Cell3::Tetrahedron, 2, 2)
                    .perturbed(0.03)
                    .first_cells(17),
                client,
            );
            let rule = QuadRule::for_grid(&tet, 5).unwrap();
            let nq_tet = rule.get(Cell3::Tetrahedron).unwrap().len();
            assert_eq!(
                nq_tet, 27,
                "expected 27 quadrature points for Gauss degree 5 on tetrahedron"
            );
            assert_eq!(
                coop::leaves(nq_tet),
                16,
                "expected L = 16 leaves for nq = 27"
            );
            let sp_lag = FunctionSpace::new(
                &tet,
                ef(Family::Lagrange, 2, Variant::Nodal(NodeFamily::Gll), None),
                Continuity::Continuous,
                &[2],
            )
            .unwrap();
            let sp_n1 = FunctionSpace::new(
                &tet,
                ef(Family::N1curl, 2, Variant::Legendre, None),
                Continuity::Continuous,
                &[],
            )
            .unwrap();
            let tile = 16usize;
            let mut v_val_r =
                with_quad_tile(tile, || FunctionFields::uninit(&tet, &rule, 2).unwrap());
            let mut v_grad_r =
                with_quad_tile(tile, || FunctionFields::uninit(&tet, &rule, 6).unwrap());
            let mut v_grad_c =
                with_quad_tile(tile, || FunctionFields::uninit(&tet, &rule, 12).unwrap());
            let mut v_curl_c =
                with_quad_tile(tile, || FunctionFields::uninit(&tet, &rule, 6).unwrap());
            fill_fields_det(&mut v_val_r, 701);
            fill_fields_det(&mut v_grad_r, 702);
            fill_fields_det(&mut v_grad_c, 703);
            fill_fields_det(&mut v_curl_c, 704);

            let run_cfg = |cube: u32,
                           vec_ov: VectorSizeOverride,
                           want_upg: u32,
                           multi_slot_cells: Option<usize>,
                           kind: KernelKind,
                           f: &dyn Fn() -> Vec<F>| {
                let fam = if kind == KernelKind::FunctionEval {
                    FunctionStrategyFamily::FunctionEval
                } else {
                    FunctionStrategyFamily::FunctionEvalComplex
                };
                let mut props = orig.clone();
                props.hardware.num_cpu_cores = None;
                props.hardware.max_units_per_cube = cube;
                props.hardware.max_cube_dim.0 = cube;
                let ((out, plans), ran) = with_quad_tile(tile, || {
                    with_properties(props, || {
                        with_vector_size(vec_ov, || {
                            hook::recording(|| {
                                hook::with(
                                    fam,
                                    StrategyOverride::Fixed(Strategy::Cooperative),
                                    || record_plans(f),
                                )
                            })
                        })
                    })
                });
                assert!(
                    ran.contains(&(fam, Strategy::Cooperative)),
                    "cube={cube} {vec_ov:?}: {ran:?}"
                );
                let matching: Vec<_> = plans.iter().filter(|(k, _)| *k == kind).collect();
                assert!(!matching.is_empty(), "no {kind:?} plan for cube={cube}");
                for (_, p) in &matching {
                    assert_eq!(p.units_per_group, want_upg, "cube={cube} {vec_ov:?}");
                    if let Some(active_cells) = multi_slot_cells {
                        let slots = (p.cube_dim.num_elems() / p.units_per_group) as usize;
                        assert!(slots >= 2, "expected multi-slot cube: {p:?}");
                        let actual_vecs = active_cells / p.vector_size;
                        assert_ne!(
                            actual_vecs % slots,
                            0,
                            "expected trailing inactive slot(s) in cube: actual_vecs={actual_vecs}, slots={slots}, {p:?}"
                        );
                    }
                }
                out
            };

            type CaseFn<'a, F> = Box<dyn Fn() -> Vec<F> + 'a>;
            let cases: [(&str, KernelKind, CaseFn<'_, F>); 4] = [
                (
                    "tet lag2 Value real",
                    KernelKind::FunctionEval,
                    Box::new(|| {
                        sp_lag
                            .integrate_basis(&rule, &v_val_r, Op::Value)
                            .unwrap()
                            .to_host()
                            .unwrap()
                    }),
                ),
                (
                    "tet lag2 Grad real",
                    KernelKind::FunctionEval,
                    Box::new(|| {
                        sp_lag
                            .integrate_basis(&rule, &v_grad_r, Op::Grad)
                            .unwrap()
                            .to_host()
                            .unwrap()
                    }),
                ),
                (
                    "tet lag2 Grad cx",
                    KernelKind::FunctionEvalComplex,
                    Box::new(|| {
                        sp_lag
                            .integrate_basis(&rule, &v_grad_c, Op::Grad)
                            .unwrap()
                            .to_host()
                            .unwrap()
                    }),
                ),
                (
                    "tet n1curl2 Curl cx",
                    KernelKind::FunctionEvalComplex,
                    Box::new(|| {
                        sp_n1
                            .integrate_basis(&rule, &v_curl_c, Op::Curl)
                            .unwrap()
                            .to_host()
                            .unwrap()
                    }),
                ),
            ];
            let unit_list: Vec<u32> = [1u32, 2, 4, 8].into_iter().filter(|&u| u <= own).collect();
            for (tag, kind, int_fn) in &cases {
                let fam = if *kind == KernelKind::FunctionEval {
                    FunctionStrategyFamily::FunctionEval
                } else {
                    FunctionStrategyFamily::FunctionEvalComplex
                };
                let loops = with_quad_tile(tile, || {
                    hook::with(fam, StrategyOverride::Fixed(Strategy::Loops), int_fn)
                });
                let one = run_cfg(1, VectorSizeOverride::Scalar, 1, None, *kind, int_fn);
                assert_slices_close(&format!("{tag} coop u=1 vs Loops"), &one, &loops);
                for &u in &unit_list {
                    for vec_ov in [VectorSizeOverride::Scalar, VectorSizeOverride::Widest] {
                        let got = run_cfg(u, vec_ov, u, None, *kind, int_fn);
                        assert_slices_match(&format!("{tag} u={u} {vec_ov:?}"), &got, &one);
                    }
                }
            }

            // Multi-slot cube (`g.slots >= 2`) with trailing inactive slots (`5` cells at `tile = 1`
            // and `Scalar` gives kernel `num_vectors = 5`, while `cube_dim = own.min(8) >= 4` and a
            // degree-2 interval Gauss rule with `nq = 2` gives `leaves = 2`, `slots ∈ {2, 4}`,
            // `5 % slots == 1 != 0`).
            assert!(
                own >= 4,
                "expected at least 4 cube units for multi-slot check (own={own})"
            );
            {
                let int5 = build_mesh_with_entities::<F, D1, D1>(interval_box(5, 1), client);
                let r1 = QuadRule::for_grid(&int5, 2).unwrap();
                let nq1 = r1.get(Cell1::Interval).unwrap().len();
                let want_upg = coop::leaves(nq1) as u32;
                assert_eq!(want_upg, 2, "nq1={nq1}");
                let sp1 = FunctionSpace::new(
                    &int5,
                    ef(
                        Family::Lagrange,
                        1,
                        Variant::Nodal(NodeFamily::Equispaced),
                        None,
                    ),
                    Continuity::Continuous,
                    &[],
                )
                .unwrap();
                let mut v1 = with_quad_tile(1, || FunctionFields::uninit(&int5, &r1, 1).unwrap());
                fill_fields_det(&mut v1, 711);
                let int1_fn = || {
                    with_quad_tile(1, || {
                        sp1.integrate_basis(&r1, &v1, Op::Grad)
                            .unwrap()
                            .to_host()
                            .unwrap()
                    })
                };
                let ref1 = run_cfg(
                    1,
                    VectorSizeOverride::Scalar,
                    1,
                    None,
                    KernelKind::FunctionEval,
                    &int1_fn,
                );
                let multi_slot = run_cfg(
                    own.min(8),
                    VectorSizeOverride::Scalar,
                    want_upg,
                    Some(5),
                    KernelKind::FunctionEval,
                    &int1_fn,
                );
                assert_slices_match("integrate multi-slot trailing inactive", &multi_slot, &ref1);
            }
        }
        let client = cubecl_reference_client();
        run::<f32>(&client);
        if supports::<f64>(&client) {
            run::<f64>(&client);
        }
    }

    /// M15 gate G1: rank-local validation and allocation errors in `integrate_basis` agree across
    /// ranks (`RemoteFailure` on unaffected ranks per section 7 / ADR-0026) instead of deadlocking
    /// before collective reverse addition.
    #[test]
    fn integrate_basis_agrees_on_single_rank_error() {
        let p1 = ef(
            Family::Lagrange,
            1,
            Variant::Nodal(NodeFamily::Equispaced),
            None,
        );
        let build_p1 = |host: &tetraloma_testing::HostMesh,
                        client: &Client,
                        comm: &ThreadComm|
         -> Mesh<f32, D2, D2, ThreadComm> {
            let mut ch = host.chunk(comm.rank(), comm.size());
            ch.tags.clear();
            ch.tag_names.clear();
            ch.builder::<f32, D2, D2>(client)
                .unwrap()
                .ghosts(GhostMode::SharedFacet)
                .build_on(comm.clone())
                .unwrap()
        };

        // Drain queued kernels before a rank worker exits on an error path (C17).
        let drain = |client: &Client| {
            let _ = client.sync();
        };

        // Case A: rank 1 passes malformed chunk metadata while rank 0 passes valid inputs.
        let host = square_box(Cell2::Triangle, 4, 1);
        let errs_meta = ThreadComm::run(2, |comm| {
            let client = test_client();
            let mesh = build_p1(&host, &client, &comm);
            let space = FunctionSpace::new(&mesh, p1, Continuity::Continuous, &[]).unwrap();
            let rule = QuadRule::for_grid(&mesh, 2).unwrap();
            let mut vals = FunctionFields::uninit(&mesh, &rule, 1).unwrap();
            fill_fields_det(&mut vals, 901);
            if comm.rank() == 1 {
                vals.block_mut(0)[0].num_cells = usize::MAX;
            }
            let err = space.integrate_basis(&rule, &vals, Op::Value).err();
            drain(&client);
            err
        });
        assert!(matches!(
            errs_meta[0],
            Some(GridError::RemoteFailure { rank: 1 })
        ));
        assert!(matches!(
            errs_meta[1],
            Some(GridError::LengthMismatch { .. })
        ));

        // Case B: rank 1 hits `AllocationTooLarge` under a tighter `max_page_size`.
        let errs_alloc = ThreadComm::run(2, |comm| {
            let client = test_client();
            let mesh = build_p1(&host, &client, &comm);
            let space = FunctionSpace::new(&mesh, p1, Continuity::Continuous, &[]).unwrap();
            let rule = QuadRule::for_grid(&mesh, 2).unwrap();
            let mut vals = FunctionFields::uninit(&mesh, &rule, 1).unwrap();
            fill_fields_det(&mut vals, 902);
            let err = if comm.rank() == 1 {
                let mut props = client.properties().clone();
                props.memory.max_page_size = 64;
                with_properties(props, || {
                    space.integrate_basis(&rule, &vals, Op::Value).err()
                })
            } else {
                space.integrate_basis(&rule, &vals, Op::Value).err()
            };
            drain(&client);
            err
        });
        assert!(matches!(
            errs_alloc[0],
            Some(GridError::RemoteFailure { rank: 1 })
        ));
        assert!(matches!(
            errs_alloc[1],
            Some(GridError::AllocationTooLarge { .. })
        ));

        // Case C (R1-1): `l_vec`, `w_tab`, `detj`, `e_chunks` and `Scatterer::new` index tables
        // all fit on the failing rank while `Scatterer::reverse`'s lazy `Buffers<f32>::all`
        // buffer (`(targets + sent) * width`) exceeds `max_page_size`; `reverse_agreed` must agree
        // before `neighbour_all_to_all_v_bytes`.
        let mut sq_host = square_box(Cell2::Triangle, 8, 1);
        let orig = sq_host.blocks[0].cells.clone();
        sq_host.blocks[0].cells = (0..3)
            .flat_map(|rem| {
                orig.as_chunks::<3>()
                    .0
                    .iter()
                    .enumerate()
                    .filter(move |(c, _)| c % 3 == rem)
                    .flat_map(|(_, tri)| tri.iter().copied())
            })
            .collect();
        let case_c = ThreadComm::run(3, |comm| {
            let client = test_client();
            let rank = comm.rank();
            let mesh = build_p1(&sq_host, &client, &comm);
            let space = FunctionSpace::new(&mesh, p1, Continuity::Continuous, &[]).unwrap();
            let rule = QuadRule::for_grid(&mesh, 1).unwrap();
            let mut vals = FunctionFields::uninit(&mesh, &rule, 1).unwrap();
            fill_fields_det(&mut vals, 903);
            let im = space.index_map();
            let (_, _, send_idx) = im.send_lists();
            let mut seen = vec![false; im.num_owned()];
            let targets = send_idx
                .iter()
                .filter(|&&i| {
                    let first = !seen[i as usize];
                    seen[i as usize] = true;
                    first
                })
                .count();
            let sent = send_idx.len();
            let all_bytes = tetraloma_device::pad_len(targets + sent).unwrap() * size_of::<f32>();
            let l_bytes = tetraloma_device::pad_len(im.num_local()).unwrap() * size_of::<f32>();
            let fits_others = all_bytes > l_bytes
                && all_bytes > VECTOR_PAD * 3 * size_of::<f32>()
                && all_bytes > tetraloma_device::pad_len((targets + 1).max(sent)).unwrap() * 4;
            let fail_rank = comm.min(if fits_others { rank as u64 } else { u64::MAX });
            assert_ne!(fail_rank, u64::MAX, "no rank dominated by Buffers::all");
            let err = if rank as u64 == fail_rank {
                let mut props = client.properties().clone();
                props.memory.max_page_size = (all_bytes - 1) as u64;
                with_properties(props, || {
                    space.integrate_basis(&rule, &vals, Op::Value).err()
                })
            } else {
                space.integrate_basis(&rule, &vals, Op::Value).err()
            };
            drain(&client);
            (fail_rank as usize, all_bytes, err)
        });
        let (fail_rank, expected_bytes) = (case_c[0].0, case_c[case_c[0].0].1);
        for (r, (_, _, err)) in case_c.iter().enumerate() {
            if r == fail_rank {
                assert!(matches!(
                    err,
                    Some(GridError::AllocationTooLarge { bytes, max })
                        if *bytes == expected_bytes && *max == (expected_bytes - 1) as u64
                ));
            } else {
                assert!(matches!(
                    err,
                    Some(GridError::RemoteFailure { rank }) if *rank == fail_rank
                ));
            }
        }

        // Case D (R2-5): post-exchange single-rank error (completing `neighbour_all_to_all_v_bytes`
        // on all ranks and returning an error on rank 1 only) agrees via `reverse_agreed` so rank
        // 0 receives `RemoteFailure { rank: 1 }` instead of deadlocking.
        #[derive(Clone)]
        struct FailAfterExchange {
            inner: ThreadComm,
            armed: std::rc::Rc<std::cell::Cell<bool>>,
        }
        impl CommDyn for FailAfterExchange {
            fn rank(&self) -> usize {
                self.inner.rank()
            }
            fn size(&self) -> usize {
                self.inner.size()
            }
            fn barrier(&self) {
                self.inner.barrier();
            }
            fn all_reduce_bytes(
                &self,
                buf: &mut [u8],
                dtype: tetraloma_parallel::DType,
                op: tetraloma_parallel::ReduceOp,
            ) {
                self.inner.all_reduce_bytes(buf, dtype, op);
            }
            fn exscan_bytes(
                &self,
                buf: &mut [u8],
                dtype: tetraloma_parallel::DType,
                op: tetraloma_parallel::ReduceOp,
            ) {
                self.inner.exscan_bytes(buf, dtype, op);
            }
            fn all_to_all_v_bytes(
                &self,
                send: &[u8],
                send_counts: &[usize],
                recv: &mut [u8],
                recv_counts: &[usize],
                dtype: tetraloma_parallel::DType,
            ) -> std::result::Result<(), tetraloma_parallel::CommError> {
                self.inner
                    .all_to_all_v_bytes(send, send_counts, recv, recv_counts, dtype)
            }
            fn neighbour_all_to_all_v_bytes(
                &self,
                nb: &tetraloma_parallel::Neighbourhood,
                send: &[u8],
                send_counts: &[usize],
                recv: &mut [u8],
                recv_counts: &[usize],
                dtype: tetraloma_parallel::DType,
            ) -> std::result::Result<(), tetraloma_parallel::CommError> {
                self.inner.neighbour_all_to_all_v_bytes(
                    nb,
                    send,
                    send_counts,
                    recv,
                    recv_counts,
                    dtype,
                )?;
                if self.armed.get() && self.inner.rank() == 1 {
                    return Err(tetraloma_parallel::CommError::TooLarge);
                }
                Ok(())
            }
            fn duplicate(&self) -> std::rc::Rc<dyn CommDyn> {
                std::rc::Rc::new(self.clone())
            }
        }
        let errs_post = ThreadComm::run(2, |inner| {
            let client = test_client();
            let armed = std::rc::Rc::new(std::cell::Cell::new(false));
            let comm = FailAfterExchange {
                inner,
                armed: armed.clone(),
            };
            let mut ch = host.chunk(comm.rank(), comm.size());
            ch.tags.clear();
            ch.tag_names.clear();
            let mesh = ch
                .builder::<f32, D2, D2>(&client)
                .unwrap()
                .ghosts(GhostMode::SharedFacet)
                .build_on(comm.clone())
                .unwrap();
            let space = FunctionSpace::new(&mesh, p1, Continuity::Continuous, &[]).unwrap();
            let rule = QuadRule::for_grid(&mesh, 2).unwrap();
            let mut vals = FunctionFields::uninit(&mesh, &rule, 1).unwrap();
            fill_fields_det(&mut vals, 904);
            armed.set(true);
            let err = space.integrate_basis(&rule, &vals, Op::Value).err();
            drain(&client);
            err
        });
        assert!(matches!(
            errs_post[0],
            Some(GridError::RemoteFailure { rank: 1 })
        ));
        assert!(matches!(errs_post[1], Some(GridError::TooLarge)));
    }

    /// M15 gate G6 (R1-5): raw E-vector tail padding when `tile < VECTOR_PAD` (`tile = 4`), with
    /// `num_owned` non-multiple of `VECTOR_PAD` (`49` owned split across `[32, 17]` + `8` poisoned
    /// ghosts), verifying every padding lane `17..32` (both the `17..20` partial quadrature tile
    /// and the `20..32` `VECTOR_PAD` tail) equals cell `16` bitwise across all offered vector
    /// sizes, and remains consistent after dense `DofTransform(M_cᵀ)` on 3D `N1curl` `p = 2`.
    #[test]
    fn integrate_block_pads_partial_tile_and_vector_pad_tail_from_last_owned_cell() {
        fn run<F: Real>(client: &Client) {
            let tile = 4usize;
            let sizes: Vec<usize> = vector_sizes(client, size_of::<F>())
                .into_iter()
                .filter(|&n| n <= tile)
                .collect();
            let fill_poison = |fields: &mut FunctionFields<F>,
                               num_owned: usize,
                               num_local: usize,
                               per_cell: usize,
                               seed: u64| {
                let padded = num_local.next_multiple_of(tile);
                let mut host = vec![F::narrow(0.0); padded * per_cell];
                let det = det_vec::<F>(num_owned * per_cell, seed);
                for c in 0..padded {
                    for p in 0..per_cell {
                        let idx = ((c / tile) * per_cell + p) * tile + (c % tile);
                        host[idx] = if c < num_owned {
                            det[c * per_cell + p]
                        } else {
                            F::narrow(999.0 + c as f64)
                        };
                    }
                }
                fields.block_mut(0)[0].data.write_host(&host).unwrap();
            };
            let check_tail = |ch: &QuadChunk<F>, rows: usize, label: &str| {
                let host = ch.data.to_host().unwrap();
                let padded = ch.num_cells.next_multiple_of(VECTOR_PAD);
                for r in 0..rows {
                    let last = host[r * padded + (ch.num_cells - 1)].widen().to_bits();
                    for c in ch.num_cells..padded {
                        assert_eq!(
                            host[r * padded + c].widen().to_bits(),
                            last,
                            "{label}: row={r} pad cell={c} != {}",
                            ch.num_cells - 1
                        );
                    }
                }
            };

            // Part 1: 49 owned triangles split across chunks [32, 17] + 8 poisoned ghosts.
            let (num_owned, num_local) = (49usize, 57usize);
            let mesh = build_mesh_with_entities::<F, D2, D2>(
                square_box(Cell2::Triangle, 6, 1).first_cells(num_local),
                client,
            );
            let p1 = ef(
                Family::Lagrange,
                1,
                Variant::Nodal(NodeFamily::Equispaced),
                None,
            );
            let sp = FunctionSpace::new(&mesh, p1, Continuity::Continuous, &[]).unwrap();
            let rule = QuadRule::for_grid(&mesh, 2).unwrap();
            let ps = rule.get(Cell2::Triangle).unwrap();
            let (nq, dim) = (ps.len(), sp.dofmap(0).element.dim());
            let w_tab = ps
                .tabulate_element_weighted(&sp.dofmap(0).element, 0)
                .unwrap();
            let (vals, detj) = with_quad_tile(tile, || {
                let mut v = FunctionFields::<F>::uninit(&mesh, &rule, 1).unwrap();
                fill_poison(&mut v, num_owned, num_local, nq, 0x606);
                (v, tetraloma_geometry::detj_block(&mesh, 0, ps).unwrap())
            });
            let layout = EvalLayout {
                tdim: 2,
                gdim: 2,
                tile,
                parts: 1,
                mode: EvalMode::IdentityValue,
            };
            let mut ref_raw: Option<Vec<F>> = None;
            for &n in &sizes {
                let mut e_chunks =
                    alloc_chunks::<F>(client, num_owned, dim, VECTOR_PAD, 32).unwrap();
                assert_eq!((e_chunks.len(), e_chunks[1].num_cells), (2, 17));
                let poison: Vec<F> = (0..e_chunks[1].data.len())
                    .map(|i| F::narrow(-777.0 - (i % 97) as f64))
                    .collect();
                e_chunks[1].data.write_host(&poison).unwrap();
                with_kind_vector_size(
                    KernelKind::FunctionEval,
                    VectorSizeOverride::Fixed(n),
                    || {
                        hook::with(
                            FunctionStrategyFamily::FunctionEval,
                            StrategyOverride::Fixed(Strategy::Loops),
                            || {
                                integrate_block(
                                    client,
                                    CellType::Triangle,
                                    1,
                                    dim,
                                    layout,
                                    1,
                                    num_owned,
                                    num_local,
                                    nq,
                                    vals.block(0),
                                    &w_tab,
                                    None,
                                    Some(detj.chunks()),
                                    None,
                                    &mut e_chunks,
                                )
                                .unwrap();
                            },
                        );
                    },
                );
                check_tail(&e_chunks[1], dim, &format!("G6 tile=4 N={n}"));
                let raw: Vec<F> = e_chunks
                    .iter()
                    .flat_map(|ch| ch.data.to_host().unwrap())
                    .collect();
                if let Some(prev) = &ref_raw {
                    assert_slices_match(&format!("G6 tile=4 raw N={n}"), &raw, prev);
                } else {
                    ref_raw = Some(raw);
                }
            }

            // Part 2: 3D tet N1curl p = 2 (dense DofTransform) with 17 owned + 7 poisoned ghosts.
            let (tet_owned, tet_local) = (17usize, 24usize);
            let tet = build_mesh_with_entities::<F, D3, D3>(
                with_permuted_vertices(&cube_box(Cell3::Tetrahedron, 2, 1), 41)
                    .first_cells(tet_local),
                client,
            );
            let sp3 = FunctionSpace::new(
                &tet,
                ef(Family::N1curl, 2, Variant::Legendre, None),
                Continuity::Continuous,
                &[],
            )
            .unwrap();
            let r3 = QuadRule::for_grid(&tet, 2).unwrap();
            let ps3 = r3.get(Cell3::Tetrahedron).unwrap();
            let (nq3, dim3) = (ps3.len(), sp3.dofmap(0).element.dim());
            let w_tab3 = ps3
                .tabulate_element_weighted(&sp3.dofmap(0).element, 0)
                .unwrap();
            let (vals3, pinv3, detj3) = with_quad_tile(tile, || {
                let mut v = FunctionFields::<F>::uninit(&tet, &r3, 3).unwrap();
                fill_poison(&mut v, tet_owned, tet_local, nq3 * 3, 0x607);
                (
                    v,
                    tetraloma_geometry::pseudo_inverse_block(&tet, 0, ps3).unwrap(),
                    tetraloma_geometry::detj_block(&tet, 0, ps3).unwrap(),
                )
            });
            let mut e3 = alloc_chunks::<F>(client, tet_owned, dim3, VECTOR_PAD, 32).unwrap();
            let poison3: Vec<F> = (0..e3[0].data.len())
                .map(|i| F::narrow(-555.0 - (i % 73) as f64))
                .collect();
            e3[0].data.write_host(&poison3).unwrap();
            integrate_block(
                client,
                CellType::Tetrahedron,
                2,
                dim3,
                EvalLayout {
                    tdim: 3,
                    gdim: 3,
                    tile,
                    parts: 1,
                    mode: EvalMode::CovariantValue,
                },
                1,
                tet_owned,
                tet_local,
                nq3,
                vals3.block(0),
                &w_tab3,
                Some(pinv3.chunks()),
                Some(detj3.chunks()),
                None,
                &mut e3,
            )
            .unwrap();
            check_tail(&e3[0], dim3, "G6 N1curl p=2 pre-transform");
            super::apply_block_dof_transform(
                &sp3,
                0,
                &mut e3,
                1,
                super::TransformDirection::Transpose,
            )
            .unwrap();
            check_tail(&e3[0], dim3, "G6 N1curl p=2 post-transform");
        }
        let client = test_client();
        run::<f32>(&client);
        if supports::<f64>(&client) {
            run::<f64>(&client);
        }
    }

    #[test]
    fn integrate_block_preserves_deferred_failure_across_multi_subrange_writes() {
        fn run<F: Real>(client: &Client) {
            let tile = 4usize;
            let (num_owned, num_local) = (20usize, 20usize);
            let mesh = build_mesh_with_entities::<F, D2, D2>(
                square_box(Cell2::Triangle, 4, 1).first_cells(num_local),
                client,
            );
            let p1 = ef(
                Family::Lagrange,
                1,
                Variant::Nodal(NodeFamily::Equispaced),
                None,
            );
            let sp = FunctionSpace::new(&mesh, p1, Continuity::Continuous, &[]).unwrap();
            let rule = QuadRule::for_grid(&mesh, 2).unwrap();
            let ps = rule.get(Cell2::Triangle).unwrap();
            let (nq, dim) = (ps.len(), sp.dofmap(0).element.dim());
            let w_tab = ps
                .tabulate_element_weighted(&sp.dofmap(0).element, 0)
                .unwrap();
            let detj = with_quad_tile(tile, || {
                tetraloma_geometry::detj_block(&mesh, 0, ps).unwrap()
            });
            let layout = EvalLayout {
                tdim: 2,
                gdim: 2,
                tile,
                parts: 1,
                mode: EvalMode::IdentityValue,
            };

            let make_split_values = || {
                let mut chunks = alloc_chunks::<F>(client, num_local, nq, tile, 16).unwrap();
                assert_eq!(
                    chunks.len(),
                    2,
                    "expected 2 values chunks [0..16, 16..20] mapping into 1 e_chunk"
                );
                for (ci, ch) in chunks.iter_mut().enumerate() {
                    let host = det_vec::<F>(ch.data.len(), 0x3270 + ci as u64);
                    ch.data.write_host(&host).unwrap();
                }
                chunks
            };

            let run_coop = |vals: &[QuadChunk<F>],
                            e_chunks: &mut [QuadChunk<F>],
                            expected_launches: usize| {
                let (res, strat) = hook::recording(|| {
                    hook::with(
                        FunctionStrategyFamily::FunctionEval,
                        StrategyOverride::Fixed(Strategy::Cooperative),
                        || {
                            integrate_block(
                                client,
                                CellType::Triangle,
                                1,
                                dim,
                                layout,
                                1,
                                num_owned,
                                num_local,
                                nq,
                                vals,
                                &w_tab,
                                None,
                                Some(detj.chunks()),
                                None,
                                e_chunks,
                            )
                        },
                    )
                });
                assert_eq!(
                    strat,
                    vec![
                        (FunctionStrategyFamily::FunctionEval, Strategy::Cooperative);
                        expected_launches
                    ],
                    "forced Strategy::Cooperative must actually run for every launched subrange (not fall back to Loops)"
                );
                res
            };

            // Reference: single-chunk `values` containing the exact same tile data as the two
            // split chunks `[0..16, 16..20]`, run under `Strategy::Cooperative` (write-only
            // `e_chunk` binding) and verified via `hook::recording`.
            let clean_vals = make_split_values();
            let mut single_vals = alloc_chunks::<F>(client, num_local, nq, tile, 32).unwrap();
            assert_eq!(single_vals.len(), 1);
            let mut single_host = clean_vals[0].data.to_host().unwrap();
            single_host.extend_from_slice(&clean_vals[1].data.to_host().unwrap());
            single_vals[0].data.write_host(&single_host).unwrap();
            let mut ref_e = alloc_chunks::<F>(client, num_owned, dim, VECTOR_PAD, 32).unwrap();
            run_coop(&single_vals, &mut ref_e, 1).unwrap();

            let mut clean_e = alloc_chunks::<F>(client, num_owned, dim, VECTOR_PAD, 32).unwrap();
            assert_eq!(clean_e.len(), 1);
            run_coop(&clean_vals, &mut clean_e, 2).unwrap();
            assert_slices_match(
                "split vs single-chunk Cooperative E-vector",
                &clean_e[0].data.to_host().unwrap(),
                &ref_e[0].data.to_host().unwrap(),
            );

            // Case 1: first subrange (`0..16`) carries a deferred failure, second (`16..20`) is
            // clean. The second write-only launch must not clear the first subrange's failure.
            let mut vals_first_bad = make_split_values();
            taint_buffer(&mut vals_first_bad[0].data);
            let mut e_first_bad =
                alloc_chunks::<F>(client, num_owned, dim, VECTOR_PAD, 32).unwrap();
            let res_first = run_coop(&vals_first_bad, &mut e_first_bad, 1);
            assert!(
                matches!(res_first, Err(GridError::Server(_))),
                "first subrange deferred failure must surface before second subrange clears e_chunk: {res_first:?}"
            );

            // Case 2: first subrange (`0..16`) is clean, second (`16..20`) carries a deferred
            // failure. `pad_evector_tail_kernel` (read+write, tail = 12) must preserve the failure.
            let mut vals_second_bad = make_split_values();
            taint_buffer(&mut vals_second_bad[1].data);
            let mut e_second_bad =
                alloc_chunks::<F>(client, num_owned, dim, VECTOR_PAD, 32).unwrap();
            let res_second = run_coop(&vals_second_bad, &mut e_second_bad, 2);
            assert!(
                matches!(res_second, Err(GridError::Server(_)))
                    || e_second_bad[0].data.to_host().is_err(),
                "second subrange deferred failure must not be cleared by pad_evector_tail_kernel"
            );

            // Drain queued device work before returning (C17).
            let _ = client.sync();
        }

        // Native launches are synchronous: only a CubeCL server defers errors.
        let client = cubecl_reference_client();
        run::<f32>(&client);
        if supports::<f64>(&client) {
            run::<f64>(&client);
        }
    }

    #[test]
    fn integrate_block_failed_conversion_and_invalid_args_record_no_strategy() {
        use tetraloma_device::testing::{record_backend_launches, record_plans};

        let native = Client::cpu().unwrap();
        let tile = 4usize;
        let num_cells = 4usize;
        let num_points = 2usize;
        let dim = 3usize;
        for parts in [1usize, 2] {
            let layout = EvalLayout {
                tdim: 2,
                gdim: 2,
                tile,
                parts,
                mode: EvalMode::IdentityValue,
            };
            let family = if parts == 1 {
                FunctionStrategyFamily::FunctionEval
            } else {
                FunctionStrategyFamily::FunctionEvalComplex
            };
            let values_chunks = vec![QuadChunk {
                first_cell: 0,
                num_cells,
                data: DeviceBuffer::<f32>::zeros(&native, tile * num_points * parts).unwrap(),
            }];
            let detj_chunks = vec![QuadChunk {
                first_cell: 0,
                num_cells,
                data: DeviceBuffer::<f32>::zeros(&native, tile * num_points).unwrap(),
            }];
            let w_tab = DeviceBuffer::<f32>::zeros(&native, num_points * dim).unwrap();
            let mut e_chunks = vec![QuadChunk {
                first_cell: 0,
                num_cells,
                data: DeviceBuffer::<f32>::zeros(&native, VECTOR_PAD * dim * parts).unwrap(),
            }];

            for strat in [
                Strategy::Direct,
                Strategy::Loops,
                Strategy::Shared,
                Strategy::Cooperative,
            ] {
                let (((res, plans), counts), ran) = hook::recording(|| {
                    record_backend_launches(|| {
                        record_plans(|| {
                            hook::with(family, StrategyOverride::Fixed(strat), || {
                                integrate_block(
                                    &native,
                                    CellType::Triangle,
                                    1,
                                    dim,
                                    layout,
                                    1,
                                    num_cells,
                                    num_cells,
                                    num_points,
                                    &values_chunks,
                                    &w_tab,
                                    None,
                                    Some(&detj_chunks),
                                    None,
                                    &mut e_chunks,
                                )
                            })
                        })
                    })
                });
                res.unwrap();
                assert!(!plans.is_empty(), "parts={parts} {strat:?}: plans");
                assert_eq!(ran, [(family, Strategy::Loops)], "parts={parts} {strat:?}");
                assert!(counts.native > 0 && counts.cubecl == 0, "{counts:?}");
            }

            // Native chunks under a CubeCL client: the conversion after the plan fails, and nothing is
            // recorded.
            let cubecl = cubecl_reference_client();
            let cubecl_values = vec![QuadChunk {
                first_cell: 0,
                num_cells,
                data: DeviceBuffer::<f32>::zeros(&cubecl, tile * num_points * parts).unwrap(),
            }];
            let cubecl_detj = vec![QuadChunk {
                first_cell: 0,
                num_cells,
                data: DeviceBuffer::<f32>::zeros(&cubecl, tile * num_points).unwrap(),
            }];
            let cubecl_tab = DeviceBuffer::<f32>::zeros(&cubecl, num_points * dim).unwrap();
            for strat in [
                Strategy::Direct,
                Strategy::Loops,
                Strategy::Shared,
                Strategy::Cooperative,
            ] {
                let (((res, plans), counts), ran) = hook::recording(|| {
                    record_backend_launches(|| {
                        record_plans(|| {
                            hook::with(family, StrategyOverride::Fixed(strat), || {
                                integrate_block(
                                    &cubecl,
                                    CellType::Triangle,
                                    1,
                                    dim,
                                    layout,
                                    1,
                                    num_cells,
                                    num_cells,
                                    num_points,
                                    &cubecl_values,
                                    &cubecl_tab,
                                    None,
                                    Some(&cubecl_detj),
                                    None,
                                    &mut e_chunks,
                                )
                            })
                        })
                    })
                });
                assert!(
                    matches!(res, Err(GridError::UnsupportedBackend("CubeCL"))),
                    "parts={parts} {strat:?}: {res:?}"
                );
                assert!(!plans.is_empty(), "parts={parts} {strat:?}: plans");
                assert!(ran.is_empty(), "parts={parts} {strat:?}: recorded {ran:?}");
                assert_eq!((counts.native, counts.cubecl), (0, 0));
            }

            // Invalid launch arguments leave strategy records and backend counts empty.
            let ((res_owned, counts_owned), ran_owned) = hook::recording(|| {
                record_backend_launches(|| {
                    integrate_block(
                        &native,
                        CellType::Triangle,
                        1,
                        dim,
                        layout,
                        1,
                        num_cells + 1,
                        num_cells,
                        num_points,
                        &values_chunks,
                        &w_tab,
                        None,
                        Some(&detj_chunks),
                        None,
                        &mut e_chunks,
                    )
                })
            });
            assert!(res_owned.is_err());
            assert!(ran_owned.is_empty());
            assert_eq!((counts_owned.native, counts_owned.cubecl), (0, 0));

            let ((res_detj, counts_detj), ran_detj) = hook::recording(|| {
                record_backend_launches(|| {
                    integrate_block(
                        &native,
                        CellType::Triangle,
                        1,
                        dim,
                        layout,
                        1,
                        num_cells,
                        num_cells,
                        num_points,
                        &values_chunks,
                        &w_tab,
                        None,
                        None,
                        None,
                        &mut e_chunks,
                    )
                })
            });
            assert!(res_detj.is_err());
            assert!(ran_detj.is_empty());
            assert_eq!((counts_detj.native, counts_detj.cubecl), (0, 0));
        }
    }
}
