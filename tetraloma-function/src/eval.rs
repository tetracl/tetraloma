// Design: sections 26 and 29, Listing F2; ADR-0087, ADR-0089.
//! Grid-function evaluation pipeline (`FunctionGather` → optional `DofTransform(M_c)` →
//! `FunctionEval` / `FunctionEvalComplex`).

use cubecl::prelude::*;
use tetraloma_device::Client;
use tetraloma_device::DeviceError::UnsupportedBackend;
use tetraloma_device::{
    DeviceBuffer, FieldScalar, KernelKind, LaunchPlan, Real, VECTOR_PAD, debug_assert_bindings,
};
use tetraloma_dims::{CellType, Dim, TopoDim};
use tetraloma_element::{Family, MapType};
use tetraloma_geometry::{
    DeviceGrid, FacetQuadRule, PointSet, QuadChunk, QuadRule, chunk_pairs_raw, coop, detj_block,
    jacobians_block, policy::Strategy, pseudo_inverse_block, shared_mem,
};
use tetraloma_topology::{GridError, Result};

use crate::dof_transform::{
    TransformDirection, apply_dof_transform_with_perms, validate_perm_info,
};
use crate::kernels::gather_to_evector;
use crate::native::{self, eval::part};
use crate::policy::{DIRECT_MAX_DEGREE, FunctionStrategyFamily, choose, record_launch};
use crate::util::{check_parts, fit_u32};
use crate::{FunctionFields, FunctionSpace, Op, Source};

/// Combined `(MapType, Op, TD)` evaluation kernel mode.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum EvalMode {
    IdentityValue,
    L2PiolaValue,
    IdentityGrad,
    CovariantValue,
    CovariantCurl2d,
    CovariantCurl3d,
    ContravariantValue,
    ContravariantDiv,
}

impl EvalMode {
    pub(crate) fn from_map_op(map_type: MapType, op: Op, td: usize, gd: usize) -> Result<Self> {
        if td == 0 || td > gd || gd > 3 {
            return Err(GridError::SpaceMismatch("unsupported (TD, GD) dimensions"));
        }
        match (map_type, op) {
            (MapType::Identity, Op::Value) => Ok(Self::IdentityValue),
            (MapType::L2Piola, Op::Value) => Ok(Self::L2PiolaValue),
            (MapType::Identity, Op::Grad) => Ok(Self::IdentityGrad),
            (MapType::CovariantPiola, Op::Value) => Ok(Self::CovariantValue),
            (MapType::CovariantPiola, Op::Curl) if td == 2 => Ok(Self::CovariantCurl2d),
            (MapType::CovariantPiola, Op::Curl) if td == 3 => Ok(Self::CovariantCurl3d),
            (MapType::ContravariantPiola, Op::Value) => Ok(Self::ContravariantValue),
            (MapType::ContravariantPiola, Op::Div) => Ok(Self::ContravariantDiv),
            _ => Err(GridError::SpaceMismatch(
                "operator is not supported for this map type and dimension",
            )),
        }
    }

    pub(crate) const fn nderivs(self) -> u32 {
        match self {
            Self::IdentityValue
            | Self::L2PiolaValue
            | Self::CovariantValue
            | Self::ContravariantValue => 0,
            Self::IdentityGrad
            | Self::CovariantCurl2d
            | Self::CovariantCurl3d
            | Self::ContravariantDiv => 1,
        }
    }

    pub(crate) const fn op_val_size(self, gd: usize) -> usize {
        match self {
            Self::IdentityValue
            | Self::L2PiolaValue
            | Self::CovariantCurl2d
            | Self::ContravariantDiv => 1,
            Self::IdentityGrad | Self::CovariantValue | Self::ContravariantValue => gd,
            Self::CovariantCurl3d => 3,
        }
    }

    pub(crate) const fn needs_jac(self) -> bool {
        matches!(self, Self::CovariantCurl3d | Self::ContravariantValue)
    }

    pub(crate) const fn needs_pinv(self) -> bool {
        matches!(self, Self::IdentityGrad | Self::CovariantValue)
    }

    pub(crate) const fn needs_detj(self) -> bool {
        matches!(
            self,
            Self::L2PiolaValue
                | Self::CovariantCurl2d
                | Self::CovariantCurl3d
                | Self::ContravariantValue
                | Self::ContravariantDiv
        )
    }

    const fn live_vectors(self, td: usize, gd: usize) -> usize {
        match self {
            Self::IdentityValue => 3,
            Self::L2PiolaValue | Self::CovariantCurl2d | Self::ContravariantDiv => 4,
            Self::IdentityGrad | Self::CovariantValue => td + td * gd + 2,
            Self::CovariantCurl3d | Self::ContravariantValue => td + td * gd + 3,
        }
    }
}

/// Comptime kernel layout shared across `FunctionEval` and `FunctionEvalComplex`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct EvalLayout {
    pub(crate) tdim: usize,
    pub(crate) gdim: usize,
    pub(crate) tile: usize,
    pub(crate) parts: usize,
    pub(crate) mode: EvalMode,
}

impl EvalLayout {
    pub(crate) const fn surface_signed(self) -> bool {
        self.mode.needs_detj() && self.tdim == 2 && self.gdim == 3
    }

    pub(crate) const fn ref_vs(self) -> usize {
        match self.mode {
            EvalMode::IdentityValue | EvalMode::L2PiolaValue | EvalMode::IdentityGrad => 1,
            EvalMode::CovariantValue
            | EvalMode::CovariantCurl2d
            | EvalMode::CovariantCurl3d
            | EvalMode::ContravariantValue
            | EvalMode::ContravariantDiv => self.tdim,
        }
    }

    /// Reference components reduced per `(q, w)` in the forward `cooperative` strategy.
    pub(crate) const fn ref_sum_comps(self) -> usize {
        match self.mode {
            EvalMode::IdentityValue
            | EvalMode::L2PiolaValue
            | EvalMode::CovariantCurl2d
            | EvalMode::ContravariantDiv => 1,
            EvalMode::IdentityGrad | EvalMode::CovariantValue | EvalMode::ContravariantValue => {
                self.tdim
            }
            EvalMode::CovariantCurl3d => 3,
        }
    }
}

#[cube]
pub(crate) fn load_flip_bit<N: Size>(
    flags: &[u32],
    first_cell: u32,
    last_cell: u32,
    v: usize,
) -> Vector<u32, N> {
    let mut bit = Vector::<u32, N>::broadcast(0u32);
    #[unroll]
    for ln in 0..N::value() {
        let c = min(first_cell + (v * N::value() + ln) as u32, last_cell);
        bit.insert(ln, flags[c as usize] & 1u32);
    }
    bit
}

#[cube]
#[allow(clippy::too_many_arguments)]
fn load_det_s<F: Float, N: Size>(
    detj: &[Vector<F, N>],
    flip_bit: Vector<u32, N>,
    detj_tile: usize,
    nq: usize,
    q: usize,
    vpt: usize,
    lane: usize,
    #[comptime] surface_signed: bool,
) -> Vector<F, N> {
    let raw = detj[(detj_tile * nq + q) * vpt + lane];
    if comptime!(surface_signed) {
        select_many(
            flip_bit.equal(&Vector::<u32, N>::broadcast(1u32)),
            -raw,
            raw,
        )
    } else {
        raw
    }
}

#[cube]
#[allow(clippy::too_many_arguments)]
pub(crate) fn load_mat<F: Float, N: Size>(
    mat: &[Vector<F, N>],
    mat_tile: usize,
    nq: usize,
    q: usize,
    vpt: usize,
    lane: usize,
    #[comptime] len: usize,
) -> Array<Vector<F, N>> {
    let mut m = Array::<Vector<F, N>>::new(len);
    let base = (mat_tile * nq + q) * len;
    #[unroll]
    for c in 0..len {
        m[c] = mat[(base + c) * vpt + lane];
    }
    m
}

/// Bounds-clamped uniform load from `tab` (C27 predicated loop-exit safety).
#[cube]
pub(crate) fn tab_at<F: Float>(tab: &[F], idx: usize, last_tab: u32) -> F {
    tab[min(idx as u32, last_tab) as usize]
}

/// Scalar contraction `Σ_{k=0..dim} e_k * tab[q_base + k]`, initialised from `k = 0` (C16-safe).
/// Unrolls `1..direct_dim` when `direct_dim > 0` (`direct` strategy); otherwise loops to `dim_u`.
#[cube]
#[allow(clippy::too_many_arguments)]
fn contract_scalar<F: Float, N: Size>(
    e_chunk: &[Vector<F, N>],
    tab: &[F],
    e_col: usize,
    e_k_step: usize,
    q_base: usize,
    dim_u: usize,
    last_tab: u32,
    #[comptime] direct_dim: usize,
) -> Vector<F, N> {
    let mut acc = e_chunk[e_col] * Vector::<F, N>::broadcast(tab_at::<F>(tab, q_base, last_tab));
    if comptime!(direct_dim > 0) {
        #[unroll]
        for k in 1..direct_dim {
            acc += e_chunk[k * e_k_step + e_col]
                * Vector::<F, N>::broadcast(tab_at::<F>(tab, q_base + k, last_tab));
        }
    } else {
        for k in 1..dim_u {
            acc += e_chunk[k * e_k_step + e_col]
                * Vector::<F, N>::broadcast(tab_at::<F>(tab, q_base + k, last_tab));
        }
    }
    acc
}

/// Reference gradient contraction `(∂_t û)_t = Σ_k e_k * tab[(1 + t) * d_stride + q * dim + k]`.
#[cube]
#[allow(clippy::too_many_arguments)]
fn contract_ref_grad<F: Float, N: Size>(
    e_chunk: &[Vector<F, N>],
    tab: &[F],
    e_col: usize,
    e_k_step: usize,
    q_base: usize,
    d_stride: usize,
    dim_u: usize,
    last_tab: u32,
    #[comptime] td: usize,
    #[comptime] direct_dim: usize,
) -> Array<Vector<F, N>> {
    let mut g_ref = Array::<Vector<F, N>>::new(td);
    let e0 = e_chunk[e_col];
    #[unroll]
    for t in 0..td {
        g_ref[t] =
            e0 * Vector::<F, N>::broadcast(tab_at::<F>(tab, (1 + t) * d_stride + q_base, last_tab));
    }
    if comptime!(direct_dim > 0) {
        #[unroll]
        for k in 1..direct_dim {
            let ek = e_chunk[k * e_k_step + e_col];
            #[unroll]
            for t in 0..td {
                g_ref[t] += ek
                    * Vector::<F, N>::broadcast(tab_at::<F>(
                        tab,
                        (1 + t) * d_stride + q_base + k,
                        last_tab,
                    ));
            }
        }
    } else {
        for k in 1..dim_u {
            let ek = e_chunk[k * e_k_step + e_col];
            #[unroll]
            for t in 0..td {
                g_ref[t] += ek
                    * Vector::<F, N>::broadcast(tab_at::<F>(
                        tab,
                        (1 + t) * d_stride + q_base + k,
                        last_tab,
                    ));
            }
        }
    }
    g_ref
}

/// Vector-valued reference contraction `û_t = Σ_k e_k * tab[(q * dim + k) * td + t]`.
#[cube]
#[allow(clippy::too_many_arguments)]
fn contract_vec_val<F: Float, N: Size>(
    e_chunk: &[Vector<F, N>],
    tab: &[F],
    e_col: usize,
    e_k_step: usize,
    q_base: usize,
    dim_u: usize,
    last_tab: u32,
    #[comptime] td: usize,
    #[comptime] direct_dim: usize,
) -> Array<Vector<F, N>> {
    let mut u_ref = Array::<Vector<F, N>>::new(td);
    let e0 = e_chunk[e_col];
    #[unroll]
    for t in 0..td {
        u_ref[t] = e0 * Vector::<F, N>::broadcast(tab_at::<F>(tab, q_base + t, last_tab));
    }
    if comptime!(direct_dim > 0) {
        #[unroll]
        for k in 1..direct_dim {
            let ek = e_chunk[k * e_k_step + e_col];
            let tk = q_base + comptime!(k * td);
            #[unroll]
            for t in 0..td {
                u_ref[t] += ek * Vector::<F, N>::broadcast(tab_at::<F>(tab, tk + t, last_tab));
            }
        }
    } else {
        for k in 1..dim_u {
            let ek = e_chunk[k * e_k_step + e_col];
            let tk = q_base + k * td;
            #[unroll]
            for t in 0..td {
                u_ref[t] += ek * Vector::<F, N>::broadcast(tab_at::<F>(tab, tk + t, last_tab));
            }
        }
    }
    u_ref
}

/// 2D / surface reference scalar curl contraction `Σ_k e_k * (∂_0 φ_{k,1} - ∂_1 φ_{k,0})`.
#[cube]
#[allow(clippy::too_many_arguments)]
fn contract_curl_2d<F: Float, N: Size>(
    e_chunk: &[Vector<F, N>],
    tab: &[F],
    e_col: usize,
    e_k_step: usize,
    d1: usize,
    d2: usize,
    dim_u: usize,
    last_tab: u32,
    #[comptime] direct_dim: usize,
) -> Vector<F, N> {
    let w0 = tab_at::<F>(tab, d1 + 1usize, last_tab) - tab_at::<F>(tab, d2, last_tab);
    let mut acc = e_chunk[e_col] * Vector::<F, N>::broadcast(w0);
    if comptime!(direct_dim > 0) {
        #[unroll]
        for k in 1..direct_dim {
            let k2 = comptime!(k * 2usize);
            let wk =
                tab_at::<F>(tab, d1 + k2 + 1usize, last_tab) - tab_at::<F>(tab, d2 + k2, last_tab);
            acc += e_chunk[k * e_k_step + e_col] * Vector::<F, N>::broadcast(wk);
        }
    } else {
        for k in 1..dim_u {
            let k2 = k * 2usize;
            let wk =
                tab_at::<F>(tab, d1 + k2 + 1usize, last_tab) - tab_at::<F>(tab, d2 + k2, last_tab);
            acc += e_chunk[k * e_k_step + e_col] * Vector::<F, N>::broadcast(wk);
        }
    }
    acc
}

/// 3D reference curl contraction `Σ_k e_k * (∇̂ × φ_k)`.
#[cube]
#[allow(clippy::too_many_arguments)]
fn contract_curl_3d<F: Float, N: Size>(
    e_chunk: &[Vector<F, N>],
    tab: &[F],
    e_col: usize,
    e_k_step: usize,
    d1: usize,
    d2: usize,
    d3: usize,
    dim_u: usize,
    last_tab: u32,
    #[comptime] direct_dim: usize,
) -> Array<Vector<F, N>> {
    let mut r = Array::<Vector<F, N>>::new(3usize);
    let e0 = e_chunk[e_col];
    r[0] = e0
        * Vector::<F, N>::broadcast(
            tab_at::<F>(tab, d2 + 2usize, last_tab) - tab_at::<F>(tab, d3 + 1usize, last_tab),
        );
    r[1] = e0
        * Vector::<F, N>::broadcast(
            tab_at::<F>(tab, d3, last_tab) - tab_at::<F>(tab, d1 + 2usize, last_tab),
        );
    r[2] = e0
        * Vector::<F, N>::broadcast(
            tab_at::<F>(tab, d1 + 1usize, last_tab) - tab_at::<F>(tab, d2, last_tab),
        );
    if comptime!(direct_dim > 0) {
        #[unroll]
        for k in 1..direct_dim {
            let ek = e_chunk[k * e_k_step + e_col];
            let k3 = comptime!(k * 3usize);
            r[0] += ek
                * Vector::<F, N>::broadcast(
                    tab_at::<F>(tab, d2 + k3 + 2usize, last_tab)
                        - tab_at::<F>(tab, d3 + k3 + 1usize, last_tab),
                );
            r[1] += ek
                * Vector::<F, N>::broadcast(
                    tab_at::<F>(tab, d3 + k3, last_tab)
                        - tab_at::<F>(tab, d1 + k3 + 2usize, last_tab),
                );
            r[2] += ek
                * Vector::<F, N>::broadcast(
                    tab_at::<F>(tab, d1 + k3 + 1usize, last_tab)
                        - tab_at::<F>(tab, d2 + k3, last_tab),
                );
        }
    } else {
        for k in 1..dim_u {
            let ek = e_chunk[k * e_k_step + e_col];
            let k3 = k * 3usize;
            r[0] += ek
                * Vector::<F, N>::broadcast(
                    tab_at::<F>(tab, d2 + k3 + 2usize, last_tab)
                        - tab_at::<F>(tab, d3 + k3 + 1usize, last_tab),
                );
            r[1] += ek
                * Vector::<F, N>::broadcast(
                    tab_at::<F>(tab, d3 + k3, last_tab)
                        - tab_at::<F>(tab, d1 + k3 + 2usize, last_tab),
                );
            r[2] += ek
                * Vector::<F, N>::broadcast(
                    tab_at::<F>(tab, d1 + k3 + 1usize, last_tab)
                        - tab_at::<F>(tab, d2 + k3, last_tab),
                );
        }
    }
    r
}

/// Reference divergence contraction `Σ_k e_k * Σ_t ∂_t φ_{k,t}`.
#[cube]
#[allow(clippy::too_many_arguments)]
fn contract_div<F: Float, N: Size>(
    e_chunk: &[Vector<F, N>],
    tab: &[F],
    e_col: usize,
    e_k_step: usize,
    q_base: usize,
    d_stride: usize,
    dim_u: usize,
    last_tab: u32,
    #[comptime] td: usize,
    #[comptime] direct_dim: usize,
) -> Vector<F, N> {
    let mut w0 = tab_at::<F>(tab, d_stride + q_base, last_tab);
    #[unroll]
    for t in 1..td {
        w0 += tab_at::<F>(tab, (1 + t) * d_stride + q_base + t, last_tab);
    }
    let mut acc = e_chunk[e_col] * Vector::<F, N>::broadcast(w0);
    if comptime!(direct_dim > 0) {
        #[unroll]
        for k in 1..direct_dim {
            let tk = q_base + comptime!(k * td);
            let mut wk = tab_at::<F>(tab, d_stride + tk, last_tab);
            #[unroll]
            for t in 1..td {
                wk += tab_at::<F>(tab, (1 + t) * d_stride + tk + t, last_tab);
            }
            acc += e_chunk[k * e_k_step + e_col] * Vector::<F, N>::broadcast(wk);
        }
    } else {
        for k in 1..dim_u {
            let tk = q_base + k * td;
            let mut wk = tab_at::<F>(tab, d_stride + tk, last_tab);
            #[unroll]
            for t in 1..td {
                wk += tab_at::<F>(tab, (1 + t) * d_stride + tk + t, last_tab);
            }
            acc += e_chunk[k * e_k_step + e_col] * Vector::<F, N>::broadcast(wk);
        }
    }
    acc
}

/// Applies `Kᵀ v` (`K` column-major `TD × GD`, entry `(t, g)` at `g * td + t`) and stores when
/// `active` is true (C27-safe guarded store).
#[cube]
#[allow(clippy::too_many_arguments)]
pub(crate) fn apply_kt_store<F: Float, N: Size>(
    m: &Array<Vector<F, N>>,
    v_ref: &Array<Vector<F, N>>,
    out: &mut [Vector<F, N>],
    o_bc_part: usize,
    vpt: usize,
    lane: usize,
    active: bool,
    #[comptime] td: usize,
    #[comptime] gd: usize,
    #[comptime] parts: usize,
) {
    #[unroll]
    for g in 0..gd {
        let mut s = m[g * td] * v_ref[0];
        #[unroll]
        for t in 1..td {
            s += m[g * td + t] * v_ref[t];
        }
        if active {
            out[(o_bc_part + g * parts) * vpt + lane] = s;
        }
    }
}

/// Applies `(J v) / det_s` (`J` column-major `GD × TD`, entry `(g, t)` at `t * gd + g`) and stores
/// when `active` is true (C27-safe guarded store).
#[cube]
#[allow(clippy::too_many_arguments)]
pub(crate) fn apply_j_div_det_store<F: Float, N: Size>(
    m: &Array<Vector<F, N>>,
    v_ref: &Array<Vector<F, N>>,
    det_s: Vector<F, N>,
    out: &mut [Vector<F, N>],
    o_bc_part: usize,
    vpt: usize,
    lane: usize,
    active: bool,
    #[comptime] td: usize,
    #[comptime] gd: usize,
    #[comptime] parts: usize,
) {
    #[unroll]
    for g in 0..gd {
        let mut s = m[g] * v_ref[0];
        #[unroll]
        for t in 1..td {
            s += m[t * gd + g] * v_ref[t];
        }
        if active {
            out[(o_bc_part + g * parts) * vpt + lane] = s / det_s;
        }
    }
}

/// Shared body for `loops` (global `tab`, `direct_dim = 0`), `shared` (shared-memory `tab`,
/// `direct_dim = 0`), and `direct` (global `tab`, comptime unrolled `direct_dim = dim > 0`).
/// At most 6 buffers: `e_chunk`, `tab`, `mat` (`J` or `K`), `detj`, `flags`, `out`.
/// C16-safe: every contraction and matrix-vector sum initialises from index `0` without float
/// literal constants `0` or `1`.
/// C27-safe: inactive lanes clamp `v` to `0`, `q` and `w` clamp to valid ranges, all inner loops
/// stay in uniform control flow, `tab` reads clamp to `last_tab`, and only stores are guarded by
/// `if active`.
#[cube]
#[allow(clippy::too_many_arguments)]
pub(crate) fn function_eval_body<F: Float, N: Size>(
    e_chunk: &[Vector<F, N>],
    tab: &[F],
    mat: &[Vector<F, N>],
    detj: &[Vector<F, N>],
    flags: &[u32],
    out: &mut [Vector<F, N>],
    e_offset: u32,
    e_stride: u32,
    mat_first_tile: u32,
    detj_first_tile: u32,
    out_first_tile: u32,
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

    let dim_u = dim as usize;
    let nq = num_points as usize;
    let last_q = num_points - 1u32;
    let bs_u = block_size as usize;
    let width = bs_u * parts;
    let last_w = (width as u32) - 1u32;
    let out_comps = bs_u * op_vs * parts;
    let e_off = e_offset as usize;
    let e_str = e_stride as usize;
    let e_k_step = width * e_str;
    let d_stride = nq * dim_u * ref_vs;

    let first = ABSOLUTE_POS * items_per_unit as usize;
    for it in 0..items_per_unit as usize {
        let v_raw = first + it;
        let active = v_raw < num_vectors as usize;
        let v = select(active, v_raw as u32, 0u32) as usize;
        // `v - (v / vpt) * vpt` avoids CubeCL's `x % 1` folding bug (C3).
        let local_tile = v / vpt;
        let lane = v - local_tile * vpt;
        let out_tile = out_first_tile as usize + local_tile;
        let mat_tile = mat_first_tile as usize + local_tile;
        let detj_tile = detj_first_tile as usize + local_tile;
        let flip_bit = if comptime!(surface_signed) {
            load_flip_bit::<N>(flags, first_cell, last_cell, v)
        } else {
            Vector::<u32, N>::broadcast(0u32)
        };

        for q in 0..nq {
            let q_safe = min(q as u32, last_q) as usize;
            let out_base = (out_tile * nq + q_safe) * out_comps;
            match comptime!(l.mode) {
                EvalMode::IdentityValue => {
                    let q_base = q_safe * dim_u;
                    for w in 0..width {
                        let w_safe = min(w as u32, last_w) as usize;
                        let e_col = w_safe * e_str + e_off + v;
                        let val = contract_scalar::<F, N>(
                            e_chunk, tab, e_col, e_k_step, q_base, dim_u, last_tab, direct_dim,
                        );
                        if active {
                            out[(out_base + w_safe) * vpt + lane] = val;
                        }
                    }
                }
                EvalMode::L2PiolaValue => {
                    let det_s = load_det_s::<F, N>(
                        detj,
                        flip_bit,
                        detj_tile,
                        nq,
                        q_safe,
                        vpt,
                        lane,
                        surface_signed,
                    );
                    let q_base = q_safe * dim_u;
                    for w in 0..width {
                        let w_safe = min(w as u32, last_w) as usize;
                        let e_col = w_safe * e_str + e_off + v;
                        let acc = contract_scalar::<F, N>(
                            e_chunk, tab, e_col, e_k_step, q_base, dim_u, last_tab, direct_dim,
                        );
                        if active {
                            out[(out_base + w_safe) * vpt + lane] = acc / det_s;
                        }
                    }
                }
                EvalMode::IdentityGrad => {
                    let m = load_mat::<F, N>(mat, mat_tile, nq, q_safe, vpt, lane, mat_len);
                    let q_base = q_safe * dim_u;
                    for w in 0..width {
                        let w_safe = min(w as u32, last_w) as usize;
                        let e_col = w_safe * e_str + e_off + v;
                        let o_bc_part = if comptime!(parts == 1) {
                            out_base + w_safe * gd
                        } else {
                            out_base + (w_safe >> 1) * (gd * 2usize) + (w_safe & 1usize)
                        };
                        let g_ref = contract_ref_grad::<F, N>(
                            e_chunk, tab, e_col, e_k_step, q_base, d_stride, dim_u, last_tab, td,
                            direct_dim,
                        );
                        apply_kt_store::<F, N>(
                            &m, &g_ref, out, o_bc_part, vpt, lane, active, td, gd, parts,
                        );
                    }
                }
                EvalMode::CovariantValue => {
                    let m = load_mat::<F, N>(mat, mat_tile, nq, q_safe, vpt, lane, mat_len);
                    let q_base = q_safe * dim_u * td;
                    for w in 0..width {
                        let w_safe = min(w as u32, last_w) as usize;
                        let e_col = w_safe * e_str + e_off + v;
                        let o_bc_part = if comptime!(parts == 1) {
                            out_base + w_safe * gd
                        } else {
                            out_base + (w_safe >> 1) * (gd * 2usize) + (w_safe & 1usize)
                        };
                        let u_ref = contract_vec_val::<F, N>(
                            e_chunk, tab, e_col, e_k_step, q_base, dim_u, last_tab, td, direct_dim,
                        );
                        apply_kt_store::<F, N>(
                            &m, &u_ref, out, o_bc_part, vpt, lane, active, td, gd, parts,
                        );
                    }
                }
                EvalMode::CovariantCurl2d => {
                    let det_s = load_det_s::<F, N>(
                        detj,
                        flip_bit,
                        detj_tile,
                        nq,
                        q_safe,
                        vpt,
                        lane,
                        surface_signed,
                    );
                    let q_off = q_safe * dim_u * 2usize;
                    let d1 = d_stride + q_off;
                    let d2 = 2usize * d_stride + q_off;
                    for w in 0..width {
                        let w_safe = min(w as u32, last_w) as usize;
                        let e_col = w_safe * e_str + e_off + v;
                        let acc = contract_curl_2d::<F, N>(
                            e_chunk, tab, e_col, e_k_step, d1, d2, dim_u, last_tab, direct_dim,
                        );
                        if active {
                            out[(out_base + w_safe) * vpt + lane] = acc / det_s;
                        }
                    }
                }
                EvalMode::CovariantCurl3d => {
                    let m = load_mat::<F, N>(mat, mat_tile, nq, q_safe, vpt, lane, mat_len);
                    let det_s = load_det_s::<F, N>(
                        detj,
                        flip_bit,
                        detj_tile,
                        nq,
                        q_safe,
                        vpt,
                        lane,
                        surface_signed,
                    );
                    let q_off = q_safe * dim_u * 3usize;
                    let d1 = d_stride + q_off;
                    let d2 = 2usize * d_stride + q_off;
                    let d3 = 3usize * d_stride + q_off;
                    for w in 0..width {
                        let w_safe = min(w as u32, last_w) as usize;
                        let e_col = w_safe * e_str + e_off + v;
                        let o_bc_part = if comptime!(parts == 1) {
                            out_base + w_safe * 3usize
                        } else {
                            out_base + (w_safe >> 1) * 6usize + (w_safe & 1usize)
                        };
                        let r = contract_curl_3d::<F, N>(
                            e_chunk, tab, e_col, e_k_step, d1, d2, d3, dim_u, last_tab, direct_dim,
                        );
                        apply_j_div_det_store::<F, N>(
                            &m, &r, det_s, out, o_bc_part, vpt, lane, active, 3usize, 3usize, parts,
                        );
                    }
                }
                EvalMode::ContravariantValue => {
                    let m = load_mat::<F, N>(mat, mat_tile, nq, q_safe, vpt, lane, mat_len);
                    let det_s = load_det_s::<F, N>(
                        detj,
                        flip_bit,
                        detj_tile,
                        nq,
                        q_safe,
                        vpt,
                        lane,
                        surface_signed,
                    );
                    let q_base = q_safe * dim_u * td;
                    for w in 0..width {
                        let w_safe = min(w as u32, last_w) as usize;
                        let e_col = w_safe * e_str + e_off + v;
                        let o_bc_part = if comptime!(parts == 1) {
                            out_base + w_safe * gd
                        } else {
                            out_base + (w_safe >> 1) * (gd * 2usize) + (w_safe & 1usize)
                        };
                        let u_ref = contract_vec_val::<F, N>(
                            e_chunk, tab, e_col, e_k_step, q_base, dim_u, last_tab, td, direct_dim,
                        );
                        apply_j_div_det_store::<F, N>(
                            &m, &u_ref, det_s, out, o_bc_part, vpt, lane, active, td, gd, parts,
                        );
                    }
                }
                EvalMode::ContravariantDiv => {
                    let det_s = load_det_s::<F, N>(
                        detj,
                        flip_bit,
                        detj_tile,
                        nq,
                        q_safe,
                        vpt,
                        lane,
                        surface_signed,
                    );
                    let q_base = q_safe * dim_u * td;
                    for w in 0..width {
                        let w_safe = min(w as u32, last_w) as usize;
                        let e_col = w_safe * e_str + e_off + v;
                        let acc = contract_div::<F, N>(
                            e_chunk, tab, e_col, e_k_step, q_base, d_stride, dim_u, last_tab, td,
                            direct_dim,
                        );
                        if active {
                            out[(out_base + w_safe) * vpt + lane] = acc / det_s;
                        }
                    }
                }
            }
        }
    }
}

/// `loops` strategy kernel for `FunctionEval` (`parts = 1`) and `FunctionEvalComplex` (`parts = 2`).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn function_eval_loops_kernel<F: Float, N: Size>(
    e_chunk: &[Vector<F, N>],
    tab: &[F],
    mat: &[Vector<F, N>],
    detj: &[Vector<F, N>],
    flags: &[u32],
    out: &mut [Vector<F, N>],
    e_offset: u32,
    e_stride: u32,
    mat_first_tile: u32,
    detj_first_tile: u32,
    out_first_tile: u32,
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
    function_eval_body::<F, N>(
        e_chunk,
        tab,
        mat,
        detj,
        flags,
        out,
        e_offset,
        e_stride,
        mat_first_tile,
        detj_first_tile,
        out_first_tile,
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

/// `direct` strategy (`p <= 4`) kernel for `FunctionEval` (`parts = 1`) and `FunctionEvalComplex`
/// (`parts = 2`): unrolls the `0..dim` contraction loop at compile time. At most 6 buffers.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn function_eval_direct_kernel<F: Float, N: Size>(
    e_chunk: &[Vector<F, N>],
    tab: &[F],
    mat: &[Vector<F, N>],
    detj: &[Vector<F, N>],
    flags: &[u32],
    out: &mut [Vector<F, N>],
    e_offset: u32,
    e_stride: u32,
    mat_first_tile: u32,
    detj_first_tile: u32,
    out_first_tile: u32,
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
    function_eval_body::<F, N>(
        e_chunk,
        tab,
        mat,
        detj,
        flags,
        out,
        e_offset,
        e_stride,
        mat_first_tile,
        detj_first_tile,
        out_first_tile,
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

/// `shared` strategy kernel for `FunctionEval` (`parts = 1`) and `FunctionEvalComplex`
/// (`parts = 2`): stages `tab[..tab_len]` in shared memory once per cube via
/// [`shared_mem::stage`], then runs [`function_eval_body`]. At most 6 buffers.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn function_eval_shared_kernel<F: Float, N: Size>(
    e_chunk: &[Vector<F, N>],
    tab: &[F],
    mat: &[Vector<F, N>],
    detj: &[Vector<F, N>],
    flags: &[u32],
    out: &mut [Vector<F, N>],
    e_offset: u32,
    e_stride: u32,
    mat_first_tile: u32,
    detj_first_tile: u32,
    out_first_tile: u32,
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
    let staged = shared_mem::stage::<F>(tab, tab_len, shared_cap);
    function_eval_body::<F, N>(
        e_chunk,
        &staged,
        mat,
        detj,
        flags,
        out,
        e_offset,
        e_stride,
        mat_first_tile,
        detj_first_tile,
        out_first_tile,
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

#[cube]
#[allow(clippy::too_many_arguments)]
fn load_mat_if_needed<F: Float, N: Size>(
    mat: &[Vector<F, N>],
    mat_tile: usize,
    nq: usize,
    q: usize,
    vpt: usize,
    lane: usize,
    #[comptime] needs_mat: bool,
    #[comptime] mat_len: usize,
) -> Array<Vector<F, N>> {
    if comptime!(needs_mat) {
        load_mat::<F, N>(mat, mat_tile, nq, q, vpt, lane, mat_len)
    } else {
        Array::<Vector<F, N>>::new(1usize)
    }
}

#[cube]
#[allow(clippy::too_many_arguments)]
fn load_det_s_if_needed<F: Float, N: Size>(
    detj: &[Vector<F, N>],
    flip_bit: Vector<u32, N>,
    detj_tile: usize,
    nq: usize,
    q: usize,
    vpt: usize,
    lane: usize,
    #[comptime] needs_detj: bool,
    #[comptime] surface_signed: bool,
) -> Vector<F, N> {
    if comptime!(needs_detj) {
        load_det_s::<F, N>(detj, flip_bit, detj_tile, nq, q, vpt, lane, surface_signed)
    } else {
        Vector::<F, N>::broadcast(F::from_int(0))
    }
}

/// Computes one leaf (`k = first, first + g.leaves, ... < dim_u`) of the forward `cooperative`
/// contraction into `leaf`, initialised from `k = first` (C16-safe; C27-safe clamping of `k` and
/// `tab`).
#[cube]
#[allow(clippy::too_many_arguments)]
fn eval_coop_leaf<F: Float, N: Size>(
    e_chunk: &[Vector<F, N>],
    tab: &[F],
    e_col: usize,
    e_k_step: usize,
    q_safe: usize,
    d_stride: usize,
    dim_u: usize,
    last_k: u32,
    last_tab: u32,
    first: usize,
    leaf: &mut Array<Vector<F, N>>,
    #[comptime] l: EvalLayout,
    #[comptime] g: coop::Group,
) {
    let td = comptime!(l.tdim);
    match comptime!(l.mode) {
        EvalMode::IdentityValue | EvalMode::L2PiolaValue => {
            let q_base = q_safe * dim_u;
            leaf[0] = e_chunk[first * e_k_step + e_col]
                * Vector::<F, N>::broadcast(tab_at::<F>(tab, q_base + first, last_tab));
            let mut k = first + g.leaves;
            while k < dim_u {
                let ks = min(k as u32, last_k) as usize;
                leaf[0] += e_chunk[ks * e_k_step + e_col]
                    * Vector::<F, N>::broadcast(tab_at::<F>(tab, q_base + ks, last_tab));
                k += g.leaves;
            }
        }
        EvalMode::IdentityGrad => {
            let q_base = q_safe * dim_u;
            let e0 = e_chunk[first * e_k_step + e_col];
            #[unroll]
            for t in 0..td {
                leaf[t] = e0
                    * Vector::<F, N>::broadcast(tab_at::<F>(
                        tab,
                        (1 + t) * d_stride + q_base + first,
                        last_tab,
                    ));
            }
            let mut k = first + g.leaves;
            while k < dim_u {
                let ks = min(k as u32, last_k) as usize;
                let ek = e_chunk[ks * e_k_step + e_col];
                #[unroll]
                for t in 0..td {
                    leaf[t] += ek
                        * Vector::<F, N>::broadcast(tab_at::<F>(
                            tab,
                            (1 + t) * d_stride + q_base + ks,
                            last_tab,
                        ));
                }
                k += g.leaves;
            }
        }
        EvalMode::CovariantValue | EvalMode::ContravariantValue => {
            let q_base = q_safe * dim_u * td;
            let e0 = e_chunk[first * e_k_step + e_col];
            let t0 = q_base + first * td;
            #[unroll]
            for t in 0..td {
                leaf[t] = e0 * Vector::<F, N>::broadcast(tab_at::<F>(tab, t0 + t, last_tab));
            }
            let mut k = first + g.leaves;
            while k < dim_u {
                let ks = min(k as u32, last_k) as usize;
                let ek = e_chunk[ks * e_k_step + e_col];
                let tk = q_base + ks * td;
                #[unroll]
                for t in 0..td {
                    leaf[t] += ek * Vector::<F, N>::broadcast(tab_at::<F>(tab, tk + t, last_tab));
                }
                k += g.leaves;
            }
        }
        EvalMode::CovariantCurl2d => {
            let q_off = q_safe * dim_u * 2usize;
            let d1 = d_stride + q_off;
            let d2 = 2usize * d_stride + q_off;
            let k2 = first * 2usize;
            let w0 =
                tab_at::<F>(tab, d1 + k2 + 1usize, last_tab) - tab_at::<F>(tab, d2 + k2, last_tab);
            leaf[0] = e_chunk[first * e_k_step + e_col] * Vector::<F, N>::broadcast(w0);
            let mut k = first + g.leaves;
            while k < dim_u {
                let ks = min(k as u32, last_k) as usize;
                let k2 = ks * 2usize;
                let wk = tab_at::<F>(tab, d1 + k2 + 1usize, last_tab)
                    - tab_at::<F>(tab, d2 + k2, last_tab);
                leaf[0] += e_chunk[ks * e_k_step + e_col] * Vector::<F, N>::broadcast(wk);
                k += g.leaves;
            }
        }
        EvalMode::CovariantCurl3d => {
            let q_off = q_safe * dim_u * 3usize;
            let d1 = d_stride + q_off;
            let d2 = 2usize * d_stride + q_off;
            let d3 = 3usize * d_stride + q_off;
            let e0 = e_chunk[first * e_k_step + e_col];
            let k3 = first * 3usize;
            leaf[0] = e0
                * Vector::<F, N>::broadcast(
                    tab_at::<F>(tab, d2 + k3 + 2usize, last_tab)
                        - tab_at::<F>(tab, d3 + k3 + 1usize, last_tab),
                );
            leaf[1] = e0
                * Vector::<F, N>::broadcast(
                    tab_at::<F>(tab, d3 + k3, last_tab)
                        - tab_at::<F>(tab, d1 + k3 + 2usize, last_tab),
                );
            leaf[2] = e0
                * Vector::<F, N>::broadcast(
                    tab_at::<F>(tab, d1 + k3 + 1usize, last_tab)
                        - tab_at::<F>(tab, d2 + k3, last_tab),
                );
            let mut k = first + g.leaves;
            while k < dim_u {
                let ks = min(k as u32, last_k) as usize;
                let ek = e_chunk[ks * e_k_step + e_col];
                let k3 = ks * 3usize;
                leaf[0] += ek
                    * Vector::<F, N>::broadcast(
                        tab_at::<F>(tab, d2 + k3 + 2usize, last_tab)
                            - tab_at::<F>(tab, d3 + k3 + 1usize, last_tab),
                    );
                leaf[1] += ek
                    * Vector::<F, N>::broadcast(
                        tab_at::<F>(tab, d3 + k3, last_tab)
                            - tab_at::<F>(tab, d1 + k3 + 2usize, last_tab),
                    );
                leaf[2] += ek
                    * Vector::<F, N>::broadcast(
                        tab_at::<F>(tab, d1 + k3 + 1usize, last_tab)
                            - tab_at::<F>(tab, d2 + k3, last_tab),
                    );
                k += g.leaves;
            }
        }
        EvalMode::ContravariantDiv => {
            let q_base = q_safe * dim_u * td;
            let t0 = q_base + first * td;
            let mut w0 = tab_at::<F>(tab, d_stride + t0, last_tab);
            #[unroll]
            for t in 1..td {
                w0 += tab_at::<F>(tab, (1 + t) * d_stride + t0 + t, last_tab);
            }
            leaf[0] = e_chunk[first * e_k_step + e_col] * Vector::<F, N>::broadcast(w0);
            let mut k = first + g.leaves;
            while k < dim_u {
                let ks = min(k as u32, last_k) as usize;
                let tk = q_base + ks * td;
                let mut wk = tab_at::<F>(tab, d_stride + tk, last_tab);
                #[unroll]
                for t in 1..td {
                    wk += tab_at::<F>(tab, (1 + t) * d_stride + tk + t, last_tab);
                }
                leaf[0] += e_chunk[ks * e_k_step + e_col] * Vector::<F, N>::broadcast(wk);
                k += g.leaves;
            }
        }
    }
}

/// Pairwise reduction of unit `u`'s `g.leaves / g.units` leaves over basis functions `0..dim_u`.
#[cube]
#[allow(clippy::too_many_arguments)]
fn eval_coop_unit_sum<F: Float, N: Size>(
    e_chunk: &[Vector<F, N>],
    tab: &[F],
    e_col: usize,
    e_k_step: usize,
    q_safe: usize,
    d_stride: usize,
    dim_u: usize,
    last_k: u32,
    last_tab: u32,
    u: usize,
    #[comptime] l: EvalLayout,
    #[comptime] g: coop::Group,
) -> Array<Vector<F, N>> {
    let comps = comptime!(l.ref_sum_comps());
    let per_unit = comptime!(g.leaves / g.units);
    let mut stack = Array::<Vector<F, N>>::new(comptime!(coop::stack_levels(g) * comps));
    let mut leaf = Array::<Vector<F, N>>::new(comps);
    for i in 0..per_unit {
        let first = u * per_unit + i;
        eval_coop_leaf::<F, N>(
            e_chunk, tab, e_col, e_k_step, q_safe, d_stride, dim_u, last_k, last_tab, first,
            &mut leaf, l, g,
        );
        coop::unit_tree::<F, N>(&mut stack, &mut leaf, i, comps);
    }
    coop::unit_partial::<F, N>(&stack, comps, g)
}

/// `cooperative` strategy kernel for `FunctionEval` (`parts = 1`) and `FunctionEvalComplex`
/// (`parts = 2`): fixed-leaf pairwise reduction over basis functions `0..dim` via
/// [`tetraloma_geometry::coop`]. At most 6 buffers.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn function_eval_cooperative_kernel<F: Float, N: Size>(
    e_chunk: &[Vector<F, N>],
    tab: &[F],
    mat: &[Vector<F, N>],
    detj: &[Vector<F, N>],
    flags: &[u32],
    out: &mut [Vector<F, N>],
    e_offset: u32,
    e_stride: u32,
    mat_first_tile: u32,
    detj_first_tile: u32,
    out_first_tile: u32,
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
    let td = comptime!(l.tdim);
    let gd = comptime!(l.gdim);
    let parts = comptime!(l.parts);
    let op_vs = comptime!(l.mode.op_val_size(l.gdim));
    let ref_vs = comptime!(l.ref_vs());
    let comps = comptime!(l.ref_sum_comps());
    let mat_len = comptime!(l.tdim * l.gdim);
    let needs_mat = comptime!(l.mode.needs_jac() || l.mode.needs_pinv());
    let needs_detj = comptime!(l.mode.needs_detj());
    let surface_signed = comptime!(l.surface_signed());

    let dim_u = dim as usize;
    let last_k = dim - 1u32;
    let nq = num_points as usize;
    let last_q = num_points - 1u32;
    let bs_u = block_size as usize;
    let width = bs_u * parts;
    let last_w = (width as u32) - 1u32;
    let out_comps = bs_u * op_vs * parts;
    let e_off = e_offset as usize;
    let e_str = e_stride as usize;
    let e_k_step = width * e_str;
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
        let out_tile = out_first_tile as usize + local_tile;
        let mat_tile = mat_first_tile as usize + local_tile;
        let detj_tile = detj_first_tile as usize + local_tile;
        let flip_bit = if comptime!(surface_signed) {
            load_flip_bit::<N>(flags, first_cell, last_cell, v)
        } else {
            Vector::<u32, N>::broadcast(0u32)
        };

        for q in 0..nq {
            let q_safe = min(q as u32, last_q) as usize;
            let out_base = (out_tile * nq + q_safe) * out_comps;
            let m = load_mat_if_needed::<F, N>(
                mat, mat_tile, nq, q_safe, vpt, lane, needs_mat, mat_len,
            );
            let det_s = load_det_s_if_needed::<F, N>(
                detj,
                flip_bit,
                detj_tile,
                nq,
                q_safe,
                vpt,
                lane,
                needs_detj,
                surface_signed,
            );
            for w in 0..width {
                let w_safe = min(w as u32, last_w) as usize;
                let e_col = w_safe * e_str + e_off + v;
                let part = eval_coop_unit_sum::<F, N>(
                    e_chunk, tab, e_col, e_k_step, q_safe, d_stride, dim_u, last_k, last_tab, u, l,
                    g,
                );
                let total = coop::group_sum::<F, N>(&part, u, comps, g);
                match comptime!(l.mode) {
                    EvalMode::IdentityValue => {
                        if store {
                            out[(out_base + w_safe) * vpt + lane] = total[0];
                        }
                    }
                    EvalMode::L2PiolaValue
                    | EvalMode::CovariantCurl2d
                    | EvalMode::ContravariantDiv => {
                        if store {
                            out[(out_base + w_safe) * vpt + lane] = total[0] / det_s;
                        }
                    }
                    EvalMode::IdentityGrad | EvalMode::CovariantValue => {
                        let o_bc_part = if comptime!(parts == 1) {
                            out_base + w_safe * gd
                        } else {
                            out_base + (w_safe >> 1) * (gd * 2usize) + (w_safe & 1usize)
                        };
                        apply_kt_store::<F, N>(
                            &m, &total, out, o_bc_part, vpt, lane, store, td, gd, parts,
                        );
                    }
                    EvalMode::CovariantCurl3d => {
                        let o_bc_part = if comptime!(parts == 1) {
                            out_base + w_safe * 3usize
                        } else {
                            out_base + (w_safe >> 1) * 6usize + (w_safe & 1usize)
                        };
                        apply_j_div_det_store::<F, N>(
                            &m, &total, det_s, out, o_bc_part, vpt, lane, store, 3usize, 3usize,
                            parts,
                        );
                    }
                    EvalMode::ContravariantValue => {
                        let o_bc_part = if comptime!(parts == 1) {
                            out_base + w_safe * gd
                        } else {
                            out_base + (w_safe >> 1) * (gd * 2usize) + (w_safe & 1usize)
                        };
                        apply_j_div_det_store::<F, N>(
                            &m, &total, det_s, out, o_bc_part, vpt, lane, store, td, gd, parts,
                        );
                    }
                }
            }
        }
    }
}

pub(crate) fn effective_map_type<G: DeviceGrid>(space: &FunctionSpace<'_, G>) -> MapType {
    if let Some(m) = space.family().map {
        return m;
    }
    if !space.grid().cell_blocks().is_empty() {
        return space.dofmap(0).element.map_type();
    }
    match space.family().family {
        Family::Lagrange => MapType::Identity,
        Family::N1curl => MapType::CovariantPiola,
        Family::RaviartThomas => MapType::ContravariantPiola,
        _ => MapType::Identity,
    }
}

/// Shared release-mode chunk validator backing both [`validate_eval_chunks`] (internal buffers,
/// returning `SpaceMismatch` on metadata violation) and [`validate_values_chunks`] (user-supplied
/// `FunctionFields` chunks, returning `LengthMismatch` per Listing F2).
fn validate_chunks_impl<F: Real>(
    chunks: &[QuadChunk<F>],
    num_cells: usize,
    per_cell: usize,
    align: usize,
    tile: usize,
    mismatch_as_length: bool,
    msg: &'static str,
) -> Result<()> {
    if align == 0 || tile == 0 || !align.is_multiple_of(tile) {
        return Err(GridError::SpaceMismatch(msg));
    }
    let meta_err = |expected: usize, found: usize| {
        if mismatch_as_length {
            GridError::LengthMismatch { expected, found }
        } else {
            GridError::SpaceMismatch(msg)
        }
    };
    let mut seen = 0usize;
    for (ci, ch) in chunks.iter().enumerate() {
        if ch.first_cell != seen {
            return Err(meta_err(seen, ch.first_cell));
        }
        if !ch.first_cell.is_multiple_of(tile) {
            return Err(meta_err(
                ch.first_cell
                    .checked_next_multiple_of(tile)
                    .unwrap_or(num_cells),
                ch.first_cell,
            ));
        }
        let remaining = num_cells - seen;
        if ch.num_cells > remaining {
            return Err(meta_err(remaining, ch.num_cells));
        }
        let is_last = ci + 1 == chunks.len();
        if !is_last && (ch.num_cells == 0 || !ch.num_cells.is_multiple_of(tile)) {
            return Err(meta_err(
                ch.num_cells
                    .max(1)
                    .checked_next_multiple_of(tile)
                    .unwrap_or(remaining),
                ch.num_cells,
            ));
        }
        let padded = ch
            .num_cells
            .checked_next_multiple_of(align)
            .ok_or(GridError::TooLarge)?;
        let expected = padded.checked_mul(per_cell).ok_or(GridError::TooLarge)?;
        if ch.data.len() != expected {
            return Err(GridError::LengthMismatch {
                expected,
                found: ch.data.len(),
            });
        }
        fit_u32(expected)?;
        seen += ch.num_cells;
    }
    if seen != num_cells {
        return Err(GridError::LengthMismatch {
            expected: num_cells,
            found: seen,
        });
    }
    Ok(())
}

/// Validates that `chunks` contiguously partition `0..num_cells` with `align`-aligned boundaries
/// and exact padded buffer lengths before `chunk_pairs_raw` and `launch_unchecked` (enforced in
/// release builds as well as debug builds).
pub(crate) fn validate_eval_chunks<F: Real>(
    chunks: &[QuadChunk<F>],
    num_cells: usize,
    per_cell: usize,
    align: usize,
    tile: usize,
    msg: &'static str,
) -> Result<()> {
    validate_chunks_impl(chunks, num_cells, per_cell, align, tile, false, msg)
}

/// Validates user-supplied `FunctionFields` chunks (possibly mutated via `block_mut`) before
/// `launch_unchecked`, returning [`GridError::LengthMismatch`] on any invalid metadata or length.
pub(crate) fn validate_values_chunks<F: Real>(
    chunks: &[QuadChunk<F>],
    num_cells: usize,
    per_cell: usize,
    tile: usize,
) -> Result<()> {
    validate_chunks_impl(
        chunks,
        num_cells,
        per_cell,
        tile,
        tile,
        true,
        "invalid FunctionFields tile width",
    )
}

/// Launches `FunctionEval` / `FunctionEvalComplex` (`direct`, `loops`, `shared`, or
/// `cooperative`) over one cell block.
#[allow(clippy::too_many_arguments)]
pub(crate) fn eval_block<F: Real>(
    client: &Client,
    cell: CellType,
    degree: u32,
    dim: usize,
    layout: EvalLayout,
    block_size: usize,
    num_cells: usize,
    num_points: usize,
    e_chunks: &[QuadChunk<F>],
    tab: &DeviceBuffer<F>,
    mat_chunks: Option<&[QuadChunk<F>]>,
    detj_chunks: Option<&[QuadChunk<F>]>,
    flags: Option<&DeviceBuffer<u32>>,
    out_chunks: &mut [QuadChunk<F>],
) -> Result<()> {
    if layout.surface_signed() && num_cells > 0 {
        match flags {
            Some(fl) if fl.len() >= num_cells => {}
            _ => {
                return Err(GridError::SpaceMismatch(
                    "missing or short cell flags for codimension-1 surface evaluation",
                ));
            }
        }
    }
    if let Some(fl) = flags {
        client.check_buffer(fl)?;
    }
    if num_cells == 0 || num_points == 0 || dim == 0 {
        return Ok(());
    }
    check_parts(layout.parts)?;
    if layout.tile == 0 || !layout.tile.is_power_of_two() || !VECTOR_PAD.is_multiple_of(layout.tile)
    {
        return Err(GridError::SpaceMismatch("invalid evaluation tile width"));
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
    if tab.len() < want_tab {
        return Err(GridError::LengthMismatch {
            expected: want_tab,
            found: tab.len(),
        });
    }
    fit_u32(tab.len())?;

    let tile = layout.tile;
    if block_size == 0 {
        return Err(GridError::SpaceMismatch("block_size must be positive"));
    }
    let width = block_size
        .checked_mul(layout.parts)
        .ok_or(GridError::TooLarge)?;
    let e_per_cell = dim.checked_mul(width).ok_or(GridError::TooLarge)?;
    let out_comps = block_size
        .checked_mul(layout.mode.op_val_size(layout.gdim))
        .and_then(|v| v.checked_mul(layout.parts))
        .ok_or(GridError::TooLarge)?;
    let out_per_cell = num_points
        .checked_mul(out_comps)
        .ok_or(GridError::TooLarge)?;
    validate_eval_chunks(
        e_chunks,
        num_cells,
        e_per_cell,
        VECTOR_PAD,
        tile,
        "invalid E-vector chunks for evaluation",
    )?;
    validate_eval_chunks(
        out_chunks,
        num_cells,
        out_per_cell,
        tile,
        tile,
        "invalid output chunks for evaluation",
    )?;

    let needs_mat = layout.mode.needs_jac() || layout.mode.needs_pinv();
    let needs_detj = layout.mode.needs_detj();
    if needs_mat {
        let mc = mat_chunks.ok_or(GridError::SpaceMismatch(
            "missing Jacobian/pseudo-inverse chunks for evaluation mode",
        ))?;
        let mat_per_cell = num_points
            .checked_mul(layout.tdim * layout.gdim)
            .ok_or(GridError::TooLarge)?;
        validate_eval_chunks(
            mc,
            num_cells,
            mat_per_cell,
            tile,
            tile,
            "invalid Jacobian/pseudo-inverse chunks for evaluation",
        )?;
    }
    if needs_detj {
        let dc = detj_chunks.ok_or(GridError::SpaceMismatch(
            "missing det J chunks for evaluation mode",
        ))?;
        validate_eval_chunks(
            dc,
            num_cells,
            num_points,
            tile,
            tile,
            "invalid det J chunks for evaluation",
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

    let mut slices: [&[QuadChunk<F>]; 4] = [e_chunks, &*out_chunks, &[], &[]];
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
    let ranges = chunk_pairs_raw(&slices[..n_slices], tile, None);

    if client.is_native_cpu() {
        for r in &ranges {
            native::eval::Launch {
                client,
                kind: kernel_kind,
                live: layout.mode.live_vectors(layout.tdim, layout.gdim),
                l: layout,
                dim,
                num_points,
                block_size,
                first_cell: r.first_cell,
                padded_cells: r.padded_cells,
                last_cell: num_cells - 1,
                e: part(e_chunks, &r, 0),
                e_stride: e_chunks[r.chunks()[0]]
                    .num_cells
                    .next_multiple_of(VECTOR_PAD),
                values: part(out_chunks, &r, 1),
                tab,
                mat: mat_chunks
                    .zip(mat_idx)
                    .map(|(chunks, i)| part(chunks, &r, i)),
                det: detj_chunks
                    .zip(detj_idx)
                    .map(|(chunks, i)| part(chunks, &r, i)),
                flags: flags.filter(|_| layout.surface_signed()),
            }
            .evaluate()?;
            record_launch(family, strategy);
        }
        return Ok(());
    }

    let dim_u32 = fit_u32(dim)?;
    let nq_u32 = fit_u32(num_points)?;
    let bs_u32 = fit_u32(block_size)?;
    let last_cell = fit_u32(num_cells - 1)?;
    let tab_len = fit_u32(want_tab)?;
    let last_tab = fit_u32(want_tab - 1)?;
    let live = layout.mode.live_vectors(layout.tdim, layout.gdim);
    let flags_buf = flags
        .filter(|fl| fl.len() > 0)
        .unwrap_or_else(|| fallback_flags.as_ref().unwrap());

    for r in &ranges {
        let chunks = r.chunks();
        let e_ch = &e_chunks[chunks[0]];
        let out_ch = &out_chunks[chunks[1]];
        let e_stride_cells = e_ch
            .num_cells
            .checked_next_multiple_of(VECTOR_PAD)
            .ok_or(GridError::TooLarge)?;

        let (mat_buf, mat_first_tile) = match (mat_chunks, mat_idx) {
            (Some(mc), Some(idx)) => {
                let ch = &mc[chunks[idx]];
                (&ch.data, fit_u32((r.first_cell - ch.first_cell) / tile)?)
            }
            // Comptime-dead binding when `!needs_mat`: reuse read-only `e_ch.data` (non-empty and
            // `VECTOR_PAD`-aligned) instead of allocating a dummy buffer per block.
            _ => (&e_ch.data, 0u32),
        };
        let (detj_buf, detj_first_tile) = match (detj_chunks, detj_idx) {
            (Some(dc), Some(idx)) => {
                let ch = &dc[chunks[idx]];
                (&ch.data, fit_u32((r.first_cell - ch.first_cell) / tile)?)
            }
            // Comptime-dead binding when `!needs_detj`: reuse read-only `e_ch.data`.
            _ => (&e_ch.data, 0u32),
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
                let comps = layout.ref_sum_comps();
                let (p, g) = coop::plan(
                    client,
                    kernel_kind,
                    r.padded_cells,
                    size_of::<F>(),
                    tile,
                    live + coop::tree_live(comps),
                    dim,
                    comps,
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
        let out_first_tile = fit_u32((r.first_cell - out_ch.first_cell) / tile)?;
        let first_cell = fit_u32(r.first_cell)?;
        let num_vectors = fit_u32(r.padded_cells / n)?;
        if plan.num_vectors < num_vectors {
            return Err(GridError::TooLarge);
        }

        debug_assert_bindings(client, 6);
        match strategy {
            Strategy::Direct => {
                debug_assert!(degree <= DIRECT_MAX_DEGREE);
                // SAFETY: `validate_eval_chunks` enforced every chunk's contiguous tile-aligned
                // layout and exact padded buffer length in release builds; `n` divides `tile`,
                // which divides `VECTOR_PAD` and `r.padded_cells`. Inactive lanes clamp `v` to
                // `0` (`num_vectors >= 1`), `q` and `w` clamp to valid ranges, `tab` reads clamp
                // to `last_tab = want_tab - 1 < tab.len()`, and only stores to `out` are guarded
                // by `active`.
                unsafe {
                    function_eval_direct_kernel::launch_unchecked::<F>(
                        client.as_cubecl().ok_or(UnsupportedBackend("CubeCL"))?,
                        plan.cube_count,
                        plan.cube_dim,
                        n,
                        e_ch.data.as_cubecl()?.vector_arg(n),
                        tab.as_cubecl()?.arg(),
                        mat_buf.as_cubecl()?.vector_arg(n),
                        detj_buf.as_cubecl()?.vector_arg(n),
                        flags_buf.as_cubecl()?.arg(),
                        out_ch.data.as_cubecl()?.vector_arg(n),
                        e_offset,
                        e_stride,
                        mat_first_tile,
                        detj_first_tile,
                        out_first_tile,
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
                // `shared_mem::plan`, `shared_mem::stage` copies `tab[..want_tab]` into shared
                // memory in uniform control flow behind `sync_cube`, and all `tab_at` reads clamp
                // to `last_tab = want_tab - 1 < shared_cap`.
                unsafe {
                    function_eval_shared_kernel::launch_unchecked::<F>(
                        client.as_cubecl().ok_or(UnsupportedBackend("CubeCL"))?,
                        plan.cube_count,
                        plan.cube_dim,
                        n,
                        e_ch.data.as_cubecl()?.vector_arg(n),
                        tab.as_cubecl()?.arg(),
                        mat_buf.as_cubecl()?.vector_arg(n),
                        detj_buf.as_cubecl()?.vector_arg(n),
                        flags_buf.as_cubecl()?.arg(),
                        out_ch.data.as_cubecl()?.vector_arg(n),
                        e_offset,
                        e_stride,
                        mat_first_tile,
                        detj_first_tile,
                        out_first_tile,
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
                // vectors per cube) and ensured `group.units` divides `group.leaves <= dim`. Every
                // unit in a cube runs the same `count`, `nq` and `width` trip counts so `sync_cube`
                // inside `coop::group_sum` is reached uniformly; inactive slots clamp `v` to
                // `num_vectors - 1`, `k` clamps to `dim - 1`, `tab` reads clamp to `last_tab`, and
                // only `u == 0 && active` writes to `out`.
                unsafe {
                    function_eval_cooperative_kernel::launch_unchecked::<F>(
                        client.as_cubecl().ok_or(UnsupportedBackend("CubeCL"))?,
                        plan.cube_count,
                        plan.cube_dim,
                        n,
                        e_ch.data.as_cubecl()?.vector_arg(n),
                        tab.as_cubecl()?.arg(),
                        mat_buf.as_cubecl()?.vector_arg(n),
                        detj_buf.as_cubecl()?.vector_arg(n),
                        flags_buf.as_cubecl()?.arg(),
                        out_ch.data.as_cubecl()?.vector_arg(n),
                        e_offset,
                        e_stride,
                        mat_first_tile,
                        detj_first_tile,
                        out_first_tile,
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
                // SAFETY: as above for `loops` with runtime `dim_u32` and global `tab`.
                unsafe {
                    function_eval_loops_kernel::launch_unchecked::<F>(
                        client.as_cubecl().ok_or(UnsupportedBackend("CubeCL"))?,
                        plan.cube_count,
                        plan.cube_dim,
                        n,
                        e_ch.data.as_cubecl()?.vector_arg(n),
                        tab.as_cubecl()?.arg(),
                        mat_buf.as_cubecl()?.vector_arg(n),
                        detj_buf.as_cubecl()?.vector_arg(n),
                        flags_buf.as_cubecl()?.arg(),
                        out_ch.data.as_cubecl()?.vector_arg(n),
                        e_offset,
                        e_stride,
                        mat_first_tile,
                        detj_first_tile,
                        out_first_tile,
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
    Ok(())
}

fn evaluate_source_points<'p, G: DeviceGrid, S: Source<G>>(
    source: &S,
    point_sets: impl Fn(<G::TD as TopoDim>::Cell) -> Result<&'p PointSet<G::F, G::TD>>,
    op: Op,
) -> Result<FunctionFields<G::F>> {
    let parts = S::Scalar::PARTS;
    check_parts(parts)?;
    let space = source.space();
    let grid = space.grid();
    let client = grid.client();
    let (td, gd) = (<G::TD as Dim>::N, <G::GD as Dim>::N);
    let map_type = effective_map_type(space);
    let mode = EvalMode::from_map_op(map_type, op, td, gd)?;

    let width = space
        .block_size()
        .checked_mul(parts)
        .ok_or(GridError::TooLarge)?;
    let expected_l_len = space
        .index_map()
        .num_local()
        .checked_mul(width)
        .ok_or(GridError::TooLarge)?;
    fit_u32(expected_l_len)?;
    let coeffs = source.coefficients();
    client.check_buffer(coeffs)?;
    if coeffs.len() != expected_l_len {
        return Err(GridError::LengthMismatch {
            expected: expected_l_len,
            found: coeffs.len(),
        });
    }

    let cell_blocks = grid.cell_blocks();
    let surface_signed = mode.needs_detj() && td == 2 && gd == 3;
    let needs_geom = mode.needs_jac() || mode.needs_pinv() || mode.needs_detj();
    if needs_geom {
        client.check_buffer(grid.nodes())?;
    }
    let mut sets = Vec::with_capacity(cell_blocks.len());
    let mut shapes = Vec::with_capacity(cell_blocks.len());
    let mut perm_infos = Vec::with_capacity(cell_blocks.len());
    for (b, cb) in cell_blocks.iter().enumerate() {
        let ps = point_sets(cb.cell)?;
        crate::util::check_point_set_client(client, ps.client())?;
        let num_local = cb.index_map.num_local();
        if surface_signed && cb.flags.len() < num_local {
            return Err(GridError::SpaceMismatch(
                "missing or short cell flags for codimension-1 surface evaluation",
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
        sets.push(ps);
        shapes.push((num_local, ps.len()));
        perm_infos.push(perm_info);
    }

    let op_vs = mode.op_val_size(gd);
    let components = space
        .block_size()
        .checked_mul(op_vs)
        .and_then(|v| v.checked_mul(parts))
        .ok_or(GridError::TooLarge)?;
    let mut out = FunctionFields::<G::F>::uninit_with_shapes(client, &shapes, components)?;

    let any_work = cell_blocks
        .iter()
        .zip(&sets)
        .enumerate()
        .any(|(b, (cb, ps))| {
            cb.index_map.num_local() > 0 && !ps.is_empty() && space.dofmap(b).element.dim() > 0
        });
    if !any_work {
        return Ok(out);
    }

    let mut e_vec = gather_to_evector(space, coeffs, parts)?;
    apply_dof_transform_with_perms(
        space,
        &mut e_vec,
        &perm_infos,
        parts,
        TransformDirection::Forward,
    )?;

    let layout = EvalLayout {
        tdim: td,
        gdim: gd,
        tile: out.tile(),
        parts,
        mode,
    };
    for (b, (cb, ps)) in cell_blocks.iter().zip(sets).enumerate() {
        let num_cells = cb.index_map.num_local();
        let nq = ps.len();
        let dm = space.dofmap(b);
        let dim = dm.element.dim();
        if num_cells == 0 || nq == 0 || dim == 0 {
            continue;
        }
        let tab = ps.tabulate_element(&dm.element, mode.nderivs())?;
        let jac = mode
            .needs_jac()
            .then(|| jacobians_block(grid, b, ps))
            .transpose()?;
        let pinv = mode
            .needs_pinv()
            .then(|| pseudo_inverse_block(grid, b, ps))
            .transpose()?;
        let detj = mode
            .needs_detj()
            .then(|| detj_block(grid, b, ps))
            .transpose()?;

        if jac.as_ref().is_some_and(|f| f.tile() != layout.tile)
            || pinv.as_ref().is_some_and(|f| f.tile() != layout.tile)
            || detj.as_ref().is_some_and(|f| f.tile() != layout.tile)
        {
            return Err(GridError::SpaceMismatch(
                "geometric factor tile width does not match evaluation output tile width",
            ));
        }

        let mat_chunks = jac
            .as_ref()
            .map(|f| f.chunks())
            .or_else(|| pinv.as_ref().map(|f| f.chunks()));
        let detj_chunks = detj.as_ref().map(|f| f.chunks());
        // Always pass `&cb.flags` so `eval_block` reuses it as the unread `u32` binding when
        // `!layout.surface_signed()` instead of allocating a dummy buffer.
        let flags = Some(&cb.flags);

        eval_block(
            client,
            dm.element.key().cell,
            dm.element.key().degree,
            dim,
            layout,
            space.block_size(),
            num_cells,
            nq,
            &e_vec.blocks[b],
            &tab,
            mat_chunks,
            detj_chunks,
            flags,
            out.block_mut(b),
        )?;
    }

    Ok(out)
}

pub(crate) fn evaluate_source<G: DeviceGrid, S: Source<G>>(
    source: &S,
    rule: &QuadRule<G::F, G::TD>,
    op: Op,
) -> Result<FunctionFields<G::F>> {
    evaluate_source_points(source, |cell| rule.get(cell), op)
}

pub(crate) fn evaluate_source_facets<G: DeviceGrid, S: Source<G>>(
    source: &S,
    rule: &FacetQuadRule<G::F, G::TD>,
    op: Op,
) -> Result<FunctionFields<G::F>> {
    evaluate_source_points(source, |cell| Ok(rule.get(cell)?.points()), op)
}

#[cfg(test)]
mod tests {
    use num_complex::Complex;
    use tetraloma::{
        Cell2, Cell3, D1, D2, D3, DeviceGrid, FacetQuadRule, Mesh, MeshBuilder, NodeFamily,
        OrientationRule, PlanarMesh, PointSet, QuadRule, QuadratureType,
    };
    use tetraloma_device::Client;
    use tetraloma_device::{
        DeviceBuffer, FieldScalar, KernelKind, Real, VECTOR_PAD, VectorSizeOverride,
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
    use tetraloma_testing::cubecl_reference_client;
    use tetraloma_testing::{
        TOL_F32, TOL_F64, bitwise_device, cube_box, interval_box, mixed_surface, sphere,
        square_box, supports, test_client,
    };
    use tetraloma_topology::GridError;

    use super::{EvalLayout, EvalMode, eval_block, evaluate_source_points};
    use crate::policy::{FunctionStrategyFamily, hook, runs_as};
    use crate::{Continuity, ElementFamily, FunctionSpace, GridFunction, Op};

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

    fn assert_close_f64(label: &str, got: &[f64], want: &[f64], tol: f64) {
        assert_eq!(got.len(), want.len(), "{label}: length mismatch");
        let scale = want
            .iter()
            .fold(0.0_f64, |acc, &x| acc.max(x.abs()))
            .max(1.0);
        for (i, (&g, &w)) in got.iter().zip(want).enumerate() {
            let err = (g - w).abs();
            assert!(
                err <= tol * scale,
                "{label}[{i}]: got {g}, want {w}, err {err:.3e} > tol {:.3e}",
                tol * scale
            );
        }
    }

    fn assert_slices_close<F: Real>(label: &str, got: &[F], want: &[F]) {
        let g: Vec<f64> = got.iter().map(|v| v.widen()).collect();
        let w: Vec<f64> = want.iter().map(|v| v.widen()).collect();
        assert_close_f64(label, &g, &w, tol_for::<F>());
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

    fn check_validation_edge_cases_and_multichunk<F: Real + FieldScalar<Real = F>>(client: &Client)
    where
        Complex<F>: FieldScalar<Real = F>,
    {
        // All invalid (MapType, Op) combinations return SpaceMismatch.
        let m1 = build_mesh_with_entities::<F, D1, D1>(interval_box(2, 1), client);
        let r1 = QuadRule::for_grid(&m1, 1).unwrap();
        let sp1 = FunctionSpace::new(
            &m1,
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
        let u1 = GridFunction::<_, F>::zeros(&sp1).unwrap();
        for bad in [Op::Curl, Op::Div] {
            assert!(matches!(
                u1.evaluate(&r1, bad),
                Err(GridError::SpaceMismatch(_))
            ));
        }

        let m2 = build_mesh_with_entities::<F, D2, D2>(square_box(Cell2::Triangle, 2, 1), client);
        let r2 = QuadRule::for_grid(&m2, 1).unwrap();
        let invalid_2d = [
            (
                ef(
                    Family::Lagrange,
                    1,
                    Variant::Nodal(NodeFamily::Equispaced),
                    None,
                ),
                Continuity::Continuous,
                &[Op::Curl, Op::Div][..],
            ),
            (
                ef(
                    Family::Lagrange,
                    1,
                    Variant::Legendre,
                    Some(MapType::L2Piola),
                ),
                Continuity::Discontinuous,
                &[Op::Grad, Op::Curl, Op::Div][..],
            ),
            (
                ef(Family::N1curl, 1, Variant::Legendre, None),
                Continuity::Continuous,
                &[Op::Grad, Op::Div][..],
            ),
            (
                ef(Family::RaviartThomas, 1, Variant::Legendre, None),
                Continuity::Continuous,
                &[Op::Grad, Op::Curl][..],
            ),
        ];
        for (fam, cont, bad_ops) in invalid_2d {
            let sp = FunctionSpace::new(&m2, fam, cont, &[]).unwrap();
            let u = GridFunction::<_, F>::zeros(&sp).unwrap();
            for &op in bad_ops {
                assert!(
                    matches!(u.evaluate(&r2, op), Err(GridError::SpaceMismatch(_))),
                    "2D {fam:?} {op:?}"
                );
            }
        }

        let m3 = build_mesh_with_entities::<F, D3, D3>(cube_box(Cell3::Tetrahedron, 1, 1), client);
        let r3 = QuadRule::for_grid(&m3, 1).unwrap();
        for (fam, bad_ops) in [
            (
                ef(Family::N1curl, 1, Variant::Legendre, None),
                [Op::Grad, Op::Div],
            ),
            (
                ef(Family::RaviartThomas, 1, Variant::Legendre, None),
                [Op::Grad, Op::Curl],
            ),
        ] {
            let sp = FunctionSpace::new(&m3, fam, Continuity::Continuous, &[]).unwrap();
            let u = GridFunction::<_, F>::zeros(&sp).unwrap();
            for op in bad_ops {
                assert!(
                    matches!(u.evaluate(&r3, op), Err(GridError::SpaceMismatch(_))),
                    "3D {fam:?} {op:?}"
                );
            }
        }

        // Empty mesh: valid ops succeed with 0 blocks and 0 kernel launches; invalid ops fail.
        let empty: PlanarMesh<F> = MeshBuilder::new(client).build().unwrap();
        let empty_rule = QuadRule::<F, D2>::for_grid(&empty, 1).unwrap();
        let empty_frule = FacetQuadRule::<F, D2>::for_grid(&empty, 1).unwrap();
        let empty_sp = FunctionSpace::new(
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
        let empty_u = GridFunction::<_, Complex<F>>::zeros(&empty_sp).unwrap();
        let (res, plans) = record_plans(|| empty_u.evaluate(&empty_rule, Op::Grad));
        let ef_out = res.unwrap();
        assert_eq!((ef_out.num_blocks(), ef_out.components()), (0, 2 * 2 * 2));
        assert!(plans.is_empty());
        assert_eq!(
            empty_u
                .evaluate_facets(&empty_frule, Op::Value)
                .unwrap()
                .num_blocks(),
            0
        );
        assert!(matches!(
            empty_u.evaluate(&empty_rule, Op::Curl),
            Err(GridError::SpaceMismatch(_))
        ));

        // Empty cell block (0 cells) and zero-point PointSet launch zero kernels.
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
        let zu = GridFunction::<_, F>::zeros(&zsp).unwrap();
        let (zres, zplans) = record_plans(|| zu.evaluate(&r2, Op::Value));
        let zfields = zres.unwrap();
        assert_eq!((zfields.num_blocks(), zfields.num_cells(0)), (1, 0));
        assert!(zfields.to_host_cell_major(0).unwrap().is_empty());
        assert!(zplans.is_empty());

        let sp_m2 = FunctionSpace::new(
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
        let mut u_m2 = GridFunction::<_, F>::zeros(&sp_m2).unwrap();
        let empty_ps =
            PointSet::<F, D2>::from_points(client, Cell2::Triangle, vec![], vec![]).unwrap();
        let (zpres, zpplans) =
            record_plans(|| evaluate_source_points(&u_m2, |_| Ok(&empty_ps), Op::Grad));
        let zpfields = zpres.unwrap();
        assert_eq!((zpfields.num_cells(0), zpfields.num_points(0)), (8, 0));
        assert!(zpfields.to_host_cell_major(0).unwrap().is_empty());
        assert!(zpplans.is_empty());

        // Missing cell type in QuadRule returns CellNotInRule; mutated buffer length returns LengthMismatch.
        let quad_only =
            QuadRule::<F, D2>::new(client, &[Cell2::Quadrilateral], 1, QuadratureType::Default)
                .unwrap();
        assert!(matches!(
            u_m2.evaluate(&quad_only, Op::Value),
            Err(GridError::CellNotInRule(_))
        ));
        *u_m2.coefficients_mut() = DeviceBuffer::<F>::zeros(client, 1).unwrap();
        assert!(matches!(
            u_m2.evaluate(&r2, Op::Value),
            Err(GridError::LengthMismatch { .. })
        ));
        assert!(matches!(
            evaluate_source_points(&u_m2, |_| Ok(&empty_ps), Op::Value),
            Err(GridError::LengthMismatch { .. })
        ));

        // Release-mode `eval_block` checks: derivative tabulations need `1 + td` blocks
        // (3 in 2D, 4 in 3D), and short E-vector / output chunks fail before `launch_unchecked`.
        {
            let short_tab = DeviceBuffer::<F>::zeros(client, 2 * 3 * 3).unwrap(); // only 2 blocks in 2D
            let e_ok = alloc_chunks::<F>(client, 4, 3, VECTOR_PAD, VECTOR_PAD).unwrap();
            let mut out_ok = alloc_chunks::<F>(client, 4, 3 * 2, 4, 4).unwrap();
            let mat_ok = alloc_chunks::<F>(client, 4, 3 * 4, 4, 4).unwrap();
            assert!(matches!(
                eval_block(
                    client,
                    CellType::Triangle,
                    1,
                    3,
                    EvalLayout {
                        tdim: 2,
                        gdim: 2,
                        tile: 4,
                        parts: 1,
                        mode: EvalMode::IdentityGrad,
                    },
                    1,
                    4,
                    3,
                    &e_ok,
                    &short_tab,
                    Some(&mat_ok),
                    None,
                    None,
                    &mut out_ok,
                ),
                Err(GridError::LengthMismatch {
                    expected: 27,
                    found: 18
                })
            ));
            let full_tab = DeviceBuffer::<F>::zeros(client, 3 * 3 * 3).unwrap();
            let mut out_short = vec![QuadChunk {
                first_cell: 0,
                num_cells: 4,
                data: DeviceBuffer::<F>::zeros(client, 1).unwrap(),
            }];
            assert!(matches!(
                eval_block(
                    client,
                    CellType::Triangle,
                    1,
                    3,
                    EvalLayout {
                        tdim: 2,
                        gdim: 2,
                        tile: 4,
                        parts: 1,
                        mode: EvalMode::IdentityGrad,
                    },
                    1,
                    4,
                    3,
                    &e_ok,
                    &full_tab,
                    Some(&mat_ok),
                    None,
                    None,
                    &mut out_short,
                ),
                Err(GridError::LengthMismatch { .. })
            ));
        }

        // Strategy dispatch and fallbacks: `Direct` (p <= 4), `Shared` (when `tab` fits), and
        // `Cooperative` (when `coop::fits`) run and agree with `Loops`; `Direct` at p = 5,
        // `Shared` under tiny `max_shared_memory_size`, `Cooperative` under tiny GPU shared
        // memory, and `SumFactorised` fall back to and record `Strategy::Loops`.
        {
            let u_ok = GridFunction::<_, F>::from_coefficients(
                &sp_m2,
                DeviceBuffer::from_host(client, &det_vec(sp_m2.index_map().num_local(), 51))
                    .unwrap(),
            )
            .unwrap();
            let u_cx = GridFunction::<_, Complex<F>>::from_coefficients(
                &sp_m2,
                DeviceBuffer::from_host(client, &det_vec(sp_m2.index_map().num_local() * 2, 53))
                    .unwrap(),
            )
            .unwrap();
            let loops_r = hook::with(
                FunctionStrategyFamily::FunctionEval,
                StrategyOverride::Fixed(Strategy::Loops),
                || {
                    u_ok.evaluate(&r2, Op::Value)
                        .unwrap()
                        .to_host_cell_major(0)
                        .unwrap()
                },
            );
            let loops_c = hook::with(
                FunctionStrategyFamily::FunctionEvalComplex,
                StrategyOverride::Fixed(Strategy::Loops),
                || {
                    u_cx.evaluate(&r2, Op::Value)
                        .unwrap()
                        .to_host_cell_major(0)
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
                                u_ok.evaluate(&r2, Op::Value)
                                    .unwrap()
                                    .to_host_cell_major(0)
                                    .unwrap(),
                                u_cx.evaluate(&r2, Op::Value)
                                    .unwrap()
                                    .to_host_cell_major(0)
                                    .unwrap(),
                            )
                        })
                    })
                });
                let eval_ran: Vec<_> = ran
                    .into_iter()
                    .filter(|(f, _)| {
                        matches!(
                            f,
                            FunctionStrategyFamily::FunctionEval
                                | FunctionStrategyFamily::FunctionEvalComplex
                        )
                    })
                    .collect();
                assert_eq!(
                    eval_ran,
                    vec![
                        (FunctionStrategyFamily::FunctionEval, expected),
                        (FunctionStrategyFamily::FunctionEvalComplex, expected),
                    ],
                    "forced {forced:?} expected {expected:?}"
                );
                assert_strategy_vs_loops(
                    &format!("eval real {forced:?} vs Loops"),
                    expected,
                    &hr,
                    &loops_r,
                );
                assert_strategy_vs_loops(
                    &format!("eval cx {forced:?} vs Loops"),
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
                        with_properties(props, || {
                            hook::with(FunctionStrategyFamily::FunctionEval, ov, || {
                                hook::with(FunctionStrategyFamily::FunctionEvalComplex, ov, || {
                                    (
                                        u_ok.evaluate(&r2, Op::Value)
                                            .unwrap()
                                            .to_host_cell_major(0)
                                            .unwrap(),
                                        u_cx.evaluate(&r2, Op::Value)
                                            .unwrap()
                                            .to_host_cell_major(0)
                                            .unwrap(),
                                    )
                                })
                            })
                        })
                    });
                    let eval_ran: Vec<_> = ran
                        .into_iter()
                        .filter(|(f, _)| {
                            matches!(
                                f,
                                FunctionStrategyFamily::FunctionEval
                                    | FunctionStrategyFamily::FunctionEvalComplex
                            )
                        })
                        .collect();
                    assert_eq!(
                        eval_ran,
                        vec![
                            (FunctionStrategyFamily::FunctionEval, expected),
                            (FunctionStrategyFamily::FunctionEvalComplex, expected),
                        ],
                        "cooperative boundary at limit={limit}"
                    );
                    assert_strategy_vs_loops(
                        &format!("eval coop boundary real limit={limit}"),
                        expected,
                        &hr,
                        &loops_r,
                    );
                    assert_strategy_vs_loops(
                        &format!("eval coop boundary cx limit={limit}"),
                        expected,
                        &hc,
                        &loops_c,
                    );
                }
            }

            // `Shared` falls back to `Loops` when `max_shared_memory_size` is 0 or 1 byte short,
            // and runs `Shared` at the exact byte boundary `want_bytes`.
            let ps2 = r2.get(Cell2::Triangle).unwrap();
            let want_bytes = ps2.len() * sp_m2.dofmap(0).element.dim() * size_of::<F>();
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
                                    u_ok.evaluate(&r2, Op::Value)
                                        .unwrap()
                                        .to_host_cell_major(0)
                                        .unwrap(),
                                    u_cx.evaluate(&r2, Op::Value)
                                        .unwrap()
                                        .to_host_cell_major(0)
                                        .unwrap(),
                                )
                            })
                        })
                    })
                });
                let eval_ran: Vec<_> = ran
                    .into_iter()
                    .filter(|(f, _)| {
                        matches!(
                            f,
                            FunctionStrategyFamily::FunctionEval
                                | FunctionStrategyFamily::FunctionEvalComplex
                        )
                    })
                    .collect();
                assert_eq!(
                    eval_ran,
                    vec![
                        (FunctionStrategyFamily::FunctionEval, expected),
                        (FunctionStrategyFamily::FunctionEvalComplex, expected),
                    ],
                    "shared boundary at limit={limit}"
                );
                assert_slices_match(
                    &format!("eval shared boundary real limit={limit}"),
                    &hr,
                    &loops_r,
                );
                assert_slices_match(
                    &format!("eval shared boundary cx limit={limit}"),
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
            let u4 = GridFunction::<_, F>::from_coefficients(
                &sp_p4,
                DeviceBuffer::from_host(client, &det_vec(sp_p4.index_map().num_local(), 57))
                    .unwrap(),
            )
            .unwrap();
            let r4_loops = hook::with(
                FunctionStrategyFamily::FunctionEval,
                StrategyOverride::Fixed(Strategy::Loops),
                || {
                    u4.evaluate(&r2, Op::Grad)
                        .unwrap()
                        .to_host_cell_major(0)
                        .unwrap()
                },
            );
            let (r4_dir, ran4) = hook::recording(|| {
                hook::with(
                    FunctionStrategyFamily::FunctionEval,
                    StrategyOverride::Fixed(Strategy::Direct),
                    || {
                        u4.evaluate(&r2, Op::Grad)
                            .unwrap()
                            .to_host_cell_major(0)
                            .unwrap()
                    },
                )
            });
            assert!(
                ran4.contains(&(
                    FunctionStrategyFamily::FunctionEval,
                    runs_as(client, Strategy::Direct)
                )),
                "p=4 direct: {ran4:?}"
            );
            assert_slices_match("eval p=4 direct vs loops", &r4_dir, &r4_loops);

            let sp_p5 = FunctionSpace::new(
                &m2,
                ef(Family::Lagrange, 5, Variant::Nodal(NodeFamily::Gll), None),
                Continuity::Continuous,
                &[],
            )
            .unwrap();
            let u5 = GridFunction::<_, F>::from_coefficients(
                &sp_p5,
                DeviceBuffer::from_host(client, &det_vec(sp_p5.index_map().num_local(), 59))
                    .unwrap(),
            )
            .unwrap();
            let r5_loops = hook::with(
                FunctionStrategyFamily::FunctionEval,
                StrategyOverride::Fixed(Strategy::Loops),
                || {
                    u5.evaluate(&r2, Op::Value)
                        .unwrap()
                        .to_host_cell_major(0)
                        .unwrap()
                },
            );
            let (r5_dir, ran5) = hook::recording(|| {
                hook::with(
                    FunctionStrategyFamily::FunctionEval,
                    StrategyOverride::Fixed(Strategy::Direct),
                    || {
                        u5.evaluate(&r2, Op::Value)
                            .unwrap()
                            .to_host_cell_major(0)
                            .unwrap()
                    },
                )
            });
            assert!(
                ran5.contains(&(FunctionStrategyFamily::FunctionEval, Strategy::Loops)),
                "p=5 direct fallback: {ran5:?}"
            );
            assert_slices_match("eval p=5 direct fallback vs loops", &r5_dir, &r5_loops);

            // Worst-case `p = 4` `Direct` eval compile/launch check: `Hexahedron` `N1curl` `p = 4`
            // (`dim = 300`, `Op::Curl`, real & complex), explicitly fixed at `N = 1` so the gate's
            // `TETRALOMA_VECTOR_SIZE=widest` does not hit C20 (`SimpleCSEPass` at `dim * N`).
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
            let nd_h = sp_hex4.index_map().num_local();
            let uh_r = GridFunction::<_, F>::from_coefficients(
                &sp_hex4,
                DeviceBuffer::from_host(client, &det_vec(nd_h, 61)).unwrap(),
            )
            .unwrap();
            let uh_c = GridFunction::<_, Complex<F>>::from_coefficients(
                &sp_hex4,
                DeviceBuffer::from_host(client, &det_vec(nd_h * 2, 63)).unwrap(),
            )
            .unwrap();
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
                                    uh_r.evaluate(&r_hex, Op::Curl)
                                        .unwrap()
                                        .to_host_cell_major(0)
                                        .unwrap()
                                },
                            );
                            let hc_l = hook::with(
                                FunctionStrategyFamily::FunctionEvalComplex,
                                StrategyOverride::Fixed(Strategy::Loops),
                                || {
                                    uh_c.evaluate(&r_hex, Op::Curl)
                                        .unwrap()
                                        .to_host_cell_major(0)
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
                                                    uh_r.evaluate(&r_hex, Op::Curl)
                                                        .unwrap()
                                                        .to_host_cell_major(0)
                                                        .unwrap(),
                                                    uh_c.evaluate(&r_hex, Op::Curl)
                                                        .unwrap()
                                                        .to_host_cell_major(0)
                                                        .unwrap(),
                                                )
                                            },
                                        )
                                    },
                                )
                            });
                            assert!(ran_h.contains(&(
                                FunctionStrategyFamily::FunctionEval,
                                runs_as(client, Strategy::Direct)
                            )));
                            assert!(ran_h.contains(&(
                                FunctionStrategyFamily::FunctionEvalComplex,
                                runs_as(client, Strategy::Direct)
                            )));
                            assert_slices_match(
                                "eval hex N1curl p=4 direct real vs loops",
                                &hr_d,
                                &hr_l,
                            );
                            assert_slices_match(
                                "eval hex N1curl p=4 direct cx vs loops",
                                &hc_d,
                                &hc_l,
                            );
                        },
                    )
                },
            );
        }

        // Multi-chunk stress test: force differing chunk boundaries across E-vector, J, det J and
        // output on a flipped curved 3D surface (RT Value, complex).
        let mut surf = build_mesh_with_entities::<F, D2, D3>(
            mixed_surface(4, 2).with_flipped_cells(13, 0.5),
            client,
        );
        surf.orient(OrientationRule::AwayFrom([0.5, 0.5, -2.0]))
            .unwrap();
        let srule = QuadRule::for_grid(&surf, 2).unwrap();
        let sp_rt = FunctionSpace::new(
            &surf,
            ef(Family::RaviartThomas, 2, Variant::Legendre, None),
            Continuity::Continuous,
            &[],
        )
        .unwrap();
        let uc = GridFunction::<_, Complex<F>>::from_coefficients(
            &sp_rt,
            DeviceBuffer::from_host(client, &det_vec(sp_rt.index_map().num_local() * 2, 71))
                .unwrap(),
        )
        .unwrap();
        let single = with_quad_tile(4, || uc.evaluate(&srule, Op::Value).unwrap());
        let mut props = client.properties().clone();
        // Fits one `VECTOR_PAD` (16-cell) chunk of the largest per-cell buffer (geom E-vector:
        // 9 nodes × 3 coords = 27; quad RT2 complex E-vector: 12 × 2 = 24; out: 4 pts × 6 = 24)
        // while forcing >= 2 chunks on both blocks with differing chunk boundaries across buffers.
        let max_nq = surf
            .cell_blocks()
            .iter()
            .map(|cb| srule.get(cb.cell).unwrap().len())
            .max()
            .unwrap();
        let min_elems = (VECTOR_PAD * 27)
            .max(4 * max_nq * 6)
            .next_multiple_of(VECTOR_PAD);
        props.memory.max_page_size = (min_elems * size_of::<F>()) as u64;
        let multi = with_quad_tile(4, || {
            with_properties(props, || uc.evaluate(&srule, Op::Value).unwrap())
        });
        assert!(
            multi.block(0).len() >= 2 && multi.block(1).len() >= 2,
            "expected multi-chunk blocks, got ({}, {})",
            multi.block(0).len(),
            multi.block(1).len()
        );
        for b in 0..surf.cell_blocks().len() {
            assert_slices_match(
                &format!("multi-chunk surface RT b={b}"),
                &multi.to_host_cell_major(b).unwrap(),
                &single.to_host_cell_major(b).unwrap(),
            );
        }
    }

    #[test]
    fn foreign_rule_is_rejected_before_value_dispatch_even_on_empty_blocks() {
        let client = cubecl_reference_client();
        let other = tetraloma_device::testing::foreign_client();
        // The dummy server accepts uploads but advertises no arithmetic types.
        let rule = with_properties(client.properties().clone(), || {
            QuadRule::<f32, D2>::gauss(&other, &[Cell2::Triangle], 1).unwrap()
        });
        for n in [0, 1] {
            let mesh = square_box(Cell2::Triangle, 1, 1)
                .first_cells(n)
                .build::<f32, D2, D2>(&client)
                .unwrap();
            let space = FunctionSpace::geometry(&mesh).unwrap();
            let u = GridFunction::<_, f32>::zeros(&space).unwrap();
            let (result, plans) = record_plans(|| u.evaluate(&rule, Op::Value));
            assert!(matches!(result, Err(GridError::SpaceMismatch(_))));
            assert!(plans.is_empty());
            assert!(matches!(
                crate::FunctionFields::uninit(&mesh, &rule, 1),
                Err(GridError::SpaceMismatch(_))
            ));
            let local_rule = QuadRule::for_grid(&mesh, 1).unwrap();
            #[cfg(feature = "bench")]
            {
                use crate::bench::EvalBench;
                assert!(matches!(
                    EvalBench::new(&space, u.coefficients(), 1, &rule, Op::Value),
                    Err(GridError::SpaceMismatch(_))
                ));
                let foreign = DeviceBuffer::uninit(&other, 0).unwrap();
                assert!(matches!(
                    EvalBench::new(&space, &foreign, 1, &local_rule, Op::Value),
                    Err(GridError::Server(
                        tetraloma_device::ServerError::ForeignHandle { .. }
                    ))
                ));
            }
            let values = u.evaluate(&local_rule, Op::Value).unwrap();
            assert!(matches!(
                space.integrate_basis(&rule, &values, Op::Value),
                Err(GridError::SpaceMismatch(_))
            ));
        }
    }

    #[test]
    fn evaluate_validation_invalid_ops_empty_blocks_zero_points_and_multichunk() {
        let client = test_client();
        check_validation_edge_cases_and_multichunk::<f32>(&client);
        if supports::<f64>(&client) {
            check_validation_edge_cases_and_multichunk::<f64>(&client);
        }
    }

    fn run_eval_at_size_with_strategy<R>(
        kind: KernelKind,
        strategy: Strategy,
        n: usize,
        expect_launch: bool,
        f: impl FnOnce() -> R,
    ) -> R {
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
        let matching: Vec<_> = plans.iter().filter(|(k, _)| *k == kind).collect();
        let fam_ran: Vec<_> = ran.into_iter().filter(|(fam, _)| *fam == family).collect();
        if expect_launch {
            assert!(!matching.is_empty(), "expected {kind:?} launch at N={n}");
            for (_, plan) in matching {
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
        res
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
        e_chunks: &[QuadChunk<F>],
        tab: &DeviceBuffer<F>,
        mat_chunks: Option<&[QuadChunk<F>]>,
        detj_chunks: Option<&[QuadChunk<F>]>,
        flags: Option<&DeviceBuffer<u32>>,
        sizes: &[usize],
        strategy: Strategy,
        label: &str,
    ) {
        let kind = if layout.parts == 1 {
            KernelKind::FunctionEval
        } else {
            KernelKind::FunctionEvalComplex
        };
        let comps = block_size * layout.mode.op_val_size(layout.gdim) * layout.parts;
        let per_cell = num_points * comps;
        let mut ref_host: Option<Vec<F>> = None;
        for &n in sizes {
            let mut out_chunks = {
                let per_chunk = chunk_cells::<F>(client, per_cell, layout.tile).unwrap();
                alloc_chunks::<F>(client, num_cells, per_cell, layout.tile, per_chunk).unwrap()
            };
            run_eval_at_size_with_strategy(kind, strategy, n, num_cells > 0, || {
                eval_block(
                    client,
                    cell,
                    degree,
                    dim,
                    layout,
                    block_size,
                    num_cells,
                    num_points,
                    e_chunks,
                    tab,
                    mat_chunks,
                    detj_chunks,
                    flags,
                    &mut out_chunks,
                )
                .unwrap();
            });
            let mut got = Vec::new();
            for ch in &out_chunks {
                got.extend(ch.data.to_host().unwrap());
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

        // 1) Section 16 small lengths: 0, 1, 15, 16, 17 across real & complex, Value/Grad/Curl/Div,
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
            let n2 = sp2.index_map().num_local();
            let u2r = GridFunction::<_, F>::from_coefficients(
                &sp2,
                DeviceBuffer::from_host(client, &det_vec(n2 * 2, 100 + len as u64)).unwrap(),
            )
            .unwrap();
            let u2c = GridFunction::<_, Complex<F>>::from_coefficients(
                &sp2,
                DeviceBuffer::from_host(client, &det_vec(n2 * 4, 200 + len as u64)).unwrap(),
            )
            .unwrap();
            for op in [Op::Value, Op::Grad] {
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
                                u2r.evaluate(&r2, op)
                                    .unwrap()
                                    .to_host_cell_major(0)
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
                                u2c.evaluate(&r2, op)
                                    .unwrap()
                                    .to_host_cell_major(0)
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
                // Also verify tile width 1 matches tile width 16 at len = 17, and non-`Loops`
                // strategies agree with `Loops`.
                if len == 17 {
                    let t1 = with_quad_tile(1, || {
                        run_eval_at_size_with_strategy(
                            KernelKind::FunctionEval,
                            strategy,
                            1,
                            true,
                            || {
                                u2r.evaluate(&r2, op)
                                    .unwrap()
                                    .to_host_cell_major(0)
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
                                    u2r.evaluate(&r2, op)
                                        .unwrap()
                                        .to_host_cell_major(0)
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
                                    u2c.evaluate(&r2, op)
                                        .unwrap()
                                        .to_host_cell_major(0)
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
            // Cover remaining EvalMode comptime arms (CovariantValue, CovariantCurl2d,
            // L2PiolaValue, unsigned codim-0 ContravariantValue/ContravariantDiv, and DG0 dim = 1)
            // at len = 17.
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
                        "2D DG0 Value",
                    ),
                    (
                        ef(Family::N1curl, 2, Variant::Legendre, None),
                        Continuity::Continuous,
                        Op::Value,
                        "2D N1curl Value",
                    ),
                    (
                        ef(Family::N1curl, 2, Variant::Legendre, None),
                        Continuity::Continuous,
                        Op::Curl,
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
                        "2D L2Piola Value",
                    ),
                    (
                        ef(Family::RaviartThomas, 2, Variant::Legendre, None),
                        Continuity::Continuous,
                        Op::Value,
                        "2D RT Value",
                    ),
                    (
                        ef(Family::RaviartThomas, 2, Variant::Legendre, None),
                        Continuity::Continuous,
                        Op::Div,
                        "2D RT Div",
                    ),
                ];
                for (idx, (fam, cont, op, tag)) in extra_cases.into_iter().enumerate() {
                    let sp = FunctionSpace::new(&m2, fam, cont, &[]).unwrap();
                    let nd = sp.index_map().num_local();
                    let ur = GridFunction::<_, F>::from_coefficients(
                        &sp,
                        DeviceBuffer::from_host(client, &det_vec(nd, 400 + idx as u64)).unwrap(),
                    )
                    .unwrap();
                    let uc = GridFunction::<_, Complex<F>>::from_coefficients(
                        &sp,
                        DeviceBuffer::from_host(client, &det_vec(nd * 2, 500 + idx as u64))
                            .unwrap(),
                    )
                    .unwrap();
                    let mut rr: Option<Vec<F>> = None;
                    let mut rc: Option<Vec<F>> = None;
                    for &n in &sizes {
                        let hr = with_quad_tile(tile, || {
                            run_eval_at_size_with_strategy(
                                KernelKind::FunctionEval,
                                strategy,
                                n,
                                true,
                                || ur.evaluate(&r2, op).unwrap().to_host_cell_major(0).unwrap(),
                            )
                        });
                        let hc = with_quad_tile(tile, || {
                            run_eval_at_size_with_strategy(
                                KernelKind::FunctionEvalComplex,
                                strategy,
                                n,
                                true,
                                || uc.evaluate(&r2, op).unwrap().to_host_cell_major(0).unwrap(),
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
                                || ur.evaluate(&r2, op).unwrap().to_host_cell_major(0).unwrap(),
                            )
                        });
                        let lc = with_quad_tile(tile, || {
                            run_eval_at_size_with_strategy(
                                KernelKind::FunctionEvalComplex,
                                Strategy::Loops,
                                1,
                                true,
                                || uc.evaluate(&r2, op).unwrap().to_host_cell_major(0).unwrap(),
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

        // Tet N1curl p = 2 Curl and flipped 3D surface RT p = 2 Value/Div at len = 17.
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
            let u3c = GridFunction::<_, Complex<F>>::from_coefficients(
                &sp3,
                DeviceBuffer::from_host(client, &det_vec(sp3.index_map().num_local() * 2, 301))
                    .unwrap(),
            )
            .unwrap();
            let mut ref_c: Option<Vec<F>> = None;
            for &n in &sizes {
                let hc = with_quad_tile(tile, || {
                    run_eval_at_size_with_strategy(
                        KernelKind::FunctionEvalComplex,
                        strategy,
                        n,
                        true,
                        || {
                            u3c.evaluate(&r3, Op::Curl)
                                .unwrap()
                                .to_host_cell_major(0)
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
                            u3c.evaluate(&r3, Op::Curl)
                                .unwrap()
                                .to_host_cell_major(0)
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
            let usr = GridFunction::<_, F>::from_coefficients(
                &sps,
                DeviceBuffer::from_host(client, &det_vec(sps.index_map().num_local(), 311))
                    .unwrap(),
            )
            .unwrap();
            for op in [Op::Value, Op::Div] {
                let mut ref_r: Option<Vec<F>> = None;
                for &n in &sizes {
                    let hr = with_quad_tile(tile, || {
                        run_eval_at_size_with_strategy(
                            KernelKind::FunctionEval,
                            strategy,
                            n,
                            true,
                            || {
                                usr.evaluate(&rs, op)
                                    .unwrap()
                                    .to_host_cell_major(0)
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
                                usr.evaluate(&rs, op)
                                    .unwrap()
                                    .to_host_cell_major(0)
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
            let rule = QuadRule::<F, D2>::gauss(client, &[Cell2::Triangle], 1).unwrap();
            let ps = rule.get(Cell2::Triangle).unwrap();
            assert_eq!(ps.len(), 1);
            let el1 = ef(
                Family::Lagrange,
                1,
                Variant::Nodal(NodeFamily::Equispaced),
                None,
            )
            .element(CellType::Triangle)
            .unwrap();
            let tab1 = ps.tabulate_element(&el1, 0).unwrap();
            let el2 = ef(Family::Lagrange, 2, Variant::Nodal(NodeFamily::Gll), None)
                .element(CellType::Triangle)
                .unwrap();
            let tab2 = ps.tabulate_element(&el2, 1).unwrap();
            let pinv_chunks = make_synth_chunks(count, 4, tile, 0x201);
            for parts in [1usize, 2] {
                let e1 = make_synth_chunks(count, el1.dim() * parts, VECTOR_PAD, 0x100 + parts);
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
                    1,
                    &e1,
                    &tab1,
                    None,
                    None,
                    None,
                    &sizes,
                    strategy,
                    &format!("p1 Value 1e6+3 parts={parts}"),
                );
                let e2 = make_synth_chunks(count, el2.dim() * parts, VECTOR_PAD, 0x200 + parts);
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
                    1,
                    &e2,
                    &tab2,
                    Some(&pinv_chunks),
                    None,
                    None,
                    &sizes,
                    strategy,
                    &format!("p2 Grad 1e6+3 parts={parts}"),
                );
            }
        }

        // 3) Section 16 p = 3 length: 16k + 3 cells (`Tetrahedron` N1curl p = 3, Op::Curl) with
        //    lowered `max_page_size` so E-vector spans >= 3 chunks, real & complex.
        {
            let count = 16 * 1024 + 3;
            let rule = QuadRule::<F, D3>::gauss(client, &[Cell3::Tetrahedron], 1).unwrap();
            let ps = rule.get(Cell3::Tetrahedron).unwrap();
            assert_eq!(ps.len(), 1);
            let el3 = ef(Family::N1curl, 3, Variant::Legendre, None)
                .element(CellType::Tetrahedron)
                .unwrap();
            let tab3 = ps.tabulate_element(&el3, 1).unwrap();
            for parts in [1usize, 2] {
                let mut props = client.properties().clone();
                props.memory.max_page_size = (5120 * el3.dim() * parts * size_of::<F>()) as u64;
                with_properties(props, || {
                    let e3 = make_synth_chunks(count, el3.dim() * parts, VECTOR_PAD, 0x300 + parts);
                    assert!(
                        e3.len() >= 3,
                        "expected >= 3 E-vector chunks, got {}",
                        e3.len()
                    );
                    let jac3 = make_synth_chunks(count, 9, tile, 0x310);
                    // Non-zero det J values in [0.5, 1.5].
                    let per_chunk = chunk_cells::<F>(client, 1, tile).unwrap();
                    let mut det3 = alloc_chunks::<F>(client, count, 1, tile, per_chunk).unwrap();
                    for ch in &mut det3 {
                        let host: Vec<F> = (0..ch.data.len())
                            .map(|i| F::narrow(0.5 + ((i % 97) as f64) / 97.0))
                            .collect();
                        ch.data = DeviceBuffer::from_host(client, &host).unwrap();
                    }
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
                        1,
                        &e3,
                        &tab3,
                        Some(&jac3),
                        Some(&det3),
                        None,
                        &sizes,
                        strategy,
                        &format!("p3 Curl 16k+3 parts={parts}"),
                    );
                });
            }
        }
    }

    /// Section 8 & 16 vector-size invariance for `FunctionEval` (`PARTS = 1`) and
    /// `FunctionEvalComplex` (`PARTS = 2`) under `loops` at lengths `0, 1, 15, 16, 17`,
    /// `10^6 + 3` (`p = 1–2`) and `16k + 3` (`p = 3`, multi-chunk).
    #[test]
    fn function_eval_loops_vector_size_invariance() {
        let client = test_client();
        run_strategy_vector_size_invariance::<f32>(&client, Strategy::Loops);
        if supports::<f64>(&client) {
            run_strategy_vector_size_invariance::<f64>(&client, Strategy::Loops);
        }
    }

    /// Section 8 & 16 vector-size invariance for `FunctionEval` (`PARTS = 1`) and
    /// `FunctionEvalComplex` (`PARTS = 2`) under `direct` (`p <= 4`) at lengths `0, 1, 15, 16, 17`,
    /// `10^6 + 3` (`p = 1–2`) and `16k + 3` (`p = 3`, multi-chunk).
    #[test]
    fn function_eval_direct_vector_size_invariance() {
        let client = test_client();
        run_strategy_vector_size_invariance::<f32>(&client, Strategy::Direct);
        if supports::<f64>(&client) {
            run_strategy_vector_size_invariance::<f64>(&client, Strategy::Direct);
        }
    }

    /// Section 8 & 16 vector-size invariance for `FunctionEval` (`PARTS = 1`) and
    /// `FunctionEvalComplex` (`PARTS = 2`) under `shared` at lengths `0, 1, 15, 16, 17`,
    /// `10^6 + 3` (`p = 1–2`) and `16k + 3` (`p = 3`, multi-chunk).
    #[test]
    fn function_eval_shared_vector_size_invariance() {
        let client = test_client();
        run_strategy_vector_size_invariance::<f32>(&client, Strategy::Shared);
        if supports::<f64>(&client) {
            run_strategy_vector_size_invariance::<f64>(&client, Strategy::Shared);
        }
    }

    /// Section 8 & 16 vector-size invariance for `FunctionEval` (`PARTS = 1`) and
    /// `FunctionEvalComplex` (`PARTS = 2`) under `cooperative` at lengths `0, 1, 15, 16, 17`,
    /// `10^6 + 3` (`p = 1–2`) and `16k + 3` (`p = 3`, multi-chunk).
    #[test]
    fn function_eval_cooperative_vector_size_invariance() {
        let client = test_client();
        run_strategy_vector_size_invariance::<f32>(&client, Strategy::Cooperative);
        if supports::<f64>(&client) {
            run_strategy_vector_size_invariance::<f64>(&client, Strategy::Cooperative);
        }
    }

    /// Forward `cooperative` invariance across `units_per_group ∈ {1, 2, 4, 8}` (capped by the
    /// device's cube unit limit for C21 safety), multi-slot cubes with inactive trailing slots,
    /// and multi-round `group_sum` (`g.round == 1 < comps == 3`), real and complex.
    #[test]
    fn function_eval_cooperative_units_per_group_invariance() {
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
            // Curved 3D tetrahedra (17 cells): Lagrange p = 2 has dim = 10 (L = 8 leaves),
            // N1curl p = 2 has dim = 20 (L = 16 leaves, exercising dense transforms too).
            let tet = build_mesh_with_entities::<F, D3, D3>(
                cube_box(Cell3::Tetrahedron, 2, 2)
                    .perturbed(0.03)
                    .first_cells(17),
                client,
            );
            let rule = QuadRule::for_grid(&tet, 2).unwrap();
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
            let u_lag_r = GridFunction::<_, F>::from_coefficients(
                &sp_lag,
                DeviceBuffer::from_host(client, &det_vec(sp_lag.index_map().num_local() * 2, 601))
                    .unwrap(),
            )
            .unwrap();
            let u_lag_c = GridFunction::<_, Complex<F>>::from_coefficients(
                &sp_lag,
                DeviceBuffer::from_host(client, &det_vec(sp_lag.index_map().num_local() * 4, 602))
                    .unwrap(),
            )
            .unwrap();
            let u_n1_c = GridFunction::<_, Complex<F>>::from_coefficients(
                &sp_n1,
                DeviceBuffer::from_host(client, &det_vec(sp_n1.index_map().num_local() * 2, 603))
                    .unwrap(),
            )
            .unwrap();

            let run_cfg = |cube: u32,
                           limit_shared: Option<(usize, usize)>,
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
                if let Some((lim, max_vec)) = limit_shared {
                    props.hardware.max_vector_size = max_vec.min(orig.hardware.max_vector_size);
                    props.hardware.max_shared_memory_size =
                        lim.min(orig.hardware.max_shared_memory_size);
                }
                let ((out, plans), ran) = with_properties(props, || {
                    with_vector_size(vec_ov, || {
                        hook::recording(|| {
                            hook::with(fam, StrategyOverride::Fixed(Strategy::Cooperative), || {
                                record_plans(f)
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
                    if let Some((lim, _)) = limit_shared {
                        let per_comp =
                            (p.cube_dim.num_elems() as usize) * p.vector_size * size_of::<F>();
                        let round = (lim / per_comp).min(3);
                        assert!(
                            round < 3,
                            "expected multi-round group_sum (round < 3), got round={round} for {p:?}"
                        );
                    }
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
                        u_lag_r
                            .evaluate(&rule, Op::Value)
                            .unwrap()
                            .to_host_cell_major(0)
                            .unwrap()
                    }),
                ),
                (
                    "tet lag2 Grad real",
                    KernelKind::FunctionEval,
                    Box::new(|| {
                        u_lag_r
                            .evaluate(&rule, Op::Grad)
                            .unwrap()
                            .to_host_cell_major(0)
                            .unwrap()
                    }),
                ),
                (
                    "tet lag2 Grad cx",
                    KernelKind::FunctionEvalComplex,
                    Box::new(|| {
                        u_lag_c
                            .evaluate(&rule, Op::Grad)
                            .unwrap()
                            .to_host_cell_major(0)
                            .unwrap()
                    }),
                ),
                (
                    "tet n1curl2 Curl cx",
                    KernelKind::FunctionEvalComplex,
                    Box::new(|| {
                        u_n1_c
                            .evaluate(&rule, Op::Curl)
                            .unwrap()
                            .to_host_cell_major(0)
                            .unwrap()
                    }),
                ),
            ];
            let unit_list: Vec<u32> = [1u32, 2, 4, 8].into_iter().filter(|&u| u <= own).collect();
            for (tag, kind, eval_fn) in &cases {
                let fam = if *kind == KernelKind::FunctionEval {
                    FunctionStrategyFamily::FunctionEval
                } else {
                    FunctionStrategyFamily::FunctionEvalComplex
                };
                let loops = hook::with(fam, StrategyOverride::Fixed(Strategy::Loops), eval_fn);
                let one = run_cfg(1, None, VectorSizeOverride::Scalar, 1, None, *kind, eval_fn);
                assert_slices_close(&format!("{tag} coop u=1 vs Loops"), &one, &loops);
                for &u in &unit_list {
                    for vec_ov in [VectorSizeOverride::Scalar, VectorSizeOverride::Widest] {
                        let got = run_cfg(u, None, vec_ov, u, None, *kind, eval_fn);
                        assert_slices_match(&format!("{tag} u={u} {vec_ov:?}"), &got, &one);
                    }
                }
            }

            // Multi-round `group_sum` (`g.round == 1 < comps == 3`) on 3D `Op::Grad` when shared
            // memory fits exactly one component per cube unit at the forced vector size `chosen_n`.
            assert!(
                own >= 2,
                "expected at least 2 cube units for multi-round group_sum check (own={own})"
            );
            {
                let cube = own.min(8);
                let chosen_n = (*vector_sizes(client, size_of::<F>()).last().unwrap())
                    .min(orig.hardware.max_vector_size);
                let one_comp = (cube as usize) * chosen_n * size_of::<F>();
                assert!(
                    one_comp <= orig.hardware.max_shared_memory_size,
                    "one_comp={one_comp} exceeds max_shared_memory_size={}",
                    orig.hardware.max_shared_memory_size
                );
                let grad_fn = || {
                    with_quad_tile(16, || {
                        u_lag_r
                            .evaluate(&rule, Op::Grad)
                            .unwrap()
                            .to_host_cell_major(0)
                            .unwrap()
                    })
                };
                let ref1 = run_cfg(
                    1,
                    None,
                    VectorSizeOverride::Scalar,
                    1,
                    None,
                    KernelKind::FunctionEval,
                    &grad_fn,
                );
                let multi_round = run_cfg(
                    cube,
                    Some((one_comp, chosen_n)),
                    VectorSizeOverride::Fixed(chosen_n),
                    cube,
                    None,
                    KernelKind::FunctionEval,
                    &grad_fn,
                );
                assert_slices_match("eval multi-round group_sum", &multi_round, &ref1);
            }

            // Multi-slot cube (`g.slots >= 2`) with trailing inactive slots (`5` cells at `tile = 1`
            // and `Scalar` gives kernel `num_vectors = 5`, while `cube_dim = own.min(8) >= 4` and
            // P1 interval `dim = 2` gives `leaves = 2`, `slots ∈ {2, 4}`, `5 % slots == 1 != 0`).
            assert!(
                own >= 4,
                "expected at least 4 cube units for multi-slot check (own={own})"
            );
            {
                let int5 = build_mesh_with_entities::<F, D1, D1>(interval_box(5, 1), client);
                let r1 = QuadRule::for_grid(&int5, 2).unwrap();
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
                let u1 = GridFunction::<_, F>::from_coefficients(
                    &sp1,
                    DeviceBuffer::from_host(client, &det_vec(sp1.index_map().num_local(), 611))
                        .unwrap(),
                )
                .unwrap();
                let eval1 = || {
                    with_quad_tile(1, || {
                        let fields = u1.evaluate(&r1, Op::Grad).unwrap();
                        assert_eq!(fields.tile(), 1, "expected tile = 1 for multi-slot check");
                        fields.to_host_cell_major(0).unwrap()
                    })
                };
                let ref1 = run_cfg(
                    1,
                    None,
                    VectorSizeOverride::Scalar,
                    1,
                    None,
                    KernelKind::FunctionEval,
                    &eval1,
                );
                let multi_slot = run_cfg(
                    own.min(8),
                    None,
                    VectorSizeOverride::Scalar,
                    2,
                    Some(5),
                    KernelKind::FunctionEval,
                    &eval1,
                );
                assert_slices_match("eval multi-slot trailing inactive", &multi_slot, &ref1);
            }
        }
        let client = cubecl_reference_client();
        run::<f32>(&client);
        if supports::<f64>(&client) {
            run::<f64>(&client);
        }
    }

    #[test]
    fn validate_values_chunks_rejects_usize_max_without_panic() {
        let client = test_client();
        let tile = 4usize;
        // Non-final chunk with `num_cells = usize::MAX` must return `LengthMismatch` rather than
        // panicking in `next_multiple_of`.
        let bad_non_final = vec![
            QuadChunk {
                first_cell: 0,
                num_cells: usize::MAX,
                data: DeviceBuffer::<f32>::zeros(&client, tile).unwrap(),
            },
            QuadChunk {
                first_cell: tile,
                num_cells: 1,
                data: DeviceBuffer::<f32>::zeros(&client, tile).unwrap(),
            },
        ];
        assert!(matches!(
            super::validate_values_chunks(&bad_non_final, tile + 1, 1, tile),
            Err(GridError::LengthMismatch {
                expected: 5,
                found: usize::MAX
            })
        ));
        assert!(matches!(
            super::validate_eval_chunks(&bad_non_final, tile + 1, 1, tile, tile, "bad"),
            Err(GridError::SpaceMismatch("bad"))
        ));

        // Final chunk with `num_cells = usize::MAX` must return `LengthMismatch` (section 29),
        // not `TooLarge`.
        let bad_final = vec![QuadChunk {
            first_cell: 0,
            num_cells: usize::MAX,
            data: DeviceBuffer::<f32>::zeros(&client, tile).unwrap(),
        }];
        assert!(matches!(
            super::validate_values_chunks(&bad_final, 3, 1, tile),
            Err(GridError::LengthMismatch {
                expected: 3,
                found: usize::MAX
            })
        ));
    }

    #[test]
    fn eval_block_failed_conversion_and_invalid_args_record_no_strategy() {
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
            let e_chunks = vec![QuadChunk {
                first_cell: 0,
                num_cells,
                data: DeviceBuffer::<f32>::zeros(&native, VECTOR_PAD * dim * parts).unwrap(),
            }];
            let tab = DeviceBuffer::<f32>::zeros(&native, num_points * dim).unwrap();
            let mut out_chunks = vec![QuadChunk {
                first_cell: 0,
                num_cells,
                data: DeviceBuffer::<f32>::zeros(&native, tile * num_points * parts).unwrap(),
            }];

            // Whatever strategy is forced, a native client runs and records `Loops`.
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
                                eval_block(
                                    &native,
                                    CellType::Triangle,
                                    1,
                                    dim,
                                    layout,
                                    1,
                                    num_cells,
                                    num_points,
                                    &e_chunks,
                                    &tab,
                                    None,
                                    None,
                                    None,
                                    &mut out_chunks,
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
            let cubecl_e = vec![QuadChunk {
                first_cell: 0,
                num_cells,
                data: DeviceBuffer::<f32>::zeros(&cubecl, VECTOR_PAD * dim * parts).unwrap(),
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
                                eval_block(
                                    &cubecl,
                                    CellType::Triangle,
                                    1,
                                    dim,
                                    layout,
                                    1,
                                    num_cells,
                                    num_points,
                                    &cubecl_e,
                                    &cubecl_tab,
                                    None,
                                    None,
                                    None,
                                    &mut out_chunks,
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
            let bad_tile = EvalLayout { tile: 3, ..layout };
            let short_tab = DeviceBuffer::<f32>::zeros(&native, 1).unwrap();
            for (label, call_res, call_counts, call_ran) in [
                {
                    let ((res, counts), ran) = hook::recording(|| {
                        record_backend_launches(|| {
                            eval_block(
                                &native,
                                CellType::Triangle,
                                1,
                                dim,
                                bad_tile,
                                1,
                                num_cells,
                                num_points,
                                &e_chunks,
                                &tab,
                                None,
                                None,
                                None,
                                &mut out_chunks,
                            )
                        })
                    });
                    ("bad_tile", res, counts, ran)
                },
                {
                    let ((res, counts), ran) = hook::recording(|| {
                        record_backend_launches(|| {
                            eval_block(
                                &native,
                                CellType::Triangle,
                                1,
                                dim,
                                layout,
                                1,
                                num_cells,
                                num_points,
                                &e_chunks,
                                &short_tab,
                                None,
                                None,
                                None,
                                &mut out_chunks,
                            )
                        })
                    });
                    ("short_tab", res, counts, ran)
                },
                {
                    let ((res, counts), ran) = hook::recording(|| {
                        record_backend_launches(|| {
                            eval_block(
                                &native,
                                CellType::Triangle,
                                1,
                                dim,
                                layout,
                                0,
                                num_cells,
                                num_points,
                                &e_chunks,
                                &tab,
                                None,
                                None,
                                None,
                                &mut out_chunks,
                            )
                        })
                    });
                    ("zero_block_size", res, counts, ran)
                },
            ] {
                assert!(call_res.is_err(), "{label} parts={parts}: {call_res:?}");
                assert!(call_ran.is_empty(), "{label} parts={parts}: {call_ran:?}");
                assert_eq!((call_counts.native, call_counts.cubecl), (0, 0));
            }
        }
    }

    #[test]
    fn mixed_and_foreign_point_set_clients_are_rejected_across_entry_points() {
        use crate::FunctionFields;
        use tetraloma_device::testing::{foreign_client, record_backend_launches};
        use tetraloma_testing::cubecl_reference_client;

        let cubecl = cubecl_reference_client();
        let foreign = foreign_client();
        let native = Client::cpu().unwrap();

        let mesh: Mesh<f32, D2, D2> = square_box(Cell2::Triangle, 1, 1).build(&cubecl).unwrap();
        let space = FunctionSpace::geometry(&mesh).unwrap();
        let gf = GridFunction::<_, f32>::zeros(&space).unwrap();
        let good_rule = QuadRule::for_grid(&mesh, 2).unwrap();
        let fields = FunctionFields::<f32>::uninit(&mesh, &good_rule, space.block_size()).unwrap();

        let native_mesh: Mesh<f32, D2, D2> =
            square_box(Cell2::Triangle, 1, 1).build(&native).unwrap();
        let native_rule = QuadRule::for_grid(&native_mesh, 2).unwrap();
        let foreign_rule = with_properties(cubecl.properties().clone(), || {
            QuadRule::<f32, D2>::gauss(&foreign, &[Cell2::Triangle], 2).unwrap()
        });

        // FunctionFields::uninit rejects mixed-backend (both directions) and foreign CubeCL rules.
        assert!(matches!(
            FunctionFields::<f32>::uninit(&mesh, &native_rule, 1),
            Err(GridError::BackendMismatch)
        ));
        assert!(matches!(
            FunctionFields::<f32>::uninit(&native_mesh, &good_rule, 1),
            Err(GridError::BackendMismatch)
        ));
        assert!(matches!(
            FunctionFields::<f32>::uninit(&mesh, &foreign_rule, 1),
            Err(GridError::SpaceMismatch(_))
        ));

        // GridFunction::evaluate rejects mixed-backend and foreign CubeCL rules with zero launches.
        let ((res_mix, counts_mix), ran_mix) =
            hook::recording(|| record_backend_launches(|| gf.evaluate(&native_rule, Op::Value)));
        assert!(matches!(res_mix, Err(GridError::BackendMismatch)));
        assert!(ran_mix.is_empty());
        assert_eq!((counts_mix.native, counts_mix.cubecl), (0, 0));

        let ((res_for, counts_for), ran_for) =
            hook::recording(|| record_backend_launches(|| gf.evaluate(&foreign_rule, Op::Value)));
        assert!(matches!(res_for, Err(GridError::SpaceMismatch(_))));
        assert!(ran_for.is_empty());
        assert_eq!((counts_for.native, counts_for.cubecl), (0, 0));

        // FunctionSpace::integrate_basis rejects mixed-backend and foreign CubeCL rules with zero launches.
        let ((res_imix, counts_imix), ran_imix) = hook::recording(|| {
            record_backend_launches(|| space.integrate_basis(&native_rule, &fields, Op::Value))
        });
        assert!(matches!(res_imix, Err(GridError::BackendMismatch)));
        assert!(ran_imix.is_empty());
        assert_eq!((counts_imix.native, counts_imix.cubecl), (0, 0));

        let ((res_ifor, counts_ifor), ran_ifor) = hook::recording(|| {
            record_backend_launches(|| space.integrate_basis(&foreign_rule, &fields, Op::Value))
        });
        assert!(matches!(res_ifor, Err(GridError::SpaceMismatch(_))));
        assert!(ran_ifor.is_empty());
        assert_eq!((counts_ifor.native, counts_ifor.cubecl), (0, 0));
    }
}
