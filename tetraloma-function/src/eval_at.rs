// Design: section 29, Listing F2; ADR-0087.
//! Per-cell evaluation (`evaluate_at`) via `tetraloma-geometry`'s device basis evaluator
//! (`basis::expansion_loops`) and per-point geometric factors (`cell_points_factors`).

use std::cell::OnceCell;
use tetraloma_device::DeviceError::UnsupportedBackend;

use cubecl::prelude::*;
use tetraloma_device::Client;
use tetraloma_device::{
    DeviceBuffer, FieldScalar, KernelKind, LaunchPlan, Real, VECTOR_PAD, debug_assert_bindings,
};
use tetraloma_dims::{CellType, Dim};
use tetraloma_element::Element;
use tetraloma_geometry::basis::{expansion_loops, loops_capacity, normalisation};
use tetraloma_geometry::{
    CellPoints, DeviceGrid, QuadChunk, cell_points_factors, chunk_cells, chunk_pairs_raw,
    gather_cell_a_to_points, policy::Strategy,
};
use tetraloma_topology::{GridError, Result};

use crate::dof_transform::{
    TransformDirection, apply_block_dof_transform_with_perm, validate_perm_info,
};
use crate::eval::{
    EvalLayout, EvalMode, apply_j_div_det_store, apply_kt_store, effective_map_type, load_mat,
    validate_eval_chunks,
};
use crate::kernels::gather_block_to_evector;
use crate::native;
use crate::policy::{FunctionStrategyFamily, record_launch};
use crate::util::{check_parts, fit_u32};
use crate::{FunctionFields, Op, Source};

/// Builds (or fetches from `cache`) the per-element device coefficient buffer `C'` scaled by
/// `basis::normalisation(cell, embedded_superdegree)` in `[m][r][k]` order, where
/// `m in 0..poly_dim`, `r in 0..ref_vs`, `k in 0..dim` (section 22 upload list).
fn element_polyset_coeffs_buffer<'a, F: Real>(
    client: &Client,
    el: &Element,
    cache: &'a OnceCell<DeviceBuffer<F>>,
) -> Result<&'a DeviceBuffer<F>> {
    if let Some(buf) = cache.get() {
        return Ok(buf);
    }
    let cell = el.key().cell;
    let dim = el.dim();
    let ref_vs = el.reference_value_size();
    let superdeg = el.embedded_superdegree();
    let poly_dim = tetraloma_refcell::polyset::dim(cell, superdeg);
    let norms = normalisation(cell, superdeg as usize);
    if norms.len() != poly_dim {
        return Err(GridError::LengthMismatch {
            expected: poly_dim,
            found: norms.len(),
        });
    }
    let raw = el.coefficients();
    let expected = dim
        .checked_mul(ref_vs)
        .and_then(|v| v.checked_mul(poly_dim))
        .ok_or(GridError::TooLarge)?;
    if raw.len() != expected {
        return Err(GridError::LengthMismatch {
            expected,
            found: raw.len(),
        });
    }
    fit_u32(expected)?;
    let mut scaled = Vec::with_capacity(expected);
    for (m, &norm) in norms.iter().enumerate() {
        for r in 0..ref_vs {
            for k in 0..dim {
                scaled.push(F::narrow(norm * raw[(k * ref_vs + r) * poly_dim + m]));
            }
        }
    }
    let fresh = DeviceBuffer::from_host(client, &scaled)?;
    Ok(cache.get_or_init(|| fresh))
}

/// Step 2a: contracts cell DOFs `e_chunk` (`[k][w][cell]`) with normalised element coefficients
/// `elem_c` (`[m][r][k]`) into cell polyset expansion coefficients `func_a` (`[w][m][r][cell]`).
///
/// Three buffers: `e_chunk`, `elem_c`, `func_a`. C16-safe (initialises each dot product from
/// `k = 0`) and C27-safe (inactive lanes clamp `v` to `0`, uniform loops, guarded store only).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn element_polyset_coeffs_kernel<F: Float, N: Size>(
    e_chunk: &[Vector<F, N>],
    elem_c: &[F],
    func_a: &mut [Vector<F, N>],
    e_offset: u32,
    e_stride: u32,
    a_stride: u32,
    dim: u32,
    poly_dim: u32,
    width: u32,
    num_vectors: u32,
    items_per_unit: u32,
    #[comptime] ref_vs: usize,
) {
    let e_off = e_offset as usize;
    let e_str = e_stride as usize;
    let a_str = a_stride as usize;
    let dim_u = dim as usize;
    let poly_u = poly_dim as usize;
    let width_u = width as usize;
    let e_k_step = width_u * e_str;
    let first = ABSOLUTE_POS * items_per_unit as usize;
    for it in 0..items_per_unit as usize {
        let v_raw = first + it;
        let active = v_raw < num_vectors as usize;
        let v = select(active, v_raw as u32, 0u32) as usize;
        for w in 0..width_u {
            let e_col = w * e_str + e_off + v;
            let a_w = w * poly_u * ref_vs;
            for m in 0..poly_u {
                #[unroll]
                for r in 0..ref_vs {
                    let c_row = (m * ref_vs + r) * dim_u;
                    let mut acc = e_chunk[e_col] * Vector::<F, N>::broadcast(elem_c[c_row]);
                    for k in 1..dim_u {
                        acc += e_chunk[k * e_k_step + e_col]
                            * Vector::<F, N>::broadcast(elem_c[c_row + k]);
                    }
                    if active {
                        func_a[(a_w + m * ref_vs + r) * a_str + v] = acc;
                    }
                }
            }
        }
    }
}

/// Step 2b: evaluates `expansion_loops` on point-aligned `a_pts` (`[w][m][r][local_point]`) at
/// `points` and applies the push-forward using `cell_points_factors`'s `mat` (`J` or `K`) and
/// signed `det_s`.
///
/// Five buffers: `a_pts`, `points`, `mat`, `det_s`, `out`. C16-safe (runtime `zero_arg`/`one_arg`
/// scalars, lane-0 broadcast coordinate loads, `expansion_loops` with `g = ref_vs`) and C27-safe
/// (clamped inactive lanes, uniform inner loops, guarded stores only).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn eval_at_kernel<F: Float, N: Size>(
    a_pts: &[Vector<F, N>],
    points: &[F],
    mat: &[Vector<F, N>],
    det_s: &[Vector<F, N>],
    out: &mut [Vector<F, N>],
    sub_first: u32,
    sub_last: u32,
    a_stride: u32,
    mat_first_tile: u32,
    det_first_tile: u32,
    out_first_tile: u32,
    poly_dim: u32,
    superdeg: u32,
    block_size: u32,
    num_vectors: u32,
    items_per_unit: u32,
    zero_arg: f32,
    one_arg: f32,
    #[comptime] l: EvalLayout,
    #[comptime] cell: CellType,
    #[comptime] cap: usize,
) {
    let vpt = comptime!(l.tile) / N::value();
    let lanes = N::value();
    let td = comptime!(l.tdim);
    let gd = comptime!(l.gdim);
    let parts = comptime!(l.parts);
    let op_vs = comptime!(l.mode.op_val_size(l.gdim));
    let ref_vs = comptime!(l.ref_vs());
    let mat_len = comptime!(l.tdim * l.gdim);
    let needs_mat = comptime!(l.mode.needs_jac() || l.mode.needs_pinv());
    let needs_det = comptime!(l.mode.needs_detj());

    let a_str = a_stride as usize;
    let poly_u = poly_dim as usize;
    let deg_u = superdeg as usize;
    let bs_u = block_size as usize;
    let out_comps = bs_u * op_vs * parts;
    let w_step = poly_u * ref_vs * a_str;
    let zero = Vector::<F, N>::broadcast(F::cast_from(zero_arg));
    let one = Vector::<F, N>::broadcast(F::cast_from(one_arg));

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
        let det_tile = det_first_tile as usize + local_tile;

        let mut xi = Array::<Vector<F, N>>::new(comptime!(td));
        #[unroll]
        for d in 0..td {
            let p0 = min(sub_first + (v * lanes) as u32, sub_last) as usize;
            let mut coord = Vector::<F, N>::broadcast(points[p0 * td + d]);
            #[unroll]
            for ln in 1..lanes {
                let pi = min(sub_first + (v * lanes + ln) as u32, sub_last) as usize;
                coord.insert(ln, points[pi * td + d]);
            }
            xi[d] = coord;
        }

        let m = if comptime!(needs_mat) {
            load_mat::<F, N>(mat, mat_tile, 1usize, 0usize, vpt, lane, mat_len)
        } else {
            Array::<Vector<F, N>>::new(1usize)
        };
        let det = if comptime!(needs_det) {
            det_s[det_tile * vpt + lane]
        } else {
            one
        };

        let out_base = out_tile * out_comps;
        for bc in 0..bs_u {
            #[unroll]
            for part in 0..parts {
                let w = bc * parts + part;
                let a_at = w * w_step + v;
                let e = expansion_loops::<F, N>(
                    &xi, a_pts, a_at, a_str, one, zero, deg_u, cell, ref_vs, cap,
                );
                match comptime!(l.mode) {
                    EvalMode::IdentityValue => {
                        if active {
                            out[(out_base + bc * parts + part) * vpt + lane] = e[0];
                        }
                    }
                    EvalMode::L2PiolaValue => {
                        if active {
                            out[(out_base + bc * parts + part) * vpt + lane] = e[0] / det;
                        }
                    }
                    EvalMode::IdentityGrad => {
                        let mut g_ref = Array::<Vector<F, N>>::new(comptime!(td));
                        #[unroll]
                        for t in 0..td {
                            g_ref[t] = e[1 + t];
                        }
                        apply_kt_store::<F, N>(
                            &m,
                            &g_ref,
                            out,
                            out_base + bc * gd * parts + part,
                            vpt,
                            lane,
                            active,
                            td,
                            gd,
                            parts,
                        );
                    }
                    EvalMode::CovariantValue => {
                        let mut u_ref = Array::<Vector<F, N>>::new(comptime!(td));
                        #[unroll]
                        for r in 0..td {
                            u_ref[r] = e[r * (td + 1)];
                        }
                        apply_kt_store::<F, N>(
                            &m,
                            &u_ref,
                            out,
                            out_base + bc * gd * parts + part,
                            vpt,
                            lane,
                            active,
                            td,
                            gd,
                            parts,
                        );
                    }
                    EvalMode::CovariantCurl2d => {
                        // rot_ref = ∂_0 û_1 - ∂_1 û_0; td = 2 => stride (td + 1) = 3.
                        let rot_ref = e[4] - e[2];
                        if active {
                            out[(out_base + bc * parts + part) * vpt + lane] = rot_ref / det;
                        }
                    }
                    EvalMode::CovariantCurl3d => {
                        // curl_ref = (∂_1 û_2 - ∂_2 û_1, ∂_2 û_0 - ∂_0 û_2, ∂_0 û_1 - ∂_1 û_0);
                        // td = 3 => stride (td + 1) = 4, ∂_d û_r at e[r * 4 + 1 + d].
                        let mut r_ref = Array::<Vector<F, N>>::new(3usize);
                        r_ref[0] = e[10] - e[7];
                        r_ref[1] = e[3] - e[9];
                        r_ref[2] = e[5] - e[2];
                        apply_j_div_det_store::<F, N>(
                            &m,
                            &r_ref,
                            det,
                            out,
                            out_base + bc * 3usize * parts + part,
                            vpt,
                            lane,
                            active,
                            3usize,
                            3usize,
                            parts,
                        );
                    }
                    EvalMode::ContravariantValue => {
                        let mut u_ref = Array::<Vector<F, N>>::new(comptime!(td));
                        #[unroll]
                        for r in 0..td {
                            u_ref[r] = e[r * (td + 1)];
                        }
                        apply_j_div_det_store::<F, N>(
                            &m,
                            &u_ref,
                            det,
                            out,
                            out_base + bc * gd * parts + part,
                            vpt,
                            lane,
                            active,
                            td,
                            gd,
                            parts,
                        );
                    }
                    EvalMode::ContravariantDiv => {
                        let mut div_ref = e[1];
                        #[unroll]
                        for t in 1..td {
                            div_ref += e[t * (td + 1) + 1 + t];
                        }
                        if active {
                            out[(out_base + bc * parts + part) * vpt + lane] = div_ref / det;
                        }
                    }
                }
            }
        }
    }
}

/// Runs Step 2a (`element_polyset_coeffs`), point-gather (`gather_func_a_to_points`), and Step 2b
/// (`eval_at_kernel`) over one cell block's E-vector chunks and per-cell points.
#[allow(clippy::too_many_arguments)]
fn eval_at_block<F: Real>(
    client: &Client,
    cell: CellType,
    superdeg: u32,
    dim: usize,
    layout: EvalLayout,
    block_size: usize,
    num_cells: usize,
    num_points: usize,
    e_chunks: &[QuadChunk<F>],
    elem_c: &DeviceBuffer<F>,
    cells: &DeviceBuffer<u32>,
    points: &DeviceBuffer<F>,
    mat_chunks: Option<&[QuadChunk<F>]>,
    det_chunks: Option<&[QuadChunk<F>]>,
    out_chunks: &mut [QuadChunk<F>],
) -> Result<()> {
    if num_points == 0 || dim == 0 {
        return Ok(());
    }
    if num_cells == 0 {
        return Err(GridError::SpaceMismatch(
            "CellPoints references an empty cell block",
        ));
    }
    check_parts(layout.parts)?;
    let tile = layout.tile;
    if tile == 0 || !tile.is_power_of_two() || !VECTOR_PAD.is_multiple_of(tile) {
        return Err(GridError::SpaceMismatch("invalid evaluation tile width"));
    }

    let td = layout.tdim;
    let gd = layout.gdim;
    let ref_vs = layout.ref_vs();
    let poly_dim = tetraloma_refcell::polyset::dim(cell, superdeg);
    let width = block_size
        .checked_mul(layout.parts)
        .ok_or(GridError::TooLarge)?;
    let e_per_cell = dim.checked_mul(width).ok_or(GridError::TooLarge)?;
    let a_per_cell = width
        .checked_mul(poly_dim)
        .and_then(|v| v.checked_mul(ref_vs))
        .ok_or(GridError::TooLarge)?;
    let out_comps = block_size
        .checked_mul(layout.mode.op_val_size(gd))
        .and_then(|v| v.checked_mul(layout.parts))
        .ok_or(GridError::TooLarge)?;

    let expected_c = poly_dim
        .checked_mul(ref_vs)
        .and_then(|v| v.checked_mul(dim))
        .ok_or(GridError::TooLarge)?;
    if elem_c.len() != expected_c {
        return Err(GridError::LengthMismatch {
            expected: expected_c,
            found: elem_c.len(),
        });
    }
    if cells.len() != num_points {
        return Err(GridError::LengthMismatch {
            expected: num_points,
            found: cells.len(),
        });
    }
    let expected_pts = num_points.checked_mul(td).ok_or(GridError::TooLarge)?;
    if points.len() != expected_pts {
        return Err(GridError::LengthMismatch {
            expected: expected_pts,
            found: points.len(),
        });
    }
    fit_u32(expected_c)?;
    fit_u32(num_points)?;
    fit_u32(expected_pts)?;

    validate_eval_chunks(
        e_chunks,
        num_cells,
        e_per_cell,
        VECTOR_PAD,
        tile,
        "invalid E-vector chunks for evaluate_at",
    )?;
    validate_eval_chunks(
        out_chunks,
        num_points,
        out_comps,
        tile,
        tile,
        "invalid output chunks for evaluate_at",
    )?;

    let needs_mat = layout.mode.needs_jac() || layout.mode.needs_pinv();
    let needs_det = layout.mode.needs_detj();
    if needs_mat {
        let mc = mat_chunks.ok_or(GridError::SpaceMismatch(
            "missing Jacobian/pseudo-inverse chunks for evaluate_at",
        ))?;
        validate_eval_chunks(
            mc,
            num_points,
            td * gd,
            tile,
            tile,
            "invalid Jacobian/pseudo-inverse chunks for evaluate_at",
        )?;
    }
    if needs_det {
        let dc = det_chunks.ok_or(GridError::SpaceMismatch(
            "missing det_s chunks for evaluate_at",
        ))?;
        validate_eval_chunks(
            dc,
            num_points,
            1,
            tile,
            tile,
            "invalid det_s chunks for evaluate_at",
        )?;
    }

    // `evaluate_at` always runs the runtime-degree `expansion_loops` device evaluator (without
    // consulting the quadrature degree-policy table) and plans both its polyset-coefficient
    // conversion (`element_polyset_coeffs_kernel`) and point-evaluation (`eval_at_kernel`) kernels
    // under `FunctionEval` / `FunctionEvalComplex`. Every dispatch of either kernel is recorded as
    // `(family, Strategy::Loops)` in `record_strategies`.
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
    let dim_u32 = fit_u32(dim)?;
    let poly_u32 = fit_u32(poly_dim)?;
    let width_u32 = fit_u32(width)?;
    let bs_u32 = fit_u32(block_size)?;

    // Step 2a: compute cell-indexed polyset expansion coefficients `func_a` per tile-aligned
    // cell sub-chunk fitting within `max_page_size` (3 buffers: `e_chunk`, `elem_c`, `func_a`).
    let a_cells_per_chunk = chunk_cells::<F>(client, a_per_cell, tile)?;
    let mut func_a_chunks = Vec::with_capacity(e_chunks.len());
    for e_ch in e_chunks {
        if e_ch.num_cells == 0 {
            continue;
        }
        let e_stride_cells = e_ch
            .num_cells
            .checked_next_multiple_of(VECTOR_PAD)
            .ok_or(GridError::TooLarge)?;
        let mut off = 0usize;
        while off < e_ch.num_cells {
            let sub_num = (e_ch.num_cells - off).min(a_cells_per_chunk);
            let sub_padded = sub_num
                .checked_next_multiple_of(tile)
                .ok_or(GridError::TooLarge)?;
            let buf_len = a_per_cell
                .checked_mul(sub_padded)
                .ok_or(GridError::TooLarge)?;
            fit_u32(buf_len)?;
            let func_a_ch = DeviceBuffer::<F>::uninit(client, buf_len)?;
            if client.is_native_cpu() {
                let expand = native::eval_at::Expand {
                    kind: kernel_kind,
                    tile,
                    live: ref_vs + 2,
                    dim,
                    rows: poly_dim * ref_vs,
                    width,
                    stride: e_stride_cells,
                    padded_cells: sub_padded,
                };
                let e = (&e_ch.data, off);
                native::eval_at::coefficients(client, e, elem_c, &func_a_ch, &expand)?;
                record_launch(family, Strategy::Loops);
                func_a_chunks.push((e_ch.first_cell + off, sub_num, sub_padded, func_a_ch));
                off += sub_num;
                continue;
            }
            let plan = LaunchPlan::elementwise(
                client,
                kernel_kind,
                sub_padded,
                size_of::<F>(),
                tile,
                ref_vs + 2,
            )?;
            let n = plan.vector_size;
            let e_offset = fit_u32(off / n)?;
            let e_stride = fit_u32(e_stride_cells / n)?;
            let a_stride = fit_u32(sub_padded / n)?;
            debug_assert_bindings(client, 3);
            // SAFETY: `n` divides `tile`, which divides `off`, `sub_padded`, `VECTOR_PAD`, and
            // `e_stride_cells`. `e_ch.data` holds `dim * width * (e_stride_cells / n)` vectors
            // with `off / n + v < e_stride_cells / n`; `elem_c` holds `poly_dim * ref_vs * dim`
            // scalars; `func_a_ch` holds `width * poly_dim * ref_vs * (sub_padded / n)` vectors
            // with `v < sub_padded / n`. Inactive lanes clamp `v` to `0` and guard only stores.
            unsafe {
                element_polyset_coeffs_kernel::launch_unchecked::<F>(
                    client.as_cubecl().ok_or(UnsupportedBackend("CubeCL"))?,
                    plan.cube_count,
                    plan.cube_dim,
                    n,
                    e_ch.data.as_cubecl()?.vector_arg(n),
                    elem_c.as_cubecl()?.arg(),
                    func_a_ch.as_cubecl()?.vector_arg(n),
                    e_offset,
                    e_stride,
                    a_stride,
                    dim_u32,
                    poly_u32,
                    width_u32,
                    a_stride,
                    plan.items_per_unit,
                    ref_vs,
                );
                tetraloma_device::native_exec::record_cubecl_launch();
            }
            record_launch(family, Strategy::Loops);
            func_a_chunks.push((e_ch.first_cell + off, sub_num, sub_padded, func_a_ch));
            off += sub_num;
        }
    }

    // Intersect output and geometric factor chunks over `0..num_points`.
    let mut slices: [&[QuadChunk<F>]; 3] = [&*out_chunks, &[], &[]];
    let mut n_slices = 1usize;
    let mat_idx = mat_chunks.filter(|_| needs_mat).map(|mc| {
        let i = n_slices;
        slices[i] = mc;
        n_slices += 1;
        i
    });
    let det_idx = det_chunks.filter(|_| needs_det).map(|dc| {
        let i = n_slices;
        slices[i] = dc;
        n_slices += 1;
        i
    });
    let ranges = chunk_pairs_raw(&slices[..n_slices], tile, None);

    let pts_per_a = a_cells_per_chunk;
    let max_sub_padded = ranges
        .iter()
        .map(|r| r.num_cells.min(pts_per_a).next_multiple_of(tile))
        .max()
        .unwrap_or(0);
    let a_pts_len = a_per_cell
        .checked_mul(max_sub_padded)
        .ok_or(GridError::TooLarge)?;
    fit_u32(a_pts_len)?;
    let a_pts = DeviceBuffer::<F>::uninit(client, a_pts_len)?;

    let cap = loops_capacity(superdeg);
    let live = ref_vs * (td + 1) + 3 * cap + 18 + td * gd + 4;

    for r in &ranges {
        let chunks = r.chunks();
        let out_ch = &out_chunks[chunks[0]];
        let mat_ch = mat_chunks.zip(mat_idx).map(|(mc, idx)| &mc[chunks[idx]]);
        let det_ch = det_chunks.zip(det_idx).map(|(dc, idx)| &dc[chunks[idx]]);

        let mut off = 0usize;
        while off < r.num_cells {
            let sub_first = r.first_cell + off;
            let sub_num = (r.num_cells - off).min(pts_per_a);
            let sub_padded = sub_num
                .checked_next_multiple_of(tile)
                .ok_or(GridError::TooLarge)?;
            let sub_first_u32 = fit_u32(sub_first)?;
            let sub_last_u32 = fit_u32(sub_first + sub_num - 1)?;

            // Gather cell polyset coefficients into point-aligned `a_pts` (3 buffers, Scalar).
            gather_cell_a_to_points(
                client,
                &func_a_chunks,
                cells,
                &a_pts,
                sub_first,
                sub_num,
                sub_padded,
                num_cells,
                a_per_cell,
            )?;

            if client.is_native_cpu() {
                let before = |ch: &QuadChunk<F>| sub_first - ch.first_cell;
                native::eval_at::Launch {
                    client,
                    kind: kernel_kind,
                    live,
                    l: layout,
                    cell,
                    degree: superdeg as usize,
                    poly_dim,
                    block_size,
                    first_point: sub_first,
                    padded_points: sub_padded,
                    last_point: sub_first + sub_num - 1,
                    a: &a_pts,
                    points,
                    mat: mat_ch.map(|ch| (&ch.data, before(ch))),
                    det: det_ch.map(|ch| (&ch.data, before(ch))),
                    out: (&out_ch.data, before(out_ch)),
                }
                .evaluate()?;
                record_launch(family, Strategy::Loops);
                off += sub_num;
                continue;
            }

            let (mat_buf, mat_first_tile) = match mat_ch {
                Some(ch) => (&ch.data, fit_u32((sub_first - ch.first_cell) / tile)?),
                // Comptime-dead binding when `!needs_mat`: reuse read-only `a_pts` (non-empty and
                // `tile`-aligned) instead of allocating a dummy buffer per block.
                None => (&a_pts, 0u32),
            };
            let (det_buf, det_first_tile) = match det_ch {
                Some(ch) => (&ch.data, fit_u32((sub_first - ch.first_cell) / tile)?),
                // Comptime-dead binding when `!needs_det`: reuse read-only `a_pts`.
                None => (&a_pts, 0u32),
            };
            let out_first_tile = fit_u32((sub_first - out_ch.first_cell) / tile)?;

            let eval_plan = LaunchPlan::elementwise(
                client,
                kernel_kind,
                sub_padded,
                size_of::<F>(),
                tile,
                live,
            )?;
            let n = eval_plan.vector_size;
            let a_stride = fit_u32(sub_padded / n)?;
            let num_vectors = fit_u32(sub_padded / n)?;

            debug_assert_bindings(client, 5);
            // SAFETY: `n` divides `tile`, which divides `sub_padded` and every chunk boundary.
            // `a_pts` holds `width * poly_dim * ref_vs * a_stride` vectors (`v < a_stride`);
            // `points` holds `num_points * td` scalars (`pi <= sub_last < num_points`); `mat_buf`
            // and `det_buf` (when read by `layout.mode`) hold tiled chunks covering
            // `first_tile..first_tile + sub_padded / tile` (and reuse read-only `a_pts`, whose
            // length is a positive multiple of `tile >= n`, when comptime-dead); `out_ch.data`
            // holds `out_ch.num_cells.next_multiple_of(tile) * out_comps` scalars covering
            // `out_first_tile..out_first_tile + sub_padded / tile`. Inactive lanes clamp `v` to
            // `0` and guard only stores by `active`.
            unsafe {
                eval_at_kernel::launch_unchecked::<F>(
                    client.as_cubecl().ok_or(UnsupportedBackend("CubeCL"))?,
                    eval_plan.cube_count,
                    eval_plan.cube_dim,
                    n,
                    a_pts.as_cubecl()?.vector_arg(n),
                    points.as_cubecl()?.arg(),
                    mat_buf.as_cubecl()?.vector_arg(n),
                    det_buf.as_cubecl()?.vector_arg(n),
                    out_ch.data.as_cubecl()?.vector_arg(n),
                    sub_first_u32,
                    sub_last_u32,
                    a_stride,
                    mat_first_tile,
                    det_first_tile,
                    out_first_tile,
                    poly_u32,
                    superdeg,
                    bs_u32,
                    num_vectors,
                    eval_plan.items_per_unit,
                    0.0f32,
                    1.0f32,
                    layout,
                    cell,
                    cap,
                );
                tetraloma_device::native_exec::record_cubecl_launch();
            }
            record_launch(family, Strategy::Loops);

            off += sub_num;
        }
    }

    Ok(())
}

/// Evaluates `source` at the per-cell reference points `points` of block `points.block()`.
pub(crate) fn evaluate_source_at<G: DeviceGrid, S: Source<G>>(
    source: &S,
    points: &CellPoints<G::F, G::TD>,
    op: Op,
) -> Result<FunctionFields<G::F>> {
    let parts = S::Scalar::PARTS;
    check_parts(parts)?;
    let space = source.space();
    let grid = space.grid();
    let client = grid.client();
    client.check_buffer(points.cells())?;
    client.check_buffer(points.points())?;
    client.check_buffer(source.coefficients())?;
    let (td, gd) = (<G::TD as Dim>::N, <G::GD as Dim>::N);
    let map_type = effective_map_type(space);
    let mode = EvalMode::from_map_op(map_type, op, td, gd)?;

    let cell_blocks = grid.cell_blocks();
    let b0 = points.block();
    if b0 >= cell_blocks.len() {
        return Err(GridError::SpaceMismatch(
            "CellPoints block index out of range",
        ));
    }
    let cb0 = &cell_blocks[b0];
    let num_cells = cb0.index_map.num_local();
    if mode.needs_detj() && td == 2 && gd == 3 {
        if cb0.flags.len() < num_cells {
            return Err(GridError::SpaceMismatch(
                "missing or short cell flags for codimension-1 surface factors",
            ));
        }
        client.check_buffer(&cb0.flags)?;
    }
    client.check_buffer(grid.nodes())?;
    client.check_buffer(&grid.geometry_block(b0).dofmap.data)?;
    let dm = space.dofmap(b0);
    let perm_info = if dm.dense_transforms {
        Some(validate_perm_info(
            client,
            grid.permutation_info(b0),
            num_cells,
        )?)
    } else {
        None
    };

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
    if coeffs.len() != expected_l_len {
        return Err(GridError::LengthMismatch {
            expected: expected_l_len,
            found: coeffs.len(),
        });
    }

    let num_points = points.len();
    if num_points > 0 && num_cells == 0 {
        return Err(GridError::SpaceMismatch(
            "CellPoints references an empty cell block",
        ));
    }

    let shapes: Vec<(usize, usize)> = (0..cell_blocks.len())
        .map(|b| if b == b0 { (num_points, 1) } else { (0, 0) })
        .collect();
    let op_vs = mode.op_val_size(gd);
    let components = space
        .block_size()
        .checked_mul(op_vs)
        .and_then(|v| v.checked_mul(parts))
        .ok_or(GridError::TooLarge)?;
    let mut out = FunctionFields::<G::F>::uninit_with_shapes(client, &shapes, components)?;

    let dim = dm.element.dim();
    if num_points == 0 || dim == 0 {
        return Ok(out);
    }

    let mut e_chunks = gather_block_to_evector(space, b0, coeffs, parts)?;
    apply_block_dof_transform_with_perm(
        space,
        b0,
        perm_info,
        &mut e_chunks,
        width,
        TransformDirection::Forward,
    )?;

    let elem_c =
        element_polyset_coeffs_buffer(client, &dm.element, space.element_coeffs_cache(b0))?;
    let factors = cell_points_factors(
        grid,
        points,
        mode.needs_jac(),
        mode.needs_pinv(),
        mode.needs_detj(),
    )?;
    if factors.tile != out.tile() {
        return Err(GridError::SpaceMismatch(
            "geometric factor tile width does not match evaluate_at output tile width",
        ));
    }

    let layout = EvalLayout {
        tdim: td,
        gdim: gd,
        tile: out.tile(),
        parts,
        mode,
    };
    let mat_chunks = factors.jac.as_deref().or(factors.pinv.as_deref());
    let det_chunks = factors.det_s.as_deref();

    eval_at_block(
        client,
        dm.element.key().cell,
        dm.element.embedded_superdegree(),
        dim,
        layout,
        space.block_size(),
        num_cells,
        num_points,
        &e_chunks,
        elem_c,
        points.cells(),
        points.points(),
        mat_chunks,
        det_chunks,
        out.block_mut(b0),
    )?;

    Ok(out)
}

#[cfg(test)]
mod tests {
    use std::cell::OnceCell;

    use num_complex::Complex;
    use tetraloma::{
        Cell2, Cell3, D2, D3, DeviceGrid, Mesh, NodeFamily, OrientationRule, QuadRule,
    };
    use tetraloma_device::Client;
    use tetraloma_device::testing::{
        record_plans, with_properties, with_quad_tile, with_vector_size,
    };
    use tetraloma_device::{
        DeviceBuffer, FieldScalar, KernelKind, Real, VECTOR_PAD, VectorSizeOverride,
        device_properties,
    };
    use tetraloma_dims::{CellType, Dim, EmbeddedIn, TopoDim};
    use tetraloma_element::{Family, MapType, Variant};
    use tetraloma_geometry::{CellPoints, QuadChunk, alloc_chunks, chunk_cells};
    use tetraloma_testing::{
        HostMesh, bitwise_device, cube_box, function_eval, mixed_box, mixed_surface, reference,
        sphere, square_box, supports, test_client,
    };
    use tetraloma_topology::GridError;

    use super::{element_polyset_coeffs_buffer, eval_at_block};
    use crate::eval::{EvalLayout, EvalMode};
    use crate::{Continuity, ElementFamily, FunctionSpace, GridFunction, GridFunctionRef, Op};

    fn ef(family: Family, degree: u32, variant: Variant, map: Option<MapType>) -> ElementFamily {
        ElementFamily {
            family,
            degree,
            variant,
            map,
        }
    }

    fn build_mesh_with_entities<F, TD, GD>(spec: HostMesh, client: &Client) -> Mesh<F, TD, GD>
    where
        F: Real,
        TD: TopoDim + EmbeddedIn<GD>,
        GD: Dim,
    {
        let mut m = spec.build::<F, TD, GD>(client).unwrap();
        for d in 1..TD::N {
            m.create_entities(d).unwrap();
        }
        m
    }

    fn det_vec<F: Real>(len: usize, seed: u64) -> Vec<F> {
        let mut x = seed ^ 0x9e37_79b9_7f4a_7c15;
        (0..len)
            .map(|_| {
                x = x
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let u = ((x >> 11) as f64) / ((1u64 << 53) as f64);
                F::narrow(2.0 * u - 1.0)
            })
            .collect()
    }

    fn offered_vector_sizes<F: Real>(client: &Client) -> Vec<usize> {
        let max_n = device_properties(client)
            .hardware
            .load_width
            .div_ceil(8 * size_of::<F>() as u32)
            .clamp(1, 16) as usize;
        let mut sizes = Vec::new();
        let mut n = 1usize;
        while n <= max_n {
            sizes.push(n);
            n *= 2;
        }
        sizes
    }

    fn bits<F: Real>(xs: &[F]) -> Vec<u64> {
        xs.iter().map(|&x| x.widen().to_bits()).collect()
    }

    fn to_ext_op(op: Op) -> tetraloma::Op {
        match op {
            Op::Value => tetraloma::Op::Value,
            Op::Grad => tetraloma::Op::Grad,
            Op::Curl => tetraloma::Op::Curl,
            Op::Div => tetraloma::Op::Div,
        }
    }

    /// Section 16 tolerance for `(space, block, pts, op)` using `element_tolerance_scale` and
    /// `reference::pinv_scale` (whenever `K` or `1/det J` enters, matching `function_eval`).
    fn eval_tol<F, TD, GD>(
        mesh: &Mesh<F, TD, GD>,
        space: &FunctionSpace<'_, Mesh<F, TD, GD>>,
        b: usize,
        pts: &[f64],
        op: Op,
    ) -> f64
    where
        F: Real,
        TD: TopoDim + EmbeddedIn<GD>,
        GD: Dim,
    {
        let el = &space.dofmap(b).element;
        let map = space.family().map.unwrap_or_else(|| el.map_type());
        let el_scale = function_eval::element_tolerance_scale(el, pts, to_ext_op(op));
        let geom_scale = match (map, op) {
            (MapType::Identity, Op::Value) => 1.0,
            _ => reference::pinv_scale(mesh, b, pts).unwrap(),
        };
        reference::tolerance::<F>(el_scale * geom_scale)
    }

    fn assert_close<F: Real>(label: &str, got: &[F], want: &[F], tol: f64) {
        let g: Vec<f64> = got.iter().map(|&v| v.widen()).collect();
        let w: Vec<f64> = want.iter().map(|&v| v.widen()).collect();
        let err = reference::rel_err(&g, &w);
        assert!(err <= tol, "{label}: rel err {err:.3e} > tol {tol:.3e}");
    }

    fn assert_slices_match<F: Real>(label: &str, got: &[F], want: &[F], tol: f64) {
        assert_eq!(got.len(), want.len(), "{label}: length mismatch");
        if bitwise_device() {
            assert_eq!(bits(got), bits(want), "{label}: bitwise mismatch on CPU");
        } else {
            assert_close(label, got, want, tol);
        }
    }

    fn unpack_single_point_chunks<F: Real>(
        chunks: &[QuadChunk<F>],
        num_items: usize,
        comps: usize,
        tile: usize,
    ) -> Vec<F> {
        let mut out = Vec::with_capacity(num_items * comps);
        for ch in chunks {
            let host = ch.data.to_host().unwrap();
            for c in 0..ch.num_cells {
                let t = c / tile;
                let lane = c % tile;
                for k in 0..comps {
                    out.push(host[(t * comps + k) * tile + lane]);
                }
            }
        }
        assert_eq!(out.len(), num_items * comps);
        out
    }

    fn run_at_vector_size<R>(
        kind: KernelKind,
        n: usize,
        expect_launch: bool,
        f: impl FnOnce() -> R,
    ) -> R {
        let (res, plans) = record_plans(|| with_vector_size(VectorSizeOverride::Fixed(n), f));
        if expect_launch {
            assert!(
                plans.iter().any(|(k, p)| *k == kind && p.vector_size == n),
                "expected {kind:?} launch at vector size {n}, got {plans:?}"
            );
        }
        res
    }

    fn make_cell_points_of_len<F: Real, TD: TopoDim>(
        client: &Client,
        block: usize,
        num_cells: usize,
        num_points: usize,
        seed: u64,
    ) -> CellPoints<F, TD> {
        let mut cells = Vec::with_capacity(num_points);
        let mut coords = Vec::with_capacity(num_points * TD::N);
        let mut x = seed ^ 0x517c_c1b7_2722_0a95;
        let mut next = || {
            x = x.wrapping_mul(6364136223846793005).wrapping_add(1);
            ((x >> 11) as f64) / ((1u64 << 53) as f64)
        };
        for i in 0..num_points {
            // Scrambled cell indices across 0..num_cells.
            let c = ((i * 7 + 3) % num_cells) as u32;
            cells.push(c);
            // Coordinates inside the simplex [0, 1]^TD with sum < 0.95 (valid for all cells).
            let scale = 0.85 / (TD::N as f64);
            for _ in 0..TD::N {
                coords.push(F::narrow(0.05 + scale * next()));
            }
        }
        CellPoints::new(
            client,
            block,
            DeviceBuffer::from_host(client, &cells).unwrap(),
            DeviceBuffer::from_host(client, &coords).unwrap(),
        )
        .unwrap()
    }

    #[test]
    fn empty_oob_dg0_geometry_view_and_multichunk_evaluate_at() {
        fn run<F: Real + FieldScalar<Real = F>>(client: &Client)
        where
            Complex<F>: FieldScalar<Real = F>,
        {
            let m2 = build_mesh_with_entities::<F, D2, D2>(
                square_box(Cell2::Triangle, 3, 2).perturbed(0.03),
                client,
            );
            let mix = build_mesh_with_entities::<F, D2, D3>(
                mixed_surface(0, 2).with_flipped_cells(9, 0.5),
                client,
            );

            // 1) Empty CellPoints on a multi-block mesh: block b0 gets (0, 1), others (0, 0).
            let sp_mix = FunctionSpace::new(
                &mix,
                ef(Family::Lagrange, 2, Variant::Nodal(NodeFamily::Gll), None),
                Continuity::Continuous,
                &[2],
            )
            .unwrap();
            let u_mix = GridFunction::<_, F>::zeros(&sp_mix).unwrap();
            let empty_cp = CellPoints::<F, D2>::new(
                client,
                1,
                DeviceBuffer::from_host(client, &[]).unwrap(),
                DeviceBuffer::from_host(client, &[]).unwrap(),
            )
            .unwrap();
            let ef_out = u_mix.evaluate_at(&empty_cp, Op::Grad).unwrap();
            assert_eq!(ef_out.num_blocks(), 2);
            assert_eq!((ef_out.num_cells(0), ef_out.num_points(0)), (0, 0));
            assert_eq!((ef_out.num_cells(1), ef_out.num_points(1)), (0, 1));
            assert_eq!(ef_out.components(), 2 * 3);
            assert!(ef_out.to_host_cell_major(1).unwrap().is_empty());

            // 2) Out-of-range block -> SpaceMismatch.
            let oob_cp = CellPoints::<F, D2>::new(
                client,
                2,
                DeviceBuffer::from_host(client, &[0u32]).unwrap(),
                DeviceBuffer::from_host(client, &[F::narrow(0.25), F::narrow(0.25)]).unwrap(),
            )
            .unwrap();
            assert!(matches!(
                u_mix.evaluate_at(&oob_cp, Op::Value),
                Err(GridError::SpaceMismatch(_))
            ));

            // 2b) Non-empty CellPoints referencing an empty cell block -> SpaceMismatch.
            let empty_mesh: Mesh<F, D2, D2> = tetraloma::MeshBuilder::new(client)
                .nodes(&[], None)
                .cell_block(
                    tetraloma::CoordinateElement::<D2> {
                        cell: Cell2::Triangle,
                        degree: 1,
                        family: NodeFamily::Equispaced,
                    },
                    &[],
                    None,
                )
                .build()
                .unwrap();
            let sp_empty = FunctionSpace::new(
                &empty_mesh,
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
            let u_empty = GridFunction::<_, F>::zeros(&sp_empty).unwrap();
            let cp_nonempty = CellPoints::<F, D2>::new(
                client,
                0,
                DeviceBuffer::from_host(client, &[0u32]).unwrap(),
                DeviceBuffer::from_host(client, &[F::narrow(0.25), F::narrow(0.25)]).unwrap(),
            )
            .unwrap();
            assert!(matches!(
                u_empty.evaluate_at(&cp_nonempty, Op::Value),
                Err(GridError::SpaceMismatch(_))
            ));

            // 3) Invalid (MapType, Op) -> SpaceMismatch.
            let cp0 = make_cell_points_of_len::<F, D2>(client, 0, 4, 3, 11);
            assert!(matches!(
                u_mix.evaluate_at(&cp0, Op::Curl),
                Err(GridError::SpaceMismatch(_))
            ));
            assert!(matches!(
                u_mix.evaluate_at(&cp0, Op::Div),
                Err(GridError::SpaceMismatch(_))
            ));

            // 4) DG0 (p = 0): Value and Grad across Nodal, Legendre, and L2Piola match `evaluate`.
            let rule2 = QuadRule::for_grid(&m2, 2).unwrap();
            let ps2 = rule2.get(Cell2::Triangle).unwrap();
            let nc2 = m2.cell_blocks()[0].index_map.num_local();
            let mut cells2 = Vec::with_capacity(nc2 * ps2.len());
            let mut coords2 = Vec::with_capacity(nc2 * ps2.points().len());
            for c in 0..nc2 {
                cells2.extend(std::iter::repeat_n(c as u32, ps2.len()));
                coords2.extend(ps2.points().iter().copied().map(F::narrow));
            }
            let cp_rule = CellPoints::<F, D2>::new(
                client,
                0,
                DeviceBuffer::from_host(client, &cells2).unwrap(),
                DeviceBuffer::from_host(client, &coords2).unwrap(),
            )
            .unwrap();
            for (fam, op) in [
                (
                    ef(
                        Family::Lagrange,
                        0,
                        Variant::Nodal(NodeFamily::Equispaced),
                        None,
                    ),
                    Op::Value,
                ),
                (
                    ef(
                        Family::Lagrange,
                        0,
                        Variant::Nodal(NodeFamily::Equispaced),
                        None,
                    ),
                    Op::Grad,
                ),
                (ef(Family::Lagrange, 0, Variant::Legendre, None), Op::Value),
                (ef(Family::Lagrange, 0, Variant::Legendre, None), Op::Grad),
                (
                    ef(
                        Family::Lagrange,
                        0,
                        Variant::Legendre,
                        Some(MapType::L2Piola),
                    ),
                    Op::Value,
                ),
            ] {
                let sp = FunctionSpace::new(&m2, fam, Continuity::Discontinuous, &[2]).unwrap();
                let u = GridFunction::<_, F>::from_coefficients(
                    &sp,
                    DeviceBuffer::from_host(client, &det_vec(sp.index_map().num_local() * 2, 17))
                        .unwrap(),
                )
                .unwrap();
                let got = u
                    .evaluate_at(&cp_rule, op)
                    .unwrap()
                    .to_host_cell_major(0)
                    .unwrap();
                let want = u
                    .evaluate(&rule2, op)
                    .unwrap()
                    .to_host_cell_major(0)
                    .unwrap();
                let tol = eval_tol(&m2, &sp, 0, ps2.points(), op);
                assert_close(&format!("DG0 {fam:?} {op:?}"), &got, &want, tol);
                if op == Op::Grad {
                    assert!(got.iter().all(|&v| v.widen() == 0.0));
                }
            }

            // 5) GridFunctionRef::geometry evaluate_at matches physical_points - origin and Grad.
            let gsp = FunctionSpace::geometry(&m2).unwrap();
            let gview = GridFunctionRef::geometry(&gsp).unwrap();
            let gval_at = gview
                .evaluate_at(&cp_rule, Op::Value)
                .unwrap()
                .to_host_cell_major(0)
                .unwrap();
            let gval_ev = gview
                .evaluate(&rule2, Op::Value)
                .unwrap()
                .to_host_cell_major(0)
                .unwrap();
            assert_close(
                "geom ref evaluate_at Value",
                &gval_at,
                &gval_ev,
                eval_tol(&m2, &gsp, 0, ps2.points(), Op::Value),
            );
            let ggrad_at = gview
                .evaluate_at(&cp_rule, Op::Grad)
                .unwrap()
                .to_host_cell_major(0)
                .unwrap();
            let ggrad_ev = gview
                .evaluate(&rule2, Op::Grad)
                .unwrap()
                .to_host_cell_major(0)
                .unwrap();
            assert_close(
                "geom ref evaluate_at Grad",
                &ggrad_at,
                &ggrad_ev,
                eval_tol(&m2, &gsp, 0, ps2.points(), Op::Grad),
            );

            // 6) Multi-chunk CellPoints (`max_page_size` lowered) with scrambled cell order,
            //    real & complex, blocked and Piola, matching unchunked evaluate_at.
            let big = build_mesh_with_entities::<F, D2, D2>(
                square_box(Cell2::Triangle, 6, 2).perturbed(0.02),
                client,
            );
            let sp_big = FunctionSpace::new(
                &big,
                ef(Family::Lagrange, 2, Variant::Nodal(NodeFamily::Gll), None),
                Continuity::Continuous,
                &[2],
            )
            .unwrap();
            let uc_big = GridFunction::<_, Complex<F>>::from_coefficients(
                &sp_big,
                DeviceBuffer::from_host(client, &det_vec(sp_big.index_map().num_local() * 4, 29))
                    .unwrap(),
            )
            .unwrap();
            let nc_big = big.cell_blocks()[0].index_map.num_local();
            let cp_big = make_cell_points_of_len::<F, D2>(client, 0, nc_big, 211, 31);
            let want_big = uc_big
                .evaluate_at(&cp_big, Op::Grad)
                .unwrap()
                .to_host_cell_major(0)
                .unwrap();

            // Lower `max_page_size` so E-vector (`dim*width = 24` scalars/cell => `32*24 = 768`
            // per VECTOR_PAD chunk), `func_a`, geometric factors and output (`8` scalars/point)
            // all split across multiple chunks.
            let mut props = client.properties().clone();
            props.memory.max_page_size = (1024 * size_of::<F>()) as u64;
            with_properties(props, || {
                let out_mc = uc_big.evaluate_at(&cp_big, Op::Grad).unwrap();
                assert!(
                    out_mc.block(0).len() >= 2,
                    "expected multi-chunk evaluate_at output, got {}",
                    out_mc.block(0).len()
                );
                let got_mc = out_mc.to_host_cell_major(0).unwrap();
                let rule_big = QuadRule::for_grid(&big, 2).unwrap();
                let tol_big = eval_tol(
                    &big,
                    &sp_big,
                    0,
                    rule_big.get(Cell2::Triangle).unwrap().points(),
                    Op::Grad,
                );
                assert_slices_match("multi-chunk complex Grad", &got_mc, &want_big, tol_big);
            });
        }
        let client = test_client();
        run::<f32>(&client);
        if supports::<f64>(&client) {
            run::<f64>(&client);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn check_direct_eval_at_invariance<F: Real>(
        client: &Client,
        cell: CellType,
        superdeg: u32,
        dim: usize,
        layout: EvalLayout,
        block_size: usize,
        num_cells: usize,
        num_points: usize,
        e_chunks: &[QuadChunk<F>],
        elem_c: &DeviceBuffer<F>,
        cells: &DeviceBuffer<u32>,
        points: &DeviceBuffer<F>,
        mat_chunks: Option<&[QuadChunk<F>]>,
        det_chunks: Option<&[QuadChunk<F>]>,
        sizes: &[usize],
        min_out_chunks: usize,
        min_eval_launches: usize,
        label: &str,
    ) {
        let op_vs = layout.mode.op_val_size(layout.gdim);
        let out_comps = block_size * op_vs * layout.parts;
        let kind = if layout.parts == 1 {
            KernelKind::FunctionEval
        } else {
            KernelKind::FunctionEvalComplex
        };
        let mut reference: Option<Vec<F>> = None;
        for &n in sizes {
            let per_chunk = chunk_cells::<F>(client, out_comps, layout.tile).unwrap();
            let mut out =
                alloc_chunks::<F>(client, num_points, out_comps, layout.tile, per_chunk).unwrap();
            if num_points > 0 {
                assert!(
                    out.len() >= min_out_chunks,
                    "{label}: expected >= {min_out_chunks} output chunks, got {}",
                    out.len()
                );
            }
            let ((), plans) = record_plans(|| {
                with_vector_size(VectorSizeOverride::Fixed(n), || {
                    eval_at_block(
                        client, cell, superdeg, dim, layout, block_size, num_cells, num_points,
                        e_chunks, elem_c, cells, points, mat_chunks, det_chunks, &mut out,
                    )
                    .unwrap();
                })
            });
            if num_points > 0 {
                let eval_launches = plans
                    .iter()
                    .filter(|(k, p)| *k == kind && p.vector_size == n)
                    .count();
                assert!(
                    eval_launches >= min_eval_launches,
                    "{label}: expected >= {min_eval_launches} {kind:?} launches at N={n}, got {eval_launches}"
                );
            }
            let got = unpack_single_point_chunks(&out, num_points, out_comps, layout.tile);
            if let Some(ref want) = reference {
                assert_slices_match(
                    &format!("{label} N={n}"),
                    &got,
                    want,
                    reference::tolerance::<F>(1.0),
                );
            } else {
                reference = Some(got);
            }
        }
    }

    fn run_eval_at_vector_size_invariance<F: Real + FieldScalar<Real = F>>(client: &Client)
    where
        Complex<F>: FieldScalar<Real = F>,
    {
        let sizes = offered_vector_sizes::<F>(client);
        let widest = *sizes.last().unwrap();
        let tile = 16usize;

        // 1) Section 16 small lengths `0, 1, 15, 16, 17` points across all 8 EvalModes, real & complex.
        let m2 = build_mesh_with_entities::<F, D2, D2>(
            square_box(Cell2::Quadrilateral, 2, 2).perturbed(0.03),
            client,
        );
        let nc2 = m2.cell_blocks()[0].index_map.num_local();
        let cases_2d = [
            (
                "id_val",
                ef(Family::Lagrange, 2, Variant::Nodal(NodeFamily::Gll), None),
                Continuity::Continuous,
                &[][..],
                Op::Value,
            ),
            (
                "l2_val",
                ef(
                    Family::Lagrange,
                    2,
                    Variant::Legendre,
                    Some(MapType::L2Piola),
                ),
                Continuity::Discontinuous,
                &[][..],
                Op::Value,
            ),
            (
                "id_grad",
                ef(Family::Lagrange, 2, Variant::Nodal(NodeFamily::Gll), None),
                Continuity::Continuous,
                &[2][..],
                Op::Grad,
            ),
            (
                "cov_val",
                ef(Family::N1curl, 2, Variant::Legendre, None),
                Continuity::Continuous,
                &[][..],
                Op::Value,
            ),
            (
                "cov_curl2d",
                ef(Family::N1curl, 2, Variant::Legendre, None),
                Continuity::Continuous,
                &[][..],
                Op::Curl,
            ),
            (
                "con_val",
                ef(Family::RaviartThomas, 2, Variant::Legendre, None),
                Continuity::Continuous,
                &[][..],
                Op::Value,
            ),
            (
                "con_div",
                ef(Family::RaviartThomas, 2, Variant::Legendre, None),
                Continuity::Continuous,
                &[][..],
                Op::Div,
            ),
        ];

        let r_m2 = QuadRule::for_grid(&m2, 2).unwrap();
        let pts_m2 = r_m2.get(Cell2::Quadrilateral).unwrap().points();
        for &len in &[0usize, 1, 15, 16, 17] {
            let cp = make_cell_points_of_len::<F, D2>(client, 0, nc2, len, 100 + len as u64);
            for (idx, &(tag, fam, cont, bs, op)) in cases_2d.iter().enumerate() {
                let sp = FunctionSpace::new(&m2, fam, cont, bs).unwrap();
                let tol = eval_tol(&m2, &sp, 0, pts_m2, op);
                let nd = sp.index_map().num_local() * sp.block_size();
                let ur = GridFunction::<_, F>::from_coefficients(
                    &sp,
                    DeviceBuffer::from_host(client, &det_vec(nd, 200 + idx as u64)).unwrap(),
                )
                .unwrap();
                let uc = GridFunction::<_, Complex<F>>::from_coefficients(
                    &sp,
                    DeviceBuffer::from_host(client, &det_vec(nd * 2, 300 + idx as u64)).unwrap(),
                )
                .unwrap();
                let mut ref_r: Option<Vec<F>> = None;
                let mut ref_c: Option<Vec<F>> = None;
                for &n in &sizes {
                    let hr = with_quad_tile(tile, || {
                        run_at_vector_size(KernelKind::FunctionEval, n, len > 0, || {
                            ur.evaluate_at(&cp, op)
                                .unwrap()
                                .to_host_cell_major(0)
                                .unwrap()
                        })
                    });
                    let hc = with_quad_tile(tile, || {
                        run_at_vector_size(KernelKind::FunctionEvalComplex, n, len > 0, || {
                            uc.evaluate_at(&cp, op)
                                .unwrap()
                                .to_host_cell_major(0)
                                .unwrap()
                        })
                    });
                    if let Some(ref w) = ref_r {
                        assert_slices_match(&format!("{tag} len={len} real N={n}"), &hr, w, tol);
                    } else {
                        ref_r = Some(hr);
                    }
                    if let Some(ref w) = ref_c {
                        assert_slices_match(&format!("{tag} len={len} cx N={n}"), &hc, w, tol);
                    } else {
                        ref_c = Some(hc);
                    }
                }
            }
        }

        // 3D tetrahedral N1curl p = 2 Curl (CovariantCurl3d) and flipped 3D surface RT p = 2 at len = 17.
        {
            let tet = build_mesh_with_entities::<F, D3, D3>(
                cube_box(Cell3::Tetrahedron, 1, 2).perturbed(0.02),
                client,
            );
            let r3 = QuadRule::for_grid(&tet, 2).unwrap();
            let pts3 = r3.get(Cell3::Tetrahedron).unwrap().points();
            let cp3 = make_cell_points_of_len::<F, D3>(
                client,
                0,
                tet.cell_blocks()[0].index_map.num_local(),
                17,
                401,
            );
            let sp3 = FunctionSpace::new(
                &tet,
                ef(Family::N1curl, 2, Variant::Legendre, None),
                Continuity::Continuous,
                &[],
            )
            .unwrap();
            let tol3 = eval_tol(&tet, &sp3, 0, pts3, Op::Curl);
            let u3c = GridFunction::<_, Complex<F>>::from_coefficients(
                &sp3,
                DeviceBuffer::from_host(client, &det_vec(sp3.index_map().num_local() * 2, 403))
                    .unwrap(),
            )
            .unwrap();
            let mut ref_c: Option<Vec<F>> = None;
            for &n in &sizes {
                let hc = with_quad_tile(tile, || {
                    run_at_vector_size(KernelKind::FunctionEvalComplex, n, true, || {
                        u3c.evaluate_at(&cp3, Op::Curl)
                            .unwrap()
                            .to_host_cell_major(0)
                            .unwrap()
                    })
                });
                if let Some(ref w) = ref_c {
                    assert_slices_match(&format!("tet curl cx N={n}"), &hc, w, tol3);
                } else {
                    ref_c = Some(hc);
                }
            }

            let mut surf = build_mesh_with_entities::<F, D2, D3>(
                sphere(1, 2).with_flipped_cells(5, 0.5),
                client,
            );
            surf.orient(OrientationRule::AwayFrom([0.0, 0.0, 0.0]))
                .unwrap();
            let rs = QuadRule::for_grid(&surf, 2).unwrap();
            let ptss = rs.get(Cell2::Triangle).unwrap().points();
            let cps = make_cell_points_of_len::<F, D2>(
                client,
                0,
                surf.cell_blocks()[0].index_map.num_local(),
                17,
                409,
            );
            let sps = FunctionSpace::new(
                &surf,
                ef(Family::RaviartThomas, 2, Variant::Legendre, None),
                Continuity::Continuous,
                &[],
            )
            .unwrap();
            let usr = GridFunction::<_, F>::from_coefficients(
                &sps,
                DeviceBuffer::from_host(client, &det_vec(sps.index_map().num_local(), 411))
                    .unwrap(),
            )
            .unwrap();
            for op in [Op::Value, Op::Div] {
                let tols = eval_tol(&surf, &sps, 0, ptss, op);
                let mut ref_r: Option<Vec<F>> = None;
                for &n in &sizes {
                    let hr = with_quad_tile(tile, || {
                        run_at_vector_size(KernelKind::FunctionEval, n, true, || {
                            usr.evaluate_at(&cps, op)
                                .unwrap()
                                .to_host_cell_major(0)
                                .unwrap()
                        })
                    });
                    if let Some(ref w) = ref_r {
                        assert_slices_match(&format!("surf RT {op:?} N={n}"), &hr, w, tols);
                    } else {
                        ref_r = Some(hr);
                    }
                }
                // Tile width 1 vs 16 at length 17 on the oriented 3D surface (section 16).
                let h_t1 = with_quad_tile(1, || {
                    with_vector_size(VectorSizeOverride::Scalar, || {
                        usr.evaluate_at(&cps, op)
                            .unwrap()
                            .to_host_cell_major(0)
                            .unwrap()
                    })
                });
                let h_t16 = with_quad_tile(16, || {
                    with_vector_size(VectorSizeOverride::Fixed(widest), || {
                        usr.evaluate_at(&cps, op)
                            .unwrap()
                            .to_host_cell_major(0)
                            .unwrap()
                    })
                });
                assert_slices_match(&format!("surf RT {op:?} tile 1 vs 16"), &h_t1, &h_t16, tols);
            }

            // Tile width 1 vs 16 at length 17 for real and complex Grad on curved quad p = 2.
            let cp17 = make_cell_points_of_len::<F, D2>(client, 0, nc2, 17, 421);
            let sp_q = FunctionSpace::new(
                &m2,
                ef(Family::Lagrange, 2, Variant::Nodal(NodeFamily::Gll), None),
                Continuity::Continuous,
                &[],
            )
            .unwrap();
            let tol_q = eval_tol(
                &m2,
                &sp_q,
                0,
                QuadRule::for_grid(&m2, 2)
                    .unwrap()
                    .get(Cell2::Quadrilateral)
                    .unwrap()
                    .points(),
                Op::Grad,
            );
            let nq = sp_q.index_map().num_local();
            let uqr = GridFunction::<_, F>::from_coefficients(
                &sp_q,
                DeviceBuffer::from_host(client, &det_vec(nq, 423)).unwrap(),
            )
            .unwrap();
            let uqc = GridFunction::<_, Complex<F>>::from_coefficients(
                &sp_q,
                DeviceBuffer::from_host(client, &det_vec(nq * 2, 425)).unwrap(),
            )
            .unwrap();
            let qr1 = with_quad_tile(1, || {
                with_vector_size(VectorSizeOverride::Scalar, || {
                    uqr.evaluate_at(&cp17, Op::Grad)
                        .unwrap()
                        .to_host_cell_major(0)
                        .unwrap()
                })
            });
            let qr16 = with_quad_tile(16, || {
                with_vector_size(VectorSizeOverride::Fixed(widest), || {
                    uqr.evaluate_at(&cp17, Op::Grad)
                        .unwrap()
                        .to_host_cell_major(0)
                        .unwrap()
                })
            });
            assert_slices_match("quad p2 real Grad tile 1 vs 16", &qr1, &qr16, tol_q);
            let qc1 = with_quad_tile(1, || {
                with_vector_size(VectorSizeOverride::Scalar, || {
                    uqc.evaluate_at(&cp17, Op::Grad)
                        .unwrap()
                        .to_host_cell_major(0)
                        .unwrap()
                })
            });
            let qc16 = with_quad_tile(16, || {
                with_vector_size(VectorSizeOverride::Fixed(widest), || {
                    uqc.evaluate_at(&cp17, Op::Grad)
                        .unwrap()
                        .to_host_cell_major(0)
                        .unwrap()
                })
            });
            assert_slices_match("quad p2 complex Grad tile 1 vs 16", &qc1, &qc16, tol_q);
        }

        // Helper for synthetic chunked inputs at section 16 large lengths.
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

        // 2) Section 16 large length: 10^6 + 3 points at p = 1 (Value) and p = 2 (Grad),
        //    real & complex.
        {
            let num_cells = 64usize;
            let count = 1_000_003usize;
            let cells_host: Vec<u32> = (0..count)
                .map(|i| ((i * 13 + 5) % num_cells) as u32)
                .collect();
            let coords_host: Vec<F> = (0..count)
                .flat_map(|i| {
                    let a = ((i * 17) % 101) as f64 / 250.0 + 0.05;
                    let b = ((i * 31) % 97) as f64 / 250.0 + 0.05;
                    [F::narrow(a), F::narrow(b)]
                })
                .collect();
            let cells_buf = DeviceBuffer::from_host(client, &cells_host).unwrap();
            let pts_buf = DeviceBuffer::from_host(client, &coords_host).unwrap();

            let el1 = ef(
                Family::Lagrange,
                1,
                Variant::Nodal(NodeFamily::Equispaced),
                None,
            )
            .element(CellType::Triangle)
            .unwrap();
            let cache1 = OnceCell::new();
            let c1 = element_polyset_coeffs_buffer(client, &el1, &cache1).unwrap();

            let el2 = ef(Family::Lagrange, 2, Variant::Nodal(NodeFamily::Gll), None)
                .element(CellType::Triangle)
                .unwrap();
            let cache2 = OnceCell::new();
            let c2 = element_polyset_coeffs_buffer(client, &el2, &cache2).unwrap();
            let pinv_chunks = make_synth_chunks(count, 4, tile, 0x201);

            for parts in [1usize, 2] {
                let e1 = make_synth_chunks(num_cells, el1.dim() * parts, VECTOR_PAD, 0x100 + parts);
                check_direct_eval_at_invariance(
                    client,
                    CellType::Triangle,
                    el1.embedded_superdegree(),
                    el1.dim(),
                    EvalLayout {
                        tdim: 2,
                        gdim: 2,
                        tile,
                        parts,
                        mode: EvalMode::IdentityValue,
                    },
                    1,
                    num_cells,
                    count,
                    &e1,
                    c1,
                    &cells_buf,
                    &pts_buf,
                    None,
                    None,
                    &sizes,
                    1,
                    1,
                    &format!("p1 Value 1e6+3 parts={parts}"),
                );

                let e2 = make_synth_chunks(num_cells, el2.dim() * parts, VECTOR_PAD, 0x200 + parts);
                check_direct_eval_at_invariance(
                    client,
                    CellType::Triangle,
                    el2.embedded_superdegree(),
                    el2.dim(),
                    EvalLayout {
                        tdim: 2,
                        gdim: 2,
                        tile,
                        parts,
                        mode: EvalMode::IdentityGrad,
                    },
                    1,
                    num_cells,
                    count,
                    &e2,
                    c2,
                    &cells_buf,
                    &pts_buf,
                    Some(&pinv_chunks),
                    None,
                    &sizes,
                    1,
                    1,
                    &format!("p2 Grad 1e6+3 parts={parts}"),
                );
            }
        }

        // 3) Section 16 p = 3 length: 16k + 3 points (`Tetrahedron` N1curl p = 3, Op::Curl)
        //    with lowered `max_page_size` so E-vector (`e3`), geometric factors (`jac3`), outputs,
        //    and `a_pts` sub-ranges all split into >= 3 chunks/launches, real & complex.
        {
            let num_cells = 1600usize;
            let count = 16 * 1024 + 3;
            let cells_host: Vec<u32> = (0..count)
                .map(|i| ((i * 19 + 7) % num_cells) as u32)
                .collect();
            let coords_host: Vec<F> = (0..count)
                .flat_map(|i| {
                    let a = ((i * 11) % 79) as f64 / 300.0 + 0.05;
                    let b = ((i * 23) % 73) as f64 / 300.0 + 0.05;
                    let c = ((i * 37) % 71) as f64 / 300.0 + 0.05;
                    [F::narrow(a), F::narrow(b), F::narrow(c)]
                })
                .collect();
            let cells_buf = DeviceBuffer::from_host(client, &cells_host).unwrap();
            let pts_buf = DeviceBuffer::from_host(client, &coords_host).unwrap();
            let el3 = ef(Family::N1curl, 3, Variant::Legendre, None)
                .element(CellType::Tetrahedron)
                .unwrap();
            let cache3 = OnceCell::new();
            let c3 = element_polyset_coeffs_buffer(client, &el3, &cache3).unwrap();

            for parts in [1usize, 2] {
                let mut props = client.properties().clone();
                // 24k * parts scalars splits:
                // - `e3` (1600 * 45 * parts = 72k * parts) into >= 3 chunks,
                // - `jac3` (16,387 * 9 = 147,483) into >= 3 chunks,
                // - `out` (16,387 * 3 * parts = 49,161 * parts) into >= 3 chunks, and
                // - `a_pts` (60 * parts scalars/point) into >= 3 sub-ranges.
                props.memory.max_page_size = (24_000 * parts * size_of::<F>()) as u64;
                with_properties(props, || {
                    let e3 =
                        make_synth_chunks(num_cells, el3.dim() * parts, VECTOR_PAD, 0x300 + parts);
                    let jac3 = make_synth_chunks(count, 9, tile, 0x310);
                    assert!(
                        e3.len() >= 3,
                        "p3 16k+3 parts={parts}: expected >= 3 E-vector chunks, got {}",
                        e3.len()
                    );
                    assert!(
                        jac3.len() >= 3,
                        "p3 16k+3 parts={parts}: expected >= 3 Jacobian chunks, got {}",
                        jac3.len()
                    );
                    let per_chunk = chunk_cells::<F>(client, 1, tile).unwrap();
                    let mut det3 = alloc_chunks::<F>(client, count, 1, tile, per_chunk).unwrap();
                    for ch in &mut det3 {
                        let host: Vec<F> = (0..ch.data.len())
                            .map(|i| F::narrow(0.5 + ((i % 97) as f64) / 97.0))
                            .collect();
                        ch.data = DeviceBuffer::from_host(client, &host).unwrap();
                    }
                    check_direct_eval_at_invariance(
                        client,
                        CellType::Tetrahedron,
                        el3.embedded_superdegree(),
                        el3.dim(),
                        EvalLayout {
                            tdim: 3,
                            gdim: 3,
                            tile,
                            parts,
                            mode: EvalMode::CovariantCurl3d,
                        },
                        1,
                        num_cells,
                        count,
                        &e3,
                        c3,
                        &cells_buf,
                        &pts_buf,
                        Some(&jac3),
                        Some(&det3),
                        &sizes,
                        3,
                        3,
                        &format!("p3 Curl 16k+3 parts={parts}"),
                    );
                });
            }
        }
    }

    /// Section 8 & 16 vector-size invariance for `evaluate_at` (`PARTS = 1` and `PARTS = 2`) at
    /// lengths `0, 1, 15, 16, 17`, `10^6 + 3` (`p = 1–2`) and `16k + 3` (`p = 3`, multi-chunk).
    #[test]
    fn evaluate_at_vector_size_invariance() {
        let client = test_client();
        run_eval_at_vector_size_invariance::<f32>(&client);
        if supports::<f64>(&client) {
            run_eval_at_vector_size_invariance::<f64>(&client);
        }
    }

    /// Covers hexahedra (up to `p = 8`, plus `N1curl` and `RaviartThomas`), prisms (`p = 3`) and
    /// pyramids (`mixed_box`, `p = 1..=3`), verifying `evaluate_at` agrees with `evaluate` to
    /// section 16 tolerances across all cell-specific device polyset recurrences.
    #[test]
    fn evaluate_at_covers_hex_prism_and_pyramid_cells() {
        fn check_mesh_family<F, TD, GD>(
            mesh: &Mesh<F, TD, GD>,
            fam: ElementFamily,
            ops: &[Op],
            rule_deg: u32,
            seed: u64,
            label: &str,
        ) where
            F: Real + FieldScalar<Real = F>,
            TD: TopoDim + EmbeddedIn<GD>,
            GD: Dim,
        {
            let client = mesh.client();
            let rule = QuadRule::for_grid(mesh, rule_deg).unwrap();
            let sp = FunctionSpace::new(mesh, fam, Continuity::Continuous, &[]).unwrap();
            let u = GridFunction::<_, F>::from_coefficients(
                &sp,
                DeviceBuffer::from_host(client, &det_vec(sp.index_map().num_local(), seed))
                    .unwrap(),
            )
            .unwrap();
            for (b, cb) in mesh.cell_blocks().iter().enumerate() {
                let nc = cb.index_map.num_local();
                let ps = rule.get(cb.cell).unwrap();
                let mut cells = Vec::with_capacity(nc * ps.len());
                let mut coords = Vec::with_capacity(nc * ps.points().len());
                for c in 0..nc {
                    cells.extend(std::iter::repeat_n(c as u32, ps.len()));
                    coords.extend(ps.points().iter().copied().map(F::narrow));
                }
                let cp = CellPoints::<F, TD>::new(
                    client,
                    b,
                    DeviceBuffer::from_host(client, &cells).unwrap(),
                    DeviceBuffer::from_host(client, &coords).unwrap(),
                )
                .unwrap();
                for &op in ops {
                    let got = u
                        .evaluate_at(&cp, op)
                        .unwrap()
                        .to_host_cell_major(b)
                        .unwrap();
                    let want = u
                        .evaluate(&rule, op)
                        .unwrap()
                        .to_host_cell_major(b)
                        .unwrap();
                    let tol = eval_tol(mesh, &sp, b, ps.points(), op);
                    assert_close(&format!("{label} b={b} {op:?}"), &got, &want, tol);
                }
            }
        }

        fn run<F: Real + FieldScalar<Real = F>>(client: &Client) {
            // Hexahedron: curved p = 2 Lagrange, N1curl, RT; affine p = 8 Lagrange GLL (verified range).
            let hex2 = build_mesh_with_entities::<F, D3, D3>(
                cube_box(Cell3::Hexahedron, 1, 2).perturbed(0.02),
                client,
            );
            check_mesh_family(
                &hex2,
                ef(Family::Lagrange, 2, Variant::Nodal(NodeFamily::Gll), None),
                &[Op::Value, Op::Grad],
                2,
                501,
                "hex p2 Lagrange",
            );
            check_mesh_family(
                &hex2,
                ef(Family::N1curl, 2, Variant::Legendre, None),
                &[Op::Value, Op::Curl],
                2,
                503,
                "hex p2 N1curl",
            );
            check_mesh_family(
                &hex2,
                ef(Family::RaviartThomas, 2, Variant::Legendre, None),
                &[Op::Value, Op::Div],
                2,
                507,
                "hex p2 RT",
            );
            let hex8 =
                build_mesh_with_entities::<F, D3, D3>(cube_box(Cell3::Hexahedron, 1, 1), client);
            check_mesh_family(
                &hex8,
                ef(Family::Lagrange, 8, Variant::Nodal(NodeFamily::Gll), None),
                &[Op::Value, Op::Grad],
                2,
                511,
                "hex p8 Lagrange",
            );

            // Prism: curved p = 3 Lagrange GLL.
            let prism = build_mesh_with_entities::<F, D3, D3>(
                cube_box(Cell3::Prism, 1, 2).perturbed(0.02),
                client,
            );
            check_mesh_family(
                &prism,
                ef(Family::Lagrange, 3, Variant::Nodal(NodeFamily::Gll), None),
                &[Op::Value, Op::Grad],
                2,
                521,
                "prism p3 Lagrange",
            );

            // Pyramids + tetrahedra (`mixed_box`): curved p = 1..=3 Lagrange (rational basis).
            let mix3 =
                build_mesh_with_entities::<F, D3, D3>(mixed_box(1, 2).perturbed(0.02), client);
            for p in 1..=3 {
                check_mesh_family(
                    &mix3,
                    ef(
                        Family::Lagrange,
                        p,
                        Variant::Nodal(NodeFamily::Equispaced),
                        None,
                    ),
                    &[Op::Value, Op::Grad],
                    2,
                    530 + u64::from(p),
                    &format!("mixed_box p{p} Lagrange"),
                );
            }
        }

        let client = test_client();
        run::<f32>(&client);
        if supports::<f64>(&client) {
            run::<f64>(&client);
        }
    }

    #[test]
    fn eval_at_failed_conversions_and_invalid_args_record_no_strategy() {
        use crate::policy::{FunctionStrategyFamily, hook};
        use tetraloma_device::testing::{record_backend_launches, record_plans};
        use tetraloma_geometry::testing::Strategy;
        use tetraloma_testing::cubecl_reference_client;

        let native = Client::cpu().unwrap();
        let cubecl = cubecl_reference_client();
        let cell = CellType::Triangle;
        let superdeg = 1u32;
        let dim = 3usize;
        let poly_dim = tetraloma_refcell::polyset::dim(cell, superdeg);
        let tile = 4usize;
        let num_cells = 2usize;
        let num_points = 2usize;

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

            // A native client runs both steps and records each once.
            let native_e = vec![QuadChunk {
                first_cell: 0,
                num_cells,
                data: DeviceBuffer::<f32>::zeros(&native, VECTOR_PAD * dim * parts).unwrap(),
            }];
            let native_c = DeviceBuffer::<f32>::zeros(&native, poly_dim * dim).unwrap();
            let native_cells = DeviceBuffer::<u32>::zeros(&native, num_points).unwrap();
            let native_pts = DeviceBuffer::<f32>::zeros(&native, num_points * 2).unwrap();
            let mut native_out = vec![QuadChunk {
                first_cell: 0,
                num_cells: num_points,
                data: DeviceBuffer::<f32>::zeros(&native, tile * parts).unwrap(),
            }];
            let (((res, plans), counts), ran) = hook::recording(|| {
                record_backend_launches(|| {
                    record_plans(|| {
                        eval_at_block(
                            &native,
                            cell,
                            superdeg,
                            dim,
                            layout,
                            1,
                            num_cells,
                            num_points,
                            &native_e,
                            &native_c,
                            &native_cells,
                            &native_pts,
                            None,
                            None,
                            &mut native_out,
                        )
                    })
                })
            });
            res.unwrap();
            assert!(!plans.is_empty(), "parts={parts}: plans");
            assert_eq!(ran, [(family, Strategy::Loops); 2], "parts={parts}");
            assert!(counts.native > 0 && counts.cubecl == 0, "{counts:?}");

            // Step 2b failed conversion (`eval_at_kernel`): Step 2a launches once and records one
            // strategy; Step 2b builds its plan and then fails `out_ch.data.as_cubecl()?` without
            // adding a second strategy or a third CubeCL launch.
            let cubecl_e = vec![QuadChunk {
                first_cell: 0,
                num_cells,
                data: DeviceBuffer::<f32>::zeros(&cubecl, VECTOR_PAD * dim * parts).unwrap(),
            }];
            let cubecl_c = DeviceBuffer::<f32>::zeros(&cubecl, poly_dim * dim).unwrap();
            let cubecl_cells = DeviceBuffer::<u32>::zeros(&cubecl, num_points).unwrap();
            let cubecl_pts = DeviceBuffer::<f32>::zeros(&cubecl, num_points * 2).unwrap();
            let (((res_2b, plans_2b), counts_2b), ran_2b) = hook::recording(|| {
                record_backend_launches(|| {
                    record_plans(|| {
                        eval_at_block(
                            &cubecl,
                            cell,
                            superdeg,
                            dim,
                            layout,
                            1,
                            num_cells,
                            num_points,
                            &cubecl_e,
                            &cubecl_c,
                            &cubecl_cells,
                            &cubecl_pts,
                            None,
                            None,
                            &mut native_out,
                        )
                    })
                })
            });
            assert!(
                matches!(res_2b, Err(GridError::UnsupportedBackend("CubeCL"))),
                "step 2b parts={parts}: {res_2b:?}"
            );
            let eval_kind = if parts == 1 {
                KernelKind::FunctionEval
            } else {
                KernelKind::FunctionEvalComplex
            };
            let eval_plans = plans_2b.iter().filter(|(k, _)| *k == eval_kind).count();
            assert_eq!(
                eval_plans, 2,
                "step 2b parts={parts}: expected plans for both Step 2a and Step 2b"
            );
            assert_eq!(
                ran_2b,
                vec![(family, Strategy::Loops)],
                "step 2b parts={parts}: failed Step 2b must not record a second strategy"
            );
            // Step 2a coefficient kernel + gather_cell_a_to_points scalar kernel = 2 CubeCL launches.
            assert_eq!((counts_2b.native, counts_2b.cubecl), (0, 2));

            // Invalid launch arguments record neither strategies nor backend launches.
            let bad_tile = EvalLayout { tile: 3, ..layout };
            let ((res_bad, counts_bad), ran_bad) = hook::recording(|| {
                record_backend_launches(|| {
                    eval_at_block(
                        &native,
                        cell,
                        superdeg,
                        dim,
                        bad_tile,
                        1,
                        num_cells,
                        num_points,
                        &native_e,
                        &native_c,
                        &native_cells,
                        &native_pts,
                        None,
                        None,
                        &mut native_out,
                    )
                })
            });
            assert!(matches!(res_bad, Err(GridError::SpaceMismatch(_))));
            assert!(ran_bad.is_empty());
            assert_eq!((counts_bad.native, counts_bad.cubecl), (0, 0));
        }
    }

    #[test]
    fn evaluate_at_rejects_mixed_backend_and_foreign_cell_points() {
        use crate::policy::hook;
        use tetraloma_device::{
            ServerError,
            testing::{foreign_client, record_backend_launches, with_properties},
        };
        use tetraloma_testing::cubecl_reference_client;

        let cubecl = cubecl_reference_client();
        let foreign = foreign_client();
        let native = Client::cpu().unwrap();
        let mesh: Mesh<f32, D2, D2> = square_box(Cell2::Triangle, 1, 1).build(&cubecl).unwrap();
        let space = FunctionSpace::geometry(&mesh).unwrap();
        let gf = GridFunction::<_, f32>::zeros(&space).unwrap();

        for len in [0usize, 1] {
            let native_cp = CellPoints::<f32, D2>::new(
                &native,
                0,
                DeviceBuffer::<u32>::zeros(&native, len).unwrap(),
                DeviceBuffer::<f32>::zeros(&native, len * 2).unwrap(),
            )
            .unwrap();
            let ((res_mix, counts_mix), ran_mix) = hook::recording(|| {
                record_backend_launches(|| gf.evaluate_at(&native_cp, Op::Value))
            });
            assert!(matches!(res_mix, Err(GridError::BackendMismatch)));
            assert!(ran_mix.is_empty());
            assert_eq!((counts_mix.native, counts_mix.cubecl), (0, 0));

            let foreign_cp = with_properties(cubecl.properties().clone(), || {
                CellPoints::<f32, D2>::new(
                    &foreign,
                    0,
                    DeviceBuffer::<u32>::zeros(&foreign, len).unwrap(),
                    DeviceBuffer::<f32>::zeros(&foreign, len * 2).unwrap(),
                )
                .unwrap()
            });
            let ((res_for, counts_for), ran_for) = hook::recording(|| {
                record_backend_launches(|| gf.evaluate_at(&foreign_cp, Op::Value))
            });
            assert!(matches!(
                res_for,
                Err(GridError::Server(ServerError::ForeignHandle { .. }))
            ));
            assert!(ran_for.is_empty());
            assert_eq!((counts_for.native, counts_for.cubecl), (0, 0));
        }
    }

    #[test]
    fn evaluate_at_validates_surface_flags_before_empty_return_or_gather() {
        use tetraloma::{CommDyn, CoordinateElement, GhostMode, MeshBuilder};
        use tetraloma_device::testing::{foreign_client, record_backend_launches};
        use tetraloma_device::{DeviceStrided, ServerError};
        use tetraloma_geometry::{DeviceGrid, EVector, GeometryBlock};
        use tetraloma_parallel::IndexMap;
        use tetraloma_testing::cubecl_reference_client;
        use tetraloma_topology::{CellBlock, ConnKey, Connectivity, EntityBlock};

        struct SurfaceFlagsGrid {
            mesh: Mesh<f32, D2, D3>,
            cell_blocks: Vec<CellBlock<D2>>,
        }
        impl SurfaceFlagsGrid {
            fn new(client: &Client, flags: DeviceBuffer<u32>, empty: bool) -> Self {
                let elem = CoordinateElement {
                    cell: Cell2::Triangle,
                    degree: 1,
                    family: NodeFamily::Equispaced,
                };
                let coords: &[f64] = if empty {
                    &[]
                } else {
                    &[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0]
                };
                let dofs: &[u32] = if empty { &[] } else { &[0, 1, 2] };
                let mut mesh = MeshBuilder::new(client)
                    .nodes(coords, None)
                    .cell_block(elem, dofs, None)
                    .ghosts(GhostMode::None)
                    .build()
                    .unwrap();
                mesh.create_entities(1).unwrap();
                let cb = &mesh.cell_blocks()[0];
                let cell_blocks = vec![CellBlock::new(
                    cb.cell,
                    cb.index_map.clone(),
                    DeviceStrided {
                        data: cb.vertices.data.share(),
                        stride: cb.vertices.stride,
                    },
                    cb.origin_ids.share(),
                    flags,
                )];
                Self { mesh, cell_blocks }
            }
        }
        impl DeviceGrid for SurfaceFlagsGrid {
            type F = f32;
            type TD = D2;
            type GD = D3;
            fn client(&self) -> &Client {
                self.mesh.client()
            }
            fn comm(&self) -> &dyn CommDyn {
                self.mesh.comm()
            }
            fn cell_blocks(&self) -> &[CellBlock<D2>] {
                &self.cell_blocks
            }
            fn geometry_block(&self, b: usize) -> &GeometryBlock<D2> {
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
            fn entity_blocks(&self, d: usize) -> tetraloma_topology::Result<&[EntityBlock]> {
                self.mesh.entity_blocks(d)
            }
            fn connectivity(&self, key: ConnKey) -> tetraloma_topology::Result<&Connectivity> {
                self.mesh.connectivity(key)
            }
            fn permutation_info(&self, b: usize) -> Option<&DeviceBuffer<u32>> {
                self.mesh.permutation_info(b)
            }
        }

        let cube = cubecl_reference_client();
        let native = Client::cpu_with_threads(1).unwrap();
        let foreign = foreign_client();
        let rt1 = ElementFamily {
            family: Family::RaviartThomas,
            degree: 1,
            variant: Variant::Legendre,
            map: None,
        };

        let make_cp = |client: &Client, n: usize| {
            CellPoints::<f32, D2>::new(
                client,
                0,
                DeviceBuffer::<u32>::zeros(client, n).unwrap(),
                DeviceBuffer::<f32>::zeros(client, n * 2).unwrap(),
            )
            .unwrap()
        };

        // Short flags on populated surface fail with SpaceMismatch before gather/cache/dispatch.
        let short_grid = SurfaceFlagsGrid::new(
            &cube,
            DeviceBuffer::<u32>::zeros(&foreign, 0).unwrap(),
            false,
        );
        let space = FunctionSpace::new(&short_grid, rt1, Continuity::Continuous, &[]).unwrap();
        let gf = GridFunction::<_, f32>::zeros(&space).unwrap();
        for n in [0usize, 1usize] {
            let cp = make_cp(&cube, n);
            let (res, counts) = record_backend_launches(|| gf.evaluate_at(&cp, Op::Value).err());
            assert!(matches!(res, Some(GridError::SpaceMismatch(_))), "{res:?}");
            assert_eq!((counts.native, counts.cubecl), (0, 0));
            assert!(space.element_coeffs_cache(0).get().is_none());
        }

        // Mixed-backend and foreign-server flags fail before empty return, gather or cache write.
        for (client, other, is_foreign) in [
            (&native, &cube, false),
            (&cube, &native, false),
            (&cube, &foreign, true),
        ] {
            for (empty_cells, n_pts) in [(true, 0usize), (false, 0usize), (false, 1usize)] {
                if client.is_native_cpu() && !empty_cells {
                    continue;
                }
                let n_cells = usize::from(!empty_cells);
                let grid = SurfaceFlagsGrid::new(
                    client,
                    DeviceBuffer::<u32>::zeros(other, n_cells).unwrap(),
                    empty_cells,
                );
                let space = FunctionSpace::new(&grid, rt1, Continuity::Continuous, &[]).unwrap();
                let gf = GridFunction::<_, f32>::zeros(&space).unwrap();
                let cp = make_cp(client, n_pts);
                let (res, counts) =
                    record_backend_launches(|| gf.evaluate_at(&cp, Op::Value).err());
                if is_foreign {
                    assert!(matches!(
                        res,
                        Some(GridError::Server(ServerError::ForeignHandle { .. }))
                    ));
                } else {
                    assert!(matches!(res, Some(GridError::BackendMismatch)));
                }
                assert_eq!((counts.native, counts.cubecl), (0, 0));
                assert!(space.element_coeffs_cache(0).get().is_none());
            }
        }
    }
}
