// Design: section 18 ("Cargo features"), section 29 ("Pipeline"); ADR-0087.
//! Benchmark hooks for `tetraloma-bench`. Only with the Cargo feature `bench`, which is off by
//! default and not part of the stable API; `tetraloma-bench` turns it on.
//!
//! Each entry point isolates one kernel family (`FunctionGather`, `DofTransform`,
//! `FunctionEval`, `FunctionEvalComplex` or `FunctionAccumulate`) so `tetraloma-bench` can
//! pre-allocate meshes, spaces, E-vectors, tabulations and geometric factors outside the timed
//! loop.
//!
//! The hooks run on the native CPU backend too, where every family runs `Loops`. Mixing native CPU
//! and CubeCL inputs or outputs gives `BackendMismatch`. For different CubeCL servers,
//! [`gather`] and [`gather_into`] report `SpaceMismatch` for coefficients or output chunks.
//! [`dof_transform`] and [`accumulate_into`] check the supplied buffers against the grid
//! client and report `GridError::Server` with `ServerError::ForeignHandle`.

use tetraloma_device::{Client, DeviceBuffer, Real, VectorPolicy};
use tetraloma_dims::Dim;
use tetraloma_geometry::{
    DeviceGrid, JacShape, PinvShape, QuadChunk, QuadField, QuadRule, ScalarShape, detj_block,
    jacobians_block, pseudo_inverse_block,
};
use tetraloma_topology::{GridError, Result};

use crate::dof_transform::{
    TransformDirection, apply_dof_transform, apply_dof_transform_with_perms, validate_perm_info,
};
use crate::eval::{EvalLayout, EvalMode, effective_map_type, eval_block};
use crate::kernels::{
    FunctionEVector, accumulate_owned_block_into, alloc_evector, gather_to_evector,
    gather_to_evector_into,
};
use crate::util::{check_parts, fit_u32};
use crate::{FunctionFields, FunctionSpace, Op};

/// Opaque device E-vector handle returned by [`BenchEVector::uninit`] and [`gather`], filled by
/// [`gather_into`], and consumed by [`dof_transform`] and [`accumulate_into`].
///
/// Not part of the stable API.
pub struct BenchEVector<F: Real> {
    inner: FunctionEVector<F>,
    parts: usize,
}

impl<F: Real> BenchEVector<F> {
    fn check_buffers(&self, client: &Client) -> Result<()> {
        for chunk in self.inner.blocks.iter().flatten() {
            client.check_buffer(&chunk.data)?;
        }
        Ok(())
    }

    /// Allocates an uninitialised device E-vector for every cell block of `space` (`parts = 1`
    /// real, `2` complex) so [`gather_into`] can time `FunctionGather` without device allocation
    /// in the timed call.
    ///
    /// Not part of the stable API.
    pub fn uninit<G: DeviceGrid<F = F>>(
        space: &FunctionSpace<'_, G>,
        parts: usize,
    ) -> Result<Self> {
        let inner = alloc_evector(space, parts)?;
        Ok(Self { inner, parts })
    }

    /// E-vector chunks of cell block `b` (for warm-up verification).
    pub fn block(&self, b: usize) -> &[QuadChunk<F>] {
        &self.inner.blocks[b]
    }

    /// Number of real parts per coefficient (`1` real, `2` complex).
    pub fn parts(&self) -> usize {
        self.parts
    }

    /// Deep-clones every device chunk so in-place [`dof_transform`] timing can reset its input
    /// outside the timed call.
    pub fn deep_clone(&self) -> Result<Self> {
        let mut blocks = Vec::with_capacity(self.inner.blocks.len());
        for blk in &self.inner.blocks {
            let mut chunks = Vec::with_capacity(blk.len());
            for ch in blk {
                chunks.push(QuadChunk {
                    first_cell: ch.first_cell,
                    num_cells: ch.num_cells,
                    data: ch.data.deep_clone()?,
                });
            }
            blocks.push(chunks);
        }
        Ok(Self {
            inner: FunctionEVector { blocks },
            parts: self.parts,
        })
    }
}

/// Gathers L-vector `coefficients` (`parts = 1` real, `2` complex) into a newly allocated device
/// E-vector, launching only `FunctionGather`.
///
/// Not part of the stable API.
pub fn gather<G: DeviceGrid>(
    space: &FunctionSpace<'_, G>,
    coefficients: &DeviceBuffer<G::F>,
    parts: usize,
) -> Result<BenchEVector<G::F>> {
    let inner = gather_to_evector(space, coefficients, parts)?;
    Ok(BenchEVector { inner, parts })
}

/// Gathers L-vector `coefficients` into a pre-allocated device E-vector `out` (created by
/// [`BenchEVector::uninit`] for the same space and `parts`), launching only `FunctionGather` with
/// no device allocation.
///
/// Not part of the stable API.
pub fn gather_into<G: DeviceGrid>(
    space: &FunctionSpace<'_, G>,
    coefficients: &DeviceBuffer<G::F>,
    out: &mut BenchEVector<G::F>,
) -> Result<()> {
    gather_to_evector_into(space, coefficients, out.parts, &mut out.inner)
}

/// Applies the forward dense DOF transformation `M_c` in-place to `e_vec`, launching only
/// `DofTransform`.
///
/// Not part of the stable API.
pub fn dof_transform<G: DeviceGrid>(
    space: &FunctionSpace<'_, G>,
    e_vec: &mut BenchEVector<G::F>,
) -> Result<()> {
    e_vec.check_buffers(space.grid().client())?;
    apply_dof_transform(
        space,
        &mut e_vec.inner,
        e_vec.parts,
        TransformDirection::Forward,
    )
}

/// Accumulates `e_vec` into a pre-zeroed L-vector `l_vec` over owned cells of every cell block,
/// launching only `FunctionAccumulate`.
///
/// Not part of the stable API.
pub fn accumulate_into<G: DeviceGrid>(
    space: &FunctionSpace<'_, G>,
    e_vec: &BenchEVector<G::F>,
    l_vec: &mut DeviceBuffer<G::F>,
) -> Result<()> {
    space.grid().client().check_buffer(l_vec)?;
    e_vec.check_buffers(space.grid().client())?;
    check_parts(e_vec.parts)?;
    let cell_blocks = space.grid().cell_blocks();
    if e_vec.inner.blocks.len() != cell_blocks.len() {
        return Err(GridError::SpaceMismatch(
            "E-vector block count does not match function space",
        ));
    }
    let width = space
        .block_size()
        .checked_mul(e_vec.parts)
        .ok_or(GridError::TooLarge)?;
    let expected = space
        .index_map()
        .num_local()
        .checked_mul(width)
        .ok_or(GridError::TooLarge)?;
    if l_vec.len() != expected {
        return Err(GridError::LengthMismatch {
            expected,
            found: l_vec.len(),
        });
    }
    for (b, cb) in cell_blocks.iter().enumerate() {
        if cb.index_map.num_owned() != cb.index_map.num_local() {
            return Err(GridError::SpaceMismatch(
                "accumulate_into benchmark hook expects single-rank owned blocks",
            ));
        }
        accumulate_owned_block_into(space, b, &e_vec.inner.blocks[b], e_vec.parts, l_vec)?;
    }
    Ok(())
}

type JacField<G> =
    QuadField<<G as DeviceGrid>::F, JacShape<<G as DeviceGrid>::TD, <G as DeviceGrid>::GD>>;
type PinvField<G> =
    QuadField<<G as DeviceGrid>::F, PinvShape<<G as DeviceGrid>::TD, <G as DeviceGrid>::GD>>;

struct EvalBlockData<G: DeviceGrid> {
    num_cells: usize,
    num_points: usize,
    tab: DeviceBuffer<G::F>,
    jac: Option<JacField<G>>,
    pinv: Option<PinvField<G>>,
    detj: Option<QuadField<G::F, ScalarShape>>,
}

/// Pre-allocated evaluation state for benchmarking `FunctionEval` (`parts = 1`) or
/// `FunctionEvalComplex` (`parts = 2`) without gathering, transforming, tabulating or computing
/// geometric factors inside the timed call.
///
/// Not part of the stable API.
pub struct EvalBench<'a, G: DeviceGrid>
where
    G::TD: Dim,
    G::GD: Dim,
{
    space: &'a FunctionSpace<'a, G>,
    e_vec: FunctionEVector<G::F>,
    layout: EvalLayout,
    shapes: Vec<(usize, usize)>,
    components: usize,
    blocks: Vec<Option<EvalBlockData<G>>>,
}

impl<'a, G: DeviceGrid> EvalBench<'a, G> {
    /// Pre-gathers `coefficients`, applies any forward `DofTransform`, caches element tabulations
    /// and precomputes the geometric factors required by `op`.
    ///
    /// # Errors
    ///
    /// Mixing native CPU and CubeCL across the grid, coefficients and quadrature point sets
    /// gives `BackendMismatch`. For a different CubeCL server, `coefficients` gives
    /// `GridError::Server` with `ServerError::ForeignHandle` and a point set gives
    /// `SpaceMismatch`. A missing rule entry gives `CellNotInRule`, an invalid operator or
    /// part count gives `SpaceMismatch` and a wrong coefficient length gives `LengthMismatch`.
    /// Allocation, overflow and kernel errors propagate from setup.
    pub fn new(
        space: &'a FunctionSpace<'a, G>,
        coefficients: &DeviceBuffer<G::F>,
        parts: usize,
        rule: &QuadRule<G::F, G::TD>,
        op: Op,
    ) -> Result<Self> {
        check_parts(parts)?;
        let grid = space.grid();
        let client = grid.client();
        client.check_buffer(coefficients)?;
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
        if coefficients.len() != expected_l_len {
            return Err(GridError::LengthMismatch {
                expected: expected_l_len,
                found: coefficients.len(),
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
            let ps = rule.get(cb.cell)?;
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
        let tile = VectorPolicy::for_client(client).quad_tile(size_of::<G::F>());
        let layout = EvalLayout {
            tdim: td,
            gdim: gd,
            tile,
            parts,
            mode,
        };

        let mut e_vec = gather_to_evector(space, coefficients, parts)?;
        apply_dof_transform_with_perms(
            space,
            &mut e_vec,
            &perm_infos,
            parts,
            TransformDirection::Forward,
        )?;

        let mut blocks = Vec::with_capacity(cell_blocks.len());
        for (b, (cb, ps)) in cell_blocks.iter().zip(sets).enumerate() {
            let num_cells = cb.index_map.num_local();
            let num_points = ps.len();
            let dm = space.dofmap(b);
            if num_cells == 0 || num_points == 0 || dm.element.dim() == 0 {
                blocks.push(None);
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
            blocks.push(Some(EvalBlockData {
                num_cells,
                num_points,
                tab,
                jac,
                pinv,
                detj,
            }));
        }

        Ok(Self {
            space,
            e_vec,
            layout,
            shapes,
            components,
            blocks,
        })
    }

    /// Allocates an uninitialised [`FunctionFields`] matching this benchmark's output shape.
    pub fn alloc_output(&self) -> Result<FunctionFields<G::F>> {
        let out = FunctionFields::<G::F>::uninit_with_shapes(
            self.space.grid().client(),
            &self.shapes,
            self.components,
        )?;
        if out.tile() != self.layout.tile {
            return Err(GridError::SpaceMismatch(
                "quad tile changed after EvalBench creation",
            ));
        }
        Ok(out)
    }

    /// Allocates a zero-initialised [`FunctionFields`] matching this benchmark's output shape,
    /// so warm-up checks cannot read stale output from an earlier strategy.
    pub fn alloc_zeroed_output(&self) -> Result<FunctionFields<G::F>> {
        let client = self.space.grid().client();
        let mut out = self.alloc_output()?;
        for b in 0..out.num_blocks() {
            for ch in out.block_mut(b) {
                ch.data = DeviceBuffer::<G::F>::zeros(client, ch.data.len())?;
            }
        }
        Ok(out)
    }

    /// Runs `FunctionEval` (`parts = 1`) or `FunctionEvalComplex` (`parts = 2`) into `out`,
    /// launching only that kernel family.
    ///
    /// # Errors
    ///
    /// A wrong block count, component count or tile width gives `SpaceMismatch`. An output
    /// chunk on the other backend gives `BackendMismatch`. A chunk on another CubeCL server
    /// gives `GridError::Server` with `ServerError::ForeignHandle`.
    pub fn run_into(&self, out: &mut FunctionFields<G::F>) -> Result<()> {
        if out.num_blocks() != self.blocks.len()
            || out.components() != self.components
            || out.tile() != self.layout.tile
        {
            return Err(GridError::SpaceMismatch(
                "FunctionFields shape does not match EvalBench",
            ));
        }
        let grid = self.space.grid();
        let client = grid.client();
        let cell_blocks = grid.cell_blocks();
        if cell_blocks.len() != self.blocks.len() {
            return Err(GridError::SpaceMismatch(
                "grid cell block count changed after EvalBench creation",
            ));
        }
        for (b, cb) in cell_blocks.iter().enumerate() {
            let (expected_cells, expected_points) = self.shapes[b];
            if cb.index_map.num_local() != expected_cells {
                return Err(GridError::SpaceMismatch(
                    "grid cell count changed after EvalBench creation",
                ));
            }
            if out.num_cells(b) != expected_cells || out.num_points(b) != expected_points {
                return Err(GridError::SpaceMismatch(
                    "FunctionFields shape does not match EvalBench",
                ));
            }
            if self.layout.surface_signed() && cb.flags.len() < expected_cells {
                return Err(GridError::SpaceMismatch(
                    "missing or short cell flags for codimension-1 surface evaluation",
                ));
            }
            client.check_buffer(&cb.flags)?;
            for chunk in out.block(b) {
                client.check_buffer(&chunk.data)?;
            }
        }
        for (b, blk) in self.blocks.iter().enumerate() {
            let Some(blk) = blk else {
                continue;
            };
            let dm = self.space.dofmap(b);
            let mat_chunks = blk
                .jac
                .as_ref()
                .map(|f| f.chunks())
                .or_else(|| blk.pinv.as_ref().map(|f| f.chunks()));
            let detj_chunks = blk.detj.as_ref().map(|f| f.chunks());
            // Always pass `&cell_blocks[b].flags` so `eval_block` reuses it as the unread `u32`
            // binding when `!self.layout.surface_signed()` instead of allocating a dummy buffer.
            let flags = Some(&cell_blocks[b].flags);
            eval_block(
                client,
                dm.element.key().cell,
                dm.element.key().degree,
                dm.element.dim(),
                self.layout,
                self.space.block_size(),
                blk.num_cells,
                blk.num_points,
                &self.e_vec.blocks[b],
                &blk.tab,
                mat_chunks,
                detj_chunks,
                flags,
                out.block_mut(b),
            )?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use num_complex::Complex;
    use tetraloma::{Cell2, Cell3, D1, D2, D3, Mesh, NodeFamily, QuadRule};
    use tetraloma_device::Client;
    use tetraloma_device::{
        DeviceBuffer, FieldScalar, KernelKind, Real, VECTOR_PAD, check_precision,
        testing::record_plans,
    };
    use tetraloma_dims::CellType;
    use tetraloma_element::{BaseTransformation, Element, Family, Generator, Variant};
    use tetraloma_testing::{
        bitwise_device, cube_box, interval_box, square_box, test_client, with_permuted_vertices,
    };

    use super::*;
    use crate::{Continuity, ElementFamily, GridFunction};

    fn host_forward_dof_transform<F: Real>(
        el: &Element,
        perm_info: &[u32],
        base: &[F],
        num_cells: usize,
    ) -> Vec<f64> {
        let k_face = el.entity_dofs(2, 0).len();
        let bt_s = el.base_transformation(CellType::Triangle, Generator::Reflection);
        let bt_r = el.base_transformation(CellType::Triangle, Generator::Rotation);
        let mul = |bt: &BaseTransformation, m: &[f64]| -> Vec<f64> {
            let mut out = vec![0.0; k_face * k_face];
            match bt {
                BaseTransformation::SignedPermutation { perm, negate } => {
                    for i in 0..k_face {
                        let (src, s) = (perm[i] as usize, if negate[i] { -1.0 } else { 1.0 });
                        for j in 0..k_face {
                            out[i * k_face + j] = s * m[src * k_face + j];
                        }
                    }
                }
                BaseTransformation::Dense { matrix, .. } => {
                    for i in 0..k_face {
                        for j in 0..k_face {
                            out[i * k_face + j] = (0..k_face)
                                .map(|l| matrix[i * k_face + l] * m[l * k_face + j])
                                .sum();
                        }
                    }
                }
            }
            out
        };
        let mut mats = Vec::with_capacity(8);
        for field in 0..8u32 {
            let (rot, refl) = (field & 3, (field >> 2) & 1 != 0);
            let mut m: Vec<f64> = (0..k_face * k_face)
                .map(|idx| {
                    if idx / k_face == idx % k_face {
                        1.0
                    } else {
                        0.0
                    }
                })
                .collect();
            if rot < 3 {
                if refl && let Some(bs) = bt_s {
                    m = mul(bs, &m);
                }
                if let Some(br) = bt_r {
                    for _ in 0..rot {
                        m = mul(br, &m);
                    }
                }
            }
            mats.push(m);
        }
        let stride = num_cells.next_multiple_of(VECTOR_PAD);
        let mut out: Vec<f64> = base.iter().map(|x| x.widen()).collect();
        let face_slots: Vec<&[usize]> = (0..4).map(|f| el.entity_dofs(2, f)).collect();
        let mut tmp = vec![0.0f64; k_face];
        for (c, &info) in perm_info.iter().enumerate().take(num_cells) {
            for (f, slots) in face_slots.iter().enumerate() {
                let orient = ((info >> (6 + 3 * f as u32)) & 7) as usize;
                let mat = &mats[orient];
                for (i, &s) in slots.iter().enumerate() {
                    tmp[i] = out[s * stride + c];
                }
                for (i, &s) in slots.iter().enumerate() {
                    out[s * stride + c] = (0..k_face).map(|j| mat[i * k_face + j] * tmp[j]).sum();
                }
            }
        }
        out
    }

    fn run_all_families<F>(client: &Client)
    where
        F: Real + FieldScalar<Real = F>,
        Complex<F>: FieldScalar<Real = F>,
    {
        // 1. Triangle P2 continuous Lagrange: FunctionGather, FunctionEval, FunctionEvalComplex,
        //    FunctionAccumulate.
        let mut tri: Mesh<F, D2, D2> = square_box(Cell2::Triangle, 3, 1).build(client).unwrap();
        let lag = ElementFamily {
            family: Family::Lagrange,
            degree: 2,
            variant: Variant::Nodal(NodeFamily::Gll),
            map: None,
        };
        tri.create_entities(1).unwrap();
        let space = FunctionSpace::new(&tri, lag, Continuity::Continuous, &[]).unwrap();
        let rule = QuadRule::for_grid(&tri, 4).unwrap();
        let n_dofs = space.index_map().num_local();
        let real_vals: Vec<F> = (0..n_dofs)
            .map(|d| F::narrow(1.0 + (d % 17) as f64 / 16.0))
            .collect();
        let real_buf = DeviceBuffer::from_host(client, &real_vals).unwrap();

        // FunctionGather (allocating `gather` and pre-allocated `BenchEVector::uninit` +
        // `gather_into`).
        let (e_vec, plans) = record_plans(|| gather(&space, &real_buf, 1).unwrap());
        assert_eq!(e_vec.parts(), 1);
        assert!(!plans.is_empty());
        assert!(plans.iter().all(|(k, _)| *k == KernelKind::FunctionGather));
        let mut pre_ev = BenchEVector::uninit(&space, 1).unwrap();
        let (res, plans) = record_plans(|| gather_into(&space, &real_buf, &mut pre_ev));
        res.unwrap();
        assert_eq!(pre_ev.parts(), 1);
        assert!(!plans.is_empty());
        assert!(plans.iter().all(|(k, _)| *k == KernelKind::FunctionGather));
        let dofs_host = space.dofmap(0).dofs.data.to_host().unwrap();
        let dim = space.dofmap(0).element.dim();
        let ch = &e_vec.block(0)[0];
        let e_host = ch.data.to_host().unwrap();
        let pre_host = pre_ev.block(0)[0].data.to_host().unwrap();
        let stride = ch.num_cells.next_multiple_of(VECTOR_PAD);
        for c in 0..ch.num_cells {
            for k in 0..dim {
                let want = real_vals[dofs_host[c * dim + k] as usize];
                assert_eq!(
                    e_host[k * stride + c].widen().to_bits(),
                    want.widen().to_bits()
                );
                assert_eq!(
                    pre_host[k * stride + c].widen().to_bits(),
                    want.widen().to_bits()
                );
            }
        }

        let tol = if size_of::<F>() == 8 { 1e-12 } else { 1e-5 };
        let bw = bitwise_device();

        // FunctionEval (real)
        let eval_real = EvalBench::new(&space, &real_buf, 1, &rule, Op::Value).unwrap();
        let mut out_real = eval_real.alloc_zeroed_output().unwrap();
        let (res, plans) = record_plans(|| eval_real.run_into(&mut out_real));
        res.unwrap();
        assert!(!plans.is_empty());
        assert!(plans.iter().all(|(k, _)| *k == KernelKind::FunctionEval));
        let gf_real = GridFunction::<_, F>::from_coefficients(&space, real_buf.share()).unwrap();
        let want_real = gf_real
            .evaluate(&rule, Op::Value)
            .unwrap()
            .to_host_cell_major(0)
            .unwrap();
        let got_real = out_real.to_host_cell_major(0).unwrap();
        assert_eq!(got_real.len(), want_real.len());
        for (g, w) in got_real.iter().zip(&want_real) {
            if bw {
                assert_eq!(g.widen().to_bits(), w.widen().to_bits());
            } else {
                assert!((g.widen() - w.widen()).abs() <= tol * w.widen().abs().max(1.0));
            }
        }

        // FunctionEvalComplex (complex)
        let cx_vals: Vec<F> = (0..2 * n_dofs)
            .map(|i| F::narrow(1.0 + (i % 19) as f64 / 16.0))
            .collect();
        let cx_buf = DeviceBuffer::from_host(client, &cx_vals).unwrap();
        let eval_cx = EvalBench::new(&space, &cx_buf, 2, &rule, Op::Value).unwrap();
        let mut out_cx = eval_cx.alloc_output().unwrap();
        let (res, plans) = record_plans(|| eval_cx.run_into(&mut out_cx));
        res.unwrap();
        assert!(!plans.is_empty());
        assert!(
            plans
                .iter()
                .all(|(k, _)| *k == KernelKind::FunctionEvalComplex)
        );
        let gf_cx =
            GridFunction::<_, Complex<F>>::from_coefficients(&space, cx_buf.share()).unwrap();
        let want_cx = gf_cx
            .evaluate(&rule, Op::Value)
            .unwrap()
            .to_host_cell_major(0)
            .unwrap();
        let got_cx = out_cx.to_host_cell_major(0).unwrap();
        assert_eq!(got_cx.len(), want_cx.len());
        for (g, w) in got_cx.iter().zip(&want_cx) {
            if bw {
                assert_eq!(g.widen().to_bits(), w.widen().to_bits());
            } else {
                assert!((g.widen() - w.widen()).abs() <= tol * w.widen().abs().max(1.0));
            }
        }

        // Complex pre-allocated `gather_into` checked against an independent host oracle, then
        // reused with shifted coefficients to verify complete overwrite.
        let mut pre_cx = BenchEVector::uninit(&space, 2).unwrap();
        let (res, plans) = record_plans(|| gather_into(&space, &cx_buf, &mut pre_cx));
        res.unwrap();
        assert_eq!(pre_cx.parts(), 2);
        assert!(!plans.is_empty());
        assert!(plans.iter().all(|(k, _)| *k == KernelKind::FunctionGather));
        let pre_cx_host = pre_cx.block(0)[0].data.to_host().unwrap();
        for c in 0..ch.num_cells {
            for k in 0..dim {
                let d = dofs_host[c * dim + k] as usize;
                for p in 0..2 {
                    let want = cx_vals[2 * d + p];
                    let got = pre_cx_host[(k * 2 + p) * stride + c];
                    assert_eq!(got.widen().to_bits(), want.widen().to_bits());
                }
            }
        }
        let cx_vals2: Vec<F> = cx_vals
            .iter()
            .map(|v| F::narrow(v.widen() + 3.25))
            .collect();
        let cx_buf2 = DeviceBuffer::from_host(client, &cx_vals2).unwrap();
        let retained_cx = pre_cx.block(0)[0].data.share();
        gather_into(&space, &cx_buf2, &mut pre_cx).unwrap();
        let pre_cx_host2 = retained_cx.to_host().unwrap();
        for c in 0..stride {
            let src_c = c.min(ch.num_cells - 1);
            for k in 0..dim {
                let d = dofs_host[src_c * dim + k] as usize;
                for p in 0..2 {
                    let want = cx_vals2[2 * d + p];
                    let got = pre_cx_host2[(k * 2 + p) * stride + c];
                    assert_eq!(got.widen().to_bits(), want.widen().to_bits());
                }
            }
        }

        // FunctionAccumulate
        let mut l_out = DeviceBuffer::<F>::zeros(client, n_dofs).unwrap();
        let (res, plans) = record_plans(|| accumulate_into(&space, &e_vec, &mut l_out));
        res.unwrap();
        assert!(!plans.is_empty());
        assert!(
            plans
                .iter()
                .all(|(k, _)| *k == KernelKind::FunctionAccumulate)
        );
        let mut counts = vec![0usize; n_dofs];
        for &d in &dofs_host {
            counts[d as usize] += 1;
        }
        let acc_host = l_out.to_host().unwrap();
        for d in 0..n_dofs {
            let want = counts[d] as f64 * real_vals[d].widen();
            let got = acc_host[d].widen();
            assert!((got - want).abs() <= tol * want.abs().max(1.0));
        }

        // 2. Tetrahedron N1curl p = 2: DofTransform
        let mut tet: Mesh<F, D3, D3> =
            with_permuted_vertices(&cube_box(Cell3::Tetrahedron, 2, 1), 0x15b0)
                .build(client)
                .unwrap();
        let n1 = ElementFamily {
            family: Family::N1curl,
            degree: 2,
            variant: Variant::Legendre,
            map: None,
        };
        tet.create_entities(1).unwrap();
        tet.create_entities(2).unwrap();
        let tet_space = FunctionSpace::new(&tet, n1, Continuity::Continuous, &[]).unwrap();
        assert!(tet_space.dofmap(0).dense_transforms);
        let tet_n = tet_space.index_map().num_local();
        let tet_vals: Vec<F> = (0..tet_n)
            .map(|d| F::narrow(1.0 + (d % 13) as f64 / 16.0))
            .collect();
        let tet_buf = DeviceBuffer::from_host(client, &tet_vals).unwrap();
        let base_ev = gather(&tet_space, &tet_buf, 1).unwrap();
        let mut pre_tet = BenchEVector::uninit(&tet_space, 1).unwrap();
        gather_into(&tet_space, &tet_buf, &mut pre_tet).unwrap();
        let mut work_ev = base_ev.deep_clone().unwrap();
        let (res, plans) = record_plans(|| dof_transform(&tet_space, &mut work_ev));
        res.unwrap();
        assert!(!plans.is_empty());
        assert!(plans.iter().all(|(k, _)| *k == KernelKind::DofTransform));
        let base_host = base_ev.block(0)[0].data.to_host().unwrap();
        let pre_tet_host = pre_tet.block(0)[0].data.to_host().unwrap();
        let work_host = work_ev.block(0)[0].data.to_host().unwrap();
        let num_tet = tet.cell_blocks()[0].index_map.num_local();
        let tet_stride = num_tet.next_multiple_of(VECTOR_PAD);
        let tet_dm = tet_space.dofmap(0);
        let tet_dim = tet_dm.element.dim();
        let tet_dofs = tet_dm.dofs.data.to_host().unwrap();
        let tet_dofs_stride = tet_dm.dofs.stride as usize;
        let tet_signs = tet_dm
            .signs
            .as_ref()
            .map(|s| (s.stride as usize, s.data.to_host().unwrap()));
        assert!(
            tet_signs.is_some(),
            "permuted N1curl p=2 tet space must carry folded edge signs"
        );
        let check_tet_gather = |got_host: &[F], coeffs: &[F]| {
            for c in 0..tet_stride {
                let src_c = c.min(num_tet - 1);
                for k in 0..tet_dim {
                    let d = tet_dofs[src_c * tet_dofs_stride + k] as usize;
                    let neg = tet_signs
                        .as_ref()
                        .is_some_and(|(ss, sw)| ((sw[src_c * ss + (k / 32)] >> (k % 32)) & 1) != 0);
                    let want = if neg { -coeffs[d] } else { coeffs[d] };
                    let idx = k * tet_stride + c;
                    assert_eq!(got_host[idx].widen().to_bits(), want.widen().to_bits());
                }
            }
        };
        check_tet_gather(&base_host, &tet_vals);
        check_tet_gather(&pre_tet_host, &tet_vals);
        // Reuse `pre_tet` with shifted coefficients to confirm complete overwrite with signs.
        let tet_vals2: Vec<F> = tet_vals
            .iter()
            .map(|v| F::narrow(v.widen() + 2.5))
            .collect();
        let tet_buf2 = DeviceBuffer::from_host(client, &tet_vals2).unwrap();
        let retained_tet = pre_tet.block(0)[0].data.share();
        gather_into(&tet_space, &tet_buf2, &mut pre_tet).unwrap();
        let pre_tet_host2 = retained_tet.to_host().unwrap();
        check_tet_gather(&pre_tet_host2, &tet_vals2);
        let perm_host = tet.permutation_info(0).unwrap().to_host().unwrap();
        let want_tet = host_forward_dof_transform(
            &tet_space.dofmap(0).element,
            &perm_host,
            &base_host,
            num_tet,
        );
        // `deep_clone` kept `base_ev` distinct while `work_ev` matches forward `M_c`.
        assert_ne!(
            base_host
                .iter()
                .map(|x| x.widen().to_bits())
                .collect::<Vec<_>>(),
            work_host
                .iter()
                .map(|x| x.widen().to_bits())
                .collect::<Vec<_>>(),
            "permuted tet mesh must exercise non-identity dense face transforms"
        );
        for k in 0..tet_space.dofmap(0).element.dim() {
            for c in 0..num_tet {
                let idx = k * tet_stride + c;
                let g = work_host[idx].widen();
                let w = want_tet[idx];
                assert!(
                    (g - w).abs() <= tol * w.abs().max(1.0),
                    "DofTransform mismatch at k={k} c={c}: got {g}, want {w}"
                );
            }
        }

        // FunctionEval with geometric factors: Op::Grad exercises precomputed `pinv`, N1curl
        // Op::Curl on `tet` exercises `jac` + `detj` + `DofTransform`, and a lifted 3D surface
        // L2Piola Op::Value exercises codimension-1 `detj` + `flags`.
        let eval_grad = EvalBench::new(&space, &real_buf, 1, &rule, Op::Grad).unwrap();
        let mut out_grad = eval_grad.alloc_zeroed_output().unwrap();
        let (res, plans) = record_plans(|| eval_grad.run_into(&mut out_grad));
        res.unwrap();
        assert!(!plans.is_empty());
        assert!(plans.iter().all(|(k, _)| *k == KernelKind::FunctionEval));
        let want_grad = gf_real
            .evaluate(&rule, Op::Grad)
            .unwrap()
            .to_host_cell_major(0)
            .unwrap();
        let got_grad = out_grad.to_host_cell_major(0).unwrap();
        assert_eq!(got_grad.len(), want_grad.len());
        for (g, w) in got_grad.iter().zip(&want_grad) {
            if bw {
                assert_eq!(g.widen().to_bits(), w.widen().to_bits());
            } else {
                assert!((g.widen() - w.widen()).abs() <= tol * w.widen().abs().max(1.0));
            }
        }

        let tet_rule = QuadRule::for_grid(&tet, 4).unwrap();
        let eval_curl = EvalBench::new(&tet_space, &tet_buf, 1, &tet_rule, Op::Curl).unwrap();
        let mut out_curl = eval_curl.alloc_zeroed_output().unwrap();
        let (res, plans) = record_plans(|| eval_curl.run_into(&mut out_curl));
        res.unwrap();
        assert!(!plans.is_empty());
        assert!(plans.iter().all(|(k, _)| *k == KernelKind::FunctionEval));
        let gf_tet = GridFunction::<_, F>::from_coefficients(&tet_space, tet_buf.share()).unwrap();
        let want_curl = gf_tet
            .evaluate(&tet_rule, Op::Curl)
            .unwrap()
            .to_host_cell_major(0)
            .unwrap();
        let got_curl = out_curl.to_host_cell_major(0).unwrap();
        assert_eq!(got_curl.len(), want_curl.len());
        for (g, w) in got_curl.iter().zip(&want_curl) {
            if bw {
                assert_eq!(g.widen().to_bits(), w.widen().to_bits());
            } else {
                assert!((g.widen() - w.widen()).abs() <= tol * w.widen().abs().max(1.0));
            }
        }

        let surf_host = square_box(Cell2::Triangle, 2, 1)
            .mapped(3, |x| vec![x[0], x[1], 0.25 * (x[0] + 2.0 * x[1])]);
        let surf: Mesh<F, D2, D3> = surf_host.build(client).unwrap();
        let l2 = ElementFamily {
            family: Family::Lagrange,
            degree: 1,
            variant: Variant::Nodal(NodeFamily::Gll),
            map: Some(tetraloma_element::MapType::L2Piola),
        };
        let surf_space = FunctionSpace::new(&surf, l2, Continuity::Discontinuous, &[]).unwrap();
        let surf_rule = QuadRule::for_grid(&surf, 2).unwrap();
        let surf_vals: Vec<F> = (0..surf_space.index_map().num_local())
            .map(|d| F::narrow(1.0 + (d % 11) as f64 / 16.0))
            .collect();
        let surf_buf = DeviceBuffer::from_host(client, &surf_vals).unwrap();
        let eval_surf = EvalBench::new(&surf_space, &surf_buf, 1, &surf_rule, Op::Value).unwrap();
        let mut out_surf = eval_surf.alloc_zeroed_output().unwrap();
        let (res, plans) = record_plans(|| eval_surf.run_into(&mut out_surf));
        res.unwrap();
        assert!(!plans.is_empty());
        assert!(plans.iter().all(|(k, _)| *k == KernelKind::FunctionEval));
        let gf_surf =
            GridFunction::<_, F>::from_coefficients(&surf_space, surf_buf.share()).unwrap();
        let want_surf = gf_surf
            .evaluate(&surf_rule, Op::Value)
            .unwrap()
            .to_host_cell_major(0)
            .unwrap();
        let got_surf = out_surf.to_host_cell_major(0).unwrap();
        assert_eq!(got_surf.len(), want_surf.len());
        for (g, w) in got_surf.iter().zip(&want_surf) {
            if bw {
                assert_eq!(g.widen().to_bits(), w.widen().to_bits());
            } else {
                assert!((g.widen() - w.widen()).abs() <= tol * w.widen().abs().max(1.0));
            }
        }

        // Error paths: bad parts, length mismatches, mismatched pre-allocated E-vectors and
        // aliased input/output buffers.
        assert!(BenchEVector::uninit(&space, 0).is_err());
        assert!(BenchEVector::uninit(&space, 3).is_err());
        assert!(gather(&space, &real_buf, 0).is_err());
        assert!(gather(&space, &real_buf, 3).is_err());
        assert!(gather_into(&space, &real_buf, &mut pre_cx).is_err());
        assert!(EvalBench::new(&space, &real_buf, 2, &rule, Op::Value).is_err());
        let mut short = DeviceBuffer::<F>::zeros(client, 1).unwrap();
        assert!(matches!(
            gather(&space, &short, 1),
            Err(GridError::LengthMismatch { .. })
        ));
        assert!(matches!(
            gather_into(&space, &short, &mut pre_ev),
            Err(GridError::LengthMismatch { .. })
        ));
        let p1 = ElementFamily {
            family: Family::Lagrange,
            degree: 1,
            variant: Variant::Nodal(NodeFamily::Gll),
            map: None,
        };
        let p1_space = FunctionSpace::new(&tri, p1, Continuity::Continuous, &[]).unwrap();
        let mut p1_ev = BenchEVector::uninit(&p1_space, 1).unwrap();
        assert!(gather_into(&space, &real_buf, &mut p1_ev).is_err());
        assert!(accumulate_into(&space, &e_vec, &mut short).is_err());

        // Equal-length DG interval (16 cells × 2 DOFs = 32 scalars in both L-vector and E-vector):
        // passing a shared view of an output chunk as `coefficients` must be rejected.
        let dg_mesh: Mesh<F, D1, D1> = interval_box(16, 1).build(client).unwrap();
        let dg_space = FunctionSpace::new(&dg_mesh, p1, Continuity::Discontinuous, &[]).unwrap();
        let mut dg_ev = BenchEVector::uninit(&dg_space, 1).unwrap();
        assert_eq!(
            dg_ev.block(0)[0].data.len(),
            dg_space.index_map().num_local()
        );
        let aliased = dg_ev.block(0)[0].data.share();
        assert!(matches!(
            gather_into(&dg_space, &aliased, &mut dg_ev),
            Err(GridError::SpaceMismatch(_))
        ));
    }

    #[test]
    fn bench_hooks_run_every_m15_family() {
        let client = test_client();
        run_all_families::<f32>(&client);
        if check_precision::<f64>(&client).is_ok() {
            run_all_families::<f64>(&client);
        }
    }

    #[test]
    fn bench_guards_reject_mixed_backend_and_foreign_server_buffers() {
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
        let rule = QuadRule::for_grid(&mesh, 2).unwrap();
        let n_scalars = space.index_map().num_local() * space.block_size();
        let coeffs = DeviceBuffer::<f32>::zeros(&cubecl, n_scalars).unwrap();
        let mut l_vec = DeviceBuffer::<f32>::zeros(&cubecl, n_scalars).unwrap();
        let mut ev_ok = BenchEVector::uninit(&space, 1).unwrap();
        let num_cells = mesh.cell_blocks()[0].index_map.num_local();
        let ev_chunk_len = ev_ok.block(0)[0].data.len();

        // Native-client buffers (for mixed-backend checks) and foreign-CubeCL buffers/E-vectors.
        let native_mesh: Mesh<f32, D2, D2> =
            square_box(Cell2::Triangle, 1, 1).build(&native).unwrap();
        let native_rule = QuadRule::for_grid(&native_mesh, 2).unwrap();
        let native_coeffs = DeviceBuffer::<f32>::zeros(&native, n_scalars).unwrap();
        let mut native_lvec = DeviceBuffer::<f32>::zeros(&native, n_scalars).unwrap();
        let mut native_ev = BenchEVector {
            inner: FunctionEVector {
                blocks: vec![vec![QuadChunk {
                    first_cell: 0,
                    num_cells,
                    data: DeviceBuffer::<f32>::zeros(&native, ev_chunk_len).unwrap(),
                }]],
            },
            parts: 1,
        };

        let foreign_rule = with_properties(cubecl.properties().clone(), || {
            QuadRule::<f32, D2>::gauss(&foreign, &[Cell2::Triangle], 2).unwrap()
        });
        let foreign_coeffs = DeviceBuffer::<f32>::zeros(&foreign, n_scalars).unwrap();
        let mut foreign_lvec = DeviceBuffer::<f32>::zeros(&foreign, n_scalars).unwrap();
        let mut foreign_ev = BenchEVector {
            inner: FunctionEVector {
                blocks: vec![vec![QuadChunk {
                    first_cell: 0,
                    num_cells,
                    data: DeviceBuffer::<f32>::zeros(&foreign, ev_chunk_len).unwrap(),
                }]],
            },
            parts: 1,
        };

        let assert_clean_err =
            |f: &mut dyn FnMut() -> Result<()>, check: fn(&GridError) -> bool, label: &str| {
                let ((res, counts), ran) =
                    crate::policy::hook::recording(|| record_backend_launches(f));
                let err = res.expect_err(label);
                assert!(check(&err), "{label}: unexpected error {err:?}");
                assert!(ran.is_empty(), "{label}: recorded strategies {ran:?}");
                assert_eq!((counts.native, counts.cubecl), (0, 0), "{label}");
            };

        // gather & gather_into input/output guards.
        assert_clean_err(
            &mut || gather(&space, &native_coeffs, 1).map(|_| ()),
            |e| matches!(e, GridError::BackendMismatch),
            "gather native coeffs",
        );
        assert_clean_err(
            &mut || gather(&space, &foreign_coeffs, 1).map(|_| ()),
            |e| matches!(e, GridError::SpaceMismatch(_)),
            "gather foreign coeffs",
        );
        assert_clean_err(
            &mut || gather_into(&space, &native_coeffs, &mut ev_ok),
            |e| matches!(e, GridError::BackendMismatch),
            "gather_into native coeffs",
        );
        assert_clean_err(
            &mut || gather_into(&space, &foreign_coeffs, &mut ev_ok),
            |e| matches!(e, GridError::SpaceMismatch(_)),
            "gather_into foreign coeffs",
        );
        assert_clean_err(
            &mut || gather_into(&space, &coeffs, &mut native_ev),
            |e| matches!(e, GridError::BackendMismatch),
            "gather_into native output",
        );
        assert_clean_err(
            &mut || gather_into(&space, &coeffs, &mut foreign_ev),
            |e| matches!(e, GridError::SpaceMismatch(_)),
            "gather_into foreign output",
        );

        // dof_transform input guards.
        assert_clean_err(
            &mut || dof_transform(&space, &mut native_ev),
            |e| matches!(e, GridError::BackendMismatch),
            "dof_transform native e_vec",
        );
        assert_clean_err(
            &mut || dof_transform(&space, &mut foreign_ev),
            |e| matches!(e, GridError::Server(ServerError::ForeignHandle { .. })),
            "dof_transform foreign e_vec",
        );

        // accumulate_into input & output guards.
        assert_clean_err(
            &mut || accumulate_into(&space, &ev_ok, &mut native_lvec),
            |e| matches!(e, GridError::BackendMismatch),
            "accumulate_into native l_vec",
        );
        assert_clean_err(
            &mut || accumulate_into(&space, &ev_ok, &mut foreign_lvec),
            |e| matches!(e, GridError::Server(ServerError::ForeignHandle { .. })),
            "accumulate_into foreign l_vec",
        );
        assert_clean_err(
            &mut || accumulate_into(&space, &native_ev, &mut l_vec),
            |e| matches!(e, GridError::BackendMismatch),
            "accumulate_into native e_vec",
        );
        assert_clean_err(
            &mut || accumulate_into(&space, &foreign_ev, &mut l_vec),
            |e| matches!(e, GridError::Server(ServerError::ForeignHandle { .. })),
            "accumulate_into foreign e_vec",
        );

        // EvalBench::new coefficient & point-set guards.
        assert_clean_err(
            &mut || EvalBench::new(&space, &native_coeffs, 1, &rule, Op::Value).map(|_| ()),
            |e| matches!(e, GridError::BackendMismatch),
            "EvalBench::new native coeffs",
        );
        assert_clean_err(
            &mut || EvalBench::new(&space, &foreign_coeffs, 1, &rule, Op::Value).map(|_| ()),
            |e| matches!(e, GridError::Server(ServerError::ForeignHandle { .. })),
            "EvalBench::new foreign coeffs",
        );
        assert_clean_err(
            &mut || EvalBench::new(&space, &coeffs, 1, &native_rule, Op::Value).map(|_| ()),
            |e| matches!(e, GridError::BackendMismatch),
            "EvalBench::new native rule",
        );
        assert_clean_err(
            &mut || EvalBench::new(&space, &coeffs, 1, &foreign_rule, Op::Value).map(|_| ()),
            |e| matches!(e, GridError::SpaceMismatch(_)),
            "EvalBench::new foreign rule",
        );

        // EvalBench::run_into shape & output buffer guards.
        let bench = EvalBench::new(&space, &coeffs, 1, &rule, Op::Value).unwrap();
        let mut wrong_comps = FunctionFields::<f32>::uninit(&mesh, &rule, 1).unwrap();
        assert_clean_err(
            &mut || bench.run_into(&mut wrong_comps),
            |e| matches!(e, GridError::SpaceMismatch(_)),
            "EvalBench::run_into wrong components",
        );
        let mut native_out = bench.alloc_output().unwrap();
        let chunk_len = native_out.block(0)[0].data.len();
        native_out.block_mut(0)[0].data = DeviceBuffer::<f32>::zeros(&native, chunk_len).unwrap();
        assert_clean_err(
            &mut || bench.run_into(&mut native_out),
            |e| matches!(e, GridError::BackendMismatch),
            "EvalBench::run_into native output chunk",
        );
        let mut foreign_out = bench.alloc_output().unwrap();
        foreign_out.block_mut(0)[0].data = DeviceBuffer::<f32>::zeros(&foreign, chunk_len).unwrap();
        assert_clean_err(
            &mut || bench.run_into(&mut foreign_out),
            |e| matches!(e, GridError::Server(ServerError::ForeignHandle { .. })),
            "EvalBench::run_into foreign output chunk",
        );

        // Reverse mixed-backend direction: an empty native FunctionSpace rejects CubeCL inputs.
        let empty_native_mesh: Mesh<f32, D2, D2> = square_box(Cell2::Triangle, 1, 1)
            .first_cells(0)
            .build(&native)
            .unwrap();
        let empty_native_space = FunctionSpace::geometry(&empty_native_mesh).unwrap();
        let empty_native_rule = QuadRule::for_grid(&empty_native_mesh, 2).unwrap();
        let empty_native_coeffs = DeviceBuffer::<f32>::zeros(&native, 0).unwrap();
        let mut empty_native_lvec = DeviceBuffer::<f32>::zeros(&native, 0).unwrap();
        let mut empty_native_ev = BenchEVector::uninit(&empty_native_space, 1).unwrap();
        let empty_cubecl_coeffs = DeviceBuffer::<f32>::zeros(&cubecl, 0).unwrap();
        let mut empty_cubecl_lvec = DeviceBuffer::<f32>::zeros(&cubecl, 0).unwrap();
        let mut cubecl_ev_nonempty = BenchEVector::uninit(&space, 1).unwrap();
        assert_clean_err(
            &mut || gather(&empty_native_space, &empty_cubecl_coeffs, 1).map(|_| ()),
            |e| matches!(e, GridError::BackendMismatch),
            "native gather cubecl coeffs",
        );
        assert_clean_err(
            &mut || {
                gather_into(
                    &empty_native_space,
                    &empty_cubecl_coeffs,
                    &mut empty_native_ev,
                )
            },
            |e| matches!(e, GridError::BackendMismatch),
            "native gather_into cubecl coeffs",
        );
        assert_clean_err(
            &mut || {
                gather_into(
                    &empty_native_space,
                    &empty_native_coeffs,
                    &mut cubecl_ev_nonempty,
                )
            },
            |e| matches!(e, GridError::BackendMismatch),
            "native gather_into cubecl output",
        );
        assert_clean_err(
            &mut || dof_transform(&empty_native_space, &mut cubecl_ev_nonempty),
            |e| matches!(e, GridError::BackendMismatch),
            "native dof_transform cubecl e_vec",
        );
        assert_clean_err(
            &mut || {
                accumulate_into(
                    &empty_native_space,
                    &empty_native_ev,
                    &mut empty_cubecl_lvec,
                )
            },
            |e| matches!(e, GridError::BackendMismatch),
            "native accumulate_into cubecl l_vec",
        );
        assert_clean_err(
            &mut || {
                accumulate_into(
                    &empty_native_space,
                    &cubecl_ev_nonempty,
                    &mut empty_native_lvec,
                )
            },
            |e| matches!(e, GridError::BackendMismatch),
            "native accumulate_into cubecl e_vec",
        );
        assert_clean_err(
            &mut || {
                EvalBench::new(
                    &empty_native_space,
                    &empty_cubecl_coeffs,
                    1,
                    &empty_native_rule,
                    Op::Value,
                )
                .map(|_| ())
            },
            |e| matches!(e, GridError::BackendMismatch),
            "native EvalBench::new cubecl coeffs",
        );
        assert_clean_err(
            &mut || {
                EvalBench::new(
                    &empty_native_space,
                    &empty_native_coeffs,
                    1,
                    &rule,
                    Op::Value,
                )
                .map(|_| ())
            },
            |e| matches!(e, GridError::BackendMismatch),
            "native EvalBench::new cubecl rule",
        );
    }

    #[test]
    fn eval_bench_validates_custom_grid_flags_and_block_count() {
        use std::cell::Cell;
        use tetraloma::{CommDyn, CoordinateElement, GhostMode, MeshBuilder};
        use tetraloma_device::testing::{foreign_client, record_backend_launches};
        use tetraloma_device::{DeviceStrided, ServerError};
        use tetraloma_geometry::{DeviceGrid, EVector, GeometryBlock};
        use tetraloma_parallel::IndexMap;
        use tetraloma_testing::cubecl_reference_client;
        use tetraloma_topology::{CellBlock, ConnKey, Connectivity, EntityBlock};

        struct BenchFlagGrid {
            mesh: Mesh<f32, D2, D3>,
            ok_blocks: Vec<CellBlock<D2>>,
            alt_blocks: Vec<CellBlock<D2>>,
            mode: Cell<u8>, // 0: ok, 1: alt, 2: empty
        }
        impl BenchFlagGrid {
            fn new(client: &Client, alt_flags: DeviceBuffer<u32>) -> Self {
                let elem = CoordinateElement {
                    cell: Cell2::Triangle,
                    degree: 1,
                    family: NodeFamily::Equispaced,
                };
                let mut mesh = MeshBuilder::new(client)
                    .nodes(&[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0], None)
                    .cell_block(elem, &[0, 1, 2], None)
                    .ghosts(GhostMode::None)
                    .build()
                    .unwrap();
                mesh.create_entities(1).unwrap();
                let cb = &mesh.cell_blocks()[0];
                let make_cb = |flags| {
                    vec![CellBlock::new(
                        cb.cell,
                        cb.index_map.clone(),
                        DeviceStrided {
                            data: cb.vertices.data.share(),
                            stride: cb.vertices.stride,
                        },
                        cb.origin_ids.share(),
                        flags,
                    )]
                };
                Self {
                    ok_blocks: make_cb(cb.flags.share()),
                    alt_blocks: make_cb(alt_flags),
                    mesh,
                    mode: Cell::new(0),
                }
            }
        }
        impl DeviceGrid for BenchFlagGrid {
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
                match self.mode.get() {
                    0 => &self.ok_blocks,
                    1 => &self.alt_blocks,
                    _ => &[],
                }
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

        // Short flags on codimension-1 surface (shape check runs before client check and dispatch).
        let short_grid =
            BenchFlagGrid::new(&cube, DeviceBuffer::<u32>::zeros(&foreign, 0).unwrap());
        let space = FunctionSpace::new(&short_grid, rt1, Continuity::Continuous, &[]).unwrap();
        let coeffs = DeviceBuffer::<f32>::zeros(&cube, space.index_map().num_local()).unwrap();
        let rule = QuadRule::for_grid(&short_grid, 1).unwrap();
        short_grid.mode.set(1);
        let (res, counts) =
            record_backend_launches(|| EvalBench::new(&space, &coeffs, 1, &rule, Op::Value).err());
        assert!(matches!(res, Some(GridError::SpaceMismatch(_))), "{res:?}");
        assert_eq!((counts.native, counts.cubecl), (0, 0));

        // Mismatched backend and foreign server flags in `EvalBench::new` and `EvalBench::run_into`,
        // plus shrunk `cell_blocks()` in `run_into`.
        for (other, is_foreign) in [(&native, false), (&foreign, true)] {
            let grid = BenchFlagGrid::new(&cube, DeviceBuffer::<u32>::zeros(other, 1).unwrap());
            let space = FunctionSpace::new(&grid, rt1, Continuity::Continuous, &[]).unwrap();
            let coeffs = DeviceBuffer::<f32>::zeros(&cube, space.index_map().num_local()).unwrap();
            let rule = QuadRule::for_grid(&grid, 1).unwrap();

            grid.mode.set(1);
            let (err_new, counts) = record_backend_launches(|| {
                EvalBench::new(&space, &coeffs, 1, &rule, Op::Value).err()
            });
            if is_foreign {
                assert!(matches!(
                    err_new,
                    Some(GridError::Server(ServerError::ForeignHandle { .. }))
                ));
            } else {
                assert!(matches!(err_new, Some(GridError::BackendMismatch)));
            }
            assert_eq!((counts.native, counts.cubecl), (0, 0));

            grid.mode.set(0);
            let bench = EvalBench::new(&space, &coeffs, 1, &rule, Op::Value).unwrap();
            let mut out = bench.alloc_output().unwrap();
            grid.mode.set(1);
            let (err_run, counts) = record_backend_launches(|| bench.run_into(&mut out).err());
            if is_foreign {
                assert!(matches!(
                    err_run,
                    Some(GridError::Server(ServerError::ForeignHandle { .. }))
                ));
            } else {
                assert!(matches!(err_run, Some(GridError::BackendMismatch)));
            }
            assert_eq!((counts.native, counts.cubecl), (0, 0));

            grid.mode.set(2);
            let (err_len, counts) = record_backend_launches(|| bench.run_into(&mut out).err());
            assert!(matches!(err_len, Some(GridError::SpaceMismatch(_))));
            assert_eq!((counts.native, counts.cubecl), (0, 0));
        }
    }

    #[test]
    fn eval_bench_validates_custom_grid_geom_perm_and_cell_count() {
        use std::cell::Cell;
        use tetraloma::{CommDyn, CoordinateElement, GhostMode, MeshBuilder};
        use tetraloma_device::testing::{foreign_client, record_backend_launches};
        use tetraloma_device::{DeviceStrided, ServerError};
        use tetraloma_geometry::{DeviceGrid, EVector, GeometryBlock};
        use tetraloma_parallel::{IndexMap, Serial};
        use tetraloma_testing::cubecl_reference_client;
        use tetraloma_topology::{CellBlock, ConnKey, Connectivity, EntityBlock};

        struct TetBenchGrid {
            mesh: Mesh<f32, D3, D3>,
            alt_nodes: DeviceBuffer<f32>,
            alt_geom_block: GeometryBlock<D3>,
            alt_perm: DeviceBuffer<u32>,
            short_perm: DeviceBuffer<u32>,
            nodes_mode: Cell<u8>,  // 0: ok, 1: alt
            dofmap_mode: Cell<u8>, // 0: ok, 1: alt
            perm_mode: Cell<u8>,   // 0: ok, 1: alt, 2: missing, 3: short
            perm_reads: Cell<usize>,
        }
        impl TetBenchGrid {
            fn new(client: &Client, other: &Client, foreign: &Client) -> Self {
                let elem = CoordinateElement {
                    cell: Cell3::Tetrahedron,
                    degree: 1,
                    family: NodeFamily::Equispaced,
                };
                let mut mesh = MeshBuilder::new(client)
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
                let alt_nodes =
                    DeviceBuffer::from_host(other, &mesh.nodes().to_host().unwrap()).unwrap();
                let gb = mesh.geometry_block(0);
                let alt_geom_block = GeometryBlock {
                    element: gb.element,
                    dofmap: DeviceStrided {
                        data: DeviceBuffer::from_host(other, &gb.dofmap.data.to_host().unwrap())
                            .unwrap(),
                        stride: gb.dofmap.stride,
                    },
                };
                let alt_perm = DeviceBuffer::from_host(
                    other,
                    &mesh.permutation_info(0).unwrap().to_host().unwrap(),
                )
                .unwrap();
                let short_perm = DeviceBuffer::<u32>::uninit(foreign, 0).unwrap();
                Self {
                    mesh,
                    alt_nodes,
                    alt_geom_block,
                    alt_perm,
                    short_perm,
                    nodes_mode: Cell::new(0),
                    dofmap_mode: Cell::new(0),
                    perm_mode: Cell::new(0),
                    perm_reads: Cell::new(0),
                }
            }
        }
        impl DeviceGrid for TetBenchGrid {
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
                if self.dofmap_mode.get() == 1 {
                    &self.alt_geom_block
                } else {
                    self.mesh.geometry_block(b)
                }
            }
            fn nodes(&self) -> &DeviceBuffer<f32> {
                if self.nodes_mode.get() == 1 {
                    &self.alt_nodes
                } else {
                    self.mesh.nodes()
                }
            }
            fn origin(&self) -> [f64; 3] {
                self.mesh.origin()
            }
            fn evector(&self, b: usize) -> Result<&EVector<f32>> {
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
            fn entity_blocks(&self, d: usize) -> Result<&[EntityBlock]> {
                self.mesh.entity_blocks(d)
            }
            fn connectivity(&self, key: ConnKey) -> Result<&Connectivity> {
                self.mesh.connectivity(key)
            }
            fn permutation_info(&self, b: usize) -> Option<&DeviceBuffer<u32>> {
                self.perm_reads.set(self.perm_reads.get() + 1);
                match self.perm_mode.get() {
                    0 => self.mesh.permutation_info(b),
                    1 => Some(&self.alt_perm),
                    2 => None,
                    _ => Some(&self.short_perm),
                }
            }
        }

        let cube = cubecl_reference_client();
        let native = Client::cpu_with_threads(1).unwrap();
        let foreign = foreign_client();
        let n1curl2 = ElementFamily {
            family: Family::N1curl,
            degree: 2,
            variant: Variant::Legendre,
            map: None,
        };

        for (other, is_foreign) in [(&native, false), (&foreign, true)] {
            let grid = TetBenchGrid::new(&cube, other, &foreign);
            let space = FunctionSpace::new(&grid, n1curl2, Continuity::Continuous, &[]).unwrap();
            assert!(space.dofmap(0).dense_transforms);
            let coeffs = DeviceBuffer::<f32>::zeros(&cube, space.index_map().num_local()).unwrap();
            let rule = QuadRule::for_grid(&grid, 2).unwrap();

            // 1. Mismatched `nodes()` fails before gather, transform, or cache population.
            grid.nodes_mode.set(1);
            let (err, counts) = record_backend_launches(|| {
                EvalBench::new(&space, &coeffs, 1, &rule, Op::Value).err()
            });
            if is_foreign {
                assert!(matches!(
                    err,
                    Some(GridError::Server(ServerError::ForeignHandle { .. }))
                ));
            } else {
                assert!(matches!(err, Some(GridError::BackendMismatch)));
            }
            assert_eq!((counts.native, counts.cubecl), (0, 0));
            assert!(space.dense_transform_cache(0).get().is_none());
            grid.nodes_mode.set(0);

            // 2. Mismatched `dofmap.data` alone (with valid `nodes()`) fails upfront.
            grid.dofmap_mode.set(1);
            let (err, counts) = record_backend_launches(|| {
                EvalBench::new(&space, &coeffs, 1, &rule, Op::Value).err()
            });
            if is_foreign {
                assert!(matches!(
                    err,
                    Some(GridError::Server(ServerError::ForeignHandle { .. }))
                ));
            } else {
                assert!(matches!(err, Some(GridError::BackendMismatch)));
            }
            assert_eq!((counts.native, counts.cubecl), (0, 0));
            assert!(space.dense_transform_cache(0).get().is_none());
            grid.dofmap_mode.set(0);

            // 3. Swapped `permutation_info(0)` fails upfront on a single read.
            grid.perm_reads.set(0);
            grid.perm_mode.set(1);
            let (err, counts) = record_backend_launches(|| {
                EvalBench::new(&space, &coeffs, 1, &rule, Op::Value).err()
            });
            if is_foreign {
                assert!(matches!(
                    err,
                    Some(GridError::Server(ServerError::ForeignHandle { .. }))
                ));
            } else {
                assert!(matches!(err, Some(GridError::BackendMismatch)));
            }
            assert_eq!((counts.native, counts.cubecl), (0, 0));
            assert_eq!(grid.perm_reads.get(), 1);
            assert!(space.dense_transform_cache(0).get().is_none());

            // 4. Missing or short `permutation_info(0)` (even on foreign client) gives SpaceMismatch.
            for mode in [2u8, 3u8] {
                grid.perm_reads.set(0);
                grid.perm_mode.set(mode);
                let (err, counts) = record_backend_launches(|| {
                    EvalBench::new(&space, &coeffs, 1, &rule, Op::Value).err()
                });
                assert!(matches!(err, Some(GridError::SpaceMismatch(_))), "{err:?}");
                assert_eq!((counts.native, counts.cubecl), (0, 0));
                assert_eq!(grid.perm_reads.get(), 1);
                assert!(space.dense_transform_cache(0).get().is_none());
            }
            grid.perm_mode.set(0);
        }

        // Part B (F2): Shrinking `cb.index_map.num_local()` and `cb.flags` on a later block
        // after `EvalBench::new` must reject upfront in `run_into` without dispatching block 0.
        struct MixedSurfaceBenchGrid {
            mesh: Mesh<f32, D2, D3>,
            ok_blocks: Vec<CellBlock<D2>>,
            shrunk_blocks: Vec<CellBlock<D2>>,
            shrunk: Cell<bool>,
        }
        impl MixedSurfaceBenchGrid {
            fn new(client: &Client) -> Self {
                let tri = CoordinateElement {
                    cell: Cell2::Triangle,
                    degree: 1,
                    family: NodeFamily::Equispaced,
                };
                let quad = CoordinateElement {
                    cell: Cell2::Quadrilateral,
                    degree: 1,
                    family: NodeFamily::Equispaced,
                };
                let mut mesh = MeshBuilder::new(client)
                    .nodes(
                        &[
                            0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 2.0, 0.0,
                            0.0, 2.0, 1.0, 0.0,
                        ],
                        None,
                    )
                    .cell_block(tri, &[0, 1, 2], None)
                    .cell_block(quad, &[1, 4, 3, 5], None)
                    .ghosts(GhostMode::None)
                    .build()
                    .unwrap();
                mesh.create_entities(1).unwrap();
                let clone_cb = |cb: &CellBlock<D2>| {
                    CellBlock::new(
                        cb.cell,
                        cb.index_map.clone(),
                        DeviceStrided {
                            data: cb.vertices.data.share(),
                            stride: cb.vertices.stride,
                        },
                        cb.origin_ids.share(),
                        cb.flags.share(),
                    )
                };
                let cb0 = &mesh.cell_blocks()[0];
                let cb1 = &mesh.cell_blocks()[1];
                let ok_blocks = vec![clone_cb(cb0), clone_cb(cb1)];
                let shrunk_cb1 = CellBlock::new(
                    cb1.cell,
                    IndexMap::new(&Serial, 0).unwrap(),
                    DeviceStrided {
                        data: DeviceBuffer::<u32>::zeros(client, 0).unwrap(),
                        stride: cb1.vertices.stride,
                    },
                    DeviceBuffer::<u32>::zeros(client, 0).unwrap(),
                    DeviceBuffer::<u32>::zeros(client, 0).unwrap(),
                );
                let shrunk_blocks = vec![clone_cb(cb0), shrunk_cb1];
                Self {
                    mesh,
                    ok_blocks,
                    shrunk_blocks,
                    shrunk: Cell::new(false),
                }
            }
        }
        impl DeviceGrid for MixedSurfaceBenchGrid {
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
                if self.shrunk.get() {
                    &self.shrunk_blocks
                } else {
                    &self.ok_blocks
                }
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
            fn evector(&self, b: usize) -> Result<&EVector<f32>> {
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
            fn entity_blocks(&self, d: usize) -> Result<&[EntityBlock]> {
                self.mesh.entity_blocks(d)
            }
            fn connectivity(&self, key: ConnKey) -> Result<&Connectivity> {
                self.mesh.connectivity(key)
            }
            fn permutation_info(&self, b: usize) -> Option<&DeviceBuffer<u32>> {
                self.mesh.permutation_info(b)
            }
        }

        let rt1 = ElementFamily {
            family: Family::RaviartThomas,
            degree: 1,
            variant: Variant::Legendre,
            map: None,
        };
        let mixed = MixedSurfaceBenchGrid::new(&cube);
        let space = FunctionSpace::new(&mixed, rt1, Continuity::Continuous, &[]).unwrap();
        let coeffs = DeviceBuffer::<f32>::zeros(&cube, space.index_map().num_local()).unwrap();
        let rule = QuadRule::for_grid(&mixed, 1).unwrap();
        let bench = EvalBench::new(&space, &coeffs, 1, &rule, Op::Value).unwrap();
        let mut out = bench.alloc_output().unwrap();
        mixed.shrunk.set(true);
        let (err, counts) = record_backend_launches(|| bench.run_into(&mut out).err());
        assert!(matches!(err, Some(GridError::SpaceMismatch(_))), "{err:?}");
        assert_eq!((counts.native, counts.cubecl), (0, 0));
    }
}
