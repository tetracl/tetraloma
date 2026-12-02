// Design: section 29, Listing F2; ADR-0071, ADR-0085. Stubbed in M14.T0b and implemented in M14.T5.
//! Internal L-vector ↔ E-vector gather (`FunctionGather`) and accumulation (`FunctionAccumulate`)
//! device kernels.

use tetraloma_device::{DeviceBuffer, Real};
use tetraloma_geometry::{DeviceGrid, QuadChunk};
use tetraloma_topology::Result;

use crate::FunctionSpace;

/// Chunked E-vector of a function space: one `Vec<QuadChunk<F>>` per cell block, with chunk layout
/// `[k][component][part][cell]` (cells fastest, padded to multiples of `VECTOR_PAD`).
#[allow(dead_code)] // implemented in M14.T5
pub(crate) struct FunctionEVector<F: Real> {
    pub(crate) blocks: Vec<Vec<QuadChunk<F>>>,
}

/// Gathers L-vector coefficients `[dof][component][part]` into a chunked E-vector, applying folded
/// `DofMap::signs` when present.
#[allow(dead_code)] // implemented in M14.T5
pub(crate) fn gather_to_evector<G: DeviceGrid>(
    _space: &FunctionSpace<'_, G>,
    _l_vec: &DeviceBuffer<G::F>,
    _parts: usize,
) -> Result<FunctionEVector<G::F>> {
    unimplemented!("pending M14.T5")
}

/// Accumulates a chunked E-vector back into an L-vector in ascending `(block, cell, slot)` order
/// per DOF, applying folded `DofMap::signs` when present.
#[allow(dead_code)] // implemented in M14.T5
pub(crate) fn accumulate_from_evector<G: DeviceGrid>(
    _space: &FunctionSpace<'_, G>,
    _e_vec: &FunctionEVector<G::F>,
    _parts: usize,
) -> Result<DeviceBuffer<G::F>> {
    unimplemented!("pending M14.T5")
}

#[cfg(test)]
mod tests {
    use cubecl::prelude::Client;
    use tetraloma::{Cell2, Cell3, D2, D3, Dim, EmbeddedIn, Mesh, NodeFamily, TopoDim};
    use tetraloma_device::{DeviceBuffer, Real, VECTOR_PAD, testing::with_properties};
    use tetraloma_element::{Family, Variant};
    use tetraloma_geometry::{DeviceGrid, QuadChunk};
    use tetraloma_testing::{
        TOL_F32, TOL_F64, cube_box, mixed_box, mixed_surface, square_box, supports, test_client,
        with_permuted_vertices,
    };

    use super::{FunctionEVector, accumulate_from_evector, gather_to_evector};
    use crate::{Continuity, ElementFamily, FunctionSpace};

    fn ef(family: Family, degree: u32, variant: Variant) -> ElementFamily {
        ElementFamily {
            family,
            degree,
            variant,
            map: None,
        }
    }

    fn next_f64(seed: &mut u64) -> f64 {
        *seed = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = (*seed ^ (*seed >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        (((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
    }

    fn random_vec<F: Real>(len: usize, seed: &mut u64) -> Vec<F> {
        (0..len).map(|_| F::narrow(next_f64(seed))).collect()
    }

    fn fill_chunk_varying<F: Real>(
        ch: &mut QuadChunk<F>,
        b: usize,
        dim: usize,
        bs: usize,
        parts: usize,
    ) {
        let padded = ch.num_cells.next_multiple_of(VECTOR_PAD);
        let mut host = vec![F::narrow(123.0); dim * bs * parts * padded];
        const SCALES: [f64; 4] = [1.0e4, 1.0e-2, -1.0e4, 1.0e-1];
        for k in 0..dim {
            for comp in 0..bs {
                for part in 0..parts {
                    let row = ((k * bs + comp) * parts + part) * padded;
                    for c in 0..ch.num_cells {
                        let gc = ch.first_cell + c;
                        let mut s = ((b as u64 + 1) << 40)
                            ^ ((gc as u64 + 1) << 20)
                            ^ ((k as u64) << 8)
                            ^ ((comp as u64) << 2)
                            ^ part as u64;
                        host[row + c] =
                            F::narrow(next_f64(&mut s) * SCALES[(gc + k + comp + part) & 3]);
                    }
                }
            }
        }
        ch.data.write_host(&host).unwrap();
    }

    fn acc_inner(acc: &mut (f64, f64, f64, f64), ar: f64, ai: f64, br: f64, bi: f64) {
        acc.0 += ar * br + ai * bi;
        acc.1 += ai * br - ar * bi;
        acc.2 += ar * ar + ai * ai;
        acc.3 += br * br + bi * bi;
    }

    fn check_adjoint<F: Real, TD: TopoDim + EmbeddedIn<GD>, GD: Dim>(
        space: &FunctionSpace<'_, Mesh<F, TD, GD>>,
        parts: usize,
        seed: &mut u64,
        what: &str,
    ) {
        let (client, bs, n_dofs) = (
            space.grid().client(),
            space.block_size(),
            space.index_map().num_local(),
        );
        let tol = if size_of::<F>() == 4 {
            TOL_F32
        } else {
            TOL_F64
        };
        let u_host = random_vec::<F>(n_dofs * bs * parts, seed);
        let gu = gather_to_evector(
            space,
            &DeviceBuffer::from_host(client, &u_host).unwrap(),
            parts,
        )
        .unwrap();

        let (mut e_blocks, mut e_hosts) = (Vec::new(), Vec::new());
        for (b, chunks) in gu.blocks.iter().enumerate() {
            let dim = space.dofmap(b).element.dim();
            let (mut bc, mut bh) = (Vec::new(), Vec::new());
            for ch in chunks {
                let padded = ch.num_cells.next_multiple_of(VECTOR_PAD);
                assert_eq!(ch.data.len(), dim * bs * parts * padded, "{what}");
                let mut host = vec![F::narrow(123.0); ch.data.len()];
                for r in 0..dim * bs * parts {
                    for c in 0..ch.num_cells {
                        host[r * padded + c] = F::narrow(next_f64(seed));
                    }
                }
                bc.push(QuadChunk {
                    first_cell: ch.first_cell,
                    num_cells: ch.num_cells,
                    data: DeviceBuffer::from_host(client, &host).unwrap(),
                });
                bh.push(host);
            }
            e_blocks.push(bc);
            e_hosts.push(bh);
        }
        let gte = accumulate_from_evector(space, &FunctionEVector { blocks: e_blocks }, parts)
            .unwrap()
            .to_host()
            .unwrap();
        assert_eq!(gte.len(), u_host.len(), "{what}");

        let (mut lhs, mut rhs) = ((0.0, 0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 0.0));
        for (b, (gch, ech)) in gu.blocks.iter().zip(&e_hosts).enumerate() {
            let dm = space.dofmap(b);
            let dim = dm.element.dim();
            let (dofs, ds) = (dm.dofs.data.to_host().unwrap(), dm.dofs.stride as usize);
            let signs = dm
                .signs
                .as_ref()
                .map(|s| (s.stride as usize, s.data.to_host().unwrap()));
            for (ch, eh) in gch.iter().zip(ech) {
                let (gh, padded) = (
                    ch.data.to_host().unwrap(),
                    ch.num_cells.next_multiple_of(VECTOR_PAD),
                );
                for k in 0..dim {
                    for comp in 0..bs {
                        let kc = k * bs + comp;
                        for c in 0..ch.num_cells {
                            let gc = ch.first_cell + c;
                            let dof = dofs[gc * ds + k] as usize;
                            let neg = signs.as_ref().is_some_and(|(ss, sd)| {
                                ((sd[gc * ss + k / 32] >> (k % 32)) & 1) != 0
                            });
                            let base = kc * parts * padded + c;
                            for part in 0..parts {
                                let raw = u_host[(dof * bs + comp) * parts + part].widen();
                                let want = if neg { -raw } else { raw };
                                let got = gh[base + part * padded].widen();
                                assert!(
                                    got.to_bits() == want.to_bits() || (got == 0.0 && want == 0.0),
                                    "{what} b={b} c={gc} k={k} comp={comp} part={part}: gathered {got} != {want}"
                                );
                            }
                            let (gi, ei) = if parts == 2 {
                                (gh[base + padded].widen(), eh[base + padded].widen())
                            } else {
                                (0.0, 0.0)
                            };
                            acc_inner(&mut lhs, gh[base].widen(), gi, eh[base].widen(), ei);
                        }
                    }
                }
            }
        }
        for i in 0..n_dofs * bs {
            let (ui, ti) = if parts == 2 {
                (u_host[i * 2 + 1].widen(), gte[i * 2 + 1].widen())
            } else {
                (0.0, 0.0)
            };
            acc_inner(
                &mut rhs,
                u_host[i * parts].widen(),
                ui,
                gte[i * parts].widen(),
                ti,
            );
        }
        let diff = (lhs.0 - rhs.0).hypot(lhs.1 - rhs.1);
        let bound =
            tol * (lhs.0.hypot(lhs.1) + lhs.2.sqrt() * lhs.3.sqrt() + rhs.2.sqrt() * rhs.3.sqrt());
        assert!(
            diff <= bound,
            "{what} parts={parts}: {diff:.3e} > {bound:.3e}"
        );
    }

    fn run_a10<F: Real>(client: &Client) {
        let mut seed = 0x51a7_2026u64;
        let eq = Variant::Nodal(NodeFamily::Equispaced);
        let mut tri: Mesh<F, D2, D2> =
            with_permuted_vertices(&square_box(Cell2::Triangle, 2, 1), 7)
                .build(client)
                .unwrap();
        tri.create_entities(1).unwrap();
        for (cont, lbl) in [
            (Continuity::Continuous, "tri_cg2"),
            (Continuity::Discontinuous, "tri_dg2"),
        ] {
            for shape in [&[][..], &[3][..]] {
                let sp =
                    FunctionSpace::new(&tri, ef(Family::Lagrange, 2, eq), cont, shape).unwrap();
                for parts in [1, 2] {
                    check_adjoint(&sp, parts, &mut seed, lbl);
                }
            }
        }
        for (fam, lbl) in [
            (Family::N1curl, "tri_n1curl2"),
            (Family::RaviartThomas, "tri_rt2"),
        ] {
            let sp = FunctionSpace::new(
                &tri,
                ef(fam, 2, Variant::Legendre),
                Continuity::Continuous,
                &[],
            )
            .unwrap();
            assert!(sp.dofmap(0).signs.is_some(), "{lbl}: expected signs");
            for parts in [1, 2] {
                check_adjoint(&sp, parts, &mut seed, lbl);
            }
        }
        let mut tet: Mesh<F, D3, D3> =
            with_permuted_vertices(&cube_box(Cell3::Tetrahedron, 2, 1), 13)
                .build(client)
                .unwrap();
        tet.create_entities(1).unwrap();
        tet.create_entities(2).unwrap();
        for (fam, lbl) in [
            (Family::N1curl, "tet_n1curl2"),
            (Family::RaviartThomas, "tet_rt2"),
        ] {
            let sp = FunctionSpace::new(
                &tet,
                ef(fam, 2, Variant::Legendre),
                Continuity::Continuous,
                &[],
            )
            .unwrap();
            assert!(
                sp.dofmap(0).dense_transforms,
                "{lbl}: expected dense_transforms"
            );
            for parts in [1, 2] {
                check_adjoint(&sp, parts, &mut seed, lbl);
            }
        }
        let mut mixed: Mesh<F, D3, D3> = with_permuted_vertices(&mixed_box(2, 1), 19)
            .build(client)
            .unwrap();
        mixed.create_entities(1).unwrap();
        mixed.create_entities(2).unwrap();
        for shape in [&[][..], &[3][..]] {
            let sp = FunctionSpace::new(
                &mixed,
                ef(Family::Lagrange, 2, eq),
                Continuity::Continuous,
                shape,
            )
            .unwrap();
            for parts in [1, 2] {
                check_adjoint(&sp, parts, &mut seed, "mixed_cg2");
            }
        }
        let dg = FunctionSpace::new(
            &mixed,
            ef(Family::Lagrange, 2, eq),
            Continuity::Discontinuous,
            &[],
        )
        .unwrap();
        check_adjoint(&dg, 1, &mut seed, "mixed_dg2");
        let geom = FunctionSpace::geometry(&mixed).unwrap();
        for parts in [1, 2] {
            check_adjoint(&geom, parts, &mut seed, "mixed_geometry");
        }
    }

    fn check_chunks_bitwise<F: Real, TD: TopoDim + EmbeddedIn<GD>, GD: Dim>(
        space: &FunctionSpace<'_, Mesh<F, TD, GD>>,
        parts: usize,
        what: &str,
    ) {
        let (client, bs, nb) = (
            space.grid().client(),
            space.block_size(),
            space.grid().cell_blocks().len(),
        );
        let max_dim = (0..nb)
            .map(|b| space.dofmap(b).element.dim())
            .max()
            .unwrap();
        let mut seed = 0x7c01_9911u64;
        let u_dev = DeviceBuffer::from_host(
            client,
            &random_vec::<F>(space.index_map().num_local() * bs * parts, &mut seed),
        )
        .unwrap();

        let mut one_e = gather_to_evector(space, &u_dev, parts).unwrap();
        assert!(
            one_e.blocks.iter().all(|c| c.len() == 1),
            "{what}: expected 1 chunk"
        );
        let mut props = client.properties().clone();
        props.memory.max_page_size = (VECTOR_PAD * max_dim * bs * parts * size_of::<F>()) as u64;
        let mut seven_e =
            with_properties(props, || gather_to_evector(space, &u_dev, parts).unwrap());
        assert!(
            seven_e.blocks.iter().all(|c| c.len() == 7),
            "{what}: expected 7 chunks"
        );

        let cmp = |a: &[F], b: &[F], ctx: &str| {
            assert_eq!(a.len(), b.len(), "{ctx}");
            for (i, (x, y)) in a.iter().zip(b).enumerate() {
                assert_eq!(x.widen().to_bits(), y.widen().to_bits(), "{ctx} [{i}]");
            }
        };
        let one_a = accumulate_from_evector(space, &one_e, parts)
            .unwrap()
            .to_host()
            .unwrap();
        let sev_a = accumulate_from_evector(space, &seven_e, parts)
            .unwrap()
            .to_host()
            .unwrap();
        cmp(&sev_a, &one_a, what);

        // Cell-varying wide-dynamic-range E-vector to make floating-point summation order strict.
        for b in 0..nb {
            let dim = space.dofmap(b).element.dim();
            for ch in &mut one_e.blocks[b] {
                fill_chunk_varying(ch, b, dim, bs, parts);
            }
            for ch in &mut seven_e.blocks[b] {
                fill_chunk_varying(ch, b, dim, bs, parts);
            }
        }
        let one_v = accumulate_from_evector(space, &one_e, parts)
            .unwrap()
            .to_host()
            .unwrap();
        let sev_v = accumulate_from_evector(space, &seven_e, parts)
            .unwrap()
            .to_host()
            .unwrap();
        cmp(&sev_v, &one_v, what);
    }

    fn run_a11<F: Real>(client: &Client) {
        let eq = Variant::Nodal(NodeFamily::Equispaced);
        let mut tri: Mesh<F, D2, D2> =
            with_permuted_vertices(&square_box(Cell2::Triangle, 7, 1), 42)
                .build(client)
                .unwrap();
        tri.create_entities(1).unwrap();
        let cg = FunctionSpace::new(
            &tri,
            ef(Family::Lagrange, 2, eq),
            Continuity::Continuous,
            &[],
        )
        .unwrap();
        let n1 = FunctionSpace::new(
            &tri,
            ef(Family::N1curl, 2, Variant::Legendre),
            Continuity::Continuous,
            &[],
        )
        .unwrap();
        assert!(n1.dofmap(0).signs.is_some(), "n1curl2: expected signs");

        let mut mixed: Mesh<F, D2, D3> =
            with_permuted_vertices(&mixed_surface(3, 1).first_cells(98), 55)
                .build(client)
                .unwrap();
        mixed.create_entities(1).unwrap();
        let mixed_cg = FunctionSpace::new(
            &mixed,
            ef(Family::Lagrange, 2, eq),
            Continuity::Continuous,
            &[],
        )
        .unwrap();
        for parts in [1, 2] {
            check_chunks_bitwise(&cg, parts, "tri_cg2");
            check_chunks_bitwise(&n1, parts, "tri_n1curl2");
            check_chunks_bitwise(&mixed_cg, parts, "mixed_surface_cg2");
        }
    }

    /// M14 A10: gather followed by accumulation satisfies `<Gu, e> = <u, G^T e>` to 10^-12 in f64
    /// and 10^-5 in f32.
    #[test]
    #[ignore = "pending M14.T5"]
    fn gather_accumulate_adjoint_identity() {
        let client = test_client();
        run_a10::<f32>(&client);
        if supports::<f64>(&client) {
            run_a10::<f64>(&client);
        }
    }

    /// M14 A11: accumulation is bitwise identical with 1 and 7 chunks.
    #[test]
    #[ignore = "pending M14.T5"]
    fn accumulate_is_bitwise_identical_with_1_and_7_chunks() {
        let client = test_client();
        run_a11::<f32>(&client);
        if supports::<f64>(&client) {
            run_a11::<f64>(&client);
        }
    }
}
