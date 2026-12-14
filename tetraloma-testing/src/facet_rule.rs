//! M13 acceptance A6: interior-facet point matching with `FacetQuadRule::new` and
//! `rule_permutation` on meshes with randomly permuted vertex orderings, generic over `Comm`.
//!
//! `tetraloma/tests/facet_rule_permutation.rs` runs [`check`] on [`ThreadComm`](crate::ThreadComm)
//! (1–4 ranks); `tetraloma-mpi-tests` runs it on `Mpi` (target `facet_rule_permutation`).

use tetraloma::{
    Cell3, Comm, CommExt, ConnKey, Connectivity, D2, D3, DeviceGrid, Dim, EmbeddedIn,
    FacetPointSet, FacetQuadRule, GhostMode, Mesh, NodeFamily, QuadratureType, Real, TopoDim,
    physical_points_block,
};
use tetraloma_device::Client;
use tetraloma_dims::CellType;
use tetraloma_refcell::{
    lagrange_points, num_sub_entities, permute_vertices, quadrature_rule, rule_permutation,
    sub_entities, tdim,
};

use crate::{HostMesh, TOL_F32, TOL_F64, supports};

/// Three asymmetric interior reference points per cell, for M13 A7 and A8 tests.
pub fn interior_points(cell: CellType) -> Vec<f64> {
    use CellType::*;
    match cell {
        Point => Vec::new(),
        Interval => vec![0.13, 0.47, 0.89],
        Triangle => vec![0.11, 0.17, 0.53, 0.23, 0.19, 0.61],
        Quadrilateral => vec![0.13, 0.29, 0.71, 0.37, 0.43, 0.83],
        Tetrahedron => vec![0.11, 0.17, 0.23, 0.41, 0.19, 0.13, 0.15, 0.37, 0.29],
        Hexahedron => vec![0.13, 0.29, 0.41, 0.71, 0.37, 0.19, 0.43, 0.83, 0.67],
        Prism => vec![0.11, 0.17, 0.23, 0.53, 0.23, 0.61, 0.19, 0.47, 0.83],
        Pyramid => vec![0.11, 0.17, 0.23, 0.31, 0.29, 0.41, 0.13, 0.19, 0.67],
    }
}

/// Every combinatorial vertex symmetry (1-skeleton automorphism) of `cell`, in gather order
/// (`perm[k]` is the original vertex moved to local slot `k`).
pub fn cell_symmetries(cell: CellType) -> Vec<Vec<usize>> {
    if cell == CellType::Hexahedron {
        let mut out = Vec::with_capacity(48);
        for ax in cell_symmetries(CellType::Triangle) {
            for f in 0..8usize {
                let p = (0..8)
                    .map(|v| {
                        let b = [v & 1, (v >> 1) & 1, (v >> 2) & 1];
                        (b[ax[0]] ^ (f & 1))
                            | ((b[ax[1]] ^ ((f >> 1) & 1)) << 1)
                            | ((b[ax[2]] ^ ((f >> 2) & 1)) << 2)
                    })
                    .collect();
                out.push(p);
            }
        }
        return out;
    }
    let nv = tetraloma_refcell::vertices(cell).len();
    let edges: Vec<_> = sub_entities(cell, 1)
        .iter()
        .map(|e| (e[0].min(e[1]), e[0].max(e[1])))
        .collect();
    let (mut cur, mut out) = ((0..nv).collect::<Vec<_>>(), Vec::new());
    collect_syms(&mut cur, 0, &edges, &mut out);
    out
}

fn collect_syms(cur: &mut [usize], i: usize, edges: &[(usize, usize)], out: &mut Vec<Vec<usize>>) {
    if i == cur.len() {
        if edges
            .iter()
            .all(|&(u, v)| edges.contains(&(cur[u].min(cur[v]), cur[u].max(cur[v]))))
        {
            out.push(cur.to_vec());
        }
        return;
    }
    for j in i..cur.len() {
        cur.swap(i, j);
        collect_syms(cur, i + 1, edges, out);
        cur.swap(i, j);
    }
}

fn block_node_symmetries(cell: CellType, degree: u32, family: NodeFamily) -> Vec<Vec<usize>> {
    let v_syms = cell_symmetries(cell);
    if degree == 1 {
        return v_syms;
    }
    let pts = lagrange_points(cell, degree, family).expect("lagrange_points");
    let td = tdim(cell);
    let rows: Vec<&[f64]> = pts.chunks_exact(td).collect();
    v_syms
        .into_iter()
        .map(|vp| {
            let mapped = permute_vertices(cell, &vp, &pts).expect("permute_vertices");
            mapped
                .chunks_exact(td)
                .map(|m| {
                    rows.iter()
                        .position(|q| q.iter().zip(m).all(|(a, b)| (a - b).abs() < 1e-12))
                        .expect("Lagrange node set invariant under cell symmetry")
                })
                .collect()
        })
        .collect()
}

/// Randomises origin ids and permutes each cell's local vertex (and higher-order node) order by a
/// combinatorial cell symmetry, preserving geometry at any degree `p >= 1`.
pub fn with_permuted_vertices(mesh: &HostMesh, mut s: u64) -> HostMesh {
    let mut out = mesh.with_shuffled_ids(s);
    for block in &mut out.blocks {
        let syms = block_node_symmetries(block.cell, block.degree, block.family);
        let nv = block.nodes_per_cell();
        let mut orig = vec![0u32; nv];
        for row in block.cells.chunks_exact_mut(nv) {
            orig.copy_from_slice(row);
            s = s.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = (s ^ (s >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            for (dst, &src) in row
                .iter_mut()
                .zip(&syms[(z ^ (z >> 31)) as usize % syms.len()])
            {
                *dst = orig[src];
            }
        }
    }
    out
}

/// Exact number of interior facets (facets shared by two cells) in a `HostMesh` of any degree
/// `p >= 1` (vertex nodes occupy slots `0..num_vertices` in A.5 order).
pub(crate) fn expected_interior_facets(host: &HostMesh, td: usize) -> u64 {
    let mut counts: std::collections::HashMap<Vec<u32>, usize> = std::collections::HashMap::new();
    for block in &host.blocks {
        let nv = block.nodes_per_cell();
        let facets = sub_entities(block.cell, td - 1);
        for row in block.cells.chunks_exact(nv) {
            for fv in facets {
                let mut key: Vec<u32> = fv.iter().map(|&v| row[v]).collect();
                key.sort_unstable();
                *counts.entry(key).or_insert(0) += 1;
            }
        }
    }
    counts.values().filter(|&&c| c == 2).count() as u64
}

/// One incident cell of a matched interior facet.
pub(crate) struct FacetSide<'a, F: Real, TD: TopoDim> {
    pub block: usize,
    pub cell: usize,
    pub cell_type: CellType,
    pub local_facet: usize,
    pub fps: &'a FacetPointSet<F, TD>,
    pub offset: usize,
    pub perm: Vec<u32>,
}

/// Cached host copies of facet downward/upward connectivity and cell orientation words for
/// iterating owned interior facets and matching symmetric facet quadrature points.
pub(crate) struct FacetTopology {
    down: Vec<(usize, Vec<u32>)>,
    up_off: Vec<u32>,
    up_idx: Vec<u32>,
    perms: Vec<Vec<u32>>,
    starts: Vec<usize>,
}

impl FacetTopology {
    pub(crate) fn of<F: Real, TD: TopoDim + EmbeddedIn<GD>, GD: Dim, C: Comm>(
        mesh: &Mesh<F, TD, GD, C>,
    ) -> Self {
        let (d, f) = (TD::N as u8, (TD::N - 1) as u8);
        let Connectivity::Downward(dr) = mesh.connectivity(ConnKey { from: d, to: f }).unwrap()
        else {
            unreachable!()
        };
        let down = dr
            .iter()
            .map(|s| (s.stride as usize, s.data.to_host().unwrap()))
            .collect();
        let Connectivity::Upward(uc) = mesh.connectivity(ConnKey { from: f, to: d }).unwrap()
        else {
            unreachable!()
        };
        let cbs = mesh.cell_blocks();
        let perms = (0..cbs.len())
            .map(|b| mesh.permutation_info(b).unwrap().to_host().unwrap())
            .collect();
        let starts = core::iter::once(0)
            .chain(cbs.iter().scan(0, |acc, cb| {
                *acc += cb.index_map.num_local();
                Some(*acc)
            }))
            .collect();
        Self {
            down,
            up_off: uc.offsets.to_host().unwrap(),
            up_idx: uc.indices.to_host().unwrap(),
            perms,
            starts,
        }
    }

    /// Visits every owned interior facet (`row.len() == 2`), asserting manifold incidence
    /// (`row.len() == 1 || row.len() == 2`) and matching facet point counts (`nq`), and returns
    /// the local count of owned interior facets.
    pub(crate) fn for_each_owned_interior<F, TD, GD, C>(
        &self,
        mesh: &Mesh<F, TD, GD, C>,
        name: &str,
        frule: &FacetQuadRule<F, TD>,
        degree: u32,
        mut visit: impl FnMut(usize, usize, FacetSide<'_, F, TD>, FacetSide<'_, F, TD>),
    ) -> u64
    where
        F: Real,
        TD: TopoDim + EmbeddedIn<GD>,
        GD: Dim,
        C: Comm,
    {
        let (td, cbs) = (TD::N, mesh.cell_blocks());
        let mut owned_interior = 0u64;
        for eb in mesh.entity_blocks(td - 1).unwrap() {
            let rrule = quadrature_rule(eb.cell, degree, QuadratureType::Default).unwrap();
            let nq = rrule.weights.len();
            for f_local in 0..eb.index_map.num_owned() {
                let f_flat = eb.offset as usize + f_local;
                let row =
                    &self.up_idx[self.up_off[f_flat] as usize..self.up_off[f_flat + 1] as usize];
                assert!(row.len() == 1 || row.len() == 2, "{name}: facet {f_flat}");
                if row.len() != 2 {
                    continue;
                }
                owned_interior += 1;
                let side = |cf: usize| {
                    let b = self.starts.partition_point(|&s| s <= cf) - 1;
                    let c = cf - self.starts[b];
                    let (st, ref data) = self.down[b];
                    let lf = data[c * st..(c + 1) * st]
                        .iter()
                        .position(|&x| x as usize == f_flat)
                        .unwrap();
                    let ct: CellType = cbs[b].cell.into();
                    let bits = if td == 2 {
                        (self.perms[b][c] >> lf) & 1
                    } else {
                        (self.perms[b][c] >> (num_sub_entities(ct, 1) + 3 * lf)) & 0b111
                    };
                    let perm = rule_permutation(eb.cell, &rrule, bits).unwrap();
                    let fps = frule.get(cbs[b].cell).unwrap();
                    let offset = fps.facet_offsets()[lf];
                    assert_eq!((fps.facet_offsets()[lf + 1] - offset, perm.len()), (nq, nq));
                    FacetSide {
                        block: b,
                        cell: c,
                        cell_type: ct,
                        local_facet: lf,
                        fps,
                        offset,
                        perm,
                    }
                };
                visit(f_flat, nq, side(row[0] as usize), side(row[1] as usize));
            }
        }
        owned_interior
    }
}

fn check_mesh<F: Real, TD: TopoDim + EmbeddedIn<GD>, GD: Dim, C: Comm>(
    comm: &C,
    client: &Client,
    name: &str,
    host: &HostMesh,
) {
    let tol = if size_of::<F>() == 4 {
        TOL_F32
    } else {
        TOL_F64
    };
    let mut mesh = host
        .chunk(comm.rank(), comm.size())
        .builder::<F, TD, GD>(client)
        .unwrap()
        .ghosts(GhostMode::SharedFacet)
        .build_on(comm.clone())
        .unwrap();
    let td = TD::N;
    mesh.create_entities(td - 1).unwrap();
    mesh.create_connectivity(td - 1, td).unwrap();

    let topo = FacetTopology::of(&mesh);
    let cbs = mesh.cell_blocks();
    let cell_types: Vec<TD::Cell> = cbs.iter().map(|b| b.cell).collect();

    for degree in [3u32, 5] {
        let frule =
            FacetQuadRule::<F, TD>::new(client, &cell_types, degree, QuadratureType::Default)
                .unwrap();
        let phys: Vec<_> = (0..cbs.len())
            .map(|b| {
                let pts = frule.get(cbs[b].cell).unwrap().points();
                physical_points_block(&mesh, b, pts)
                    .unwrap()
                    .to_host_cell_major()
                    .unwrap()
            })
            .collect();

        let owned_interior =
            topo.for_each_owned_interior(&mesh, name, &frule, degree, |f_flat, nq, s0, s1| {
                let (n0, n1) = (s0.fps.points().len(), s1.fps.points().len());
                for q in 0..nq {
                    let x0 = phys[s0.block][s0.cell * n0 + s0.offset + s0.perm[q] as usize];
                    let x1 = phys[s1.block][s1.cell * n1 + s1.offset + s1.perm[q] as usize];
                    for (g, (&a, &b)) in x0.as_ref().iter().zip(x1.as_ref()).enumerate() {
                        let d = (a.widen() - b.widen()).abs();
                        assert!(
                            d <= tol,
                            "{name} d={degree} f={f_flat} q={q} g={g}: {d:.3e}"
                        );
                    }
                }
            });
        let expected_interior = expected_interior_facets(host, td);
        assert!(expected_interior > 0, "{name}: mesh has no interior facets");
        assert_eq!(
            comm.sum(owned_interior),
            expected_interior,
            "{name} d={degree}: global owned interior facet count mismatch"
        );
    }
}

/// Runs the A6 interior-facet point-matching check on `comm` across the tetrahedral box,
/// hexahedral box, mixed box and triangulated sphere in `f32` and (where supported) `f64`.
pub fn check<C: Comm>(comm: &C, client: &Client) {
    let tet = with_permuted_vertices(&crate::cube_box(Cell3::Tetrahedron, 2, 1), 11);
    let hex = with_permuted_vertices(&crate::cube_box(Cell3::Hexahedron, 2, 1), 23);
    let mixed = with_permuted_vertices(&crate::mixed_box(2, 1), 37);
    let sph = with_permuted_vertices(&crate::sphere(1, 1), 53);
    macro_rules! run {
        ($f:ty) => {
            check_mesh::<$f, D3, D3, C>(comm, client, "tet_box", &tet);
            check_mesh::<$f, D3, D3, C>(comm, client, "hex_box", &hex);
            check_mesh::<$f, D3, D3, C>(comm, client, "mixed_box", &mixed);
            check_mesh::<$f, D2, D3, C>(comm, client, "sphere", &sph);
        };
    }
    run!(f32);
    if supports::<f64>(client) {
        run!(f64);
    }
}

#[cfg(test)]
mod tests {
    use super::cell_symmetries;
    use tetraloma_dims::CellType::*;

    #[test]
    fn symmetry_group_orders_match_design() {
        let want = [
            (Point, 1),
            (Interval, 2),
            (Triangle, 6),
            (Quadrilateral, 8),
            (Tetrahedron, 24),
            (Hexahedron, 48),
            (Prism, 12),
            (Pyramid, 8),
        ];
        for (c, n) in want {
            let mut s = cell_symmetries(c);
            s.sort();
            s.dedup();
            assert_eq!(s.len(), n, "{c:?}");
        }
    }

    #[test]
    fn high_order_vertex_permutation_preserves_curved_geometry() {
        use super::{expected_interior_facets, with_permuted_vertices};
        use crate::{mixed_surface, sphere, supports, test_client};
        use tetraloma::{Cell2, D2, D3, DeviceGrid, QuadRule, QuadratureType, measure_block};
        let client = test_client();
        for (h, seed, want_edges) in [(sphere(0, 2), 109, 30), (mixed_surface(1, 2), 107, 56)] {
            let p = with_permuted_vertices(&h, seed);
            assert!(
                p.blocks
                    .iter()
                    .zip(&h.blocks)
                    .any(|(a, b)| a.cells != b.cells),
                "expected at least one permuted cell row"
            );
            assert_eq!(expected_interior_facets(&h, 2), want_edges);
            assert_eq!(expected_interior_facets(&p, 2), want_edges);
            macro_rules! check_area {
                ($f:ty, $tol:expr) => {{
                    let m0 = h.build::<$f, D2, D3>(&client).unwrap();
                    let m1 = p.build::<$f, D2, D3>(&client).unwrap();
                    let cells = [Cell2::Triangle, Cell2::Quadrilateral];
                    let r = QuadRule::<$f, D2>::new(&client, &cells, 6, QuadratureType::Default)
                        .unwrap();
                    let area = |m: &tetraloma::Mesh<$f, D2, D3>| -> f64 {
                        (0..m.cell_blocks().len())
                            .map(|b| {
                                measure_block(m, b, r.get(m.cell_blocks()[b].cell).unwrap())
                                    .unwrap()
                            })
                            .sum()
                    };
                    let (a0, a1) = (area(&m0), area(&m1));
                    assert!((a0 - a1).abs() <= $tol * a0, "{a0} vs {a1}");
                }};
            }
            check_area!(f32, 1e-5);
            if supports::<f64>(&client) {
                check_area!(f64, 1e-12);
            }
        }
    }
}
