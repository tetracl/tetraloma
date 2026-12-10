//! Partition quality and test-graph helpers for the M7 and M19 acceptance tests:
//! the edge cut and weighted imbalance of a distributed graph partition, the slab cut bound,
//! M7's two acceptance meshes, a partition hash, a serial facet dual graph, plus M19's
//! deterministic graph generators, exact `u128` unscaled weight totals, and rank-invariance check.

use std::collections::HashMap;
use std::fmt::Write as _;
use std::sync::OnceLock;

use tetraloma::{CommDyn, CommExt, DistGraph, Multilevel, Partitioner, Result, Serial};
use tetraloma_dims::{Cell3, CellType};
use tetraloma_partition::Graph;
use tetraloma_refcell::{sub_entities, tdim, vertices};

use crate::HostMesh;

/// The kind of an acceptance box.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BoxKind {
    /// `cube_box(Cell3::Tetrahedron, n, p)`: two triangles per grid square of an x-plane.
    Tetrahedra,
    /// `hex_prism_pyramid_box(n, p)`: one quadrilateral per grid square of an x-plane.
    HexPrismPyramid,
}

/// A box of n³ hexahedral subcells for the partitioner tests.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PartitionMesh {
    /// The name in logs.
    pub name: &'static str,
    /// The cell types.
    pub kind: BoxKind,
    /// Subcells per direction.
    pub n: usize,
}

impl PartitionMesh {
    /// The host mesh at degree `p`.
    pub fn host(&self, p: u32) -> HostMesh {
        match self.kind {
            BoxKind::Tetrahedra => crate::cube_box(Cell3::Tetrahedron, self.n, p),
            BoxKind::HexPrismPyramid => crate::hex_prism_pyramid_box(self.n, p),
        }
    }
}

/// The two meshes of the M7 acceptance: the tetrahedral box with n = 56 (1 053 696 cells) and
/// the hexahedron/prism/pyramid box with n = 41 (208 444 cells), both at p = 1.
///
/// # Example
///
/// ```
/// let [tets, mixed] = tetraloma_testing::partition::acceptance_meshes();
/// assert_eq!(6 * tets.n.pow(3), 1_053_696);
/// assert_eq!(mixed.n, 41);
/// ```
pub fn acceptance_meshes() -> [PartitionMesh; 2] {
    [
        PartitionMesh {
            name: "tetrahedra n=56",
            kind: BoxKind::Tetrahedra,
            n: 56,
        },
        PartitionMesh {
            name: "hex/prism/pyramid n=41",
            kind: BoxKind::HexPrismPyramid,
            n: 41,
        },
    ]
}

/// The edge cut of k = `nparts` slabs separated by k − 1 grid planes normal to x: 2(k − 1)n²
/// for tetrahedra and (k − 1)n² for the hexahedron/prism/pyramid box (ADR-0029, item 11).
///
/// # Example
///
/// ```
/// use tetraloma_testing::partition::{BoxKind, PartitionMesh, slab_cut_bound};
///
/// let m = PartitionMesh { name: "", kind: BoxKind::Tetrahedra, n: 4 };
/// assert_eq!(slab_cut_bound(&m, 3), 64);
/// assert_eq!(slab_cut_bound(&m, 1), 0);
/// ```
pub fn slab_cut_bound(mesh: &PartitionMesh, nparts: usize) -> i64 {
    let per_square = match mesh.kind {
        BoxKind::Tetrahedra => 2,
        BoxKind::HexPrismPyramid => 1,
    };
    let n = mesh.n as i64;
    per_square * (nparts as i64 - 1).max(0) * n * n
}

/// The number of undirected edges of the symmetric graph `g` whose ends lie in different parts,
/// each counted once; `part` holds the part of every local vertex. The parts of remote
/// neighbours come from their owners. Collective.
///
/// # Errors
///
/// Errors of `CommExt::all_to_all_v`.
pub fn edge_cut(comm: &dyn CommDyn, g: &DistGraph, part: &[i32]) -> Result<i64> {
    let size = comm.size();
    let first = g.vtxdist[comm.rank()];
    let owner = |v: i64| g.vtxdist.partition_point(|&x| x <= v) - 1;
    // Edges (u, v) with u < v, by the owner of v.
    let mut by_owner: Vec<Vec<(usize, i64)>> = vec![Vec::new(); size];
    for u in 0..part.len() {
        let gu = first + u as i64;
        for &v in &g.adjncy[g.xadj[u] as usize..g.xadj[u + 1] as usize] {
            if v > gu {
                by_owner[owner(v)].push((u, v));
            }
        }
    }
    let ask: Vec<i64> = by_owner.iter().flatten().map(|&(_, v)| v).collect();
    let counts: Vec<usize> = by_owner.iter().map(Vec::len).collect();
    let (asked, asked_counts) = comm.all_to_all_v(&ask, &counts)?;
    let answers: Vec<i32> = asked.iter().map(|&v| part[(v - first) as usize]).collect();
    let (theirs, _) = comm.all_to_all_v(&answers, &asked_counts)?;
    let cut = by_owner
        .iter()
        .flatten()
        .zip(&theirs)
        .filter(|&(&(u, _), &pv)| part[u] != pv)
        .count();
    Ok(comm.sum(cut as i64))
}

/// max_k W_k · nparts / W − 1, with W_k the summed vertex weight of part k (weight 1 without
/// `vwgt`) and W the total (ADR-0029, item 11); 0 for an empty graph. Collective.
///
/// # Errors
///
/// Errors of `CommExt::all_to_all_v`.
///
/// # Panics
///
/// If a part is outside `0..nparts`.
pub fn weighted_imbalance(
    comm: &dyn CommDyn,
    g: &DistGraph,
    part: &[i32],
    nparts: usize,
) -> Result<f64> {
    let mut local = vec![0_i64; nparts];
    for (i, &k) in part.iter().enumerate() {
        let k = usize::try_from(k).expect("a non-negative part");
        assert!(k < nparts, "part {k} of {nparts}");
        local[k] += g.vwgt.as_ref().map_or(1, |w| w[i]);
    }
    // Every rank's sums on rank 0, then rank 0's maximum and total to every rank.
    let mut counts = vec![0; comm.size()];
    counts[0] = nparts;
    let (all, _) = comm.all_to_all_v(&local, &counts)?;
    let mut sums = vec![0_i64; nparts];
    for chunk in all.chunks_exact(nparts.max(1)) {
        for (s, x) in sums.iter_mut().zip(chunk) {
            *s += x;
        }
    }
    let max = comm.max(sums.iter().copied().max().unwrap_or(0));
    let total = comm.sum(local.iter().sum::<i64>());
    if total == 0 {
        return Ok(0.0);
    }
    Ok(max as f64 * nparts as f64 / total as f64 - 1.0)
}

/// A hash of the partition over all ranks, equal on every rank: FNV-1a of each rank's parts,
/// combined in rank order. Equal partitions on equal rank counts give equal hashes. Collective.
///
/// # Example
///
/// ```
/// use tetraloma::Serial;
/// use tetraloma_testing::partition::parts_hash;
///
/// assert_eq!(parts_hash(&Serial, &[0, 1, 1]), parts_hash(&Serial, &[0, 1, 1]));
/// assert_ne!(parts_hash(&Serial, &[0, 1, 1]), parts_hash(&Serial, &[1, 0, 1]));
/// ```
pub fn parts_hash(comm: &dyn CommDyn, part: &[i32]) -> u64 {
    let local = fnv1a(part.iter().flat_map(|k| k.to_le_bytes()));
    fnv1a(
        comm.all_gather(local)
            .into_iter()
            .flat_map(u64::to_le_bytes),
    )
}

/// FNV-1a of `bytes`.
fn fnv1a(bytes: impl IntoIterator<Item = u8>) -> u64 {
    bytes.into_iter().fold(0xcbf2_9ce4_8422_2325, |h, b| {
        (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3)
    })
}

/// The facet dual graph of `h` on one rank: vertices are the cells in block order, and two
/// cells are joined when they share a facet (equal sorted vertex nodes); rows are sorted;
/// `vwgt` is the node count of every cell (the cost model of ADR-0029, item 2).
///
/// # Example
///
/// ```
/// let h = tetraloma_testing::interval_box(3, 2);
/// let g = tetraloma_testing::partition::host_dual_graph(&h);
/// assert_eq!(g.vtxdist, [0, 3]);
/// assert_eq!(g.adjncy, [1, 0, 2, 1]);
/// assert_eq!(g.vwgt, Some(vec![3, 3, 3]));
/// ```
pub fn host_dual_graph(h: &HostMesh) -> DistGraph {
    let mut by_facet: HashMap<Vec<u32>, Vec<i64>> = HashMap::new();
    let mut vwgt = Vec::new();
    for block in &h.blocks {
        let k = block.nodes_per_cell();
        let facets = sub_entities(block.cell, tdim(block.cell) - 1);
        for row in block.cells.chunks_exact(k) {
            let cell = vwgt.len() as i64;
            vwgt.push(k as i64);
            for facet in facets {
                let mut key: Vec<u32> = facet.iter().map(|&v| row[v]).collect();
                key.sort_unstable();
                by_facet.entry(key).or_default().push(cell);
            }
        }
    }
    let mut rows: Vec<Vec<i64>> = vec![Vec::new(); vwgt.len()];
    for cells in by_facet.values() {
        for &a in cells {
            rows[a as usize].extend(cells.iter().filter(|&&b| b != a));
        }
    }
    let mut xadj = vec![0_i64];
    let mut adjncy = Vec::new();
    for mut row in rows {
        row.sort_unstable();
        row.dedup();
        adjncy.extend(row);
        xadj.push(adjncy.len() as i64);
    }
    DistGraph {
        vtxdist: vec![0, vwgt.len() as i64],
        xadj,
        adjncy,
        vwgt: Some(vwgt),
    }
}

/// The slab partition of `h`, a box of `n`³ subcells, into `nparts` parts: the cell whose
/// vertex centroid lies in subcell column i goes to part ⌊i · nparts / n⌋. Cells in block order.
pub fn slab_parts(h: &HostMesh, n: usize, nparts: usize) -> Vec<i32> {
    let mut parts = Vec::with_capacity(h.num_cells());
    for block in &h.blocks {
        let k = block.nodes_per_cell();
        let nv = vertices(block.cell).len();
        for row in block.cells.chunks_exact(k) {
            let cx = row[..nv]
                .iter()
                .map(|&v| h.nodes[v as usize * h.gdim])
                .sum::<f64>()
                / nv as f64;
            let i = ((cx * n as f64) as usize).min(n - 1);
            parts.push((i * nparts / n) as i32);
        }
    }
    parts
}

/// The number of cells of type `cell` in `h`.
pub fn num_cells_of(h: &HostMesh, cell: CellType) -> usize {
    h.blocks
        .iter()
        .filter(|b| b.cell == cell)
        .map(|b| b.num_cells())
        .sum()
}

/// SplitMix64 step for deterministic test-graph generation.
fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// Builds a deterministic, symmetric, loopless single-rank `DistGraph` of `n` vertices with
/// approximate average degree `avg_degree` using SplitMix64 seeded with `seed`.
///
/// # Panics
///
/// If `vwgt` is `Some` and its length differs from `n`.
pub fn random_symmetric_dist_graph(
    n: usize,
    avg_degree: usize,
    seed: u64,
    vwgt: Option<Vec<i64>>,
) -> DistGraph {
    if let Some(w) = &vwgt {
        assert_eq!(w.len(), n, "vwgt length must match vertex count");
    }
    if n <= 1 {
        return DistGraph {
            vtxdist: vec![0, n as i64],
            xadj: vec![0; n + 1],
            adjncy: Vec::new(),
            vwgt,
        };
    }
    let mut state = seed;
    let m = n * avg_degree / 2;
    let mut rows: Vec<Vec<i64>> = vec![Vec::with_capacity(avg_degree + 2); n];
    for _ in 0..m {
        let u = (splitmix64(&mut state) % n as u64) as usize;
        let mut v = (splitmix64(&mut state) % (n - 1) as u64) as usize;
        if v >= u {
            v += 1;
        }
        rows[u].push(v as i64);
        rows[v].push(u as i64);
    }
    let mut xadj = Vec::with_capacity(n + 1);
    xadj.push(0_i64);
    let mut adjncy = Vec::with_capacity(2 * m);
    for mut row in rows {
        row.sort_unstable();
        row.dedup();
        adjncy.extend(row);
        xadj.push(adjncy.len() as i64);
    }
    DistGraph {
        vtxdist: vec![0, n as i64],
        xadj,
        adjncy,
        vwgt,
    }
}

/// Three deterministic random symmetric `DistGraph` instances of 100,000 vertices (average degree
/// ~6) whose unscaled `i64` vertex weights sum to more than `2^31 - 1`:
/// 1. common-factor weights (`k * 100_000`, testing GCD division);
/// 2. coprime weights around `10^6` (sum `~10^11`, testing power-of-two scaling);
/// 3. weights near `i64::MAX / 10^4` (sum `~9.2e19 > i64::MAX`, exercising `u128` sums).
pub fn large_weight_dist_graphs() -> [(&'static str, DistGraph); 3] {
    const N: usize = 100_000;
    const AVG_DEG: usize = 6;

    let mut s1 = 0x1111_2222_3333_4444_u64;
    let mut w1: Vec<i64> = (0..N)
        .map(|_| ((splitmix64(&mut s1) % 1000) as i64 + 1) * 100_000)
        .collect();
    w1[0] = 100_000;
    w1[1] = 200_000;

    let mut s2 = 0x5555_6666_7777_8888_u64;
    let mut w2: Vec<i64> = (0..N)
        .map(|_| 1_000_000 + (splitmix64(&mut s2) % 500_000) as i64)
        .collect();
    w2[0] = 1_000_000;
    w2[1] = 1_000_001;

    let base = i64::MAX / 10_000;
    let mut s3 = 0x9999_aaaa_bbbb_cccc_u64;
    let mut w3: Vec<i64> = (0..N)
        .map(|_| base - (splitmix64(&mut s3) % 1_000_000) as i64)
        .collect();
    w3[0] = base;
    w3[1] = base - 1;

    [
        (
            "common-factor weights",
            random_symmetric_dist_graph(N, AVG_DEG, 0x0001_a301, Some(w1)),
        ),
        (
            "coprime ~10^6 weights",
            random_symmetric_dist_graph(N, AVG_DEG, 0x0002_a302, Some(w2)),
        ),
        (
            "near-i64::MAX/10^4 weights",
            random_symmetric_dist_graph(N, AVG_DEG, 0x0003_a303, Some(w3)),
        ),
    ]
}

/// A single-rank `DistGraph` of 64 disconnected 16 x 16 5-point grids (16,384 vertices, unit
/// weights), ordered by `component * 256 + y * 16 + x` with sorted neighbour rows.
pub fn disconnected_grids_64x16x16() -> DistGraph {
    const COMPONENTS: usize = 64;
    const SIDE: usize = 16;
    const PER_COMP: usize = SIDE * SIDE;
    const N: usize = COMPONENTS * PER_COMP;

    let mut xadj = Vec::with_capacity(N + 1);
    let mut adjncy = Vec::with_capacity(N * 4);
    xadj.push(0_i64);
    for comp in 0..COMPONENTS {
        let base = comp * PER_COMP;
        for y in 0..SIDE {
            for x in 0..SIDE {
                let u = base + y * SIDE + x;
                if y > 0 {
                    adjncy.push((u - SIDE) as i64);
                }
                if x > 0 {
                    adjncy.push((u - 1) as i64);
                }
                if x + 1 < SIDE {
                    adjncy.push((u + 1) as i64);
                }
                if y + 1 < SIDE {
                    adjncy.push((u + SIDE) as i64);
                }
                xadj.push(adjncy.len() as i64);
            }
        }
    }
    DistGraph {
        vtxdist: vec![0, N as i64],
        xadj,
        adjncy,
        vwgt: None,
    }
}

/// Computes `(max_part_weight, total_weight)` in `u128` for a single-rank `DistGraph` using its
/// unscaled `i64` vertex weights (or 1 when `vwgt` is `None`).
///
/// Exact `<= 5%` imbalance is `max_w * (nparts as u128) * 100 <= 105 * total_w`.
///
/// # Panics
///
/// If `nparts == 0`, `parts.len()` mismatches the vertex count, a part is out of `0..nparts`, or
/// a vertex weight is negative.
pub fn unscaled_weighted_imbalance_u128(
    g: &DistGraph,
    parts: &[i32],
    nparts: usize,
) -> (u128, u128) {
    assert!(nparts >= 1, "nparts must be at least 1");
    let n = g.xadj.len().saturating_sub(1);
    assert_eq!(parts.len(), n, "parts length must match vertex count");
    let mut sums = vec![0_u128; nparts];
    let mut total = 0_u128;
    for (i, &p) in parts.iter().enumerate() {
        let k = usize::try_from(p).expect("non-negative part");
        assert!(k < nparts, "part {k} out of range 0..{nparts}");
        let w = g.vwgt.as_ref().map_or(1_u128, |ws| {
            u128::try_from(ws[i]).expect("non-negative vertex weight")
        });
        sums[k] = sums[k].checked_add(w).expect("part weight u128 overflow");
        total = total.checked_add(w).expect("total weight u128 overflow");
    }
    let max_w = sums.into_iter().max().unwrap_or(0);
    (max_w, total)
}

/// Rank `rank`'s distributed slice of the single-rank graph `g` under vertex counts `counts`.
///
/// # Panics
///
/// If `rank >= counts.len()` or `counts` does not sum to `g.xadj.len() - 1`.
pub fn split_dist_graph(g: &DistGraph, counts: &[usize], rank: usize) -> DistGraph {
    assert!(
        rank < counts.len(),
        "rank {rank} out of range 0..{}",
        counts.len()
    );
    let mut vtxdist = Vec::with_capacity(counts.len() + 1);
    vtxdist.push(0_i64);
    for &c in counts {
        vtxdist.push(*vtxdist.last().unwrap() + c as i64);
    }
    assert_eq!(
        *vtxdist.last().unwrap() as usize,
        g.xadj.len() - 1,
        "counts sum must match vertex count"
    );
    let (begin, end) = (vtxdist[rank] as usize, vtxdist[rank + 1] as usize);
    let (lo, hi) = (g.xadj[begin], g.xadj[end]);
    DistGraph {
        vtxdist,
        xadj: g.xadj[begin..=end].iter().map(|&x| x - lo).collect(),
        adjncy: g.adjncy[lo as usize..hi as usize].to_vec(),
        vwgt: g.vwgt.as_ref().map(|w| w[begin..end].to_vec()),
    }
}

/// Three per-rank vertex count layouts summing to `n` across `size` ranks: `"even"`, `"uneven"`
/// (proportional to `3 * r + 1` with remainder on rank 0), and `"all-on-last"`.
///
/// # Panics
///
/// If `size == 0`.
pub fn rank_layouts(n: usize, size: usize) -> [(&'static str, Vec<usize>); 3] {
    assert!(size >= 1, "size must be at least 1");
    let even: Vec<usize> = (0..size)
        .map(|r| (r + 1) * n / size - r * n / size)
        .collect();
    let weight_sum: usize = (0..size).map(|r| 3 * r + 1).sum();
    let mut uneven: Vec<usize> = (0..size).map(|r| (3 * r + 1) * n / weight_sum).collect();
    uneven[0] += n - uneven.iter().sum::<usize>();
    let last: Vec<usize> = (0..size)
        .map(|r| if r + 1 == size { n } else { 0 })
        .collect();
    [("even", even), ("uneven", uneven), ("all-on-last", last)]
}

/// Verifies that `Multilevel` assigns every global vertex of a deterministic 10,000-vertex random
/// weighted graph (8 parts, seed 0) the exact same part on `comm` as on a single rank, across
/// even, uneven and all-on-last-rank vertex distributions.
///
/// # Panics
///
/// If partitioning fails or any vertex receives a different part than the 1-rank reference.
pub fn multilevel_rank_invariance_check(comm: &dyn CommDyn) {
    const N: usize = 10_000;
    const NPARTS: usize = 8;

    let mut w_state = 0x4d31_395f_7767_7400_u64;
    let vwgt: Vec<i64> = (0..N)
        .map(|_| (splitmix64(&mut w_state) % 10) as i64 + 1)
        .collect();
    let g = random_symmetric_dist_graph(N, 6, 0x4d31_395f_4137_0000, Some(vwgt));
    let reference = Multilevel::default()
        .seed(0)
        .partition(&Serial, &g, NPARTS)
        .unwrap_or_else(|e| panic!("Multilevel 1-rank reference failed: {e}"));
    assert_eq!(reference.len(), N);

    let size = comm.size();
    let rank = comm.rank();

    for (label, counts) in rank_layouts(N, size) {
        let local = split_dist_graph(&g, &counts, rank);
        let parts = Multilevel::default()
            .seed(0)
            .partition(comm, &local, NPARTS)
            .unwrap_or_else(|e| {
                panic!("Multilevel ({label}) failed on rank {rank} of {size}: {e}")
            });
        let (begin, end) = (
            local.vtxdist[rank] as usize,
            local.vtxdist[rank + 1] as usize,
        );
        assert_eq!(
            parts.as_slice(),
            &reference[begin..end],
            "rank {rank} of {size}, layout {label}: parts differ from 1-rank reference"
        );
    }
}

/// Cached single-rank facet dual graphs of M7's two acceptance meshes ([`acceptance_meshes`] at
/// degree 1), built once per test process (tetrahedra `n = 56`, hex/prism/pyramid `n = 41`).
pub fn m7_dual_graphs() -> &'static [(&'static str, DistGraph); 2] {
    static CACHE: OnceLock<[(&'static str, DistGraph); 2]> = OnceLock::new();
    CACHE
        .get_or_init(|| acceptance_meshes().map(|mesh| (mesh.name, host_dual_graph(&mesh.host(1)))))
}

/// Converts a single-rank [`DistGraph`] with `u32`-sized entries into a host [`Graph`].
///
/// # Panics
///
/// If `g` is not a single-rank graph or any entry falls outside `0..=u32::MAX`.
pub fn dist_to_host_graph(g: &DistGraph) -> Graph {
    assert_eq!(g.vtxdist.len(), 2, "dist_to_host_graph requires 1 rank");
    assert_eq!(g.vtxdist[0], 0, "vtxdist[0] must be 0");
    assert_eq!(g.vtxdist[1] as usize + 1, g.xadj.len(), "vtxdist mismatch");
    let to_u32 = |s: &[i64]| -> Vec<u32> { s.iter().map(|&v| u32::try_from(v).unwrap()).collect() };
    Graph {
        xadj: to_u32(&g.xadj),
        adjncy: to_u32(&g.adjncy),
        vwgt: g.vwgt.as_deref().map(to_u32),
        adjwgt: None,
    }
}

/// Builds a 2D `nx × ny` 5-point stencil grid [`Graph`] (vertex `y * nx + x`).
///
/// # Panics
///
/// If `vwgt` is `Some` and its length differs from `nx * ny`.
pub fn grid_5pt_graph(nx: usize, ny: usize, vwgt: Option<Vec<u32>>) -> Graph {
    grid_7pt_graph(nx, ny, 1, vwgt)
}

/// Builds a 3D `nx × ny × nz` 7-point stencil grid [`Graph`] (vertex `(z * ny + y) * nx + x`).
///
/// # Panics
///
/// If `vwgt` is `Some` and its length differs from `nx * ny * nz`.
pub fn grid_7pt_graph(nx: usize, ny: usize, nz: usize, vwgt: Option<Vec<u32>>) -> Graph {
    let plane = nx.checked_mul(ny).expect("grid plane overflow");
    let n = plane.checked_mul(nz).expect("grid vertex count overflow");
    if let Some(w) = &vwgt {
        assert_eq!(w.len(), n, "vwgt length must match nx * ny * nz");
    }
    let mut xadj = Vec::with_capacity(n + 1);
    let mut adjncy = Vec::with_capacity(n * if nz == 1 { 4 } else { 6 });
    xadj.push(0_u32);
    for z in 0..nz {
        for y in 0..ny {
            for x in 0..nx {
                let u = z * plane + y * nx + x;
                let nbrs = [
                    (z > 0).then(|| u - plane),
                    (y > 0).then(|| u - nx),
                    (x > 0).then(|| u - 1),
                    (x + 1 < nx).then(|| u + 1),
                    (y + 1 < ny).then(|| u + nx),
                    (z + 1 < nz).then(|| u + plane),
                ];
                adjncy.extend(nbrs.into_iter().flatten().map(|v| v as u32));
                xadj.push(adjncy.len() as u32);
            }
        }
    }
    Graph {
        xadj,
        adjncy,
        vwgt,
        adjwgt: None,
    }
}

/// Pure-Rust FIPS 180-4 SHA-256 digest of `data` as a 64-character lowercase hex string.
pub fn sha256_hex(data: &[u8]) -> String {
    #[rustfmt::skip]
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
        0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
        0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
        0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
        0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
        0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
        0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
    ];
    #[rustfmt::skip]
    let mut state: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
        0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
    ];
    let compress = |st: &mut [u32; 8], block: &[u8; 64]| {
        let mut w = [0_u32; 64];
        for (i, c) in block.as_chunks::<4>().0.iter().enumerate() {
            w[i] = u32::from_be_bytes(*c);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = *st;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ (!e & g);
            let t1 = h
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let t2 = s0.wrapping_add((a & b) ^ (a & c) ^ (b & c));
            (h, g, f, e, d, c, b, a) = (g, f, e, d.wrapping_add(t1), c, b, a, t1.wrapping_add(t2));
        }
        for (dst, add) in st.iter_mut().zip([a, b, c, d, e, f, g, h]) {
            *dst = dst.wrapping_add(add);
        }
    };
    let (blocks, rem) = data.as_chunks::<64>();
    for block in blocks {
        compress(&mut state, block);
    }
    let mut tail = [0_u8; 128];
    tail[..rem.len()].copy_from_slice(rem);
    tail[rem.len()] = 0x80;
    let tail_len = if rem.len() < 56 { 64 } else { 128 };
    let bit_len = (data.len() as u64)
        .checked_mul(8)
        .expect("sha256 bit length overflow");
    tail[tail_len - 8..tail_len].copy_from_slice(&bit_len.to_be_bytes());
    for block in tail[..tail_len].as_chunks::<64>().0 {
        compress(&mut state, block);
    }
    let mut out = String::with_capacity(64);
    for word in state {
        let _ = write!(&mut out, "{word:08x}");
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ThreadComm;
    use tetraloma::Serial;

    /// A path 0 – 1 – … – (n − 1) split over `counts.len()` ranks; rank r's share.
    fn path(rank: usize, counts: &[i64], weights: bool) -> DistGraph {
        let mut vtxdist = vec![0_i64];
        for c in counts {
            vtxdist.push(vtxdist.last().unwrap() + c);
        }
        let n = vtxdist[counts.len()];
        let (begin, end) = (vtxdist[rank], vtxdist[rank + 1]);
        let mut xadj = vec![0_i64];
        let mut adjncy = Vec::new();
        for v in begin..end {
            if v > 0 {
                adjncy.push(v - 1);
            }
            if v + 1 < n {
                adjncy.push(v + 1);
            }
            xadj.push(adjncy.len() as i64);
        }
        DistGraph {
            vtxdist,
            xadj,
            adjncy,
            vwgt: weights.then(|| (begin..end).map(|v| v % 3 + 1).collect()),
        }
    }

    #[test]
    fn edge_cut_and_imbalance_of_a_path() {
        // 9 vertices, parts 0 0 1 1 1 0 2 2 2: cuts at 1–2, 4–5, 5–6.
        let all = [0, 0, 1, 1, 1, 0, 2, 2, 2];
        // Weights v % 3 + 1: 1 2 3 1 2 3 1 2 3; parts 0: 1+2+3 = 6, 1: 3+1+2 = 6, 2: 6.
        for counts in [vec![9], vec![4, 5], vec![2, 0, 7], vec![3, 3, 2, 1]] {
            let out = ThreadComm::run(counts.len(), |comm| {
                let g = path(comm.rank(), &counts, true);
                let first = g.vtxdist[comm.rank()] as usize;
                let part = &all[first..first + g.xadj.len() - 1];
                let unweighted = DistGraph {
                    vwgt: None,
                    ..g.clone()
                };
                (
                    edge_cut(&comm, &g, part).unwrap(),
                    weighted_imbalance(&comm, &g, part, 3).unwrap(),
                    weighted_imbalance(&comm, &unweighted, part, 3).unwrap(),
                    weighted_imbalance(&comm, &g, part, 4).unwrap(),
                    parts_hash(&comm, part),
                )
            });
            for (cut, w, u, four, _) in &out {
                assert_eq!(*cut, 3, "{counts:?}");
                assert!(w.abs() < 1e-15, "{counts:?}: {w}");
                // Unit weights: sizes 3, 3, 3.
                assert!(u.abs() < 1e-15, "{counts:?}: {u}");
                // Four parts, one empty: 6 · 4 / 18 − 1.
                assert!((four - 1.0 / 3.0).abs() < 1e-15, "{counts:?}: {four}");
            }
            assert!(out.iter().all(|o| o.4 == out[0].4));
        }
        // Everything in one part: no cut, imbalance nparts − 1.
        let g = path(0, &[5], false);
        assert_eq!(edge_cut(&Serial, &g, &[1; 5]).unwrap(), 0);
        assert!((weighted_imbalance(&Serial, &g, &[1; 5], 2).unwrap() - 1.0).abs() < 1e-15);
        let empty = path(0, &[0], true);
        assert_eq!(edge_cut(&Serial, &empty, &[]).unwrap(), 0);
        assert_eq!(weighted_imbalance(&Serial, &empty, &[], 2).unwrap(), 0.0);
    }

    #[test]
    fn host_dual_graph_is_symmetric_with_node_count_weights() {
        let h = crate::hex_prism_pyramid_box(3, 2);
        let g = host_dual_graph(&h);
        let n = h.num_cells();
        assert_eq!(g.xadj.len(), n + 1);
        let row = |u: usize| &g.adjncy[g.xadj[u] as usize..g.xadj[u + 1] as usize];
        for u in 0..n {
            for &v in row(u) {
                assert_ne!(v, u as i64);
                assert!(row(v as usize).contains(&(u as i64)));
            }
        }
        let w = g.vwgt.as_ref().unwrap();
        // P2: hexahedron 27, prism 18, pyramid 14 nodes.
        let want = 27 * num_cells_of(&h, CellType::Hexahedron)
            + 18 * num_cells_of(&h, CellType::Prism)
            + 14 * num_cells_of(&h, CellType::Pyramid);
        assert_eq!(w.iter().sum::<i64>(), want as i64);
    }

    /// The slab partition cuts exactly the bound.
    #[test]
    fn slab_cut_bound_is_the_cut_of_the_slab_partition() {
        for kind in [BoxKind::Tetrahedra, BoxKind::HexPrismPyramid] {
            for n in [3, 4, 6] {
                let mesh = PartitionMesh { name: "", kind, n };
                let h = mesh.host(1);
                let g = host_dual_graph(&h);
                for nparts in 1..=n {
                    let part = slab_parts(&h, n, nparts);
                    let cut = edge_cut(&Serial, &g, &part).unwrap();
                    assert_eq!(
                        cut,
                        slab_cut_bound(&mesh, nparts),
                        "{kind:?}, n = {n}, {nparts} parts"
                    );
                }
            }
        }
    }

    fn assert_valid_symmetric_csr(g: &DistGraph, label: &str) {
        let n = g.xadj.len() - 1;
        assert_eq!(g.vtxdist, [0, n as i64], "{label}: vtxdist");
        assert_eq!(g.xadj[0], 0, "{label}: xadj[0]");
        assert_eq!(g.xadj[n] as usize, g.adjncy.len(), "{label}: xadj[n]");
        if let Some(w) = &g.vwgt {
            assert_eq!(w.len(), n, "{label}: vwgt len");
            assert!(w.iter().all(|&x| x >= 0), "{label}: negative weight");
        }
        let row = |u: usize| &g.adjncy[g.xadj[u] as usize..g.xadj[u + 1] as usize];
        for u in 0..n {
            let r = row(u);
            assert!(
                r.windows(2).all(|w| w[0] < w[1]),
                "{label}: row {u} not strictly sorted"
            );
            for &v in r {
                assert!(
                    v >= 0 && (v as usize) < n,
                    "{label}: neighbour out of range"
                );
                assert_ne!(v, u as i64, "{label}: self-loop at {u}");
                assert!(
                    row(v as usize).binary_search(&(u as i64)).is_ok(),
                    "{label}: missing reverse edge ({v}, {u})"
                );
            }
        }
    }

    #[test]
    fn m19_test_graph_generators_and_u128_imbalance() {
        let grids = disconnected_grids_64x16x16();
        assert_eq!(grids.xadj.len(), 16_385);
        assert!(grids.vwgt.is_none());
        // Each 16x16 grid has 2 * 16 * 15 = 480 undirected edges -> 960 directed entries.
        assert_eq!(grids.adjncy.len(), 64 * 960);
        assert_valid_symmetric_csr(&grids, "disconnected_grids");
        assert_eq!(grids, disconnected_grids_64x16x16(), "grids determinism");

        let small = random_symmetric_dist_graph(200, 6, 42, Some((1..=200).collect()));
        assert_valid_symmetric_csr(&small, "random_200");
        assert_eq!(
            small,
            random_symmetric_dist_graph(200, 6, 42, Some((1..=200).collect())),
            "random determinism"
        );
        // Verify split_dist_graph reconstructs the full graph across 1..=4 ranks for all layouts.
        for size in 1..=4 {
            let n = 200;
            for (label, counts) in rank_layouts(n, size) {
                assert_eq!(counts.len(), size, "{label}: len");
                assert_eq!(counts.iter().sum::<usize>(), n, "{label}: sum");
                let mut xadj = vec![0_i64];
                let mut adjncy = Vec::new();
                let mut vwgt = Vec::new();
                for r in 0..size {
                    let s = split_dist_graph(&small, &counts, r);
                    assert_eq!(s.xadj.len(), counts[r] + 1);
                    let base = adjncy.len() as i64;
                    adjncy.extend_from_slice(&s.adjncy);
                    for &x in &s.xadj[1..] {
                        xadj.push(base + x);
                    }
                    vwgt.extend_from_slice(s.vwgt.as_ref().unwrap());
                }
                assert_eq!(xadj, small.xadj, "{label}: xadj");
                assert_eq!(adjncy, small.adjncy, "{label}: adjncy");
                assert_eq!(Some(vwgt), small.vwgt, "{label}: vwgt");
            }
        }

        // Non-trivial partition with near-i64::MAX weights overflowing i64.
        let big = i64::MAX / 2;
        let big_g = random_symmetric_dist_graph(4, 2, 7, Some(vec![big, big, big, big + 1]));
        let (max_w, total_w) = unscaled_weighted_imbalance_u128(&big_g, &[0, 0, 1, 1], 2);
        assert_eq!(max_w, 2 * big as u128 + 1);
        assert_eq!(total_w, 4 * big as u128 + 1);
        assert!(total_w > i64::MAX as u128);

        let large = large_weight_dist_graphs();
        for (i, (label, g)) in large.iter().enumerate() {
            assert_valid_symmetric_csr(g, label);
            let parts: Vec<i32> = (0..100_000_i32).map(|v| v % 8).collect();
            let (max_w, total_w) = unscaled_weighted_imbalance_u128(g, &parts, 8);
            assert!(max_w < total_w, "{label}");
            assert!(total_w > i32::MAX as u128, "{label}: total <= i32::MAX");
            if i == 2 {
                assert!(total_w > i64::MAX as u128, "{label}: total <= i64::MAX");
            }
        }
    }

    #[test]
    fn rank_layouts_cover_even_uneven_and_all_on_last() {
        for size in 1..=5 {
            for n in [0, 1, 7, 100] {
                let layouts = rank_layouts(n, size);
                assert_eq!(
                    layouts.iter().map(|(label, _)| *label).collect::<Vec<_>>(),
                    ["even", "uneven", "all-on-last"]
                );
                for (label, counts) in &layouts {
                    assert_eq!(counts.len(), size, "n={n}, size={size}, {label}");
                    assert_eq!(
                        counts.iter().sum::<usize>(),
                        n,
                        "n={n}, size={size}, {label}"
                    );
                }
                let (_, even) = &layouts[0];
                assert!(
                    even.iter().max().unwrap() - even.iter().min().unwrap() <= 1,
                    "even layout imbalanced: {even:?}"
                );
                let (_, last) = &layouts[2];
                assert!(last[..size - 1].iter().all(|&c| c == 0));
                assert_eq!(last[size - 1], n);
            }
        }
        // Spot-check exact uneven weights proportional to 3 * r + 1 with remainder on rank 0.
        let layouts = rank_layouts(100, 4);
        assert_eq!(layouts[0].1, [25, 25, 25, 25]);
        assert_eq!(layouts[1].1, [6, 18, 31, 45]);
        assert_eq!(layouts[2].1, [0, 0, 0, 100]);

        // Unweighted graph split preserves vwgt == None.
        let unw = random_symmetric_dist_graph(12, 4, 9, None);
        let slice = split_dist_graph(&unw, &[5, 7], 1);
        assert_eq!(slice.vtxdist, [0, 5, 12]);
        assert_eq!(slice.xadj.len(), 8);
        assert!(slice.vwgt.is_none());
    }

    #[test]
    #[should_panic(expected = "out of range")]
    fn split_dist_graph_panics_on_out_of_range_rank() {
        let g = random_symmetric_dist_graph(6, 2, 1, None);
        let _ = split_dist_graph(&g, &[3, 3], 2);
    }

    #[test]
    #[should_panic(expected = "counts sum must match vertex count")]
    fn split_dist_graph_panics_on_counts_sum_mismatch() {
        let g = random_symmetric_dist_graph(6, 2, 1, None);
        let _ = split_dist_graph(&g, &[2, 2], 0);
    }

    #[test]
    #[should_panic(expected = "size must be at least 1")]
    fn rank_layouts_panics_on_zero_size() {
        let _ = rank_layouts(10, 0);
    }

    #[test]
    fn host_grid_builders_dist_conversion_and_sha256_vectors() {
        let g2 = grid_5pt_graph(4, 3, Some((1..=12).collect()));
        g2.validate().unwrap();
        assert_eq!(
            (g2.num_vertices(), g2.adjncy.len()),
            (12, 2 * (3 * 3 + 4 * 2))
        );

        let g3 = grid_7pt_graph(3, 4, 2, None);
        g3.validate().unwrap();
        assert_eq!(
            (g3.num_vertices(), g3.adjncy.len()),
            (24, 2 * (2 * 4 * 2 + 3 * 3 * 2 + 3 * 4))
        );

        let dist = random_symmetric_dist_graph(16, 4, 123, Some((1..=16).collect()));
        let host = dist_to_host_graph(&dist);
        host.validate().unwrap();
        assert_eq!(host.num_vertices(), 16);
        assert_eq!(host.vwgt, Some((1..=16).collect()));

        // FIPS 180-4 / NIST SHA-256 vectors (0, 3, 56 and 64 bytes covering 1- and 2-block tails).
        assert_eq!(
            sha256_hex(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        assert_eq!(
            sha256_hex(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
        );
        assert_eq!(
            sha256_hex(&[b'a'; 64]),
            "ffe054fe7ae0cb6dc65c3af9b61d5209f439851db43d0ba5997337df154668eb"
        );
    }
}
