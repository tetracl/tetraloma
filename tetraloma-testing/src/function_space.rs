//! M14 multi-rank acceptance checks A2–A4, A9 and A13, generic over `Comm`.
//!
//! `tetraloma-function/tests/parallel.rs` runs these checks on [`ThreadComm`](crate::ThreadComm)
//! (1–4 ranks); `tetraloma-mpi-tests` runs them on `Mpi` (targets `function_space_bijection`,
//! `function_space_count_invariance`, `function_space_ghosts`, `function_space_writers` and
//! `function_complex_halo`, registered in M14.T4b and M14.T6).

use num_complex::Complex;
use tetraloma::{
    BaseTransformation, Cell2, Cell3, CellType, Comm, CommExt, ConnKey, Connectivity, D2, D3,
    DeviceBuffer, DeviceGrid, DeviceStrided, Dim, Element, EmbeddedIn, Family, Generator,
    GhostMode, IndexMap, Mesh, NodeFamily, Real, Serial, TopoDim, Variant,
};
use tetraloma_device::Client;
use tetraloma_function::{Continuity, ElementFamily, FieldScalar, FunctionSpace, GridFunction};
use tetraloma_refcell::{num_sub_entities, sub_entity_types};

use crate::parallel::{self, ClientKey, SerialCache, client_key, decode_ids, entity_rows};
use crate::{HostMesh, TOL_F32, TOL_F64, cube_box, mixed_box, mixed_surface, square_box, supports};

pub(crate) type DofEntityKey = (u8, Vec<i64>, u32);
type StridedHost = (usize, Vec<u32>);

const SHARED_MODES: [GhostMode; 2] = [
    GhostMode::SharedFacet,
    GhostMode::SharedVertex { layers: 1 },
];
const BIJ_MODES: [GhostMode; 2] = [GhostMode::SharedFacet, GhostMode::None];
static SERIAL_COUNTS: SerialCache<(ClientKey, usize, &'static str), Vec<u64>> = SerialCache::new();

fn dl(s: &DeviceStrided<u32>) -> StridedHost {
    (s.stride as usize, s.data.to_host().unwrap())
}

pub(crate) struct MeshMeta {
    vert_ids: Vec<i64>,
    ent_rows: Vec<Vec<Vec<i64>>>,
    down: Vec<Vec<StridedHost>>,
    perms: Vec<Vec<u32>>,
    cb_verts: Vec<StridedHost>,
}

impl MeshMeta {
    pub(crate) fn of<F: Real, TD: TopoDim + EmbeddedIn<GD>, GD: Dim, C: Comm>(
        m: &Mesh<F, TD, GD, C>,
    ) -> Self {
        let down = (1..TD::N)
            .map(|d| {
                let k = ConnKey {
                    from: TD::N as u8,
                    to: d as u8,
                };
                let Connectivity::Downward(dr) = m.connectivity(k).unwrap() else {
                    unreachable!()
                };
                dr.iter().map(dl).collect()
            })
            .collect();
        Self {
            vert_ids: decode_ids(&m.vertex_origin_ids().to_host().unwrap()),
            ent_rows: (1..=TD::N).map(|d| entity_rows(m, d).unwrap()).collect(),
            down,
            perms: (0..m.cell_blocks().len())
                .map(|b| m.permutation_info(b).unwrap().to_host().unwrap())
                .collect(),
            cb_verts: m.cell_blocks().iter().map(|cb| dl(&cb.vertices)).collect(),
        }
    }
}

pub(crate) fn ef(family: Family, degree: u32, variant: Variant) -> ElementFamily {
    ElementFamily {
        family,
        degree,
        variant,
        map: None,
    }
}

fn space_cases(has_vec: bool) -> Vec<(ElementFamily, Continuity)> {
    let mut fams = vec![(Family::Lagrange, Variant::Nodal(NodeFamily::Equispaced))];
    if has_vec {
        fams.extend([
            (Family::N1curl, Variant::Legendre),
            (Family::RaviartThomas, Variant::Legendre),
        ]);
    }
    fams.into_iter()
        .flat_map(|(f, v)| {
            (1..=3).flat_map(move |p| {
                [Continuity::Continuous, Continuity::Discontinuous]
                    .into_iter()
                    .map(move |c| (ef(f, p, v), c))
            })
        })
        .collect()
}

pub(crate) fn build_mesh<F: Real, TD: TopoDim + EmbeddedIn<GD>, GD: Dim, C: Comm>(
    comm: &C,
    client: &Client,
    host: &HostMesh,
    ghosts: GhostMode,
) -> Mesh<F, TD, GD, C> {
    let mut chunk = host.chunk(comm.rank(), comm.size());
    // Clear unused auto-generated boundary facet tags so `build_on` Stage 10 does not run
    // redundant `release_pools` (`memory_cleanup`) calls across concurrent `ThreadComm` streams
    // (docs/cubecl-upstream.md, C26).
    chunk.tags.clear();
    chunk.tag_names.clear();
    let mut m = chunk
        .builder::<F, TD, GD>(client)
        .unwrap()
        .ghosts(ghosts)
        .build_on(comm.clone())
        .unwrap();
    for d in 1..TD::N {
        m.create_entities(d).unwrap();
    }
    m
}

fn global_of(im: &IndexMap, local: u32) -> i64 {
    let i = local as usize;
    if i < im.num_owned() {
        im.owned_range().0 + i as i64
    } else {
        im.ghosts()[i - im.num_owned()]
    }
}

fn apply_perm(perm: &mut [u32], sp: &[u32]) {
    let old = perm.to_vec();
    for (dst, &idx) in perm.iter_mut().zip(sp) {
        *dst = old[idx as usize];
    }
}

/// Canonical sub-entity DOF permutation of `M_c = M_R^rot M_S^refl` on `(d, local_idx)`.
/// Returns the identity `0..k` for vertices, unpermuted entities and `Dense` sub-entities.
fn compose_perm(
    el: &Element,
    d: usize,
    e_ty: CellType,
    word: u32,
    local_idx: usize,
    k: usize,
) -> Vec<u32> {
    let mut perm: Vec<u32> = (0..k as u32).collect();
    if k == 0 || d == 0 {
        return perm;
    }
    if d == 1 {
        if let Some(BaseTransformation::SignedPermutation { perm: p, .. }) =
            el.base_transformation(CellType::Interval, Generator::Reversal)
            && (word >> local_idx) & 1 != 0
        {
            return p.clone();
        }
        return perm;
    }
    let shift = num_sub_entities(el.key().cell, 1) + 3 * local_idx;
    let (rot, refl) = ((word >> shift) & 3, ((word >> (shift + 2)) & 1) != 0);
    let bt_s = el.base_transformation(e_ty, Generator::Reflection);
    let bt_r = el.base_transformation(e_ty, Generator::Rotation);
    if matches!(bt_s, Some(BaseTransformation::Dense { .. }))
        || matches!(bt_r, Some(BaseTransformation::Dense { .. }))
    {
        return perm;
    }
    if refl && let Some(BaseTransformation::SignedPermutation { perm: p, .. }) = bt_s {
        apply_perm(&mut perm, p);
    }
    if let Some(BaseTransformation::SignedPermutation { perm: p, .. }) = bt_r {
        for _ in 0..rot {
            apply_perm(&mut perm, p);
        }
    }
    perm
}

macro_rules! run_all_meshes {
    ($comm:expr, $client:expr, $fn:ident) => {{
        let m2 = [
            ("tri_box", square_box(Cell2::Triangle, 3, 1)),
            ("quad_box", square_box(Cell2::Quadrilateral, 3, 1)),
        ];
        let ms = mixed_surface(1, 1);
        let m3 = [
            ("tet_box", cube_box(Cell3::Tetrahedron, 2, 1), true),
            ("hex_box", cube_box(Cell3::Hexahedron, 2, 1), true),
            ("mixed_box", mixed_box(2, 1), false),
        ];
        macro_rules! run_f {
            ($f:ty) => {
                for (name, h) in &m2 {
                    $fn::<$f, D2, D2, _>($comm, $client, name, h, true);
                }
                $fn::<$f, D2, D3, _>($comm, $client, "mixed_surface", &ms, true);
                for (name, h, v) in &m3 {
                    $fn::<$f, D3, D3, _>($comm, $client, name, h, *v);
                }
            };
        }
        run_f!(f32);
        if supports::<f64>($client) {
            run_f!(f64);
        }
    }};
}

fn check_bijection_mesh<F: Real, TD: TopoDim + EmbeddedIn<GD>, GD: Dim, C: Comm>(
    comm: &C,
    client: &Client,
    name: &'static str,
    host: &HostMesh,
    has_vec: bool,
) {
    for ghosts in BIJ_MODES {
        let mesh = build_mesh::<F, TD, GD, C>(comm, client, host, ghosts);
        for (fam, cont) in space_cases(has_vec) {
            let ctx = format!("{name} {ghosts:?} {fam:?} {cont:?} r{}", comm.rank());
            let sp = FunctionSpace::new(&mesh, fam, cont, &[]).unwrap();
            let im = sp.index_map();
            let (n, (begin, end)) = (sp.num_global_dofs() as i64, im.owned_range());
            assert_eq!(
                (im.size_global(), comm.min(n), comm.max(n)),
                (n, n, n),
                "{ctx}"
            );
            assert!(
                0 <= begin && begin <= end && end <= n && (end - begin) as usize == im.num_owned(),
                "{ctx}"
            );
            let mut gsorted = im.ghosts().to_vec();
            gsorted.sort_unstable();
            gsorted.dedup();
            assert_eq!(gsorted.len(), im.ghosts().len(), "{ctx}: dup ghosts");
            assert!(
                im.ghosts()
                    .iter()
                    .all(|&g| (0..begin).contains(&g) || (end..n).contains(&g)),
                "{ctx}"
            );

            let mut refs = Vec::new();
            for (b, cb) in mesh.cell_blocks().iter().enumerate() {
                let dm = sp.dofmap(b);
                let (dim, (ds, dofs)) = (dm.element.dim(), dl(&dm.dofs));
                assert!(ds >= dim, "{ctx}");
                for c in 0..cb.index_map.num_local() {
                    for &local in &dofs[c * ds..c * ds + dim] {
                        assert!((local as usize) < im.num_local(), "{ctx}");
                        let g = global_of(im, local);
                        assert!(0 <= g && g < n, "{ctx}");
                        refs.push(g);
                    }
                }
            }
            refs.sort_unstable();
            refs.dedup();
            let raw = parallel::gather_to_root(comm, &[begin, end]).unwrap();
            let mut all_refs = parallel::gather_to_root(comm, &refs).unwrap();
            if comm.rank() == 0 {
                let mut ranges: Vec<_> = raw
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|&[b, e]| (b, e))
                    .collect();
                assert_eq!(ranges.len(), comm.size(), "{ctx}");
                ranges.sort_unstable();
                assert_eq!(
                    ranges.into_iter().fold(0i64, |cur, (b, e)| {
                        assert_eq!(b, cur, "{ctx}");
                        e
                    }),
                    n,
                    "{ctx}"
                );
                all_refs.sort_unstable();
                all_refs.dedup();
                assert_eq!(all_refs.len() as i64, n, "{ctx}");
                if n > 0 {
                    assert_eq!(
                        (all_refs[0], *all_refs.last().unwrap()),
                        (0, n - 1),
                        "{ctx}"
                    );
                }
            }
        }
    }
}

/// M14 A2: verifies owned global DOF ranges partition `[0, N)` without gaps or overlaps, each
/// rank's local-to-global map is injective into `[0, N)`, and distinct referenced DOFs equal `[0, N)`.
pub fn check_bijection<C: Comm>(comm: &C, client: &Client) {
    run_all_meshes!(comm, client, check_bijection_mesh);
}

fn check_count_invariance_mesh<F: Real, TD: TopoDim + EmbeddedIn<GD>, GD: Dim, C: Comm>(
    comm: &C,
    client: &Client,
    name: &'static str,
    host: &HostMesh,
    has_vec: bool,
) {
    let cases = space_cases(has_vec);
    let cell = SERIAL_COUNTS.get_or_init((client_key(client), size_of::<F>(), name), || {
        let s = build_mesh::<F, TD, GD, Serial>(&Serial, client, host, GhostMode::None);
        cases
            .iter()
            .map(|&(f, c)| FunctionSpace::new(&s, f, c, &[]).unwrap().num_global_dofs())
            .collect()
    });
    let serial = cell.get().unwrap();
    for ghosts in BIJ_MODES {
        let mesh = build_mesh::<F, TD, GD, C>(comm, client, host, ghosts);
        for (&(fam, cont), &want) in cases.iter().zip(serial.iter()) {
            let ctx = format!("{name} {ghosts:?} {fam:?} {cont:?} r{}", comm.rank());
            let sp = FunctionSpace::new(&mesh, fam, cont, &[]).unwrap();
            assert_eq!(
                (sp.num_global_dofs(), sp.index_map().size_global() as u64),
                (want, want),
                "{ctx}"
            );
        }
    }
}

/// M14 A3: verifies that `FunctionSpace::num_global_dofs()` equals the 1-rank `Serial` reference
/// on every rank.
pub fn check_count_invariance<C: Comm>(comm: &C, client: &Client) {
    run_all_meshes!(comm, client, check_count_invariance_mesh);
}

pub(crate) fn collect_dof_entities<F: Real, TD: TopoDim + EmbeddedIn<GD>, GD: Dim, C: Comm>(
    mesh: &Mesh<F, TD, GD, C>,
    sp: &FunctionSpace<'_, Mesh<F, TD, GD, C>>,
    cont: Continuity,
    mm: &MeshMeta,
    ctx: &str,
) -> Vec<DofEntityKey> {
    let mut meta: Vec<Option<DofEntityKey>> = vec![None; sp.index_map().num_local()];
    let mut rec = |dof: usize, key: DofEntityKey| match &meta[dof] {
        Some(prev) => assert_eq!(prev, &key, "{ctx}: dof {dof}"),
        None => meta[dof] = Some(key),
    };
    let mut cell_flat = 0usize;
    for (b, cb) in mesh.cell_blocks().iter().enumerate() {
        let dm = sp.dofmap(b);
        let (el, n_cells, cell_ty) = (&dm.element, cb.index_map.num_local(), cb.cell.into());
        let (ds, dofs) = dl(&dm.dofs);
        if cont == Continuity::Discontinuous {
            for c in 0..n_cells {
                let v = &mm.ent_rows[TD::N - 1][cell_flat + c];
                for (slot, &d) in dofs[c * ds..c * ds + el.dim()].iter().enumerate() {
                    rec(d as usize, (TD::N as u8, v.clone(), slot as u32));
                }
            }
        } else {
            let (vs, ref vdata) = mm.cb_verts[b];
            for (le, _) in sub_entity_types(cell_ty, 0).iter().enumerate() {
                for c in 0..n_cells {
                    let v = mm.vert_ids[vdata[c * vs + le] as usize];
                    for (i, &slot) in el.entity_dofs(0, le).iter().enumerate() {
                        rec(dofs[c * ds + slot] as usize, (0, vec![v], i as u32));
                    }
                }
            }
            for d in 1..TD::N {
                let (st, ref ddata) = mm.down[d - 1][b];
                for (le, &e_ty) in sub_entity_types(cell_ty, d).iter().enumerate() {
                    let slots = el.entity_dofs(d, le);
                    if slots.is_empty() {
                        continue;
                    }
                    for c in 0..n_cells {
                        let v = &mm.ent_rows[d - 1][ddata[c * st + le] as usize];
                        let perm = compose_perm(el, d, e_ty, mm.perms[b][c], le, slots.len());
                        for (i, &slot) in slots.iter().enumerate() {
                            rec(dofs[c * ds + slot] as usize, (d as u8, v.clone(), perm[i]));
                        }
                    }
                }
            }
            for c in 0..n_cells {
                let v = &mm.ent_rows[TD::N - 1][cell_flat + c];
                for (i, &slot) in el.entity_dofs(TD::N, 0).iter().enumerate() {
                    rec(
                        dofs[c * ds + slot] as usize,
                        (TD::N as u8, v.clone(), i as u32),
                    );
                }
            }
        }
        cell_flat += n_cells;
    }
    meta.into_iter()
        .map(|k| k.unwrap_or_else(|| panic!("{ctx}: unreferenced DOF")))
        .collect()
}

fn check_ghosts_mesh<F: Real, TD: TopoDim + EmbeddedIn<GD>, GD: Dim, C: Comm>(
    comm: &C,
    client: &Client,
    name: &'static str,
    host: &HostMesh,
    has_vec: bool,
) {
    for ghosts in SHARED_MODES {
        let mesh = build_mesh::<F, TD, GD, C>(comm, client, host, ghosts);
        let mm = MeshMeta::of(&mesh);
        for (fam, cont) in space_cases(has_vec) {
            let ctx = format!("{name} {ghosts:?} {fam:?} {cont:?} r{}", comm.rank());
            let sp = FunctionSpace::new(&mesh, fam, cont, &[]).unwrap();
            let im = sp.index_map();
            let (owned, local, (begin, end)) = (im.num_owned(), im.num_local(), im.owned_range());
            let total_ghosts = comm.sum(im.ghosts().len() as u64);
            if comm.size() > 1 {
                assert!(total_ghosts > 0, "{ctx}: no ghosts");
            }

            let mut host_ids = vec![u32::MAX; local];
            for (i, s) in host_ids[..owned].iter_mut().enumerate() {
                *s = u32::try_from(begin + i as i64).unwrap();
            }
            let mut buf = DeviceBuffer::from_host(client, &host_ids).unwrap();
            im.scatterer(client, 1).unwrap().forward(&mut buf).unwrap();
            let got = buf.to_host().unwrap();
            for (i, &v) in got[..owned].iter().enumerate() {
                assert_eq!(i64::from(v), begin + i as i64, "{ctx}");
            }
            for (g, &want) in im.ghosts().iter().enumerate() {
                assert_eq!(i64::from(got[owned + g]), want, "{ctx}");
            }

            let meta = collect_dof_entities(&mesh, &sp, cont, &mm, &ctx);
            let mut by_owner = vec![Vec::<i64>::new(); comm.size()];
            for (g, (&gid, &owner)) in im.ghosts().iter().zip(im.ghost_owners()).enumerate() {
                let u = usize::try_from(owner).unwrap();
                assert!(u < comm.size() && u != comm.rank(), "{ctx}");
                let (d, ref verts, sub_idx) = meta[owned + g];
                by_owner[u].extend([gid, i64::from(d), i64::from(sub_idx), verts.len() as i64]);
                by_owner[u].extend_from_slice(verts);
            }
            let counts: Vec<_> = by_owner.iter().map(Vec::len).collect();
            let (recv, _) = comm.all_to_all_v(&by_owner.concat(), &counts).unwrap();
            let (mut pos, mut n_recv) = (0usize, 0u64);
            while pos < recv.len() {
                let (gid, d, sub, nv) = (
                    recv[pos],
                    recv[pos + 1] as u8,
                    recv[pos + 2] as u32,
                    recv[pos + 3] as usize,
                );
                let verts = &recv[pos + 4..pos + 4 + nv];
                (pos, n_recv) = (pos + 4 + nv, n_recv + 1);
                assert!(begin <= gid && gid < end, "{ctx}");
                let (od, ref ov, osub) = meta[(gid - begin) as usize];
                assert_eq!(
                    (od, ov.as_slice(), osub),
                    (d, verts, sub),
                    "{ctx}: gid {gid}"
                );
            }
            assert_eq!(comm.sum(n_recv), total_ghosts, "{ctx}: record count");
        }
    }
}

/// M14 A4: verifies every ghost DOF's global number via a forward `u32` scatter and via an
/// `all_to_all_v` owner check matching canonical entity vertex origin ids and sub-entity DOF index.
pub fn check_ghosts<C: Comm>(comm: &C, client: &Client) {
    run_all_meshes!(comm, client, check_ghosts_mesh);
}

fn check_writers_mesh<F: Real, TD: TopoDim + EmbeddedIn<GD>, GD: Dim, C: Comm>(
    comm: &C,
    client: &Client,
    name: &'static str,
    host: &HostMesh,
    has_vec: bool,
) {
    for ghosts in SHARED_MODES {
        let mesh = build_mesh::<F, TD, GD, C>(comm, client, host, ghosts);
        for (fam, cont) in space_cases(has_vec) {
            let ctx = format!("{name} {ghosts:?} {fam:?} {cont:?} r{}", comm.rank());
            let sp = FunctionSpace::new(&mesh, fam, cont, &[]).unwrap();
            let (num_owned, num_local) = (sp.index_map().num_owned(), sp.index_map().num_local());
            let (mut count, mut flagged) = (vec![0usize; num_local], vec![None; num_local]);
            let mut minimal: Vec<Option<(bool, usize, usize, usize)>> = vec![None; num_local];

            for (b, cb) in mesh.cell_blocks().iter().enumerate() {
                let dm = sp.dofmap(b);
                let (dim, n_cells, n_owned) = (
                    dm.element.dim(),
                    cb.index_map.num_local(),
                    cb.index_map.num_owned(),
                );
                let ((ds, dofs), (ws, writers)) = (dl(&dm.dofs), dl(&dm.writers));
                assert_eq!(ws, dim.div_ceil(32), "{ctx}");
                if dim % 32 != 0 {
                    let mask = !((1u32 << (dim % 32)) - 1);
                    assert!(
                        (0..n_cells).all(|c| writers[c * ws + ws - 1] & mask == 0),
                        "{ctx}"
                    );
                }
                for c in 0..n_cells {
                    let is_ghost = c >= n_owned;
                    for (slot, &dof_u) in dofs[c * ds..c * ds + dim].iter().enumerate() {
                        let dof = dof_u as usize;
                        assert!(dof < num_local, "{ctx}");
                        let key = (is_ghost, b, c, slot);
                        minimal[dof] = Some(minimal[dof].map_or(key, |p| p.min(key)));
                        if ((writers[c * ws + slot / 32] >> (slot % 32)) & 1) != 0 {
                            count[dof] += 1;
                            flagged[dof] = Some(key);
                        }
                    }
                }
            }
            for dof in 0..num_owned {
                assert_eq!(count[dof], 1, "{ctx}: dof {dof}");
                let fk = flagged[dof].unwrap();
                assert!(!fk.0 && Some(fk) == minimal[dof], "{ctx}: dof {dof}");
            }
            assert!(count[num_owned..].iter().all(|&n| n == 0), "{ctx}");
        }
    }
}

/// M14 A9: verifies that every owned DOF has exactly one writer slot (on an owned cell and
/// minimal in `(is_ghost, block, cell, slot)`), every ghost DOF has zero writers, and unused high
/// bits in every `writers` word are zero.
pub fn check_writers<C: Comm>(comm: &C, client: &Client) {
    run_all_meshes!(comm, client, check_writers_mesh);
}

fn assert_bits_eq<F: Real>(got: F, want: F, ctx: &str) {
    let (g, w) = (got.widen(), want.widen());
    assert!(
        !g.is_nan() && !w.is_nan() && g.to_bits() == w.to_bits(),
        "{ctx}: {g} != {w}"
    );
}

fn check_complex_halo_mesh<F, TD, GD, C>(comm: &C, client: &Client, name: &str, host: &HostMesh)
where
    F: Real + FieldScalar<Real = F>,
    Complex<F>: FieldScalar<Real = F>,
    TD: TopoDim + EmbeddedIn<GD>,
    GD: Dim,
    C: Comm,
{
    let mesh = build_mesh::<F, TD, GD, C>(comm, client, host, GhostMode::SharedFacet);
    let lag2 = ef(Family::Lagrange, 2, Variant::Nodal(NodeFamily::Equispaced));
    let n1_2 = ef(Family::N1curl, 2, Variant::Legendre);
    let (zero, sent_re, sent_im) = (F::narrow(0.0), F::narrow(-123_456.5), F::narrow(654_321.5));

    for &(fam, bshape) in &[(lag2, &[][..]), (lag2, &[3][..]), (n1_2, &[][..])] {
        let ctx = format!("{name} {fam:?} {bshape:?} r{}", comm.rank());
        let sp = FunctionSpace::new(&mesh, fam, Continuity::Continuous, bshape).unwrap();
        let im = sp.index_map();
        let (owned, local, bs, begin) = (
            im.num_owned(),
            im.num_local(),
            sp.block_size(),
            im.owned_range().0,
        );
        if comm.size() > 1 {
            assert!(comm.sum(im.ghosts().len() as u64) > 0, "{ctx}");
        }
        // Non-dyadic values so partial sums round differently if addition order changes.
        let val_re = |g: i64, c: usize| F::narrow(((g * 7 + c as i64 * 13 + 3) as f64) / 3.0 - 1.7);
        let val_im = |g: i64, c: usize| F::narrow(((g * 11 - c as i64 * 5 + 1) as f64) / 7.0 + 0.3);

        let (mut re_h, mut im_h) = (vec![sent_re; local * bs], vec![sent_im; local * bs]);
        let mut cx_h = vec![zero; local * bs * 2];
        for i in 0..local * bs {
            (cx_h[i * 2], cx_h[i * 2 + 1]) = (sent_re, sent_im);
        }
        for i in 0..owned {
            for c in 0..bs {
                let (rv, iv, k) = (
                    val_re(begin + i as i64, c),
                    val_im(begin + i as i64, c),
                    i * bs + c,
                );
                (re_h[k], im_h[k], cx_h[k * 2], cx_h[k * 2 + 1]) = (rv, iv, rv, iv);
            }
        }
        let buf = |v: &[F]| DeviceBuffer::from_host(client, v).unwrap();
        let mut gf_re = GridFunction::<_, F>::from_coefficients(&sp, buf(&re_h)).unwrap();
        let mut gf_im = GridFunction::<_, F>::from_coefficients(&sp, buf(&im_h)).unwrap();
        let mut gf_cx = GridFunction::<_, Complex<F>>::from_coefficients(&sp, buf(&cx_h)).unwrap();
        gf_re.update_ghosts().unwrap();
        gf_im.update_ghosts().unwrap();
        gf_cx.update_ghosts().unwrap();

        let (got_re, got_im, got_cx) = (
            gf_re.coefficients().to_host().unwrap(),
            gf_im.coefficients().to_host().unwrap(),
            gf_cx.coefficients().to_host().unwrap(),
        );
        for i in 0..local * bs {
            assert_bits_eq(got_cx[i * 2], got_re[i], &ctx);
            assert_bits_eq(got_cx[i * 2 + 1], got_im[i], &ctx);
        }
        for (g, &gid) in im.ghosts().iter().enumerate() {
            for c in 0..bs {
                let idx = (owned + g) * bs + c;
                assert_bits_eq(got_re[idx], val_re(gid, c), &ctx);
                assert_bits_eq(got_im[idx], val_im(gid, c), &ctx);
            }
        }

        let r = comm.rank() as i64;
        let mut by_owner_gid: Vec<Vec<i64>> = vec![Vec::new(); comm.size()];
        let mut by_owner_val: Vec<Vec<f64>> = vec![Vec::new(); comm.size()];
        for (g, (&gid, &owner)) in im.ghosts().iter().zip(im.ghost_owners()).enumerate() {
            let u = usize::try_from(owner).unwrap();
            by_owner_gid[u].push(gid);
            for c in 0..bs {
                let idx = (owned + g) * bs + c;
                let rv = F::narrow(((r + 1) * 3 + gid.rem_euclid(17) + c as i64 + 1) as f64 / 10.0);
                let iv =
                    F::narrow(-(((r + 1) * 5 + gid.rem_euclid(13) + c as i64 + 1) as f64 / 30.0));
                (re_h[idx], im_h[idx], cx_h[idx * 2], cx_h[idx * 2 + 1]) = (rv, iv, rv, iv);
                by_owner_val[u].extend([rv.widen(), iv.widen()]);
            }
        }
        let gcounts: Vec<usize> = by_owner_gid.iter().map(Vec::len).collect();
        let vcounts: Vec<usize> = by_owner_val.iter().map(Vec::len).collect();
        let (recv_gid, _) = comm.all_to_all_v(&by_owner_gid.concat(), &gcounts).unwrap();
        let (recv_val, _) = comm.all_to_all_v(&by_owner_val.concat(), &vcounts).unwrap();
        let mut want_re: Vec<f64> = re_h[..owned * bs].iter().map(|v| v.widen()).collect();
        let mut want_im: Vec<f64> = im_h[..owned * bs].iter().map(|v| v.widen()).collect();
        for (k, &gid) in recv_gid.iter().enumerate() {
            let loc = usize::try_from(gid - begin).unwrap();
            for c in 0..bs {
                want_re[loc * bs + c] += recv_val[(k * bs + c) * 2];
                want_im[loc * bs + c] += recv_val[(k * bs + c) * 2 + 1];
            }
        }
        (
            *gf_re.coefficients_mut(),
            *gf_im.coefficients_mut(),
            *gf_cx.coefficients_mut(),
        ) = (buf(&re_h), buf(&im_h), buf(&cx_h));
        gf_re.accumulate_ghosts().unwrap();
        gf_im.accumulate_ghosts().unwrap();
        gf_cx.accumulate_ghosts().unwrap();

        let (acc_re, acc_im, acc_cx) = (
            gf_re.coefficients().to_host().unwrap(),
            gf_im.coefficients().to_host().unwrap(),
            gf_cx.coefficients().to_host().unwrap(),
        );
        for i in owned * bs..local * bs {
            for v in [acc_re[i], acc_im[i], acc_cx[i * 2], acc_cx[i * 2 + 1]] {
                assert_bits_eq(v, zero, &ctx);
            }
        }
        let tol = if size_of::<F>() == 4 {
            TOL_F32
        } else {
            TOL_F64
        };
        let mut changed = false;
        for i in 0..owned * bs {
            assert_bits_eq(acc_cx[i * 2], acc_re[i], &ctx);
            assert_bits_eq(acc_cx[i * 2 + 1], acc_im[i], &ctx);
            assert!(
                (acc_re[i].widen() - want_re[i]).abs() <= tol * (1.0 + want_re[i].abs()),
                "{ctx}: acc_re[{i}]={} want={}",
                acc_re[i].widen(),
                want_re[i]
            );
            assert!(
                (acc_im[i].widen() - want_im[i]).abs() <= tol * (1.0 + want_im[i].abs()),
                "{ctx}: acc_im[{i}]={} want={}",
                acc_im[i].widen(),
                want_im[i]
            );
            changed |= acc_re[i].widen().to_bits() != re_h[i].widen().to_bits()
                || acc_im[i].widen().to_bits() != im_h[i].widen().to_bits();
        }
        if comm.size() > 1 {
            assert_eq!(comm.max(u32::from(changed)), 1, "{ctx}");
        }
    }
}

/// M14 A13: verifies that `GridFunction<_, Complex<F>>`'s forward (`update_ghosts`) and reverse
/// (`accumulate_ghosts`, with strict `+0.0` ghost zeroing) halo exchanges are bitwise identical to
/// two real `GridFunction<_, F>`s in `f32` and (where supported) `f64`.
pub fn check_complex_halo<C: Comm>(comm: &C, client: &Client) {
    let (tri, tet, hex) = (
        square_box(Cell2::Triangle, 3, 1),
        cube_box(Cell3::Tetrahedron, 2, 1),
        cube_box(Cell3::Hexahedron, 2, 1),
    );
    macro_rules! run_f {
        ($f:ty) => {
            check_complex_halo_mesh::<$f, D2, D2, C>(comm, client, "tri_box", &tri);
            check_complex_halo_mesh::<$f, D3, D3, C>(comm, client, "tet_box", &tet);
            check_complex_halo_mesh::<$f, D3, D3, C>(comm, client, "hex_box", &hex);
        };
    }
    run_f!(f32);
    if supports::<f64>(client) {
        run_f!(f64);
    }
}

#[cfg(test)]
mod tests {
    use super::compose_perm;
    use tetraloma::{CellType, Element, ElementKey, Family, NodeFamily, Variant};
    use tetraloma_refcell::num_sub_entities;

    #[test]
    fn compose_perm_handles_signed_permutation_and_dense_faces() {
        let get = |family, cell, degree, variant| {
            Element::get(ElementKey {
                family,
                cell,
                degree,
                variant,
            })
            .unwrap()
        };
        let eq = Variant::Nodal(NodeFamily::Equispaced);
        let cp = |el: &Element, d, ty, w, k| compose_perm(el, d, ty, w, 0, k);

        // Lagrange P4 tet: edge reversal [2, 1, 0]; triangle face R=[2,0,1], S=[0,2,1] => R^2=[1,2,0], M_R M_S=[1,0,2].
        let lag4 = get(Family::Lagrange, CellType::Tetrahedron, 4, eq);
        let ts = num_sub_entities(CellType::Tetrahedron, 1);
        assert_eq!(cp(&lag4, 1, CellType::Interval, 1, 3), [2, 1, 0]);
        assert_eq!(cp(&lag4, 2, CellType::Triangle, 1 << ts, 3), [2, 0, 1]);
        assert_eq!(cp(&lag4, 2, CellType::Triangle, 2 << ts, 3), [1, 2, 0]);
        assert_eq!(cp(&lag4, 2, CellType::Triangle, 0b101 << ts, 3), [1, 0, 2]);

        // Lagrange P3 hex: quad face R=[2,0,3,1], S=[0,2,1,3] => R^2=[3,2,1,0], R^3=[1,3,0,2], M_R M_S=[1,0,3,2].
        let lag3 = get(Family::Lagrange, CellType::Hexahedron, 3, eq);
        let hs = num_sub_entities(CellType::Hexahedron, 1);
        assert_eq!(
            cp(&lag3, 2, CellType::Quadrilateral, 1 << hs, 4),
            [2, 0, 3, 1]
        );
        assert_eq!(
            cp(&lag3, 2, CellType::Quadrilateral, 2 << hs, 4),
            [3, 2, 1, 0]
        );
        assert_eq!(
            cp(&lag3, 2, CellType::Quadrilateral, 3 << hs, 4),
            [1, 3, 0, 2]
        );
        assert_eq!(
            cp(&lag3, 2, CellType::Quadrilateral, 0b101 << hs, 4),
            [1, 0, 3, 2]
        );

        // Non-zero sub-entity indices check A.6 bit offsets (edges 0..n_e, faces n_e + 3*f).
        assert_eq!(
            compose_perm(&lag4, 1, CellType::Interval, 1 << 5, 5, 3),
            [2, 1, 0]
        );
        assert_eq!(
            compose_perm(&lag4, 2, CellType::Triangle, 0b101 << (ts + 3 * 3), 3, 3),
            [1, 0, 2]
        );
        assert_eq!(
            compose_perm(&lag3, 1, CellType::Interval, 1 << 11, 11, 2),
            [1, 0]
        );
        assert_eq!(
            compose_perm(
                &lag3,
                2,
                CellType::Quadrilateral,
                0b101 << (hs + 3 * 5),
                5,
                4
            ),
            [1, 0, 3, 2]
        );

        // N1curl P2 tet: Legendre edge reversal keeps [0, 1]; Dense triangle face stays identity.
        let n1 = get(Family::N1curl, CellType::Tetrahedron, 2, Variant::Legendre);
        assert_eq!(cp(&n1, 1, CellType::Interval, 1, 2), [0, 1]);
        for bits in 0..6u32 {
            assert_eq!(cp(&n1, 2, CellType::Triangle, bits << ts, 2), [0, 1]);
        }
    }
}
