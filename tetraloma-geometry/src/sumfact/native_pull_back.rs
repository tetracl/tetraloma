//! The tensor pull-back of the native CPU backend (docs/plans/M25.md, T2; ADR-0049): the set-up
//! and the coordinate map of [`pull_back`](super::pull_back) for the cells of one register, with
//! fused `fma`.

use tetraloma_device::native_simd::{SimdArch, SimdVec};
use tetraloma_dims::CellType;

use crate::basis_eval::native::{Map, Recurrences, dubiner, legendre};
use crate::native_factors::NativeReal;

/// The data of [`pull_back_data`](super::pull_back::pull_back_data), its integers decoded once
/// per launch.
pub(crate) struct TensorSetUp<'a, F> {
    /// C₁′ of the interval, n × n.
    line: &'a [F],
    /// C'_tri of the triangle on prisms, nt × nt.
    triangle: Option<&'a [F]>,
    /// The node at each lexicographic index.
    perm: Vec<usize>,
    n: usize,
}

impl<'a, F: NativeReal> TensorSetUp<'a, F> {
    /// Reads `data` of `cell` with `nodes` nodes, n = `n` per direction, in dimension `gd`.
    pub(crate) fn parse(data: &'a [F], cell: CellType, nodes: usize, n: usize, gd: usize) -> Self {
        let (line, rest) = data[2 + gd..].split_at(n * n);
        let (perm, rest) = rest.split_at(nodes);
        let nt = n * (n + 1) / 2;
        TensorSetUp {
            line,
            triangle: (cell == CellType::Prism).then(|| &rest[..nt * nt]),
            perm: perm.iter().map(|k| k.widen() as usize).collect(),
            n,
        }
    }

    /// The coordinate map's coefficients a = C'x of one register of cells, both `[k][g]`, one
    /// direction at a time. `scratch` holds twice the nodes.
    #[inline(always)]
    pub(crate) fn apply<A: SimdArch, const TD: usize, const GD: usize>(
        &self,
        arch: A,
        x: &[F::V<A>],
        a: &mut [F::V<A>],
        scratch: &mut [F::V<A>],
    ) {
        let (n, nodes) = (self.n, self.perm.len());
        let (from, to) = scratch.split_at_mut(nodes);
        let to = &mut to[..nodes];
        // (C, its size, the step of its index) of each direction.
        let nt = n * (n + 1) / 2;
        let line = self.line;
        let (steps, directions) = match self.triangle {
            Some(triangle) => ([(triangle, nt, 1), (line, n, nt), (line, n, 0)], 2),
            None => ([(line, n, 1), (line, n, n), (line, n, n * n)], TD),
        };
        for g in 0..GD {
            for (v, &k) in from.iter_mut().zip(&self.perm) {
                *v = x[k * GD + g];
            }
            let (mut from, mut to) = (&mut *from, &mut *to);
            for &(c, len, inner) in &steps[..directions] {
                contract::<F, A>(arch, c, len, inner, from, to);
                std::mem::swap(&mut from, &mut to);
            }
            for (a, v) in a[g..].iter_mut().step_by(GD).zip(&*from) {
                *a = *v;
            }
        }
    }
}

/// `to[k]` = Σ_i `c`(k, i) `from[i]` along one direction of `len` indices, whose step is `inner`;
/// `c` is row-major `len` × `len`.
#[inline(always)]
fn contract<F: NativeReal, A: SimdArch>(
    arch: A,
    c: &[F],
    len: usize,
    inner: usize,
    from: &[F::V<A>],
    to: &mut [F::V<A>],
) {
    let planes = from.chunks_exact(len * inner);
    for (from, to) in planes.zip(to.chunks_exact_mut(len * inner)) {
        for (row, to) in c.chunks_exact(len).zip(to.chunks_exact_mut(inner)) {
            for (i, (&c, from)) in row.iter().zip(from.chunks_exact(inner)).enumerate() {
                let c = F::V::<A>::splat(arch, c);
                for (to, from) in to.iter_mut().zip(from) {
                    *to = if i == 0 {
                        c.mul(*from)
                    } else {
                        c.fma(*from, *to)
                    };
                }
            }
        }
    }
}

/// Adds `v[i]` · `row[from]` to `out[to]` for each (i, from, to) of `terms`: one function of an
/// outer direction, its value (0) or derivative (1), times the sums over the inner ones.
#[inline(always)]
fn combine<F: NativeReal, A: SimdArch, const G: usize>(
    out: &mut Map<F::V<A>>,
    v: &[F::V<A>; 4],
    row: &Map<F::V<A>>,
    terms: &[(usize, usize, usize)],
) {
    for (out, row) in out[..G].iter_mut().zip(row) {
        for &(i, from, to) in terms {
            out[to] = v[i].fma(row[from], out[to]);
        }
    }
}

/// `sum` + Σ_k v_k(ξ) a(k, g) over the functions `basis` of the innermost direction, or of the
/// triangle, with the first `D` derivatives.
#[inline(always)]
fn innermost<F: NativeReal, A: SimdArch, const G: usize, const D: usize>(
    mut sum: Map<F::V<A>>,
    basis: &[[F::V<A>; 4]],
    a: &[F::V<A>],
) -> Map<F::V<A>> {
    for (v, a) in basis.iter().zip(a.as_chunks::<G>().0) {
        for (sum, a) in sum.iter_mut().zip(a) {
            for (sum, v) in sum[..=D].iter_mut().zip(v) {
                *sum = v.fma(*a, *sum);
            }
        }
    }
    sum
}

/// The values and derivatives along ξ_0 and ξ_1 of one plane of coefficients.
#[inline(always)]
fn plane<F: NativeReal, A: SimdArch, const G: usize>(
    zero: &Map<F::V<A>>,
    lx: &[[F::V<A>; 4]],
    ly: &[[F::V<A>; 4]],
    a: &[F::V<A>],
) -> Map<F::V<A>> {
    let mut plane = *zero;
    for (y, a) in ly.iter().zip(a.chunks_exact(lx.len() * G)) {
        let line = innermost::<F, A, G, 1>(*zero, lx, a);
        combine::<F, A, G>(&mut plane, y, &line, &[(0, 0, 0), (0, 1, 1), (1, 0, 2)]);
    }
    plane
}

/// The coordinate map at ξ in the layout of [`Map`], from the coefficients of
/// [`TensorSetUp::apply`], contracted one direction at a time (`pull_back::tensor_map`).
/// `scratch` as for `basis_eval::native::expansion`.
#[inline(always)]
pub(crate) fn tensor_map<F: NativeReal, A: SimdArch, const TD: usize, const GD: usize>(
    arch: A,
    r: &Recurrences<F>,
    cell: CellType,
    n: usize,
    xi: &[F::V<A>; 3],
    a: &[F::V<A>],
    scratch: &mut [[F::V<A>; 4]],
) -> Map<F::V<A>> {
    let zero: Map<F::V<A>> = [[F::V::<A>::splat(arch, F::default()); 4]; 3];
    let mut e = zero;
    if cell == CellType::Prism {
        let nt = n * (n + 1) / 2;
        let (tri, lz) = scratch.split_at_mut(nt);
        dubiner(arch, r, xi[0], xi[1], tri);
        legendre(arch, r, xi[2], lz);
        for (z, a) in lz.iter().zip(a.chunks_exact(nt * GD)) {
            let layer = innermost::<F, A, GD, 2>(zero, tri, a);
            let terms = [(0, 0, 0), (0, 1, 1), (0, 2, 2), (1, 0, 3)];
            combine::<F, A, GD>(&mut e, z, &layer, &terms);
        }
        return e;
    }
    let (lx, rest) = scratch.split_at_mut(n);
    let (ly, lz) = rest.split_at_mut(n);
    legendre(arch, r, xi[0], lx);
    legendre(arch, r, xi[1], ly);
    if TD == 2 {
        return plane::<F, A, GD>(&zero, lx, ly, a);
    }
    legendre(arch, r, xi[2], lz);
    for (z, a) in lz.iter().zip(a.chunks_exact(n * n * GD)) {
        let terms = [(0, 0, 0), (0, 1, 1), (0, 2, 2), (1, 0, 3)];
        combine::<F, A, GD>(&mut e, z, &plane::<F, A, GD>(&zero, lx, ly, a), &terms);
    }
    e
}
