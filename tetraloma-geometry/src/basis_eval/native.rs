//! The basis evaluator of the native CPU backend (docs/plans/M25.md, T2; ADR-0092): the
//! orthogonal sets of [`super::expansion`], unnormalised and in the same order, at a register of
//! points.
//!
//! The recurrence constants are formed once per launch ([`Recurrences`]), divided by c0 in f64, so
//! a step needs no division. Products that feed a sum use fused `fma`. Every register width
//! performs the same operations per lane.

use tetraloma_device::native_simd::{SimdArch, SimdVec};
use tetraloma_dims::CellType;

use super::recurrence;
use crate::native_factors::NativeReal;

/// X_g at `[g][0]` and ∂X_g/∂ξ_d at `[g][1 + d]`: the layout of [`super::expansion`] by column.
pub(crate) type Map<V> = [[V; 4]; 3];

/// The largest ζ at which the pyramid's set is evaluated: 1 − 2^−10 (ADR-0039, item 15).
const PYRAMID_CLAMP: f64 = 1.0 - 1.0 / 1024.0;

/// The constants of the Jacobi recurrences with b = 0 of a launch at degree p:
/// Q_{m+1} = (α x + β s) Q_m − γ s² Q_{m−1} for 1 ≤ m < p and a ≤ 2p + 2.
pub(crate) struct Recurrences<F> {
    degree: usize,
    /// (α, β, −γ) of (a, m) at a · p + m.
    steps: Vec<[F; 3]>,
}

impl<F: NativeReal> Recurrences<F> {
    pub(crate) fn new(degree: usize) -> Self {
        let steps = (0..=2 * degree + 2)
            .flat_map(|a| (0..degree).map(move |m| (a, m)))
            .map(|(a, m)| {
                if m == 0 {
                    // Q_1 = ((a + 2) x + a s) / 2.
                    return [a as f64 / 2.0 + 1.0, a as f64 / 2.0, 0.0].map(F::narrow);
                }
                let [c0, c1, c2, c3, c4] = recurrence(m, a as i64, 0).map(|c| c as f64);
                [c1 * c2 / c0, c1 * c3 / c0, -c4 / c0].map(F::narrow)
            })
            .collect();
        Recurrences { degree, steps }
    }

    /// The vectors [`expansion`] needs as scratch on `cell`.
    pub(crate) fn scratch_len(&self, cell: CellType) -> usize {
        let n = self.degree + 1;
        match cell {
            CellType::Prism | CellType::Triangle => n * (n + 1) / 2 + n,
            _ => 3 * n,
        }
    }
}

/// The rolling state of `scaled_jacobi` at (x, s) with b = 0: Q_m and Q_{m−1}, each with its
/// derivatives along x and s.
struct Jacobi<V> {
    x: V,
    s: V,
    ss: V,
    /// (value, ∂x, ∂s) of Q_m.
    q: [V; 3],
    previous: [V; 3],
    m: usize,
    /// Where the constants of this a start.
    at: usize,
}

impl<V: Copy> Jacobi<V> {
    /// Q_0 = 1.
    #[inline(always)]
    fn new<F: NativeReal, A: SimdArch>(arch: A, r: &Recurrences<F>, a: usize, x: V, s: V) -> Self
    where
        V: SimdVec<F, Arch = A>,
    {
        let zero = V::splat(arch, F::default());
        Jacobi {
            x,
            s,
            ss: s.mul(s),
            q: [V::splat(arch, F::narrow(1.0)), zero, zero],
            previous: [zero; 3],
            m: 0,
            at: a * r.degree,
        }
    }

    /// Advances to Q_{m+1}, up to the degree of `r`.
    #[inline(always)]
    fn step<F: NativeReal, A: SimdArch>(&mut self, arch: A, r: &Recurrences<F>)
    where
        V: SimdVec<F, Arch = A>,
    {
        if self.m == r.degree {
            return;
        }
        let [alpha, beta, gamma] = r.steps[self.at + self.m].map(|c| V::splat(arch, c));
        let ([q, qx, qs], [p, px, ps]) = (self.q, self.previous);
        let linear = alpha.fma(self.x, beta.mul(self.s));
        let (gs, gss) = (gamma.mul(self.s), gamma.mul(self.ss));
        self.previous = self.q;
        self.q = [
            linear.fma(q, gss.mul(p)),
            linear.fma(qx, alpha.fma(q, gss.mul(px))),
            // ∂(s²)/∂s = 2 s.
            linear.fma(qs, beta.fma(q, gss.fma(ps, gs.add(gs).mul(p)))),
        ];
        self.m += 1;
    }
}

/// P_i(2t − 1) and its derivative along t at entries 0 and 1 of `out[i]`, i ≤ p.
#[inline(always)]
pub(crate) fn legendre<F: NativeReal, A: SimdArch>(
    arch: A,
    r: &Recurrences<F>,
    t: F::V<A>,
    out: &mut [[F::V<A>; 4]],
) {
    let one = F::V::<A>::splat(arch, F::narrow(1.0));
    let mut q = Jacobi::new(arch, r, 0, t.add(t).sub(one), one);
    for out in &mut out[..=r.degree] {
        out[0] = q.q[0];
        out[1] = q.q[1].add(q.q[1]);
        q.step(arch, r);
    }
}

/// The triangle set at (x, y) with its derivatives along x and y at entries 0–2 of `out[k]`,
/// k with i outer and j ≤ p − i inner.
#[inline(always)]
pub(crate) fn dubiner<F: NativeReal, A: SimdArch>(
    arch: A,
    r: &Recurrences<F>,
    x: F::V<A>,
    y: F::V<A>,
    out: &mut [[F::V<A>; 4]],
) {
    let one = F::V::<A>::splat(arch, F::narrow(1.0));
    let s = one.sub(y);
    let mut qa = Jacobi::new(arch, r, 0, x.add(x).sub(s), s);
    let mut out = out.iter_mut();
    for i in 0..=r.degree {
        let [a, ax, a_s] = qa.q;
        // ∂(2x − s)/∂y = 1 and ∂s/∂y = −1.
        let ay = ax.sub(a_s);
        let mut qb = Jacobi::new(arch, r, 2 * i + 1, y.add(y).sub(one), one);
        for out in out.by_ref().take(r.degree - i + 1) {
            let [b, bx, _] = qb.q;
            out[0] = a.mul(b);
            out[1] = ax.add(ax).mul(b);
            out[2] = ay.fma(b, a.mul(bx.add(bx)));
            qb.step(arch, r);
        }
        qa.step(arch, r);
    }
}

/// The sums Σ_k a(k, g) φ̃_k of `G` columns, to which the basis functions are added in order.
struct Sums<'a, V, const G: usize> {
    /// a(k, g) at k · G + g, from the next basis function on.
    a: &'a [V],
    e: Map<V>,
}

impl<V: Copy, const G: usize> Sums<'_, V, G> {
    /// Adds the next basis function: its value and derivatives, `v[..=TD]`.
    #[inline(always)]
    fn add<F: Copy + Default, const TD: usize>(&mut self, v: [V; 4])
    where
        V: SimdVec<F>,
    {
        let (a, rest) = self.a.split_at(G);
        for (e, a) in self.e.iter_mut().zip(a) {
            for (e, v) in e[..=TD].iter_mut().zip(v) {
                *e = a.fma(v, *e);
            }
        }
        self.a = rest;
    }
}

/// Σ_k a(k, g) φ̃_k(ξ) and its first derivatives for `G` columns of coefficients, a(k, g) at
/// k · G + g, on `cell` of dimension `TD`. The pyramid clamps ζ to at most 1 − 2^−10 first.
/// `scratch` has at least [`Recurrences::scratch_len`] entries.
///
/// # Panics
///
/// On point cells.
#[inline(always)]
pub(crate) fn expansion<F: NativeReal, A: SimdArch, const TD: usize, const G: usize>(
    arch: A,
    r: &Recurrences<F>,
    cell: CellType,
    xi: &[F::V<A>; 3],
    a: &[F::V<A>],
    scratch: &mut [[F::V<A>; 4]],
) -> Map<F::V<A>> {
    let n = r.degree + 1;
    let zero = F::V::<A>::splat(arch, F::default());
    let one = F::V::<A>::splat(arch, F::narrow(1.0));
    let mut sums = Sums::<_, G> {
        a,
        e: [[zero; 4]; 3],
    };
    match cell {
        CellType::Interval => {
            legendre(arch, r, xi[0], scratch);
            for x in &scratch[..n] {
                sums.add::<F, TD>([x[0], x[1], zero, zero]);
            }
        }
        CellType::Quadrilateral => {
            let (lx, ly) = scratch.split_at_mut(n);
            legendre(arch, r, xi[0], lx);
            legendre(arch, r, xi[1], ly);
            for y in &ly[..n] {
                for x in &*lx {
                    sums.add::<F, TD>([x[0].mul(y[0]), x[1].mul(y[0]), x[0].mul(y[1]), zero]);
                }
            }
        }
        CellType::Hexahedron => {
            let (lx, rest) = scratch.split_at_mut(n);
            let (ly, lz) = rest.split_at_mut(n);
            legendre(arch, r, xi[0], lx);
            legendre(arch, r, xi[1], ly);
            legendre(arch, r, xi[2], lz);
            for z in &lz[..n] {
                for y in &*ly {
                    let (yz, dyz, ydz) = (y[0].mul(z[0]), y[1].mul(z[0]), y[0].mul(z[1]));
                    for x in &*lx {
                        let v = [x[0].mul(yz), x[1].mul(yz), x[0].mul(dyz), x[0].mul(ydz)];
                        sums.add::<F, TD>(v);
                    }
                }
            }
        }
        CellType::Triangle => {
            let nt = n * (n + 1) / 2;
            dubiner(arch, r, xi[0], xi[1], scratch);
            for t in &scratch[..nt] {
                sums.add::<F, TD>([t[0], t[1], t[2], zero]);
            }
        }
        CellType::Prism => {
            let (tri, lz) = scratch.split_at_mut(n * (n + 1) / 2);
            dubiner(arch, r, xi[0], xi[1], tri);
            legendre(arch, r, xi[2], lz);
            for z in &lz[..n] {
                for t in &*tri {
                    let v = [
                        t[0].mul(z[0]),
                        t[1].mul(z[0]),
                        t[2].mul(z[0]),
                        t[0].mul(z[1]),
                    ];
                    sums.add::<F, TD>(v);
                }
            }
        }
        CellType::Tetrahedron => tetrahedron::<F, A, TD, G>(arch, r, one, xi, &mut sums),
        CellType::Pyramid => pyramid::<F, A, TD, G>(arch, r, one, xi, scratch, &mut sums),
        CellType::Point => unreachable!("no basis evaluation on point cells"),
    }
    sums.e
}

/// The tetrahedron set (`simplex::tetrahedron`).
#[inline(always)]
fn tetrahedron<F: NativeReal, A: SimdArch, const TD: usize, const G: usize>(
    arch: A,
    r: &Recurrences<F>,
    one: F::V<A>,
    [x, y, z]: &[F::V<A>; 3],
    sums: &mut Sums<'_, F::V<A>, G>,
) {
    let p = r.degree;
    let s2 = one.sub(*z);
    let s1 = one.sub(*y).sub(*z);
    let c = z.add(*z).sub(one);
    let mut qa = Jacobi::new(arch, r, 0, x.add(*x).sub(s1), s1);
    for i in 0..=p {
        let [a, ax, a_s] = qa.q;
        // ∂/∂y and ∂/∂z of Q_i(2x − s1, s1): both move s1 by −1.
        let ayz = ax.sub(a_s);
        let mut qb = Jacobi::new(arch, r, 2 * i + 1, y.add(*y).sub(s2), s2);
        for j in 0..=p - i {
            let [b, bx, b_s] = qb.q;
            let ab = a.mul(b);
            let dx = ax.add(ax).mul(b);
            let dy = ayz.fma(b, a.mul(bx.add(bx)));
            // ∂/∂z of Q_j(2y − s2, s2): s2 moves by −1.
            let dz = ayz.fma(b, a.mul(bx.sub(b_s)));
            let mut qc = Jacobi::new(arch, r, 2 * (i + j) + 2, c, one);
            for _ in 0..=p - i - j {
                let [c, cx, _] = qc.q;
                let last = dz.fma(c, ab.mul(cx.add(cx)));
                sums.add::<F, TD>([ab.mul(c), dx.mul(c), dy.mul(c), last]);
                qc.step(arch, r);
            }
            qb.step(arch, r);
        }
        qa.step(arch, r);
    }
}

/// The pyramid set (`pyramid::pyramid`).
#[inline(always)]
fn pyramid<F: NativeReal, A: SimdArch, const TD: usize, const G: usize>(
    arch: A,
    r: &Recurrences<F>,
    one: F::V<A>,
    [x, y, z]: &[F::V<A>; 3],
    scratch: &mut [[F::V<A>; 4]],
    sums: &mut Sums<'_, F::V<A>, G>,
) {
    let p = r.degree;
    let splat = |v: f64| F::V::<A>::splat(arch, F::narrow(v));
    // A NaN stays one (`SimdVec::min` would drop it).
    let top = splat(PYRAMID_CLAMP);
    let z = F::V::<A>::select(top.cmp_lt(*z), top, *z);
    let s = one.sub(z);
    let inv = one.div(s);
    // s^−n and its derivative along z, n s^−n−1, at entries 0 and 1 of row n.
    let mut power = one;
    for (n, row) in scratch[..=p].iter_mut().enumerate() {
        let next = power.mul(inv);
        row[0] = power;
        row[1] = splat(n as f64).mul(next);
        power = next;
    }
    let c = z.add(z).sub(one);
    let mut qa = Jacobi::new(arch, r, 0, x.add(*x).sub(s), s);
    for i in 0..=p {
        let [a, ax, a_s] = qa.q;
        // ∂(2x − s)/∂z = 1 and ∂s/∂z = −1.
        let az = ax.sub(a_s);
        let mut qb = Jacobi::new(arch, r, 0, y.add(*y).sub(s), s);
        for j in 0..=p {
            let (m, n) = (i.max(j), i.min(j));
            let [b, bx, b_s] = qb.q;
            let bz = bx.sub(b_s);
            // F = Q_i Q_j s^−n and its derivatives.
            let [w, dw, ..] = scratch[n];
            let ab = a.mul(b);
            let f = ab.mul(w);
            let fx = ax.add(ax).mul(b).mul(w);
            let fy = bx.add(bx).mul(a).mul(w);
            let fz = az.fma(b, a.mul(bz)).fma(w, ab.mul(dw));
            let mut qc = Jacobi::new(arch, r, 2 * m + 2, c, one);
            for _ in 0..=p - m {
                let [c, cx, _] = qc.q;
                let last = fz.fma(c, f.mul(cx.add(cx)));
                sums.add::<F, TD>([f.mul(c), fx.mul(c), fy.mul(c), last]);
                qc.step(arch, r);
            }
            qb.step(arch, r);
        }
        qa.step(arch, r);
    }
}

/// Σ_k `a`_k φ̃_k and its derivatives at the points of `points`, rows `[d][point]`, on `client`'s
/// pool: rows `[deriv][point]` of `out`. `live` as for `LaunchPlan::elementwise`. For the unit
/// tests and `crate::bench`.
#[cfg(any(test, feature = "bench"))]
pub(crate) fn interpolate<F: tetraloma_device::Real>(
    client: &tetraloma_device::Client,
    cell: CellType,
    degree: u32,
    points: &tetraloma_device::DeviceBuffer<F>,
    a: &tetraloma_device::DeviceBuffer<F>,
    out: &tetraloma_device::DeviceBuffer<F>,
    live: usize,
) -> tetraloma_topology::Result<()> {
    use crate::native_factors::with_native_real;
    use tetraloma_device::native_exec::{Access, NativePlan, borrow};
    use tetraloma_device::{KernelKind, VECTOR_PAD};

    let td = tetraloma_refcell::tdim(cell);
    let stride = points.len() / td;
    let size = size_of::<F>();
    let plan =
        NativePlan::elementwise(client, KernelKind::PullBack, stride, size, VECTOR_PAD, live)?;
    let mut target = out.share();
    let [x, w, mut out] = borrow([
        Access::read(points)?,
        Access::read(a)?,
        Access::write(&mut target)?,
    ])?;
    with_native_real!(F, T => {
        let r = Recurrences::<T>::new(degree as usize);
        let nodes = tetraloma_refcell::num_lagrange_nodes(cell, degree);
        let (x, w) = (&x.slice::<T>()[..td * stride], &w.slice::<T>()[..nodes]);
        let out = &mut out.slice_mut::<T>()[..(td + 1) * stride];
        match td {
            1 => rows::<T, 1, 2>(&plan, cell, &r, x, w, out),
            2 => rows::<T, 2, 3>(&plan, cell, &r, x, w, out),
            _ => rows::<T, 3, 4>(&plan, cell, &r, x, w, out),
        }
    });
    Ok(())
}

/// [`interpolate`] with `ROWS` = `TD` + 1 output rows.
#[cfg(any(test, feature = "bench"))]
fn rows<F: NativeReal, const TD: usize, const ROWS: usize>(
    plan: &tetraloma_device::native_exec::NativePlan,
    cell: CellType,
    r: &Recurrences<F>,
    points: &[F],
    a: &[F],
    out: &mut [F],
) {
    use tetraloma_device::native_simd::Chunk;

    struct Block<'a, 'b, F, const TD: usize, const ROWS: usize> {
        cell: CellType,
        r: &'a Recurrences<F>,
        points: &'a [F],
        a: &'a [F],
        stride: usize,
        first: usize,
        width: usize,
        out: &'a mut [&'b mut [F]; ROWS],
    }

    impl<F: NativeReal, const TD: usize, const ROWS: usize> Chunk for Block<'_, '_, F, TD, ROWS> {
        type Output = ();

        #[inline(always)]
        fn run<A: SimdArch>(self, arch: A) {
            let zero = F::V::<A>::splat(arch, F::default());
            let a: Vec<_> = self.a.iter().map(|&a| F::V::<A>::splat(arch, a)).collect();
            let mut scratch = vec![[zero; 4]; self.r.scratch_len(self.cell)];
            let len = self.out[0].len();
            let lanes = F::V::<A>::LANES.min(self.width);
            for at in (0..len).step_by(lanes) {
                let to = len.min(at + lanes);
                let mut xi = [zero; 3];
                for (d, xi) in xi[..TD].iter_mut().enumerate() {
                    let row = d * self.stride + self.first;
                    *xi = F::V::<A>::load_masked(arch, &self.points[row + at..row + to]);
                }
                let e = expansion::<F, A, TD, 1>(arch, self.r, self.cell, &xi, &a, &mut scratch);
                for (out, e) in self.out.iter_mut().zip(e[0]) {
                    e.store_masked(&mut out[at..to]);
                }
            }
        }
    }

    let stride = out.len() / ROWS;
    let mut parts = out.chunks_exact_mut(stride);
    let parts = std::array::from_fn(|_| parts.next().expect("a row per derivative"));
    plan.for_each_slices_mut::<F, ROWS>(parts, |first, out| {
        plan.dispatch_simd(Block::<F, TD, ROWS> {
            cell,
            r,
            points,
            a,
            stride,
            first,
            width: plan.vector_size(),
            out,
        });
    });
}
