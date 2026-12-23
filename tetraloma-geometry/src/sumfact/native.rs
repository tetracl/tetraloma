//! The sum-factorised factor kernels of the native CPU backend (docs/plans/M25.md, T1): the
//! contractions of [`tensor`](super::tensor) and [`prism`](super::prism), in the same order, with
//! fused `fma`.

use tetraloma_device::native_simd::{SimdArch, SimdVec};

use super::LEVEL_LEN;
use crate::native_factors::{Matrix, NativeReal, Nodes, Sink};

/// The table of [`TensorFactors::table`](super::TensorFactors::table), its integers decoded once
/// per launch.
pub(crate) struct Tensor<'a, F> {
    tab: &'a [F],
    /// Nodes per direction.
    n: usize,
    /// The node at each lexicographic index.
    perm: Vec<usize>,
    pub(crate) blocks: Vec<Block>,
    /// Whether level 0 is a triangle.
    pub(crate) prism: bool,
}

/// One tensor block of the points.
pub(crate) struct Block {
    offset: usize,
    levels: Vec<Level>,
}

/// One direction, or the triangle of a prism.
struct Level {
    points: usize,
    /// The step of the point index.
    stride: usize,
    /// Where the 1D values start in the table; the derivatives follow.
    at: usize,
    /// The step of the lexicographic node index.
    lex: usize,
    dim: usize,
}

impl<'a, F: NativeReal> Tensor<'a, F> {
    /// Reads the table `tab` of cells of dimension `td` with `nodes` nodes.
    pub(crate) fn parse(tab: &'a [F], td: usize, nodes: usize, prism: bool) -> Self {
        let int = |i: usize| tab[i].widen() as usize;
        let levels = if prism { 2 } else { td };
        let blocks = (0..int(0))
            .map(|b| {
                let h = 2 + b * (1 + LEVEL_LEN * levels);
                let level = |l: usize| {
                    let [points, stride, at, lex, dim] =
                        std::array::from_fn(|i| int(h + 1 + l * LEVEL_LEN + i));
                    Level {
                        points,
                        stride,
                        at,
                        lex,
                        dim,
                    }
                };
                Block {
                    offset: int(h),
                    levels: (0..levels).map(level).collect(),
                }
            })
            .collect();
        let perm: Vec<usize> = (0..nodes).map(|i| int(int(1) + i)).collect();
        // nodes = n^td, or n² (n + 1) / 2 on a prism.
        let count = |n: usize| {
            if prism {
                n * n * (n + 1) / 2
            } else {
                n.pow(td as u32)
            }
        };
        let n = (1..).find(|&n| count(n) >= nodes).expect("a node count");
        assert_eq!(count(n), nodes, "nodes of a tensor cell");
        Tensor {
            tab,
            n,
            perm,
            blocks,
            prism,
        }
    }

    /// The vectors of partial sums a worker needs in dimension `gd`.
    pub(crate) fn scratch_len(&self, gd: usize) -> usize {
        let n = self.n;
        match self.blocks.first() {
            None => 0,
            Some(_) if self.prism => 3 * gd * n,
            Some(b) if b.levels.len() == 2 => 2 * gd * n,
            Some(_) => 2 * gd * n * n + 3 * gd * n,
        }
    }

    /// The `n` values at point `i` of `level`, and derivative `d` (0 for the values).
    #[inline(always)]
    fn row(&self, level: &Level, n: usize, d: usize, i: usize) -> &'a [F] {
        &self.tab[level.at + (d * level.points + i) * n..][..n]
    }
}

/// Σ_a w_a y_a from the product of a = 0, in ascending order.
#[inline(always)]
fn dot<F: NativeReal, A: SimdArch>(arch: A, y: &[F::V<A>], w: &[F]) -> F::V<A> {
    let mut sum = y[0].mul(F::V::<A>::splat(arch, w[0]));
    for (y, &w) in y.iter().zip(w).skip(1) {
        sum = y.fma(F::V::<A>::splat(arch, w), sum);
    }
    sum
}

/// `sum` + y · w, or the product alone for the `first` term.
#[inline(always)]
fn accumulate<F: Copy + Default, V: SimdVec<F>>(sum: &mut V, y: V, w: V, first: bool) {
    *sum = if first { y.mul(w) } else { y.fma(w, *sum) };
}

/// `tensor::block_2d` for the cells of one step.
#[inline(always)]
pub(crate) fn block_2d<F: NativeReal, A: SimdArch, const TD: usize, const GD: usize>(
    x: &Nodes<'_, F>,
    t: &Tensor<'_, F>,
    block: &Block,
    scratch: &mut [F::V<A>],
    sink: &mut Sink<'_, F, A, TD, GD>,
) {
    let (arch, n, points) = (sink.arch, t.n, sink.f.is_points());
    let [l0, l1] = &block.levels[..] else {
        unreachable!("two levels")
    };
    let splat = F::V::<A>::splat;
    // A_1(g, a) at g · n + a, with φ_1 and φ_1'.
    let (a1v, a1d) = scratch.split_at_mut(GD * n);
    let mut j: Matrix<F::V<A>> = [splat(arch, F::default()); 9];
    for i1 in 0..l1.points {
        let (w1, d1) = (t.row(l1, n, 0, i1), t.row(l1, n, 1, i1));
        for a in 0..n {
            for b in 0..n {
                let k = t.perm[a * l0.lex + b * l1.lex];
                let (w, wd) = (splat(arch, w1[b]), splat(arch, d1[b]));
                for g in 0..GD {
                    let x = x.load(arch, k * GD + g);
                    accumulate(&mut a1v[g * n + a], x, w, b == 0);
                    if !points {
                        accumulate(&mut a1d[g * n + a], x, wd, b == 0);
                    }
                }
            }
        }
        for i0 in 0..l0.points {
            let (w0, d0) = (t.row(l0, n, 0, i0), t.row(l0, n, 1, i0));
            for g in 0..GD {
                let v = &a1v[g * n..][..n];
                if points {
                    j[g] = dot::<F, A>(arch, v, w0);
                } else {
                    j[l0.dim * GD + g] = dot::<F, A>(arch, v, d0);
                    j[l1.dim * GD + g] = dot::<F, A>(arch, &a1d[g * n..][..n], w0);
                }
            }
            sink.store(block.offset + i0 * l0.stride + i1 * l1.stride, &j);
        }
    }
}

/// `tensor::block_3d` for the cells of one step.
#[inline(always)]
pub(crate) fn block_3d<F: NativeReal, A: SimdArch, const TD: usize, const GD: usize>(
    x: &Nodes<'_, F>,
    t: &Tensor<'_, F>,
    block: &Block,
    scratch: &mut [F::V<A>],
    sink: &mut Sink<'_, F, A, TD, GD>,
) {
    let (arch, n, points) = (sink.arch, t.n, sink.f.is_points());
    let [l0, l1, l2] = &block.levels[..] else {
        unreachable!("three levels")
    };
    let splat = F::V::<A>::splat;
    // A_2(g, a, b) at (g · n + b) · n + a, with φ_2 and φ_2'.
    let (a2v, rest) = scratch.split_at_mut(GD * n * n);
    let (a2d, rest) = rest.split_at_mut(GD * n * n);
    // A_1(g, a) at g · n + a: values, the level-1 derivative and the level-2 derivative.
    let (a1vv, rest) = rest.split_at_mut(GD * n);
    let (a1vd, a1dv) = rest.split_at_mut(GD * n);
    let mut j: Matrix<F::V<A>> = [splat(arch, F::default()); 9];
    for i2 in 0..l2.points {
        let (w2, d2) = (t.row(l2, n, 0, i2), t.row(l2, n, 1, i2));
        for b in 0..n {
            for a in 0..n {
                for c in 0..n {
                    let k = t.perm[a * l0.lex + b * l1.lex + c * l2.lex];
                    let (w, wd) = (splat(arch, w2[c]), splat(arch, d2[c]));
                    for g in 0..GD {
                        let x = x.load(arch, k * GD + g);
                        let at = (g * n + b) * n + a;
                        accumulate(&mut a2v[at], x, w, c == 0);
                        if !points {
                            accumulate(&mut a2d[at], x, wd, c == 0);
                        }
                    }
                }
            }
        }
        for i1 in 0..l1.points {
            let (w1, d1) = (t.row(l1, n, 0, i1), t.row(l1, n, 1, i1));
            for b in 0..n {
                let (w, wd) = (splat(arch, w1[b]), splat(arch, d1[b]));
                for g in 0..GD {
                    for a in 0..n {
                        let (at, y) = (g * n + a, a2v[(g * n + b) * n + a]);
                        accumulate(&mut a1vv[at], y, w, b == 0);
                        if !points {
                            accumulate(&mut a1vd[at], y, wd, b == 0);
                            accumulate(&mut a1dv[at], a2d[(g * n + b) * n + a], w, b == 0);
                        }
                    }
                }
            }
            for i0 in 0..l0.points {
                let (w0, d0) = (t.row(l0, n, 0, i0), t.row(l0, n, 1, i0));
                for g in 0..GD {
                    let line = g * n..(g + 1) * n;
                    let v = &a1vv[line.clone()];
                    if points {
                        j[g] = dot::<F, A>(arch, v, w0);
                    } else {
                        j[l0.dim * GD + g] = dot::<F, A>(arch, v, d0);
                        j[l1.dim * GD + g] = dot::<F, A>(arch, &a1vd[line.clone()], w0);
                        j[l2.dim * GD + g] = dot::<F, A>(arch, &a1dv[line], w0);
                    }
                }
                let q = block.offset + i0 * l0.stride + i1 * l1.stride + i2 * l2.stride;
                sink.store(q, &j);
            }
        }
    }
}

/// `prism::block_prism` for the cells of one step.
#[inline(always)]
pub(crate) fn block_prism<F: NativeReal, A: SimdArch, const TD: usize, const GD: usize>(
    x: &Nodes<'_, F>,
    t: &Tensor<'_, F>,
    block: &Block,
    scratch: &mut [F::V<A>],
    sink: &mut Sink<'_, F, A, TD, GD>,
) {
    let (arch, n, points) = (sink.arch, t.n, sink.f.is_points());
    let nt = n * (n + 1) / 2;
    let [tri, line] = &block.levels[..] else {
        unreachable!("two levels")
    };
    let splat = F::V::<A>::splat;
    // B(g, c) at g · n + c, with ψ, ∂_x ψ and ∂_y ψ.
    let (bv, rest) = scratch.split_at_mut(GD * n);
    let (bx, by) = rest.split_at_mut(GD * n);
    let mut j: Matrix<F::V<A>> = [splat(arch, F::default()); 9];
    for i in 0..tri.points {
        let (w, wx, wy) = (
            t.row(tri, nt, 0, i),
            t.row(tri, nt, 1, i),
            t.row(tri, nt, 2, i),
        );
        for c in 0..n {
            for a in 0..nt {
                let k = t.perm[c * nt + a];
                let (w, wx, wy) = (splat(arch, w[a]), splat(arch, wx[a]), splat(arch, wy[a]));
                for g in 0..GD {
                    let x = x.load(arch, k * GD + g);
                    accumulate(&mut bv[g * n + c], x, w, a == 0);
                    if !points {
                        accumulate(&mut bx[g * n + c], x, wx, a == 0);
                        accumulate(&mut by[g * n + c], x, wy, a == 0);
                    }
                }
            }
        }
        for jz in 0..line.points {
            let (w, d) = (t.row(line, n, 0, jz), t.row(line, n, 1, jz));
            for g in 0..GD {
                let at = g * n..(g + 1) * n;
                if points {
                    j[g] = dot::<F, A>(arch, &bv[at], w);
                } else {
                    j[g] = dot::<F, A>(arch, &bx[at.clone()], w);
                    j[GD + g] = dot::<F, A>(arch, &by[at.clone()], w);
                    j[2 * GD + g] = dot::<F, A>(arch, &bv[at], d);
                }
            }
            sink.store(block.offset + i * tri.stride + jz * line.stride, &j);
        }
    }
}
