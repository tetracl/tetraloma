//! Scalar L-vector references of the geometric factors, on the host (M3 acceptance, last bullet).
//!
//! They read the node L-vector through the dofmap, with no E-vector and no tiles, and give plain
//! [cell][point][component] output, computed in the scalar type of the grid. Each factor performs
//! the operation sequence that `direct` and `loops` perform in every lane, with every product and
//! sum rounded; the backends fuse some of them, so the comparisons are within the tolerances.
//!
//! Every sum starts with its first term (not with 0, whose `0 + x` an optimizer may fold and
//! so flip the sign of a zero) and adds the others in ascending order:
//!
//! - X(g) = (Σ_k x_k(g) · φ_k) + origin(g);
//! - J(g, d) = Σ_k x_k(g) · ∂_d φ_k; component d · G + g;
//! - det J: J00 (1×1); J00·J11 − J01·J10 (2×2); cofactors along the first row (3×3);
//!   sqrt(a) with a = Σ_g J(g,0)² (TD = 1 < GD); sqrt(a·c − b·b) with a = J0·J0, b = J0·J1,
//!   c = J1·J1 (TD = 2, GD = 3); dot products over g;
//! - K (component g · T + t): the adjugate times inv = 1 / det in codimension 0; J(g,0) · (1/a)
//!   for TD = 1 < GD; Ginv · Jᵀ with Ginv = (c·inv, −b·inv; −b·inv, a·inv) and inv = 1/(a·c − b·b)
//!   for TD = 2, GD = 3;
//! - facet normals: m(g) = Σ_t K(t, g) · n_ref(t), |m| = sqrt(Σ_g m(g)²),
//!   n(g) = m(g) / |m|;
//! - normals: v = (J(1,0), −J(0,0)) for curves in 2D, v = J0 × J1 for surfaces, |v| as above,
//!   n(g) = (s · v(g)) / |v| with s = −1 where bit 0 of the cell's flags is set, else 1.

use tetraloma::prelude::*;
use tetraloma::{FacetPointSet, PointSet};

/// The factor a reference computes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum RefFactor {
    Points,
    Jacobian,
    DetJ,
    Pinv,
    FacetNormals,
    Normals,
}

fn sqrt<F: Real>(x: F) -> F {
    // The root of an f32 rounded to f64 and then to f32 is the rounded root.
    F::narrow(x.widen().sqrt())
}

/// Σ_i a_i · b_i over the first `n` terms, starting with term 0.
fn sum<F: Real>(n: usize, term: impl Fn(usize) -> F) -> F {
    (1..n).fold(term(0), |acc, i| acc + term(i))
}

/// det J, or the pseudo-determinant, of the column-major `j` (component d · G + g).
fn detj_of<F: Real>(j: &[F], td: usize, gd: usize) -> F {
    let dot = |a: usize, b: usize| sum(gd, |g| j[a * gd + g] * j[b * gd + g]);
    match (td, gd) {
        (1, 1) => j[0],
        (2, 2) => j[0] * j[3] - j[2] * j[1],
        (3, 3) => {
            j[0] * (j[4] * j[8] - j[7] * j[5]) - j[3] * (j[1] * j[8] - j[7] * j[2])
                + j[6] * (j[1] * j[5] - j[4] * j[2])
        }
        (1, _) => sqrt(dot(0, 0)),
        _ => sqrt(dot(0, 0) * dot(1, 1) - dot(0, 1) * dot(0, 1)),
    }
}

/// K = (JᵀJ)⁻¹Jᵀ of the column-major `j`, component g · T + t.
fn pinv_of<F: Real>(j: &[F], td: usize, gd: usize) -> Vec<F> {
    let one = F::narrow(1.0);
    let dot = |a: usize, b: usize| sum(gd, |g| j[a * gd + g] * j[b * gd + g]);
    match (td, gd) {
        (1, 1) => vec![one / j[0]],
        (2, 2) => {
            let inv = one / detj_of(j, td, gd);
            vec![j[3] * inv, -j[1] * inv, -j[2] * inv, j[0] * inv]
        }
        (3, 3) => {
            let inv = one / detj_of(j, td, gd);
            // m(g, d) = j[d * 3 + g]; K(t, g) at g * 3 + t.
            [
                j[4] * j[8] - j[7] * j[5], // K00 = m11 m22 - m12 m21
                j[7] * j[2] - j[1] * j[8], // K10 = m12 m20 - m10 m22
                j[1] * j[5] - j[4] * j[2], // K20 = m10 m21 - m11 m20
                j[6] * j[5] - j[3] * j[8], // K01 = m02 m21 - m01 m22
                j[0] * j[8] - j[6] * j[2], // K11 = m00 m22 - m02 m20
                j[3] * j[2] - j[0] * j[5], // K21 = m01 m20 - m00 m21
                j[3] * j[7] - j[6] * j[4], // K02 = m01 m12 - m02 m11
                j[6] * j[1] - j[0] * j[7], // K12 = m02 m10 - m00 m12
                j[0] * j[4] - j[3] * j[1], // K22 = m00 m11 - m01 m10
            ]
            .map(|cofactor| cofactor * inv)
            .to_vec()
        }
        (1, _) => {
            let inv = one / dot(0, 0);
            j.iter().map(|&x| x * inv).collect()
        }
        _ => {
            let (a, b, c) = (dot(0, 0), dot(0, 1), dot(1, 1));
            let inv = one / (a * c - b * b);
            let (g00, g01, g11) = (c * inv, -b * inv, a * inv);
            (0..gd)
                .flat_map(|g| {
                    let (u, v) = (j[g], j[gd + g]);
                    [g00 * u + g01 * v, g01 * u + g11 * v]
                })
                .collect()
        }
    }
}

/// `v` over its length.
fn unit<F: Real>(v: &[F], sign: F) -> Vec<F> {
    let norm = sqrt(sum(v.len(), |g| v[g] * v[g]));
    v.iter().map(|&x| (sign * x) / norm).collect()
}

/// `factor` on block `b` of `g` at the points `pts`, [cell][q][component]; `extra` holds the origin
/// (Points) or the reference normals [q][tdim] (FacetNormals).
fn run<G: DeviceGrid>(
    g: &G,
    b: usize,
    pts: &PointSet<G::F, G::TD>,
    factor: RefFactor,
    extra: &[f64],
) -> Vec<G::F> {
    let (td, gd) = (<G::TD as Dim>::N, <G::GD as Dim>::N);
    let gb = g.geometry_block(b);
    let k = gb.nodes_per_cell();
    if g.cell_blocks()[b].index_map.num_local() == 0 {
        return Vec::new();
    }
    let tab = match factor {
        RefFactor::Points => pts.tabulate(&gb.element),
        _ => pts.tabulate_derivatives(&gb.element),
    };
    let tab = tab.expect("tabulate").to_host().expect("tab");
    let nodes = g.nodes().to_host().expect("nodes");
    let dofmap = gb.dofmap.data.to_host().expect("dofmap");
    let flags = g.cell_blocks()[b].flags.to_host().expect("flags");
    let extra: Vec<G::F> = extra.iter().map(|&x| <G::F as Real>::narrow(x)).collect();

    let mut out = Vec::new();
    for (cell, dofs) in dofmap.chunks_exact(k).enumerate() {
        let node = |i: usize, c: usize| nodes[dofs[i] as usize * gd + c];
        for q in 0..pts.len() {
            if factor == RefFactor::Points {
                let phi = &tab[q * k..][..k];
                out.extend((0..gd).map(|c| sum(k, |i| node(i, c) * phi[i]) + extra[c]));
                continue;
            }
            let dphi = &tab[q * k * td..][..k * td];
            let j: Vec<G::F> = (0..td * gd)
                .map(|e| sum(k, |i| node(i, e % gd) * dphi[i * td + e / gd]))
                .collect();
            match factor {
                RefFactor::Points => unreachable!(),
                RefFactor::Jacobian => out.extend(j),
                RefFactor::DetJ => out.push(detj_of(&j, td, gd)),
                RefFactor::Pinv => out.extend(pinv_of(&j, td, gd)),
                RefFactor::FacetNormals => {
                    let (inverse, n) = (pinv_of(&j, td, gd), &extra[q * td..][..td]);
                    let m: Vec<G::F> = (0..gd)
                        .map(|c| sum(td, |t| inverse[c * td + t] * n[t]))
                        .collect();
                    out.extend(unit(&m, <G::F as Real>::narrow(1.0)));
                }
                RefFactor::Normals => {
                    let v = if gd == 2 {
                        vec![j[1], -j[0]]
                    } else {
                        vec![
                            j[1] * j[5] - j[2] * j[4],
                            j[2] * j[3] - j[0] * j[5],
                            j[0] * j[4] - j[1] * j[3],
                        ]
                    };
                    let sign = if flags[cell] & 1 == 1 { -1.0 } else { 1.0 };
                    out.extend(unit(&v, <G::F as Real>::narrow(sign)));
                }
            }
        }
    }
    out
}

/// The reference physical points of block `b`.
pub fn points<G: DeviceGrid>(g: &G, b: usize, pts: &PointSet<G::F, G::TD>) -> Vec<G::F> {
    let origin = g.origin();
    run(g, b, pts, RefFactor::Points, origin.as_ref())
}

/// The reference factor `factor` (Jacobian, DetJ, Pinv or Normals) of block `b`.
pub fn factor<G: DeviceGrid>(
    g: &G,
    b: usize,
    pts: &PointSet<G::F, G::TD>,
    factor: RefFactor,
) -> Vec<G::F> {
    assert!(!matches!(
        factor,
        RefFactor::Points | RefFactor::FacetNormals
    ));
    run(g, b, pts, factor, &[])
}

/// The reference facet normals of block `b`.
pub fn facet_normals<G: DeviceGrid>(
    g: &G,
    b: usize,
    fps: &FacetPointSet<G::F, G::TD>,
) -> Vec<G::F> {
    let n = fps.points().len();
    let nref: Vec<f64> = (0..n)
        .flat_map(|q| fps.reference_normal(q).to_vec())
        .collect();
    run(g, b, fps.points(), RefFactor::FacetNormals, &nref)
}
