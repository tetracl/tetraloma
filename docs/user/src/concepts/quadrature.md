# Quadrature

A quadrature rule replaces an integral by a weighted sum of point values. On a physical cell
$T = X(\hat T)$, the change of variables and a rule with points $\xi_q$ and weights $w_q$ on
the reference cell give

$$
\int_T f(x)\, dx = \int_{\hat T} f(X(\xi)) \det J(\xi)\, d\xi
\approx \sum_q f(X(\xi_q)) \det J(\xi_q)\, w_q ,
$$

with the pseudo-determinant in place of $\det J$ when the cell is a curve or surface (see
[Geometric factors](geometric-factors.md#the-determinant)). Every geometric factor in tetraloma
is evaluated at the points of such a rule. This chapter describes the rules, the rules on
facets, the tabulated basis functions that turn node coordinates into values at the points, and
custom point sets.

## Quadrature rules

A rule of degree $k$ integrates every polynomial of degree at most $k$ on the reference cell
exactly. Host-side rules in `tetraloma-refcell` are constructed by
[`quadrature_rule`](../api/tetraloma_refcell/fn.quadrature_rule.html) according to a
[`QuadratureType`](../api/tetraloma_refcell/enum.QuadratureType.html):

| `QuadratureType` | Triangles, tetrahedra | Intervals, quadrilaterals, hexahedra | Prisms, pyramids |
| --- | --- | --- | --- |
| `Default` | `Symmetric` for $1 \le k \le 30$; `Gauss` for $k = 0$ and $31 \le k \le 60$ | `Gauss` ($0 \le k \le 60$) | `Gauss` ($0 \le k \le 60$) |
| `Gauss` | Collapsed Gauss–Jacobi ($0 \le k \le 60$) | Tensor Gauss–Legendre ($0 \le k \le 60$) | Triangle $\times$ interval / collapsed Gauss–Jacobi ($0 \le k \le 60$) |
| `Symmetric` | Fully symmetric positive-interior rules ($1 \le k \le 30$) | – | – |
| `GaussLobatto` | – | Tensor Gauss–Lobatto–Legendre ($0 \le k \le 79$) | – |

- **`Gauss`** rules use $m = \lfloor k/2 \rfloor + 1$ points per direction ($m^t$ points in total):
  tensor products of Gauss–Legendre on intervals, quadrilaterals and hexahedra (exact for
  $\xi_0^a \xi_1^b \xi_2^c$ with every exponent at most $k$); collapsed Gauss–Jacobi on triangles,
  tetrahedra and pyramids (exact for total degree $k$, or on pyramids for the rational functions of
  degree $k$ of the pyramid's Lagrange space); and a triangle rule times an interval rule on prisms
  (exact for $a + b \le k$ and $c \le k$). All points lie strictly inside the cell and all weights
  are positive.
- **`Symmetric`** rules on triangles and tetrahedra (degrees $1\text{–}30$) are built from compact
  symmetry orbits, so every rule maps onto itself under every vertex permutation of the simplex.
  All points lie strictly inside the cell, all weights are positive, and for every degree
  $4 \le k \le 30$ the rule uses strictly fewer points than `Gauss` (for example, $6$ instead of
  $9$ on a degree-$4$ triangle, and $14$ instead of $27$ on a degree-$4$ tetrahedron).
- **`GaussLobatto`** rules on intervals, quadrilaterals and hexahedra (degrees $0\text{–}79$) use
  $n = \lceil (k + 3) / 2 \rceil \in \{2, \dots, 41\}$ Gauss–Lobatto–Legendre points per direction
  (exact to degree $2n - 3$), ordered with the first coordinate fastest. The points include the
  cell boundary and the weights are positive. Pairing an $n$-point `GaussLobatto` rule with the
  `Nodal(Gll)` Lagrange element of degree $n - 1$ gives a diagonal mass matrix.
- **`Default`** selects `Symmetric` on triangles and tetrahedra for degrees $1\text{–}30$ and
  `Gauss` everywhere else (degrees $0\text{–}60$).

On `CellType::Point`, every `QuadratureType` is accepted within its degree range and returns one
point with empty coordinates and weight $1$. For all rules, the weights add up to the volume of
the reference cell; points and weights are computed on the host in `f64` and only the tabulated
basis functions go to the device (see [Tabulation](#tabulation)).

The example compares `Default` (symmetric) and `Gauss` on a degree-4 triangle and inspects a
3-point `GaussLobatto` rule on the interval:

```rust
use tetraloma::CellType;
use tetraloma_refcell::{QuadratureType, quadrature_rule};
# fn main() -> Result<(), Box<dyn std::error::Error>> {
// Degree 4 on the reference triangle: Default picks the 6-point Symmetric rule, Gauss uses 9.
let sym = quadrature_rule(CellType::Triangle, 4, QuadratureType::Default)?;
let gauss = quadrature_rule(CellType::Triangle, 4, QuadratureType::Gauss)?;
assert_eq!((sym.weights.len(), gauss.weights.len()), (6, 9));
assert!((sym.weights.iter().sum::<f64>() - 0.5).abs() < 1e-15);

let integral: f64 = sym
    .points
    .chunks_exact(2)
    .zip(&sym.weights)
    .map(|(p, w)| w * p[0] * p[0] * p[1] * p[1])
    .sum();
assert!((integral - 1.0 / 180.0).abs() < 1e-15);

// 3-point Gauss–Lobatto on the interval (exact to degree 3): endpoints 0, 1 and midpoint 1/2.
let gll = quadrature_rule(CellType::Interval, 3, QuadratureType::GaussLobatto)?;
assert_eq!(gll.points, [0.0, 0.5, 1.0]);
assert!((gll.weights[1] - 2.0 / 3.0).abs() < 1e-15);
# Ok(()) }
```

A mesh may mix cell types, so a device rule in tetraloma
([`QuadRule`](../api/tetraloma/struct.QuadRule.html)) holds one point set per cell type.
`QuadRule::new(client, cells, degree, kind)` builds a rule of any
[`QuadratureType`](../api/tetraloma/enum.QuadratureType.html) (`Default`, `Gauss`, `Symmetric` or
`GaussLobatto`) for the cell types you list; `QuadRule::gauss(client, cells, degree)` is
equivalent to `QuadRule::new(client, cells, degree, QuadratureType::Gauss)`, and
`QuadRule::for_grid(mesh, degree)` makes Gauss rules for every cell type of a mesh. `get(cell)`
returns the point set of one cell type, with its `points()` (flat, $t$ coordinates per point) and
`weights()`. Tensor rules (`Default`, `Gauss` and `GaussLobatto` on quadrilaterals and hexahedra;
`Default` and `Gauss` on prisms) record their tensor factors for sum-factorised evaluation.

The example builds a `Default` rule of degree 4 on a mixed cell list — giving the 6-point
symmetric rule on the triangle and the $3 \times 3$ Gauss rule on the quadrilateral — checks that
the triangle rule integrates $\xi_0^2 \xi_1^2$ exactly to
$\int_{\hat T} \xi_0^2 \xi_1^2 \, d\xi = 2!\,2!/6! = 1/180$, and inspects a `GaussLobatto` rule
on the quadrilateral:

```rust
use tetraloma::prelude::*;
# fn main() -> Result<(), Box<dyn std::error::Error>> {
let client = tetraloma::Device::from(cubecl::Device::cpu()?).client()?;

let rule = QuadRule::<f64, D2>::new(
    &client,
    &[Cell2::Triangle, Cell2::Quadrilateral],
    4,
    QuadratureType::Default,
)?;
let tri = rule.get(Cell2::Triangle)?;
assert_eq!(tri.len(), 6);
assert!((tri.weights().iter().sum::<f64>() - 0.5).abs() < 1e-15);

let integral: f64 = tri
    .points()
    .chunks_exact(2)
    .zip(tri.weights())
    .map(|(p, w)| w * p[0] * p[0] * p[1] * p[1])
    .sum();
assert!((integral - 1.0 / 180.0).abs() < 1e-15);

// The quadrilateral's Default rule is the 3 × 3 tensor Gauss rule; GaussLobatto of degree 3
// uses 3 × 3 GLL points (including the boundary).
let quad = rule.get(Cell2::Quadrilateral)?;
assert_eq!(quad.len(), 9);
assert!((quad.weights().iter().sum::<f64>() - 1.0).abs() < 1e-15);

let gll = QuadRule::<f64, D2>::new(&client, &[Cell2::Quadrilateral], 3, QuadratureType::GaussLobatto)?;
assert_eq!(gll.get(Cell2::Quadrilateral)?.len(), 9);
# Ok(()) }
```

To integrate a function over a mesh with this rule, you evaluate it at the physical points,
multiply by $\det J$ and the weights, and sum. `measure` does exactly this for $f = 1$. The
tutorial [Quadrature on a mesh](../tutorials/quadrature.md#integrating-over-a-mesh) integrates
other functions.

## Facet rules

Boundary integrals and fluxes between cells need points on the facets of a cell. A facet rule
([`FacetQuadRule`](../api/tetraloma/struct.FacetQuadRule.html)) builds a rule on each facet's own
reference cell and maps its points into the coordinates of the cell, facet by facet.
`FacetQuadRule::new(client, cells, degree, kind)` delegates each facet to
`quadrature_rule(facet_type, degree, kind)` — so `QuadratureType::Default` gives symmetric rules
on triangular facets for degrees $1\text{–}30$ and Gauss rules on every other facet (covering
degrees $0\text{–}60$ on all cells), and `QuadratureType::GaussLobatto` works on cells whose facets
are points, intervals or quadrilaterals. `FacetQuadRule::gauss` is equivalent to
`FacetQuadRule::new` with `QuadratureType::Gauss`, and `FacetQuadRule::for_grid` builds Gauss
facet rules for every cell type of a mesh. For each cell type a facet rule holds a
[`FacetPointSet`](../api/tetraloma/struct.FacetPointSet.html) with:

- `points()`: all facet points as one point set, in cell coordinates, facet-major (the points
  of facet 0 first, then those of facet 1, and so on), with the weights of the facet rules;
- `facet_offsets()`: where each facet's points start, one entry per facet plus one;
- `reference_normal(q)`: the outward unit normal of the reference cell on the facet of point
  $q$.

The facets of a prism or pyramid have different types, so their point counts differ. A field
on facet points therefore has $\sum_f n_f$ points per cell, where $n_f$ is the point count of
facet $f$.

The weights are those of the facet's reference cell. They add up to 1 on an edge and $1/2$ on
a triangular face, whatever the facet's size in the reference cell. To integrate over a
physical facet, you multiply them by the facet's own volume factor, the pseudo-determinant of
the facet's map, which is not part of the rule.

```rust
use tetraloma::prelude::*;
# fn main() -> Result<(), Box<dyn std::error::Error>> {
let client = tetraloma::Device::from(cubecl::Device::cpu()?).client()?;

// Two Gauss points on each of the triangle's three edges.
let rule = FacetQuadRule::<f64, D2>::new(&client, &[Cell2::Triangle], 3, QuadratureType::Default)?;
let fps = rule.get(Cell2::Triangle)?;
assert_eq!(fps.facet_offsets(), &[0, 2, 4, 6]);

// Edge 2 runs from (1, 0) to (0, 1): its points satisfy ξ0 + ξ1 = 1, its weights add up to 1
// (the length of the reference interval), and its outward normal is (1, 1)/√2.
let pts = fps.points().points();
let w = fps.points().weights();
let r = 0.5f64.sqrt();
for q in 4..6 {
    assert!((pts[2 * q] + pts[2 * q + 1] - 1.0).abs() < 1e-15);
    assert!((fps.reference_normal(q)[0] - r).abs() < 1e-15);
    assert!((fps.reference_normal(q)[1] - r).abs() < 1e-15);
}
assert!((w[4] + w[5] - 1.0).abs() < 1e-15);

// On a tetrahedron at degree 4, Default picks the 6-point symmetric rule on each triangular face.
let tet_facets =
    FacetQuadRule::<f64, D3>::new(&client, &[Cell3::Tetrahedron], 4, QuadratureType::Default)?;
assert_eq!(tet_facets.get(Cell3::Tetrahedron)?.facet_offsets(), &[0, 6, 12, 18, 24]);
# Ok(()) }
```

On the host, [`sub_entity_points_to_cell`](../api/tetraloma_refcell/fn.sub_entity_points_to_cell.html)
generalises [`facet_points_to_cell`](../api/tetraloma_refcell/fn.facet_points_to_cell.html) to
every sub-entity dimension $0 \le d \le t$ of a cell: vertices ($d = 0$, taking empty coordinates),
edges and faces ($0 < d < t$, using the affine map $\xi = v_0 + \sum_k s_k (v_{k+1} - v_0)$ in
sub-entity coordinates $s_k$), and the cell itself ($d = t$, the identity).

Two cells sharing an interior facet generally list its vertices in different orders. Given a
symmetric quadrature rule on the facet's reference cell (`Gauss` or `GaussLobatto` on intervals and
quadrilaterals, `Symmetric` on triangles, or any rule on points) and the facet's orientation bit
field from [`orientation_bits`](../api/tetraloma_refcell/fn.orientation_bits.html) (see
[Orientation bits](../elements/orientation-bits.md)),
[`rule_permutation`](../api/tetraloma_refcell/fn.rule_permutation.html) returns the gather
permutation `perm` such that cell-local quadrature point `perm[q]` coincides in physical space with
canonical point `q`: both sides of an interior facet therefore index the same physical points when
each reads through its own `perm`.

## Tabulation

To evaluate the map $X(\xi) = \sum_k x_k \phi_k(\xi)$ and its Jacobian at the points of a
rule, a kernel needs the basis functions and their derivatives at those points. These numbers
depend only on the coordinate element and the rule, not on the cell, so tetraloma computes them
once, in a table:

- values $\phi_k(\xi_q)$, stored as $[q][k]$;
- first derivatives $\partial \phi_k / \partial \xi_d\, (\xi_q)$, stored as $[q][k][d]$.

A kernel then evaluates the physical points and Jacobians of all cells as small matrix
products, $X(\xi_q) = \sum_k x_k\, \phi_k(\xi_q)$ and
$J_{\gamma d}(\xi_q) = \sum_k x_{k,\gamma}\, \partial_d \phi_k(\xi_q)$, reading the table from
fast memory.

tetraloma tabulates on the host in f64, narrows the table to the mesh's scalar type and uploads
it the first time a point set is used with a coordinate element. The point set keeps it, so
later calls with the same rule reuse it. `tabulate(element)` and
`tabulate_derivatives(element)` on a point set return these device tables.

The example tabulates the linear triangle at the centroid. There every basis function has the
value $1/3$, and the derivatives are those of $\phi_0 = 1 - \xi_0 - \xi_1$, $\phi_1 = \xi_0$ and
$\phi_2 = \xi_1$. The host reads are there for inspection only.

```rust
use tetraloma::prelude::*;
# fn main() -> Result<(), Box<dyn std::error::Error>> {
let client = tetraloma::Device::from(cubecl::Device::cpu()?).client()?;

let p1 = CoordinateElement::<D2> {
    cell: Cell2::Triangle,
    degree: 1,
    family: NodeFamily::Equispaced,
};
// Degree 1: one point, the centroid (1/3, 1/3).
let rule = QuadRule::<f64, D2>::gauss(&client, &[Cell2::Triangle], 1)?;
let pts = rule.get(Cell2::Triangle)?;

let values = pts.tabulate(&p1)?.to_host()?;
assert_eq!(values.len(), 3);
assert!(values.iter().all(|v| (v - 1.0 / 3.0).abs() < 1e-14));

// [q][k][d]: (∂0 φk, ∂1 φk) for k = 0, 1, 2.
let derivs = pts.tabulate_derivatives(&p1)?.to_host()?;
let want = [-1.0, -1.0, 1.0, 0.0, 0.0, 1.0];
for (d, w) in derivs.iter().zip(want) {
    assert!((d - w).abs() < 1e-14);
}
# Ok(()) }
```

When reference points need to be mapped across a reordered copy of the same cell (for example, in
singular quadrature or submesh transfers),
[`permute_vertices`](../api/tetraloma_refcell/fn.permute_vertices.html) applies the exact affine
bijection $\Phi(\hat v_k) = \hat v_{\mathrm{perm}[k]}$ for any combinatorial symmetry `perm` of
the cell, so a cell whose vertices are `[V[perm[0]], …]` satisfies
$X_{\mathrm{permuted}}(\xi) = X_{\mathrm{original}}(\Phi(\xi))$.

### Orthonormal polynomial sets

Every reference cell also has a host-side $L^2$-orthonormal polynomial set spanning its
degree-$p$ space, exposed in `tetraloma_refcell` as
[`polyset`](../api/tetraloma_refcell/polyset/index.html):

- on intervals, normalised Legendre polynomials on $[0, 1]$;
- on quadrilaterals and hexahedra, $x$-fastest tensor products of those Legendre polynomials,
  indexed by $j_0 + (p + 1) j_1$ and $j_0 + (p + 1)(j_1 + (p + 1) j_2)$ for $0 \le j_d \le p$;
- on triangles and tetrahedra, Dubiner's collapsed-coordinate Jacobi bases in $(i, j)$ ($i$ outer,
  $j$ inner, $i + j \le p$) and $(i, j, k)$ ($i$ outer, $j$ middle, $k$ inner, $i + j + k \le p$)
  order, where the subset with total degree at most $p - 1$ matches the degree-$(p - 1)$ basis in
  the same order;
- on prisms, the triangle Dubiner basis times the interval Legendre basis;
- on pyramids, orthonormal rational functions spanning the pyramid's Lagrange space.

`polyset::dim(cell, degree)` returns the number of basis functions (1 at degree 0 and on the
point cell), and `polyset::tabulate(cell, degree, points, nderivs)` tabulates values
(`nderivs == 0`) or values and first derivatives (`nderivs == 1`) in
`[derivative][basis][point]` order: block 0 holds the values $\psi_k(\xi_q)$ and block
$1 + d$ holds $\partial \psi_k / \partial \xi_d(\xi_q)$. Passing `nderivs > 1` or a point
array whose length is not a multiple of the cell's topological dimension panics.

[`LagrangeElement`](../api/tetraloma_refcell/struct.LagrangeElement.html) expands its basis in
these orthonormal sets and solves the Vandermonde system on the host in `f64` with
[`DenseLu`](../api/tetraloma_refcell/struct.DenseLu.html), which factors a square matrix with
partial pivoting (`DenseLu::factor`) and solves against any number of right-hand sides in place
(`DenseLu::solve`).

```rust
use tetraloma::CellType;
use tetraloma_refcell::{DenseLu, gauss_rule, lagrange_points, polyset, NodeFamily};
# fn main() -> Result<(), Box<dyn std::error::Error>> {
// Tabulate the degree-2 orthonormal set on the reference triangle at its Gauss points.
let rule = gauss_rule(CellType::Triangle, 4);
let nb = polyset::dim(CellType::Triangle, 2);
let npts = rule.weights.len();
let table = polyset::tabulate(CellType::Triangle, 2, &rule.points, 0);
assert_eq!((nb, table.len()), (6, 6 * npts));

// Integrate ψ_0^2 over the reference triangle: L^2-orthonormal means 1.
let norm_sq: f64 = (0..npts)
    .map(|q| rule.weights[q] * table[q] * table[q])
    .sum();
assert!((norm_sq - 1.0).abs() < 1e-14);

// Build the P2 Vandermonde matrix V[i, k] = ψ_k(x_i) at the equispaced nodes and invert it.
let nodes = lagrange_points(CellType::Triangle, 2, NodeFamily::Equispaced)?;
let at_nodes = polyset::tabulate(CellType::Triangle, 2, &nodes, 0);
let mut vandermonde = vec![0.0; nb * nb];
for i in 0..nb {
    for k in 0..nb {
        vandermonde[i * nb + k] = at_nodes[k * nb + i];
    }
}
let mut coeffs = vec![0.0; nb * nb];
for i in 0..nb {
    coeffs[i * nb + i] = 1.0;
}
DenseLu::factor(vandermonde, nb)?.solve(&mut coeffs, nb);

// Check V * coeffs = I: each Lagrange basis function is 1 at its own node and 0 elsewhere.
for i in 0..nb {
    for j in 0..nb {
        let val: f64 = (0..nb)
            .map(|k| at_nodes[k * nb + i] * coeffs[k * nb + j])
            .sum();
        let want = if i == j { 1.0 } else { 0.0 };
        assert!((val - want).abs() < 1e-12);
    }
}
# Ok(()) }
```

## Point sets

Built-in rules cover polynomial integration, but boundary-element methods, singular quadrature
and point probes often need caller-supplied reference coordinates.
[`PointSet`](../api/tetraloma/struct.PointSet.html) supports arbitrary reference points through
`PointSet::from_points(client, cell, points, weights)`, where `points` stores flat reference
coordinates `[q][tdim]` in `f64` and `weights` is either empty or has one weight per point.
Each custom point set keeps its own device tabulation cache, just like the point sets of
built-in rules (each table is uploaded on first use and reused by later calls on that set), and
works with geometric-factor kernels such as `physical_points_block`, `jacobians_block` and
`detj_block`. Calling `measure_block` on a non-empty weightless point set returns
`GridError::LengthMismatch`.

Any point set — built-in or custom — can also tabulate an arbitrary finite element
([`Element`](../api/tetraloma_element/struct.Element.html)) on the device via
`tabulate_element(&element, nderivs)`. The host computes values (`nderivs == 0`) or values and
first reference derivatives (`nderivs == 1`) in `f64` with layout
`[derivative][q][k][component]`, narrows the buffer to `F`, uploads it once and caches it by
`(element.key(), nderivs)`. Passing an element for a different reference cell returns
`GridError::CellMismatch`, and `nderivs > 1` returns `GridError::UnsupportedDerivativeOrder`.

When evaluation points differ from cell to cell — for example in singular quadrature or when
tracking probes inside individual cells — [`CellPoints`](../api/tetraloma/struct.CellPoints.html)
stores device-resident `(cells, points)` arrays for a single cell block `block`, where point $i$
lies inside local cell `cells[i]` at reference coordinates `points[i * tdim .. (i + 1) * tdim]`.
`CellPoints::new(client, block, cells, points)` checks that the device supports `F` and that
`points.len() == cells.len() * tdim`, and exposes `block()`, `len()`, `is_empty()`, `cells()`,
`points()` and `client()`. Pass `CellPoints` to `GridFunction::evaluate_at` or
`GridFunctionRef::evaluate_at` to evaluate a grid function or its derivatives at those per-cell
points directly on the device; see
[Evaluating at per-cell points](../fem/evaluation.md#evaluating-at-per-cell-points).

```rust
use tetraloma::prelude::*;
# fn main() -> Result<(), Box<dyn std::error::Error>> {
let client = tetraloma::Device::from(cubecl::Device::cpu()?).client()?;

// A weightless custom point set on the reference triangle (centroid and one interior point).
let ps = PointSet::<f64, D2>::from_points(
    &client,
    Cell2::Triangle,
    vec![1.0 / 3.0, 1.0 / 3.0, 0.5, 0.25],
    Vec::new(),
)?;
assert_eq!(ps.len(), 2);
assert!(ps.weights().is_empty());

// Tabulate a degree-2 Lagrange element (values and first derivatives) on the device.
let el = Element::get(ElementKey {
    family: Family::Lagrange,
    cell: CellType::Triangle,
    degree: 2,
    variant: Variant::Nodal(NodeFamily::Equispaced),
})?;
let tab = ps.tabulate_element(&el, 1)?.to_host()?;
// 3 derivative blocks (value, ∂/∂ξ₀, ∂/∂ξ₁) × 2 points × 6 basis functions × 1 component.
assert_eq!(tab.len(), 3 * 2 * 6);
// Values at each point form a partition of unity.
for q in 0..2 {
    let sum: f64 = tab[q * 6..(q + 1) * 6].iter().sum();
    assert!((sum - 1.0).abs() < 1e-14);
}

// Per-cell reference points in cell block 0: point 0 in cell 0, point 1 in cell 3.
let cells = DeviceBuffer::from_host(&client, &[0u32, 3])?;
let coords = DeviceBuffer::from_host(&client, &[0.25f64, 0.25, 0.5, 0.1])?;
let cp = CellPoints::<f64, D2>::new(&client, 0, cells, coords)?;
assert_eq!((cp.block(), cp.len()), (0, 2));
# Ok(()) }
```
