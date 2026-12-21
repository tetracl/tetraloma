# Function spaces

A function space pairs a mesh with a finite-element family and a continuity choice, attaching
degrees of freedom to the mesh's vertices, edges, faces and cells so fields can be represented,
exchanged across ranks and evaluated on the compute device. The crate
[`tetraloma-function`](../api/tetraloma_function/index.html) defines these types and `tetraloma`
re-exports them at its root and in `tetraloma::prelude`. See
[Evaluating grid functions](evaluation.md) for evaluating values and derivatives at quadrature
points or per-cell points and for integrating fields against the basis.

## Element families and continuity

Because a mesh can mix cell types (for example triangles and quadrilaterals, or tetrahedra,
pyramids and hexahedra), a function space is specified by an
[`ElementFamily`](../api/tetraloma/struct.ElementFamily.html) rather than a single cell's
`ElementKey`, together with a [`Continuity`](../api/tetraloma/enum.Continuity.html):

- **`ElementFamily`** combines a [`Family`](../api/tetraloma/enum.Family.html) (`Lagrange`,
  `N1curl` or `RaviartThomas`), a polyset superdegree `degree`, a
  [`Variant`](../api/tetraloma/enum.Variant.html) (`Nodal(Equispaced)`, `Nodal(Gll)` or
  `Legendre`), and an optional [`MapType`](../api/tetraloma/enum.MapType.html) override `map`.
  Calling `element(cell)` resolves the cached reference
  [`Element`](../api/tetraloma/struct.Element.html) for each cell type of a mesh, returning
  `GridError::UnsupportedElement` when a cell type, degree or variant is outside the table in
  [Families and degrees](elements.md#families-and-degrees).
- **`map`** is `None` for the family's natural map (`Identity` for Lagrange,
  `CovariantPiola` for `N1curl`, `ContravariantPiola` for `RaviartThomas`). The only supported
  override is `Some(MapType::L2Piola)` on discontinuous `Family::Lagrange` spaces (used in exact
  sequences); any other `Some(_)` returns `GridError::SpaceMismatch`.
- **`Continuity::Continuous`** shares degrees of freedom across neighbouring cells on shared
  vertices, edges and faces. Elements whose degrees of freedom all lie in the cell interior
  (`Family::Lagrange` with `Variant::Legendre`, or `Family::Lagrange` at degree $0$, where
  `Element::discontinuous_only()` is `true`) and spaces with `map = Some(MapType::L2Piola)`
  cannot be continuous and return `GridError::SpaceMismatch`.
- **`Continuity::Discontinuous`** gives every cell its own independent degrees of freedom, so no
  shared edges or faces are required.

Entity creation remains explicit and collective in tetraloma. Every mesh already stores its
vertices (`d = 0`) and cells (`d = t`), so only intermediate entity dimensions $1 \le d < t$
(edges in 2D and 3D, faces in 3D) ever need to be created for a continuous space.
`ElementFamily::dof_dimensions(cells, continuity)` returns the sorted, deduplicated intermediate
dimensions that carry degrees of freedom on `cells`—empty for `Continuity::Discontinuous`, for
1D meshes, and for degree-1 continuous Lagrange; `[1]` for degree-2 continuous Lagrange on
tetrahedra or triangles; `[2]` for lowest-order 3D Raviart–Thomas; and `[1, 2]` for degree-3
tetrahedral Lagrange or degree-2 tetrahedral `N1curl`.

Calling `create_entities_for(&family, continuity)` on a [`Mesh`](../api/tetraloma/struct.Mesh.html)
validates `family` and `continuity` against every cell block on all ranks before creating any
entities, and then creates exactly the dimensions reported by `dof_dimensions`:

```rust
use tetraloma::prelude::*;
# fn main() -> Result<(), Box<dyn std::error::Error>> {
let client = tetraloma::Device::from(cubecl::Device::cpu()?).client()?;

// A single linear tetrahedron on the CPU runtime.
let coords = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
let tet = CoordinateElement::<D3> {
    cell: Cell3::Tetrahedron,
    degree: 1,
    family: NodeFamily::Equispaced,
};
let mut mesh: VolumeMesh<f64> = MeshBuilder::new(&client)
    .nodes(&coords, None)
    .cell_block(tet, &[0, 1, 2, 3], None)
    .build()?;

// Lowest-order 3D Raviart–Thomas carries DOFs on faces (d = 2) only.
let rt1 = ElementFamily {
    family: Family::RaviartThomas,
    degree: 1,
    variant: Variant::Legendre,
    map: None,
};
assert_eq!(rt1.element(CellType::Tetrahedron)?.dim(), 4);
assert_eq!(rt1.dof_dimensions(&[CellType::Tetrahedron], Continuity::Continuous), [2]);
assert!(rt1.dof_dimensions(&[CellType::Tetrahedron], Continuity::Discontinuous).is_empty());

mesh.create_entities_for(&rt1, Continuity::Continuous)?;
assert!(mesh.entity_blocks(1).is_err());
assert_eq!(mesh.entity_blocks(2)?[0].index_map.num_local(), 4);

// Discontinuous Lagrange with an L2 Piola map needs no intermediate entities at all.
let dg0 = ElementFamily {
    family: Family::Lagrange,
    degree: 0,
    variant: Variant::Legendre,
    map: Some(MapType::L2Piola),
};
assert!(dg0.dof_dimensions(&[CellType::Tetrahedron], Continuity::Discontinuous).is_empty());
mesh.create_entities_for(&dg0, Continuity::Discontinuous)?;
assert!(mesh.entity_blocks(1).is_err());
# Ok(()) }
```

## Building a function space

[`FunctionSpace`](../api/tetraloma/struct.FunctionSpace.html) pairs a
[`DeviceGrid`](../api/tetraloma/trait.DeviceGrid.html) with an `ElementFamily`, a `Continuity`
and a tensor `block_shape`:

- **Scalar, vector and matrix blocks.** `block_shape` attaches a small tensor block to each degree
  of freedom: `&[]` for scalar fields (`block_size() == 1`), `&[d]` for vector fields of $d$
  components, or `&[r, c]` for $r \times c$ matrix fields, with rank at most $2$ and every extent
  in $1\dots 3$. Any other shape returns `GridError::SpaceMismatch`.
- **Entity-numbered global DOFs.** Because every entity block holds one cell type, each
  `(dimension, entity block)` carrier contributes a fixed count $k$ of degrees of freedom per
  entity: vertices ($d = 0$), intermediate entities ($1 \le d < t$, such as edges and faces) and
  cell interiors ($d = t$) for `Continuity::Continuous`, or cell blocks alone for
  `Continuity::Discontinuous`. Within a rank, owned DOFs of every carrier come first and ghost DOFs
  follow, matching each entity [`IndexMap`](../api/tetraloma/struct.IndexMap.html) layout
  (`[owned | ghost]`):
  $$\text{local dof} = \begin{cases}
    \text{owned\_offset} + e \cdot k + i, & 0 \le e < n_{\text{owned}}, \\
    \text{ghost\_offset} + (e - n_{\text{owned}}) \cdot k + i, & n_{\text{owned}} \le e < n_{\text{local}},
  \end{cases} \qquad 0 \le i < k.$$
  `space.index_map()` numbers every degree of freedom once across ranks (one entry per DOF, not per
  block component), and `space.num_global_dofs()` returns the unblocked global count $N$ across all
  ranks.
- **Distributed construction.** `FunctionSpace::new` is collective across ranks. Each rank validates
  the element family, continuity, block shape and created entity dimensions (agreeing errors across
  ranks), then exchanges only the per-block starting offsets once over a single neighbourhood
  exchange—there is no per-DOF communication. Global DOF numbers partition $[0, N)$ identically in
  total count regardless of how many ranks the mesh is distributed over, with local DOF counts up
  to $2^{32} - 1$ per rank, total local dofmap entries $\sum_b n_{\text{cells}, b} \cdot m_b$
  below $2^{32} - 1$ per rank (where cell block $b$ holds $n_{\text{cells}, b}$ local—owned and
  ghost—cells of an element of dimension $m_b$), and global counts below $2^{63}$.

```rust
use tetraloma::prelude::*;
# fn main() -> Result<(), Box<dyn std::error::Error>> {
let client = tetraloma::Device::from(cubecl::Device::cpu()?).client()?;

// Unit square split into two linear triangles (4 vertices, 5 edges, 2 cells).
let coords = [0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0];
let tri = CoordinateElement::<D2> {
    cell: Cell2::Triangle,
    degree: 1,
    family: NodeFamily::Equispaced,
};
let mut mesh: PlanarMesh<f64> = MeshBuilder::new(&client)
    .nodes(&coords, None)
    .cell_block(tri, &[0, 1, 2, 3, 2, 1], None)
    .build()?;

let p2 = ElementFamily {
    family: Family::Lagrange,
    degree: 2,
    variant: Variant::Nodal(NodeFamily::Equispaced),
    map: None,
};
// Continuous P2 on triangles needs edges (d = 1); create them explicitly first.
mesh.create_entities_for(&p2, Continuity::Continuous)?;
let space = FunctionSpace::new(&mesh, p2, Continuity::Continuous, &[2])?;

// 4 vertex DOFs + 5 edge DOFs = 9 scalar DOFs, each carrying a 2-component vector block.
assert_eq!(space.num_global_dofs(), 9);
assert_eq!(space.block_shape(), &[2]);
assert_eq!(space.block_size(), 2);
assert_eq!(space.index_map().owned_range(), (0, 9));

// A discontinuous P2 space needs no shared edges and gives each triangle its own 6 DOFs.
let dg2 = FunctionSpace::new(&mesh, p2, Continuity::Discontinuous, &[])?;
assert_eq!(dg2.num_global_dofs(), 12);
# Ok(()) }
```

## Dofmaps and writer bits

Each cell block `b` of a `FunctionSpace` owns a [`DofMap`](../api/tetraloma/struct.DofMap.html),
retrieved via `space.dofmap(b)` with the same block indexing as `grid.cell_blocks()`. Its device
arrays live in [`DeviceStrided`](../api/tetraloma/struct.DeviceStrided.html) buffers:

- **`element` and `dofs`.** `dm.element` is the block's reference `Element` of dimension $m$.
  `dm.dofs` holds $m$ local DOF indices per cell (`stride = m`). For continuous spaces, the
  per-sub-entity signed-permutation transformations of [Neighbouring cells](dof-transformations.md#neighbouring-cells)
  are composed on the host and folded into `dm.dofs` on the device once when the space is built, so
  two cells sharing an edge or face agree on its global DOF ordering.
- **`signs` and `dense_transforms`.** `dm.signs` is a packed `u32` bitset per cell with stride
  $\lceil m / 32 \rceil$ words (bit $k \bmod 32$ of word $c \cdot \text{stride} + \lfloor k / 32 \rfloor$
  is $1$ when local slot $k$ of cell $c$ carries a negative sign, and unused high bits are $0$).
  `dm.signs` is `None` for discontinuous spaces, geometry spaces, and elements such as Lagrange
  whose base transformations never negate a basis function. `dm.dense_transforms` is likewise
  always `false` for discontinuous spaces and geometry spaces, and can be `true` only in continuous
  spaces: on continuous elements with dense sub-entity transformations (such as tetrahedral `N1curl`
  or `RaviartThomas` triangular faces at degree $p \ge 2$), signed-permutation sub-entities (edges)
  are still folded into `dofs` and `signs`, while dense sub-entities stay in canonical order and
  set `dm.dense_transforms = true` so evaluation applies the dense blocks in a dedicated pass.
- **`writers`.** `dm.writers` is a packed `u32` bitset with the same stride
  $\lceil m / 32 \rceil$. Across all cell blocks on a rank, every owned DOF
  ($0 \le i < \text{num\_owned}$) has **exactly one** flagged `(block, cell, slot)` entry, always on
  an owned cell and chosen deterministically as the smallest `(is_ghost, block, cell, slot)` tuple
  touching that DOF; ghost DOFs have no writer slot. Writer bits let cell-based operations such as
  interpolation write each shared owned DOF once without atomics or data races.

```rust
use tetraloma::prelude::*;
# fn main() -> Result<(), Box<dyn std::error::Error>> {
let client = tetraloma::Device::from(cubecl::Device::cpu()?).client()?;

// Two triangles sharing the diagonal edge {1, 2}, traversed 1 -> 2 in cell 0 and 2 -> 1 in cell 1.
let coords = [0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0];
let tri = CoordinateElement::<D2> {
    cell: Cell2::Triangle,
    degree: 1,
    family: NodeFamily::Equispaced,
};
let mut mesh: PlanarMesh<f64> = MeshBuilder::new(&client)
    .nodes(&coords, None)
    .cell_block(tri, &[0, 1, 2, 3, 2, 1], None)
    .build()?;

let n1 = ElementFamily {
    family: Family::N1curl,
    degree: 1,
    variant: Variant::Legendre,
    map: None,
};
mesh.create_entities_for(&n1, Continuity::Continuous)?;
let space = FunctionSpace::new(&mesh, n1, Continuity::Continuous, &[])?;
let dm = space.dofmap(0);

assert_eq!((dm.element.dim(), dm.dofs.stride), (3, 3));
let signs = dm.signs.as_ref().expect("N1curl folds edge signs").data.to_host()?;
assert!(signs.iter().any(|&w| w != 0));
assert!(!dm.dense_transforms);

// Every owned DOF (all 5 edge DOFs here) has exactly one flagged writer slot.
let dofs = dm.dofs.data.to_host()?;
let writers = dm.writers.data.to_host()?;
let mut counts = vec![0usize; space.index_map().num_owned()];
for c in 0..2 {
    for k in 0..3 {
        if (writers[c] >> k) & 1 != 0 {
            counts[dofs[c * 3 + k] as usize] += 1;
        }
    }
}
assert_eq!(counts, [1; 5]);
# Ok(()) }
```

## Geometry spaces

A mesh's own coordinate map is already a continuous vector Lagrange field of dimension $g$
(`GD::N`), stored per block in [`GeometryBlock`](../api/tetraloma/struct.GeometryBlock.html) and
numbered globally by `grid.node_index_map()`. `FunctionSpace::geometry(&mesh)` exposes that
coordinate space directly as a `FunctionSpace` without copying any coordinate dofmap:

- Each cell block's `DofMap::dofs` shares the exact same device buffer as
  `mesh.geometry_block(b).dofmap`, and `space.index_map()` is cloned from `mesh.node_index_map()`.
- `continuity()` is `Continuity::Continuous`, `block_shape()` is `&[GD::N]`, `signs` is `None`,
  and `dense_transforms` is `false`.
- No intermediate entities (`create_entities`) are needed.
- Every geometry block on the mesh must share the same polynomial degree and `NodeFamily`
  (otherwise `FunctionSpace::geometry` returns `GridError::SpaceMismatch`). An empty mesh with zero
  cell blocks uses degree-1 equispaced Lagrange with block shape `&[GD::N]`.

If you implement `DeviceGrid`, supply buffers compatible with `grid.client()` even for empty
blocks: geometry dofmaps for `FunctionSpace::geometry`, and vertex, downward-connectivity and
permutation buffers for continuous `FunctionSpace::new`. Separate native CPU clients can share
buffers. Mixing native CPU and CubeCL gives `GridError::BackendMismatch`. Using different CubeCL
servers gives `GridError::Server(ServerError::ForeignHandle { .. })`. All ranks agree on these
errors before numbering or transposing any block. Ranks without a local error receive
`GridError::RemoteFailure` with the lowest failing rank.

Wrap a geometry space in
[`GridFunctionRef`](../api/tetraloma/struct.GridFunctionRef.html)`::geometry` to evaluate the mesh
coordinates or their derivatives without copying (see
[Geometry views and complex functions](evaluation.md#geometry-views-and-complex-functions)).

```rust
use tetraloma::prelude::*;
# fn main() -> Result<(), Box<dyn std::error::Error>> {
let client = tetraloma::Device::from(cubecl::Device::cpu()?).client()?;

// A single quadratic (degree-2) curved triangle with 6 coordinate nodes:
// vertices (0, 1, 2) followed by midpoints of edges (0,1), (0,2), (1,2) in tetraloma's order.
let coords = [
    0.0, 0.0, 1.0, 0.0, 0.0, 1.0, // vertices
    0.5, 0.0, 0.0, 0.5, 0.55, 0.55, // edge midpoints: (0,1), (0,2), curved hypotenuse (1,2)
];
let p2_tri = CoordinateElement::<D2> {
    cell: Cell2::Triangle,
    degree: 2,
    family: NodeFamily::Equispaced,
};
let mesh: PlanarMesh<f64> = MeshBuilder::new(&client)
    .nodes(&coords, None)
    .cell_block(p2_tri, &[0, 1, 2, 3, 4, 5], None)
    .build()?;

// Straight triangle area (1/2) plus the parabolic bump on the hypotenuse (1/15) = 17/30.
let expected_area = 17.0 / 30.0;
assert!((mesh.measure(4)? - expected_area).abs() <= 1e-12 * expected_area);
let geom = FunctionSpace::geometry(&mesh)?;
assert_eq!(geom.family().family, Family::Lagrange);
assert_eq!(geom.family().degree, 2);
assert_eq!(geom.continuity(), Continuity::Continuous);
assert_eq!(geom.block_shape(), &[2]);
assert_eq!(geom.num_global_dofs(), 6);
assert_eq!(
    geom.dofmap(0).dofs.data.to_host()?,
    mesh.geometry_block(0).dofmap.data.to_host()?
);
# Ok(()) }
```

## Grid functions and halo exchange

A [`GridFunction`](../api/tetraloma/struct.GridFunction.html) stores the degree-of-freedom
coefficients of one finite-element function on a `FunctionSpace` on the compute device. Its scalar
type `T` implements [`FieldScalar`](../api/tetraloma/trait.FieldScalar.html) with `T::Real = G::F`:
either real (`f32`, `f64`, with `T::PARTS = 1`) or complex (`num_complex::Complex<f32>`,
`num_complex::Complex<f64>`, with `T::PARTS = 2`) in the mesh's underlying precision (see
[Coefficient scalars](../concepts/precision.md#coefficient-scalars)).

- **Interleaved real storage.** Regardless of whether `T` is real or complex, coefficients live in
  one real [`DeviceBuffer`](../api/tetraloma/struct.DeviceBuffer.html) of length
  `index_map().num_local() * block_size() * T::PARTS` (at most $2^{32} - 1$ real scalars per rank,
  otherwise `GridError::TooLarge`), ordered as `[dof][component][part]` with
  owned DOFs first and ghost DOFs after. `GridFunction::zeros(&space)` allocates a zero-initialised
  function on the device, `GridFunction::from_coefficients(&space, values)` wraps an existing device
  buffer (returning `GridError::LengthMismatch` if its length differs), and `coefficients()` /
  `coefficients_mut()` expose the underlying buffer.
- **Forward and reverse halo exchange.** On a distributed mesh, `update_ghosts()` runs a collective
  forward scatter (owner → ghosts) so every ghost DOF receives its owner's entries without changing
  owned entries; `accumulate_ghosts()` runs a collective reverse scatter with `ReverseOp::Add`
  (ghosts → owner, summed deterministically in ascending neighbouring-rank and receive order) and
  then zeroes all ghost entries on the device to `+0.0`. Each `FunctionSpace` lazily caches its real
  (`block_size`) and complex (`2 * block_size`)
  [`Scatterer`](../api/tetraloma/struct.Scatterer.html) instances so repeated exchanges perform no
  extra index uploads, and complex exchanges agree bitwise with separate exchanges of their real and
  imaginary parts. See [Halo exchange](../tutorials/halo-exchange.md) for how distributed scatterers
  work across ranks, and [Evaluating grid functions](evaluation.md) for evaluating a `GridFunction`
  on the device or assembling load vectors with
  [`FunctionSpace`](../api/tetraloma/struct.FunctionSpace.html)`::integrate_basis`.

```rust
use num_complex::Complex;
use tetraloma::prelude::*;
# fn main() -> Result<(), Box<dyn std::error::Error>> {
let client = tetraloma::Device::from(cubecl::Device::cpu()?).client()?;

// Unit square split into two linear triangles (4 vertices).
let coords = [0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0];
let tri = CoordinateElement::<D2> {
    cell: Cell2::Triangle,
    degree: 1,
    family: NodeFamily::Equispaced,
};
let mesh: PlanarMesh<f64> = MeshBuilder::new(&client)
    .nodes(&coords, None)
    .cell_block(tri, &[0, 1, 2, 3, 2, 1], None)
    .build()?;

let p1 = ElementFamily {
    family: Family::Lagrange,
    degree: 1,
    variant: Variant::Nodal(NodeFamily::Equispaced),
    map: None,
};
let space = FunctionSpace::new(&mesh, p1, Continuity::Continuous, &[])?;

// Real scalar grid function: 4 local DOFs × 1 component × 1 part = 4 f64 values.
let mut real_u = GridFunction::<_, f64>::zeros(&space)?;
real_u.coefficients_mut().write_host(&[1.0, 2.0, 3.0, 4.0])?;
real_u.update_ghosts()?;
assert_eq!(real_u.coefficients().to_host()?, [1.0, 2.0, 3.0, 4.0]);

// Complex scalar grid function: interleaved [re, im] pairs (4 × 2 = 8 f64 values).
let complex_vals = [1.0, -1.0, 2.0, -2.0, 3.0, -3.0, 4.0, -4.0];
let buf = DeviceBuffer::from_host(mesh.client(), &complex_vals)?;
let mut complex_u = GridFunction::<_, Complex<f64>>::from_coefficients(&space, buf)?;
complex_u.update_ghosts()?;
complex_u.accumulate_ghosts()?;
assert_eq!(complex_u.coefficients().to_host()?, complex_vals);
# Ok(()) }
```
