# Function spaces

A function space pairs a mesh with a finite-element family and a continuity choice, attaching
degrees of freedom to the mesh's vertices, edges, faces and cells so fields can be represented,
exchanged across ranks and evaluated on the compute device. The crate
[`tetraloma-function`](../api/tetraloma_function/index.html) defines these types and `tetraloma`
re-exports them at its root and in `tetraloma::prelude`.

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
- **`map`** defaults to `None`, which uses the family's natural map (`Identity` for Lagrange,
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
let client = cubecl::Device::cpu()?.client();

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
