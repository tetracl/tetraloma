# Evaluating grid functions

Grid functions store degree-of-freedom coefficients on the compute device, while finite-element
codes also need values and derivatives at quadrature points or per-cell points, together with
read-only views of existing buffers such as the mesh coordinates. The crate
[`tetraloma-function`](../api/tetraloma_function/index.html) provides the operators, tiled point
fields and read-only source abstractions described here, and `tetraloma` re-exports them at its
root and in `tetraloma::prelude`.

## Operators and fields

Evaluation and basis integration pair a grid function with an
[`Op`](../api/tetraloma/enum.Op.html) and produce or consume a
[`FunctionFields`](../api/tetraloma/struct.FunctionFields.html). Every operator is checked
against the effective [`MapType`](../api/tetraloma/enum.MapType.html) and mesh dimensions
$(t, g)$ (topological dimension $t$, geometric dimension $g$); unsupported combinations return
`GridError::SpaceMismatch`.

| `MapType` | `Op` | Components per block component | Notes |
| --- | --- | --- | --- |
| `Identity` | `Op::Value` | $1$ | Scalar value (or one per block component) |
| `Identity` | `Op::Grad` | $g$ | Physical gradient $\nabla u = K^\top \hat{\nabla}\hat{u}$ |
| `CovariantPiola` | `Op::Value` | $g$ | Tangential vector field $u = K^\top \hat{u}$ |
| `CovariantPiola` | `Op::Curl` | $1$ ($t = 2$), $3$ ($t = 3$) | Scalar $\operatorname{rot}$ in 2D and on 3D surfaces; 3-vector curl in 3D |
| `ContravariantPiola` | `Op::Value` | $g$ | Normal-flux vector field $u = J\hat{u} / \det J$ |
| `ContravariantPiola` | `Op::Div` | $1$ | Physical divergence $\nabla \cdot u = \hat{\nabla}\cdot\hat{u} / \det J$ |
| `L2Piola` | `Op::Value` | $1$ | Scaled discontinuous value $u = \hat{u} / \det J$ |

On oriented surfaces embedded in 3D ($t = 2$, $g = 3$), `ContravariantPiola` (`Op::Value` and
`Op::Div`), `CovariantPiola` (`Op::Curl`, scalar $\operatorname{rot}$) and `L2Piola` (`Op::Value`)
divide by the signed surface determinant $\det_s J = s\,\sqrt{\det(J^\top J)}$, where $s = -1$ on
cells with bit $0$ of `CellBlock::flags` set and $s = +1$ otherwise, while integration measures
always use the positive area element $|\det J| = \sqrt{\det(J^\top J)}$.

[`FunctionFields`](../api/tetraloma/struct.FunctionFields.html) stores values for every cell
block of a mesh in the same cell-tiled, chunked layout as
[`QuadField`](../api/tetraloma/struct.QuadField.html), generalised to a runtime component count.
With tile width $T$ (`fields.tile()`), $n_q$ points per cell (`fields.num_points(b)`) and $m$
flat real components (`fields.components()`), component $k$ at point $q$ of local chunk cell $c$
lies at

```text
((c / T) * n_q * m + q * m + k) * T + c % T
```

Flat components follow `[block_comp][op_comp][part]` order with the real/imaginary part
innermost, so $m = \text{block\_size} \times \text{op\_val\_size} \times \text{PARTS}$ (with
$\text{PARTS} = 1$ for real functions and $2$ for complex functions). Calling
`FunctionFields::uninit(&mesh, &rule, components)` allocates uninitialised tiled chunks for
custom kernels or basis integration, `block` and `block_mut` expose the underlying chunks, and
`to_host_cell_major(b)` unpacks block `b` into plain `[cell][point][component]` order on the
host.

A [`GridFunctionRef`](../api/tetraloma/struct.GridFunctionRef.html) is a read-only grid function
that borrows its [`FunctionSpace`](../api/tetraloma/struct.FunctionSpace.html) and device
coefficient buffer without copying. In particular, `GridFunctionRef::geometry(&space)` wraps a
mesh's coordinate buffer (`mesh.nodes()`, stored relative to `mesh.origin()`) for a space
created by `FunctionSpace::geometry`, returning `GridError::SpaceMismatch` for any other space.
Both [`GridFunction`](../api/tetraloma/struct.GridFunction.html) and `GridFunctionRef` implement
the sealed trait [`Source`](../api/tetraloma/trait.Source.html), giving generic code uniform
read-only access to `space()` and `coefficients()`.

```rust
use tetraloma::prelude::*;
# fn main() -> Result<(), Box<dyn std::error::Error>> {
let client = cubecl::Device::cpu()?.client();

// A unit square of two linear triangles on the CPU runtime.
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

// Allocate a tiled FunctionFields buffer matching a degree-2 quadrature rule.
let rule = QuadRule::for_grid(&mesh, 2)?;
let nq = rule.get(Cell2::Triangle)?.len();
let mut fields = FunctionFields::uninit(&mesh, &rule, 2)?;
assert_eq!((fields.num_blocks(), fields.num_cells(0), fields.num_points(0)), (1, 2, nq));
for chunk in fields.block_mut(0) {
    chunk.data.write_host(&vec![1.5f64; chunk.data.len()])?;
}
assert_eq!(fields.to_host_cell_major(0)?, vec![1.5f64; 2 * nq * 2]);

// Borrow the mesh's coordinates without copying via GridFunctionRef::geometry and Source.
fn coeff_count<G: DeviceGrid, S: Source<G>>(src: &S) -> usize {
    src.coefficients().len()
}
let geom_space = FunctionSpace::geometry(&mesh)?;
let geom_view = GridFunctionRef::geometry(&geom_space)?;
let owned = GridFunction::<_, f64>::zeros(&geom_space)?;
assert_eq!(coeff_count(&geom_view), mesh.nodes().len());
assert_eq!(coeff_count(&owned), coeff_count(&geom_view));
let op = Op::Grad;
assert!(matches!(op, Op::Grad));
# Ok(()) }
```
