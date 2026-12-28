# Evaluating grid functions

Grid functions store degree-of-freedom coefficients on the compute device (see
[Function spaces](function-spaces.md)), while finite-element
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

Evaluation and integration run on the native CPU backend and on every CubeCL runtime.
Use the grid client for coefficients, point sets and field chunks. Mixing native CPU and
CubeCL storage gives `GridError::BackendMismatch`. For a different CubeCL server,
`FunctionFields::uninit`, quadrature evaluation and `FunctionSpace::integrate_basis` report
`GridError::SpaceMismatch` for a rule's point set. A foreign field chunk passed to basis
integration, a foreign coefficient buffer or either foreign buffer of a `CellPoints` gives
`GridError::Server` with `ServerError::ForeignHandle`.

```rust
use tetraloma::prelude::*;
# fn main() -> Result<(), Box<dyn std::error::Error>> {
let client = tetraloma::Device::from(cubecl::Device::cpu()?).client()?;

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

## Evaluating at quadrature points

Calling `evaluate(&rule, op)` on a [`GridFunction`](../api/tetraloma/struct.GridFunction.html) or
[`GridFunctionRef`](../api/tetraloma/struct.GridFunctionRef.html) evaluates the chosen
[`Op`](../api/tetraloma/enum.Op.html) at every quadrature point of a
[`QuadRule`](../api/tetraloma/struct.QuadRule.html) across every cell block of the mesh. On the
device, evaluation runs in three stages:

1. **Gather:** global coefficients are gathered per cell into a padded element vector, applying
   the signed-permutation sub-entity transformations folded into the dofmap.
2. **Dense face transformations:** on continuous tetrahedral `N1curl` and `RaviartThomas` spaces
   of degree $p \ge 2$, a separate pass applies each cell's composed face transformation matrix
   $M_c$ in place so dense transforms stay decoupled from evaluation kernels.
3. **Contraction and push-forward:** each cell contracts its local coefficients against the cached
   reference-element tabulation and computes only the geometric factors that the space's map type
   and operator need — none for `Identity` values, $K$ for `Identity` gradients and
   `CovariantPiola` values, $J$ and $\det J$ for `ContravariantPiola` values and 3D
   `CovariantPiola` curls, and $\det J$ alone for `L2Piola` values, 2D/surface curls and
   divergences. On oriented surfaces embedded in 3D ($t = 2$, $g = 3$), the signed surface
   determinant $\det_s J = s\,\sqrt{\det(J^\top J)}$ is taken from bit $0$ of `CellBlock::flags`.

To evaluate at facet quadrature points — for example to inspect trace continuity or assemble jump
terms across interior facets — call `evaluate_facets(&facet_rule, op)` with a
[`FacetQuadRule`](../api/tetraloma/struct.FacetQuadRule.html). Each cell block of the returned
[`FunctionFields`](../api/tetraloma/struct.FunctionFields.html) holds $\sum_f n_f$ points per cell
in facet-major order, matching the offsets reported by
[`FacetPointSet`](../api/tetraloma/struct.FacetPointSet.html).

Each kernel stage (`FunctionGather`, `DofTransform`, `FunctionEval`, `FunctionEvalComplex` and
`FunctionAccumulate`) selects its execution strategy (`direct`, `loops`, `shared` or `cooperative`)
automatically from `tetraloma-function`'s built-in degree policy according to the device class,
kernel family, cell type, scalar size and polynomial degree (`FunctionAccumulate` always uses
`loops`). Set `TETRALOMA_FUNCTION_STRATEGY` to override the policy globally or per kernel family
when debugging or profiling (see [Performance settings](../devices.md#performance-settings)).

```rust
use tetraloma::prelude::*;
# fn main() -> Result<(), Box<dyn std::error::Error>> {
let client = tetraloma::Device::from(cubecl::Device::cpu()?).client()?;

// A 1×1 unit square split into two linear triangles.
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

// Scalar linear function u(x, y) = 2x + 3y + 1 in continuous P1 Lagrange.
let p1 = ElementFamily {
    family: Family::Lagrange,
    degree: 1,
    variant: Variant::Nodal(NodeFamily::Equispaced),
    map: None,
};
let space = FunctionSpace::new(&mesh, p1, Continuity::Continuous, &[])?;
let coeffs = [1.0, 3.0, 4.0, 6.0];
let u = GridFunction::<_, f64>::from_coefficients(
    &space,
    DeviceBuffer::from_host(&client, &coeffs)?,
)?;

let rule = QuadRule::for_grid(&mesh, 2)?;
let grad = u.evaluate(&rule, Op::Grad)?.to_host_cell_major(0)?;
for g in grad.chunks_exact(2) {
    assert!((g[0] - 2.0).abs() < 1e-12 && (g[1] - 3.0).abs() < 1e-12);
}

// Evaluate on every edge of every triangle with a facet rule; traces agree on the shared edge.
let frule = FacetQuadRule::for_grid(&mesh, 2)?;
let fvals = u.evaluate_facets(&frule, Op::Value)?;
assert_eq!(fvals.num_points(0), frule.get(Cell2::Triangle)?.points().len());

// Covariant Piola space (N1curl) needs edges created first; its curl in 2D is scalar rot.
let n1 = ElementFamily {
    family: Family::N1curl,
    degree: 1,
    variant: Variant::Legendre,
    map: None,
};
mesh.create_entities_for(&n1, Continuity::Continuous)?;
let curl_space = FunctionSpace::new(&mesh, n1, Continuity::Continuous, &[])?;
let w = GridFunction::<_, f64>::zeros(&curl_space)?;
let rot = w.evaluate(&rule, Op::Curl)?;
assert_eq!(rot.components(), 1);
# Ok(()) }
```

## Geometry views and complex functions

A geometry view constructed by `GridFunctionRef::geometry(&geom_space)` borrows the mesh's
coordinate buffer (`mesh.nodes()`, shifted by `mesh.origin()`) without copying. Evaluating it
with `Op::Value` at a [`QuadRule`](../api/tetraloma/struct.QuadRule.html) therefore equals the
mesh's physical quadrature points minus `mesh.origin()`, and evaluating it with `Op::Grad`
returns the identity on codimension-$0$ meshes or the tangent projector on embedded curves and
surfaces.

Complex grid functions use `num_complex::Complex<F>` as their
[`FieldScalar`](../api/tetraloma/trait.FieldScalar.html) parameter (`PARTS = 2`). Both coefficient
vectors and evaluated [`FunctionFields`](../api/tetraloma/struct.FunctionFields.html) interleave
real and imaginary parts innermost (`[block_comp][op_comp][part]`), so evaluating a complex
function applies the same real arithmetic to each part in a fixed order and agrees with
evaluating its real and imaginary parts separately (bitwise on the CPU runtime when both run the
same strategy).

```rust
use num_complex::Complex;
use tetraloma::prelude::*;
# fn main() -> Result<(), Box<dyn std::error::Error>> {
let client = tetraloma::Device::from(cubecl::Device::cpu()?).client()?;

// A shifted unit square: mesh.nodes() stores coordinates relative to mesh.origin().
let coords = [10.0, 20.0, 11.0, 20.0, 10.0, 21.0, 11.0, 21.0];
let tri = CoordinateElement::<D2> {
    cell: Cell2::Triangle,
    degree: 1,
    family: NodeFamily::Equispaced,
};
let mesh: PlanarMesh<f64> = MeshBuilder::new(&client)
    .nodes(&coords, None)
    .cell_block(tri, &[0, 1, 2, 3, 2, 1], None)
    .build()?;

let rule = QuadRule::for_grid(&mesh, 2)?;
let geom_space = FunctionSpace::geometry(&mesh)?;
let geom_view = GridFunctionRef::geometry(&geom_space)?;
let rel = geom_view.evaluate(&rule, Op::Value)?.to_host_cell_major(0)?;
let phys = mesh.physical_points(&rule)?.blocks[0].to_host_cell_major()?;
let origin = mesh.origin();
for (q, &[x, y]) in phys.iter().enumerate() {
    assert!((rel[2 * q] - (x - origin[0])).abs() < 1e-12);
    assert!((rel[2 * q + 1] - (y - origin[1])).abs() < 1e-12);
}

// Complex function evaluated alongside its real and imaginary parts.
let p1 = ElementFamily {
    family: Family::Lagrange,
    degree: 1,
    variant: Variant::Nodal(NodeFamily::Equispaced),
    map: None,
};
let space = FunctionSpace::new(&mesh, p1, Continuity::Continuous, &[])?;
let re = [1.0, 2.0, 3.0, 4.0];
let im = [-0.5, 0.25, 1.5, -2.0];
let cx: Vec<f64> = re.iter().zip(&im).flat_map(|(&r, &i)| [r, i]).collect();
let u_re = GridFunction::<_, f64>::from_coefficients(&space, DeviceBuffer::from_host(&client, &re)?)?;
let u_im = GridFunction::<_, f64>::from_coefficients(&space, DeviceBuffer::from_host(&client, &im)?)?;
let u_cx = GridFunction::<_, Complex<f64>>::from_coefficients(&space, DeviceBuffer::from_host(&client, &cx)?)?;

let val_re = u_re.evaluate(&rule, Op::Value)?.to_host_cell_major(0)?;
let val_im = u_im.evaluate(&rule, Op::Value)?.to_host_cell_major(0)?;
let val_cx = u_cx.evaluate(&rule, Op::Value)?.to_host_cell_major(0)?;
for (q, (&r, &i)) in val_re.iter().zip(&val_im).enumerate() {
    assert_eq!(val_cx[2 * q].to_bits(), r.to_bits());
    assert_eq!(val_cx[2 * q + 1].to_bits(), i.to_bits());
}
# Ok(()) }
```

## Integrating against the basis

[`FunctionSpace`](../api/tetraloma/struct.FunctionSpace.html)`::integrate_basis`
performs the algebraic transpose of evaluation: given quadrature-point values $v$ in a
[`FunctionFields`](../api/tetraloma/struct.FunctionFields.html) and an
[`Op`](../api/tetraloma/enum.Op.html), it assembles the device L-vector

$$b_i = \sum_K \sum_q w_q \, |\det J(\xi_q)| \, v(x_q) \cdot \operatorname{op}(\varphi_i)(x_q)$$

for every degree of freedom $i$ in the space, satisfying the discrete adjoint identity
$\langle B u, v \rangle_{w |\det J|} = \langle u, B^\top v \rangle$ for every map type, operator,
block shape and scalar precision (including flipped cells and oriented 3D surfaces, where Piola
push-forwards use $\det_s J$ while the quadrature measure stays positive $|\det J|$).

Real or complex arithmetic is inferred automatically from `values.components()`: passing
`block_size * op_val_size` components produces a real L-vector (`PARTS = 1`), passing twice that
produces an interleaved complex L-vector (`PARTS = 2`), and any other component count returns
`GridError::LengthMismatch`. The quadrature rule must carry weights (`PointSet::weights()`), and
every chunk of `values` is validated before kernels launch.

On distributed meshes, `integrate_basis` is collective and integrates **owned cells only**
(`0..cell_block.index_map.num_owned()`), then applies any dense face transpose $M_c^\top$,
accumulates cell contributions in a fixed `(block, cell, slot)` order, reverse-scatters ghost DOF
contributions to their owning ranks (`ReverseOp::Add`), and zeroes all ghost entries with `+0.0`.
Ghost cells are therefore never double-counted and their entries in `values` never contribute to
the result. Local validation, integration, allocation, and reverse-scatter preparation errors
agree across ranks before the halo exchange, and post-exchange errors agree before returning, so
a failure on one rank returns `GridError::RemoteFailure` on unaffected ranks instead of
deadlocking.

```rust
use tetraloma::prelude::*;
# fn main() -> Result<(), Box<dyn std::error::Error>> {
let client = tetraloma::Device::from(cubecl::Device::cpu()?).client()?;

// A 1×1 unit square split into two linear triangles.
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
let rule = QuadRule::for_grid(&mesh, 2)?;

// 1. Load vector for f(x) = 1: sum owned DOFs and reduce across the communicator.
//    Because P1 Lagrange forms a partition of unity, the global sum equals the mesh measure.
let mut ones = FunctionFields::uninit(&mesh, &rule, 1)?;
for chunk in ones.block_mut(0) {
    chunk.data.write_host(&vec![1.0f64; chunk.data.len()])?;
}
let load = space.integrate_basis(&rule, &ones, Op::Value)?.to_host()?;
let owned = space.index_map().num_owned();
assert!(load[owned..].iter().all(|&v| v == 0.0));
let local_total: f64 = load[..owned].iter().sum();
let global_total = mesh.comm().sum(local_total);
assert!((global_total - mesh.measure(2)?).abs() < 1e-12);

// 2. Adjoint identity ⟨∇u, v⟩ = ⟨u, (∇)ᵀ v⟩ with Op::Grad (2 components per point).
let u_coeffs = [1.0, -0.5, 2.0, 0.75];
let u = GridFunction::<_, f64>::from_coefficients(
    &space,
    DeviceBuffer::from_host(&client, &u_coeffs)?,
)?;
let grad_u = u.evaluate(&rule, Op::Grad)?.to_host_cell_major(0)?;
let mut v = FunctionFields::uninit(&mesh, &rule, 2)?;
for chunk in v.block_mut(0) {
    chunk.data.write_host(&vec![0.5f64; chunk.data.len()])?;
}
let v_host = v.to_host_cell_major(0)?;
let btv = space.integrate_basis(&rule, &v, Op::Grad)?.to_host()?;

let ps = rule.get(Cell2::Triangle)?;
let detj = mesh.detj(&rule)?.blocks[0].to_host_cell_major()?;
let nq = ps.len();
let mut lhs = 0.0;
for c in 0..2 {
    for q in 0..nq {
        let wj = ps.weights()[q] * detj[c * nq + q].abs();
        for g in 0..2 {
            lhs += wj * grad_u[(c * nq + q) * 2 + g] * v_host[(c * nq + q) * 2 + g];
        }
    }
}
let rhs: f64 = u_coeffs.iter().zip(&btv).map(|(&a, &b)| a * b).sum();
assert!((lhs - rhs).abs() < 1e-12);
# Ok(()) }
```

## Evaluating at per-cell points

When each evaluation point lives in its own cell at its own reference coordinates — for example
for probe sampling, particle tracking, or singular quadrature — pack the pairs `(cells[i], ξ_i)`
of one cell block into [`CellPoints`](../api/tetraloma/struct.CellPoints.html) and call
`evaluate_at(&points, op)` on a [`GridFunction`](../api/tetraloma/struct.GridFunction.html) or
[`GridFunctionRef`](../api/tetraloma/struct.GridFunctionRef.html).

Evaluation stays entirely on the compute device without downloading `CellPoints`: the library
gathers and transforms the target block's local coefficients, projects them onto the reference
cell's orthonormal polynomial basis, evaluates values and reference derivatives with the device
basis evaluator (clamping pyramid reference coordinate $\xi_2 \le 1 - 2^{-10}$, matching the
coordinate pull-back), computes the required per-point geometric factors ($J$, $K$, and on
oriented 3D surfaces the signed $\det_s J$), and applies the same push-forward as `evaluate`.

The returned [`FunctionFields`](../api/tetraloma/struct.FunctionFields.html) contains one entry
per cell block of the mesh (`num_blocks() == mesh.cell_blocks().len()`): block `points.block()`
holds `points.len()` single-point tiled items (`num_cells(b0) == points.len()`,
`num_points(b0) == 1`, so `to_host_cell_major(b0)` returns flat `[i][component]` order), and
every other block is empty. Passing an out-of-range block index or a non-empty `CellPoints` for
an empty cell block returns `GridError::SpaceMismatch`. Every local cell index `cells[i]` must lie
in `0..mesh.cell_blocks()[points.block()].index_map.num_local()`; because `CellPoints` is never
downloaded to the host, an out-of-range cell index yields unspecified (but memory-safe) values.

```rust
use tetraloma::prelude::*;
# fn main() -> Result<(), Box<dyn std::error::Error>> {
let client = tetraloma::Device::from(cubecl::Device::cpu()?).client()?;

// A 1×1 unit square split into two linear triangles.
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

// Scalar linear function u(x, y) = 2x + 3y + 1 in continuous P1 Lagrange.
let p1 = ElementFamily {
    family: Family::Lagrange,
    degree: 1,
    variant: Variant::Nodal(NodeFamily::Equispaced),
    map: None,
};
let space = FunctionSpace::new(&mesh, p1, Continuity::Continuous, &[])?;
let u = GridFunction::<_, f64>::from_coefficients(
    &space,
    DeviceBuffer::from_host(&client, &[1.0, 3.0, 4.0, 6.0])?,
)?;

// Probe two different reference points in two different cells of block 0.
let cells = DeviceBuffer::from_host(&client, &[0u32, 1])?;
let ref_pts = DeviceBuffer::from_host(&client, &[0.25, 0.5, 0.25, 0.25])?;
let cp = CellPoints::<f64, D2>::new(&client, 0, cells, ref_pts)?;

// Physical positions via GridFunctionRef::geometry + mesh.origin().
let geom_space = FunctionSpace::geometry(&mesh)?;
let geom = GridFunctionRef::geometry(&geom_space)?;
let rel_xyz = geom.evaluate_at(&cp, Op::Value)?.to_host_cell_major(0)?;
let origin = mesh.origin();

let vals = u.evaluate_at(&cp, Op::Value)?;
assert_eq!((vals.num_cells(0), vals.num_points(0)), (2, 1));
let vals_host = vals.to_host_cell_major(0)?;
for i in 0..cp.len() {
    let x = rel_xyz[2 * i] + origin[0];
    let y = rel_xyz[2 * i + 1] + origin[1];
    assert!((vals_host[i] - (2.0 * x + 3.0 * y + 1.0)).abs() < 1e-12);
}

let grad = u.evaluate_at(&cp, Op::Grad)?.to_host_cell_major(0)?;
for g in grad.chunks_exact(2) {
    assert!((g[0] - 2.0).abs() < 1e-12 && (g[1] - 3.0).abs() < 1e-12);
}
# Ok(()) }
```
