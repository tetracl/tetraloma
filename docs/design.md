# tetraloma — Design B: typed dimensions, runtime cells (revised design)

The design reference for implementation. It changes only through ADRs; `docs/adr/README.md` lists them.

## 1. Summary

tetraloma is a GPU-resident mesh library in Rust built on CubeCL 0.11. It serves as the foundation for strongly typed FEM and BEM crates. It encodes the topological and geometric dimensions in the type system as `Mesh<F, TD, GD, C>`, and keeps cell types and geometry degree as runtime values stored per block. Methods that make sense only for some embeddings (normals, inverse Jacobians, boundaries) exist only where their trait bounds hold, so misuse is a compile error. CubeCL comptime parameters then recover full kernel specialisation from the runtime values.

- **Scope:** 1D–3D meshes with D_TOP ≤ D_GEO ≤ 3, all standard cells including hybrid meshes, arbitrary geometry degree (device kernels verified and optimised for p ≤ 8; pyramids p ≤ 3; ADR-0041), and device residency on CUDA, HIP, Vulkan, Metal and CPU (tetraloma's native host SIMD backend; ADR-0092, ADR-0096, ADR-0106). It also covers MPI distribution with partitioning, Gmsh MSH 4.1 import and export, and VTK export. It also provides finite elements (Lagrange, DG, N1curl and RT at arbitrary degree; sections 26–27), and device-resident function spaces and grid functions with evaluation, interpolation and output (sections 28–32) (ADR-0071).
- **Audience:** library architects and the coding agents that implement it.
- **Name:** tetraloma, the project's permanent name, which replaced the placeholder of the earlier milestones in E1 (ADR-0066).

**Main changes from the draft:**

- the crate graph keeps serial builds free of MPI and lets kernels live where they are used;
- orientation is keyed on partition-independent origin vertex ids;
- the topology algorithm, ownership rules and pipeline order are corrected;
- f32 is a first-class precision and device limits are respected, so wgpu and Metal are real targets;
- prism and pyramid node layouts follow the DefElement conventions;
- coupe and the Python bindings are removed;
- every milestone has measurable acceptance tests.

**API caveat.** Code sketches follow the released CubeCL 0.11.0 API (crates.io, 6 October 2026), checked against its source but not compiled. That API has a runtime-erased `Client` obtained from `cubecl::Device`, slice kernel arguments, `Vector<F, N>` lanes whose size is given at launch, `BufferArg::from_raw_parts(handle, len)`, runtime scalars passed as plain values, and `#[comptime]` parameters. CubeCL is alpha and announces breaking changes between minor versions, so the version is pinned (fixed decision 2): `=0.11.0`, and `=0.11.4` from the first task of M27. The sketches still follow 0.11.0 (ADR-0109).

## 2. Requirements and decisions

The requirements are unchanged from the draft, apart from the development targets, CPU performance, and elements and grid functions (ADR-0071). Eleven design decisions are fixed, three topics are out of scope (ADR-0071), and the review settled five open questions.

### Requirements

- **Cells:** interval, triangle, quadrilateral, tetrahedron, hexahedron, prism (wedge) and pyramid, including hybrid meshes that mix cell types of the same topological dimension.
- **Embedding:** topological dimension D_TOP embedded in geometric dimension D_GEO with D_TOP ≤ D_GEO ≤ 3. This covers curves in 2D and 3D, surfaces in 3D, and the usual D_TOP = D_GEO case.
- **Device residency:** all large mesh arrays live on the compute device. The host keeps only metadata and communication bookkeeping.
- **Backends:** CUDA, HIP, Vulkan and Metal (native runtime; ADR-0105), and CPU through tetraloma's native host SIMD backend; CubeCL serves GPU backends only (ADR-0092, ADR-0096, ADR-0106). f64 is used where the device supports it; f32 must work everywhere.
- **CPU performance:** on GPUs, CubeCL vectors drive coalesced wide accesses; on CPUs, a native host SIMD backend (`core::arch` intrinsics quarantined inside `tetraloma-device/src/simd/` with runtime ISA dispatch for Scalar, NEON, AVX2+FMA and AVX-512, plus a centralized bounded `rayon` pool) runs every kernel, and GPU `#[cube]` kernels are untouched by it (ADR-0092, ADR-0096, ADR-0106).
- **Development and test targets:** a local Apple-silicon Mac (Claude Code runs here; CPU backend and Metal; ADR-0034, ADR-0096), UCL Locust (NVIDIA Grace Hopper GH200) as the CUDA platform for routine runs, milestone reviews and benchmarks, a private AVX-512 VM for suitable non-MPI CPU runs (ADR-0097), UCL Kathleen (Slurm, Xeon Gold 6248 Cascade Lake with AVX-512) for prescribed x86-64 AVX-512 benchmarks, larger jobs, hardware-specific comparisons, fallback and two-node MPI, an RTX A4000 workstation (sm_86) as the first CUDA fallback when Locust is unavailable and for architecture comparisons (ADR-0037), and Myriad for multi-GPU tests, architecture comparisons and requests of the maintainer, no longer as a routine fallback (ADR-0014, ADR-0016, ADR-0103). Hosted CI has a pull request set and a nightly set (ADR-0103). See "Development environment and test targets".
- **Distribution:** MPI-distributed meshes with ownership, ghost layers and parallel partitioning. PT-Scotch is the production default; other partitioners are pluggable, among them tetraloma's own multilevel partitioners in Rust, on the host and on the devices (sections 33–34; ADR-0086).
- **High order:** geometry of arbitrary polynomial degree, with sub-entity orientation information for later high-order FEM and BEM.
- **Elements and grid functions:** Lagrange elements for continuous and discontinuous Galerkin methods on every cell; N1curl and RT elements on triangles, quadrilaterals, tetrahedra and hexahedra, at arbitrary degree; push-forwards and pull-backs for D_TOP ≤ D_GEO; high-order quadrature; function spaces and grid functions created, stored, evaluated and interpolated on the device (ADR-0071).
- **I/O:** Gmsh MSH 4.1 import and export, and VTK export (VTU/PVTU, VTKHDF) including VTK Lagrange cells.
- **Generic:** no assumption about the discretisation built on top (FEM, BEM, DG, FV).

### Fixed decisions

1. Design B: compile-time (D_TOP, D_GEO), runtime cell types and degrees. Designs A and C appear only for comparison.
2. CubeCL is pinned to `=0.11.4` from the first task of M27, and to `=0.11.0` until then. That task moves every CubeCL pin of the repository before any adapter code and leaves the policies of section 8 byte-identical (ADR-0109).
3. Reference-cell conventions follow ndelement main at commit f8cbffe (codeberg.org/nd-project/nd, mirrored at github.com/bempp/nd). Those conventions are the DefElement conventions. ndelement 0.4.0 on crates.io still uses the older Basix simplex order.
4. tetraloma-refcell holds tetraloma's own tables, and tetraloma-element its own element definitions. ndelement is used only in the unpublished tetraloma-conformance crate (ADR-0071).
5. Edge and face vertex lists are stored in canonical orientation as well as per-cell orientation bits, a deliberate difference from DOLFINx.
6. High-order pyramids go to VTK only as linear or subdivided cells.
7. Canonical orientation is keyed on origin vertex ids (decided in review, Q1).
8. wgpu and Metal are real targets (Q2).
9. The CI default partitioner is the built-in block partitioner plus vendored METIS on rank 0; PT-Scotch runs in its own CI job (Q3).
10. Development targets: the local Mac runs Claude Code and the CPU-runtime and Metal tests (ADR-0034); Locust (GH200) is the CUDA platform for routine runs, milestone reviews and benchmarks; the private AVX-512 VM takes suitable non-MPI work first (ADR-0097), while Kathleen handles larger runs, the prescribed x86-64 AVX-512 benchmarks, fallback and two-node MPI; the A4000 workstation is the fallback when Locust is unavailable (ADR-0037); Myriad runs multi-GPU tests, architecture comparisons and what the maintainer asks for (ADR-0014, ADR-0016, ADR-0103).
11. On GPUs, SIMD is written in CubeCL kernels with `Vector<F, N>`; on CPUs, a native host SIMD backend implements host SIMD via `core::arch` intrinsics quarantined exclusively inside `tetraloma-device/src/simd/` (Scalar, AArch64 NEON, x86-64 AVX2+FMA, x86-64 AVX-512 on stable Rust 1.99; zero external SIMD crates, no nightly `std::simd`, no intrinsics outside that module; ADR-0092). Vector sizes per kernel family, device class and scalar size come from benchmarks (M3s, M10c, M26). From M10 the vector and degree policies hold four generic sets, CPU and GPU for f32 and f64, chosen to be good enough on every benchmark platform rather than optimal on one (ADR-0058; the CubeCL CPU records before M26 stay under `docs/perf/` as history, ADR-0092, ADR-0096, ADR-0106).

### Out of scope

- **Python bindings.** `AnyMesh` exists for file I/O only.
- **coupe** is not used.
- **Singular quadrature for BEM** (Sauter–Schwab, Duffy) belongs to a future BEM crate, which builds on section 27's point sets (ADR-0071).

### Decisions taken in review

| Question | Decision | Where it applies |
| --- | --- | --- |
| Q1: which vertex ids define canonical orientation? | Origin vertex ids: Gmsh node tags, builder ids, or ids inherited from a parent mesh | Reference cells and conventions; topology construction; A.6 |
| Q2: are wgpu and Metal real targets? | Yes | Device model and backends; testing; workspace and CI |
| Q3: CI default partitioner | Built-in block partitioner, plus vendored METIS on rank 0 | Partitioning; workspace and CI |
| Q4: prism and pyramid node layouts | Defined by tetraloma from the DefElement paper's conventions (Scroggs et al., [arXiv:2506.20188](https://arxiv.org/html/2506.20188)) | Reference cells and conventions; A.5 |
| Q5: orientation scope | Manifold surfaces only. Non-manifold surfaces and interior-interface submeshes are not supported. | Geometry; tags, regions and submeshes |

## 3. Design rationale

Design B types the six valid (D_TOP, D_GEO) pairs and leaves everything else to runtime values. This catches the dimension and codimension errors that matter for FEM and BEM, at small cost. CubeCL compiles kernels just in time and accepts host values as comptime constants, so a kernel launched with cell type, degree and dimensions as comptime parameters is specialised as if they were Rust generics. Moving more information into the host type system therefore buys type safety and ergonomics, but almost no device performance.

### Position on the design spectrum

| Aspect | A: runtime-driven | B: typed dimensions (this design) | C: compile-time first |
| --- | --- | --- | --- |
| Topological dimension | runtime u8 | type marker D1/D2/D3 | derived from cell type |
| Geometric dimension | runtime u8 | type marker | type marker |
| Cell type | runtime enum per block | runtime enum, restricted per D_TOP | zero-sized type; tuples for mixed meshes |
| Geometry degree | runtime u32 | runtime u32 | `Const<P>` or `Dyn` |
| Serial vs distributed | runtime enum | type parameter `C: Comm` | typestate |
| Dimension errors caught | at run time | at compile time | at compile time |
| Mixed-cell meshes | native | native | type-level lists and visitors |
| Host monomorphisations | about 2 | about 24 (6 pairs × 2 scalars × 2 communicators) | 60+ |
| Closest relatives | DOLFINx, MFEM, NGSolve | deal.II, Dune, ndmesh | nalgebra Const/Dyn pattern, static Dune geometries |

### Lessons from existing libraries

| Library | Adopt | Avoid |
| --- | --- | --- |
| FEniCSx / DOLFINx | Topology/geometry split; IndexMap with owned and ghost split; per-cell-type blocks; parallel creation pipeline with graph reordering before numbering; cell permutation info; MeshTags; EntityMap for submeshes | Host-only containers; connectivity objects that cannot live on a device |
| MFEM | Explicit host/device validity; geometric factors precomputed at quadrature points; element-wise (E-vector) layouts; GPU-aware MPI switch | Per-element heap objects and virtual dispatch per element |
| NGSolve / Netgen | Codimension-based addressing (VOL, BND, BBND, BBBND); regions by name; raising geometry degree after loading | Tight coupling to one mesh generator |
| Firedrake | Geometry as a vector-valued field; explicit manifold cell orientation; locality-improving renumbering | Dependence on a CPU-resident external mesh manager |
| nd (ndelement, ndmesh) | DefElement reference-cell numbering, orientation bits and Lagrange layout, so the FEM/BEM layer can use ndelement directly; a small trait vocabulary for downstream crates | Per-entity host iteration as the main access path on GPUs |
| deal.II (matrix-free) | Vectorization over cells: batches of cells in SIMD lanes, with data tiled by cells | Scattering per-ISA intrinsics across library crates: CubeCL drives GPU codegen, and from M24 host CPU SIMD intrinsics are quarantined inside one small module `tetraloma-device/src/simd/` (ADR-0092) |

Design B therefore takes the data model of DOLFINx and the device-memory discipline of MFEM. It adds the compile-time (dim, spacedim) pair of deal.II (`Triangulation<dim, spacedim>`) and Dune (dim, dimworld). From ndmesh it takes the idea of a small trait vocabulary that downstream crates program against.

ndelement at f8cbffe has no Lagrange elements on prisms or pyramids. For those cells tetraloma defines the layout itself, from the same DefElement conventions.

## 4. Architecture

The pair (D_TOP, D_GEO) is typed; cell type and geometry degree are runtime values stored per block. The pair determines the shape of almost everything a FEM or BEM code computes from a mesh:

- Jacobians are D_GEO × D_TOP;
- normals exist only in codimension 1, and inverse Jacobians only in codimension 0;
- the boundary of a mesh has dimension D_TOP − 1.

There are only six valid pairs. The type system also restricts which cell types may appear: a D2 mesh holds only triangles and quadrilaterals.

### Dimension markers

**Listing B1 — type-level dimensions (tetraloma-dims, no dependencies)**

```rust
use core::{fmt::Debug, hash::Hash};

mod sealed { pub trait Sealed {} }

pub trait Dim: sealed::Sealed + Copy + Default + Debug + Eq + Hash + Send + Sync + 'static {
    const N: usize;
    /// One dimension lower. D0::Lower = D0; D0 is not a TopoDim, so it never has a boundary.
    type Lower: Dim;
    /// [T; N] on stable Rust, without generic_const_exprs.
    type Array<T: Copy + Default>: Copy + Default + AsRef<[T]> + AsMut<[T]>;
}

#[derive(Clone, Copy, Default, Debug, PartialEq, Eq, Hash)] pub struct D0;
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq, Hash)] pub struct D1;
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq, Hash)] pub struct D2;
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq, Hash)] pub struct D3;

impl sealed::Sealed for D0 {}
impl sealed::Sealed for D1 {}
impl sealed::Sealed for D2 {}
impl sealed::Sealed for D3 {}

impl Dim for D0 { const N: usize = 0; type Lower = D0; type Array<T: Copy + Default> = [T; 0]; }
impl Dim for D1 { const N: usize = 1; type Lower = D0; type Array<T: Copy + Default> = [T; 1]; }
impl Dim for D2 { const N: usize = 2; type Lower = D1; type Array<T: Copy + Default> = [T; 2]; }
impl Dim for D3 { const N: usize = 3; type Lower = D2; type Array<T: Copy + Default> = [T; 3]; }

/// TD can be embedded in GD (TD <= GD). Implemented for exactly six pairs.
pub trait EmbeddedIn<GD: Dim>: Dim {
    /// GD x TD Jacobian on the host: TD columns of GD entries (column-major).
    type Jacobian<T: Copy + Default>: Copy + Default;
    /// TD x GD pseudo-inverse K = (J^T J)^-1 J^T: GD columns of TD entries.
    type PseudoInverse<T: Copy + Default>: Copy + Default;
}
impl EmbeddedIn<D1> for D1 { type Jacobian<T: Copy + Default> = [[T; 1]; 1]; type PseudoInverse<T: Copy + Default> = [[T; 1]; 1]; }
impl EmbeddedIn<D2> for D1 { type Jacobian<T: Copy + Default> = [[T; 2]; 1]; type PseudoInverse<T: Copy + Default> = [[T; 1]; 2]; }
impl EmbeddedIn<D3> for D1 { type Jacobian<T: Copy + Default> = [[T; 3]; 1]; type PseudoInverse<T: Copy + Default> = [[T; 1]; 3]; }
impl EmbeddedIn<D2> for D2 { type Jacobian<T: Copy + Default> = [[T; 2]; 2]; type PseudoInverse<T: Copy + Default> = [[T; 2]; 2]; }
impl EmbeddedIn<D3> for D2 { type Jacobian<T: Copy + Default> = [[T; 3]; 2]; type PseudoInverse<T: Copy + Default> = [[T; 2]; 3]; }
impl EmbeddedIn<D3> for D3 { type Jacobian<T: Copy + Default> = [[T; 3]; 3]; type PseudoInverse<T: Copy + Default> = [[T; 3]; 3]; }

pub trait Codim0<GD: Dim>: EmbeddedIn<GD> {}
impl Codim0<D1> for D1 {}
impl Codim0<D2> for D2 {}
impl Codim0<D3> for D3 {}

pub trait Codim1<GD: Dim>: EmbeddedIn<GD> {}
impl Codim1<D2> for D1 {}
impl Codim1<D3> for D2 {}
```

Marker types are used instead of `const N: usize` generics, because stable Rust cannot express N − 1 in a return type, or `[T; N]` from an associated constant in generic code. `Dim` is sealed. The orphan rule then also stops downstream crates from adding `EmbeddedIn` or `Codim` impls for the markers.

### Cell families per topological dimension

**Listing B2 — admissible cells are part of the type (tetraloma-dims)**

```rust
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum CellType { Point, Interval, Triangle, Quadrilateral, Tetrahedron, Hexahedron, Prism, Pyramid }

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)] pub enum Cell1 { Interval }
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)] pub enum Cell2 { Triangle, Quadrilateral }
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)] pub enum Cell3 { Tetrahedron, Hexahedron, Prism, Pyramid }

/// A cell type used where a different topological dimension is required.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WrongCellDim { pub found: CellType, pub expected_tdim: usize }

pub trait TopoDim: Dim {
    type Cell: Copy + Eq + Hash + Debug + Send + Sync + 'static
        + Into<CellType> + TryFrom<CellType, Error = WrongCellDim>;
}
impl TopoDim for D1 { type Cell = Cell1; }
impl TopoDim for D2 { type Cell = Cell2; }
impl TopoDim for D3 { type Cell = Cell3; }
// From<CellN> for CellType and TryFrom<CellType> for CellN are generated by one macro.
```

`D0` is not a `TopoDim`: point meshes do not exist, so `boundary()` is unavailable on curve meshes. `CellType` lives in tetraloma-dims, so tetraloma-dims stays dependency-free and tetraloma-refcell builds on it.

### Mesh type

**Listing B3 — generic over scalar, dimensions and communicator, not over the backend (tetraloma)**

```rust
/// Scalar of mesh geometry (tetraloma-device, re-exported by tetraloma). Host arithmetic uses widen/narrow (or f64 directly), never method
/// calls on Self: CubeCL's Float and num_traits::Float share method names (sqrt, abs, min, ...),
/// and CubeCL's versions are device-only stubs that panic on the host.
pub trait Real: cubecl::prelude::Float + cubecl::prelude::CubeElement {
    fn widen(self) -> f64;
    fn narrow(x: f64) -> Self;
}
impl Real for f32 { fn widen(self) -> f64 { self as f64 } fn narrow(x: f64) -> Self { x as f32 } }
impl Real for f64 { fn widen(self) -> f64 { self } fn narrow(x: f64) -> Self { x } }

/// The struct carries only the bounds its fields need; struct bounds are not implied on stable
/// Rust. Constructors and methods require TD: EmbeddedIn<GD>. Mesh is not Clone (see try_clone).
pub struct Mesh<F: Real, TD: TopoDim, GD: Dim, C: Comm = Serial> {
    client: Client,                 // owned tetraloma-device client (ADR-0098)
    comm: C,                        // Listing S2c
    topology: Topology<TD>,         // cell and entity blocks, connectivity, vertex IndexMap, origin ids
    geometry: Geometry<F, TD, GD>,  // geometry blocks, nodes, node IndexMap, cached factors
    tags: TagRegistry,              // physical and elementary MeshTags per dimension, names (ADR-0012, ADR-0022)
}

pub type CurveMesh<F, C = Serial>   = Mesh<F, D1, D3, C>;
pub type PlanarMesh<F, C = Serial>  = Mesh<F, D2, D2, C>;
pub type SurfaceMesh<F, C = Serial> = Mesh<F, D2, D3, C>;
pub type VolumeMesh<F, C = Serial>  = Mesh<F, D3, D3, C>;

pub struct CellBlock<TD: TopoDim> {
    pub cell: TD::Cell,                 // e.g. Cell3::Prism
    pub index_map: IndexMap,            // [owned | ghost] cells of this block
    pub vertices: DeviceStrided<u32>,   // local vertex indices in reference-cell order
    pub origin_ids: DeviceBuffer<u32>,  // interleaved (hi ^ 0x8000_0000, lo) origin id of each cell
    pub flags: DeviceBuffer<u32>,       // bit 0: manifold orientation flipped (codimension 1)
}
impl<TD: TopoDim> CellBlock<TD> {      // CellBlock lives in tetraloma-topology (ADR-0012)
    pub fn new(cell: TD::Cell, index_map: IndexMap, vertices: DeviceStrided<u32>,
               origin_ids: DeviceBuffer<u32>, flags: DeviceBuffer<u32>) -> Self;
}

// CoordinateElement and GeometryBlock live in tetraloma-geometry, re-exported by tetraloma (ADR-0012).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct CoordinateElement<TD: TopoDim> { pub cell: TD::Cell, pub degree: u32, pub family: NodeFamily }

pub struct GeometryBlock<TD: TopoDim> {
    pub element: CoordinateElement<TD>,
    pub dofmap: DeviceStrided<u32>,     // cells x nodes-per-cell, into the node array
}
```

The communicator parameter defaults to `Serial`, so tests and single-GPU users never see MPI types. `Serial` implements `Comm` with no-op collectives, and its IndexMaps have no ghosts. `Mesh` is deliberately not `Send` (its index maps hold the communicator, ADR-0026): tetraloma runs one host thread per rank (see "Streams and threading").

### Methods that exist only where they make sense

**Listing B4 — capability by trait bound (tetraloma)**

```rust
impl<F, TD, GD, C> Mesh<F, TD, GD, C>
where F: Real, TD: TopoDim + EmbeddedIn<GD>, GD: Dim, C: Comm,
{
    pub const TDIM: usize = TD::N;
    pub const GDIM: usize = GD::N;
    pub fn tdim(&self) -> usize { TD::N }
    pub fn gdim(&self) -> usize { GD::N }
    pub fn client(&self) -> &Client;
    pub fn try_clone(&self) -> Result<Self>;    // deep copy of all device arrays
    pub fn physical_points(&self, rule: &QuadRule<F, TD>) -> Result<BlockFields<F, VecShape<GD>>>;
    pub fn jacobians(&self, rule: &QuadRule<F, TD>) -> Result<BlockFields<F, JacShape<TD, GD>>>;
    /// det J, or sqrt(det(J^T J)) when TD < GD.
    pub fn detj(&self, rule: &QuadRule<F, TD>) -> Result<BlockFields<F, ScalarShape>>;
    /// K = (J^T J)^-1 J^T; equals J^-1 in codimension 0. Needed for surface gradients in BEM.
    pub fn pseudo_inverse_jacobians(&self, rule: &QuadRule<F, TD>) -> Result<BlockFields<F, PinvShape<TD, GD>>>;
    /// Sum over owned cells on all ranks, finished in f64 on the host.
    pub fn measure(&self, degree: u32) -> Result<f64>;
    /// One node copied to the host. Tests and debugging only: one device read and one sync per call.
    pub fn read_node(&self, i: usize) -> Result<GD::Array<F>>;
    /// Physical and elementary tags and the name table (empty unless read from a file).
    pub fn tags(&self) -> &TagRegistry;
    // #[doc(hidden)] pub fn footprint_bytes(&self) -> usize;  test accessor: bytes of the mesh's buffers (ADR-0035)
    pub fn create_entities(&mut self, dim: usize) -> Result<()>;
    pub fn create_connectivity(&mut self, from: usize, to: usize) -> Result<()>;
    /// Tagged cells as a mesh of the same dimensions (ADR-0039).
    pub fn cell_submesh(&self, cells: &MeshTags) -> Result<(Self, EntityMap)>;
    /// Reference points of physical points per cell and point, by Newton iteration (ADR-0039).
    pub fn pull_back(&self, x: &BlockFields<F, VecShape<GD>>, opts: &PullBackOptions) -> Result<PullBack<F, TD>>;
}

impl<F, TD, GD, C> Mesh<F, TD, GD, C>
where F: Real, TD: TopoDim + Codim0<GD>, GD: Dim, C: Comm,
{
    pub fn inverse_jacobians(&self, rule: &QuadRule<F, TD>) -> Result<BlockFields<F, PinvShape<TD, GD>>>;
    /// Outward unit normals of every local facet of every cell, at facet quadrature points.
    pub fn facet_normals(&self, rule: &FacetQuadRule<F, TD>) -> Result<BlockFields<F, VecShape<GD>>>;
}

impl<F, TD, GD, C> Mesh<F, TD, GD, C>
where F: Real, TD: TopoDim + Codim1<GD>, GD: Dim, C: Comm,
{
    /// Unit normals; sign from the stored manifold orientation.
    pub fn normals(&self, rule: &QuadRule<F, TD>) -> Result<BlockFields<F, VecShape<GD>>>;
    /// Consistent orientation of a manifold mesh (see "Manifold orientation").
    pub fn orient(&mut self, rule: OrientationRule) -> Result<()>;
}

impl<F, TD, GD, C> Mesh<F, TD, GD, C>
where F: Real, GD: Dim, C: Comm,
      TD: TopoDim + EmbeddedIn<GD>, TD::Lower: TopoDim + EmbeddedIn<GD>,
{
    /// All boundary facets as a mesh one dimension lower; facet entities must exist
    /// (EntitiesNotCreated). Codimension-1 children are oriented outward through their flags;
    /// codimension-2 children have flags 0 (ADR-0039).
    pub fn boundary(&self) -> Result<(Mesh<F, TD::Lower, GD, C>, EntityMap)>;
    /// Tagged boundary facets only; interior facets are rejected (GridError::InteriorFacet).
    pub fn facet_submesh(&self, facets: &MeshTags) -> Result<(Mesh<F, TD::Lower, GD, C>, EntityMap)>;
}

impl<F: Real, C: Comm> Mesh<F, D3, D3, C> {
    /// Tagged edges, interior or boundary, as a curve mesh; needs create_entities(1) and
    /// create_connectivity(1, 3) (ADR-0039).
    pub fn edge_submesh(&self, edges: &MeshTags) -> Result<(CurveMesh<F, C>, EntityMap)>;
}
```

**Listing B4b — quadrature rules and fields (tetraloma-geometry)**

```rust
/// One point set per cell type of a dimension, so one rule serves mixed-cell meshes.
pub struct QuadRule<F: Real, TD: TopoDim> { sets: Vec<PointSet<F, TD>> }
impl<F: Real, TD: TopoDim> QuadRule<F, TD> {
    /// Gauss rules exact for polynomials of `degree`, for the given cell types.
    pub fn gauss(client: &Client, cells: &[TD::Cell], degree: u32) -> Result<Self>;
    /// Gauss rules for every cell type present in `grid`.
    pub fn for_grid<G: DeviceGrid<F = F, TD = TD>>(grid: &G, degree: u32) -> Result<Self>;
    pub fn get(&self, cell: TD::Cell) -> Result<&PointSet<F, TD>>;   // CellNotInRule if absent
}

/// Points and weights on one reference cell (host, f64), with device tabulations of coordinate
/// elements: computed in f64, narrowed to F, uploaded on first use and cached per element
/// (ADR-0012). The tabulate calls return share()s of the cached buffers.
pub struct PointSet<F: Real, TD: TopoDim> { /* cell, points, weights, client, tabulation cache */ }
impl<F: Real, TD: TopoDim> PointSet<F, TD> {
    pub fn cell(&self) -> TD::Cell;
    pub fn len(&self) -> usize;
    pub fn points(&self) -> &[f64];                  // reference coordinates, [q][tdim]
    pub fn weights(&self) -> &[f64];
    pub fn tabulate(&self, e: &CoordinateElement<TD>) -> Result<DeviceBuffer<F>>;             // [q][k]
    pub fn tabulate_derivatives(&self, e: &CoordinateElement<TD>) -> Result<DeviceBuffer<F>>; // [q][k][d]
}

/// Points on every facet of a cell, in cell coordinates, facet-major (ADR-0012). A cell's facets
/// may differ in point count (prism, pyramid), so a facet field has sum over facets of n_f points per cell.
pub struct FacetPointSet<F: Real, TD: TopoDim> { /* points: PointSet<F, TD>, facet offsets, normals */ }
impl<F: Real, TD: TopoDim> FacetPointSet<F, TD> {
    pub fn points(&self) -> &PointSet<F, TD>;        // the facets' weights
    pub fn facet_offsets(&self) -> &[usize];         // facets + 1 entries
    pub fn reference_normal(&self, q: usize) -> &[f64];
}
pub struct FacetQuadRule<F: Real, TD: TopoDim> { sets: Vec<FacetPointSet<F, TD>> }
impl<F: Real, TD: TopoDim> FacetQuadRule<F, TD> {
    pub fn gauss(client: &Client, cells: &[TD::Cell], degree: u32) -> Result<Self>;
    pub fn for_grid<G: DeviceGrid<F = F, TD = TD>>(grid: &G, degree: u32) -> Result<Self>;
    pub fn get(&self, cell: TD::Cell) -> Result<&FacetPointSet<F, TD>>;
}

pub trait FieldShape { const LEN: usize; type Host<T: Copy + Default>: Copy + Default; }
pub struct ScalarShape;
pub struct VecShape<GD>(PhantomData<GD>);
pub struct JacShape<TD, GD>(PhantomData<(TD, GD)>);    // GD x TD, column-major
pub struct PinvShape<TD, GD>(PhantomData<(TD, GD)>);   // TD x GD, column-major
impl FieldShape for ScalarShape { const LEN: usize = 1; type Host<T: Copy + Default> = T; }
impl<GD: Dim> FieldShape for VecShape<GD> { const LEN: usize = GD::N; type Host<T: Copy + Default> = GD::Array<T>; }
impl<TD: EmbeddedIn<GD>, GD: Dim> FieldShape for JacShape<TD, GD> {
    const LEN: usize = TD::N * GD::N;
    type Host<T: Copy + Default> = <TD as EmbeddedIn<GD>>::Jacobian<T>;
}
impl<TD: EmbeddedIn<GD>, GD: Dim> FieldShape for PinvShape<TD, GD> {
    const LEN: usize = TD::N * GD::N;
    type Host<T: Copy + Default> = <TD as EmbeddedIn<GD>>::PseudoInverse<T>;
}

/// Values at quadrature points of one cell block, in tiles of `tile` cells (1, 2, 4, 8 or 16;
/// VectorPolicy::quad_tile(size_of::<F>()), 16 by default). Component k at point q of cell c is stored at
///     ((c / tile) * num_points * LEN + q * LEN + k) * tile + c % tile,
/// so the lanes of a kernel over consecutive cells read and write contiguous memory. tile = 1 is
/// the plain [cell][point][component] layout. Stored in chunks of whole tiles so that no chunk
/// exceeds the device's largest allocation (device_properties(client).memory.max_page_size,
/// which honours testing::with_properties; ADR-0012); the cell count is padded to whole tiles.
pub struct QuadField<F: Real, S: FieldShape> { chunks: Vec<QuadChunk<F>>, num_cells: usize, num_points: usize, tile: usize, _s: PhantomData<S> }
pub struct QuadChunk<F: Real> { pub first_cell: usize, pub num_cells: usize, pub data: DeviceBuffer<F> }
impl<F: Real, S: FieldShape> QuadField<F, S> {
    pub fn uninit(client: &Client, num_cells: usize, num_points: usize, tile: usize) -> Result<Self>;
    pub fn tile(&self) -> usize;
    pub fn num_cells(&self) -> usize;
    pub fn num_points(&self) -> usize;
    pub fn chunks(&self) -> &[QuadChunk<F>];
    /// Host copy in plain [cell][point] order, whatever the tile width.
    pub fn to_host_cell_major(&self) -> Result<Vec<S::Host<F>>>;
}
/// One QuadField per cell block, indexed like cell_blocks().
pub struct BlockFields<F: Real, S: FieldShape> { pub blocks: Vec<QuadField<F, S>> }

/// Pull-back options (ADR-0039). tolerance None: 1e-13 in f64, 1e-5 in f32.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PullBackOptions { pub tolerance: Option<f64>, pub max_iterations: u32 } // Default: None, 16
pub struct PullBack<F: Real, TD: TopoDim> {
    pub reference: BlockFields<F, VecShape<TD>>,   // ξ per cell and point
    pub last_step: BlockFields<F, ScalarShape>,    // |Δξ|∞ of the last iteration; > tolerance: not converged
}
pub fn pull_back_block<F, TD, GD, G>(g: &G, b: usize, x: &QuadField<F, VecShape<GD>>, opts: &PullBackOptions)
    -> Result<(QuadField<F, VecShape<TD>>, QuadField<F, ScalarShape>)>
where F: Real, TD: TopoDim + EmbeddedIn<GD>, GD: Dim, G: DeviceGrid<F = F, TD = TD, GD = GD>;

/// The cached E-vector of one geometry block (ADR-0012): chunks of whole tiles, [k][g][cell] with
/// cells fastest, the cell count padded to VECTOR_PAD with copies of the block's last cell. An empty
/// block has none. Built on first use by DeviceGrid::evector.
pub struct EVector<F: Real> { /* chunks */ }
impl<F: Real> EVector<F> {
    pub fn num_cells(&self) -> usize;
    pub fn chunks(&self) -> &[QuadChunk<F>];
}
```

### Kernels receive dimensions from types

The launcher is the only place where type-level dimensions become comptime kernel constants. A mismatch between the host result type (e.g. `JacShape<D2, D3>`) and the kernel layout is therefore impossible by construction. The backend never appears in a type: the launch takes the runtime-erased `&Client`.

**Listing B5 — typed launcher and kernel (tetraloma-geometry, CubeCL path, ADR-0098)**

```rust
/// Comptime parameters need Clone + Debug + PartialEq + Eq + Hash + Send + Sync + 'static.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct GeomLayout {
    pub tdim: usize, pub gdim: usize, pub nodes_per_cell: usize, pub num_points: usize,
    pub tile: usize,                                   // cells per QuadField tile: 1, 2, 4, 8 or 16
}

impl GeomLayout {
    pub fn new<TD: TopoDim + EmbeddedIn<GD>, GD: Dim>(e: &CoordinateElement<TD>, points: usize, tile: usize) -> Self {
        let cell: CellType = e.cell.into();
        GeomLayout { tdim: TD::N, gdim: GD::N,
                     nodes_per_cell: tetraloma_refcell::num_lagrange_nodes(cell, e.degree),
                     num_points: points, tile }
    }
}

/// J at quadrature points. The lanes are N consecutive cells of one tile (N divides the tile).
///   xe    E-vector chunk [k][g][cell], cells fastest; row (k, g) starts at (k*G + g) * x_stride.
///   dphi  reference derivatives [q][k][d]; one scalar per (q, k, d), broadcast to every lane.
///   out   tiled QuadField chunk; entry (g, d) of J is component d*G + g (column-major).
/// Offsets and strides count vectors. Each unit handles items_per_unit consecutive cell
/// vectors: 1 on GPUs, a contiguous block on CPUs (LaunchPlan).
#[cube(launch_unchecked)]
fn jacobian_kernel<F: Float, N: Size>(
    xe: &[Vector<F, N>], dphi: &[F], out: &mut [Vector<F, N>],
    x_offset: u32, x_stride: u32, out_first_tile: u32,
    num_vectors: u32, items_per_unit: u32,
    #[comptime] l: GeomLayout,
) {
    let vpt = l.tile / N::value();                              // vectors per tile, comptime
    let first = ABSOLUTE_POS * items_per_unit as usize;
    for i in 0..items_per_unit as usize {
        let v = first + i;
        if v < num_vectors as usize {
            let tile = out_first_tile as usize + v / vpt;
            let lane = v % vpt;
            for q in 0..l.num_points {
                #[unroll]
                for d in 0..l.tdim {
                    #[unroll]
                    for g in 0..l.gdim {
                        let mut acc = Vector::<F, N>::broadcast(F::new(0.0));
                        #[unroll]
                        for k in 0..l.nodes_per_cell {
                            let x = xe[(k * l.gdim + g) * x_stride as usize + x_offset as usize + v];
                            let w = Vector::<F, N>::broadcast(dphi[(q * l.nodes_per_cell + k) * l.tdim + d]);
                            acc += x * w;                       // same order in every lane as for N = 1
                        }
                        let c = d * l.gdim + g;
                        out[((tile * l.num_points + q) * l.tdim * l.gdim + c) * vpt + lane] = acc;
                    }
                }
            }
        }
    }
}

/// A tile-aligned cell range that lies in one E-vector chunk and one field chunk.
struct ChunkPair<'a, F: Real> {
    x: &'a DeviceBuffer<F>, x_first_cell: usize, x_stride_cells: usize,
    out: &'a DeviceBuffer<F>, out_first_cell: usize, padded_cells: usize,
}

pub fn jacobians_block<F, TD, GD, G>(g: &G, b: usize, pts: &PointSet<F, TD>)
    -> Result<QuadField<F, JacShape<TD, GD>>>
where F: Real, TD: TopoDim + EmbeddedIn<GD>, GD: Dim, G: DeviceGrid<F = F, TD = TD, GD = GD>,
{
    g.client().check_buffer(pts.weights_device())?; // check compatibility first (ADR-0098)
    let raw = g.client().as_cubecl().ok_or(DeviceError::UnsupportedBackend("CubeCL"))?;
    let gb = g.geometry_block(b);
    let tile = VectorPolicy::for_client(g.client()).quad_tile(size_of::<F>());
    let layout = GeomLayout::new::<TD, GD>(&gb.element, pts.len(), tile);
    let num_cells = g.cell_blocks()[b].index_map.num_local();          // owned + ghost
    let xe = g.evector(b)?;                                             // cached; tile-aligned chunks
    let out = QuadField::<F, JacShape<TD, GD>>::uninit(g.client(), num_cells, pts.len(), tile)?;
    let dphi = pts.tabulate_derivatives(&gb.element)?;                  // host f64 tabulation, narrowed
    // Tile-aligned cell ranges that each lie in one E-vector chunk and one field chunk.
    for r in chunk_pairs(&xe, &out) {
        let plan = LaunchPlan::elementwise(g.client(), KernelKind::GeomFactors, r.padded_cells,
                                           size_of::<F>(), /* max_vector */ tile, /* live */ 4)?;
        let n = plan.vector_size;
        // SAFETY: each range lies inside both padded chunks, and n divides the tile.
        unsafe {
            jacobian_kernel::launch_unchecked::<F>(
                raw, plan.cube_count, plan.cube_dim, n,
                r.x.as_cubecl()?.vector_arg(n), dphi.as_cubecl()?.arg(),
                r.out.as_cubecl()?.vector_arg(n),
                (r.x_first_cell / n) as u32, (r.x_stride_cells / n) as u32,
                (r.out_first_cell / tile) as u32,
                plan.num_vectors, plan.items_per_unit, layout,
            );
        }
    }
    Ok(out)
}
```

`LaunchPlan` computes the cube count itself: it fills x up to the device's maximum, then y, then z, so no launch exceeds the 65 535-per-dimension limit of WebGPU-class devices (ADR-0010). On CPUs it gives each thread contiguous blocks of cell vectors. With vector size 1 the same source is the scalar kernel, so the policy can switch sizes without a second implementation. Chunking keeps every buffer within the device's maximum allocation (see "Device limits").

### Runtime erasure for I/O

**Listing B6 — the erased layer (tetraloma)**

```rust
pub enum AnyMesh<F: Real, C: Comm = Serial> {
    Curve1(Mesh<F, D1, D1, C>), Curve2(Mesh<F, D1, D2, C>), Curve3(Mesh<F, D1, D3, C>),
    Planar(Mesh<F, D2, D2, C>), Surface(Mesh<F, D2, D3, C>), Volume(Mesh<F, D3, D3, C>),
}

/// Borrowed view, so writers never need to move or clone a mesh.
pub enum AnyMeshRef<'a, F: Real, C: Comm = Serial> {
    Curve1(&'a Mesh<F, D1, D1, C>), Curve2(&'a Mesh<F, D1, D2, C>), Curve3(&'a Mesh<F, D1, D3, C>),
    Planar(&'a Mesh<F, D2, D2, C>), Surface(&'a Mesh<F, D2, D3, C>), Volume(&'a Mesh<F, D3, D3, C>),
}

impl<F: Real, C: Comm> AnyMesh<F, C> {
    pub fn as_ref(&self) -> AnyMeshRef<'_, F, C>;
    pub fn tdim(&self) -> usize;
    pub fn gdim(&self) -> usize;
}

/// Runs `$body` once per variant with `$m: &Mesh<F, TD, GD, C>` of that variant's types.
#[macro_export]
macro_rules! with_mesh {
    ($any:expr, $m:ident => $body:expr) => {
        match $any {
            $crate::AnyMeshRef::Curve1($m) => $body, $crate::AnyMeshRef::Curve2($m) => $body,
            $crate::AnyMeshRef::Curve3($m) => $body, $crate::AnyMeshRef::Planar($m) => $body,
            $crate::AnyMeshRef::Surface($m) => $body, $crate::AnyMeshRef::Volume($m) => $body,
        }
    };
}

// TryFrom<AnyMesh<F, C>> for each of the six Mesh types, generated by one macro:
impl<F: Real, C: Comm> TryFrom<AnyMesh<F, C>> for SurfaceMesh<F, C> {
    type Error = GridError;
    fn try_from(m: AnyMesh<F, C>) -> Result<Self> {
        match m {
            AnyMesh::Surface(s) => Ok(s),
            other => Err(GridError::DimensionMismatch { expected: (2, 3), found: (other.tdim(), other.gdim()) }),
        }
    }
}
```

`Result<T>` is the crate alias `Result<T, E = GridError>`. Call sites pass `any.as_ref()` to `with_mesh!`.

### Trait vocabulary for downstream crates

**Listing B7 — what FEM and BEM crates program against (tetraloma-geometry, re-exported by tetraloma; ADR-0012)**

```rust
/// Implemented by Mesh and by submeshes; later by extruded or structured grids.
pub trait DeviceGrid {
    type F: Real;
    type TD: TopoDim + EmbeddedIn<Self::GD>;
    type GD: Dim;

    fn client(&self) -> &Client;                       // runtime-erased: no runtime type parameter
    fn comm(&self) -> &dyn CommDyn;                    // Listing S2c
    fn cell_blocks(&self) -> &[CellBlock<Self::TD>];
    fn geometry_block(&self, b: usize) -> &GeometryBlock<Self::TD>;
    fn nodes(&self) -> &DeviceBuffer<Self::F>;         // L-vector [node][gdim], relative to origin()
    /// Centre of the global bounding box; physical_points adds it back (ADR-0012).
    fn origin(&self) -> <Self::GD as Dim>::Array<f64>;
    /// E-vector of geometry block b, built on first use and cached (ADR-0012).
    fn evector(&self, b: usize) -> Result<&EVector<Self::F>>;
    fn node_index_map(&self) -> &IndexMap;
    fn vertex_index_map(&self) -> &IndexMap;
    fn vertex_origin_ids(&self) -> &DeviceBuffer<u32>; // interleaved (hi ^ 0x8000_0000, lo) per local vertex
    /// Err(GridError::EntitiesNotCreated(dim)) until create_entities(dim) has run, and always
    /// for dim = tdim: cells are in cell_blocks() (ADR-0012).
    fn entity_blocks(&self, dim: usize) -> Result<&[EntityBlock]>;
    /// Err(GridError::ConnectivityNotCreated(key)) until create_connectivity has run;
    /// Err(GridError::UnsupportedConnectivity(key)) for pairs other than (tdim, d) and (d, tdim).
    fn connectivity(&self, key: ConnKey) -> Result<&Connectivity>;
    /// Per-cell orientation bits (A.6); None for interval cells, which have none.
    fn permutation_info(&self, b: usize) -> Option<&DeviceBuffer<u32>>;
}
```

This mirrors the mesh traits of ndmesh but returns device views instead of per-entity host iterators. Function spaces (section 28), assemblers and BEM operators are generic over `G: DeviceGrid` (ADR-0071), so they work unchanged on submeshes and future grid kinds. Accessors create no topology: entities and connectivity are built only by the `&mut self` methods `create_entities` and `create_connectivity`. Derived geometry data (E-vectors) is built on first use and cached (ADR-0012).

`DeviceGrid` lives in tetraloma-geometry, because `QuadRule::for_grid` and the block functions of Listing B5 (tetraloma-geometry) are generic over it; tetraloma re-exports it. `create_entities(d)` accepts 0 ≤ d < tdim, and dimension 0 gives one `Point` block of the vertices. `create_connectivity` supports (tdim, d), which is downward and filled by entity creation, and (d, tdim), which is upward, for 0 ≤ d < tdim; d → 0 is `EntityBlock::vertices` and tdim → 0 is `CellBlock::vertices` (ADR-0012).

## 5. API walkthrough

The file decides the dimensions at run time, the program fixes them once, and the compiler checks everything after that.

### Reading a file and fixing the dimensions once

**Listing B8 (ADR-0098)**

Keep all MPI calls and communicator destruction on the initializing rank thread.
If MPI supplies only `Single`, limit native CPU execution to one worker.
This example uses the linked CubeCL runtimes during the M24–M25 transition.
A native application can select `Device::cpu_with_threads(1)` for the Single fallback.

```rust
use cubecl::{Device as CubeDevice, device::{MetalDevice, WgpuDeviceKind}};
use tetraloma::prelude::*;

let (universe, _provided) = mpi::initialize_with_threading(mpi::Threading::Funneled)
    .expect("MPI already initialised");
let comm = Mpi::world(&universe);
let gpu = local_gpu_index(&comm); // node-local rank (ADR-0026, ADR-0060)
let raw = CubeDevice::cuda(gpu)
    .or_else(|_| CubeDevice::rocm(gpu))
    .or_else(|_| CubeDevice::vulkan(WgpuDeviceKind::DefaultDevice))
    .or_else(|_| CubeDevice::metal(MetalDevice::DefaultDevice)) // ADR-0105
    .or_else(|_| CubeDevice::cpu())?;
let client = Device::from_cubecl(raw).client()?;

// The file decides D_TOP and D_GEO at run time ...
let any: AnyMesh<f64, Mpi> = gmsh::read(&client, comm.clone(), "head.msh",
    GmshOptions::default().partitioner(PtScotch::default()).ghosts(GhostMode::SharedFacet))?;

// ... the program fixes them once.
let mut head: VolumeMesh<f64, Mpi> = any.try_into()?;
let owned: usize = head.cell_blocks().iter().map(|b| b.index_map.num_owned()).sum();
println!("{owned} owned cells on rank {}, running on {}", comm.rank(), client.name());
```

On a device without f64 support (Metal, some Vulkan adapters), reading into an f64 mesh returns `GridError::UnsupportedPrecision`; use `AnyMesh<f32, _>` there.

`gmsh::read` is generic over `C: Comm`. `GmshOptions` has `gdim`, `partitioner`, `ghosts` (default `GhostMode::None`) and `ordering` (default `CellOrdering::Input`); without a partitioner, a read on more than one rank uses the default choice of "Partitioning" (ADR-0022, ADR-0035).

### Volume mesh to BEM surface mesh

**Listing B9**

```rust
let scalp_tag = head.tags().named(Codim::Bnd, "scalp")?;             // boundary facets only
let (scalp, emap): (SurfaceMesh<f64, Mpi>, EntityMap) = head.facet_submesh(&scalp_tag)?;
// Each facet has one parent cell; normals inherit outward orientation from it.

let rule = QuadRule::for_grid(&scalp, 6)?;      // one point set per cell type present
let n = scalp.normals(&rule)?;                   // compiles: D2 is Codim1 in D3
let j = scalp.jacobians(&rule)?;                 // per point a [[f64; 3]; 2]: two columns of three
let k = scalp.pseudo_inverse_jacobians(&rule)?;  // per point a [[f64; 2]; 3], for surface gradients
let area = scalp.measure(6)?;                    // pseudo-determinant path, chosen at comptime
```

### Errors the compiler catches

**Listing B10 — verified with trybuild compile-fail tests**

```rust
let n = head.normals(&rule3);
// error[E0599]: the method `normals` exists for struct `Mesh<f64, D3, D3, Mpi>`,
//               but its trait bounds were not satisfied (`D3: Codim1<D3>`)

let block = CellBlock::<D2>::new(Cell3::Tetrahedron, /* ... */);
// error[E0308]: mismatched types: expected `Cell2`, found `Cell3`

let points = curve_in_2d.boundary();
// error[E0599]: the method `boundary` exists for struct `Mesh<f64, D1, D2>`,
//               but its trait bounds were not satisfied (`D0: TopoDim`)
```

The comments show the error codes and the unsatisfied bound, not rustc's exact text. The trybuild `.stderr` files are generated with `TRYBUILD=overwrite`, reviewed, and committed. Note that `volume.boundary().boundary()` compiles: the boundary of a surface is a curve. Only the boundary of a curve is rejected.

### Generic algorithms over any grid

**Listing B11**

```rust
/// Works for volume meshes, surface meshes, submeshes and future grid kinds.
pub fn total_measure<G: DeviceGrid>(g: &G, degree: u32) -> Result<f64> {
    let rule = QuadRule::for_grid(g, degree)?;
    let mut local = 0.0_f64;
    for (b, block) in g.cell_blocks().iter().enumerate() {
        // owned cells only: device reduction per block, finished in f64 on the host
        local += measure_block(g, b, rule.get(block.cell)?)?;
    }
    Ok(g.comm().sum(local))                       // CommExt, Listing S2c
}

/// Codimension-specific algorithms state their requirement in the bound.
pub fn solid_angle_check<G>(g: &G) -> Result<f64>
where G: DeviceGrid, G::TD: Codim1<G::GD> { /* integral of x.n / |x|^3 over the surface */ }
```

### Mixed cells stay runtime

**Listing B12**

```rust
// Exhaustive match over Cell3 lists only 3D cells; no unreachable arms for triangles.
let work: f64 = head.cell_blocks().iter().enumerate().map(|(b, block)| {
    let p = head.geometry_block(b).element.degree as f64;
    let w = match block.cell {
        Cell3::Tetrahedron => 1.0, Cell3::Pyramid => 1.3,
        Cell3::Prism => 1.6, Cell3::Hexahedron => 2.2,
    };
    w * p.powi(3) * block.index_map.num_owned() as f64   // cost model, e.g. partitioner weights
}).sum();

head.create_entities(2)?;                 // triangle and quadrilateral face blocks as needed
let faces = head.entity_blocks(2)?;       // one Triangle block and one Quadrilateral block
```

### Halo exchange and output

**Listing B13**

```rust
let nodes = scalp.node_index_map();
let mut u = DeviceBuffer::<f64>::zeros(scalp.client(), 3 * nodes.num_local())?;
let sc = nodes.scatterer(scalp.client(), 3)?;    // block size 3: a vector per node
sc.forward(&mut u)?;                             // owner -> ghosts (insert)
sc.reverse(&mut u, ReverseOp::Add)?;             // ghosts -> owner, deterministic, no atomics

VtkWriter::vtu("out/scalp").lagrange(true).write(&scalp)?;          // generic over TD, GD
VtkWriter::vtu("out/scalp2").write_any(AnyMeshRef::Surface(&scalp))?; // erased path, no clone
```

`VtkWriter` (tetraloma) writes Lagrange cells by default (`.lagrange(false)` writes linear cells), appended raw data unless `.base64(true)`, and zlib with `.zlib(true)`; `.point_data(name, &buffer, components)` and `.cell_data(…)` attach device buffers of f32, f64, i32 or u32, indexed by geometry node and by flat cell index in block order. On more than one rank, `vtu` gathers the owned cells to rank 0, and `pvtu` and `vtkhdf` (feature `hdf5`) write one piece per rank with a `vtkGhostType` cell array; `.origin_ids(true)` adds the cell array `OriginId`. Writes are collective (ADR-0024, ADR-0035).

## 6. Reference cells and conventions

tetraloma uses the DefElement conventions (Conventions 1–2 and Definitions 8–9 of Scroggs et al., [arXiv:2506.20188](https://arxiv.org/html/2506.20188), published 2026). ndelement main at f8cbffe implements them. tetraloma-refcell holds its own copy of every table and depends only on tetraloma-dims, so the tables are usable on the host, inside `comptime!` blocks and in tests. Agreement with ndelement is checked by the separate tetraloma-conformance crate (A.10).

| Cell | D_TOP | V | E | F | Facets | Lagrange nodes N(p) | Gmsh P1/P2 | VTK linear/Lagrange |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Interval | 1 | 2 | 1 | – | point | p+1 | 1 / 8 | 3 / 68 |
| Triangle | 2 | 3 | 3 | 1 | interval | (p+1)(p+2)/2 | 2 / 9 | 5 / 69 |
| Quadrilateral | 2 | 4 | 4 | 1 | interval | (p+1)^2 | 3 / 10 | 9 / 70 |
| Tetrahedron | 3 | 4 | 6 | 4 | triangle | (p+1)(p+2)(p+3)/6 | 4 / 11 | 10 / 71 |
| Hexahedron | 3 | 8 | 12 | 6 | quadrilateral | (p+1)^3 | 5 / 12 | 12 / 72 |
| Prism (wedge) | 3 | 6 | 9 | 5 | 2 triangles + 3 quadrilaterals | (p+1)^2(p+2)/2 | 6 / 13 | 13 / 73 |
| Pyramid | 3 | 5 | 8 | 5 | 1 quadrilateral + 4 triangles | (p+1)(p+2)(2p+3)/6 | 7 / 14 | 14 / – |

- **Vertex numbering (A.1).** Every cell uses the DefElement reference cell, shared with ndelement, Basix and Symfem. Quadrilaterals and hexahedra use tensor (lexicographic) order, e.g. (0,0), (1,0), (0,1), (1,1) for the quadrilateral. This differs from the counter-clockwise order of Gmsh and VTK but keeps the tensor structure that sum-factorisation kernels need. I/O applies the maps in A.9.
- **Sub-entity numbering (A.2, A.3).** Sub-entities of each dimension are numbered by their sorted vertex lists in lexicographic order (DefElement Convention 2). ndelement main and Symfem main use the same rule. For triangles and tetrahedra this reverses the Basix and DOLFINx order (conversion in A.11); for all other cells the two coincide. Every cell stores, per dimension, the local vertex lists of its sub-entities and their cell types, since prism and pyramid faces are mixed.
- **Origin ids.** Every vertex has an origin id, an i64 that does not depend on the partition. It is the Gmsh node tag of the corner node, the id passed to the mesh builder (or the construction index if none is given), or the parent's id for a submesh. Origin ids must be globally unique; readers check this and return `GridError::DuplicateOriginId`. They travel with the vertex through migration and ghosting. On the device they are stored as interleaved (hi ^ 0x8000_0000, lo) u32 pairs, so unsigned pair order equals i64 order and negative ids stay valid; a comptime fast path compares only the lo words when every id lies in [0, 2^32), that is, when every stored hi word is 0x8000_0000 (ADR-0012). Cells carry origin ids too (Gmsh element tags or builder indices); these are used for output ordering and tests. A submesh's cells take 8 · (parent cell id) + local facet index (facet children), the smallest 12 · (cell id) + local edge index over the cells containing the edge (edge children), or the parent's id (cell children); an i64 overflow gives `TooLarge` (ADR-0039). A future refinement must derive new ids independently of the partition, e.g. from the pair of origin ids of the parent edge.
- **Canonical entity orientation (A.6).** An edge or face is stored starting at its smallest origin id and continuing towards the smaller neighbour. This is the low-to-high rule of ndelement, Basix and DOLFINx, applied to origin ids. Every rank sharing an entity therefore agrees on its orientation, and the orientation does not change when the mesh is repartitioned. Storing entity vertex lists in this orientation is a deliberate difference from DOLFINx: device kernels can orient an entity without a lookup.
    - Edges and triangle faces are simply sorted by origin id.
    - For a quadrilateral face the four slots follow its tensor order (boundary cycle 0–1–3–2). Slot 0 holds the lowest vertex, slot 1 its lower neighbour, slot 2 its other neighbour and slot 3 the opposite vertex.
- **Permutation info (A.6).** For each cell, the relation between the cell-local and canonical orientation of every edge and face is packed into one u32 with ndelement's layout: one bit per edge first, then three bits per face. The value equals `ndelement::orientation::compute_orientation` applied to the cell's vertex origin ids. It is computed per cell, independently of entity creation, and is identical on every rank count.
- **Lagrange node layout (A.5).** Blocks are ordered vertices, edges, faces, interior. Inside an entity, nodes follow that entity's own vertex list.
    - Intervals, triangles, quadrilaterals, tetrahedra and hexahedra use exactly ndelement's layout, so the FEM/BEM layer can apply ndelement's DOF transformations without a second convention.
    - ndelement has no Lagrange element on prisms or pyramids. tetraloma defines those layouts in A.5, using the DefElement conventions and the same in-entity rule; Basix's equispaced lattices for these cells coincide with it.
    - The pyramid uses DefElement's Lagrange pyramid space (Definition 9), a rational space of dimension (p+1)(p+2)(2p+3)/6. A FEM layer that needs prism or pyramid elements must supply them itself.
- **Node families.** Equispaced points on every cell are required for Gmsh and VTK interoperability. Gauss–Lobatto–Legendre (GLL) points are offered on intervals, quadrilaterals and hexahedra (tensor GLL), on triangles and tetrahedra (Isaac's recursive GLL points, T. Isaac, SIAM J. Sci. Comput. 42(6), 2020, which restrict on every sub-entity to that sub-entity's GLL points), and on prisms (their product). Requesting GLL on a pyramid returns `GridError::UnsupportedNodeFamily`. `NodeFamily` is `#[non_exhaustive]` (ADR-0071). Conversion between families is an interpolation applied on the device; writers always convert to equispaced. Both writers call `tetraloma_geometry::equispaced_nodes`; a node shared by several cells takes its value from its first cell in flat order, so the result is deterministic (ADR-0024).
- **DOF transformations.** The base transformations of Scroggs, Dokken, Richardson and Wells (ACM TOMS 48(2), 2022, doi 10.1145/3524456) depend only on the sub-entity type. They are therefore identical in the DefElement and Basix numberings; only the block of the cell transformation that each one lands in moves. tetraloma-element computes them for its elements and classifies them (section 26) (ADR-0071).

## 7. Device model and backends

Large arrays use typed buffers. Native CPU storage lives in aligned host
memory. CubeCL storage uses a `Handle`. Host access is explicit on both paths.
Mesh creation checks precision and device limits (ADR-0098).

### Device containers

**Listing S1 — device containers (tetraloma-device) (ADR-0074, ADR-0092, ADR-0098, ADR-0107)**

The listing shows the public interface and omits private storage. `share()`
preserves allocation identity. `deep_clone()` creates an independent allocation.
A native buffer rejects `as_cubecl()` with `UnsupportedBackend`. Check input
compatibility separately before dispatch. Mixed native and CubeCL inputs
give `BackendMismatch`. For two distinct CubeCL servers, the buffer check
returns `DeviceError::Server(ServerError::ForeignHandle { .. })` (ADR-0098).

A native client and its clones keep dropped blocks of 1 MiB or more for reuse,
as CubeCL's pools do. A request takes the smallest kept block that is large
enough and at most 64 times its size. Blocks in use and blocks kept together
never exceed the largest amount that was in use at one time. A block counts in
full while it is in use, and the oldest kept blocks are freed first.
`Client::memory_cleanup` frees all kept blocks, and so does dropping the last
clone of the client and its last buffer (ADR-0107).

```rust
use cubecl::ir::DeviceProperties;
use cubecl::prelude::{BufferArg, Client as CubeClient, CubeElement};
use cubecl::server::Handle;

#[non_exhaustive]
#[derive(Clone, Debug)]
pub enum Device {
    Cpu,
    CpuWithThreads(usize),
    CubeCl(cubecl::Device),
}

impl Device {
    pub fn cpu() -> Self;
    pub fn cpu_with_threads(threads: usize) -> Self;
    pub fn from_cubecl(device: cubecl::Device) -> Self;
    pub fn client(&self) -> Result<Client>;
}
impl From<cubecl::Device> for Device { /* wraps a CubeCL device */ }

pub struct Client { /* shared backend identity, Clone + Debug */ }
impl Client {
    pub fn cpu() -> Result<Self>;
    pub fn cpu_with_threads(threads: usize) -> Result<Self>;
    pub fn from_cubecl(client: CubeClient) -> Self;
    pub fn as_cubecl(&self) -> Option<&CubeClient>;
    pub fn is_native_cpu(&self) -> bool;
    pub fn name(&self) -> &'static str;
    pub fn properties(&self) -> &DeviceProperties;
    pub fn sync(&self) -> Result<()>;
}

pub const VECTOR_PAD: usize = 16;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct AllocationId(u64);

pub struct DeviceBuffer<T: CubeElement> { /* private */ }
impl<T: CubeElement> DeviceBuffer<T> {
    /// Upload the logical elements and zero the padding.
    pub fn from_host(client: &Client, data: &[T]) -> Result<Self>;
    /// The contents are unspecified. Fully write outputs before reading.
    /// The padding is zero on the native CPU and unspecified on CubeCL (ADR-0107).
    pub fn uninit(client: &Client, len: usize) -> Result<Self>;
    pub fn zeros(client: &Client, len: usize) -> Result<Self>;
    pub fn share(&self) -> Self;
    pub fn deep_clone(&self) -> Result<Self>;
    pub fn len(&self) -> usize;
    pub fn padded_len(&self) -> usize;
    pub fn client(&self) -> &Client;
    pub fn allocation_id(&self) -> AllocationId;
    pub fn as_cubecl(&self) -> Result<CubeclBufferView<'_, T>>;
    pub fn to_host(&self) -> Result<Vec<T>>;
    pub async fn to_host_async(&self) -> Result<Vec<T>>;
    /// A length different from self.len() gives LengthMismatch (ADR-0026).
    pub fn write_host(&mut self, data: &[T]) -> Result<()>;
}

pub struct CubeclBufferView<'a, T: CubeElement>(&'a DeviceBuffer<T>);
impl<T: CubeElement> CubeclBufferView<'_, T> {
    pub fn len(&self) -> usize;
    pub fn padded_len(&self) -> usize;
    pub fn handle(&self) -> &Handle;
    /// Safety: the kernel must stay inside the padded allocation.
    /// CubeCL 0.11 bounds slices by handle size. Pass logical lengths explicitly.
    pub unsafe fn arg(&self) -> BufferArg;
    /// Safety: the same bounds apply. n must be a power of two dividing VECTOR_PAD.
    /// Count the padded length in vectors and pass num_vectors as in Listing B5.
    pub unsafe fn vector_arg(&self, n: usize) -> BufferArg;
}

/// An empty buffer still gets one block, so no handle has zero size (wgpu rejects zero-size
/// bindings); len() stays 0.
pub fn pad_len(len: usize) -> Result<usize> {
    len.max(1).checked_next_multiple_of(VECTOR_PAD).ok_or(DeviceError::TooLarge)
}

/// Bytes for `len` elements, or an error if the device cannot hold them in one allocation.
fn check_allocation<T: CubeElement>(client: &Client, len: usize) -> Result<usize> {
    let bytes = len.checked_mul(core::mem::size_of::<T>()).ok_or(DeviceError::TooLarge)?;
    let max = client.properties().memory.max_page_size;
    if bytes as u64 > max { return Err(DeviceError::AllocationTooLarge { bytes, max }); }
    Ok(bytes)
}

/// Fixed number of entries per row (cell -> vertices, etc.).
pub struct DeviceStrided<T: CubeElement> { pub data: DeviceBuffer<T>, pub stride: u32 }

/// Variable-length rows (facet -> cells, vertex -> cells).
pub struct DeviceCsr { pub offsets: DeviceBuffer<u32>, pub indices: DeviceBuffer<u32> }

/// Called whenever a mesh is created on a client, so precision errors surface early.
pub fn check_precision<F: Real>(client: &Client) -> Result<()> {
    if client.properties().supports_type(F::cube_type()) { return Ok(()); }
    Err(DeviceError::UnsupportedPrecision { scalar: F::type_name(), device: client.name() })
}
```

tetraloma-device defines `DeviceError` (`#[non_exhaustive]`, `Debug`, `Clone`, `Display`, `std::error::Error`, `From<ServerError>`) and its alias `Result<T, E = DeviceError>`, with the five M18 variants (`TooLarge`, `AllocationTooLarge { bytes: usize, max: u64 }`, `UnsupportedPrecision { scalar: &'static str, device: &'static str }`, `LengthMismatch { expected: usize, found: usize }`, `Server(ServerError)`; ADR-0074) plus M24's `BackendMismatch` and `UnsupportedBackend(&'static str)` (ADR-0092) and M27's `ConflictingAccess` and `Bridge(String)` (ADR-0109, ADR-0110). From M24 (ADR-0092), `tetraloma-device` owns `Client` (an `Arc`-backed enum wrapping `NativeCpu` and `CubeCl(cubecl::prelude::Client)` with no `Runtime` type parameter, `Client::cpu()`, `Client::cpu_with_threads(usize)`, `Client::from_cubecl(...)`, `client.as_cubecl()`, `client.is_native_cpu()` and an immutable backend identity), `Device` (re-exported by `tetraloma`), `AllocationId` (`DeviceBuffer::allocation_id()`), and checked fallible CubeCL buffer interop (`DeviceBuffer::as_cubecl() -> Result<CubeclBufferView<'_, T>>` exposing `handle()`, `arg()` and `vector_arg(n)`, returning `UnsupportedBackend` on native CPU buffers). Native CPU `DeviceBuffer<T>` holds an `Arc`-owned, 64-byte-aligned, zero-initialized padded allocation (`VECTOR_PAD = 16`) with deterministic `AllocationId`-ordered `RwLock` borrowing so `share()` aliasing and padded slice reads are sound; mixing native CPU and CubeCL buffers returns `BackendMismatch` before dispatch (and before any MPI collective) (ADR-0092). `GridError`, the alias `Result<T, E = GridError>` and `ConnKey` live in tetraloma-topology, the lowest mesh crate above the foundation crates; tetraloma re-exports all three, and the re-export of `GridError` (and its `Result` alias) from tetraloma-parallel ends (ADR-0009, ADR-0074). tetraloma also re-exports `CommError`, `DeviceError`, `ParallelError`, `PartitionError` and `GraphError` at its root, not in its prelude, so that code which implements `Partitioner` or `CommDyn`, or matches an error of a foundation item, needs no foundation crate (ADR-0075, ADR-0086). `GridError` is `#[non_exhaustive]`, implements `Display`, `std::error::Error`, `From<ServerError>`, `From<CommError>`, `From<DeviceError>` and `From<ParallelError>` — each mapping every error to the exact `GridError` variant produced before — and keeps every variant (ADR-0074). Its M2 variants are `TooLarge`, `AllocationTooLarge { bytes: usize, max: u64 }`, `UnsupportedPrecision { scalar: &'static str, device: &'static str }`, `LengthMismatch { expected: usize, found: usize }` and `Server(ServerError)`; later milestones add their variants when they first use them. M3 adds `UnsupportedNodeFamily { cell, family }`, `UnsupportedDegree { cell, degree: u32 }`, `WrongCellDim { found, expected_tdim: usize }`, `DimensionMismatch { expected: (usize, usize), found: (usize, usize) }`, `EntitiesNotCreated(usize)`, `ConnectivityNotCreated(ConnKey)`, `UnsupportedConnectivity(ConnKey)`, `DuplicateOriginId(i64)`, `IndexOutOfRange { index: usize, len: usize }`, `NodeRoleMismatch(usize)`, `DuplicateCellBlock(&'static str)`, `CellNotInRule(&'static str)` and `NotYetImplemented(&'static str)`. M4 adds `UnmatchedTagElement { dim: usize, tag: i64 }`, `Io(String)`, `Parse { format: &'static str, offset: u64, message: String }`, `UnsupportedElementType { format: &'static str, type_id: i32 }` and `UnknownTag { name: String, dim: usize }` (ADR-0022). M6 adds `MessageTooLarge { count: usize }` and `RemoteFailure { rank: usize }`; collective operations agree on errors, and ranks without a local error return `RemoteFailure` with the lowest failing rank (ADR-0026). M7 adds `PartitionerFailed { name: &'static str, code: i32 }` (codes −4, −5 and −6 are `DeviceMultilevel`'s, section 34; ADR-0086) and `NeedsMpiCommunicator(&'static str)` (ADR-0029). M9 adds `NonManifold`, `InteriorFacet`, `NeedsReferencePoint` and `NonOrientable`, unit variants agreed across ranks (ADR-0039). M13 adds `UnsupportedQuadratureType { cell: &'static str, kind: &'static str }`, `UnsupportedDerivativeOrder(u32)` and `CellMismatch { expected: &'static str, found: &'static str }` (ADR-0081). M14 adds `UnsupportedElement { family: &'static str, cell: &'static str, degree: u32, variant: &'static str }` and `SpaceMismatch(&'static str)` (ADR-0074, ADR-0085). M24 adds `BackendMismatch` and `UnsupportedBackend(&'static str)` (ADR-0092). M27 adds `ConflictingAccess` and `Bridge(String)` (ADR-0109, ADR-0110). Cell types and node families stay named by `&'static str` for compatibility. `pad_len`, `debug_assert_bindings` and `device_properties(&Client) -> Arc<DeviceProperties>` are public: kernel launchers in every crate read device limits through `device_properties`, which honours `testing::with_properties` (ADR-0012). `Mesh` is not `Clone` either; `Mesh::try_clone` copies every array with `deep_clone`.

**Checked Tetrabridge GPU views (M27; ADR-0099).** After M26 completes its CPU comparison and CubeCL CPU removal (preserving ADR-0096, ADR-0098 and the §8 native CPU and GPU policies), an optional adapter feature in `tetraloma-device` exposes checked GPU buffer interoperability over a shared Tetrabridge `Context` and borrowed ranges while keeping tetraloma's internal storage, `VECTOR_PAD = 16` padding, `AllocationId` identity, aliasing and allocation-limit rules intact. `Client::from_bridge(&Context)` validates compatibility with the supplied context before attaching a CubeCL GPU `Client` and rejects incompatible contexts: it accepts a context whose `Client::name` is `cuda` or `metal`, refuses every other one with `UnsupportedBackend`, and never checks the type of the server. It calls `Context::sync` once, which refuses a failed context, a call from a thread other than the context's, and a current stream other than the one on which the context was made. It then takes the stream from a handle that the context's client makes, and fixes its own clone of that client to it, so that all work of the tetraloma client and its clones is in order with that of the other participants, whatever thread submits it (ADR-0109, ADR-0110). Work through a client that is not fixed to this stream is not checked: `Context::sync` then succeeds without covering it, and a read can return old data. The documentation of `from_bridge` says so (ADR-0110). `DeviceBuffer<T>::bridge_view(&self)` adapts the checked `CubeclBufferView` to export a read-only borrowed GPU range with logical `len()`, padded capacity `padded_len()` (including empty views backed by one `VECTOR_PAD` block) and stable `AllocationId` (preserved across `share()`, distinct across `deep_clone()`), rejecting native CPU buffers with `UnsupportedBackend`. `DeviceBuffer<T>::bridge_view_mut(&mut self)` is allowed only when exclusive write access holds across all `share()` aliases and no conflicting outstanding work exists; otherwise writes are refused. It is a safe function: it refuses unless CubeCL's `Handle::can_mut` holds, so the caller first drops every alias and every clone of the raw handle, and earlier work on the buffer needs no wait, because it is on the same ordered stream. Launch arguments are not counted: no argument made by the `unsafe` functions `arg` and `vector_arg` may be launched while a writable view of its buffer exists. Both views refuse a buffer whose client does not come from `from_bridge` with `UnsupportedBackend`. `DeviceError`, `ParallelError`, `GraphError` and `GridError` get the variants `ConflictingAccess`, for a buffer with an alias, and `Bridge(String)`, with the message of any other refusal by Tetrabridge; both exist without the feature too, and every conversion between the four types maps them (ADR-0110). With the feature, a buffer carries a Tetrabridge `AllocationId` from its creation, which `share()` keeps. A view borrows its buffer. Work on a buffer that has been dropped is safe because all work is on one ordered stream; tetraloma keeps no list of pending work. After a failed completion the context refuses all further views, and the owner drops the client and its buffers. No recovery in the same process is promised: on CUDA a new process is needed, and on Metal at least another stream (ADR-0109, ADR-0110). The interface, under the feature `tetrabridge` (ADR-0110): `Client::from_bridge(context: &tetrabridge::Context) -> Result<Self>` and, for `T: CubeElement + tetrabridge::Scalar` (`f32`, `f64` and `u32`), `DeviceBuffer<T>::bridge_view(&self) -> Result<tetrabridge::BufferView<'_, T>>` and `DeviceBuffer<T>::bridge_view_mut(&mut self) -> Result<tetrabridge::BufferViewMut<'_, T>>`. The client keeps a clone of the context, from which the views borrow. Tiled `QuadField` packing is deferred to the consumer.

### Supported backends

Select the backend at run time with `tetraloma::Device`. The GPU rows abbreviate `cubecl::Device` as `Device`. Use `tetraloma::Device::from_cubecl` for every CubeCL device. Until M26.T3 is merged, the CubeCL CPU runtime is still the default CPU backend of the workspace's tests. After that, a CubeCL CPU device that a program links and opens itself is not rejected, but it is neither supported nor tested (ADR-0106). No tetraloma type carries a runtime parameter (ADR-0098).

| Backend | cubecl feature | Device | f64 | u64 arithmetic | Float atomic add | GPU-aware MPI | Tested on |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Native CPU (ADR-0092, ADR-0106) | (built-in) | `tetraloma::Device::cpu()` | yes | yes | N/A (deterministic fixed-order) | no | the local Mac (incl. 1–4 rank CPU MPI), `a4000` (routine dev offload; ADR-0093), hosted Linux CI, private AVX-512 VM (ADR-0097), Kathleen, Locust Grace |
| CUDA | `cuda` | `Device::cuda(i)` | yes | yes | f32; f64 from sm_60 | deferred (`gpu-aware-cuda` reserved; ADR-0059) | Locust; Myriad V100/A100 for multi-GPU, comparisons and fallback |
| HIP/ROCm | `hip` | `Device::rocm(i)` | yes | yes | f32 | planned (`gpu-aware-hip`) | manual |
| Vulkan via wgpu (SPIR-V) | `vulkan` | `Device::vulkan(kind)` | if the adapter has shaderFloat64 | if the adapter has shaderInt64 | f32 if supported | no | hosted Linux CI (software Vulkan) |
| Metal native | `metal-native` | `Device::metal(kind)` | no | yes | f32 only | no | the local Mac on every change (host-only `full`-tier changes scoped to CubeCL reverse dependencies when hosted CI runs; full at every gate; ADR-0073, ADR-0105) |
| Metal via wgpu (MSL) | `metal` | `Device::metal_msl(kind)` | no | yes | f32 only | no | best effort; compiled with fast math, which can give wrong results (ADR-0105) |
| wgpu WGSL (DX12, WebGPU) | `wgpu` | `Device::wgpu(kind)` | with SHADER_F64 | with SHADER_INT64 | f32 with SHADER_FLOAT32_ATOMIC | no | best effort |

The supported Metal path is CubeCL's native Metal runtime, which compiles kernels with safe math; it needs macOS 15 or newer. Metal through wgpu stays available as best effort: wgpu sets no math mode for CubeCL's shaders, so Apple's default, fast math, applies, and a kernel returned wrong Jacobians that way (#432; ADR-0105). After a change of the CubeCL pin, or an answer to tracel-ai/cubecl#2637, the test of #432 runs once on it. The user book warns about this path. Neither Metal path registers 64-bit atomics or float min/max atomics.

### CUDA toolkit and driver

CubeCL 0.11 compiles each kernel to PTX with its own LLVM (NVPTX backend; feature `cuda`, the default), choosing the PTX ISA version from the node's driver, and the driver JIT-compiles that PTX when it loads the module. The alternative backend `cuda-cpp` compiles CUDA C++ with NVRTC from the toolkit; tetraloma uses it only for diagnosis (env-check) (ADR-0001). Two rules follow:

- **No CUDA 13 on V100.** CUDA 13 dropped Volta (sm_70), cudarc takes the CUDA version from the toolkit at build time, and the V100 nodes' driver supports CUDA 12.4, so V100 jobs use a CUDA 12.x toolkit. A100 (sm_80) and GH200 (sm_90, compiled as `sm_90a`) may use CUDA 12 or 13.
- **Toolkit no newer than the driver (`cuda-cpp` only).** On the NVRTC path the driver must understand the PTX the toolkit emits, so the toolkit must not be newer than the CUDA version the node's driver reports in `nvidia-smi`. Otherwise module loading fails with `CUDA_ERROR_UNSUPPORTED_PTX_VERSION`.

`CUDA_PATH` and the toolkit module are needed at build time, because cudarc reads the CUDA version from `nvcc`; at run time only `cuda-cpp` (NVRTC) needs them. The env-check probe of milestone E0 records the toolkit and driver versions on every target.

### Precision policy

- f32 is a first-class precision. Every kernel test runs in f32 on every CI backend (hosted software Vulkan runs the representative suite `scripts/ci-vulkan.sh` while Metal and CUDA retain the full GPU matrices; ADR-0094), and in f64 on the CPU backend and on any device that supports it.
- `check_precision::<F>` runs whenever a mesh is created. An f64 mesh on Metal fails with `GridError::UnsupportedPrecision`.
- Basis tabulation and quadrature rules are computed in f64 on the host and narrowed to `F` on upload.
- Coordinates are stored relative to a per-mesh origin (the bounding-box centre), kept in f64 on the host and added back by readers, writers and `read_node`. This limits f32 cancellation.
- Reductions such as measures and volumes are summed per block on the device and finished in f64 on the host. `measure` therefore returns f64.
- Reading a Gmsh file into an f32 mesh narrows the coordinates; the reader logs one warning per file.

### Device limits

- **Largest allocation:** `client.properties().memory.max_page_size`. Every `DeviceBuffer` constructor checks it. Per-rank topology and geometry arrays must fit in one allocation each; otherwise mesh creation fails with `GridError::AllocationTooLarge`, and the mesh must be spread over more ranks. Fields at quadrature points and E-vectors are stored in chunks of whole cell tiles (`QuadField`), sized from this limit.
- **Buffers per kernel:** `hardware.max_bindings`. Library kernels use at most six buffers, which fits WebGPU-class devices; id pairs are interleaved in one buffer for this reason. A debug assertion checks each launch.
- **Shared memory:** `hardware.max_shared_memory_size`. Primitives size their tiles from it and assume at least 16 KiB.
- **Cube count:** computed by `LaunchPlan`, which respects `hardware.max_cube_count`; `TooLarge` if no launch fits (ADR-0010). Element counts are multiplied in usize with overflow checks.
- **Units per cube:** `hardware.max_units_per_cube` and `max_cube_dim`. On the native CPU both equal the number of worker threads (ADR-0106). Every launch takes its shape from `LaunchPlan`, which respects them (see "Vectorization and CPU execution").
- **Plane size:** read from `hardware.plane_size_min` and `plane_size_max`, never assumed to be 32. Every algorithm must also be correct with plane size 1, as the native CPU reports it (ADR-0106).

### Data layouts and index widths

- Local indices are u32 on the device. Origin ids and global indices are i64 on the host and interleaved (hi, lo) u32 pairs on the device; origin ids store hi ^ 0x8000_0000 (ADR-0012).
- Sort keys are arrays of one to four u32 words, stored planar and word-major in one buffer (`SortKeys`, Listing S1b): word w of key i is at `w · pad_len(len) + i`, and word 0 is the most significant. The lanes of a vector are therefore independent keys. Payloads are u32 emission indices, so the total number of emitted keys per launch must stay below 2^32; this is checked.
- Geometry nodes are stored as an L-vector (unique nodes, AoS [node][gdim]). A cached E-vector ([node_in_cell][gdim][cell], cell index fastest) is built on demand for coalesced and vectorized element kernels, following MFEM. It is stored in chunks of whole tiles, and its cell count is padded to a multiple of `VECTOR_PAD` with copies of the block's last cell, so padding lanes compute finite values.
- `QuadField` is tiled by cells (Listing B4b), so the lanes of a vectorized kernel write contiguous memory on CPUs and coalesced memory on GPUs.
- Optional host mirrors carry valid-on-host and valid-on-device flags (MFEM style); any device write invalidates them.

### Device primitives

tetraloma-device provides the following primitives (check CubeK first for reusable pieces):

- inclusive and exclusive scan, built as reduce-then-scan;
- stable LSD radix sort over keys of one to four u32 words with 8-bit digits and a u32 payload;
- run-length encoding and unique-by-key;
- histogram, from per-workgroup histograms in shared memory followed by a reduction;
- gather and scatter;
- segmented reduce (sum, min, max) for f32, f64, i32 and u32;
- fill and copy.

They follow eight rules:

- no algorithm relies on forward progress between workgroups, which Vulkan and Metal do not guarantee, so there is no decoupled look-back;
- kernels use no 64-bit atomics and no float atomics; u32 and i32 atomics are allowed;
- results are deterministic, bitwise identical across runs on the same device;
- every primitive passes the same tests on CPU, Vulkan and Metal (hosted software Vulkan runs the representative suite `scripts/ci-vulkan.sh` on every push, including the release-only gather/scatter safety tests, while full Vulkan workspace tests remain runnable manually; ADR-0094);
- fill, copy, reduce, the tile-local phase of scan, the digit counting of the sort (SortDigits) and gather are generic over the vector size, and every primitive takes its launch shape from `LaunchPlan` (see "Vectorization and CPU execution");
- one partition per primitive: a primitive with several kernels computes one `LaunchPlan`, for the `KernelKind` of its vectorized phase, or `KernelKind::Scalar` if none is vectorized (ADR-0015), and every kernel takes its ranges from it. A unit owns `items_per_unit · vector_size` consecutive items, and a cube owns `cube_dim` times as many. Scalar phases launch with the same cube count and cube dimension. Recursive levels (the partials of reduce, the tile sums of scan) use one new `LaunchPlan::elementwise` per level, until one cube remains;
- no plane operations: values are combined within a cube through shared memory and `sync_cube`, so every primitive is correct with plane size 1 (ADR-0106);
- no primitive reads from the device, except that run-length and unique-by-key read their count once (a blocking 4-byte read) and return exactly sized buffers, and that debug builds of gather and scatter read back one value to check their indices (ADR-0009).

**Listing S1b — primitives (tetraloma-device)**

```rust
/// The scalars of the typed primitives (sealed): f32, f64, i32, u32.
pub trait DeviceScalar: CubeElement + Numeric + sealed::Sealed {}

/// Sum, min or max. Defined in tetraloma-comm (Listing S2c) and re-exported by tetraloma-device
/// and tetraloma-parallel, so `tetraloma_device::ReduceOp` and `tetraloma_parallel::ReduceOp`
/// stay valid (ADR-0074).
pub use tetraloma_comm::ReduceOp;

/// Writes `v` over the padded length.
pub fn fill<T: DeviceScalar>(x: &mut DeviceBuffer<T>, v: T) -> Result<()>;
/// Moves u32 words, so size_of::<T>() must be a multiple of 4; unequal lengths give LengthMismatch.
pub fn copy<T: CubeElement>(src: &DeviceBuffer<T>, dst: &mut DeviceBuffer<T>) -> Result<()>;
/// Length 1; an empty input gives the identity of `op` (0, T::max_value(), T::min_value(); finite
/// for floats), written by the fill kernel (ADR-0011).
pub fn reduce<T: DeviceScalar>(x: &DeviceBuffer<T>, op: ReduceOp) -> Result<DeviceBuffer<T>>;
/// One value per CSR segment, combined in index order. Offsets are clamped to [0, values.len()];
/// a decreasing pair gives an empty segment, whose value is the identity of `op`.
pub fn segmented_reduce<T: DeviceScalar>(values: &DeviceBuffer<T>, offsets: &DeviceBuffer<u32>,
                                         op: ReduceOp) -> Result<DeviceBuffer<T>>;
pub fn inclusive_scan<T: DeviceScalar>(x: &DeviceBuffer<T>) -> Result<DeviceBuffer<T>>;
/// n + 1 elements, the last being the total, so the result can serve as CSR offsets. This
/// differs from the usual length-n exclusive scan; the rustdoc says so first.
pub fn exclusive_scan<T: DeviceScalar>(x: &DeviceBuffer<T>) -> Result<DeviceBuffer<T>>;
/// out[i] = src[idx[i]]. An index >= src.len() yields 0 through a mask (debug builds panic);
/// the read address is clamped and never out of bounds.
pub fn gather<T: DeviceScalar>(src: &DeviceBuffer<T>, idx: &DeviceBuffer<u32>)
    -> Result<DeviceBuffer<T>>;
/// dst[idx[i]] = src[i]. Out-of-range writes are dropped. Indices must be distinct: duplicates
/// are memory-safe but leave the result unspecified (debug builds panic).
pub fn scatter<T: DeviceScalar>(src: &DeviceBuffer<T>, idx: &DeviceBuffer<u32>,
                                dst: &mut DeviceBuffer<T>) -> Result<()>;
/// Values >= num_bins are not counted.
pub fn histogram(values: &DeviceBuffer<u32>, num_bins: u32) -> Result<DeviceBuffer<u32>>;

/// out[k·block .. (k+1)·block] = src[idx[k]·block .. (idx[k]+1)·block], as u32 words (ADR-0026).
pub fn pack<T: CubeElement>(src: &DeviceBuffer<T>, idx: &DeviceBuffer<u32>, block: usize,
                            out: &mut DeviceBuffer<T>) -> Result<()>;
/// dst[idx[k]·block ..] = packed[k·block ..]; indices distinct (debug check, as scatter).
pub fn unpack<T: CubeElement>(packed: &DeviceBuffer<T>, idx: &DeviceBuffer<u32>, block: usize,
                              dst: &mut DeviceBuffer<T>) -> Result<()>;

/// `len` keys of 1..=4 u32 words, planar: word w of key i at w * pad_len(len) + i; word 0 most
/// significant.
pub struct SortKeys { /* words: DeviceBuffer<u32>, num_words, len */ }
impl SortKeys {
    pub fn uninit(client: &Client, len: usize, num_words: usize) -> Result<Self>;
    pub fn from_host(client: &Client, keys: &[u32], num_words: usize) -> Result<Self>; // key-major
    pub fn to_host(&self) -> Result<Vec<u32>>;                                        // key-major
    pub fn len(&self) -> usize;
    pub fn num_words(&self) -> usize;
    pub fn words(&self) -> &DeviceBuffer<u32>;
    pub fn words_mut(&mut self) -> &mut DeviceBuffer<u32>;
}

/// Stable LSD sort with 8-bit digits. Unequal lengths give LengthMismatch; len >= 2^32 TooLarge.
pub fn radix_sort(keys: &SortKeys, payload: &DeviceBuffer<u32>)
    -> Result<(SortKeys, DeviceBuffer<u32>)>;

/// Runs of consecutive equal keys; offsets has runs + 1 entries.
pub struct Runs { pub keys: SortKeys, pub offsets: DeviceBuffer<u32> }
pub fn run_length(keys: &SortKeys) -> Result<Runs>;

/// first: payload of each group's first key; group: the group of each input position.
pub struct Unique { pub keys: SortKeys, pub first: DeviceBuffer<u32>, pub group: DeviceBuffer<u32> }
pub fn unique_by_key(sorted: &SortKeys, payload: &DeviceBuffer<u32>) -> Result<Unique>;
```

The root of tetraloma-device exposes its own `Client` and the primitives (ADR-0098). It re-exports CubeCL’s `CubeElement` (ADR-0026) and `ServerError` (ADR-0076) for tetraloma-parallel, which has no cubecl dependency. `pack` and `unpack` plan as `KernelKind::Pack`, are generic over the vector size (lanes over output elements for pack, over input elements for unpack), and require `size_of::<T>()` to be a multiple of 4, as `copy` does. An empty input never launches a kernel over that input. Outputs whose size does not depend on it are still written: by the fill kernel (for example reduce, exclusive scan, the offsets of run-length, histogram, gather from an empty source), or by a kernel over another, non-empty input that binds the empty buffer but reads nothing from it (segmented reduce with empty values) (ADR-0011).

### Streams and threading

A CubeCL `Client` uses a thread-local stream by default, so launches from different host threads land on different streams. tetraloma's model is one host thread per MPI rank: every launch and transfer for a mesh comes from the thread that created it. `Mesh<…, Mpi>` is not `Send` (the communicator is held in an `Rc`), which enforces this. Through M23, MPI is initialised with `Threading::Single`. From M24, multithreaded native CPU execution under MPI requires initialising MPI with `Threading::Funneled` (falling back to 1 Rayon thread if the MPI library supplies only `Single`): all MPI calls, communicator access, `RefCell` caches and mesh destruction remain on the initialising rank thread, `tetraloma-device` owns the bounded `Arc`-shared Rayon thread pool (explicit constructor > `TETRALOMA_CPU_THREADS` > affinity-aware default; `ThreadComm` rank threads stay outside the numerical Rayon pool), and MPI panic hooks propagate Rayon worker panics back to the rank thread rather than calling `MPI_Abort` directly from a worker thread (ADR-0092). Tests run on separate threads but never share a mesh between threads.

## 8. Vectorization and CPU execution

On GPUs, CubeCL expresses SIMD in the kernel language, and the backends lower it to wide loads and stores, as the kernel model below describes. On CPUs, the native host SIMD backend (ADR-0092) runs kernels of its own, implemented via in-house `core::arch` intrinsics quarantined inside `tetraloma-device/src/simd/` (Scalar, AArch64 NEON, x86-64 AVX2+FMA, x86-64 AVX-512 on stable Rust 1.99; zero external SIMD crates; SVE beyond 128-bit NEON deferred) and a centralized bounded `rayon` pool in `tetraloma-device`. Native CPU kernels use explicit `fma` (hardware FMA on NEON/AVX2/AVX-512; `f32::mul_add`/`f64::mul_add` on Scalar) vs. strictly separate `mul` and `add`, step cleanly across any `QuadField` tile width (`1, 2, 4, 8, 16`) in `min(tile, physical_lanes)` increments, resolve an immutable `NativePlan` on the calling thread before Rayon dispatch (honouring all `tetraloma_device::testing` hooks and never reading caller thread-locals inside Rayon workers), preserve the determinism guarantees below (lane-independent kernels bitwise identical across Scalar vs. native SIMD, 1 vs. 7 chunks, runs and thread counts `1, 2, 4, N`; fixed-tree float reductions independent of Rayon worker count; accumulations in exact ascending `(block, cell, slot)` order), and take their settings from the `[Cpu]` policy entries, which M26 derives on the three CPU platforms (local Mac NEON, Kathleen 1-socket AVX-512, Locust Grace NEON) next to a comparison with CubeCL CPU, while the `[Gpu]` sections stay byte-identical and the older CubeCL CPU records stay under `docs/perf/` (ADR-0092, ADR-0096, ADR-0106). Which kernels use vectors, and how wide, is decided by the benchmarks of milestone M3s (and M10/M10c/M26); until then every kernel runs at vector size 1.

### CubeCL's vector model

- **Vectors in kernels.** A kernel generic over `N: Size` takes `&[Vector<F, N>]` arguments. `Vector::broadcast`, lane-wise arithmetic and comparisons, `extract` and `insert` act on all N lanes; `N::value()` is a comptime constant.
- **Size at launch.** The vector size is a launch argument: `kernel::launch_unchecked::<F>(client, count, dim, vector_size, args…)`. CubeCL compiles and caches one kernel per vector size, so every size used costs one JIT compilation. Buffer lengths given to `BufferArg::from_raw_parts` count vectors, not scalars.
- **Sizes the device suggests.** `client.io_optimized_vector_sizes(elem_bytes)` lists sizes widest first, from the device's IO width. `properties().vector_sizes_in_registers(elem_bytes, live)` gives the widest sizes at which `live` vectors stay in registers. `tensor_vector_size_parallel` checks a strided layout against candidate sizes.

The development targets report these widths:

| Device | Register width | Registers | Lanes per register, f32 / f64 | Widest IO-optimized size, f32 / f64 |
| --- | --- | --- | --- | --- |
| Apple silicon (local Mac) and Locust's Grace CPU (aarch64, NEON) | 128 bits; LLVM keeps fixed 128-bit vectors even where SVE exists | 32 | 4 / 2 | 16 / 8 |
| Private VM, Kathleen and Myriad Xeons (x86-64, AVX-512) (ADR-0097) | 512 bits | 32 | 16 / 8 | 16 / 8 |
| x86-64 with AVX2 only (some hosted CI runners) | 256 bits | 16 | 8 / 4 | 16 / 8 |
| GPUs: CUDA, HIP, Metal, wgpu | 128-bit loads | no register budget | – | 4 / 2 |

The CPU sizes are those of CubeCL's CPU runtime, which sizes IO for 512 bits; the native CPU backend stops at the lanes of one f32 register (ADR-0106). wgpu allows at most four lanes.

### How the native CPU backend runs a kernel

(ADR-0092, ADR-0106)

- The calling thread resolves a `NativePlan` from `LaunchPlan::elementwise` and the vector policy: vector size, block size, tile and thread count. Workers never read the caller's overrides.
- The items are split into blocks, and the blocks into at most one contiguous job per worker thread of the bounded pool. Tiled kernels round a block to whole tiles.
- At vector size 1 a block runs the scalar code. At every other size it runs the widest instruction set of the host, in steps of at most the vector size, the register and the tile.
- `max_units_per_cube` and `max_cube_dim.0` equal the number of worker threads, the plane size is 1, and `max_vector_size` is the lanes of one f32 register: 4 on NEON, 8 on AVX2, 16 on AVX-512.
- Fused multiply-adds are explicit in the source and the same at every vector size, so each lane computes exactly what the kernel computes at vector size 1.

Contiguous jobs keep threads off each other's cache lines (128 bytes on Apple CPUs) and let each of them stream through memory. Auto-vectorization is not relied on.

CubeCL fuses a multiply and the add that consumes it on every target (ADR-0013).

### Launch plans and the vector policy

**Listing S2 — launch plans and the vector policy (tetraloma-device)**

```rust
/// Kernel families with an entry in the vector policy.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum KernelKind {
    Fill, Copy, Reduce, ScanTile, SortDigits, Gather, Pack,
    TopologyKeys, PermutationInfo, EVector, GeomFactors, PullBack,
    // ADR-0071
    FunctionGather, DofTransform, FunctionEval, FunctionEvalComplex, FunctionAccumulate, Interpolate,
    /// Kernels not on the candidate list; always vector size 1 (ADR-0015).
    Scalar,
}

/// Device classes the policy distinguishes, derived from Client::properties(). Each class has
/// one generic set per scalar size (4 and 8 bytes), not one per platform (ADR-0058).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DeviceClass { Cpu, Gpu }
impl DeviceClass {
    /// A device with hardware.num_cpu_cores is Cpu; every other device is Gpu. load_width does
    /// not tell a CPU from wgpu, which also reports 128 bits, and does not class CPUs.
    pub fn for_client(client: &Client) -> DeviceClass;
}

/// Value of TETRALOMA_VECTOR_SIZE (scalar | policy | widest | <n>) and of testing::with_vector_size.
/// Widest is the first of io_optimized_vector_sizes(elem_bytes). Fixed(n) and Widest skip the
/// register budget but stay clamped by max_vector and the device's max_vector_size (ADR-0011);
/// Policy applies the full rule below.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VectorSizeOverride { Scalar, Policy, Widest, Fixed(usize) }

/// Vector sizes, QuadField tiles and CPU block sizes chosen from benchmarks
/// (docs/perf/vectorization.md), compiled in from tetraloma-device/vector-policy.toml.
/// TETRALOMA_VECTOR_SIZE (scalar | policy | widest | <n>) and TETRALOMA_QUAD_TILE override it for
/// tests and benchmarks.
pub struct VectorPolicy { /* per (KernelKind, DeviceClass, element size) */ }
impl VectorPolicy {
    pub fn for_client(client: &Client) -> &'static VectorPolicy;
    /// Preferred vector size for one kernel family and scalar size; 1 until benchmarked.
    pub fn vector_size(&self, kind: KernelKind, elem_bytes: usize) -> usize;
    /// Tile width of QuadField and E-vector chunks for one scalar size: 1, 2, 4, 8 or 16.
    pub fn quad_tile(&self, elem_bytes: usize) -> usize;
    /// CPU block of one kind and element size in bytes (vector-policy.toml stores units of
    /// 4 KiB); None on Gpu.
    pub fn cpu_block_bytes(&self, kind: KernelKind, elem_bytes: usize) -> Option<usize>;
    /// CPU units of one kind and element size: all hardware threads or the performance
    /// cores (ADR-0017); None on Gpu.
    pub fn cpu_units(&self, kind: KernelKind, elem_bytes: usize) -> Option<CpuUnits>;
}

/// The CPU units a launch uses: one per hardware thread, or one per performance core where
/// the CPU reports a smaller performance-core count (macOS; ADR-0017).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CpuUnits { All, Performance }

/// Shape of one launch on the current device. Not Copy: CubeCount is not Copy in CubeCL 0.11.
#[derive(Clone, Debug)]
pub struct LaunchPlan {
    pub cube_count: CubeCount,
    pub cube_dim: CubeDim,
    /// Lanes per vector; 1 is a scalar launch.
    pub vector_size: usize,
    /// Consecutive vectors each unit processes: 1 on GPUs, a block on CPUs.
    pub items_per_unit: u32,
    /// Vectors covered, padding included.
    pub num_vectors: u32,
    /// Units that cooperate on one group; 1 for `elementwise` (ADR-0042).
    pub units_per_group: u32,
}

impl LaunchPlan {
    /// `items` scalar items; `max_vector` the widest size the data layout allows (a divisor of
    /// VECTOR_PAD); `live` the vectors the kernel keeps live, for the register budget.
    pub fn elementwise(client: &Client, kind: KernelKind, items: usize, elem_bytes: usize,
                       max_vector: usize, live: usize) -> Result<Self>;
    /// `groups` independent work groups (a cell or a tile of cells), each run by
    /// `units_per_group` units: the largest power of two ≤ min(units, max_units_per_cube).
    /// A cube holds units_per_group × (groups per cube) units, at most 256. On
    /// DeviceClass::Cpu it returns UnsupportedBackend("CubeCL"), because no cube runs on the
    /// native CPU (ADR-0106).
    /// `shared_bytes` per cube is checked against the device's shared-memory limit (ADR-0042,
    /// ADR-0045).
    pub fn per_group(client: &Client, kind: KernelKind, groups: usize, units: usize,
                     elem_bytes: usize, max_vector: usize, live: usize, shared_bytes: usize)
        -> Result<Self>;
}

/// Test hooks, only with tetraloma-device's Cargo feature `testing` (off by default, not stable
/// API; tetraloma-testing turns it on). Overrides are scoped and thread-local, because tetraloma runs
/// one host thread per mesh. Precedence: the scoped per-kind override, then the scoped override,
/// then the environment variable, then vector-policy.toml. An invalid TETRALOMA_VECTOR_SIZE or
/// TETRALOMA_QUAD_TILE panics.
#[cfg(feature = "testing")]
pub mod testing {
    /// Replaces the properties tetraloma-device reads (limits, device class, vector sizes) for
    /// buffers and plans made inside `f`; tests clone client.properties() and modify it.
    pub fn with_properties<R>(props: DeviceProperties, f: impl FnOnce() -> R) -> R;
    pub fn with_vector_size<R>(v: VectorSizeOverride, f: impl FnOnce() -> R) -> R;
    pub fn with_quad_tile<R>(tile: usize, f: impl FnOnce() -> R) -> R;
    /// Vector size of one family; takes precedence over with_vector_size, the environment and
    /// the policy for that kind.
    pub fn with_kind_vector_size<R>(kind: KernelKind, v: VectorSizeOverride,
                                    f: impl FnOnce() -> R) -> R;
    /// CPU block target, a power of two from 4 to 64 KiB, for plans made inside f.
    pub fn with_cpu_block_bytes<R>(bytes: usize, f: impl FnOnce() -> R) -> R;
    /// CPU units for plans made inside f, in place of the policy's (ADR-0017).
    pub fn with_cpu_units<R>(units: CpuUnits, f: impl FnOnce() -> R) -> R;
    /// Replaces the detected performance-core count (None: no split) inside f.
    pub fn with_performance_cores<R>(cores: Option<u32>, f: impl FnOnce() -> R) -> R;
    /// The plans made inside `f`, so a test can assert the vector size it ran at.
    pub fn record_plans<R>(f: impl FnOnce() -> R) -> (R, Vec<(KernelKind, LaunchPlan)>);
    /// Isolated dummy compute server client for mixed-device `ForeignHandle` tests (ADR-0095).
    pub fn foreign_client() -> Client;
}
```

- **Vector size:** the largest power of two not above the policy's size, `max_vector`, the device's `hardware.max_vector_size` (ADR-0011), and the widest of `vector_sizes_in_registers(elem_bytes, live)`. `tetraloma-device/vector-policy.toml` holds the 13 benchmarked M10c `KernelKind` variants in both classes, and from M26 also `FunctionGather`, `DofTransform`, `FunctionEval`, `FunctionEvalComplex` and `FunctionAccumulate` in `[Cpu]` (ADR-0106). Kinds without an entry (`Interpolate` until M16; the function kinds in `[Gpu]` until M17 or the next GPU refresh) are optional and default to vector size `1`, CPU block `16 KiB` and `CpuUnits::All` (ADR-0085).
- **GPUs:** `cube_dim` is 256, or `max_units_per_cube` if that is smaller; `items_per_unit` is 1; the cube count comes from tetraloma-device's spread over `max_cube_count` (x first, then y, then z), computed from the properties tetraloma-device reads, so injected limits apply (ADR-0010).
- **CPUs:** `NativePlan` reads its blocks, threads and vector size from this rule (ADR-0106). `cube_dim` equals `max_units_per_cube` (at most `max_cube_dim.0`, ADR-0011), or the performance-core count (macOS: every `hw.perflevel` except the last, ADR-0034) where `VectorPolicy::cpu_units` says `Performance` and the device reports a smaller count; one unit per thread (ADR-0017). The vectors are split into blocks of `items_per_unit` consecutive vectors, `VectorPolicy::cpu_block_bytes` of the widest stream (16 KiB until M3s), rounded to a whole number of 128-byte lines, so block boundaries fall on cache-line boundaries. The block size is chosen per kind and element size by the M3s benchmarks (ADR-0015).
- **One kernel source:** kernels compute `first = ABSOLUTE_POS * items_per_unit` and loop over `items_per_unit` vectors, checking `v < num_vectors` (Listing B5). Every plan is checked against `max_cube_dim`, `max_units_per_cube` and `max_cube_count`.
- **Groups:** `per_group` plans cubes of cooperating units; reductions inside a group are pairwise trees over a fixed leaf count, so results do not depend on the group size or the plane size; `sync_cube` is called only in uniform control flow (ADR-0042).

### Padding and tiles

- `DeviceBuffer` allocations are padded to a multiple of `VECTOR_PAD` = 16 elements (Listing S1). `len()` stays the logical length; `vector_arg(n)` passes the padded length in vectors.
- An empty buffer still allocates one `VECTOR_PAD` block, so no handle has zero size (wgpu rejects zero-size bindings); `len()` stays 0 and `padded_len()` is at least `VECTOR_PAD`. An empty input never launches a kernel over that input. Outputs whose size does not depend on it are still written: by the fill kernel (for example reduce, exclusive scan, the offsets of run-length, histogram, gather from an empty source), or by a kernel over another, non-empty input that binds the empty buffer but reads nothing from it (segmented reduce with empty values) (ADR-0011).
- `from_host` and `zeros` zero the padding; after `uninit` it is zero in a native buffer and unspecified in a CubeCL buffer (ADR-0107). Element-wise kernels may compute garbage in padding lanes. Reductions and scans mask lanes at index ≥ `len`, so padding never reaches a result.
- Cell data that vectorized kernels read or write is tiled by cells: E-vectors are cell-fastest with their cell count padded by copies of the last cell, and `QuadField` uses tiles of `quad_tile` cells (Listing B4b). Chunks start on tile boundaries. Lanes are consecutive cells, so accesses are contiguous on CPUs and coalesced on GPUs.

### Where vectors apply

Vectors pay off where a kernel does the same arithmetic for many independent items stored contiguously. They do not help indirect gathers and scatters, atomics or data-dependent control flow. Within those limits tetraloma uses the candidate list below; M3s measures each family, and the policy keeps vector size 1 wherever no gain is shown.

| Kernel family (`KernelKind`) | Lanes over | Layout prerequisite | Expectation |
| --- | --- | --- | --- |
| Fill, Copy | elements | padded buffer | memory-bound; wider IO saves index arithmetic on CPUs and gives 128-bit accesses on GPUs |
| Reduce (sum, min, max over contiguous ranges) | elements | padded buffer, masked tail | gain on CPUs; float sums are reordered by lane (see "Determinism across vector sizes") |
| ScanTile (tile-local phase of scan) | elements of a tile | padded buffer | to measure: the in-vector prefix needs lane extracts; as a fixed-order prefix it is an allowed cross-lane operation, like a fixed-order reduction |
| SortDigits (digit extraction of the radix sort) | keys | contiguous u32 key words | to measure; the histogram and scatter phases stay scalar |
| Gather, Pack (halo pack and unpack) | output elements | contiguous index list | to measure: indices load as vectors, data is still gathered lane by lane |
| TopologyKeys (sub-entity key emission) | cells of one block | cell-fastest copy of the cell–vertex connectivity | to measure, including the cost of the transpose |
| PermutationInfo | cells of one block | as for TopologyKeys | to measure |
| EVector (E-vector construction) | cells | – | gathers from the L-vector; only the stores are vectors |
| GeomFactors (X, J, det J, K, normals) | cells of one tile | E-vector, tiled `QuadField` | the main expected gain: dense arithmetic with broadcast basis values |
| PullBack (Newton iteration) | points | points tiled like cells | to measure: lanes that have converged keep their value through arithmetic masks while the others iterate |
| FunctionGather | cells | cell-fastest E-vector | gathers from the L-vector; only the stores are vectors, like EVector (ADR-0071) |
| DofTransform | cells | cell-fastest E-vector | small dense products; to measure (ADR-0071) |
| FunctionEval, FunctionEvalComplex | cells (CPU); groups per cell (cooperative, sumfact on GPUs) | E-vector, tiled fields | dense arithmetic with broadcast tabulations on CPUs; complex doubles the accumulators, so it has entries of its own (ADR-0071) |
| FunctionAccumulate | DOFs | transposed dofmap | indirect reads; expected to stay at size 1 (ADR-0071) |
| Interpolate | cells | tiled points and factors | expression evaluation and pull-back; size 1 unless the expression is vectorizable (ADR-0071) |

Histograms, connectivity inversion, segmented reductions over irregular segments and the scatter phase of the sort stay scalar. So do the graph kernels of section 34 (ADR-0086). Kernels in the candidate list are written generic over `N: Size` from the start and run at the policy's size. All other kernels are scalar, plan as `KernelKind::Scalar`, and still take their CPU work distribution from `LaunchPlan`.

### Determinism across vector sizes

- **Lane-independent kernels** (geometric factors, element-wise maps, integer kernels) give bitwise identical results at every vector size on the CPU backend, because each lane performs the operation sequence of the same kernel at vector size 1 (ADR-0013). On GPUs they agree within the precision tolerances.
- **Float reductions** combine per-lane partial results in a fixed order. The result depends on the vector size but is bitwise reproducible for a fixed size on the same device; the policy fixes the size per kernel family and device class, so the determinism rule holds.
- **Integer reductions and scans** are exact at every size.

### Benchmarks

tetraloma-bench, an unpublished workspace crate, measures where vectors help.

- **What it runs:** every candidate family at every vector size the device offers, at QuadField tile widths 1, 4 and 16 for geometry kernels, and on CPUs at block sizes of 4, 16 and 64 KiB. Sizes are 10^5, 10^6 and 10^7 items, in f32, f64 and u32 as the family requires. That is the M3s protocol. From M10, and after a CubeCL pin bump, the study runs the candidate protocol instead (ADR-0057); after a pin bump it covers the GPU kernels only, as long as the CPU kernels do not use CubeCL (ADR-0110). Each policy entry measures only:
    - its baseline: vector size 1 at the entry's previous tile, block and units; for strategies, `direct`, or `loops` where `direct` is not selectable;
    - the configurations or strategies M3s or M9h chose for any device class;
    - the one the entry's own policy names.

  Sizes are 10^6 and 10^7 items. A wider sweep runs only for an entry where no candidate meets the decision rule's bound on every platform, and covers that entry alone (bound: ADR-0058). A Cpu entry's baseline uses the old CpuSimd128 tile, block and units; Pack and PullBack, never measured before M10, also measure the widest size and the M3s choices of Gather and GeomFactors; geometry entries use M3s's P2 meshes; the M3s and M9h choices come from their unchanged rules on the committed records (ADR-0060). From M10c, a Cpu vector entry measures the grid of vector sizes 1, 4, 8 and 16, blocks of 4, 16 and 64 KiB and both unit settings (GeomFactors at tile 4 up to size 4 and tile 16 above; Scalar blocks and units only). The grid replaces the candidate list and the wider sweep for these entries. GeomFactors in f64 at 10^7 items is left out on the Mac mini, whose 24 GB it does not fit (ADR-0065).
- **Native CPU backend (from M26; ADR-0106).** The `[Cpu]` entries are measured on native kernels, with M10c's protocol and these candidates:
    - *Vectors:* sizes 1, 4, 8 and 16, blocks of 4, 16 and 64 KiB and both unit settings, for the 13 kinds of M10c and the five function kinds of `[Cpu]`. Requested sizes that resolve to the same size on a platform are measured once there; the record names the resolved size, and its time counts for each of them. The instruction set is not a candidate. Each batched run of a round follows one untimed call of the same configuration, so that its time does not depend on the size that ran before it (ADR-0108).
    - *Tile:* GeomFactors, PullBack, FunctionEval and FunctionEvalComplex are measured at tiles 4, 8 and 16, with vector sizes up to the tile. For each scalar size and tile, each kind takes its best configuration by the generic decision rule. The tile with the smallest geometric mean of the times relative to the fastest tile is chosen, over kinds, platforms and sizes with equal weight, among the tiles nowhere more than 1.25 times slower; if none meets that bound, the one with the smallest worst case, and the report marks it. Within 3% the smaller tile wins. The entries of these kinds are those at the chosen tile.
    - *Strategies:* the baseline is `loops`. `sumfact` is the only other candidate, for Points, Jacobian, Normals, FacetNormals and PullBack on quadrilaterals, hexahedra and prisms where it applies. Both are measured at every degree from 1 to 8 with 10^6 points, under the new vector policy; ranges are maximal runs of equal choices, and the last one is open-ended. Records of M9h do not vote. Every other `[Cpu]` entry is `[[1, "loops"]]`.
    - *Comparison:* M26 also measures CubeCL CPU at its M10c and M15 policies, on the same platforms, sizes and commit, in processes of its own. It has no vote. Those records, from commit `04ad3f3`, stay the baseline of later measurements of the native backend, whose records come from one clean commit of their own (ADR-0108).
- **What it reports:** the median of ten timed runs (five in the candidate protocol; ADR-0057; on the Cpu class from M10c, vector candidates are timed in five rounds, each one batched run of every configuration of the entry in a seeded shuffled order, in two processes, and a configuration's time is the geometric mean of the two processes' medians; the report gives each platform's noise between processes, ADR-0065; on the native CPU backend each of these runs follows one untimed call, ADR-0108), each repeating the call until it has lasted at least 20 ms and giving the time per call (ADR-0018), after a warm-up launch that absorbs JIT compilation, the effective bandwidth relative to a copy kernel on the same device, and the compile time per vector size. Results are written as JSON.
- **Where:** the local Mac (CPU backend, and Metal) and Locust (Grace CPU with 72 cores, and H100), plus one socket of a whole Kathleen node (20 cores of a Xeon Gold 6248 with AVX-512, bound with its memory; ADR-0020) for the CPU backend on x86-64 with AVX-512, which Locust cannot provide (M3s classed these as CpuSimd128, CpuSimd128 and CpuSimd512); a whole CPU-only Myriad D node (36-core Xeon Gold 6240, `-ac allow=D`) only as the fallback (ADR-0016). Myriad's V100 and A100 nodes run the GPU benchmarks only as the fallback when Locust stays busy or is unavailable (ADR-0014). From M10 the classes are Cpu and Gpu (ADR-0058). The platforms of Cpu are the local Mac's CPU, Locust's Grace CPU and one socket of a Kathleen node. The platforms of Gpu are Metal (f32 only) and the H100, so the Gpu f64 set rests on the H100 alone. The fallbacks above stand in for an unavailable platform, and the A4000 workstation does not vote.
- **Standalone CPU benchmarks (ADR-0097).** Prefer the private VM for a non-MPI measurement that fits and only needs comparisons on that VM. Use an idle VM, record its virtual CPU model, thread count, backend and commit, and compare under the same conditions. Discard contended timings. VM measurements carry no policy vote and cannot replace a named benchmark platform, including the one-socket Kathleen runs above.
- **Conditions:** on Myriad, CPU benchmarks request every core of the node (`--cores 36`) so that no other job shares it. Locust has no scheduler and is shared with other users: a benchmark there counts only if the runner's node-load snapshots before and after the run both show the node idle; otherwise it is repeated. On the local Mac they run on mains power with other applications closed, and the report records every performance level by name with its core counts (`hw.nperflevels`, `hw.perflevel<i>.{name,physicalcpu}`; ADR-0034). With static blocks, the cores of the last (efficiency) level can finish last; M3s therefore also measures `cube_dim` equal to the performance-core count, and the policy chooses between the two per kind and element size (ADR-0017). On a node with several sockets, CPU benchmarks bind to one socket and its memory, one thread per physical core, because unpinned threads across sockets make a configuration's time depend on their placement (up to 4×; ADR-0020).
- **Decision rule:** for each kernel family, device class and scalar type, a vector size above 1 is adopted only if it is at least 10% faster than size 1 at both 10^6 and 10^7 items. Among the configurations within 3% of the fastest, the smallest vector size is chosen, because it pads less and keeps fewer registers live. Tile width, CPU block size and CPU units follow the same rule; ties in units go to all hardware threads (ADR-0017). With several devices in one class, the rule uses the geometric mean of the per-device time ratios; the 3% rule chooses among the configurations the 10% rule admits; a 4-byte entry shared by f32 and u32 must be admitted for both (ADR-0015), and for such an entry the 3% rule measures each type against the fastest configuration at a size both admit (ADR-0019). If no admitted configuration is within 3% of the fastest at both sizes, the one with the smallest worst-case ratio is chosen if that ratio is at most 1.10, or at most 1.25 for a 4-byte entry shared by types that admit different sizes or prefer different configurations (ADR-0021), and the report marks it (ADR-0018). That is the M3s rule.
- **Generic decision rule (from M10; ADR-0058):** for each policy entry, class (Cpu, Gpu) and scalar size (4 bytes, for f32 and u32 where shared; 8 bytes, for f64), take each candidate c, each platform d of the class, and each rule size s (10^6 and 10^7). Let r(c, d, s) be t(c, d, s) divided by the fastest candidate's time on d at s. A shared 4-byte entry counts f32 and u32 as separate members.
    - Admission: a configuration other than the baseline is admitted only if the geometric mean over the platforms of its time ratio to the baseline is at most 1/1.10 at each rule size.
    - Bound: among the baseline and the admitted configurations, keep those with r ≤ 1.25 on every platform and size.
    - Choice: among those kept, take the smallest geometric mean of r. Within 3% of it, take the simplest: the smallest vector size, tile and block; units tie to all hardware threads; strategies rank direct < loops < sum-factorised < shared < cooperative.
    - Fallback: if no admitted configuration meets the bound, the bound and the choice apply to all candidates; if none meets it, take the admitted configuration with the smallest worst-case r, and the report marks it. This replaces the backstops of ADR-0018 and ADR-0021. Where a platform leaves out a size, admission and r use the platforms present (ADR-0065).

  A strategy that fails, or takes over 30 s to compile and load on any platform of the class, is not selectable (ADR-0056). For every entry, the reports list each platform's best configuration, the generic choice, each platform's r for that choice, and the reason.
- **Record:** the choices — vector sizes, QuadField tiles per element size, CPU block sizes per kind and element size in units of 4 KiB, and CPU units per kind and element size — go to `tetraloma-device/vector-policy.toml`; the measured speedups, choices and reasons go to `docs/perf/vectorization.md`, with the raw JSON under `docs/perf/data/`. The study is re-run with the candidate protocol in M10 for every kernel family, and after any CubeCL pin bump (ADR-0057), then for the GPU kernels only (ADR-0110). The pin change of M27 leaves the policies as they are and reports where the rule would now choose otherwise (ADR-0110). The `[Cpu]` vector set is re-derived in M10c (ADR-0065) and, with both `[Cpu]` degree policies, in M26 for the native CPU backend (ADR-0106). From M10, `vector-policy.toml` holds `[Cpu]` and `[Gpu]` with 4- and 8-byte entries, and nothing else (ADR-0058).
- **Comparison frameworks:** CEED bake-off problems BP1 (scalar mass) and BP3 (scalar Laplacian) are built in tetraloma-bench from `evaluate` and `integrate_basis`. They are run at p = 4 and 8 on hexahedra and compared, on the same machines, with MFEM's partial assembly or libCEED on Locust's H100 and with deal.II's matrix-free framework on one Kathleen socket. Throughput in DOFs per second, versions and build commands go to `docs/perf/function-comparison.md`. These frameworks are never test or workspace dependencies (ADR-0071).
- **Degree sweep (M9h):** the degree-dependent families (EVector, the geometric factors, the pull-back and the device basis evaluator) are measured at p = 1–8 for each strategy of "Geometric factors" (`direct` not on hexahedra, prisms and tetrahedra at p ≥ 5, where T3's drift baseline gives its cost; ADR-0050), with the protocol and conditions above, except that vector size, tile and CPU block come from `vector-policy.toml`. Sizes are 10^5, 10^6 and 10^7 quadrature points (Gauss degree 2p); a CPU run over 600 s or a compile over 300 s is recorded as too slow. Each record carries the time per cell and per point and the first-use compile and load time (one new kernel per warm-up, `CUDA_CACHE_DISABLE=1`); on CUDA, registers, spill and local memory per thread come from `ncu` or `ptxas -v` of the driver's CUDA version, and failing driver calls are named by `compute-sanitizer`, without FFI. A strategy is adopted over the baseline (`direct`, or `loops` where `direct` is not selectable) only if it is at least 10% faster at 10^6 and 10^7 points; on the CPU classes the sweep times `direct`, `loops` and the sum-factorised strategy only, at 10^5 and 10^6 points with medians of five runs, and the rule uses 10^6 points (ADR-0052); among those within 3% of the fastest the simplest wins (direct < loops < sum-factorised < shared < cooperative); classes with several devices use the geometric mean; degree ranges are maximal runs of equal choices. A strategy that fails, or takes over 30 s to compile and load on a device swept for a class, is not selectable for that class (ADR-0056); bullet 2's bound is Locust's. The choices go to `tetraloma-geometry/degree-policy.toml`, and the costs, choices and reasons to `docs/perf/high-order.md`, with the raw JSON under `docs/perf/data/` (ADR-0042); `docs/perf/high-order.md` reports the p = 8 / p = 4 ratios of ADR-0042 item 1 and the speedup over M9 at p = 8 (ADR-0053); rule 11's paired runs interleave the policy's and `direct`'s timed runs on CPUs, and at p ≤ 4 the CPU classes' strategies are timed interleaved (ADR-0055). In M10, and after a CubeCL pin bump, the degree-dependent families are measured at p = 1, 4 and 8 only, with the candidate protocol (ADR-0057); after a pin bump on GPUs only (ADR-0110). FacetNormals on intervals in f32 is measured at 10^5 and 10^6 points at p = 4–6 and at 10^4 and 10^5 points at p = 7–8, where 10^6 or 10^7 equispaced points exceed f32's resolution (ADR-0063). `degree-policy.toml` then holds `[Cpu.<family>]` and `[Gpu.<family>]` only, chosen by the generic rule. The choices at the degrees in between come from M9h's per-degree records, and Grace votes at p = 1, 4 and 8. A family and cell type whose check misses the bound, or whose time at 10^6 points moves by more than 10% from M9h's record, is re-measured with candidates only at the inner degrees next to each boundary of its range (ADR-0058, ADR-0060). From M15, tetraloma-function's families (section 29) are measured with the candidate protocol at p = 1, 4 and 8 (pyramids 1 and 3) on every cell type (`DofTransform` on `Tetrahedron` only, at p = 2, 4 and 8, continuous `N1curl`), and from M17 also at p = 16 on quadrilaterals and hexahedra. In M15, the per-family, per-class candidate sets are: `FunctionGather`, `direct` (`p <= 4`) and `loops` on `Cpu` and `Gpu`; `DofTransform`, `direct` (`p <= 4`) and `loops` on `Cpu`, plus `shared` on `Gpu`; `FunctionEval` and `FunctionEvalComplex` (scalar continuous `Lagrange`, `Nodal(Gll)` on non-pyramids and `Nodal(Equispaced)` on pyramids, `Op::Value`, `Gauss` rule degree `2p`; `10^6` interleaved on `Cpu` and `10^6` and `10^7` on `Gpu`), `direct` (`p <= 4`, skipped on 3D cells at `p = 8`; ADR-0050) and `loops` on `Cpu` (ADR-0052), plus `shared` and `cooperative` on `Gpu`; `FunctionAccumulate`, `loops` only. Their choices go to `tetraloma-function/degree-policy.toml` under the M10c generic decision rule (ADR-0058, ADR-0065) and a deterministic degree-range rule (range 0 starts at `1` with the lowest measured degree's pick; intermediate degrees inherit from below except that `direct` is capped at `p <= 4`, transitioning to `p = 8`'s pick at degree `5` or `[4, "loops"]` on pyramids; adjacent equal strategies coalesce; no intermediate boundary re-measurement in M15), and their costs to `docs/perf/high-order.md` (ADR-0071, ADR-0087). During M15 before its benchmark records land, all six families in `tetraloma-function/degree-policy.toml` start at `[[1, "loops"]]`; `[Cpu.Interpolate]` and `[Gpu.Interpolate]` stay at default `[[1, "loops"]]` until M16 benchmarks interpolation, and `tetraloma-device/vector-policy.toml` stays unchanged in M15 (the function `KernelKind`s keep ADR-0085's default vector size `1` until M26 on the CPU, and until M17 or the next refresh on GPUs) (ADR-0087, ADR-0106).

## 9. Topology construction on the device

Cells and their vertices come from the input. Edges and faces are created on demand by `create_entities(dim)`, as in DOLFINx, with one sort per entity type across all cell blocks. The algorithm uses only the primitives of tetraloma-device, and its result does not depend on the number of ranks.

### Entity creation

1. **Emission plan (host).** For entity dimension d and each entity type T (e.g. triangle faces), list the cell blocks whose cells have sub-entities of type T, with the count k_b per cell from the tetraloma-refcell tables. With n̂_b the block's cell count n_b rounded up to `VECTOR_PAD`, prefix sums of k_b · n̂_b give block b the emission range [e_b, e_b + n̂_b · k_b); sub-entity i of cell c has emission index e = e_b + i · n̂_b + c, so the lanes of a vector are aligned consecutive cells. The padded total must stay below 2^32 (ADR-0012).
2. **Emit keys (device).** There is one launch per cell block, with the cell type and sub-entity table as comptime constants. One unit per (cell, local sub-entity i of type T) writes at its emission index e:
    - the key is the sub-entity's local vertex ids, sorted ascending by a sorting network of at most four values (two u32 words for edges, three for triangles, four for quadrilaterals);
    - the payload is e;
    - padding positions (c ≥ n_b) write an all-ones sentinel key, which sorts last and forms one group that is dropped from the entity count and from the decode (ADR-0012).
3. **Sort (device).** Stable LSD radix sort of all keys of type T with their payloads, all blocks together. A face shared by a hexahedron and a prism is therefore found once.
4. **Mark and number.** flag[i] = 1 if i = 0 or key[i] ≠ key[i−1], else 0. The provisional id is id[i] = inclusive_scan(flag)[i] − 1, and the entity count is id[last] + 1. `unique_by_key` computes exactly this: its `group` is the provisional id, and its count read is the one section 22 allows (ADR-0012, ADR-0070).
5. **Provisional connectivity.** Each sorted position i decodes its payload e into (block, cell, local index) using the emission ranges, then writes cell→entity[block][cell][local index] = id[i]. Each head position also writes entity→vertex from its own occurrence, rewritten into canonical orientation using vertex origin ids (A.6 storage slots).
6. **Ownership** (parallel only; see below). Each entity is marked owned or ghost, and every ghost gets its owner rank.
7. **Renumber.** Owned entities come first, ordered by the smallest local cell index that touches them (a segmented minimum over the sorted runs), which preserves locality. Ghosts follow, ordered by (owner rank, global index). The permutation is applied to entity→vertex, and cell→entity is rewritten by a gather.
8. **Global numbers.** An exclusive scan of the owned counts over ranks gives each rank its owned range. Ghost global numbers arrive from their owners by a forward exchange.
9. **Upward connectivity** (on demand). entity→cells is built by counting sort into a `DeviceCsr`: offsets from histogram and exclusive scan, and the rows filled by a stable radix sort of the entity ids with the cell as payload, so each row is in cell order and deterministic without atomics (ADR-0012).

Entities of one dimension are grouped into homogeneous entity blocks by type; a prism mesh, for example, has a triangle face block and a quadrilateral face block. Each entity block has its own IndexMap with [owned | ghost] numbering, so device arrays always have a fixed stride. Connectivity arrays use a per-dimension flat index (block offset + block-local index). The type of the sub-entity at local position i follows from the reference tables, so no per-entry type tag is stored.

**Listing T1 — topology types (tetraloma-topology)**

```rust
pub struct EntityBlock {
    pub cell: CellType,                   // entity type, e.g. Triangle
    pub index_map: IndexMap,              // [owned | ghost]
    pub vertices: DeviceStrided<u32>,     // local vertex indices in canonical orientation (A.6)
    pub offset: u32,                      // first flat index of this block in its dimension
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ConnKey { pub from: u8, pub to: u8 }        // defined in tetraloma-topology, re-exported by tetraloma (ADR-0012, ADR-0074)

pub enum Connectivity {
    /// One strided array per cell block (cell -> edges, cell -> faces, ...), flat indices.
    Downward(Vec<DeviceStrided<u32>>),
    /// Variable-length rows (entity -> cells, vertex -> cells).
    Upward(DeviceCsr),
}
```

### Ownership of vertices and entities

A vertex is *shared* if it appears on more than one rank, whether in owned or ghost cells. Pipeline stage 8 gives each local vertex two sets: its sharer set (all ranks holding it) and its owned-cell sharer set (ranks holding it in an owned cell).

- **Vertex owner.** Chosen among the owned-cell sharers (sorted by rank) as the one at position hash(origin id) mod (number of candidates). A rank that holds the vertex only through ghost cells holds it as a ghost.
- **Purely local entities.** An entity with at least one unshared vertex exists on this rank only, and is owned here.
- **Candidates.** An entity whose vertices are all shared is a sharing candidate. Its key (the sorted origin ids of its vertices) is sent to every rank in the intersection of its vertices' sharer sets. Each receiving rank replies whether it holds the entity, and whether it holds it in an owned cell.
- **Entity owner.** Chosen among the ranks that hold the entity in an owned cell, as the one at position hash(key) mod (number of candidates). There is always at least one such rank, because the owner of any cell containing the entity holds all its vertices. Every other holder keeps the entity as a ghost.
- **Global numbers** flow from owner to ghost holders (forward direction).
- **Hash** (ADR-0026). `tetraloma_comm::owner_hash(key: &[i64]) -> u64` (re-exported by tetraloma-parallel; ADR-0074, ADR-0078) starts at h = 0x6772_6964_636C_0006 and sets h = mix(h ^ (w as u64)) for each word w, where mix is SplitMix64's finaliser (z += 0x9E37_79B9_7F4A_7C15; z = (z ^ (z >> 30)) · 0xBF58_476D_1CE4_E5B9; z = (z ^ (z >> 27)) · 0x94D0_49BB_1331_11EB; z ^ (z >> 31), wrapping). The vertex and node owner is the candidate at position `owner_hash(&[origin id]) mod n`, the entity owner the one at `owner_hash(sorted origin ids) mod n`, and the rendezvous rank of any key `owner_hash(key) mod P`.
- **Local order.** Owned vertices and nodes are numbered in order of first touching cell; ghost vertices, nodes and entities are ordered by (owner rank, global index) (ADR-0026).
- **Sharer sets in the topology.** `pub struct VertexSharers { pub offsets: Vec<usize>, pub ranks: Vec<i32>, pub owned_cell: Vec<bool> }` (tetraloma-topology) is a host CSR over local vertices: row v lists every rank holding vertex v, this one included, in ascending order, and `owned_cell` says whether that rank holds v in an owned cell. `Topology::set_vertex_sharers(&mut self, s: VertexSharers) -> Result<()>` checks lengths, row order and the own rank (`LengthMismatch`, `IndexOutOfRange`; ADR-0039), stores it, uploads one shared flag per vertex and derives the sharing neighbourhood (every rank sharing a vertex with this one). Without sharers, as in every serial mesh, every vertex is unshared (ADR-0026).

All exchanges use the neighbourhood communicator and touch only process-boundary entities, so the volume is small and the exchange runs on the host. Keys are origin ids, so ownership does not depend on local numbering. For a given input and partition the owners are deterministic.

### Permutation info

One unit per cell computes the cell's orientation word (A.6) from its vertices' origin ids, compared as (hi, lo) pairs, and from the comptime sub-entity tables. The word does not depend on entity creation or on the partition. It is computed at mesh creation for every cell with D_TOP ≥ 2, and the conformance suite checks it against `ndelement::orientation::compute_orientation`.

## 10. Geometry

Geometry is a vector-valued Lagrange field of arbitrary degree, evaluated by device kernels from host-tabulated bases. Manifold orientation is supported for manifold surfaces and curves only.

### Coordinate element and storage

- **Coordinate element:** (cell type, degree p, node family). Each cell block has a geometry block: a geometry dofmap (cells × nodes per cell) into the shared node array, as in DOLFINx. Every block of one cell type has one degree; a mesh may use different degrees for different cell types.
- **Geometry as a field** (Firedrake). Raising the degree after loading (NGSolve's `Curve`) is an interpolation, optionally followed by projection onto a CAD or analytic surface given as a callback.
- **Coordinates relative to an origin.** The origin is the centre of the global bounding box, agreed by an allreduce at mesh creation and kept in f64 on the host. Device kernels see coordinates relative to it. `physical_points`, `read_node`, readers and writers add it back. A submesh keeps its parent's origin (ADR-0039).

### Tabulation and quadrature

- **Tabulation** happens on the host in tetraloma-refcell, in f64. It uses an orthonormal basis (Legendre, Dubiner, or orthonormal rationomials for pyramids) and the generalised Vandermonde matrix. The matrix is solved with tetraloma-refcell's own dense LU with partial pivoting, so the crate needs no linear-algebra dependency.
    - Equispaced points are well conditioned up to about p = 10; above that, GLL points (every cell except pyramids; section 6) are recommended (ADR-0071).
    - Values and reference derivatives are uploaded once per (element, point set) and narrowed to `F`.
    - The pull-back evaluates the same orthonormal bases on the device by recurrence, with `LagrangeElement::coefficients` uploaded once per geometry block; pyramid ζ is clamped to at most 1 − 2^−10 (ADR-0039).
    - Tensor rules (Gauss and `GaussLobatto` on quadrilaterals and hexahedra, triangle × Gauss on prisms, and `Default`/`Gauss` facets on prisms — `Symmetric` fails on quadrilateral facets with `UnsupportedQuadratureType`; ADR-0042, ADR-0081, ADR-0085) keep their 1D (or triangle × 1D) factors; sum-factorised kernels use 1D tabulations and a lexicographic node permutation, uploaded with the tabulation (ADR-0042).
- **Quadrature:** collapsed Gauss–Jacobi rules on triangles, tetrahedra and pyramids. Quadrilaterals and hexahedra use tensor Gauss rules; prisms use a triangle rule times a Gauss interval rule. `QuadratureType` adds symmetric rules on simplices and GLL rules on tensor cells; `PointSet::from_points` and `CellPoints` take points of the caller's choice (section 27) (ADR-0071).
- **Rules for mixed meshes:** a `QuadRule<F, TD>` holds one point set per cell type, and a `FacetQuadRule<F, TD>` holds point sets on each reference facet type.

### Geometric factors

Factors are computed on the device, following MFEM's GeometricFactors. Caching by (rule id, factor flags) is deferred to the first milestone that needs it; until then the methods of Listing B4 return fresh fields (ADR-0012). They are stored in cell chunks (`QuadField`). Factor kernels read the E-vector and vectorize across the cells of a tile (Listing B5).

- **Physical points** X(ξ).
- **Jacobian** J (D_GEO × D_TOP, column-major).
- **det J**, or the pseudo-determinant sqrt(det(J^T J)) when D_TOP < D_GEO; the path is chosen at comptime from the layout.
- **Pseudo-inverse** K = (J^T J)^−1 J^T for every pair; it equals J^−1 in codimension 0.
- **Normals** in codimension 1, with s = −1 if the cell's orientation flag is set and +1 otherwise:
    - D2 in D3: n = s (J0 × J1) / |J0 × J1|;
    - D1 in D2: n = s (J0_y, −J0_x) / |J0|, which points outward for counter-clockwise closed curves.
- **Facet normals** of codimension-0 cells, at facet quadrature points: n = K^T n_ref / |K^T n_ref|, using the reference facet normals from tetraloma-refcell. The points are facet-major, so a cell has Σ_f n_f points (`FacetPointSet`, Listing B4b; ADR-0012).

Each factor family runs one of the strategies direct (M9's fully unrolled kernels), loops (runtime loops over nodes), sum-factorised (quadrilaterals and hexahedra up to p = 20, matching tetraloma-element's Lagrange table, and prisms, on tensor rules; ADR-0082), shared (tabulations or coefficients in shared memory) or cooperative (a group of units per cell, planned by `LaunchPlan::per_group`). tetraloma-geometry's degree policy (`degree-policy.toml`, crate-private) chooses one per family, cell type, degree range, device class (Cpu or Gpu; ADR-0058) and scalar size from the measurements in `docs/perf/high-order.md`; its last range is open-ended and resolves to a strategy known to compile at p = 9–10. `TETRALOMA_GEOM_STRATEGY` (`policy | direct | loops | sumfact | shared | cooperative`, or `<family>=<strategy>,…`) and the hidden `tetraloma_geometry::testing::with_strategy` override it for tests and benchmarks; a strategy that does not apply falls back to loops (ADR-0042, ADR-0082). `Strategy` and the `&str`-based reader of `degree-policy.toml` and `TETRALOMA_*_STRATEGY` stay in tetraloma-geometry as `#[doc(hidden)] pub` items (dependency rule 7), beside the device basis evaluator's `#[cube]` functions, the `shared` staging helpers, the `cooperative` tree helpers, `chunk_pairs_raw`, `PointSet::tabulate_element_weighted` and `cell_points_factors`, so that tetraloma-function (which depends on tetraloma-geometry) uses the same strategies, policy rules, evaluators and chunk/factor helpers (ADR-0071, ADR-0074, ADR-0087).

### Manifold orientation

`orient(rule)` exists for codimension-1 meshes only (surfaces in 3D, curves in 2D). Following review decision Q5, it supports manifold meshes only:

1. **Manifold check.** Every facet (an edge of a surface, a point of a curve) must have at most two cells; otherwise `GridError::NonManifold`.
2. **Parity per interior facet.** Each of the two cells induces a direction on the shared facet: the edge's direction in the cell's boundary cycle combined with the edge's permutation bit, or for curves whether the point is the cell's start or end. The parity is 0 if the two directions are opposite (consistent), 1 otherwise.
3. **Signs by parity label propagation.** The constraint is s_a · s_b = (−1)^parity.
    - Each cell starts with its own origin id as label and parity 0, and repeatedly adopts the smallest label among its neighbours, accumulating parity. Pointer jumping keeps the number of rounds logarithmic on each rank.
    - Between rounds, the (label, parity) of the cells on both sides of every process-boundary facet is exchanged over the facet `IndexMap`, and ghost cells take their owner's; this works in every `GhostMode`. Rounds continue until a global allreduce reports no change. The kernels are Jacobi-style (no atomics) and bind at most four buffers (ADR-0039).
    - Two different parities for the same label give `GridError::NonOrientable` (e.g. a Möbius strip): after convergence, any interior facet whose cells violate the constraint, process-boundary facets included (ADR-0039).
4. **Direction of each component**, from `OrientationRule`:
    - `Outward`: closed components (no boundary facets) are flipped where needed so that the enclosed signed measure (1/D_GEO) ∮ x·n is positive. Open components return `GridError::NeedsReferencePoint`.
    - `AwayFrom(p)` and `Towards(p)`: each component is flipped so that ∫ (x − p)·n has the requested sign. These work for open components too.
    - The sums use Gauss degree 3p (via `tetraloma_refcell::gauss_rule` directly, without `QuadratureType`'s degree-60 cap; ADR-0082), are formed per label on the device, finished in f64 on the host and combined at rank `owner_hash(&[label]) mod P` in rank order; a sum of exactly 0 flips nothing. Existing flags are ignored and overwritten; `orient` creates the facet entities and the (tdim − 1, tdim) connectivity it needs (ADR-0039).
5. **Result.** Flags are written to bit 0 of `CellBlock::flags`.

Boundary submeshes (`boundary()`, `facet_submesh`) need no propagation. Each facet cell is oriented so that its normal agrees with the outward facet normal of its single parent cell: a codimension-1 child sets flag bit 0 where its geometric normal at the facet midpoint has a negative dot product with that outward normal. Children of codimension 2 (the boundary of a surface in 3D, edge submeshes) have no normal, and their flags are 0 (ADR-0039). Tagged interior facets are rejected with `GridError::InteriorFacet`. Non-manifold surfaces and interior-interface submeshes are out of scope.

### Pull-back

Physical-to-reference mapping by Newton iteration, for point location and interpolation between meshes, is part of M9. The Newton kernel is generic over the vector size: lanes that have converged keep their value through arithmetic masks while the others iterate.

- The input is a `BlockFields` of absolute physical points per cell and point, as `physical_points` returns; lanes are consecutive cells of a tile reading the E-vector, and plans use `KernelKind::PullBack` with `max_vector` equal to the tile.
- Iteration starts at the reference cell's vertex centroid with Δ = K(ξ)(x − X(ξ)), K the pseudo-inverse (Newton in codimension 0, Gauss–Newton otherwise). Each iterate is clamped to [−0.1, 1.1]^TD, the reference cell's box (every reference cell lies in [0, 1]^TD) widened by 0.1, while the freeze test and `last_step` use the unclamped step; a point whose preimage lies outside that box does not converge (ADR-0046). A lane freezes through a lane select once |Δ|∞ ≤ tolerance. The loop always runs `max_iterations`, with no early exit; non-convergence shows in `last_step`.
- Results are bitwise identical across vector sizes on the CPU backend and agree to 10^−12 (f64) and 10^−5 (f32) on GPUs (ADR-0039).
- The pull-back runs the same strategies. On quadrilaterals and hexahedra, the sum-factorised pull-back forms each cell's coefficients over the tensor Legendre basis once, a = (C₁′ ⊗ C₁′ ⊗ C₁′)x by sum factorisation, then evaluates the 1D Legendre polynomials at ξ by their recurrences and contracts a one dimension at a time; prisms use C′_tri ⊗ C₁′ with the Dubiner set (ADR-0042, ADR-0049).

## 11. Distributed mesh model

Cells are partitioned without overlap, and each rank also holds a configurable ghost layer: `GhostMode::None`, `SharedFacet` or `SharedVertex { layers }`. Every cell block, entity block and the vertex and node sets carry an IndexMap in the DOLFINx sense. Serial meshes use the same code with `Serial`, whose IndexMaps have no ghosts.

### Communicators, IndexMap and Scatterer

**Listing S2c — communicators (tetraloma-comm) and ownership / halo exchange (tetraloma-parallel) (ADR-0074)**

```rust
// --- tetraloma-comm (host-only, no CubeCL dependency; ADR-0074) ---

/// Errors of tetraloma-comm: TooLarge, LengthMismatch { expected, found },
/// IndexOutOfRange { index, len }, MessageTooLarge { count }, RemoteFailure { rank }.
#[non_exhaustive]
#[derive(Debug, Clone)]
pub enum CommError { /* the 5 variants above */ }
pub type Result<T, E = CommError> = core::result::Result<T, E>;

/// Sum, min or max. Re-exported by tetraloma-device and tetraloma-parallel (ADR-0074).
#[derive(Clone, Copy, Debug)] pub enum ReduceOp { Sum, Min, Max }

/// Object-safe communicator interface used by IndexMap, Scatterer and partitioners.
pub trait CommDyn: 'static {
    fn rank(&self) -> usize;
    fn size(&self) -> usize;
    fn barrier(&self);
    /// In-place all-reduce of `buf`, read as elements of `dtype`.
    fn all_reduce_bytes(&self, buf: &mut [u8], dtype: DType, op: ReduceOp);
    /// In-place exclusive scan; rank 0 receives the identity of `op` (0, MAX, MIN; finite for
    /// floats, ADR-0011).
    fn exscan_bytes(&self, buf: &mut [u8], dtype: DType, op: ReduceOp);
    /// Variable all-to-all; counts in elements.
    fn all_to_all_v_bytes(&self, send: &[u8], send_counts: &[usize],
                          recv: &mut [u8], recv_counts: &[usize], dtype: DType) -> Result<()>;
    /// Neighbourhood variant on a distributed-graph communicator.
    fn neighbour_all_to_all_v_bytes(&self, nb: &Neighbourhood, send: &[u8], send_counts: &[usize],
                                    recv: &mut [u8], recv_counts: &[usize], dtype: DType) -> Result<()>;
    /// Raw handle for PT-Scotch and ParMETIS. The default is None, which Serial and
    /// communicators without MPI keep; Mpi returns its communicator (ADR-0078).
    #[cfg(feature = "mpi")]
    fn raw(&self) -> Option<mpi::ffi::MPI_Comm> { None }
    /// Cheap clone that refers to the same communicator (for Mpi an Rc clone, not
    /// MPI_Comm_dup), so a Neighbourhood can hold it (ADR-0026).
    fn duplicate(&self) -> Rc<dyn CommDyn>;
}

/// The communicator stored in a Mesh. Not required to be Send or Sync.
pub trait Comm: CommDyn + Clone {}
impl<T: CommDyn + Clone> Comm for T {}

/// Typed helpers on any communicator, including &dyn CommDyn.
pub trait CommExt {
    fn sum<T: CommScalar>(&self, x: T) -> T;
    fn max<T: CommScalar>(&self, x: T) -> T;
    fn exscan_sum<T: CommScalar>(&self, x: T) -> T;
    // M6 (ADR-0026):
    fn min<T: CommScalar>(&self, x: T) -> T;
    fn all_gather<T: CommScalar>(&self, x: T) -> Vec<T>;
    /// Exchanges the counts first; returns the received values and counts.
    fn all_to_all_v<T: CommScalar>(&self, send: &[T], send_counts: &[usize])
        -> Result<(Vec<T>, Vec<usize>)>;
    fn neighbour_all_to_all_v<T: CommScalar>(&self, nb: &Neighbourhood, send: &[T],
                                             send_counts: &[usize]) -> Result<(Vec<T>, Vec<usize>)>;
}
impl<C: CommDyn + ?Sized> CommExt for C { /* through the byte-level methods of CommDyn */ }

#[derive(Clone, Copy, Debug)] pub enum DType { I32, I64, U32, U64, F32, F64 }
pub trait CommScalar: bytemuck::Pod { const DTYPE: DType; }   // i32, i64, u32, u64, f32, f64

#[derive(Clone, Copy, Debug, Default)] pub struct Serial;      // no-op collectives
#[cfg(feature = "mpi")]
#[derive(Clone)] pub struct Mpi(Rc<mpi::topology::SimpleCommunicator>); // deliberately not Send
#[cfg(feature = "mpi")]
impl Mpi {
    pub fn world(universe: &mpi::environment::Universe) -> Mpi;
    pub fn new(comm: mpi::topology::SimpleCommunicator) -> Mpi;
}

/// Source and destination ranks of a distributed-graph communicator. Opaque; Serial accepts
/// only the empty one. Holds the parent communicator (Option<Rc<dyn CommDyn>>, None when empty)
/// and, under `mpi`, the graph communicator (ADR-0026).
pub struct Neighbourhood { /* sources, destinations, parent communicator, graph communicator (mpi) */ }
impl Neighbourhood {
    pub fn empty() -> Self;
    /// Collective. With comm.raw() = Some, creates the graph communicator by
    /// MPI_Dist_graph_create_adjacent (unweighted, reorder = 0); otherwise keeps the rank lists.
    pub fn new(comm: &dyn CommDyn, sources: Vec<usize>, destinations: Vec<usize>) -> Result<Self>;
    pub fn sources(&self) -> &[usize];
    pub fn destinations(&self) -> &[usize];
}

/// Owner and rendezvous hash: a SplitMix64 fold over the words (see "Ownership of vertices
/// and entities"; ADR-0026).
pub fn owner_hash(key: &[i64]) -> u64;

/// Index of this rank's GPU on its node: the rank within the node (MPI_Comm_split_type with
/// MPI_COMM_TYPE_SHARED where comm.raw() is Some, otherwise comm.rank()). Collective. Re-exported
/// in tetraloma::prelude (ADR-0060).
pub fn local_gpu_index(comm: &dyn CommDyn) -> usize;

// --- tetraloma-parallel (re-exports all public items of tetraloma-comm except Result; ADR-0074) ---

/// The twelve variants of CommError ∪ DeviceError (ADR-0098, ADR-0110)
/// (TooLarge, AllocationTooLarge, UnsupportedPrecision, LengthMismatch, Server(ServerError),
/// IndexOutOfRange, MessageTooLarge, RemoteFailure, BackendMismatch,
/// UnsupportedBackend(&'static str), and from M27 ConflictingAccess and Bridge(String)),
/// with From<CommError>, From<DeviceError>
/// and From<ServerError> (ADR-0074).
#[non_exhaustive]
#[derive(Debug, Clone)]
pub enum ParallelError { /* ... */ }
pub type Result<T, E = ParallelError> = core::result::Result<T, E>;
pub use tetraloma_comm::{
    Comm, CommDyn, CommError, CommExt, CommScalar, DType, Neighbourhood, ReduceOp, Serial,
    local_gpu_index, owner_hash,
};
#[cfg(feature = "mpi")]
pub use tetraloma_comm::Mpi;

pub struct IndexMap {
    owned_range: (i64, i64),          // global indices [begin, end) owned by this rank
    ghosts: Vec<i64>,                 // global index of each ghost (host)
    ghost_owners: Vec<i32>,           // owning rank of each ghost (host)
    size_global: i64,
    neighbourhood: Neighbourhood,     // source and destination ranks + distributed-graph communicator
    device: OnceCell<SharedIndices>,  // device-side send and receive lists, built on first use
}

impl IndexMap {
    /// Without ghosts: owned range from exscan_sum of num_owned, size from sum; an i64
    /// overflow gives TooLarge.
    pub fn new(comm: &dyn CommDyn, num_owned: usize) -> Result<IndexMap>;
    /// Collective. Ghosts request their indices from their owners, which range-check them
    /// (IndexOutOfRange, agreed); destinations by all_to_all_v; forward and transposed reverse
    /// neighbourhoods; send lists ordered by (neighbour rank, ghost position on the receiver).
    pub fn with_ghosts(comm: &dyn CommDyn, num_owned: usize, ghosts: Vec<i64>,
                       ghost_owners: Vec<i32>) -> Result<IndexMap>;
    pub fn owned_range(&self) -> (i64, i64);
    pub fn ghosts(&self) -> &[i64];
    pub fn ghost_owners(&self) -> &[i32];
    pub fn num_owned(&self) -> usize;
    pub fn num_ghosts(&self) -> usize;
    pub fn num_local(&self) -> usize;   // owned + ghosts
    pub fn size_global(&self) -> i64;
    pub fn scatterer(&self, client: &Client, block_size: usize) -> Result<Scatterer>;
}
/// Shares the neighbourhoods; the device cache is not copied (ADR-0026).
impl Clone for IndexMap { /* ... */ }

pub struct Scatterer {
    send_idx: DeviceBuffer<u32>,      // owned local indices to pack, grouped by neighbour
    recv_idx: DeviceBuffer<u32>,      // ghost local indices to unpack
    targets: DeviceBuffer<u32>,       // reverse: distinct owned indices that receive contributions
    rev_segments: DeviceBuffer<u32>,  // reverse: segment offsets, one segment per target
    rev_own: DeviceBuffer<u32>,       // reverse: buffer index of each target's own value
    rev_received: DeviceBuffer<u32>,  // reverse: buffer index of each received value
    rev_first: DeviceBuffer<u32>,     // reverse (Insert): first contribution of each target
    buffers: /* per scalar type */,   // device and host buffers reused across calls (ADR-0059)
    send_counts: Vec<usize>,
    recv_counts: Vec<usize>,
    block_size: usize,
    transport: Transport,             // HostStaged | GpuAware
}

impl Scatterer {
    /// owner -> ghosts (insert). T is moved as u32 words; size_of::<T>() must be a multiple of 4.
    pub fn forward<T: CubeElement>(&self, x: &mut DeviceBuffer<T>) -> Result<()>;
    /// ghosts -> owner by a segmented reduce: deterministic and free of atomics.
    /// ReverseOp::Insert takes the contribution of the lowest neighbour rank.
    pub fn reverse<T: ScatterNumeric>(&self, x: &mut DeviceBuffer<T>, op: ReverseOp) -> Result<()>;
    pub fn transport(&self) -> Transport;
}

/// Add, Min and Max combine the owner's value with every ghost contribution in a fixed order;
/// Insert replaces it by the lowest neighbour rank's contribution (unchanged without any).
/// Ghost values are unchanged by reverse; empty segments use the ADR-0011 identities (ADR-0026).
#[derive(Clone, Copy, Debug, PartialEq, Eq)] pub enum ReverseOp { Add, Min, Max, Insert }
pub trait ScatterNumeric: DeviceScalar {}                      // f32, f64, i32, u32
/// HostStaged is the only transport; GpuAware is reserved (ADR-0026, ADR-0059).
#[derive(Clone, Copy, Debug, PartialEq, Eq)] pub enum Transport { HostStaged, GpuAware }
```

`ScatterNumeric` is implemented for f32, f64, i32 and u32. `reverse` checks device support for T (`UnsupportedPrecision`); `forward` moves u32 words and works for every `ScatterNumeric` type on every device (ADR-0028). `IndexMap::send_lists` and `recv_lists` are hidden, read-only test accessors and not part of the stable API (ADR-0028). The reverse segments are built once, when the scatterer is created, so every reverse exchange is a placement by `unpack` followed by a segmented reduce in a fixed order (`Insert`: a gather by `rev_first`; ADR-0064). `Scatterer` exchanges through the communicator its `Neighbourhood` holds, and every device step is a tetraloma-device primitive: `forward` is `pack`, `to_host`, the neighbourhood exchange, `write_host` and `unpack`; `reverse` packs and exchanges the ghost values, uploads only the received values, places the targets' own values and the received values in the reduce's order by `unpack` (each segment the owner's value, then its contributions by neighbour rank and ghost position), reduces over `rev_segments` and unpacks the result to the targets; on the Cpu class each step waits for the previous one (ADR-0026, ADR-0059, ADR-0061).

### Transports

- **HostStaged** (default, every backend): a pack kernel fills the send buffer, `Client::read_one` copies it to the host, and the data moves by a neighbourhood all-to-all-v. `DeviceBuffer::write_host` (`Client::write`) then uploads the receive buffer and an unpack kernel scatters it. This is the one host–device copy allowed on a library hot path. On CUDA and HIP the received data is uploaded through CubeCL's pinned staging (`Client::staging`, one staging buffer per upload: CubeCL 0.11 has no pinned buffer a caller keeps; the other runtimes have no pinned staging; C23). Each scatterer reuses its device and host buffers across calls, and `reverse` uploads only the received values (ADR-0059, ADR-0064).
- **GpuAware** (CUDA, feature `gpu-aware-cuda`; HIP later as `gpu-aware-hip`): deferred (ADR-0059); the design below is kept for a later milestone, and no scatterer chooses it. Device pointers are handed to a CUDA-aware MPI, using `Client::get_resource` as in Listing S2b. Keep CubeCL's CUDA allocator at its default, `CudaAllocator::Sync`; the stream-ordered `Async` pool may not work with CUDA IPC in MPI libraries.
- **CubeCL collectives:** `Client::all_reduce` and `Client::to_client` (both take `&mut self`) move data between GPUs of one process when `has_device_transport()` is true. They are not used in the one-GPU-per-rank model.

**Listing S2b — GPU-aware path (tetraloma-device, feature `gpu-aware-cuda`; deferred, ADR-0059)**

```rust
// cubecl re-exports the Runtime trait only under cubecl::__private, so depend on
// cubecl-runtime at the pin of section 2 (ADR-0109). This is the one place outside the launch API that uses runtime types.
use cubecl::{cuda::CudaRuntime, future::block_on, prelude::*};
use cubecl::server::{Handle, ServerError};
use cubecl_runtime::runtime::Runtime;

type CudaServer = <CudaRuntime as Runtime>::Server;   // not exported by name

pub struct PinnedDevicePtr<Pin> {
    pub ptr: u64,                     // CUdeviceptr, already offset to the handle start
    pub bytes: u64,                   // size of the handle's region
    _pin: Pin,                        // the allocation is neither freed nor moved while held
}

pub fn device_ptr(client: &Client, h: &Handle) -> Result<PinnedDevicePtr<impl Send>, ServerError> {
    block_on(client.sync())?;         // producer kernels must finish before MPI reads
    let res = client.get_resource::<CudaServer>(h.clone())?;
    let (ptr, bytes) = (res.resource().ptr, res.resource().size);
    Ok(PinnedDevicePtr { ptr, bytes, _pin: res })
}
// MPI_Isend / MPI_Irecv on ptr; complete the request before any kernel reads the buffer.
```

### MPI bindings

- `mpi` (rsmpi) 0.8.2 provides initialisation, communicators and the basic collectives.
- rsmpi has no distributed-graph communicators or neighbourhood collectives. tetraloma-comm therefore wraps `MPI_Dist_graph_create_adjacent`, `MPI_Neighbor_alltoallv` and `MPI_Comm_split_type` from `mpi::ffi` in safe functions, each with a SAFETY comment (ADR-0074).
- Counts above `i32::MAX` return `CommError::MessageTooLarge` (converting to `GridError::MessageTooLarge`) (ADR-0074).
- `Mpi` wraps the communicator in an `Rc`. Under Open MPI, `MPI_Comm` is a pointer, so the communicator is not `Send` anyway; with `Rc` the behaviour is the same under every MPI implementation. CI tests both MPICH and Open MPI.

### Parallel creation pipeline

Locality ordering happens before any numbering, so global numbers are assigned once; it is chosen by `CellOrdering`, default `Input` (ADR-0026). Each stage is a pure function from documented inputs to documented outputs, so it can be tested in isolation and handed to an implementation agent one stage at a time.

| Stage | Where | What | Output |
| --- | --- | --- | --- |
| 1 Read | host, all ranks | Builder chunks (`MeshBuilder::build_on`) or file chunks: for files, rank r gets cells [rN/P, (r+1)N/P) with origin ids, types and tags, and an independent chunk of nodes (origin node ids and coordinates); for ASCII files, rank 0 reads and scatters. Cells reference nodes by origin id; global duplicate checks and cell-tag matching by rendezvous (ADR-0026). Binary files are scanned by block headers and read in byte-range chunks; ASCII files and files with serendipity elements are read on rank 0 and scattered in the same chunks (ADR-0035). | cell chunk, node chunk |
| 2 Dual graph | host + MPI | Facet keys (sorted origin vertex ids) are hashed to ranks and matched; cells are adjacent if they share a facet (M6; vertex weights from M7: the Lagrange node count of the cell's type and degree; ADR-0026, ADR-0029). | distributed CSR graph (vtxdist, xadj, adjncy) |
| 3 Partition | host, or the ranks' devices with `DeviceMultilevel` (section 34; ADR-0086) | `Partitioner` trait; vertex weights from the cost model by cell type and degree (ADR-0029). Skipped when Block honours a file's partition data (ADR-0035). | destination rank per cell |
| 4 Migrate | MPI all-to-all-v | Send cells with origin ids and tags to their destination. | owned cells per rank |
| 5 Ghost cells | host + MPI | Cells sharing a vertex or facet with another rank's cells, per GhostMode. | ghost cells with owner ranks |
| 6 Fetch nodes | MPI | Fetch the coordinates of all nodes of owned and ghost cells, by origin node id, from the rendezvous directory `owner_hash(id) mod P` (ADR-0026). A cell node id that no rank posted is `IndexOutOfRange { index: id, len: global node count }` (`usize::MAX` for a negative id; ADR-0028). | node coordinates by origin id |
| 7 Order cells | host | Owned cells in `CellOrdering`: input order (default), Hilbert curve of their centroids, or reverse Cuthill–McKee; ghost cells after, ordered by (owner rank, origin id) (ADR-0026). | local cell order |
| 8 Number | host + MPI | Sharer sets; owners chosen by hash of origin id among owned-cell sharers. Local numbering is owned-first, with vertices and nodes in order of first touching cell; ghosts by (owner rank, global index) (ADR-0026). Global numbering by exclusive scan; ghost numbers come from owners. | cell, vertex and node IndexMaps; local cell-to-vertex arrays and dofmaps |
| 9 Upload | device | Upload cells, dofmaps, nodes (relative to the global origin) and origin ids; compute permutation info. | device-resident mesh |
| 10 Entities | device + small MPI | On demand: sort-based entity creation and boundary ownership exchange. | entity IndexMaps, connectivity |

## 12. Partitioning

Every supported backend partitions the distributed dual graph, so the `Partitioner` trait takes a graph only. PT-Scotch is the production default. The CI default is the built-in block partitioner for pipeline tests, plus vendored METIS on rank 0 for partition-quality tests.

tetraloma's own partitioners need no library: `Multilevel` on the host (section 33) and `DeviceMultilevel` on the devices (section 34) (ADR-0086).

**Listing S3 — partitioner interface (tetraloma-partition)**

```rust
pub struct DistGraph {
    pub vtxdist: Vec<i64>,            // len = nranks + 1 (ParMETIS / PT-Scotch convention)
    pub xadj: Vec<i64>,
    pub adjncy: Vec<i64>,             // global cell ids
    pub vwgt: Option<Vec<i64>>,       // cost model per (cell type, degree)
}

/// Errors of tetraloma-partition: PartitionerFailed { name, code }, NeedsMpiCommunicator(&'static str),
/// plus the five CommError variants (TooLarge, LengthMismatch, IndexOutOfRange, MessageTooLarge,
/// RemoteFailure), with From<CommError>. All seven remain GridError variants; tetraloma converts
/// PartitionError to GridError via a crate-private helper function where Partitioner::partition is
/// called (ADR-0074, ADR-0075). tetraloma re-exports PartitionError (ADR-0075).
/// `PartitionerFailed` codes −4, −5 and −6 are `DeviceMultilevel`'s (section 34; ADR-0086).
#[non_exhaustive]
#[derive(Debug, Clone)]
pub enum PartitionError { /* ... */ }
pub type Result<T, E = PartitionError> = core::result::Result<T, E>;

pub trait Partitioner {
    fn name(&self) -> &str;
    /// Destination rank of every local graph vertex (cell).
    fn partition(&self, comm: &dyn CommDyn, g: &DistGraph, nparts: usize) -> Result<Vec<i32>>;
}

/// Built-in block partitioner: global graph vertex i goes to rank ⌊i · nparts / N⌋, with
/// N = vtxdist[nranks] (ADR-0026).
#[derive(Clone, Copy, Debug, Default)] pub struct Block;
impl Partitioner for Block { /* ... */ }

// tetraloma's own multilevel partitioners (ADR-0086): Multilevel (Listing G1, this crate) and
// DeviceMultilevel (Listing G2, tetraloma-graph).

// External partitioners, each behind its feature (ADR-0029); Metis and Scotch run on rank 0.
#[cfg(feature = "ptscotch")] #[derive(Clone, Copy, Debug, Default)] pub struct PtScotch { /* seed */ }
#[cfg(feature = "parmetis")] #[derive(Clone, Copy, Debug, Default)] pub struct ParMetis { /* seed */ }
#[cfg(feature = "metis")]    #[derive(Clone, Copy, Debug, Default)] pub struct Metis    { /* seed */ }
#[cfg(feature = "scotch")]   #[derive(Clone, Copy, Debug, Default)] pub struct Scotch   { /* seed */ }
impl PtScotch { pub fn seed(self, seed: u32) -> Self; }   // likewise ParMetis, Metis, Scotch; default 0
impl Partitioner for PtScotch { /* ... */ }              // name(): "ptscotch", "parmetis", "metis", "scotch"

// tetraloma: the graph `build_on` gives the partitioner (stages 1–2), a hidden test accessor:
// #[doc(hidden)] pub fn MeshBuilder::dual_graph_on<C: Comm>(self, comm: C) -> Result<DistGraph>;
```

| Backend | Integration | Feature | Role |
| --- | --- | --- | --- |
| Block | built in | – | CI default for pipeline tests. Also honours partition data stored in Gmsh files whose partition count equals the rank count (ADR-0035). |
| Multilevel | built in (section 33) | – | Rank-0 partitioner without a library; small and medium meshes (ADR-0086) |
| DeviceMultilevel | tetraloma-graph (section 34) | – | Partitioner on the ranks' devices, distributed above 2^22 cells (ADR-0086) |
| METIS on rank 0 | `metis` crate with its `vendored` feature, which builds METIS from source | `metis` | CI default for partition-quality tests; small and medium meshes; not together with `parmetis` (ADR-0033) |
| PT-Scotch | Scotch 7.0.x (context API; verified 7.0.4 and 7.0.14; 7.0.18 is not deterministic, ADR-0034); own `ptscotch-sys` (bindgen of `ptscotch.h`, `SCOTCH_Num` width probed at build time) plus a safe wrapper; the existing `scotch-sys` binds only `scotch.h`; feature `mpi` of ptscotch-sys; libraries from `SCOTCH_DIR` or the system paths | `ptscotch` | production default; tested in its own CI job on an image with a known PT-Scotch build |
| Scotch on rank 0 | `scotch` crate, plus `scotch-sys` for the seed and strategy | `scotch` | rank-0 alternative; the reference edge cut in M7 |
| ParMETIS | own `parmetis-sys` (no crate exists; `idx_t` and `real_t` widths probed at build time); feature `mpi` of parmetis-sys; libraries from `PARMETIS_DIR`, `METIS_DIR` or the system paths | `parmetis` | optional; check the licence terms before redistributing binaries; not together with `metis` (ADR-0033) |

- **Rank-0 partitioners** gather the graph on rank 0, partition it and scatter the destinations, through `all_to_all_v`. Rank 0 then needs memory for the whole graph, which limits them to meshes of about 10^7 cells. `Multilevel` is one of them, and `DeviceMultilevel` gathers its levels of at most 2^22 vertices in the same way (ADR-0086).
- **Default choice** for distributed reads: PT-Scotch when the `ptscotch` feature is enabled and the communicator has an MPI handle, otherwise METIS on rank 0 when `metis` is enabled, otherwise Block with a warning (ADR-0035). Serial meshes need no partitioner. The native partitioners are used only when passed to the builder or reader (ADR-0086).
- **Reproducibility:** PT-Scotch and Scotch on rank 0 run each call in a `SCOTCH_Context` with `SCOTCH_OPTIONNUMDETERMINISTIC` set and a private random generator seeded with the fixed seed (`SCOTCH_contextRandomSeed`, then `SCOTCH_contextRandomReset`), under a process-wide mutex; threaded Scotch builds are otherwise not deterministic (ADR-0031). Scotch 7.0.18's threaded build is not deterministic even in this context; the verified versions are listed in the backend table (ADR-0034). METIS uses `METIS_OPTION_SEED` under the same mutex; ParMETIS takes the seed in `options`. Results are reproducible for a fixed number of ranks only. `Multilevel` and `DeviceMultilevel` hold no process-wide state and take no mutex; sections 33 and 34 state what fixes their results (ADR-0086).
- **Checks and balance:** every external partitioner validates the graph (ranges, self-loops, symmetry, non-negative weights, totals within the library's index type) before calling the library, returns zeros for one part, and targets 3% imbalance. PT-Scotch builds with `SCOTCH_PTHREAD_MPI` remain unsupported. From M24 the rank requests `Threading::Funneled`, keeps MPI on the initializing thread and limits native work to one worker if MPI supplies only `Single` (ADR-0098). ParMETIS needs every rank to hold a vertex (ADR-0029). The native partitioners run the same checks and target the same 3% (ADR-0086).

## 13. Import and export

tetraloma has its own Gmsh MSH 4.1 reader and writer, a VTU/PVTU writer, and a VTKHDF writer. Node orderings are generated from each format's documented rules and checked against fixtures.

### Gmsh MSH 4.1

- **Own reader and writer.** The mshio crate parses only Entities, Nodes and Elements, reads only MSH 4.1 and cannot write. It is a test oracle, not the implementation. tetraloma-io parses and writes files through a host model (`MshFile`, `GmshMesh`); `tetraloma::gmsh` builds and downloads meshes (ADR-0022). mshio 0.4.2 gives the 18-node prism 28 nodes, so it cannot read files that contain one (ADR-0023).
- **Sections:** $MeshFormat, $PhysicalNames, $Entities, $Nodes and $Elements, optionally $PartitionedEntities and $Periodic. $Periodic is stored but applied only in a later milestone, outside this roadmap. Both ASCII and binary are supported, in either byte order (binary marker), and the data-size field gives the width of `size_t`.
- **Element types** come from a generated table (A.7): complete Lagrange elements at the listed orders, including pyramids 118–124. Serendipity types 16–19 are upgraded to complete Lagrange on read, by evaluating the serendipity map at the missing nodes (8 → 9, 20 → 27, 15 → 18, 13 → 14). Other incomplete types are rejected.
- **Mesh content.** D_TOP is the highest element dimension in the file, and elements of that dimension form the mesh. Lower-dimensional elements become MeshTags:
    - their sorted corner-node tags (origin ids) form keys;
    - after `create_entities(d)`, the corner-node tags are mapped to local vertex indices, and the keys are matched against the mesh's entities of that dimension by a device sort and merge (`Topology::match_entities`; distributed: keys hashed to ranks);
    - points match vertices;
    - an element that matches no entity returns `GridError::UnmatchedTagElement`;
    - cell blocks are in `CellType` order, with cells in file order within a block; one cell type in two degrees in D_TOP returns `GridError::DuplicateCellBlock`, and a file without elements of dimension ≥ 1 returns `GridError::Parse` (ADR-0022).
- **Tags.** Physical groups become MeshTags per dimension, and the name table is preserved (name → (dimension, value)). Elementary entity tags are kept as secondary tags. An element may be in several physical groups; a name may be used in several dimensions.
- **Geometric dimension.** The caller may fix D_GEO (`GmshOptions::gdim`). Otherwise it is inferred from a global allreduce over all nodes, relative to the bounding-box diameter L:
    - D_GEO = 3 if any |z| > 10^−12 L;
    - else 2 if any |y| > 10^−12 L;
    - else 1;
    - never below D_TOP. Gmsh always writes three coordinates.
    - The reduction covers all nodes of the file. A fixed `gdim` must be 1–3, at least D_TOP and at least the inferred D_GEO; otherwise `GridError::DimensionMismatch` (ADR-0022).
- **Origin ids** are the node tags, and the element tags for cells. Duplicates return `GridError::DuplicateOriginId`. Tags must be ≥ 1. The writer writes vertex origin ids as node tags, numbers the other nodes after the largest vertex id, and shifts tags below 1 (ADR-0022).
- **Writer** (ADR-0022):
    - tag elements are linear, with their corner nodes from `EntityBlock::vertices` in canonical A.6 orientation, so the file's original boundary orientation is not kept;
    - element tags are the cell origin ids, and tag elements are numbered after the largest cell id; if any node or element tag would be below 1, all tags of that kind are shifted by one constant so that the smallest is 1;
    - one node block, in the first D_TOP entity; `$Entities` is rebuilt from the elementary tags, one entity per (elementary tag, set of physical tags), with a bounding box from its nodes, point coordinates for dimension 0, and empty boundary lists; a mesh without tags gets one entity with tag 1;
    - three coordinates per node; binary is always little-endian with an 8-byte `size_t`.
- **Serendipity nodes** (ADR-0022). `tetraloma_refcell::serendipity_upgrade` gives the weights of the missing complete-P2 nodes from Gmsh's serendipity map. An added face-centre node is created once per face, keyed by the face's sorted corner node tags; it reuses the node of a complete-P2 neighbour where there is one, and otherwise takes a fresh tag above the file's largest node tag, in order of first use.
- **Parallel read.** Binary files are read in byte-range chunks per rank. Block headers are scanned first, since records within a block have a fixed size and offsets are therefore computable. ASCII files are read on rank 0 and scattered. Files with serendipity elements are also read on rank 0. Errors keep their serial form (`UnmatchedTagElement` names the Gmsh element tag). Elementary tags travel with their cells and entities like physical tags (ADR-0035).
- **Parallel write:** gather to rank 0, or one partitioned file per rank with $PartitionedEntities. `GmshWriter::partitioned(true)` writes `<stem>_<rank+1>.msh`; non-vertex node tags and tag-element tags are numbered globally, so that every file and the gathered file agree, and one rank gives the serial numbering (ADR-0035).
- **Precision.** Reading into an f32 mesh narrows coordinates and logs one warning per file (`log::warn!`).

### VTK

- **VTU** (XML with `version="2.2"`, appended raw or base64 binary, optional zlib). Cells are written as linear cells (1, 3, 5, 9, 10, 12, 13, 14) or, for p ≥ 2, Lagrange cells (68–73).
    - The version matters: VTK renumbers higher-order hexahedra in files with a version below 2.1 (`vtkUpdateCellsV8toV9`), and tetraloma writes the VTK 9 ordering.
    - Degree is inferred from the point count for isotropic cells.
    - tetraloma-io holds the file model (`VtuFile`), the cell-type table, the writer and `parse_vtu`; `tetraloma::vtk::VtkWriter` downloads meshes. Points are all geometry nodes (Float64, or Float32 for f32 meshes), also for linear output. zlib through `flate2` (`rust_backend`) (ADR-0024).
- **High-order pyramids** are written as vertices only (VTK type 14) with one warning per file (`log::warn!`). A subdivided output mesh is a possible later option (ADR-0024). VTK's type 74 (`VTK_LAGRANGE_PYRAMID`) is a placeholder, and DOLFINx's writer also refuses pyramids with more than five nodes.
- **PVTU** for parallel runs: one piece per rank plus the parallel header. Ghost cells carry a `vtkGhostType` cell array (value 1 = duplicate cell) so that ParaView hides them. `vtkGhostType` is written with more than one rank; the header's `GhostLevel` is 1 if any rank has ghost cells (ADR-0035).
- **VTKHDF** (feature `hdf5`) through hdf5-metno with its `mpio` feature for parallel HDF5: a single file with per-rank offsets, the same cell types and the same ghost array. `VtkWriter::vtkhdf`; one partition per rank with the PVTU piece's arrays; collective through `mpio` with an MPI communicator, otherwise gathered to rank 0; no compression (ADR-0035).
- **VTU reading** (`parse_vtu`, file level; linear and Lagrange) has lower priority and is used for round-trip tests and the VTK-written fixtures; no mesh is built from a VTU (ADR-0024).
- **Test oracles:** VTK's own Python reader (pinned VTK ≥ 9.2) checks what ParaView will show. meshio checks the raw arrays of the inline-base64 files (with and without zlib); it writes version 0.1 and applies no conversion. meshio 5.3.5 accepts only versions 0.1 and 1.0, so the oracle hands it a copy whose version attribute reads 1.0. Its appended-data decoder fails on VTK's own appended files under CPython ≥ 3.13, so appended files are checked through base64 twins (ADR-0025). Pinned at `vtk==9.7.1` and `meshio==5.3.5`. `vtkIntegrateAttributes` integrates Lagrange cells piecewise linearly (VTK 9.7, both strategies), so it is exact only on affine cells; curved cells are checked through `EvaluateLocation`. A missing interpreter fails the test unless `TETRALOMA_SKIP_PYTHON=1` (ADR-0024). VTKHDF files are compared with the PVTU through VTK's `vtkHDFReader` (ADR-0035).

### High-order node orderings

- **Generated, not hand-written.** Each format's ordering is generated from its documented recursive rule, the reference points are computed, and the permutation to the internal layout is derived by coordinate matching.
    - Gmsh: vertices, then edge interiors, then face interiors recursively as lower-order elements, then the volume interior.
    - VTK: vertices, edges and faces with VTK's own edge directions, then the interior; VTK triangle cells and tetrahedron faces and interiors are recursive; quadrilateral, hexahedron and wedge faces and interiors, including the wedge's triangular faces and triangle layers, are lexicographic.
- **Direction convention (A.9):** entry k of a map is the internal index of the file's k-th node, `internal[map[k]] = file[k]`. DOLFINx's arrays use the same direction even though its docstring states the inverse. DOLFINx's triangle and tetrahedron arrays use Basix numbering; convert them with A.11.
- **Checks:**
    - reproduce A.9 for p ≤ 2;
    - reproduce DOLFINx's Gmsh P3 tables: the 20-node tetrahedron after A.11 conversion, and the 16-node quadrilateral, 64-node hexahedron, 40-node prism and 30-node pyramid unchanged;
    - agree with files written by a pinned Gmsh version;
    - check VTK prisms at p = 3, 5 and 6 against VTK-written fixtures, since DOLFINx has no VTK wedge map above p = 2 and the wedge's triangular faces first differ from the recursive order at p = 5 (one level of recursion) and p = 6 (two levels).

## 14. User documentation

Users learn tetraloma from a book and from API documentation written for them, published together on one site. This design and the other developer documents are not part of it (ADR-0067).

- **Location.** The book's sources are in `docs/user/` (mdBook root: `book.toml`, `src/SUMMARY.md`, `src/**/*.md`, `src/figures/*.svg`). The developer documents stay where they are (`docs/design.md`, `docs/adr/`, `docs/plans/`, `docs/perf/`, …); `docs/README.md` says which is which.
- **Site.** One site at `https://tetracl.github.io/tetraloma/`: the book at `/`, and at `/api/` the rustdoc of the thirteen published library crates (tetraloma, tetraloma-dims, tetraloma-refcell, tetraloma-comm, tetraloma-device, tetraloma-parallel, tetraloma-topology, tetraloma-geometry, tetraloma-partition, tetraloma-graph, tetraloma-io, tetraloma-element, tetraloma-function) (ADR-0071, ADR-0074, ADR-0086).
    - The API is built with `cargo doc --no-deps` and one `-p` per crate, with the features `tetraloma/mpi,tetraloma/hdf5,tetraloma/scotch,tetraloma/ptscotch,tetraloma/metis` and, from M27.T2, `tetraloma/tetrabridge` (ADR-0110), into an empty output directory. No unpublished crate and no test-support feature (`testing`, `bench`) is built into the site.
    - `ParMetis` is not on the site (`metis` and `parmetis` are exclusive, ADR-0033); the book's features chapter describes it, and the checks audit it in a second run with `parmetis`.
    - A CI job builds the site on every push to a branch, except one that changes only process documents, and on `main` when the site's sources change; it deploys the site to GitHub Pages from `main` (ADR-0103). Until the first crates.io release the site documents `main`; per-release copies under `/vX.Y/` start with that release (a later decision).
    - docs.rs shows the default-feature API and links to the site.
- **Tools.** mdBook and the `mdbook-katex` preprocessor at a pinned, tested pair of versions (same mdBook major version), installed with `cargo install --locked` by `scripts/install-doc-tools.sh`.
    - Maths in the book is LaTeX between `$…$` and `$$…$$`, rendered at build time; the KaTeX stylesheet and fonts are served from the site, not from a CDN.
    - `book.toml` sets the Rust edition 2024 and turns the playground's run buttons off.
    - Figures are SVG files. The figures of reference cells and node orderings are generated from tetraloma-refcell's tables by a program in tetraloma-examples, and a test checks that the committed files equal its output.
- **Contents.** Written for a graduate student who knows linear algebra and calculus but not necessarily finite elements, in British English. The parts:
    - overview and installation;
    - mathematical concepts: meshes and topology, reference cells and maps, Lagrange geometry, Jacobians, pseudo-inverses, measures, normals and orientation, quadrature, pull-back, precision;
    - element definitions: reference cells, sub-entity numbering, Lagrange nodes, orientation bits, Gmsh and VTK maps, conversion to Basix and DOLFINx;
    - finite elements and grid functions: element families, degrees and variants, maps and DOF transformations, quadrature types, function spaces, evaluation, interpolation and output (ADR-0071);
    - tutorials: building a mesh, reading and writing files, iterating over cells and entities, geometric data and Jacobians, quadrature and high-order geometry, the pull-back, tags and submeshes and manifolds, distributed meshes and partitioners, halo exchange, parallel I/O, writing downstream kernels, function spaces and interpolation, grid functions in VTK output (ADR-0071);
    - compute devices: native CPU, Metal, CUDA, Vulkan, HIP; choosing a device; precision; one GPU per MPI rank; performance settings;
    - Cargo features and system libraries; troubleshooting; a glossary.
- **Code in the book.** Every fenced block has a language tag, and the book has no indented code blocks (rustdoc would compile both as Rust).
    - Every `rust` block either runs as a doctest on the CPU backend (a `#[cfg(doctest)]` module of tetraloma-examples includes each chapter with `include_str!`), or is marked `ignore` and consists only of an mdBook `{{#include}}` of a program in tetraloma-examples, which `scripts/run-examples.sh` runs on the CPU backend, on Metal and on CUDA (`custom_kernel` on GPUs only, ADR-0096; MPI programs under `mpirun`: on the CPU on 1–4 ranks, on CUDA on 2 and 4 ranks; ADR-0104).
    - Snippets use public constructors. From M26.T3 they use `tetraloma::Client::cpu()` or `tetraloma::Device::cpu().client()?` for native CPU and wrap CubeCL devices for GPUs. They never use tetraloma-testing (ADR-0092, ADR-0096, ADR-0098, ADR-0106).
    - Links from the book into `/api/` target item pages, not method anchors.
- **API documentation** of the thirteen published library crates (ADR-0071, ADR-0074, ADR-0086). In rendered docs (`///`, `//!`):
    1. no citation of developer documents: no `docs/` path, ADR number, plan question or milestone id. The provenance goes in a plain `//` comment directly above the doc comment (`// Design: "Geometry", "Geometric factors"; ADR-0044.`);
    2. these items link to at least one section of the book with an absolute URL under the site's base URL (a reference-style link is fine): each crate's root, every public module, struct, enum, union, trait, type alias, constant, static, function and macro, every inherent method and associated function, and every method of a trait defined in these crates. Fields, variants and associated types and constants are documented but need no link;
    3. every function and method of item 2 has an `# Example` doctest that runs: not `ignore` and not `no_run`, and listed by `cargo test --doc -- --list`. An item is exempt only by an entry with a reason in `docs/user/doc-audit-allow.toml` (for example an accessor that its type's example calls). Examples of MPI-only items run as one-process programs in the CI job `docs`. API doctests may obtain their client and test meshes from tetraloma-testing (or, for the foundation crates below the mesh, `tetraloma-comm-testing` and `tetraloma-testing-base`) on hidden (`# `) lines, so they run on every backend of the standing matrix; a visible comment then names what the hidden line makes and, where a reader needs it, links to the tutorial that shows how to make it. tetraloma-comm and tetraloma-partition therefore have the dev-dependency `tetraloma-comm-testing` (host-only), and tetraloma-device and tetraloma-parallel have the dev-dependency `tetraloma-testing-base` (ADR-0074);
    4. maths is written in Unicode, with the book's symbols, and links to the book for derivations.

  `#[doc(hidden)]` items and the test- and benchmark-support features keep their own rules (dependency rule 7). The unpublished crates and the two `-sys` crates have a crate page that says what they are and links to the book; their items are not audited. This strengthens M10's "every public item is documented".
- **Checks.** `scripts/check-user-docs.sh` (run by the CI job `docs`, and locally) builds the site and fails on:
    - a warning of mdBook (its log is searched for `WARN`) or of rustdoc;
    - a broken link or anchor inside the site, including links into `/api/` and absolute links to the site's base URL, which it maps to the local build;
    - a developer citation in a rendered doc block of the audited crates;
    - an item of "API documentation", item 2, without a book link, or a function of its item 3 without a running example and without an allowlist entry;
    - a book chapter missing from the outline of the contents above, or one left as a stub;
    - a fenced block without a language tag, an indented code block, or an `ignore` block that is not an include of a program that `scripts/run-examples.sh` runs;
    - while D1 is open, a difference from D1's base commit in the sources (`src/**/*.rs`) of the nine library crates other than in comments. A stdlib tokenizer strips `//`, `///`, `//!` and block comments, respecting strings, raw strings, characters and lifetimes, and compares the remaining tokens file by file.

  The audit reads the generated HTML, so it sees exactly the items users see, and fails if it finds no items (a changed rustdoc markup). The `docs` job also runs the book's doctests and `cargo test --doc` of the thirteen crates with the site's features (ADR-0071, ADR-0074, ADR-0086), and the audit once more for tetraloma-partition with `parmetis`.
- **Keeping it current.** From D1 on, a milestone that adds or changes public items documents them by the rules above and updates the book in the same task; `scripts/check-user-docs.sh` runs in the `full` check tier of every such task and in the gate's `milestone` tier (`AGENTS.md`, Checks; ADR-0070).

## 15. Tags, regions and submeshes

Tags and submeshes connect the volume mesh to boundary problems; the boundary of a volume mesh becomes the BEM surface mesh with outward orientation.

- **MeshTags:** (dimension, local entity indices in flat numbering sorted by (index, value), i32 values) on the device, covering owned and ghost entities. An index repeats only with distinct values. Every holder of an entity, owner or ghost, receives its tags by key matching, so ghost values equal the owner's (ADR-0026). `MeshBuilder::physical_tags` and `tag_names` give tags with host arrays. `TagRegistry` holds a physical and an elementary `MeshTags` per dimension, the name table (name, dimension) → value, filled from Gmsh physical names, and each group's size; `named` and `group` select one group on the device (ADR-0022). The Gmsh reader also passes elementary tags through the same matching (ADR-0035).
- **Codimension addressing** (NGSolve): `Codim::Vol`, `Bnd`, `BBnd` and `BBBnd` map to D_TOP, D_TOP−1, D_TOP−2 and D_TOP−3 (`Codim::dim(tdim) -> Option<usize>`). The same region code then works for curve, surface and volume meshes.
- **Submeshes:** tagged cells (`cell_submesh`, same D_TOP), all boundary facets (`boundary`) or tagged boundary facets (`facet_submesh`, D_TOP−1), and tagged edges of volume meshes (`edge_submesh`, curves in 3D). Each comes with an `EntityMap`: child → parent indices on the device, parent → child as a sparse map, and the parent vertex and geometry node of each child vertex and node (ADR-0039).
    - Cells inherit ownership and ghosting from the parent; vertices and nodes are re-owned among the ranks holding them in owned child cells, by the owner hash (ADR-0039).
    - Submesh methods create no topology: `boundary` and `facet_submesh` need the facet entities, `edge_submesh` the edges and the (1, 3) connectivity.
    - A submesh keeps its parent's origin and vertex origin ids. It has one cell block per parent block with a non-zero global child count, in the parent's order, and may be empty. Its tags are the parent's tags of the dimension its cells come from, as cell tags; lower-dimensional tags are not carried (ADR-0039).
    - Facet submeshes accept boundary facets only (`GridError::InteriorFacet` otherwise), and inherit outward orientation from the single parent cell.
    - Interface submeshes for multi-domain coupling are out of scope.

## 16. Testing and validation

Every acceptance test in the roadmap is automated and runs on the targets below (with hosted software Vulkan scoped to the representative suite `scripts/ci-vulkan.sh` while Metal and CUDA retain the full GPU matrices; ADR-0094).

| Target | Backends and precisions | When |
| --- | --- | --- |
| Local Mac (macOS, arm64) | CPU backend in f32 and f64; Metal through the native runtime in f32 (ADR-0105); MPI on the CPU backend, and on Metal through wgpu until the CUDA run on 2 and 4 ranks has a recorded pass (ADR-0104) | every change (host-only `full`-tier changes scoped mechanically via `cargo metadata` when hosted CI runs, ADR-0073; routine `quick`/`full` CPU builds, `clippy` and CPU tests may offload to `a4000` via `scripts/remote-dev.sh` when hosted CI runs, keeping Metal, macOS-specific checks and full gates local, ADR-0093; on a task pull request hosted CI is the workspace CPU run, ADR-0100) |
| Hosted CI, Linux x86-64 | CPU backend in f32 and f64; Vulkan (software driver, representative kernel-coverage suite `scripts/ci-vulkan.sh`, while Metal and CUDA retain the full GPU matrices; ADR-0094) in f32, plus f64 if supported; MPI under MPICH and Open MPI | the pull request set (Open MPI) on every push to a branch; the nightly set (everything, both flavours) on `main` and at every gate (ADR-0103) |
| Myriad V100 (sm_70, CUDA 12.x) | CUDA in f32 and f64 | multi-GPU tests; architecture comparisons; when the maintainer asks (ADR-0014, ADR-0103) |
| Myriad A100 (sm_80) | CUDA in f32 and f64 | when required (see "Development environment and test targets") |
| Locust GH200 (sm_90, aarch64) | CUDA in f32 and f64; MPI on CUDA on 2 and 4 ranks, which share the GPU (ADR-0104); CPU backend on aarch64 Linux | once after every task that changes kernels, and again when a later fix reaches a kernel or its launch code; at a milestone review and for the full-range runs when due (section 25, **Full-range runs**); benchmarks (ADR-0014, ADR-0103) |
| A4000 workstation (sm_86, x86-64, CUDA 12.x) | CPU backend in f32 and f64 (`scripts/remote-dev.sh`); CUDA in f32 and f64, also under MPI on 2 and 4 ranks (`scripts/hpc/remote-test.sh`; ADR-0104) | routine `quick`/`full` CPU build, `clippy` and CPU test offload from the local Mac (ADR-0093), without the workspace CPU run when hosted CI runs (ADR-0100); first CUDA fallback when Locust is unavailable, also for the full-range runs (ADR-0103); architecture comparisons (ADR-0037) |
| Private AVX-512 VM (x86-64 Linux) | CPU in f32 and f64 | first for eligible remote CPU verification, including AVX-512 gate checks when native CPU code changed since the last recorded pass (ADR-0103), and standalone benchmarks (ADR-0097) |
| Kathleen (Slurm, x86-64, AVX-512, Omni-Path) | CPU backend in f32 and f64; MPI on one and two nodes | prescribed benchmarks, larger jobs and VM fallback (ADR-0097), MPI runs beyond 4 ranks; two-node MPI at a review when distributed code changed since the last recorded pass (ADR-0016, ADR-0103) |

- **Tolerances.** Quantities that are exact in exact arithmetic (unit volume, polynomial reproduction) are checked to 10^−12 relative in f64 and 10^−5 in f32. f32 results are also compared with f64 results to 10^−5 relative. Convergence rates are tested in f64 only.
    - Above degree 4, or on distorted cells, both tolerances scale by max(1, A / A_ref), times max(1, n / n_ref) and max(1, R) for J, the quantities derived from it and the pull-back, where A is the element's amplification factor at the test's points, computed on the host in f64 (Σ_j |ψ_j| for physical points; max_d Σ_j |∂_d ψ_j| for J and the quantities derived from it; Σ_k |φ_k| Σ_j |C_kj| for a pull-back through coefficients), and A_ref the same factor of the p = 4 equispaced element of that cell type at the same points; n is the element's number of nodes and n_ref that of the p = 4 equispaced element (p = 3 for pyramids), and R is the largest |x − o| over the block's nodes, o the grid's origin, divided by the block's largest entry of J. For K and the pull-back, max(1, A / A_ref) is multiplied by the largest κ_F(J) / TD over the block's cells and points (κ_F = ‖J‖_F ‖K‖_F, TD the topological dimension), and A_ref is the element's factor alone. The factor is at most 1.01 for p ≤ 4 on cells with κ_F(J) = TD. Relative errors of geometric factors are taken against the largest value of each component over the block (ADR-0042, ADR-0044, ADR-0046). In f32, for J, det J and K evaluated through expansion coefficients (`cell_points_factors`) at cell vertices from degree 4 on, max(1, A / A_ref) becomes max(1, A / A_ref, √(A_C / A_ref)), where A_C = max_d Σ_k |∂_d φ_k| Σ_j |C_kj|; vertices are compared separately from other points, and K is not compared where its tolerance reaches 1 (ADR-0101).
- **Topology invariants:**
    - closed-form entity counts for structured boxes of every cell type and for the mixed box;
    - Euler characteristic V − E + F − C = 1 for boxes;
    - every facet has one or two cells;
    - neighbouring cells reconstruct the same canonical vertex list from their permutation info.
- **Geometry:**
    - unit-cube volume equals 1 for p = 1–4;
    - sphere surface area converges at a rate of at least p+1 − 0.2 for p = 1–4 over four refinements (even p may superconverge);
    - divergence check: ∮ x·n = D_GEO · V on closed boundaries.
- **Elements and grid functions** (ADR-0071):
    - the dual-basis property and polynomial reproduction of every element;
    - DOF counts and sub-entity spans against the oracles of A.10;
    - the de Rham inclusions ∇ Lagrange_p ⊂ N1curl_p, curl N1curl_p ⊂ RT_p and div RT_p ⊂ DG_{p−1};
    - continuity across a shared entity for every relative orientation;
    - adjoint identities ⟨Bu, v⟩ = ⟨u, Bᵀv⟩ of gather and evaluation;
    - interpolation exact on the space, with convergence rates.
- **Partitioning and ordering** (ADR-0086):
    - weighted imbalance, and edge cut against Scotch on rank 0, on the dual graphs of M7's meshes;
    - the coarsening invariants of section 34 on every level;
    - single passes of refinement against a host implementation of section 34's rules;
    - committed partitions and orders that every target must reproduce;
    - the tree invariants of section 35, and fill against a geometric order on grids and against Scotch's order.
- **Parallel invariance** on 1, 2, 3 and 4 ranks, under both MPICH and Open MPI. Every MPI run checks that its world size equals the rank count requested, so a launcher that starts singletons fails (ADR-0068). The following must be identical to the one-rank run:
    - global entity counts, total volume and tag counts;
    - canonical entity vertex lists, as origin ids;
    - permutation bits, keyed by cell origin id;
    - output files, after sorting by origin id;
    - from M9h, geometric factors and pull-back results per (cell origin id, point): bitwise on the CPU backend, within the tolerances on GPUs; thread ranks at p = 1–8 (every ghost mode at p ≤ 2), MPI at p = 1, 4 and 8 (ADR-0042);
    - from M14, global DOF counts and, from M16, L2 norms of interpolated functions (to 10^−12 in f64) (ADR-0071).
- **Determinism.** Two runs on the same device and rank count produce bitwise identical device arrays. From M24, test coverage separates three suites: (1) backend-independent numerical, layout and MPI acceptance tests; (2) native CPU SIMD, FMA-parity, thread-count invariance (`1, 2, 4, N`) and zero-CubeCL-launch tests; and (3) CubeCL GPU strategy (`direct`/`shared`/`cooperative`), cooperative-tree, `taint_buffer`, `custom_kernel` and GPU launch-geometry tests kept on GPU backends (hosted CI software Vulkan via `scripts/ci-vulkan.sh`, local Mac Metal, and Locust CUDA; ADR-0092, ADR-0094, ADR-0096).
- **Contents of new native buffers.** In builds with debug assertions, `DeviceBuffer::uninit` fills the elements of every native buffer, new or reused, with a bit pattern that is NaN in f32 and f64 and an index out of range in u32. A kernel that relies on old contents then fails its tests. Release builds do not do this (ADR-0107).
- **GPU interoperability (M27; ADR-0099):**
    - `Client::from_bridge(&Context)` attaches compatible CubeCL GPU contexts and rejects incompatible contexts: a server that wraps CubeCL's own is accepted, the names `cpu`, `hip` and those of wgpu are refused, and so is a call from another thread; a buffer made on another thread is on the context's stream (ADR-0109); `Context::sync` covers a launch from another thread through such a client, and a read after it returns the new data (Metal and CUDA; ADR-0110);
    - `DeviceBuffer<T>::bridge_view(&self)` and `bridge_view_mut(&mut self)` reject native CPU buffers, preserve allocation identity across `share()`, yield a distinct identity after `deep_clone()`, enforce logical length vs. padded capacity bounds (including logical length 101 with capacity 112) and empty views; `bridge_view_mut` is refused while a `share()` or a clone of the raw handle exists, and accepted after they are dropped (ADR-0109);
    - the Tetrabridge M3 fixture runs from `interop/` on Metal and CUDA, when section 25 (**Standing matrix**) says so (ADR-0110), with zero intermediate host transfers, while workspace dependency checks confirm no CubeCL CPU dependency under all features and no normal dependency on Tetraleaf.
- **Vector-size invariance.** Every kernel that is generic over the vector size runs at size 1 and at every larger power of two up to 16 that the device offers, forced with `TETRALOMA_VECTOR_SIZE` or `testing::with_vector_size`, for lengths 0, 1, 15, 16, 17 and 10^6 + 3. Integer results and lane-independent float results are compared bitwise on the CPU backend and within the tolerances on GPUs; float reductions are compared within the tolerances. Geometry fields are also compared across tile widths 1 and 16. Factor kernels plan with `max_vector` equal to the tile width, so at tile width 1 they run at size 1, and the sweep runs at tile width 16 (ADR-0012). A separately written reference kernel may fuse multiply-adds differently; comparisons of the native CPU with one are within the tolerances, as its kernels fuse explicitly, while every tile and vector size equals tile 1 at vector size 1 bitwise (ADR-0106); sum-factorised and cooperative kernels are compared within the tolerances (ADR-0054). At geometry degrees 3–8 the 10^6 + 3 case is replaced by 16k + 3 cells with a Gauss rule of degree 1, whose factor and pull-back calls run with `max_page_size` lowered (`testing::with_properties`, mesh built outside it) so that the E-vector spans at least three chunks and several cubes at every degree, and J wherever a limit of at least the largest per-block table the calls upload allows (not on hexahedra from p = 6; ADR-0042, ADR-0046).
- **I/O:**
    - read → write → read round trips;
    - a committed fixture corpus of Gmsh files written by a pinned Gmsh version, for every element type up to order 4 (pyramids up to order 3);
    - every VTU fixture read back by VTK's Python reader (the files the M5 tests write, and the committed VTK-written reference cells);
    - VTKHDF and PVTU output of the same mesh read back identically by VTK's Python reader.
- **Conformance:** tetraloma-conformance against ndelement, and the Python oracles Basix, Symfem and DOLFINx (A.10); comparisons with other frameworks use invariants (DOF counts, spans, point values, integrals, L2 errors, convergence rates), never DOF numbering (ADR-0071).
- **Property tests** (proptest) cover node-ordering permutations, primitives and IndexMap scatter consistency. They use sizes up to 10^5 with 256 cases, plus fixed sizes of 10^6 and 10^7 for primitives.
- **Compile-fail tests:** trybuild, as in Listing B10.
- **Test support below the mesh** comes from `tetraloma-comm-testing` (host-only, no CubeCL: `ThreadComm`, communicator checks and the rank-count guard) and `tetraloma-testing-base` (device: `test_client()`, `test_client_at`, `cpu_client`, `supports`, `bitwise_device`, tolerances, `IndexMap` checks, the scatter and primitive checks, re-exporting `tetraloma-comm-testing`); the foundation crates are tested without the facade, and `tetraloma-testing` re-exports them alongside the mesh helpers (ADR-0074). The scatter and primitive checks are one set of functions: the tests of tetraloma-device and tetraloma call them, `tetraloma-foundation-tests` calls them without a mesh crate in its build, and a target of tetraloma-mpi-tests calls the scatter check under MPI (ADR-0075).
- **Test meshes** come from tetraloma-testing, with origin ids and any degree p:
    - structured boxes for every cell type: prisms by splitting hexahedra, pyramids by splitting each hexahedron into six around its centre, and a mixed tetrahedron/pyramid/hexahedron box;
    - high-order curved sphere surfaces (icosahedral refinement with nodes projected onto the sphere);
    - curved balls.

## 17. Development environment and test targets

Claude Code runs on the local Apple-silicon Mac and tests there on every change (with host-only `full`-tier changes scoped mechanically via `cargo metadata` when hosted CI runs, ADR-0073, and routine `quick`/`full` CPU builds, `clippy` and CPU tests optionally offloaded to the `a4000` workstation via `scripts/remote-dev.sh` when hosted CI runs, ADR-0093; hosted CI on the head commit of a task pull request is the workspace CPU run, ADR-0100); `docs/dev-environment.md` names the current machine (ADR-0034). CUDA work runs on UCL's clusters through a small remote-test runner. Milestone E0 sets this up and records the details in `docs/dev-environment.md`.

| Target | Hardware | Access | Role |
| --- | --- | --- | --- |
| Local Mac | Apple silicon, macOS, arm64 (current machine: `docs/dev-environment.md`) | local | Claude Code; `cargo fmt`; Metal (f32) on every change (host-only `full`-tier changes scoped when hosted CI runs; ADR-0073); CPU backend (f32, f64, via `scripts/test-cpu.sh`; native SIMD, including 1–4 rank CPU MPI with capped Rayon threads; ADR-0092) for macOS-specific checks, Mac benchmarks, gates and whenever neither hosted CI (ADR-0100) nor `a4000` dev offload (ADR-0093) covers the run; CPU MPI up to 4 ranks (ADR-0104) |
| Myriad V100 | E and F nodes: 36 cores (Xeon Gold 6140 or 6240, AVX-512) and 2 × V100 (sm_70) each | SGE batch jobs: `-l gpu=N` with `-ac allow=EF` | multi-GPU tests, architecture comparisons and requests of the maintainer (ADR-0103); oldest supported architecture |
| Myriad A100 | L nodes: 36 cores and 4 × A100 40 GB (sm_80) each | SGE batch jobs: `-l gpu=N` with `-ac allow=L` | second CUDA architecture and CUDA 13; comparisons and requests of the maintainer (ADR-0103) |
| Myriad CPU | D nodes: 36 cores (Xeon Gold 6240, AVX-512), 192 GB, no GPU | SGE batch jobs with `-ac allow=D` | CPU-only runs when the maintainer asks (ADR-0014, ADR-0016, ADR-0103) |
| Private AVX-512 VM | 7 Ice Lake vCPUs, about 30 GiB RAM | SSH, no scheduler | suitable non-MPI CPU checks, at gates when native CPU code changed (ADR-0103), and standalone CPU benchmarks (ADR-0097) |
| Kathleen | 190 diskless nodes: 2 × 20 cores (Xeon Gold 6248, Cascade Lake, AVX-512), 192 GB, Omni-Path; RHEL 9 | Slurm batch jobs, whole nodes, at most two nodes per job; QoS `singlenode` (1 node) or `test` (2 nodes) | larger jobs, VM fallback and prescribed CPU benchmarks (ADR-0097); MPI runs beyond 4 ranks; two-node MPI at a review when distributed code changed since the last recorded pass (ADR-0016, ADR-0103) |
| Locust | NVIDIA GH200 Grace Hopper: Grace aarch64 CPU and Hopper GPU (sm_90) | UCL ARC experimental system; SSH to the node, no scheduler (recorded in E0) | CUDA platform for routine runs, milestone reviews and benchmarks; MPI on CUDA on 2 and 4 ranks (ADR-0104); aarch64 host and Hopper GPU |
| A4000 workstation | one RTX A4000 16 GB (sm_86), Threadripper 3970X (32c/64t, AVX2+FMA), 251 GB RAM, shared CPU | SSH to the node, no scheduler | routine `quick`/`full` CPU build, `clippy` and CPU test offload from the local Mac via `scripts/remote-dev.sh` (ADR-0093, ADR-0100); first CUDA fallback and fourth architecture via `scripts/hpc/remote-test.sh`, also for MPI on CUDA on 2 and 4 ranks (ADR-0104); no CPU benchmarks; software under `~/local_disk` (ADR-0037) |
| Hosted CI | Linux x86-64 runners | automatic | CPU backend, Vulkan, both MPI flavours, conformance |

**When the fallbacks run.** Locust is the CUDA platform for every run: Claude runs the CUDA tests there once after every task that changes kernels, and again only if a later fix reaches a kernel or its launch code, at a milestone review and for the full-range runs when they are due (section 25), and runs the benchmarks there (ADR-0014, ADR-0103). The A4000 workstation (`a4000`) has two roles: routine CPU build, `clippy` and CPU test offload from the local Mac through `scripts/remote-dev.sh` (ADR-0093), and first CUDA fallback through `scripts/hpc/remote-test.sh` when Locust is unreachable or a run fails because another user occupies its GPU, and to compare when a Locust failure or result looks architecture-dependent (sm_86); the CUDA run report says why. It never runs CPU benchmarks (its CPU is shared), and GPU timings only under the idle rule that applies to Locust. The MPI tests on CUDA run on 2 and 4 ranks that share one GPU, on Locust first and on the workstation as fallback: at a milestone review when they are due (section 25), and once for a task that changes tetraloma-comm or tetraloma-parallel (ADR-0104). All software for tetraloma on the workstation lives under `~/local_disk`, never in its network home (ADR-0037). Claude schedules Myriad V100 or A100 runs only:

- for multi-GPU tests (`--gpus 2` on V100, `--gpus 4` on A100; Locust has one GPU);
- to compare, when a Locust failure or result looks architecture-dependent (sm_70, sm_80);
- when a change touches CUDA-version- or architecture-specific code, such as the CUDA paths of tetraloma-device;
- when the user asks.

**Remote CPU routing (ADR-0097).** For non-MPI work otherwise assigned to Kathleen, use the private AVX-512 VM first when the unchanged job fits its CPU and memory limits and needs no specific machine. This includes single-node AVX-512 verification at gates and the standalone benchmarks of §8. For tests, select the VM profile in the ignored settings file with `TETRALOMA_AVX512_VM=1 scripts/remote-dev.sh`. For benchmarks, work in a shell on the private VM with a clean source snapshot and the same exclusive lock as the test runner (see `docs/dev-environment.md`). Routine A4000 offload stays unchanged.

Use one whole Kathleen node for CPU work that requires its hardware or capacity and when the VM cannot run the job. Report the fallback reason. Investigate assertion failures on the original target. Kathleen benchmarks bind to one socket (ADR-0020). A Myriad D node (`-ac allow=D`, never a GPU node) runs them only when the maintainer asks (ADR-0016, ADR-0103). MPI runs beyond the local Mac's 4 ranks use Kathleen, at most two nodes per job; a milestone review also runs the MPI tests on two Kathleen nodes when distributed code changed since their last recorded pass, and cites that pass otherwise (ADR-0103).

Locust is an experimental system, so its runs are kept short, build with at most half of the node's cores, and never block a milestone when it is unavailable. It is an open multi-user node without a scheduler, so other users' work can share its CPU and GPU at any time. The same holds for the A4000 workstation, whose builds use at most a quarter of its cores (ADR-0037).

**Remote-test runner.** For cluster and GPU jobs, run this command from the local Mac (ADR-0097):

```text
scripts/hpc/remote-test.sh <target> [--gpus N] [--ranks N] [--cores N] [--nodes N] [--time HH:MM:SS] [--max-wait HH:MM:SS] -- <command>
targets: myriad-v100 | myriad-a100 | myriad-cpu | locust | a4000 | kathleen
```

1. **Configuration.** It reads `scripts/hpc/targets.env`, which is personal and git-ignored and is created from the committed `targets.example.env`. The file holds the SSH host aliases, the remote base directory, the module lines, `CUDA_PATH` and the scheduler kind (`sge`, `slurm` or `direct`).
2. **Sync.** It copies the working tree to `<base>/<branch>/` with rsync, respecting `.gitignore`, and records the commit and a dirty flag.
3. **Fetch.** It fetches crates on the login node, and the LLVM bundle when needed — on Myriad, whose RHEL 7 is too old for the prebuilt bundle, a Spack-built LLVM of the same version in the bundler's layout; Kathleen's RHEL 9 takes the prebuilt bundle — because Myriad's compute nodes have no internet access, and so that every job runs offline. Jobs run with `CARGO_NET_OFFLINE=true`.
4. **Submit.** It submits `scripts/hpc/jobs/<target>.sh`, with `qsub -terse` on SGE, `sbatch --parsable` on Slurm, or through `ssh` with `timeout` for direct targets. The job loads the modules, records `nvidia-smi` and the toolkit version, builds, and runs the command with `TETRALOMA_TEST_DEVICE=cuda`. It writes the exit status and logs to `results/<job id>/`. On direct targets the job also records a node-load snapshot immediately before and after the command: GPU utilisation and memory use, the GPU compute processes and their owners, the 1-minute load average (recorded only), and the CPU share of other users' processes over 5 s. The node counts as idle if no other user has a GPU compute process, GPU utilisation is below 5%, and other users' processes use less than one core in total.
5. **Wait.** It polls the scheduler for up to `--max-wait` (default 3 hours, queue time included). On timeout it deletes the job and exits with status 124.
6. **Report.** It copies the results to `target/hpc/<target>/<job id>/`, prints a summary of at most 40 lines with the first failure first (on direct targets including a `node load:` line, `idle` or `busy` with the reason, for both snapshots), and exits with the command's exit status.

`--cores` requests CPU cores for the job (a whole node for CPU benchmarks); the job script maps it to the scheduler request recorded in E0. `--nodes N` (Kathleen only, 1 or 2) requests whole nodes, and `--ranks N` spreads the ranks evenly over them. `scripts/hpc/status.sh` lists the user's remote jobs and `scripts/hpc/cancel.sh <job id>` deletes one. At most two scheduler jobs (Myriad, Kathleen) run at a time, and one Locust run may run in parallel with them. Myriad jobs are submitted one after the other, because they sync into one remote tree (ADR-0014).

**Remote dev offload (`scripts/remote-dev.sh`, ADR-0093).** The private VM profile overrides the A4000 defaults below with its own mounted storage, toolchain and thread limits (ADR-0097). For fast routine CPU builds, `clippy` and CPU tests off the local Mac when hosted CI runs, `scripts/remote-dev.sh` provides two separate invocations: `scripts/remote-dev.sh --check` (verifying SSH reachability, `~/local_disk` storage, `flock` and the pinned Rust toolchain) and `scripts/remote-dev.sh [--device cpu|native-cpu] [--no-sync] -- <command> [args...]` (ADR-0106). It reads `scripts/hpc/targets.env` (defaulting `DEV_*` to `A4000_HOST`, `<A4000_BASE>/.dev` — a dot-prefixed namespace rejected and skipped by `scripts/hpc/remote-test.sh` — and `A4000_MODULES`, validating that `DEV_BASE`, `HOME`, Cargo/rustup and XDG/tmp caches stay under `~/local_disk`), holds one mandatory remote `flock` continuously across a content-aware incremental `rsync` (`-rlpDzc --no-times`) into `<DEV_BASE>/trees/<tree>` and synchronous `ControlMaster` SSH execution with exact exit-status propagation (distinguishing remote exit `255` from SSH transport failure), shares a persistent `<DEV_BASE>/target`, enforces shared-node politeness (`nice -n 10`, `DEV_BUILD_JOBS <= 16` including Cargo `-j`/`--jobs` overrides, capped CPU/test threads), validates explicit `DEV_PYTHON` or defaults `TETRALOMA_SKIP_PYTHON=1` when unset with no remote `.venv`, and restricts execution to allowlisted CPU commands while rejecting GPU backends and GPU-enabling features (`--all-features`, `--features`/`-F` with GPU runtimes) so all CUDA work stays exclusively on `scripts/hpc/remote-test.sh`.

**Myriad rules that shape the runner** (UCL Research Computing documentation):

- From outside the UCL network, SSH needs the UCL VPN or a jump through `ssh-gateway.ucl.ac.uk`, which accepts key-based logins only.
- Login nodes are for managing files, compiling and short tests (under 15 minutes); everything else runs as a job.
- MPI jobs that use GPUs run within a single node. Multi-rank GPU tests therefore use the 2 V100s of an E or F node or the 4 A100s of an L node.
- Home is also scratch, with a 1 TB quota. The runner keeps one tree per branch and removes the trees of merged branches.
- Myriad runs RHEL 7.9 (glibc 2.17), older than CubeCL's prebuilt LLVM bundle allows (glibc ≥ 2.34). The same LLVM version is built with Spack (`scripts/hpc/spack/`, a CPU batch job) and linked with LLD; it is rebuilt when the bundler version changes (ADR-0004).

## 18. Workspace layout

The crate graph keeps serial builds free of MPI and lets kernels live in the crate that uses them, while CubeCL runtime types stay in one crate.

| Crate | Purpose | Depends on |
| --- | --- | --- |
| tetraloma-dims | Dimension markers, `EmbeddedIn`/`Codim`, `CellType`, `Cell1`–`Cell3`, `TopoDim` | – |
| tetraloma-refcell | Reference cells, sub-entity tables, Lagrange layouts for any p (including the prism and pyramid rules), point families, quadrature, tabulation with its own dense LU, orientation bits, A.6 storage slots, reference facet normals and facet point maps, format permutation generators; the public orthonormal sets (`polyset`) and `DenseLu`, `QuadratureType` and `quadrature_rule` with the stored tables of `tables/`, `sub_entity_points_to_cell`, `rule_permutation` and `permute_vertices` (sections 26–27; ADR-0071). Tests read committed JSON fixtures. | tetraloma-dims; dev: serde_json |
| tetraloma-comm | Host-only communication layer: `CommDyn`, `Comm`, `CommExt`, `DType`, `CommScalar`, `ReduceOp`, `Serial`, `Mpi` (feature `mpi`), `Neighbourhood`, `owner_hash`, `local_gpu_index`, `CommError`, wrappers over `mpi::ffi`; no CubeCL dependency (ADR-0074) | bytemuck; mpi (optional); dev: proptest, tetraloma-comm-testing |
| tetraloma-device | `DeviceBuffer` family (including 64-byte-aligned alias-safe native host storage, `AllocationId` and checked `CubeclBufferView` interop from M24; ADR-0092), owned `Client`/`Device` (ADR-0092), optional checked Tetrabridge GPU view adapter after M26 (`Client::from_bridge`, `bridge_view`, `bridge_view_mut`; ADR-0099), `DeviceError` (incl. `BackendMismatch`, `UnsupportedBackend`; ADR-0074, ADR-0092), `Real` and `FieldScalar` (ADR-0074), quarantined in-house `core::arch` SIMD module `src/simd/` and centralized bounded `rayon` pool (ADR-0092), capability and limit checks, launch plans, `NativePlan` and the vector policy, primitives, pack/unpack kernels, re-export of `CubeElement` (ADR-0026, ADR-0098), `ServerError` (ADR-0076) and `ReduceOp` (ADR-0074), (GPU-aware pointer access deferred, ADR-0059), test hooks (feature `testing`); the `KernelKind` variants of section 8 (ADR-0071). The only crate that uses CubeCL runtime types, host SIMD intrinsics (`src/simd/`) or `rayon` pool ownership (ADR-0092). | tetraloma-comm (without `mpi`, ADR-0074); cubecl; cubecl-runtime, cubecl-common, cubecl-environment (optional, feature `testing`, ADR-0095); tetrabridge (optional, from M27 after M26, ADR-0099); bytemuck, num-complex (feature `bytemuck`, ADR-0074); rayon (from M24, ADR-0092); toml; libc (macOS, ADR-0017); dev: proptest, tetraloma-testing-base (ADR-0074) |
| tetraloma-parallel | `IndexMap`, `Scatterer`, `ReverseOp`, `ScatterNumeric`, `Transport`, `ParallelError`, re-exports of tetraloma-comm (ADR-0074) | tetraloma-comm (forwards `mpi`, ADR-0074); tetraloma-device; bytemuck; dev: proptest, tetraloma-testing-base (ADR-0074) |
| tetraloma-topology | `GridError`, `Result`, `ConnKey` (ADR-0074), cell and entity blocks, sort-based entity creation, ownership, connectivity, permutation info, benchmark hooks (feature `bench`) | dims, refcell, device, parallel, cubecl; dev: tetraloma-testing |
| tetraloma-geometry | Coordinate elements, geometry blocks, `DeviceGrid`, point sets and quadrature rules, factor kernels, orientation, E-vectors, pull-back, GLL → equispaced conversion (`equispaced_nodes`); `QuadRule::new`, `FacetQuadRule::new`, `PointSet::from_points` and `tabulate_element`, `CellPoints` (section 27; ADR-0071), `QuadratureType` re-exported from `tetraloma-refcell` (ADR-0081); hidden `Strategy`, degree-policy reader and device basis evaluator shared with tetraloma-function (section 10; ADR-0071, ADR-0074) | dims, refcell, element (ADR-0071), device, parallel, topology, cubecl; dev: tetraloma-testing |
| tetraloma-partition | Host-only (no CubeCL, ADR-0074): `DistGraph`, `Partitioner`, `PartitionError`, block partitioner; `Graph`, `Multilevel` (section 33), `NestedDissection`, `Dissection` (section 35), and the hidden hooks `gather_graph`, `scatter_parts`, `validate_and_scale_dist` (ADR-0090) and (behind `scotch`) `scotch_order` (ADR-0086); METIS, Scotch, PT-Scotch and ParMETIS behind features | tetraloma-comm (forwards `mpi` under `ptscotch`/`parmetis`, ADR-0074); metis, scotch, scotch-sys, ptscotch-sys, parmetis-sys (all optional); build: scotch-sys-bindgen (bindgen 0.65.1, feature `scotch`; ADR-0039); dev: proptest, tetraloma-comm-testing (ADR-0074) |
| tetraloma-graph | Graphs and multilevel k-way partitioning on devices (section 34): `DeviceGraph`, `Quality`, `DeviceMultilevel`, `GraphError`; test hooks (feature `testing`) (ADR-0086) | tetraloma-partition, tetraloma-parallel, tetraloma-device, cubecl; dev: proptest, tetraloma-testing-base, tetraloma-graph (feature `testing`, ADR-0090) |
| tetraloma-io | Gmsh reader and writer (file model and host mesh description), VTU/PVTU (file model, writer, `parse_vtu`), VTKHDF | dims, refcell, device, topology, geometry, parallel (ADR-0078); flate2; hdf5-metno and ndarray (optional, with `hdf5`; `mpio` with feature `mpi`; ADR-0039); dev: mshio, serde_json, tetraloma-testing |
| tetraloma-element | Finite elements in f64 (section 26): families, variants, Ciarlet construction, tabulation, entity DOFs, interpolation data, map types, base transformations, tensor factors. Host only; usable in `comptime!`. Tests read committed JSON fixtures (ADR-0071). | tetraloma-dims, tetraloma-refcell; dev: serde_json |
| tetraloma-function | Function spaces, dofmaps, grid functions (re-exporting `FieldScalar` from tetraloma-device, ADR-0074), evaluation, interpolation (sections 28–31); its degree policy (using tetraloma-geometry's hidden `Strategy` and `&str` policy reader, ADR-0074, ADR-0087); test hooks (feature `testing`) and benchmark hooks (feature `bench`, ADR-0087) (ADR-0071) | dims, refcell, element, device, parallel, topology, geometry, cubecl; bytemuck; num-complex (feature `bytemuck`); dev: tetraloma, tetraloma-testing (ADR-0087) |
| tetraloma | Facade: `Client` and `Device` (root and prelude), `AllocationId` and `CubeclBufferView` (root), all from tetraloma-device (ADR-0098), `Mesh`, builder (distributed with `build_on`, `GhostMode`, `CellOrdering`; ADR-0026), `AnyMesh`, `AnyMeshRef`, `with_mesh!`, `DeviceGrid` (re-exported), `GridError`/`Result`/`ConnKey` (re-exported from tetraloma-topology, ADR-0074), `PartitionError` conversion by a crate-private helper (ADR-0074, ADR-0075), `CommError`, `DeviceError`, `ParallelError` and `PartitionError` (re-exported at the root, ADR-0075), `Multilevel`, `DeviceMultilevel` and `GraphError` (re-exported at the root, ADR-0086), `QuadratureType` and `CellPoints` (re-exported at the root and in `prelude`, ADR-0081), `FieldScalar` and the public items of tetraloma-element and tetraloma-function (re-exported at the root, with `PointSet`, `FacetPointSet`, `FieldScalar`, `Element`, `ElementKey`, `Family`, `Variant`, `MapType`, `Continuity`, `ElementFamily`, `FunctionSpace`, `DofMap`, `GridFunction`, `Op`, `FunctionFields`, `GridFunctionRef` and `Source` in `prelude`, ADR-0085, ADR-0087), tags, submeshes, `gmsh::read` and `GmshWriter`, `VtkWriter`, prelude; `Mesh::create_entities_for` (section 28) and `VtkWriter::function` (section 32) (ADR-0071) | all of the above, including tetraloma-comm, tetraloma-graph, tetraloma-element and tetraloma-function (ADR-0071, ADR-0074, ADR-0086); log; mpi (optional, for `mpi::initialize` in MPI rustdoc examples; ADR-0028, ADR-0079) |
| ptscotch-sys | bindgen FFI to PT-Scotch, with `SCOTCH_Num` width detection | mpi, bindgen, build-probe-mpi (all behind the crate's feature `mpi`) |
| parmetis-sys | bindgen FFI to ParMETIS, with `idx_t` and `real_t` width detection | mpi, bindgen, build-probe-mpi (all behind the crate's feature `mpi`) |
| tetraloma-comm-testing (unpublished) | Host-only test support below the mesh (no CubeCL): `ThreadComm`, pure-communicator checks and the rank-count guard (`check_world_size`) (ADR-0074) | tetraloma-comm (feature `mpi` forwards to tetraloma-comm's; ADR-0078) |
| tetraloma-testing-base (unpublished) | Device and parallel test support below the mesh: `test_client()`, `test_client_at(index)`, `cpu_client()`, `supports`, `bitwise_device`, `TEST_DEVICE_VAR`, `TOL_F32`, `TOL_F64`, `IndexMap` checks, the scatter and primitive checks (ADR-0075), re-exports of `tetraloma-comm-testing`; forwards runtime features (ADR-0074) | tetraloma-comm-testing; tetraloma-device (feature `testing`, and from M27 `tetrabridge`; ADR-0110); tetraloma-parallel; cubecl with runtime features; feature `mpi` forwards to tetraloma-comm-testing and tetraloma-parallel (ADR-0078) |
| tetraloma-testing (unpublished) | Re-exports `tetraloma-testing-base` (and `ThreadComm`, `check_world_size`), plus test-mesh generators, mesh tolerance references, the Python oracle helper and `gen-gmsh-box` (ADR-0035, ADR-0074); forwards runtime features | tetraloma; tetraloma-testing-base (ADR-0074); tetraloma-device (feature `testing`); tetraloma-function (feature `testing`, ADR-0087); tetraloma-geometry (feature `testing`); tetraloma-graph (feature `testing`, ADR-0086); tetraloma-dims; tetraloma-refcell; cubecl with runtime features; num-complex (feature `bytemuck`, ADR-0087); serde_json; feature `mpi` forwards to tetraloma and tetraloma-testing-base (ADR-0028, ADR-0074, ADR-0078) |
| tetraloma-mpi-tests (unpublished) | MPI integration tests as `[[test]]` targets with `harness = false`, run by `scripts/mpi-test.sh` | tetraloma, tetraloma-graph (feature `testing`, ADR-0086), tetraloma-testing; nix (unix; getrusage; ADR-0035) |
| tetraloma-foundation-tests (unpublished) | The tests of the foundation crates without a mesh crate in the build: primitives at 10^6 elements and the scatterer on thread ranks, through the checks of tetraloma-testing-base. No features: a run on a GPU backend names a runtime feature of tetraloma-testing-base (ADR-0075) | tetraloma-device, tetraloma-parallel, tetraloma-comm-testing, tetraloma-testing-base |
| tetraloma-examples (unpublished) | The examples of the API walkthrough and the programs of the user book, each over a tested `run(&Client)`; forwards runtime features (ADR-0060); the doctest harness of the book (a `#[cfg(doctest)]` module that includes every chapter) and the figure generator (the binary `figures`, from tetraloma-refcell's tables) (ADR-0067) | tetraloma, tetraloma-refcell, tetraloma-element and tetraloma-function (for the book's examples of sections 26 to 32; ADR-0072), tetraloma-testing; cubecl with runtime features; num-complex (feature `bytemuck`, ADR-0087); mpi (optional) |
| tetraloma-bench (unpublished) | Kernel benchmarks across vector sizes, tile widths and CPU block sizes; end-to-end throughput; JSON output for `docs/perf/`; the function families and the CEED BP1 and BP3 comparison benchmarks (sections 8, 29–30; ADR-0071); the partition and ordering benchmarks (sections 33–35; ADR-0086) | tetraloma, tetraloma-device (feature `testing`), tetraloma-geometry (features `bench`, `testing`), tetraloma-function (features `bench`, `testing`, ADR-0087), tetraloma-element (ADR-0087), tetraloma-dims, tetraloma-refcell, tetraloma-topology (feature `bench`), tetraloma-partition, tetraloma-graph (plus optional `metis`, `scotch`, `ptscotch` features; ADR-0086), tetraloma-testing; cubecl with runtime features; num-complex (feature `bytemuck`, ADR-0087), serde_json, toml, bytemuck; mpi (optional, feature `mpi`, for `halo_exchange`; ADR-0060); dev: proptest (ADR-0039) |
| conformance/ (tetraloma-conformance, outside the workspace) | Compares tetraloma-refcell and tetraloma-element with ndelement at the pinned commit and exports JSON fixtures, including those of tetraloma-element (A.10; ADR-0071, ADR-0080). The only crate that depends on ndelement and BLAS/LAPACK. | tetraloma-dims, tetraloma-refcell and tetraloma-element (path; ADR-0080), ndelement (git), rlst (ndelement's array type, for the exporter's tabulations), serde_json, blas-src, lapack-src, openblas-src (ADR-0077) |
| interop/ (tetraloma-interop, outside the workspace; from M27, ADR-0110) | Runs Tetrabridge's M3 fixture at a pinned revision against the tetraloma-device of the checkout, on Metal and CUDA. Own Cargo.lock, never published. Names no CubeCL version; a `[patch]` section gives one revision of Tetrabridge to the whole graph. The only package that reaches Tetraleaf. | tetraloma-device (path, feature `tetrabridge`); Tetrabridge's integration package and tetrabridge (git) |
| tools/env-check (outside the workspace) | Probe of a development target: devices, properties, sample kernels in f32 and f64, MPI allreduce; JSON report. Built in E0. | cubecl with the target's runtime features; mpi (optional) |
| tools/defelement-verify (outside the workspace; ADR-0084) | Standalone unpublished CLI bridge (`tetraloma-defelement-verify`) exposing `tetraloma-element` to DefElement's `verify.py` (A.10). | tetraloma-dims, tetraloma-refcell and tetraloma-element (path); zero external crates |

### Dependency rules

1. Every crate that defines or launches kernels may depend on `cubecl` without runtime features. This covers tetraloma-device, tetraloma-graph (ADR-0086), tetraloma-topology, tetraloma-geometry, tetraloma-function (ADR-0071) and tetraloma.
2. The launch API may be used anywhere: `Client`, `CubeCount`, `CubeDim`, `BufferArg`, `launch_unchecked`, `calculate_cube_count_elemwise` and `Client::properties`.
3. Runtime types appear only in tetraloma-device: runtime structs such as `CudaRuntime`, `get_resource`, and `cubecl-runtime`, plus (from M24) quarantined host SIMD intrinsics (`src/simd/`) and centralized `rayon` pool ownership (ADR-0092).
4. Runtime features (`cuda`, `hip`, `vulkan`, `metal`, `metal-native`, `wgpu`) are enabled only in tetraloma-testing-base, tetraloma-testing, examples, benchmarks and binaries (ADR-0074, ADR-0092, ADR-0096). `gpu-aware-cuda` is reserved and enables nothing (ADR-0059). From the end of M26, once CubeCL CPU is removed, `scripts/check-workspace-deps.sh` checks that the workspace dependency graph never contains `cubecl-cpu`, `--all-features` included, and that `cubecl-llvm`, `llvm-sys`, `pliron-llvm` and `tracel-llvm-bundler` appear only with `cuda` or `hip`, whose CubeCL backends compile kernels through LLVM: neither the default features nor any other runtime feature brings them in (ADR-0092, ADR-0096, ADR-0106).
5. No crate depends on MPI unless its `mpi` feature is on. `cargo test --workspace` without features needs neither MPI nor a GPU.
6. ndelement appears only in conformance/. The workspace excludes conformance/, tools/env-check/ and tools/defelement-verify/ (`exclude = ["conformance", "tools/env-check", "tools/defelement-verify"]`; ADR-0084), and from M27 also interop/ (ADR-0110).
7. A workspace crate may expose a `#[doc(hidden)] pub` item to other workspace crates when no stable API serves the purpose (hidden hooks and test accessors). Such an item is documented as not part of the stable API, has a rustdoc example or a named test, is listed in its milestone plan, and is semver-exempt (ADR-0015, ADR-0028, ADR-0038).
8. tetraloma-element depends only on tetraloma-dims and tetraloma-refcell, has no CubeCL dependency and allocates nothing on a device (ADR-0071).
9. tetraloma-comm, tetraloma-device, tetraloma-parallel, tetraloma-partition and tetraloma-graph depend on no mesh crate (tetraloma-dims, tetraloma-refcell, tetraloma-topology, tetraloma-geometry, tetraloma-io, tetraloma-element, tetraloma-function, tetraloma), and tetraloma-comm and tetraloma-partition depend on no `cubecl` crate (ADR-0074, ADR-0086).
10. Optional GPU interoperability with Tetrabridge (added in M27 after M26's CubeCL CPU comparison and removal) enters only as an optional dependency of `tetraloma-device` (off by default), keeping the workspace free of CubeCL CPU dependencies under `--all-features` (rule 4) and keeping Tetraleaf out of normal workspace dependencies (ADR-0099). tetraloma forwards the feature, `tetrabridge`. It does not need `cubecl-environment`, because the stream comes from a handle. Only interop/, outside the workspace, reaches Tetraleaf (ADR-0110).

### Cargo features

- **Library features** (on tetraloma, forwarded to the crates concerned): `mpi`, `ptscotch`, `parmetis`, `metis`, `scotch`, `hdf5`, `gpu-aware-cuda` (reserved; enables nothing, ADR-0059). `ptscotch` and `parmetis` imply `mpi`. `metis` and `parmetis` are mutually exclusive: the vendored METIS and ParMETIS's METIS clash at run time (ADR-0033). The sys crates have a feature `mpi`, off by default, that tetraloma-partition enables (ADR-0029). `hdf5` builds the VTKHDF writer with any HDF5 1.10.10–2.2.0; with `mpi` it enables hdf5-metno's `mpio` and needs a parallel HDF5 (`HDF5_DIR`) (ADR-0035). From M27 (after M26 completes), `tetraloma-device` exposes an optional Tetrabridge adapter feature (off by default, reconciled to a shared CubeCL pin without reintroducing any CubeCL CPU dependency under `--all-features`; ADR-0099). Its name is `tetrabridge`, and tetraloma forwards it under the same name. tetraloma-testing-base turns it on, so every workspace test has it, and hosted CI also checks the library without it (ADR-0110).
- **Runtime features** (on tetraloma-testing-base, tetraloma-testing, tetraloma-examples and tetraloma-bench; ADR-0074): `cuda`, `hip`, `vulkan`, `metal`, `metal-native`, `wgpu`. There is none for the CPU, whose native backend is built in; M26.T3 removes `cpu` (ADR-0096, ADR-0106). Each feature maps to the cubecl feature of the same name; cubecl's `vulkan` is wgpu with SPIR-V, `metal-native` is its native Metal runtime and `metal` is wgpu with MSL. The tested Metal feature is `metal-native`; `metal` is best effort (ADR-0105). tetraloma-examples also has `hdf5`, which forwards `tetraloma/hdf5`, for the VTKHDF part of the book's parallel I/O program (ADR-0067).
- **Test-support feature** (on tetraloma-device; not a library feature): `testing` enables `tetraloma_device::testing` (Listing S2). tetraloma-testing-base and tetraloma-testing turn it on, so every workspace test has it (ADR-0074). tetraloma-geometry has a `testing` feature too, for the hidden `tetraloma_geometry::testing` (strategy overrides; ADR-0042), also turned on by tetraloma-testing. tetraloma-function's `testing` feature enables the hidden `tetraloma_function::testing` (strategy overrides), turned on by tetraloma-testing (ADR-0071). tetraloma-graph's `testing` feature enables the hidden `tetraloma_graph::testing` (single levels and passes, the gather threshold), turned on by tetraloma-testing (ADR-0086).
- **Benchmark-support feature** (on tetraloma-topology; not a library feature): `bench` enables the hidden `tetraloma_topology::bench` module (ADR-0015). tetraloma-bench turns it on. tetraloma-geometry's `bench` feature enables the hidden `tetraloma_geometry::bench` (the basis-evaluator timing hook; the pull-back is timed through its public call at 1 and 9 iterations; ADR-0042), also turned on by tetraloma-bench. tetraloma-function's `bench` feature enables the hidden `tetraloma_function::bench` timing hooks for `tetraloma-bench` (ADR-0087).

### CI matrix

| Job | Runner | Runs | Trigger |
| --- | --- | --- | --- |
| local | the local Mac (developer machine) + optional `a4000` CPU offload | CPU backend in f32 and f64 (`scripts/test-cpu.sh`; routine `quick`/`full` CPU builds, `clippy` and CPU tests may offload to `a4000` via `scripts/remote-dev.sh` when hosted CI runs, except for macOS-specific changes such as Apple Silicon NEON, `hw.perflevel*` or macOS CPU MPI, ADR-0093; hosted CI on the head commit is the workspace CPU run of a task pull request, ADR-0100) and Metal in f32 (both scoped mechanically via `cargo metadata` on host-only `full`-tier changes when hosted CI runs on the head commit; full local Mac CPU + Metal at every milestone gate; ADR-0073); CPU MPI on 1–4 ranks (ADR-0104); kernel tests also at `TETRALOMA_VECTOR_SIZE=scalar` and `widest` | every change, by Claude (verify skill, test-runner) |
| cpu | hosted Linux | `cargo test --workspace` on CPU in f32 and f64 (native host SIMD; from the end of M26 without `cubecl-cpu` and without the LLVM packages of dependency rule 4, checked by `scripts/check-workspace-deps.sh`; ADR-0092, ADR-0096, ADR-0106); clippy; rustdoc; `scripts/check-workspace-deps.sh` (including rule 9 covering tetraloma-graph, `--no-cubecl tetraloma-comm` and `--no-cubecl tetraloma-partition`) and the foundation public-name check (covering tetraloma-graph) (ADR-0074, ADR-0086) | pull request set without the tests that run only nightly (below); nightly set |
| mpi-mpich, mpi-openmpi | hosted Linux; the MPICH jobs on Ubuntu 26.04 with its MPICH 4.3.2 (Ubuntu 24.04's MPICH starts singletons, Launchpad bug 2072338; ADR-0068) | tetraloma-mpi-tests on 1–4 ranks with the Python oracles, and the VTKHDF targets with Ubuntu's parallel HDF5 (`--oversubscribe` for Open MPI); the MPI programs of tetraloma-examples on 1–4 ranks (`scripts/run-examples.sh --mpi`; ADR-0067); every run checks that the world size equals the rank count requested | `mpi-openmpi` without HDF5: pull request set; all: nightly set, and branches that change communication, partitioning or I/O code (below) |
| vulkan | hosted Linux with a software Vulkan driver (Mesa lavapipe) | single job running `scripts/ci-vulkan.sh --release` under `TETRALOMA_TEST_DEVICE=vulkan` (f32, plus f64 if the adapter supports it), covering every GPU kernel family (SPIR-V backend guard and M0 elementwise add, primitives including release-only gather/scatter safety checks, foundation 1–4 rank `ThreadComm` scatterer, topology, geometry, graph coarsening and host-checked quality, function evaluation/integration, mesh/submesh/pull-back/orient, and serial examples) without host-only crates, proptests, broader mesh/function multi-rank `ThreadComm` sweeps or full degree sweeps; full GPU matrices run on Metal and CUDA (ADR-0094) | pull request set; nightly set |
| ptscotch | hosted Linux image with PT-Scotch | partitioner tests | changes to tetraloma-partition or tetraloma-graph (ADR-0086); nightly |
| docs | hosted Linux, the image of the `ptscotch` job with MPI, parallel HDF5 and Scotch | `scripts/check-user-docs.sh` (the checks of "User documentation"); the book's doctests; `cargo test --doc` of the thirteen library crates with the site's features (ADR-0071, ADR-0074, ADR-0086); the audit of tetraloma-partition with `parmetis` (ADR-0067) | pull request set; nightly set; `main` when the site's sources change |
| pages | hosted Linux (GitHub Actions) | builds the site and deploys it to GitHub Pages (ADR-0067) | `main`, after `docs`, when the site's sources change (ADR-0103) |
| conformance | hosted Linux with OpenBLAS, or the local Mac with Accelerate | `cargo test --manifest-path conformance/Cargo.toml`; plus `fmt --check`, `clippy --all-targets -D warnings`, and `cargo test` for `tools/defelement-verify/Cargo.toml` (ADR-0084) | pushes touching `conformance/`, `tools/defelement-verify/`, `tetraloma-refcell/`, `tetraloma-element/` or `tetraloma-dims/`; nightly; every ndelement pin bump (ADR-0083, ADR-0084) |
| cuda-v100 | Myriad E/F node through `scripts/hpc` | `TETRALOMA_TEST_DEVICE=cuda`, f32 and f64 | multi-GPU; when the maintainer asks (ADR-0103) |
| cuda-a100 | Myriad L node through `scripts/hpc` | as cuda-v100, with the newest toolkit the driver supports | when required |
| gh200 | Locust through `scripts/hpc` | as cuda-v100, plus the CPU backend on aarch64 Linux and MPI on CUDA on 2 and 4 ranks (ADR-0104) | once after every task that changes kernels; at a milestone review and for the full-range runs when due (section 25; ADR-0103) |
| process documents | hosted Linux | `scripts/check-name.sh` only | a branch that changes only process documents (below; ADR-0103) |

**Pull request set and nightly set (ADR-0103).** The pull request set runs on every push to a branch and takes about 20 min when no other run overlaps it. The nightly set runs once a day on `main` if `main` changed, on the commit of a gate, and by hand; it runs every hosted job and test, plus the native CPU geometry tests in release at every degree, and saves the caches. A merge to `main` starts no test job. Only the nightly set runs:

- `mpi-mpich` and both HDF5 jobs;
- the `ThreadComm` copies of MPI targets that cover the same cases on 1–4 ranks, and `ThreadComm` runs on 8 and 16 ranks;
- tetraloma's compile-fail test `ui`, the METIS tests and `scripts/check-ci-shards.sh`.

A branch also runs a nightly part when it changes what the part tests: MPICH and HDF5 for tetraloma-comm, tetraloma-comm-testing, tetraloma-parallel, tetraloma-partition, tetraloma-io, tetraloma-mpi-tests and `scripts/mpi-test.sh`; `ui` for `tetraloma/src/`, `tetraloma/tests/ui/` and the public items of the crates tetraloma re-exports; METIS for tetraloma-partition; the shard check for `ci.yml`, the shard scripts and the test files of tetraloma and tetraloma-function. Process documents are `docs/adr/`, `docs/plans/`, `docs/reviews/`, the files directly in `docs/`, `AGENTS.md`, `CLAUDE.md`, `.agents/` and `.claude/`; `docs/perf/` and `docs/user/` are not, since tests and the book read them. The whole branch is compared with `main`, not its last push. A failed nightly run opens an issue labelled `nightly` or comments on the open one; a failure that can be reproduced on `main` is fixed before the next merge.

The hosted CI provider is not fixed. Without one, the local Mac covers the cpu, MPI and conformance jobs, and Vulkan runs are skipped.

## 19. Risks and mitigations

The largest risks are CubeCL churn, the capability gaps of wgpu and Metal, and the external partitioner and MPI bindings that must be written from scratch.

| Risk | Mitigation |
| --- | --- |
| CubeCL API churn (alpha, breaking minor releases) | Pin the version (section 2, fixed decision 2; ADR-0109). Keep runtime types in tetraloma-device. Upgrade as a dedicated milestone, with the kernel test suite as safety net. |
| Backend capability gaps: no f64 on Metal; f64 and u64 adapter-dependent on Vulkan and WGSL; no 64-bit or float min/max atomics on Metal | f32 is first-class; sort keys are u32 words; kernels use no 64-bit or float atomics; capabilities are checked at mesh creation; CI runs on Vulkan and Metal. |
| Device limits: allocation size, buffers per kernel, workgroups per dimension, shared memory | Query `Client::properties`; chunk fields by cells; check per-rank array sizes at creation; use `LaunchPlan`; keep kernels to six buffers. |
| High-degree kernels: register pressure, code size and driver JIT time (C18); (p + 1)^6 cost per cell of direct evaluation | M9h: degree sweeps, runtime loops, sum factorisation, a degree policy from benchmarks (ADR-0041). |
| No device-wide sort or scan in CubeCL; no forward-progress guarantee on Vulkan and Metal | Implement reduce-then-scan and LSD radix sort in tetraloma-device; check CubeK first; benchmark in M2, because topology creation depends on them. |
| f32 accuracy for curved high-order geometry | Tabulate in f64 on the host; store coordinates relative to the global origin; finish reductions in f64; test f32 against f64. |
| GPU-aware MPI relies on `Client::get_resource` and on naming the server type through `cubecl-runtime`; CUDA allocator settings | Deferred (ADR-0059); host-staged exchange hardened in M10. |
| MPI flavour differences: `MPI_Comm` is a pointer in Open MPI and an integer in MPICH | `Mpi` holds the communicator in an `Rc` and is not `Send` under either; `Comm` requires neither `Send` nor `Sync`; CI runs both MPICH and Open MPI. |
| rsmpi lacks neighbourhood collectives; no Rust bindings exist for PT-Scotch's distributed API or for ParMETIS | Own wrappers over `mpi::ffi`; own ptscotch-sys and parmetis-sys with width probing; vendored METIS as the dependency-free fallback; dedicated CI image; check the ParMETIS licence. |
| Rust 1.95 MSRV is declared only in CubeCL's workspace, not in its published manifests | Pin the toolchain (Rust 1.99) in `rust-toolchain.toml`; CI images with that toolchain. |
| Pyramid geometry: Gmsh's high-order pyramid basis may differ from the DefElement space inside the cell | Use the DefElement Lagrange pyramid space; validate face traces against Gmsh fixtures; treat pyramids with p > 2 as experimental. |
| ndelement's current numbering is unreleased; ndelement has no prism or pyramid elements | Pin commit f8cbffe in tetraloma-conformance only. The nightly job and every pin bump re-check the conventions, and a failure forces an explicit decision. Prisms and pyramids are checked against DOLFINx's Gmsh maps and Gmsh fixtures. |
| Node-ordering mistakes in I/O; VTK's legacy renumbering of higher-order hexahedra | Generated orderings with coordinate matching; Gmsh-written fixtures; VTU version 2.2; checks through VTK's own reader. |
| Generic bounds spreading through downstream crates | `DeviceGrid` and the type aliases; minimal struct bounds; cell type and degree stay runtime. |
| Unmaintained dependencies | hdf5-metno instead of hdf5; mshio as a test oracle only; coupe removed. |
| CUDA 13 dropped sm_70, and the driver JIT-compiles CubeCL's PTX | V100 jobs use a CUDA 12.x toolkit; CubeCL's default LLVM path chooses the PTX version for the node's driver, and the NVRTC path (`cuda-cpp`) needs a toolkit no newer than the driver's CUDA version (ADR-0001); env-check records both on every target. |
| CubeCL's LLVM NVPTX backend advertises fewer device features than NVRTC (MMA) | tetraloma uses no tensor-core MMA; env-check runs both backends on every remote target (ADR-0001). |
| Remote targets: VPN or SSH-gateway access, queue waits, quota; Locust is an experimental system that may be unavailable | One runner script with SSH connection reuse; turnaround measured in E0; Locust (no queue) for all CUDA runs, reviews included, and the V100 as the fallback (ADR-0014); Locust runs never block a milestone. |
| Compute nodes may have no internet access, and builds with `cuda` or `hip` (until M26.T3 also the CubeCL CPU runtime) download an LLVM bundle from github.com (ADR-0106) | Fetch crates and the bundle on the login node; jobs run offline. The prebuilt bundle needs glibc ≥ 2.34; on Myriad the same LLVM version is built with Spack and linked with LLD. |
| Spack-built LLVM relies on undocumented bundler internals (sentinel file, directory name, `llvm-config`) | After a CubeCL upgrade that changes the bundler, rebuild and re-run env-check on Myriad before Myriad is next used; the upgrade does not wait for it (ADR-0110). Apptainer image as the fallback (ADR-0004). |
| SIMD gains depend on kernel and hardware, and each vector size is a separate JIT compilation | Benchmark-driven policy (M3s) with scalar defaults; one vector size per kernel family and device class at run time; compile time recorded. |
| Wider vectors raise register pressure and padding memory | Register-aware sizes from `vector_sizes_in_registers`; padding of at most 15 elements per buffer and 15 cells per block. |
| CubeCL's vector API may change between releases | Pinned (section 2, fixed decision 2; ADR-0109); vector handling confined to `LaunchPlan`, `DeviceBuffer::vector_arg` and the kernels of the candidate list. |
| A tiled `QuadField` is a less familiar layout for downstream crates | The index formula is documented; `to_host_cell_major` gives the plain layout; tile width 1 stays available. |
| Sum factorisation is the largest single item, and cooperative kernels behave differently on wgpu, Metal and CUDA | Loops and cooperative strategies first (M15); sumfact validated against loops in its own milestone (M17); plans checked against device limits; loops remains the fallback (ADR-0071) |
| Cost and conditioning of the dense Ciarlet construction at high p | Tensor cells built from 1D factors; f64 throughout; Gll and Legendre variants; dual-basis checks up to p = 10 (ADR-0071) |
| Licences of quadrature tables | Checked and recorded in `tables/sources.json` before copying; `Gauss` as the fallback (ADR-0071) |
| JIT compile time per element, degree and rule | Comptime specialisation per degree only; the 30 s first-use bound of ADR-0056 applies to the new families (ADR-0071) |
| A future pyramid H(curl) family incompatible with DefElement's Definition 9 Lagrange space | Recorded under Open questions; checked before such a family is scheduled (ADR-0071) |
| A new multilevel code gives worse partitions than the C libraries | Scotch is the reference of the tests; the C libraries and the defaults stay; `docs/perf/partition.md` records the ratios (ADR-0086) |
| Synchronous, sort-based refinement costs time against racing updates | Accepted for reproducible partitions; times are recorded beside the cuts (ADR-0086) |
| Host-staged exchange in every refinement pass of a distributed level | Only interface data travels; levels of at most 2^22 vertices run on one device; GPU-aware exchange stays deferred with section 11's (ADR-0086) |
| Coarsening stalls on graphs with hubs | Two-hop matching; gather up to 2^24 vertices; a named error beyond (ADR-0086) |
| Separator quality decides the fill of every factorisation built on section 35 | Vertex refinement on every level; fill tested against a geometric order and against Scotch's (ADR-0086) |
| Maintaining both GPU CubeCL kernels and a native host SIMD CPU backend (M24–M26 and later milestones) | Quarantine all `core::arch` intrinsics in `tetraloma-device/src/simd/`; centralize `rayon` in `tetraloma-device`; validate every kernel against shared host references and cross-backend acceptance suites on native CPU, Metal, Vulkan and CUDA (ADR-0092) |

## 20. Appendix A — Reference cells and element tables

tetraloma follows the DefElement conventions as implemented by ndelement on the main branch of nd-project/nd (commit f8cbffe, 1 October 2026; GitHub mirror bempp/nd). Vertex coordinates, and the sub-entity numbering of quadrilaterals, hexahedra, prisms and pyramids, are identical in ndelement, Basix, Symfem and DefElement. For triangles and tetrahedra, ndelement, Symfem and DefElement number edges and faces in sorted (lexicographic) order, while Basix and DOLFINx use the reverse order; A.11 gives the conversion.

**Version pin.** The released ndelement 0.4.0 on crates.io (13 April 2026) still uses the Basix order for simplices. Pin the nd git commit, not the crates.io release, until a release contains the change. The pin lives only in the conformance crate (A.10).

### A.1 Vertex coordinates

| Cell | Vertex coordinates (local index: reference coordinates) |
| --- | --- |
| Point | 0: () |
| Interval | 0: (0)  1: (1) |
| Triangle | 0: (0,0)  1: (1,0)  2: (0,1) |
| Quadrilateral | 0: (0,0)  1: (1,0)  2: (0,1)  3: (1,1) |
| Tetrahedron | 0: (0,0,0)  1: (1,0,0)  2: (0,1,0)  3: (0,0,1) |
| Hexahedron | 0: (0,0,0)  1: (1,0,0)  2: (0,1,0)  3: (1,1,0)  4: (0,0,1)  5: (1,0,1)  6: (0,1,1)  7: (1,1,1) |
| Prism | 0: (0,0,0)  1: (1,0,0)  2: (0,1,0)  3: (0,0,1)  4: (1,0,1)  5: (0,1,1) |
| Pyramid | 0: (0,0,0)  1: (1,0,0)  2: (0,1,0)  3: (1,1,0)  4: (0,0,1) |

Quadrilaterals and hexahedra use tensor (lexicographic) vertex order, so the boundary cycle of a quadrilateral is 0–1–3–2. Gmsh and VTK use counter-clockwise order (0–1–2–3) instead; their vertex maps are in A.9.

### A.2 Edges

**Rule for all eight cells (DefElement Convention 2):** sub-entities are numbered by their sorted vertex lists in lexicographic order. One generator therefore produces every table in A.2 and A.3, and M1b tests it against ndelement.

| Cell | Edges (local index: local vertex pair, oriented from first to second) |
| --- | --- |
| Interval | 0: (0,1) |
| Triangle | 0: (0,1)  1: (0,2)  2: (1,2)  [edge i is opposite vertex 2−i] |
| Quadrilateral | 0: (0,1)  1: (0,2)  2: (1,3)  3: (2,3) |
| Tetrahedron | 0: (0,1)  1: (0,2)  2: (0,3)  3: (1,2)  4: (1,3)  5: (2,3) |
| Hexahedron | 0: (0,1)  1: (0,2)  2: (0,4)  3: (1,3)  4: (1,5)  5: (2,3)  6: (2,6)  7: (3,7)  8: (4,5)  9: (4,6)  10: (5,7)  11: (6,7) |
| Prism | 0: (0,1)  1: (0,2)  2: (0,3)  3: (1,2)  4: (1,4)  5: (2,5)  6: (3,4)  7: (3,5)  8: (4,5) |
| Pyramid | 0: (0,1)  1: (0,2)  2: (0,4)  3: (1,3)  4: (1,4)  5: (2,3)  6: (2,4)  7: (3,4) |

### A.3 Faces of three-dimensional cells

| Cell | Faces (local index: local vertices, type) |
| --- | --- |
| Tetrahedron | 0: (0,1,2)  1: (0,1,3)  2: (0,2,3)  3: (1,2,3); all triangles; face i is opposite vertex 3−i |
| Hexahedron | 0: (0,1,2,3) z=0  1: (0,1,4,5) y=0  2: (0,2,4,6) x=0  3: (1,3,5,7) x=1  4: (2,3,6,7) y=1  5: (4,5,6,7) z=1; all quadrilaterals |
| Prism | 0: (0,1,2) triangle  1: (0,1,3,4) quad  2: (0,2,3,5) quad  3: (1,2,4,5) quad  4: (3,4,5) triangle |
| Pyramid | 0: (0,1,2,3) quad  1: (0,1,4) triangle  2: (0,2,4) triangle  3: (1,3,4) triangle  4: (2,3,4) triangle |

Quadrilateral faces list their vertices in the face's own tensor order, as for the quadrilateral cell. For two-dimensional cells the only face is the cell itself; for one-dimensional cells the facets are the two vertices.

### A.4 Lagrange node counts

| Cell | Nodes N(p) | Interior nodes | N(2) | N(3) |
| --- | --- | --- | --- | --- |
| Interval | p+1 | p−1 | 3 | 4 |
| Triangle | (p+1)(p+2)/2 | (p−1)(p−2)/2 | 6 | 10 |
| Quadrilateral | (p+1)^2 | (p−1)^2 | 9 | 16 |
| Tetrahedron | (p+1)(p+2)(p+3)/6 | (p−1)(p−2)(p−3)/6 | 10 | 20 |
| Hexahedron | (p+1)^3 | (p−1)^3 | 27 | 64 |
| Prism | (p+1)^2(p+2)/2 | (p−1)^2(p−2)/2 | 18 | 40 |
| Pyramid | (p+1)(p+2)(2p+3)/6 | (p−1)(p−2)(2p−3)/6 | 14 | 30 |

The pyramid count equals the dimension of DefElement's Lagrange pyramid space (A.5).

### A.5 Lagrange node ordering

- **Blocks:** all vertices in vertex order, then the interior nodes of each edge in edge order (A.2), then those of each face in face order (A.3), then the cell interior.
- **Inside an edge:** from the edge's first listed vertex towards its second.
- **Inside a triangle (face or cell):** with v0, v1, v2 the first three listed vertices, the points are v0 + (i0/p)(v1 − v0) + (i1/p)(v2 − v0), with i0, i1 ≥ 1 and i0 + i1 ≤ p−1. The loop has i1 outer and i0 inner: lexicographic, first face coordinate fastest. VTK orders the interiors of triangle cells and tetrahedron faces recursively instead (its wedge's triangular faces are lexicographic); the I/O maps handle this.
- **Inside a quadrilateral face:** the same construction on the tensor grid, first face coordinate fastest.
- **Tetrahedron interior:** v0 + (i0/p)(v1−v0) + (i1/p)(v2−v0) + (i2/p)(v3−v0), with all indices ≥ 1 and i0 + i1 + i2 ≤ p−1; i2 outermost, i0 innermost.
- **Hexahedron interior:** the tensor grid along the axes v1−v0, v2−v0, v4−v0, first coordinate fastest.
- **Prism interior** (tetraloma rule, DefElement conventions): v0 + (i0/p)(v1−v0) + (i1/p)(v2−v0) + (i2/p)(v3−v0), with i0, i1 ≥ 1, i0 + i1 ≤ p−1 and 1 ≤ i2 ≤ p−1; i2 outermost, i0 innermost.
- **Pyramid interior** (tetraloma rule): points (i0/p, i1/p, i2/p) with 1 ≤ i2 ≤ p−2 and 1 ≤ i0, i1 ≤ p−1−i2; i2 outermost, i0 innermost.
- **Pyramid space:** DefElement's Lagrange pyramid space (Definition 9 of the DefElement paper), spanned by x^a y^b z^c / (1−z)^min(a,b) with a + c ≤ p and b + c ≤ p. Tabulate it with an orthonormal rationomial basis.
- **Agreement:** the interval, triangle, quadrilateral, tetrahedron and hexahedron layouts are exactly ndelement's at f8cbffe. The prism and pyramid rules coincide with Basix's equispaced lattices, so DOLFINx's Gmsh maps for those cells apply unchanged.
- **Node families:** equispaced points on all cells. GLL points on intervals, quadrilaterals and hexahedra, where GLL replaces the 1D equispaced points in the constructions above; on triangles and tetrahedra (Isaac's recursive GLL points) and on prisms (their product), as section 6 states; not on pyramids (ADR-0071).

### A.6 Orientation and permutation bits

- **Reference orientation (low-to-high, as in ndelement, Basix and DOLFINx), applied to origin ids:** an edge runs from its lower to its higher origin id. A face starts at its lowest origin id and continues towards the lower of that vertex's two neighbours on the face.
- **Stored per cell in one u32 with ndelement's layout** (`ndelement::orientation::compute_orientation`). From the least significant bit:
    - one bit per edge in edge order, set when the edge's first listed vertex has the higher origin id;
    - then three bits per face in face order: the low two hold the rotation count, the third the reflection.
    - Cells of dimension 1 have no bits; cells of dimension 2 have edge bits only.
- **Rotation count:** the cyclic position of the face's lowest vertex within the cell-local face cycle (triangles: list order; quadrilaterals: tensor order, cycle 0–1–3–2). **Reflection bit:** set when that vertex's successor on the cycle has a higher origin id than its predecessor.
- **Unused bits:** at most 30 bits are needed (hexahedron), so bits 30 and 31 stay zero. ndelement returns an i32; tetraloma stores the same bit pattern as u32.
- **Deliberate difference from DOLFINx:** tetraloma also stores edge and face vertex lists in the reference orientation, so device kernels can orient an entity without a lookup. DOLFINx keeps orientation only in the bits.
- **Storage slots:** an edge is stored as (lower, higher). A triangle face is stored in ascending order, because both other vertices neighbour the lowest one. A quadrilateral face follows its tensor order (boundary cycle 0–1–3–2): slot 0 holds the lowest vertex, slot 1 its lower neighbour, slot 2 its other neighbour and slot 3 the opposite vertex. The stored face is again a valid tensor-ordered quadrilateral.

**Worked example — canonical storage and orientation bits** (numbers are origin ids)

```text
Quadrilateral face, origin ids in the cell's local tensor slots:
  slot 0 (0,0) = 17   slot 1 (1,0) = 4   slot 2 (0,1) = 9   slot 3 (1,1) = 12
Boundary cycle (slots 0-1-3-2):    17 - 4 - 12 - 9
Lowest vertex:                     4
Its neighbours on the cycle:       17 and 12 -> lower neighbour 12, other neighbour 17
Opposite vertex:                   9
Stored face (slots 0..3):          [4, 12, 17, 9]
Check: stored cycle 4 - 12 - 9 - 17 uses the same four edges as 17 - 4 - 12 - 9.
Face bits (ndelement): rotation = 1 (vertex 4 sits at cycle position 1),
                       reflection = 0 (successor 12 < predecessor 17) -> 0b001

Triangle face with origin ids (9, 30, 4) -> stored [4, 9, 30]
Edge with origin ids (30, 4)             -> stored [4, 30], edge bit = 1
```

| Cell | Bits used | Layout (bit indices, least significant first) |
| --- | --- | --- |
| Interval | 0 | – |
| Triangle | 3 | edges 0–2 |
| Quadrilateral | 4 | edges 0–3 |
| Tetrahedron | 18 | edges 0–5, faces 6–17 (4 × 3) |
| Hexahedron | 30 | edges 0–11, faces 12–29 (6 × 3) |
| Prism | 24 | edges 0–8, faces 9–23 (5 × 3) |
| Pyramid | 23 | edges 0–7, faces 8–22 (5 × 3) |

For face f, the field starts at b = (number of edges) + 3f: bits b and b+1 hold the rotation count, and bit b+2 the reflection.

### A.7 Gmsh element types

| Cell | Complete Lagrange: type id (nodes) | Serendipity |
| --- | --- | --- |
| Point | 15 (1) | – |
| Interval | 1 (2), 8 (3), 26 (4), 27 (5), 28 (6), 62–66 (7–11) | – |
| Triangle | 2 (3), 9 (6), 21 (10), 23 (15), 25 (21), 42–46 (28–66) | – |
| Quadrilateral | 3 (4), 10 (9), 36 (16), 37 (25), 38 (36), 47–51 (49–121) | 16 (8) |
| Tetrahedron | 4 (4), 11 (10), 29 (20), 30 (35), 31 (56), 71–75 (84–286) | – |
| Hexahedron | 5 (8), 12 (27), 92 (64), 93 (125), 94–98 (216–1000) | 17 (20) |
| Prism | 6 (6), 13 (18), 90 (40), 91 (75), 106–110 (126–550) | 18 (15) |
| Pyramid | 7 (5), 14 (14), 118–124 (30, 55, 91, 140, 204, 285, 385) | 19 (13) |

Serendipity types are upgraded to complete Lagrange on read. All other incomplete types are rejected, including Gmsh's incomplete triangles and the incomplete pyramids 125–131. Sources: meshio `gmsh/common.py` and Gmsh's `GmshDefines.h`.

### A.8 VTK cell types

| Cell | Linear | Fixed quadratic (nodes) | Lagrange | tetraloma writer |
| --- | --- | --- | --- | --- |
| Point | 1 | – | – | 1 |
| Interval | 3 | 21 (3) | 68 | 3 for p = 1, else 68 |
| Triangle | 5 | 22 (6) | 69 | 5 for p = 1, else 69 |
| Quadrilateral | 9 | 23 (8), 28 (9) | 70 | 9 for p = 1, else 70 |
| Tetrahedron | 10 | 24 (10) | 71 | 10 for p = 1, else 71 |
| Hexahedron | 12 | 25 (20), 29 (27) | 72 | 12 for p = 1, else 72 |
| Prism | 13 | 26 (15), 32 (18) | 73 | 13 for p = 1, else 73 |
| Pyramid | 14 | 27 (13) | none usable | 14 for p = 1; for p ≥ 2 vertices only (14) with one warning per file (ADR-0024) |

VTK's enum defines 74 (`VTK_LAGRANGE_PYRAMID`) only as a placeholder, "Not Implemented yet", and DOLFINx's writer refuses pyramids with more than five nodes. High-order pyramids therefore go to Gmsh files at full degree and to VTK only as linear or subdivided cells. VTU files are written with `version="2.2"`, because VTK renumbers higher-order hexahedra in files below version 2.1.

### A.9 Node maps between files and tetraloma (p ≤ 2)

Entry k is the internal (DefElement-order) node index of the file's k-th node: `internal[map[k]] = file[k]`. The quadrilateral, hexahedron, prism and pyramid rows are DOLFINx's published maps (`io/cells.cpp`), which coincide with the internal order for these cells. The triangle and tetrahedron rows are DOLFINx's maps composed with the index conversion of A.11.

**Warning:** DOLFINx's arrays follow the direction stated here, but its docstring states the inverse (`a_dolfin[i] = a_vtk[p[i]]`). DOLFINx's triangle and tetrahedron arrays also use Basix numbering. For example, DOLFINx's Gmsh tri6 array is `0 1 2 5 3 4`, but the internal row is `0 1 2 3 5 4`. The coordinate round-trip test is the arbiter.

| Cell (nodes) | Gmsh → internal | VTK Lagrange → internal |
| --- | --- | --- |
| Interval (any) | identity | identity |
| Triangle (3) | 0 1 2 | 0 1 2 |
| Triangle (6) | 0 1 2 3 5 4 | 0 1 2 3 5 4 |
| Quadrilateral (4) | 0 1 3 2 | 0 1 3 2 |
| Quadrilateral (9) | 0 1 3 2 4 6 7 5 8 | 0 1 3 2 4 6 7 5 8 |
| Tetrahedron (4) | 0 1 2 3 | 0 1 2 3 |
| Tetrahedron (10) | 0 1 2 3 4 7 5 6 9 8 | 0 1 2 3 4 7 5 6 8 9 |
| Hexahedron (8) | 0 1 3 2 4 5 7 6 | 0 1 3 2 4 5 7 6 |
| Hexahedron (27) | 0 1 3 2 4 5 7 6 8 9 10 11 12 13 15 14 16 17 18 19 20 21 22 23 24 25 26 | 0 1 3 2 4 5 7 6 8 11 13 9 16 18 19 17 10 12 15 14 22 23 21 24 20 25 26 |
| Prism (6) | identity | identity |
| Prism (18) | identity | 0 1 2 3 4 5 6 9 7 12 14 13 8 10 11 15 17 16 |
| Pyramid (5) | 0 1 3 2 4 | 0 1 3 2 4 |
| Pyramid (14) | 0 1 3 2 4 5 6 7 8 9 10 12 11 13 | not written (A.8) |

Higher degrees are generated from each format's rules ("High-order node orderings"). As acceptance tests, the generator must reproduce DOLFINx's Gmsh P3 tables: the 20-node tetrahedron after the A.11 conversion, and the 16-node quadrilateral, 64-node hexahedron, 40-node prism and 30-node pyramid unchanged. VTK prisms of degrees 3, 5 and 6 are checked against VTK-written fixtures.

### A.10 Sources and conformance setup

**Sources:**

- ndelement main at f8cbffe (nd-project/nd on Codeberg; GitHub mirror bempp/nd): `ndelement/src/reference_cell.rs` (A.1–A.3), `ndelement/src/orientation.rs` (A.6), `ndelement/src/ciarlet/lagrange.rs` (A.5).
- Scroggs, Brubeck, Dean, Dokken and Marsden, "DefElement: an encyclopedia of finite element definitions" ([arXiv:2506.20188](https://arxiv.org/html/2506.20188); published 2026): Definition 8, Conventions 1–2, Definition 9.
- Basix `cpp/basix/cell.cpp` (Basix numbering for A.11), plus `lattice.cpp` and `e-lagrange.cpp` (interior lattices).
- DOLFINx `cpp/dolfinx/io/cells.cpp` (A.8, A.9) and `cpp/dolfinx/mesh/permutationcomputation.cpp` (A.11).
- Symfem `symfem/references.py` at a pinned commit, whose simplex numbering equals ndelement's.
- meshio `gmsh/common.py`; Gmsh `GmshDefines.h`; VTK `vtkCellType.h` and `vtkXMLUnstructuredGridReader.cxx`.
- ndmesh's crate-level example (`ndmesh/src/lib.rs`) still lists second-order triangle points in the old (Basix) edge order. Test against ndelement's Lagrange element, not against that example.

**Conformance setup.** tetraloma writes its own definitions and follows the DefElement convention; ndelement is used only to check them, in a crate of its own.

- **tetraloma-refcell** holds tetraloma's constant tables, Lagrange generator and orientation-bit function. It depends only on tetraloma-dims.
- **tetraloma-conformance** lives in `conformance/`, is excluded from the main workspace, has its own Cargo.lock and is never published. It depends on tetraloma-dims, tetraloma-refcell and tetraloma-element by path (ADR-0077, ADR-0080), on ndelement by git at the pinned commit, and on BLAS/LAPACK source crates, because ndelement's own BLAS/LAPACK crates are dev-dependencies only.
- **Fixtures:** the conformance crate exports JSON fixtures to `tetraloma-refcell/tests/fixtures/` and `tetraloma-element/tests/fixtures/`, together with the pinned commits of ndelement, Basix, DOLFINx and Symfem. `scripts/fixtures/element/generate.py` writes the Basix fixtures (`gll_isaac.json` in tetraloma-refcell, `lagrange_basix.json` in tetraloma-element) from the pinned Basix and the Symfem DOF-count fixture (`hcurl_hdiv_dofs_symfem.json` in tetraloma-element) from the pinned Symfem, and refuses any other version (ADR-0077, ADR-0080). On 3D cells, `generate.py` bypasses Symfem's symbolic `IntegralMoment` dual-matrix construction to read sub-entity DOF counts directly, cross-checking 3D p = 1, 2 against unmodified Symfem on every run (ADR-0083). Both have a `--check` mode: hosted CI's conformance job runs the exporter's; the generator's needs the pinned Python environment (ADR-0077). The fixtures are committed, so ordinary `cargo test --workspace` needs neither BLAS nor a git dependency.
- **CI:** a separate job runs the conformance suite (and the `tools/defelement-verify` format, clippy and test checks; ADR-0084) on pushes touching `conformance/`, `tools/defelement-verify/`, `tetraloma-refcell/`, `tetraloma-element/` or `tetraloma-dims/`, nightly and on every ndelement pin bump (ADR-0083, ADR-0084). A failure means the convention moved, and calls for an explicit decision: follow the change (update tetraloma and re-export the fixtures) or keep the old pin.
- **Scope of comparison:**
    - sub-entity tables and orientation bits for all eight cells;
    - Lagrange point sets for intervals, triangles, quadrilaterals, tetrahedra and hexahedra, since ndelement has no prism or pyramid element;
    - prisms and pyramids against DOLFINx's Gmsh P3 maps and Gmsh fixtures.

    M1b lists the acceptance tests.

**Oracles for elements and grid functions (ADR-0071):**

- **ndelement** (the pin above): JSON fixtures for Lagrange tabulations and base transformations on the cells it offers, and direct in-process `conformance/` tests for N1curl and RT sub-entity closure spans on all four cells up to p = 8 (ADR-0077, ADR-0080).
- **Basix** (pinned in the Python environment): Isaac GLL points (`gll_isaac`), and the Lagrange tabulations of the cells and families ndelement lacks; its triangle and tetrahedron numbering is converted with A.11 (ADR-0077).
- **Symfem:** JSON fixture of sub-entity DOF counts for N1curl and RT on triangles, quadrilaterals, tetrahedra and hexahedra, p = 1–8, in DefElement numbering (`generate.py`; ADR-0080).
- **DOLFINx** (pinned, ADR-0007): interpolation of expressions, point values, submesh transfers and L2 norms.
- **Quadrature tables:** their sources and licences are recorded in `tetraloma-refcell/tables/sources.json`.
- **DefElement verification:** tetraloma is registered there after M12 through the standalone, zero-external-dependency CLI crate `tools/defelement-verify` (`tetraloma-defelement-verify`, installed via `cargo install --locked --git https://github.com/tetracl/tetraloma tetraloma-defelement-verify`; ADR-0084). It exposes `--version`/`-V` (matching `[workspace.package].version`), `entity-dofs --family <F> --cell <C> --degree <P> --variant <V>` (JSON `entity_dofs[dim][entity]` in DefElement numbering) and `tabulate --family <F> --cell <C> --degree <P> --variant <V>` (whitespace-separated `<n_points> <tdim>` + coordinates on stdin; `<n_points> <value_size> <dim>` + `{:.17e}` basis values transposed to DefElement's `[point][component][basis]` layout on stdout), with exit codes `0` (success), `1` (internal/I/O error), `2` (usage or malformed stdin) and `3` (`ElementError::Unsupported`).

DOF layouts are checked against tetraloma's own tables (A.4–A.6). Base transformations on prisms and pyramids and the `Legendre` variant have no oracle; they rest on the continuity, permutation, interpolation, orthonormality and tensor-factor tests of M11 (ADR-0077).

**Listing A.1 — conformance crate**

```text
tetraloma/                            main workspace
  Cargo.toml                       [workspace] members = [...], exclude = ["conformance"]
  tetraloma-refcell/
    tests/fixtures/*.json          exported by tetraloma-conformance (gll_isaac.json by generate.py), committed (ADR-0077)
  tetraloma-element/
    tests/fixtures/*.json          exported by tetraloma-conformance and by scripts/fixtures/element/generate.py, committed (ADR-0077)
  scripts/fixtures/element/
    generate.py                    the Basix and Symfem fixtures (ADR-0077, ADR-0080)
  ...
  conformance/                     tetraloma-conformance: own Cargo.lock, never published
    Cargo.toml
    src/lib.rs                     extern crate lines for BLAS/LAPACK
    src/bin/export_fixtures.rs     writes the ndelement fixtures of tetraloma-refcell and tetraloma-element (ADR-0077)
    tests/tables.rs                sub-entity tables, all eight cells
    tests/orientation.rs           bits vs ndelement::orientation::compute_orientation
    tests/lagrange.rs              point sets node by node, five cells, p <= 4
    tests/hcurl_hdiv.rs            N1curl and RT sub-entity closure spans vs ndelement, p <= 8 (ADR-0080)
```

```toml
# conformance/Cargo.toml
[package]
name = "tetraloma-conformance"
edition = "2024"
publish = false

[[bin]]                                                # (ADR-0083)
name = "export-fixtures"
path = "src/bin/export_fixtures.rs"

[workspace]                                            # (ADR-0083)

[dependencies]
tetraloma-dims = { path = "../tetraloma-dims" }        # (ADR-0077)
tetraloma-refcell = { path = "../tetraloma-refcell" }
tetraloma-element = { path = "../tetraloma-element" }  # (ADR-0080)
rlst = "0.6"                                           # ndelement's array type, for the exporter's tabulations (ADR-0077)
serde_json = "1"

[dependencies.ndelement]
git = "https://codeberg.org/nd-project/nd"
rev = "f8cbffea7796b968f4cb6327e016e440380a2222"   # main, 1 October 2026; never add `version =`

[target.'cfg(target_os = "linux")'.dependencies]
openblas-src = { version = "0.10", features = ["system"] }
lapack-src = { version = "0.13", features = ["openblas"] }
blas-src = { version = "0.14", features = ["openblas"] }

[target.'cfg(target_os = "macos")'.dependencies]
blas-src = { version = "0.14", features = ["accelerate"] }
lapack-src = { version = "0.13", features = ["accelerate"] }

[profile.dev]                                          # (ADR-0080, ADR-0083)
opt-level = 3

[profile.dev.package."*"]                              # (ADR-0080, ADR-0083)
opt-level = 3
```

```rust
// conformance/src/lib.rs
extern crate blas_src;
extern crate lapack_src;
#[cfg(target_os = "linux")]
extern crate openblas_src;
```

### A.11 Conversion to Basix and DOLFINx

| Entities | tetraloma / ndelement index i → Basix / DOLFINx index |
| --- | --- |
| Triangle edges | 2 − i |
| Tetrahedron edges | 5 − i |
| Tetrahedron faces | 3 − i |
| All other cells and entities; all vertices | identity |
| Symfem and DefElement | identical to tetraloma (no conversion) |

- **Node maps:** reorder the edge and face blocks of triangles and tetrahedra with the index conversion. The order within each block is unchanged, because each sub-entity keeps its vertex list and Basix places points inside an entity by the same rule as A.5.
- **Orientation bits:** DOLFINx stores faces first, with the reflection in the low bit, and defines its rotation count relative to both the local and the global minimum. Recompute DOLFINx bits from the vertex ids with DOLFINx's rule, rather than translating bit fields.
- **DOF transformations:** the base transformations of Scroggs, Dokken, Richardson and Wells (ACM TOMS 48(2), 2022, doi 10.1145/3524456) depend only on the sub-entity type, so they are identical in both numberings. Only the block of the cell transformation each one lands in moves.

## 21. Change log from the October 2026 draft

Revision history: revised design, 17 October 2026. It supersedes the draft "tetraloma Design B — Typed dimensions, runtime cells" of October 2026 and incorporates the consolidated design review of the same date. The table below maps every review finding to the place where it is fixed. Revision 2 of the same date adds the development environment: the development and test targets and milestone E0. Revision 3 adds SIMD vectorization of kernels through CubeCL vectors, with a benchmark milestone (M3s) that decides where vectors are used. ADR-0069 moved the implementation roadmap to `docs/roadmap.md` and retired Listing H1 (the working agreement for the earlier workflow); its code rules are in section 22, Conventions, and its operating rules in `AGENTS.md`. The rows below that cite Listing H1 or the roadmap are history.

All 44 findings of the consolidated design review are addressed. The table gives each finding's fix and the section that now contains it.

| Finding | Fix | Where |
| --- | --- | --- |
| BLK-1 | Kernel crates may use cubecl without runtime features; runtime types only in tetraloma-device | Workspace layout; Listing H1 |
| BLK-2 | `Comm`, `Serial` and `IndexMap` in tetraloma-parallel with MPI optional, built in M2 | Workspace layout; M2 |
| BLK-3 | `CellType` and `TopoDim` in tetraloma-dims; M1a type layer with a stub `Mesh`; `AnyMesh` and `DeviceGrid` in M3 | Listing B2; M1a, M3 |
| BLK-4 | Prism and pyramid layouts defined from DefElement; ndelement point-set comparison limited to five cells | Reference cells; A.5; A.10 |
| MAJ-1 | Inclusive scan minus 1; one sort across blocks; emission-index payload; owned-first renumbering | Topology construction |
| MAJ-2 | Owners chosen among owned-cell holders; candidates need all vertices shared; numbers flow forward | Topology construction |
| MAJ-3 | Origin ids define orientation | Reference cells; A.6; pipeline stage 8 |
| MAJ-4 | Locality ordering (stage 7) before numbering (stage 8) | Parallel creation pipeline |
| MAJ-5 | Reverse scatter by sort and segmented reduce | Listing S2 |
| MAJ-6 | `QuadRule` per cell type; `BlockFields` per block | Listing B4b |
| MAJ-7 | `Real` with `widen`/`narrow`; no clash with `cubecl::prelude::Scalar` | Listing B3 |
| MAJ-8 | `CommDyn` defined; generic `CommExt` | Listing S2 |
| MAJ-9 | Accessors return `Err` until created; `DeviceBuffer` not `Clone` (`share`, `deep_clone`); `AnyMeshRef` | Listings B6, B7, S1 |
| MAJ-10 | `Comm` without `Send + Sync`; `Mpi` in an `Rc`; CI on MPICH and Open MPI | Listing S2; CI matrix |
| MAJ-11 | `pseudo_inverse_jacobians`, `facet_normals`; parity-propagation orientation; manifold-only scope (Q5) | Listing B4; Geometry |
| MAJ-12 | `calculate_cube_count_elemwise`; checked arithmetic | Listing B5; Device limits |
| MAJ-13 | u32-word sort keys; reduce-then-scan; no 64-bit atomics | Device primitives |
| MAJ-14 | Precision policy; f32 tests on every backend | Device model; Testing |
| MAJ-15 | Allocation checks; chunked `QuadField`; buffer-count rule | Listings S1, B4b; Device limits |
| MAJ-16 | Backend table; `metal` feature; Vulkan and Metal CI jobs | Supported backends; CI matrix; M0 |
| MAJ-17 | Gmsh content, tag-matching and D_GEO rules | Import and export |
| MAJ-18 | coupe removed; block partitioner plus vendored METIS as CI default (Q3) | Partitioning; Risks |
| MAJ-19 | ptscotch-sys, parmetis-sys and `mpi::ffi` wrappers in scope | Partitioning; MPI bindings; M6, M7 |
| MAJ-20 | Every acceptance test automated and measurable | Implementation roadmap |
| MAJ-21 | BLAS/LAPACK source crates and `extern crate` lines in the conformance crate | Listing A.1 |
| MIN-1 | One host thread per rank | Streams and threading |
| MIN-2 | E0599 codes; `boundary().boundary()` compiles | Listing B10 |
| MIN-3 | Markers derive `PartialEq`, `Eq`, `Hash` | Listing B1 |
| MIN-4 | `Sealed`, `Codim0` and `TopoDim` impls; `WrongCellDim`; minimal struct bounds; `Cell1`–`Cell3` naming | Listings B1–B3 |
| MIN-5 | `$crate` paths in `with_mesh!`; `tdim()` and `gdim()` methods | Listings B4, B6 |
| MIN-6 | `GeomLayout` derives; u32 runtime scalars | Listing B5 |
| MIN-7 | `num_owned`, `num_ghosts`, `num_local` | Listing S2 |
| MIN-8 | Column-major layout comments; `read_node` documents its cost | Listings B4, B9 |
| MIN-9 | tetraloma-mpi-tests crate; explicit exceptions in CLAUDE.md | Workspace layout; Listing H1 |
| MIN-10 | `CudaAllocator::Sync`; `&mut` collectives noted | Transports |
| MIN-11 | MSRV declared only in CubeCL's workspace | Risks |
| MIN-12 | About 24 monomorphisations; tabulation wording; own LU; prism quadrature | Design rationale; Geometry |
| MIN-13 | hdf5-metno with `mpio` | Import and export; Workspace layout |
| MIN-14 | Map-direction warning | A.9; High-order node orderings |
| MIN-15 | VTU version 2.2 | Import and export; A.8 |
| MIN-16 | Gmsh pyramid ids 118–124 | A.7 |
| MIN-17 | "Gmsh P3 tables" named; VTK P3 prisms via fixtures | A.9; High-order node orderings |
| MIN-18 | Symfem pin; DefElement citation; no `version =` on the ndelement git dependency | A.10; Listing A.1 |
| MIN-19 | Python bindings removed | Summary; Requirements; Workspace layout; Roadmap |

**Other changes made while consolidating:**

- The DOF-transformation reference is now Scroggs, Dokken, Richardson and Wells (ACM TOMS 2022). The draft's "arXiv:2607.08172" could not be verified.
- Draft milestones M1 and M1b are now M1a (type layer) and M1b (reference cells), because tetraloma-refcell builds on tetraloma-dims.
- `Real` is defined in tetraloma-device and re-exported by tetraloma.
- GLL points are offered on tensor cells only, matching ndelement.
- Coordinates are stored relative to a global origin; `measure` returns f64.
- Edge submeshes of 3D meshes are supported.
- The new tetraloma-testing crate provides the test-device selection and the mesh generators.

**Revision 2 (17 October 2026): development environment.**

- New milestone E0 (development environment), before M0.
- Development and test targets: the local Mac (CPU runtime and Metal on every change; ADR-0034), Locust (CUDA for routine runs, reviews and benchmarks), Kathleen (CPU-only runs, AVX-512 CPU benchmarks, two-node MPI), Myriad D nodes (CPU fallback), Myriad V100 and A100 (multi-GPU, comparisons, fallback), and hosted CI for Linux CPU, Vulkan and MPI.
- CUDA toolkit and driver rules for V100 and for the driver's PTX JIT.
- The remote-test runner `scripts/hpc/remote-test.sh` and the probe `tools/env-check/`.
- Updated: requirements, fixed decisions, supported backends, testing targets, workspace layout, CI matrix, the M0, M7, M8 and M10 acceptance tests, and the risks.

**Revision 3 (17 October 2026): SIMD vectorization.**

- Requirement: CPU performance through SIMD where benchmarks show a gain; fixed decision 11 (SIMD only through CubeCL vectors).
- New section "Vectorization and CPU execution": CubeCL's vector model, how the CPU runtime runs kernels, `LaunchPlan` and `VectorPolicy` (Listing S2), padding and tiles, the candidate list, determinism across vector sizes and the benchmark protocol.
- `DeviceBuffer` padding and `vector_arg` (Listing S1); the tiled `QuadField` (Listing B4b); the vectorized Jacobian kernel (Listing B5).
- New milestone M3s (SIMD vectorization and benchmarks) and the tetraloma-bench crate; E-vectors move from M9 to M3; updated M2, M3, M6, M9 and M10, the testing section, the CI matrix, the working agreement and the risks.

## 22. Conventions

These rules apply to all code in the workspace (ADR-0069). They were the code rules of the working agreement (Listing H1 and `CLAUDE.md`); where the two differed, this text follows `CLAUDE.md`. Operating rules (test targets, runs, remote runs, procedures) are in `AGENTS.md`.

- Toolchain: stable Rust 1.99, pinned in rust-toolchain.toml.
- CubeCL: cubecl and cubecl-runtime in [workspace.dependencies], at the pin of section 2, fixed decision 2.
  cubecl-common and cubecl-environment in tetraloma-device/Cargo.toml and cubecl in
  tools/env-check/Cargo.toml have the same version and move with them (ADR-0109).
  - Crates that define or launch kernels may depend on cubecl without runtime features.
  - Runtime types (runtime structs, get_resource, cubecl-runtime), host SIMD intrinsics
    (`src/simd/`) and `rayon` pool ownership only in tetraloma-device (ADR-0092).
  - Never add a Runtime type parameter to a public type; use `tetraloma_device::Client` (from
    M24; `cubecl::prelude::Client` through M23; ADR-0092).
  - Runtime features only in tetraloma-testing-base, tetraloma-testing, examples, benches and binaries
    (`gpu-aware-cuda` is reserved, ADR-0059; there is no runtime feature for the CPU, ADR-0074, ADR-0092, ADR-0096, ADR-0106).
- Kernels:
  - launch shape (cube count, cube dim, vector size, items per unit) only from LaunchPlan;
    usize arithmetic with overflow checks;
  - at most six buffers; no 64-bit atomics; no float atomics;
  - no assumption of forward progress between workgroups (no decoupled look-back);
  - never assume a plane size; correct for plane size 1;
  - results bitwise deterministic.
- DOF transformations are never fused into evaluation kernels. Complex values are pairs of
  reals, with complex arithmetic written out in a fixed order; CubeCL's complex types are not
  used (ADR-0071).
- SIMD: on GPUs, only through CubeCL `Vector<F, N>` in kernels; on CPUs from M24, in-house
  `core::arch` intrinsics quarantined exclusively inside `tetraloma-device/src/simd/` (Scalar,
  AArch64 NEON, x86-64 AVX2+FMA, x86-64 AVX-512 on stable Rust 1.99, behind a safe internal trait
  with runtime feature detection and `SAFETY` comments; zero external SIMD crates, no nightly
  `std::simd`, no intrinsics outside that module; ADR-0092).
  - kernels on the candidate list are generic over N: Size and correct for N = 1 (and native CPU
    kernels pass Scalar vs. native SIMD bitwise parity with explicit FMA discipline; ADR-0092);
  - lanes are independent items (cells, elements); no cross-lane operations except
    fixed-order reductions and fixed-order in-vector prefixes; no branches on lane values
    (use arithmetic masks);
  - vector sizes come from VectorPolicy (vector-policy.toml), changed only with benchmark
    data in docs/perf/vectorization.md;
  - from M10, vector-policy.toml and degree-policy.toml hold four generic sets (Cpu and Gpu,
    for f32 and f64), good enough on every benchmark platform, never one set per platform
    (ADR-0058); so does tetraloma-function/degree-policy.toml (ADR-0071). The `[Cpu]` entries
    are measured on the native CPU backend (section 8, "Benchmarks"; ADR-0106), and the older
    CubeCL CPU records stay under `docs/perf/` as history (ADR-0092, ADR-0096).
- Precision: every kernel test runs in f32 and, where supported, f64.
  Tolerances: 1e-12 relative (f64), 1e-5 (f32).
- Host setup/reference maths generic over F: Real uses widen()/narrow() or f64, never F's own
  methods (native CPU numerical backend kernels compute directly in f32 or f64 as requested;
  ADR-0092).
- Orientation always uses origin ids, never local or post-partition global ids.
- MPI tests: crate tetraloma-mpi-tests ([[test]] targets, harness = false),
  run via scripts/mpi-test.sh 1 2 3 4 under MPICH and Open MPI; the scripts check that
  the world size equals the rank count requested (ADR-0068).
- ndelement is a dependency of conformance/ only (outside the workspace). Never add it to a
  library crate, and never add `version =` to its git dependency.
- tetraloma-element is host-only f64 code without CubeCL; element tables reach kernels as
  comptime values or as uploads on first use (ADR-0071).
- Host<->device copies in library code only for I/O (including the upload of input arrays
  at mesh creation, and of quadrature points and tabulations when a rule is created or a
  tabulation is first cached, including the 1D tabulations and lexicographic node
  permutations of sum-factorised kernels), explicit to_host()/read_node(), the count read
  of run-length and unique-by-key, the per-block read that finishes measure in f64, the
  debug-build index checks of gather, scatter, pack and unpack, the host-staged halo exchange, the
  boundary-entity ownership exchange of entity creation (the candidate count, keys and the
  local indices of owned candidates to the host; owners, global numbers and ghost
  placements back), the upload of an IndexMap's send and receive index lists when its first
  scatterer is created, and of a scatterer's reverse lists when it is created, and the
  vertex shared flags at mesh creation (ADR-0026, ADR-0028); in submesh creation, the
  per-block count reads of compaction (and of each physical group of the child's tags), the
  agreed TooLarge, NonManifold and InteriorFacet flags (with the parent blocks that hold a
  child's parent cell, read in the same transfer), the child ghost lists for
  IndexMap::with_ghosts, the child sharer rows of shared vertices and the node-owner
  candidates of shared nodes to the host, their owners, child global numbers and ghost
  placements back, the upload of the closure node maps and the child's vertex shared flags;
  in orient, the per-round change flag, the agreed error flags, the per-component (label,
  sum, open) records and the flip decisions back; and the upload of a geometry block's
  expansion coefficients, or of the coefficient factors and node permutation of a
  sum-factorised pull-back, when the pull-back first uses it; in tetraloma-function, the
  upload of an element's coefficients, interpolation matrix, DOF-transformation blocks,
  host-folded weighted element tabulations (`PointSet::tabulate_element_weighted`, cached per
  `(ElementKey, nderivs)` on `PointSet`; ADR-0087) and
  tensor factors when a kernel first uses them, the per-block entity-to-DOF offset and
  pre-composed signed-permutation tables uploaded when `FunctionSpace::new` builds its
  dofmaps, the host-staged exchange of a function space's per-block DOF offsets, and the
  download of interpolation points and upload of values in `interpolate_host`; in
  tetraloma-graph, the upload of input graphs (`from_graph`, `from_dist`), the read-back of
  `quality` (including its `max_part` range-check scalar read; ADR-0090) and final parts
  (`partition_on` / `Partitioner::partition`), the scalar count reads of coarsening (`matched` per
  round, `unmatched`, `n_coarse`, `m_kept`, `max_wdeg`; ADR-0090), the host-staged exchange
  of coarse interface rows and ghost lists when building a coarse level's `IndexMap`, gathering
  levels of at most 2^22 (or 2^24 when stalled) vertices to rank 0 and scattering parts back,
  reading the coarsest graph to the host and uploading its partition, and in refinement reading
  back the cut, part weights and (on distributed levels) `(part, class)` weights and uploading
  per-rank rebalancing cutoffs (halo exchanges use `Scatterer`, already allowed) (ADR-0039,
  ADR-0040, ADR-0042, ADR-0049, ADR-0071, ADR-0085, ADR-0086, ADR-0090).
- FFI declarations only in *-sys crates. FFI calls only in tetraloma-comm (MPI; ADR-0074),
  tetraloma-device (GPU-aware; the macOS performance-core count, ADR-0017) and tetraloma-partition
  (Scotch, PT-Scotch, ParMETIS; ADR-0029), behind safe wrappers; a -sys crate's own tests
  and examples may call its declarations (ADR-0039). Every unsafe block needs a SAFETY comment.
- Foundation errors (`CommError`, `DeviceError`, `ParallelError`, `PartitionError`, `GraphError`)
  are `#[non_exhaustive]`, so their conversions into one another and into `GridError` end in an
  `unreachable!` arm (`GraphError` converts from the first four and `ServerError`, and into
  `PartitionError` inside `DeviceMultilevel`'s `Partitioner` implementation rather than directly
  into `GridError`). A task that adds a variant adds its arm to every one of those conversions,
  and to the `GridError` variant it maps to, in the same task. The defining crate's unit test,
  which matches its own enum without a wildcard, names the conversions (ADR-0078, ADR-0086).
- User documentation (ADR-0067): the book lives in docs/user/ (docs/README.md says which
  documents are for users and which for developers). Public items of the thirteen published
  library crates are documented for users (ADR-0071, ADR-0074, ADR-0086):
  - no developer citations (docs/ paths, ADR numbers, plan questions, milestone ids) in
    `///` or `//!`; the provenance goes in a `//` comment directly above the doc comment;
  - a link to a book section (absolute URL under the site) on each crate root, public
    module, type, trait, constant, static, function and macro, inherent method and method
    of a trait defined in these crates;
  - a running `# Example` doctest (not ignore, not no_run) on each such function and method,
    or an entry with a reason in docs/user/doc-audit-allow.toml;
  - maths in Unicode with the book's symbols, linking to the book for derivations.
- A milestone that adds or changes public items documents them so and updates the book in
  the same task; scripts/check-user-docs.sh passes at the review.

## 23. Protected paths

A change of behaviour in these paths stops a task until the maintainer decides (ADR-0069). Each row names the check that guards it.

| Path | What must not change | Check |
| --- | --- | --- |
| `tetraloma-device/vector-policy.toml`, `tetraloma-geometry/degree-policy.toml` | the four generic sets; entries change only with benchmark records in `docs/perf/` (ADR-0058; M26 refreshes `[Cpu]` entries for the native CPU backend while keeping `[Gpu]` byte-identical and archiving historical CubeCL CPU records under `docs/perf/` once `cubecl-cpu` is removed, ADR-0092, ADR-0096) | `cargo test -p tetraloma-device --test integration policy::`; `cargo test -p tetraloma-geometry --test integration strategy::degree_policy_has_four_sets`; `cargo test -p tetraloma-bench --test perf_record`; `cargo test -p tetraloma-bench --test high_order_record` (ADR-0070); from M26.T2 also `cargo test -p tetraloma-bench --test m26_cpu_record`, and the older record tests check `[Gpu]` here and `[Cpu]` in `tetraloma-bench/history/` (ADR-0106) |
| `tetraloma-refcell/tests/fixtures/`, the ndelement pin in `conformance/Cargo.toml` | the reference-cell conventions exported from ndelement, and the Isaac GLL points written from Basix (`gll_isaac.json`, A.10; ADR-0077) | `cargo test -p tetraloma-refcell --test integration fixtures::`; `cargo test --manifest-path conformance/Cargo.toml`; `scripts/fixtures/element/generate.py --check` (with the pinned Python environment; ADR-0077) |
| `tetraloma-io/tests/fixtures/` | the committed Gmsh and VTK corpus written by the pinned tools | `cargo test -p tetraloma-io --test integration gmsh_corpus::`; `cargo test -p tetraloma-io --test integration vtk_fixtures::` |
| `rust-toolchain.toml`, the `cubecl` and `cubecl-runtime` pins in `Cargo.toml`, the `cubecl-common` and `cubecl-environment` pins in `tetraloma-device/Cargo.toml`, the `cubecl` pin in `tools/env-check/Cargo.toml` | Rust 1.99; every CubeCL pin at the version of section 2, fixed decision 2 (ADR-0109); a default build free of ndelement, BLAS and MPI | `scripts/check-workspace-deps.sh` (the forbidden dependencies). The pins have no automated check: a change to them shows in the diff and is a design change (section 2, fixed decision 2; section 22) (ADR-0070) |
| `scripts/mpi-test.sh`, `scripts/run-examples.sh` | every MPI run checks the world size (ADR-0068) | `scripts/check-rank-guard.sh` |
| names in tracked paths and content | the project name and its allowlist (ADR-0066) | `scripts/check-name.sh` |
| `tetraloma-function/degree-policy.toml` | the four generic sets; entries change only with benchmark records in `docs/perf/` (ADR-0071; M26 refreshes `[Cpu]` entries for the native CPU backend while keeping `[Gpu]` byte-identical and `Interpolate` at `[[1, "loops"]]` until M16, ADR-0092) | `cargo test -p tetraloma-function --test integration policy::`; `cargo test -p tetraloma-bench --test function_policy_record` (ADR-0087); from M26.T2 also `cargo test -p tetraloma-bench --test m26_cpu_record`, as above (ADR-0106) |
| `tetraloma-element/tests/fixtures/` | the oracle values exported from ndelement, Basix and Symfem (ADR-0071) | `cargo test -p tetraloma-element --test integration fixtures::`; the exporter's and the generator's `--check` (A.10; ADR-0077) |
| `tetraloma-refcell/tables/` | every stored quadrature table and its source and licence entry (ADR-0071) | `cargo test -p tetraloma-refcell --test integration quadrature_tables::` |

## 24. Open questions

What the design leaves undecided; an agent that meets one stops and asks (ADR-0069).

- The throughput target of the comparison benchmarks (section 8, **Comparison frameworks**): set after M17's first measurement (ADR-0071).
- Whether N1curl and RT are ever needed on prisms and pyramids. If they are, the pyramid family must form an exact sequence with the Lagrange space of Definition 9 (ADR-0071).
- Whether a native partitioner replaces the vendored METIS as CI default and PT-Scotch as production default (fixed decision 9; section 12, **Default choice**): decided with the records of M21 and M22 (ADR-0086).
- Whether vertex separators are computed on devices: decided with the records of M23 and the needs of the linear algebra library (ADR-0086).

## 25. Glossary

The terms and symbols of the user book's glossary (`docs/user/src/glossary.md`) apply here (ADR-0069). Terms used only in the design and the agent rules:

- **Standing matrix:** the runs every milestone keeps (ADR-0057, amended by ADR-0073, ADR-0093, ADR-0100, ADR-0102, ADR-0103 and ADR-0104): the CPU backend and Metal on every change (host-only `full`-tier changes scoped mechanically via `cargo metadata` when hosted CI runs, ADR-0073; routine `quick`/`full` CPU builds, `clippy` and CPU tests may offload to `a4000` via `scripts/remote-dev.sh` when hosted CI runs while macOS-specific checks, Metal and full local Mac CPU + Metal gates stay on the Mac, ADR-0093; on a task pull request hosted CI is the workspace CPU run, ADR-0100), Locust after kernel tasks, MPI on 1–4 ranks under both flavours (Open MPI in the pull request set, both in the nightly set, which is green on the gate's commit; ADR-0103), MPI on CUDA on 2 and 4 ranks at a gate where it is due (ADR-0104), f32 and f64, scalar and widest vector sizes, the review targets. At a gate, the runs take one hour as a target and two hours at most, and are reduced and recorded by the rules of ADR-0102; a backend, a precision, an acceptance row, an MPI flavour or a code path that no other run reaches is cut only by the maintainer's decision. A machine's run at a gate is due when a change that matters to it was made since its last recorded pass; otherwise the gate cites that pass (ADR-0103). From M27, the fixture in `interop/` runs on Metal and on CUDA at a gate when tetraloma-device, `interop/` or the CubeCL pin has changed since its last recorded pass, and after every change of the CubeCL pin; otherwise the gate cites that pass (ADR-0110). On CUDA and Metal the degree-dependent device tests run at the gate degrees, p = 1, 2, 4, 5 and 8, on pyramids at p = 1–3 and `sumfact` at p = 1, 2, 4, 8, 12, 16 and 20; the native CPU backend and the host-only tests keep their full ranges, and a task still runs the whole range of a new acceptance test once on every backend its row names (ADR-0103).
- **Full-range runs:** the CUDA and Metal runs of the degrees a gate leaves out: p = 3, 6 and 7, the launch checks at p = 9 and 10, and every `sumfact` degree (ADR-0103). A run is due when seven days have passed since its last pass and a kernel, launch code, tetraloma-device, a policy file or the CubeCL pin has changed since; the CUDA run is checked when a task starts and at a gate, the Metal run at a gate or when the maintainer says the Mac is free. The GitHub issue "Full test runs" records the last pass of each run, and of the gate runs of the standing matrix, with commit and machine; `scripts/full-tests-due.sh` prints the runs that are due. A gate does not pass while a run is due.
- **Foundation crates:** tetraloma-comm, tetraloma-device, tetraloma-parallel, tetraloma-partition and tetraloma-graph, the published crates below the mesh (dependency rule 9; ADR-0074, ADR-0078, ADR-0086).
- **Candidate protocol:** how benchmarks time and choose among candidates; section 8, "Benchmarks".
- **Benchmark platform:** a machine and backend the policies are measured on; sections 8 ("Benchmarks") and 17.
- **Cpu and Gpu device classes:** the two `DeviceClass` variants the vector and degree policies are keyed on; section 8 (ADR-0058).
- **L-vector, E-vector:** a function's coefficients once per DOF ([owned | ghost]), and once per cell and local DOF (cells fastest); MFEM's terms (ADR-0071).
- **Polyset superdegree:** the degree convention of section 26 (ADR-0071).
- **Base transformation, signed-permutation fold:** section 26; section 28 (ADR-0071).
- **Edge cut, imbalance:** the weight of the edges between different parts, and the heaviest part's weight over the mean part weight, minus one (sections 33–34) (ADR-0086).
- **Level:** one graph of a multilevel hierarchy; level 0 is the input (section 34) (ADR-0086).
- **Separator tree, fill:** section 35 (ADR-0086).
- **Native CPU backend:** tetraloma's built-in host SIMD CPU backend (`tetraloma-device/src/simd/` `core::arch` intrinsics + centralized `rayon` pool on 64-byte-aligned native `DeviceBuffer` storage), the CPU backend of tetraloma; CubeCL serves GPUs only (ADR-0092, ADR-0096, ADR-0106).

The user book's glossary gains element, DOF, map type, Piola map and grid function in the same milestones (ADR-0071).

## 26. Finite elements

### Purpose

Finite elements in Ciarlet's sense on the reference cells of section 6: Lagrange elements for continuous and discontinuous Galerkin methods, and first-kind Nédélec (N1curl) and Raviart–Thomas (RT) elements, at arbitrary degree. They come with the maps between reference and physical cells for D_TOP ≤ D_GEO, and with the DOF transformations that make neighbouring cells agree. tetraloma-element computes them on the host in f64, independently of ndelement (fixed decision 4). Sections 27–32 and downstream FEM and BEM crates use them (ADR-0071).

### Interface

**Listing E1 — finite elements (tetraloma-element; additions to tetraloma-refcell)**

```rust
// tetraloma-element: host only, f64; depends on tetraloma-dims and tetraloma-refcell.

/// One value per family on every cell type. On quadrilaterals and hexahedra, N1curl and
/// RaviartThomas are the tensor-product spaces (DefElement: RTCE and RTCF; NCE and NCF).
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Family { Lagrange, N1curl, RaviartThomas }

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Variant {
    /// Point evaluations at a tetraloma-refcell point family.
    Nodal(NodeFamily),
    /// Lagrange: orthonormal basis with integral-moment DOFs; discontinuous spaces only.
    /// N1curl and RaviartThomas: Legendre moments on every sub-entity; their only variant.
    Legendre,
}

#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MapType { Identity, CovariantPiola, ContravariantPiola, L2Piola }

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TransformationKind { Identity, SignedPermutation, Dense }

/// Generators of a sub-entity's reorientations (A.6): reversal of an interval; rotation and
/// reflection of a triangle or quadrilateral.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Generator { Reversal, Rotation, Reflection }

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ElementKey { pub family: Family, pub cell: CellType, pub degree: u32, pub variant: Variant }

/// A Ciarlet element on one reference cell, in f64. Built once per key, kept in a process-wide
/// thread-safe cache.
pub struct Element { /* private */ }   // implements Debug (ADR-0077)
impl Element {
    /// Errors are cached per key, as elements are (ADR-0077).
    pub fn get(key: ElementKey) -> Result<Arc<Element>, ElementError>;
    pub fn key(&self) -> ElementKey;
    pub fn map_type(&self) -> MapType;
    /// 1 for Lagrange; tdim for N1curl and RaviartThomas.
    pub fn reference_value_size(&self) -> usize;
    /// Number of DOFs.
    pub fn dim(&self) -> usize;
    /// Interior DOFs of sub-entity (d, e); over all (d, e) they partition 0..dim. Panics if (d, e)
    /// is out of range (ADR-0077).
    pub fn entity_dofs(&self, d: usize, e: usize) -> &[usize];
    /// DOFs on the closure of (d, e), by ascending sub-entity dimension, then index. Panics as
    /// entity_dofs (ADR-0077).
    pub fn entity_closure_dofs(&self, d: usize, e: usize) -> &[usize];
    pub fn discontinuous_only(&self) -> bool;
    /// The smallest Lagrange degree whose space contains this element's space.
    pub fn embedded_superdegree(&self) -> u32;
    /// The basis in tetraloma-refcell's orthonormal set: [dim][component][polyset] (row-major
    /// [dim][reference value size · polyset dim]; ADR-0080).
    pub fn coefficients(&self) -> &[f64];
    /// [derivative][point][basis][component], derivatives in tetraloma-refcell's order; nderivs is 0 or 1
    /// (Derivative orders; ADR-0072). nderivs is checked first; a point array whose length is not a
    /// multiple of tdim gives ElementError::RefCell(PointsShape), and no points an empty table (ADR-0077).
    pub fn tabulate(&self, points: &[f64], nderivs: u32) -> Result<ElementTabulation, ElementError>;
    /// Reference points [m][tdim] and the matrix [dim][point][component] (row-major
    /// [dim][m · reference value size]; ADR-0080) such that the DOF values of a reference
    /// function û are M û(points) with û(points) in [point][component] order.
    pub fn interpolation_points(&self) -> &[f64];
    pub fn interpolation_matrix(&self) -> &[f64];
    pub fn transformation_kind(&self) -> TransformationKind;
    /// The factor of M_c (DOF transformations) for `generator` on sub-entities of type `entity`;
    /// None if the cell has no lower-dimensional sub-entities of that type, the element has no
    /// interior DOFs on them, or `generator` does not apply to `entity` (ADR-0077).
    pub fn base_transformation(&self, entity: CellType, generator: Generator) -> Option<&BaseTransformation>;
    /// Quadrilaterals and hexahedra only.
    pub fn tensor_factors(&self) -> Option<&TensorFactors>;
}

#[derive(Clone, Debug, PartialEq)]   // (ADR-0077)
pub struct ElementTabulation {
    pub nderivs: u32, pub num_points: usize, pub dim: usize, pub value_size: usize,
    pub values: Vec<f64>,   // [derivative][point][basis][component]
}

/// Acts on the interior DOFs of one sub-entity, from canonical to cell-local order: y = M x (ADR-0077).
#[derive(Clone, Debug, PartialEq)]   // (ADR-0077)
pub enum BaseTransformation {
    /// y[i] = −x[perm[i]] if negate[i], else x[perm[i]] (ADR-0077).
    SignedPermutation { perm: Vec<u32>, negate: Vec<bool> },
    Dense { n: usize, matrix: Vec<f64> },   // row-major n × n: y[i] = Σ_j matrix[i·n + j] x[j] (ADR-0077)
}

/// A factor (kind, d) spans P_d on [0, 1], with d + 1 functions (Tensor factors; ADR-0077).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Factor1d { NodalH1(NodeFamily), MomentH1, LegendreL2 }

#[derive(Clone, Debug, PartialEq, Eq)]   // (ADR-0077)
pub struct TensorFactors {
    pub factors: Vec<Vec<(Factor1d, u32)>>,   // [component][direction]: kind and degree
    pub lexicographic: Vec<Vec<usize>>,       // [component][tensor index] -> element DOF
    /// Per-component sign flip: if true, negate the tensor product for that component (ADR-0080).
    pub negate: Vec<bool>,
}
impl TensorFactors {
    /// [derivative][point][basis] of one 1D factor at points of [0, 1].
    pub fn tabulate_1d(&self, component: usize, direction: usize, points: &[f64], nderivs: u32) -> Vec<f64>;
}

/// Implements Display, std::error::Error and From<RefCellError> (ADR-0077).
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq)]
pub enum ElementError {
    Unsupported { family: Family, cell: CellType, degree: u32, variant: Variant },
    RefCell(RefCellError),
}

// tetraloma-refcell: additions.
pub mod polyset {
    /// tetraloma-refcell's orthonormal set of `degree` on `cell`: [derivative][basis][point].
    /// Basis order: on triangles and tetrahedra, Dubiner (i, j[, k]) order with the degree <= p - 1
    /// subset matching `polyset(cell, p - 1)` in the same order; on quadrilaterals and hexahedra,
    /// x-fastest tensor products `j_0 + (p + 1)(j_1 + (p + 1) j_2)` of 1D Legendre polynomials
    /// (ADR-0083).
    pub fn tabulate(cell: CellType, degree: u32, points: &[f64], nderivs: u32) -> Vec<f64>;
    pub fn dim(cell: CellType, degree: u32) -> usize;
}
/// Dense LU with partial pivoting, in f64.
#[derive(Debug)]   // (ADR-0077)
pub struct DenseLu { /* private */ }
impl DenseLu {
    pub fn factor(a: Vec<f64>, n: usize) -> Result<Self, RefCellError>;
    /// b is row-major n × nrhs (b[i·nrhs + j]); n = 0 or nrhs = 0 with an empty b is a no-op (ADR-0077).
    pub fn solve(&self, b: &mut [f64], nrhs: usize);
}
// NodeFamily becomes #[non_exhaustive]; NodeFamily::Gll is accepted on triangles, tetrahedra and
// prisms (section 6).
```

tetraloma-function converts `ElementError` into `GridError::UnsupportedElement { family, cell, degree, variant }`. The fields are `&'static str` names and the degree, because tetraloma-topology does not depend on tetraloma-element (ADR-0074).

### Behaviour and invariants

**Families, cells and degrees:**

| Cell | Lagrange (H1), DG | N1curl (H(curl)) | RT (H(div)) | Degrees |
| --- | --- | --- | --- | --- |
| interval | P_p | – | – | 1–20 (DG 0–20) |
| triangle | P_p | N1curl_p | RT_p | 1–15 (DG 0–15) |
| quadrilateral | Q_p | RTCE_p | RTCF_p | 1–20 (DG 0–20) |
| tetrahedron | P_p | N1curl_p | RT_p | 1–15 (DG 0–15) |
| hexahedron | Q_p | NCE_p | NCF_p | 1–20 (DG 0–20) |
| prism | the DefElement prism space | – | – | 1–15 (DG 0–15) |
| pyramid | DefElement Definition 9 | – | – | 1–8 (DG 0–8) |

Any other combination of family, cell, degree and variant returns `ElementError::Unsupported`. Sections 29 and 30 state the degrees up to which the device kernels are verified.

**Degree convention.** The degree is the polyset superdegree, as in Basix:

- degree 1 is the lowest-order Lagrange, N1curl, RT, RTCE, RTCF, NCE and NCF;
- degree 0 is the lowest DG.

With this convention, the traces of degree-p elements on a shared entity are the same space for every pair of cell types.

**Construction:**

- **Polynomial sets** are coefficients in tetraloma-refcell's orthonormal sets. Vector spaces are obtained by projection with a rule exact for the products:
    - N1curl on simplices, degree p: P_{p−1}^d ⊕ {q ∈ P̃_p^d : q · x = 0};
    - RT on simplices, degree p: P_{p−1}^d ⊕ x P̃_{p−1};
    - on quadrilaterals, RTCE_p has components in Q_{p−1,p} × Q_{p,p−1}, and RTCF_p the reverse; on hexahedra, the analogous NCE_p and NCF_p.
- **DOFs** are point evaluations (Nodal variants) or integral moments (Legendre, and every N1curl and RT element). Moments on a sub-entity are taken against an orthonormal basis of the sub-entity's moment space. That space is defined on the sub-entity itself and mapped into the cell by the sub-entity map, so cells of different types define identical DOFs on a shared entity.
    - N1curl: tangential moments against P_{p−1} on edges; tangential vector moments against P_{p−2}² on triangular faces and Q_{p−1,p−2} × Q_{p−2,p−1} on quadrilateral faces; moments against P_{p−3}³ in the interior of tetrahedra, P_{p−2}² in the interior of triangles, Q_{p−1,p−2} × Q_{p−2,p−1} in quadrilaterals (`RTCE_p`), and Q_{p−1,p−2,p−2} × Q_{p−2,p−1,p−2} × Q_{p−2,p−2,p−1} in hexahedra (`NCE_p`) (ADR-0083).
    - RT: normal moments against P_{p−1} on simplex facets and Q_{p−1} on quadrilateral faces; moments against P_{p−2}^d in simplex interiors, Q_{p−2,p−1} × Q_{p−1,p−2} in quadrilaterals (`RTCF_p`), and Q_{p−2,p−1,p−1} × Q_{p−1,p−2,p−1} × Q_{p−1,p−1,p−2} in hexahedra (`NCF_p`) (ADR-0083).
- **The dual basis** comes from inverting the square `dim × dim` matrix D with `DenseLu` in f64: for scalar Lagrange, D_ij = l_i(ψ_j) over the orthonormal set ψ; for vector subspaces, D_ij = l_i(w_j) over an L²-orthonormal basis w_j of the projected subspace (`S` in `[dim][component][polyset]` layout), giving basis coefficients C = Yᵀ S where D Y = I (ADR-0083).
- **Tensor cells** assemble their elements from 1D factors, so only 1D elements are inverted; the dense construction is used there only by tests, for p ≤ 8.

**Derivative orders** (ADR-0072). `nderivs` is 0 or 1. Block 0 of a tabulation holds the values and block 1 + d the derivative along ξ_d, as in tetraloma-refcell. Above 1, `Element::tabulate` returns `ElementError::RefCell(RefCellError::UnsupportedDerivativeOrder)`; `polyset::tabulate` and `TensorFactors::tabulate_1d`, which return no `Result`, panic, as they do for a point array whose length is not a multiple of the dimension. Higher orders are a later extension. Their blocks will follow those of the first derivatives by total order, and within one order by decreasing power of ξ_0, then of ξ_1 (the order of ndelement and Basix), so the blocks of orders 0 and 1 keep their place.

**Variants:**

- **Point families** are tetraloma-refcell's `NodeFamily` (section 6), shared with coordinate elements; point sets on tensor cells are products of 1D sets.
- **Element variants** are `Nodal(Equispaced)`, `Nodal(Gll)` and `Legendre`. `Nodal(Gll)` is unsupported on pyramids. A `Legendre` Lagrange element, and a nodal one of degree 0, has only interior DOFs, so `discontinuous_only()` is true (ADR-0072).
- **Degree 0** (ADR-0072). Every variant exists at degree 0 on the cells that offer it. A nodal element of degree 0 has one DOF, the value at the cell's midpoint (the mean of its vertices), and its basis function is 1. `Legendre` of degree 0 has the basis function 1/√|K̂|. Layouts and coordinate elements still need p ≥ 1: `lagrange_points` returns `UnsupportedDegree` for degree 0.
- **Defaults:** `Nodal(Gll)` for Lagrange function spaces; `Nodal(Equispaced)` for geometry, unchanged.
- **Conditioning:** applying an element's interpolation to its own basis gives the identity to 10^−12 for p ≤ 10 (Gll, Legendre, N1curl, RT) and for p ≤ 6 (Equispaced).

**Map types.** Reference values have 1 or TD components and physical values 1 or GD components, so embedded cells use the same formulas. J, K and det J are those of section 10; det J is the pseudo-determinant when D_TOP < D_GEO.

| Map type | Families | Push-forward u(x) | Pull-back û(ξ) | Derivative pushed forward |
| --- | --- | --- | --- | --- |
| Identity | Lagrange, DG | û | u | ∇u = Kᵀ ∇̂û |
| Covariant Piola | N1curl, RTCE, NCE | Kᵀ û | Jᵀ u | 3D: curl u = J curl̂ û / det J; 2D and surfaces: rot u = rot̂ û / det J |
| Contravariant Piola | RT, RTCF, NCF | J û / det J | det J · K u | div u = div̂ û / det J |
| L2 Piola | DG in exact sequences (chosen per space, section 28) | û / det J | det J · u | – |

- Curl, rot and divergence commute with the Piola maps, also on curved cells.
- Full gradients of Piola-mapped fields on curved cells need second derivatives of the geometry, which tetraloma does not compute; they are not offered.
- On codimension-1 surfaces in 3D (`TD = 2, GD = 3`), `ContravariantPiola` (`u = J û / det_s J`, `div u = div̂ û / det_s J`), `CovariantPiola` `Curl` (`rot u = rot̂ û / det_s J`) and `L2Piola` (`u = û / det_s J`) use the signed surface determinant `det_s J = s_c · √det(JᵀJ)`, where `s_c = −1` if bit `0` of `CellBlock::flags` is set and `+1` otherwise (matching section 10's normal sign so oriented surfaces with mixed vertex order preserve RT conormal continuity and surface de Rham commutation; unflipped meshes with `flags == 0` keep positive `√det(JᵀJ)`), while integration measures (`measure`, `integrate_basis`) always use positive `|det J| = √det(JᵀJ)` (ADR-0087). Normals, where an operation needs them (section 31), carry the sign of the cell's orientation flag (section 10).

**DOF transformations:**

- **Computation.** Base transformations are computed numerically, per sub-entity type and generator, by evaluating the DOF functionals of the reoriented sub-entity on the basis.
- **Composition.** They are composed per cell from the permutation-info word (A.6), as in Scroggs, Dokken, Richardson and Wells (section 6). Because orientation is keyed on origin ids, every rank agrees on them. On the interior DOFs of edge e, M_c applies `Reversal` of the interval once if bit e of the word is set; on those of face f, reflection once if the face's reflection bit is set, then rotation as many times as its rotation count: u_local = M_R^rot M_S^refl u_global, each factor a base transformation (ADR-0077).
- **Classification.** Each element records its `TransformationKind`:
    - Lagrange elements: permutations without negation (`Identity` where every permutation is trivial, as for p ≤ 2);
    - N1curl and RT on quadrilaterals and hexahedra, at every degree: signed permutations, because reversing an edge maps Legendre q_i to (−1)^i q_i and the symmetries of a quadrilateral permute tensor Legendre moments with signs;
    - N1curl and RT on tetrahedra at p ≥ 2: dense blocks on triangular faces; their edges are signed permutations.
- **Application** (ADR-0077). Let T_c map the reference basis to cell c's basis (φ_c = T_c φ_ref). Its transpose M_c = T_cᵀ maps canonical coefficients to cell-local ones (u_local = M_c u_global), and `base_transformation` returns the factors of M_c (Composition). Evaluation and element vectors apply T_c, the map of global coefficients into a cell applies M_c, and interpolation applies T_c^{−ᵀ} = M_c^{−1}. A signed permutation is orthogonal, so T_c^{−ᵀ} = T_c and M_c^{−1} = M_cᵀ: no solve is needed, and one signed index map serves all three, applied as a gather for M_c and as a scatter for T_c. T_c and M_c are different permutations unless T_c is an involution, which rotations of order 3 and 4 are not.

**Tensor factors.** On quadrilaterals and hexahedra, every element is, per reference component, a tensor product of 1D elements, because its DOFs are tensor products of 1D functionals. There are three kinds of factor. A factor is a pair (kind, d); it spans P_d, the polynomials of degree at most d on [0, 1], with d + 1 functions (ADR-0077).

- `NodalH1`: Lagrange at a point family; (`NodalH1`, p) is the factor of nodal Lagrange and DG of degree p; at degree 0 it is the one function 1 (ADR-0072).
- `MomentH1`: endpoint evaluations plus interior Legendre moments up to degree d − 2; (`MomentH1`, p) is the factor of N1curl and RT of degree p in their continuous directions (ADR-0077).
- `LegendreL2`: integral moments against an orthonormal Legendre basis of P_d; (`LegendreL2`, p − 1) is the factor of N1curl and RT of degree p in the remaining directions, and (`LegendreL2`, p) that of Legendre DG of degree p (ADR-0077).

On `RaviartThomas` tensor elements (`RTCF` on quadrilaterals, `NCF` on hexahedra), consistent facet-normal handedness (`(−t_y, t_x)` in 2D and `t_1 × t_2` in 3D, matching ndelement and Basix) gives component `0` of `RTCF` (`x`-faces) and component `1` of `NCF` (`y`-faces) a negative sign relative to the positive 1D factor product. Carrying that sign on the component's interior moments too lets every DOF of component `c` share one sign, recorded in `TensorFactors::negate[c]` (`true` for `RTCF` component `0` and `NCF` component `1`; `false` elsewhere) (ADR-0080).

The product of the factors (negated where `negate[c]` is true; ADR-0080) reproduces the element's tabulation to 10^−12 for p ≤ 8.

### Out of scope

- Second-kind families (N2curl, BDM, BDMCE, BDMCF), DPC and serendipity families.
- Crouzeix–Raviart and enriched (bubble) elements; Regge and HHJ (the double Piola maps); Buffa–Christiansen and other dual-mesh elements.
- N1curl and RT on prisms and pyramids.
- Point-evaluation DOFs for N1curl and RT; hierarchical bases for p-adaptivity; element construction on the device.
- Second and higher derivatives of basis functions, and Hessians and Laplacians of grid functions, which also need second derivatives of the geometry (section 10) (ADR-0072).

## 27. Quadrature rules and point sets

### Purpose

High-order quadrature on every reference cell: symmetric rules on simplices, GLL rules on tensor cells, rules on sub-entities of every dimension, and facet rules that match from both sides of an interior facet. Point sets of the caller's choice and per-cell reference points get the same device tabulation as built-in rules; they are the hooks that a future BEM crate builds its singular quadrature on (ADR-0071).

### Interface

**Listing Q1 — quadrature and point sets (additions to tetraloma-refcell and tetraloma-geometry)**

```rust
// tetraloma-refcell
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum QuadratureType { #[default] Default, Gauss, Symmetric, GaussLobatto }

pub fn quadrature_rule(cell: CellType, degree: u32, kind: QuadratureType) -> Result<QuadratureRule, RefCellError>;
/// Points of the reference sub-entity (d, e) of `cell`, in cell coordinates.
pub fn sub_entity_points_to_cell(cell: CellType, d: usize, e: usize, points: &[f64]) -> Result<Vec<f64>, RefCellError>;
/// Index permutation of a symmetric rule on `entity` under the reorientation of its A.6 bits.
pub fn rule_permutation(entity: CellType, rule: &QuadratureRule, bits: u32) -> Result<Vec<u32>, RefCellError>;
/// Reference points of `cell` mapped under a permutation of its vertices.
pub fn permute_vertices(cell: CellType, perm: &[usize], points: &[f64]) -> Result<Vec<f64>, RefCellError>;

// tetraloma-geometry
impl<F: Real, TD: TopoDim> QuadRule<F, TD> {
    pub fn new(client: &Client, cells: &[TD::Cell], degree: u32, kind: QuadratureType) -> Result<Self>;
    // gauss(…) stays and equals new(…, QuadratureType::Gauss).
}
impl<F: Real, TD: TopoDim> FacetQuadRule<F, TD> {
    pub fn new(client: &Client, cells: &[TD::Cell], degree: u32, kind: QuadratureType) -> Result<Self>;
}
impl<F: Real, TD: TopoDim> PointSet<F, TD> {
    /// Reference points [q][tdim] and weights of the caller's choice; weights may be empty.
    pub fn from_points(client: &Client, cell: TD::Cell, points: Vec<f64>, weights: Vec<f64>) -> Result<Self>;
    /// [derivative][q][k][component], computed in f64, narrowed to F, cached per (ElementKey, nderivs) (ADR-0085).
    pub fn tabulate_element(&self, e: &Element, nderivs: u32) -> Result<DeviceBuffer<F>>;
}
/// Per-cell reference points of one cell block: point i lies in local cell cells[i].
pub struct CellPoints<F: Real, TD: TopoDim> { /* block, cells: DeviceBuffer<u32>, points: [i][tdim] */ }
impl<F: Real, TD: TopoDim> CellPoints<F, TD> {
    pub fn new(client: &Client, block: usize, cells: DeviceBuffer<u32>, points: DeviceBuffer<F>) -> Result<Self>;
    pub fn block(&self) -> usize;
    pub fn len(&self) -> usize;
    pub fn is_empty(&self) -> bool; // ADR-0081
    pub fn cells(&self) -> &DeviceBuffer<u32>; // ADR-0081
    pub fn points(&self) -> &DeviceBuffer<F>; // ADR-0081
    pub fn client(&self) -> &Client; // ADR-0081
}
```

### Behaviour and invariants

**Rule types:**

| Type | Triangles, tetrahedra | Intervals, quadrilaterals, hexahedra | Prisms, pyramids |
| --- | --- | --- | --- |
| `Default` | `Symmetric` for degree 1–30; `Gauss` for 0 and 31–60 (ADR-0081) | `Gauss` | `Gauss` |
| `Gauss` | `gauss_rule` (section 10), degree 0–60 | as left | as left |
| `Symmetric` | fully symmetric compact-orbit positive-interior tables (Worku–Hicken–Zingg, `SummationByParts.jl`, MIT), degree 1–30 (ADR-0081) | – | – |
| `GaussLobatto` | – | degree 0–79 (`n = ⌈(degree + 3) / 2⌉` ∈ 2–41 points per direction, exact to degree 2n − 3) (ADR-0081) | – |

- `CellType::Point` accepts every `QuadratureType` within that type's degree range (`0..=60` for `Default` and `Gauss`, `1..=30` for `Symmetric`, `0..=79` for `GaussLobatto`), returning one point of weight 1 with empty coordinates, so `FacetQuadRule::new` on intervals works uniformly for every rule type (ADR-0081). `orient`'s internal degree-`3p` Gauss rule (section 10) uses `tetraloma_refcell::gauss_rule` directly and is exempt from `QuadratureType::Gauss`'s degree-60 cap (ADR-0082).
- **Errors.** `RefCellError` is `#[non_exhaustive]` and adds `UnsupportedQuadratureType { cell: CellType, kind: QuadratureType }`, `InvalidSubEntity { cell: CellType, dim: usize, index: usize }`, `InvalidOrientationBits { entity: CellType, bits: u32 }`, `UnsymmetricRule { entity: CellType }`, `InvalidVertexPermutation { cell: CellType }` and `CellMismatch { expected: CellType, found: CellType }`; `UnsupportedDegree`'s `Display` text drops `"(p >= 1 required)"`. `GridError` adds `UnsupportedQuadratureType { cell: &'static str, kind: &'static str }`, `UnsupportedDerivativeOrder(u32)` and `CellMismatch { expected: &'static str, found: &'static str }`. Any request outside the table returns `RefCellError::UnsupportedDegree` or `RefCellError::UnsupportedQuadratureType` (ADR-0081).
- **Point and weight properties.** Points of `Gauss` and `Symmetric` rules lie in the interior of the cell and their weights are positive. `GaussLobatto` points include the cell's boundary, and its weights are positive.
- **GLL mass matrices.** With the `Nodal(Gll)` Lagrange element of degree n − 1, the n-point `GaussLobatto` rule gives a diagonal mass matrix.
- **Table provenance.** The `Symmetric` tables live in `tetraloma-refcell/tables/` in a dependency-free format (so `tetraloma-refcell` depends only on `tetraloma-dims`). Each records its source, the version or commit taken, its licence and its upstream notice file (e.g. `tables/LICENSE-SummationByParts.md`, committed beside the tables) in `tables/sources.json` (ADR-0081). They are copied only under a licence compatible with MIT/Apache-2.0. A table that fails this check is not shipped, and `Default` uses `Gauss` for its degrees.

**Rules on sub-entities.** `sub_entity_points_to_cell` generalises `facet_points_to_cell` to every sub-entity dimension. Integral-moment DOFs on edges of 3D cells and on faces need it, and so does interpolation into them.

**Interior facets.** Every symmetric facet rule maps onto itself under its facet's full symmetry group: Gauss and Gauss–Lobatto rules on intervals and quadrilaterals, and `Symmetric` rules of degrees 1–30 on triangles; collapsed Duffy `Gauss` rules on triangular facets (used by `FacetQuadRule::gauss`/`for_grid` at degree ≥ 2 and `Default` at degrees 31–60) are invariant only under A.6 bits `0` and `0b101`, so `rule_permutation` returns `UnsymmetricRule` for the remaining 4 orientations (ADR-0085). `FacetQuadRule::new` delegates each facet to `quadrature_rule(facet_type, degree, kind)`, so `Default` covers degree 0–60 on every cell and produces symmetric rules on triangular facets for degree 1–30 (ADR-0081). Two cells sharing a facet see the same physical points after the index permutation `rule_permutation(entity, rule, bits)` returns for the facet's A.6 bits: `entity` is `Point`, `Interval`, `Triangle` or `Quadrilateral`, `rule.cell` must equal `entity`, `bits` is the A.6 bit field (`0` on Point; `0..=1` on Interval; `0..=2 | 4..=6` on Triangle; `0..=7` on Quadrilateral), and the returned gather permutation `perm` satisfies `rule.points[perm[q]] == Φ_bits(rule.points[q])` (or returns `UnsymmetricRule` if `rule` is not invariant; ADR-0081). There are 2 cases on intervals, 6 on triangles and 8 on quadrilaterals. Tabulations stay per reference facet.

**Point sets of the caller's choice:**

- `PointSet::from_points` gets the device tabulation cache of section 10. `PointSet::len()` returns the number of points (`points.len() / TD::N`), even when `weights` is empty; passing a non-empty weightless `PointSet` to `measure_block` returns `GridError::LengthMismatch` (ADR-0081).
- `tabulate_element` tabulates any `Element`. The upload is a tabulation upload in the sense of section 22.
- `CellPoints` evaluation (section 29) uses the device basis evaluator of section 10 with `Element::coefficients`, uploaded once per element.
- `permute_vertices(cell, perm, points)` maps reference points under a vertex permutation. `perm` must be a combinatorial symmetry (vertex-edge graph automorphism) of `cell` (1/2/6/8/24/48/12/8 symmetries for Point/Interval/Triangle/Quadrilateral/Tetrahedron/Hexahedron/Prism/Pyramid; non-symmetries return `InvalidVertexPermutation`), with gather convention `Φ(v̂_k) = v̂_{perm[k]}` so that a cell with vertices `[V_{perm[0]}, …]` satisfies `X_permuted(ξ) = X_original(permute_vertices(cell, perm, ξ))` (ADR-0081). Singular quadrature and submesh transfers (section 31) use it.

### Out of scope

- Singular and near-singular quadrature (Sauter–Schwab, Duffy): a future BEM crate builds it on `PointSet::from_points` and `permute_vertices`.
- Adaptive and nested rules; symmetric rules on prisms and pyramids; rules on curved sub-entities.

## 28. Function spaces and dofmaps

### Purpose

Function spaces on any `DeviceGrid`: an element per cell type, a global DOF numbering that follows the mesh's IndexMap conventions, and the device data that evaluation and interpolation need (ADR-0071).

### Interface

**Listing F1 — function spaces (tetraloma-function; additions to tetraloma and tetraloma-topology) (ADR-0074)**

```rust
// tetraloma-function
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Continuity { Continuous, Discontinuous }

/// Family, degree and variant; one Element per cell type of a grid. `map` overrides the family's
/// map type: None for its own, Some(MapType::L2Piola) for discontinuous Lagrange only.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ElementFamily { pub family: Family, pub degree: u32, pub variant: Variant, pub map: Option<MapType> }
impl ElementFamily {
    pub fn element(&self, cell: CellType) -> Result<Arc<Element>>;
    /// Entity dimensions 1 <= d < tdim that must be created for these cell types; empty for Discontinuous (ADR-0085).
    pub fn dof_dimensions(&self, cells: &[CellType], continuity: Continuity) -> Vec<usize>;
}

pub struct FunctionSpace<'g, G: DeviceGrid> { /* grid, family, continuity, block shape, dofmaps, IndexMap, Scatterer */ }
impl<'g, G: DeviceGrid> FunctionSpace<'g, G> {
    /// Err(EntitiesNotCreated(d)) for the first dimension the space needs that has not been created.
    pub fn new(grid: &'g G, family: ElementFamily, continuity: Continuity, block_shape: &[usize]) -> Result<Self>;
    /// The mesh geometry as a vector Lagrange space of block shape [GD], without copying.
    pub fn geometry(grid: &'g G) -> Result<Self>;
    pub fn grid(&self) -> &'g G;
    pub fn family(&self) -> ElementFamily;
    pub fn continuity(&self) -> Continuity;
    pub fn block_shape(&self) -> &[usize];
    /// Product of the block shape.
    pub fn block_size(&self) -> usize;
    /// Per cell block, indexed like cell_blocks().
    pub fn dofmap(&self, b: usize) -> &DofMap;
    /// [owned | ghost] DOFs (one entry per DOF, not per block component).
    pub fn index_map(&self) -> &IndexMap;
    pub fn num_global_dofs(&self) -> u64;
}

pub struct DofMap {
    pub element: Arc<Element>,
    pub dofs: DeviceStrided<u32>,           // cells × DOFs per cell; signed permutations folded in
    pub signs: Option<DeviceStrided<u32>>,  // bitset per cell; None if no sign is negative
    pub writers: DeviceStrided<u32>,        // bitset per cell: the slots that write shared DOFs
    pub dense_transforms: bool,             // the DofTransform kernel runs for this block
}

// tetraloma (facade)
impl<F: Real, TD: TopoDim + EmbeddedIn<GD>, GD: Dim, C: Comm> Mesh<F, TD, GD, C> {
    /// Creates every entity dimension a space of this family needs, on every rank (collective).
    pub fn create_entities_for(&mut self, family: &ElementFamily, continuity: Continuity) -> Result<()>;
}

// tetraloma-topology: GridError gains (ADR-0074)
//   UnsupportedElement { family: &'static str, cell: &'static str, degree: u32, variant: &'static str }
//   SpaceMismatch(&'static str)
```

### Behaviour and invariants

- **Entity-numbered dofmaps.** Entity blocks are homogeneous by type, so every (dimension, entity block) pair carries a fixed number k of DOFs; a prism mesh's triangular and quadrilateral faces simply differ in k.
    - Local DOF numbers are block offset + entity index × k + i, with owned DOFs first and ghosts after, in the order of the entity IndexMaps.
    - A ghost DOF's global number follows from its entity's global number and the owner's per-block offsets. These offsets are exchanged once per space, through the host-staged neighbourhood exchange (section 22); there is no per-DOF communication.
    - Discontinuous spaces use only the cell IndexMaps.
    - `FunctionSpace::num_global_dofs()` returns the unblocked global DOF count `index_map().size_global() as u64` (ADR-0085).
- **Geometry-numbered dofmaps.** `FunctionSpace::geometry` wraps each geometry block's dofmap and the node IndexMap, with the coordinate element as Lagrange element (same degree and node family) and block shape [GD]. All geometry blocks must share the same `(degree, family)` (otherwise `GridError::SpaceMismatch`); an empty mesh with zero cell blocks uses `(Lagrange, 1, Nodal(Equispaced))` with `block_shape = [GD]` and `grid.node_index_map().clone()` (ADR-0085).
- **Entity creation stays explicit.** `new` and the accessors create no topology (section 4), and entity creation is collective. `ElementFamily::dof_dimensions(&self, cells, continuity)` returns sorted, deduplicated intermediate entity dimensions `1 <= d < tdim(cell)` carrying DOFs (empty for `Discontinuous` and for P1 continuous Lagrange, since vertices live in `vertex_index_map`/`CellBlock::vertices` and cells live in `cell_blocks()`; unsupported cells contribute no dimensions). `Mesh::create_entities_for` validates `family` against every cell block before calling `create_entities(d)` for each `d` in `dof_dimensions`, on every rank (ADR-0085).
- **Signs and transformations.**
    - Signed-permutation transformations (section 26) are folded into `dofs` once per space: an entry holds the global-orientation slot, and `signs` holds the sign.
    - `DofMap::signs` and `DofMap::writers` use a packed `u32` bitset per cell with `stride = element.dim().div_ceil(32)` words per cell, bit `k % 32` of word `c * stride + k / 32`, and unused high bits `0`. `signs` is `None` when `continuity == Discontinuous`, for `FunctionSpace::geometry`, or when no `SignedPermutation` base transformation of the element has a negative sign (decided on the host without a device→host readback). Discontinuous spaces apply no DOF transformations (`signs = None`, `dense_transforms = false`, reference basis per cell) (ADR-0085).
    - For continuous `TransformationKind::Dense` elements, signed-permutation sub-entities (such as the edges of tetrahedral `N1curl` and `RaviartThomas` at `p >= 2`) are folded into `dofs` and `signs`, while `Dense` sub-entities (triangular faces) stay in canonical entity order with `dense_transforms = true`; evaluation then applies the dense blocks in a separate kernel (section 29) (ADR-0085).
- **Transposed dofmap.** Built once per space with the radix sort of section 7: one internal CSR structure per cell block (`offsets` of length `num_local_dofs + 1`, `cells` sorted ascending per DOF, and `slots` packing `k | (sign_bit << 31)` so `FunctionAccumulate` binds at most 5 buffers and accumulates chunks in ascending cell order) (ADR-0085). It drives accumulation from E-vectors to the L-vector.
- **Writer bits.** For each owned DOF (`0..index_map.num_owned()`), exactly one slot is flagged: across cell blocks, candidates are ordered by `(is_ghost, block_idx, local_cell_idx, slot)` so an owned cell on the owning rank always wins, found with a segmented minimum over the transposed dofmap (ADR-0085). Interpolation writes only flagged slots (section 31).
- **Limits:**
    - local DOFs per rank below 2^32, total rank dofmap entries `Σ cells · dim < u32::MAX` (reserving `u32::MAX` as the writer-bit sentinel), and coefficient-vector length `num_local · block_size · PARTS <= u32::MAX` (checked eagerly in `GridFunction::{zeros, from_coefficients}`, `Scatterer::new` and kernel launchers), otherwise `TooLarge` (ADR-0087);
    - global DOFs below 2^63;
    - block shapes of rank 0, 1 or 2 with extents 1–3; invalid `block_shape` (`len() > 2` or any extent outside `1..=3`) returns `GridError::SpaceMismatch` (ADR-0085).
- **Errors:**
    - a `discontinuous_only` element, or `map = Some(L2Piola)`, in a `Continuous` space gives `SpaceMismatch`; `ElementFamily::map` accepts `None` or (for `Family::Lagrange` only) `Some(MapType::L2Piola)`, and any other `Some(_)` returns `GridError::SpaceMismatch` (ADR-0085);
    - an unsupported element gives `UnsupportedElement`.
- **Determinism.** Numbering, signs, writer bits and the transposed dofmap are identical in every run on the same rank count. Global DOF counts do not depend on the rank count.

### Out of scope

DOF reordering for bandwidth; degrees that vary per cell; product (mixed) spaces; constraints such as hanging nodes and periodicity.

## 29. Grid functions and their evaluation

### Purpose

Device storage of functions in a space, and their evaluation at quadrature points and at per-cell reference points, with the push-forwards of section 26. It also provides the transposed operation, integration against the basis, which load vectors, matrix-free operators and the comparison benchmarks of section 30 need (ADR-0071).

### Interface

**Listing F2 — grid functions (tetraloma-function; `FieldScalar` defined in tetraloma-device and re-exported, ADR-0074)**

```rust
/// Coefficient scalars: f32, f64, num_complex::Complex<f32>, num_complex::Complex<f64>.
/// Defined in tetraloma-device beside `Real` and re-exported by tetraloma-function (ADR-0074).
pub trait FieldScalar: Copy + Default + bytemuck::Pod + Send + Sync + 'static {
    type Real: Real;
    const PARTS: usize;   // 1 real, 2 complex
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Op { Value, Grad, Curl, Div }

/// Values at points per cell block: the QuadField layout with value size × PARTS components.
pub struct FunctionFields<F: Real> { /* blocks of tiled chunks, components */ }
impl<F: Real> FunctionFields<F> {
    /// Allocates uninitialised tiled chunks for every block of `grid` and `rule` (ADR-0087).
    pub fn uninit<G: DeviceGrid<F = F>>(grid: &G, rule: &QuadRule<F, G::TD>, components: usize) -> Result<Self>;
    pub fn components(&self) -> usize;
    pub fn num_blocks(&self) -> usize; // ADR-0087
    pub fn num_cells(&self, b: usize) -> usize; // ADR-0087
    pub fn num_points(&self, b: usize) -> usize;
    pub fn tile(&self) -> usize; // ADR-0087
    pub fn block(&self, b: usize) -> &[QuadChunk<F>];
    pub fn block_mut(&mut self, b: usize) -> &mut [QuadChunk<F>]; // ADR-0087
    /// Host copy of block b in plain [cell][point][component] order (an explicit download).
    pub fn to_host_cell_major(&self, b: usize) -> Result<Vec<F>>;
}

pub struct GridFunction<'a, G: DeviceGrid, T: FieldScalar<Real = G::F>> { /* space, L-vector */ }
impl<'a, G: DeviceGrid, T: FieldScalar<Real = G::F>> GridFunction<'a, G, T> {
    pub fn zeros(space: &'a FunctionSpace<'a, G>) -> Result<Self>;
    /// [dof][component][part], owned and ghost DOFs.
    pub fn from_coefficients(space: &'a FunctionSpace<'a, G>, values: DeviceBuffer<G::F>) -> Result<Self>;
    pub fn space(&self) -> &FunctionSpace<'a, G>;
    pub fn coefficients(&self) -> &DeviceBuffer<G::F>;
    pub fn coefficients_mut(&mut self) -> &mut DeviceBuffer<G::F>;
    /// Owner → ghosts (forward scatter).
    pub fn update_ghosts(&mut self) -> Result<()>;
    /// Ghosts → owner, Add, then zero the ghosts (reverse scatter).
    pub fn accumulate_ghosts(&mut self) -> Result<()>;
    pub fn evaluate(&self, rule: &QuadRule<G::F, G::TD>, op: Op) -> Result<FunctionFields<G::F>>;
    pub fn evaluate_facets(&self, rule: &FacetQuadRule<G::F, G::TD>, op: Op) -> Result<FunctionFields<G::F>>; // ADR-0089
    pub fn evaluate_at(&self, points: &CellPoints<G::F, G::TD>, op: Op) -> Result<FunctionFields<G::F>>;
}

/// A read-only function that shares its coefficients, such as the geometry.
pub struct GridFunctionRef<'a, G: DeviceGrid, T: FieldScalar<Real = G::F>> { /* space, shared L-vector */ }
impl<'a, G: DeviceGrid> GridFunctionRef<'a, G, G::F>
where
    G::F: FieldScalar<Real = G::F>, // ADR-0088
{
    /// Requires a space from FunctionSpace::geometry (otherwise SpaceMismatch); values relative to origin() (ADR-0087).
    pub fn geometry(space: &'a FunctionSpace<'a, G>) -> Result<Self>;
}
impl<'a, G: DeviceGrid, T: FieldScalar<Real = G::F>> GridFunctionRef<'a, G, T> { // ADR-0087
    pub fn space(&self) -> &FunctionSpace<'a, G>;
    pub fn coefficients(&self) -> &DeviceBuffer<G::F>;
    pub fn evaluate(&self, rule: &QuadRule<G::F, G::TD>, op: Op) -> Result<FunctionFields<G::F>>;
    pub fn evaluate_facets(&self, rule: &FacetQuadRule<G::F, G::TD>, op: Op) -> Result<FunctionFields<G::F>>; // ADR-0089
    pub fn evaluate_at(&self, points: &CellPoints<G::F, G::TD>, op: Op) -> Result<FunctionFields<G::F>>;
}

/// Implemented by GridFunction and GridFunctionRef: what evaluation and interpolation can read (sealed; ADR-0087).
pub trait Source<G: DeviceGrid>: private::Sealed {
    type Scalar: FieldScalar<Real = G::F>;
    fn space(&self) -> &FunctionSpace<'_, G>;
    fn coefficients(&self) -> &DeviceBuffer<G::F>;
}

impl<'g, G: DeviceGrid> FunctionSpace<'g, G> {
    /// b_i = Σ_cells Σ_q w_q · |det J| · values(x_q) · op(φ_i)(x_q) over owned cells for every owned DOF i,
    /// summed in a fixed order, reverse-scattered to owners and ghosts zeroed; infers real/complex from values.components() (ADR-0087).
    pub fn integrate_basis(&self, rule: &QuadRule<G::F, G::TD>, values: &FunctionFields<G::F>, op: Op)
        -> Result<DeviceBuffer<G::F>>;
}
```

### Behaviour and invariants

**Milestone staging (M14 / M15):** M14 delivers `GridFunction` (without `evaluate`/`evaluate_at`), the `FieldScalar` re-export, and internal `pub(crate)` `FunctionGather`/`FunctionAccumulate` kernels (tested in `tetraloma-function` `--lib` for M14 A10/A11 and vector-size invariance); `Op`, `FunctionFields`, `GridFunctionRef`, `Source`, `evaluate`, `evaluate_at` and `integrate_basis` land in M15 (ADR-0085).

**Layouts:**

- **L-vector:** interleaved [dof][component][part]. The `Scatterer` block size is the block size × `PARTS`, so the halo exchange and reverse addition of section 11 apply unchanged. Reverse addition dispatches `Scatterer::reverse` over sealed `Real` (`f32`/`f64`) via `Any::downcast_mut` inside `tetraloma-function`, keeping `tetraloma-device` independent of `tetraloma-parallel` and leaving `DeviceGrid::F: Real` unchanged (ADR-0087).
- **E-vector:** [k][component][part][cell], cells fastest, tiled and padded like the geometry E-vector (section 8, "Padding and tiles").
- **`FunctionFields`:** the `QuadField` layout of Listing B4b with a runtime component count in flat `[block_comp][op_comp][part]` order (`part` innermost, matching L-vector and `Complex<F>` interleaving; `op_val_size` is `1` for scalar `Value`/`Div`/2D+surface `Curl`, `GD` for `Grad` and Piola `Value`, and `3` for 3D `Curl`). `evaluate_facets(rule, op)` returns `FunctionFields` with `num_points(b) = rule.get(cell)?.points().len()` (`Σ_f n_f` points per cell in facet-major order, matching `FacetPointSet::facet_offsets()` and `Mesh::facet_normals`; ADR-0089). `evaluate_at(points, op)` returns `grid.cell_blocks().len()` blocks where block `points.block()` holds `M = points.len()` single-point tiled items (`num_cells = M`, `num_points = 1`, `to_host_cell_major` returning `[i][component]`) and every other block is empty; out-of-range `points.block()` returns `SpaceMismatch` (ADR-0087).

**Complex values.** Complex arithmetic is written out in real operations in a fixed order; `FunctionGather` and `FunctionAccumulate` take runtime `width = block_size * parts` while `FunctionEval`/`FunctionEvalComplex` may use a comptime `parts` flag (ADR-0087). CubeCL's native complex types are not used: in 0.11.0 only the CUDA runtime registers `ComplexUsage`.

**Pipeline:**

| Step | Kernel family (`KernelKind`, degree-policy family) | Buffers |
| --- | --- | --- |
| L → E gather, signed permutations | FunctionGather | L-vector, dofs, signs, E-vector |
| Dense DOF transformations (tetrahedra, p ≥ 2; `M_c` forward, `M_cᵀ` transpose; ADR-0087) | DofTransform | E-vector, permutation info, transformation blocks, face slots |
| E → Q contraction and push-forward, real | FunctionEval | E-vector, packed tabulation, J or K, det J, flags (surfaces), output |
| E → Q contraction and push-forward, complex | FunctionEvalComplex | as FunctionEval |
| Q → E transpose (`integrate_basis`, owned cells only; weights folded in `PointSet::tabulate_element_weighted`; ADR-0087) | FunctionEval, FunctionEvalComplex | as FunctionEval, with weights in the tabulation buffer |
| E → L accumulation, fixed order | FunctionAccumulate | E-vector, slot offsets, cells, slots (`k \| sign bit`), L-vector (ADR-0087) |

- **Six buffers.** DOF transformations run before evaluation, never inside it, so every kernel binds at most six buffers (section 22), including `CellBlock::flags` on codimension-1 surfaces (ADR-0087).
- **Strategies.** On GPU backends, FunctionEval and FunctionEvalComplex run the strategies of section 10; on the native CPU backend, evaluation runs one native SIMD-over-tile-cells path plus M17's `sumfact` on quadrilaterals and hexahedra, never faking GPU-only `shared`/`cooperative` strategies (ADR-0092, ADR-0096, ADR-0106):
    - **direct, loops:** as for geometry;
    - **shared:** the tabulation in shared memory;
    - **cooperative:** fixed-leaf pairwise reduction over basis functions `0..dim` (forward) or quadrature points `0..num_points` (transpose) via `LaunchPlan::per_group` and `tetraloma-geometry`'s cooperative tree (section 10; ADR-0042): up to `min(MAX_LEAVES, terms)` units per group, reducing partials in shared memory in rounds where shared memory holds fewer than `comps` components per cube unit, and falling back to `loops` if shared memory cannot hold one component per cube unit (ADR-0091, ADR-0106);
    - **sumfact:** on quadrilaterals and hexahedra, section 30.
- **Degree policy.** tetraloma-function's `degree-policy.toml` chooses a strategy per family, cell type, degree range, device class and scalar size, under the generic decision rule of section 8, and holds the four sets of ADR-0058 across all six families (`FunctionGather`, `DofTransform` on `Tetrahedron` only, `FunctionEval`, `FunctionEvalComplex`, `FunctionAccumulate`, and `Interpolate`, with `Interpolate` at default `[[1, "loops"]]` in M15 until M16 benchmarks it; ADR-0087). `TETRALOMA_FUNCTION_STRATEGY` (the syntax of `TETRALOMA_GEOM_STRATEGY`) and the hidden `tetraloma_function::testing::with_strategy` override it. A strategy that does not apply falls back to loops.
- **Verified range.** Evaluation is verified for p ≤ 8 on intervals, triangles, quadrilaterals, tetrahedra, hexahedra and prisms, and p ≤ 3 on pyramids (as geometry; ADR-0041). The tolerances are those of section 16.
- **Operations:**
    - `Value`;
    - `Grad`, for identity-mapped families;
    - `Curl`, for covariant families (rot in 2D and on surfaces);
    - `Div`, for contravariant families;

  each with the push-forward of section 26. Any other combination gives `SpaceMismatch`.
- **Per-cell points.** `evaluate_at` evaluates the basis at the points of `CellPoints` with the device basis evaluator of section 10 and `Element::coefficients` (computing per-point geometric factors via `tetraloma-geometry`'s hidden `cell_points_factors`, keeping every kernel within 6 buffers; ADR-0087), then pushes forward as above.
- **Geometry view.** `GridFunctionRef::geometry` checks that `space` came from `FunctionSpace::geometry` (otherwise `SpaceMismatch`) and shares `nodes()`; its values are relative to `origin()`, as `nodes()` are (ADR-0087).
- **Basis integration.** `FunctionSpace::integrate_basis` infers `PARTS ∈ {1, 2}` from `values.components()` (returning `LengthMismatch` on any other count, on weightless rules, or on invalid `FunctionFields` block/cell/point counts or chunk metadata), integrates over owned cells (`0..num_owned`) only so distributed meshes never double-count ghost cells, applies `DofTransform(M_cᵀ)` when `dense_transforms`, accumulates via `FunctionAccumulate`, and finishes with collective reverse addition and ghost zeroing (ADR-0087).
- **Determinism.** Each output value is written by one unit, summing in a fixed order, so results are bitwise reproducible for a fixed configuration. `FunctionAccumulate` sums each DOF's slots in the order of the transposed dofmap. Results are bitwise identical across vector sizes on the CPU backend (section 8, ADR-0106).

### Out of scope

- Assembly of matrices; operators and solvers.
- Full gradients of Piola-mapped fields on curved cells.
- Evaluation at physical points (point location) and on non-matching meshes.
- Updating the geometry from a grid function, and curved meshes of higher degree built from one.

## 30. Sum-factorised evaluation

### Purpose

Evaluation and its transpose at high degree on quadrilaterals and hexahedra, where a dense contraction costs (p + 1)^(2·TD) operations per component and cell (ADR-0071).

### Interface

No new public items. The strategy is `sumfact` in tetraloma-function's degree policy (section 29), selected by the policy or by its overrides.

### Behaviour and invariants

- **Applies to:** FunctionEval and FunctionEvalComplex, with their transposes, for every family of section 26 on quadrilaterals and hexahedra, using the tensor factors of section 26 and tensor rules (`Gauss`, `GaussLobatto`).
- **GPUs (cooperative slab).** One group per cell, planned by `LaunchPlan::per_group`. On hexahedra, units cover a 2D slab of n × n entries, n the larger of p + 1 and the points per direction. Each unit holds a register column along the third direction.
    - The third-direction contraction runs in registers.
    - The other two exchange values through one shared n × n slab per cell, one level at a time, with `sync_cube` in uniform control flow between steps.
    - Shared memory is n² · size_of::<F>() per cell: 648 bytes at p = 8 in f64. Where n² exceeds the units a group can have (256 on WebGPU), each unit handles several slab entries.
    - On quadrilaterals the slab is the whole cell.
- **CPUs.** Lanes over cells, as in section 8, with the contractions per lane in local arrays.
- **Verified range:** p ≤ 16 on quadrilaterals and hexahedra, agreeing with the loops strategy to the tolerances of section 16.
- **Limits.** Every plan stays within `max_units_per_cube`, `max_cube_dim` and the shared-memory limit, checked by `LaunchPlan`. A degree whose plan does not fit is not selectable on that device.
- **Determinism** as in section 29.

### Out of scope

Sum factorisation on simplices (collapsed coordinates), prisms and pyramids; tensor-core (MMA) instructions; matrix-free operators beyond `integrate_basis`.

## 31. Interpolation

### Purpose

Grid functions created by interpolation: from functions given as device code, from other spaces on the same grid, through the `EntityMap` of a submesh in either direction, and from data that exist only on the host (ADR-0071).

### Interface

**Listing F3 — interpolation (tetraloma-function)**

```rust
/// A function of physical coordinates, evaluated on the device by interpolate().
pub trait DeviceExpression: Send + Sync + 'static {
    /// Values per point: the value shape's product, times 2 for complex values.
    fn num_values(&self) -> usize;
    /// Runtime parameters (for example a wavenumber), uploaded once per call; the kernel receives
    /// origin() (GD values) first, then these.
    fn params(&self) -> Vec<f64> { Vec::new() }
    /// True if eval never branches on lane values, so that it may run at vector sizes above 1.
    fn vectorizable(&self) -> bool { false }
    // The #[cube] method (provisional; the first task of M16 checks it against CubeCL 0.11):
    // fn eval<F: Float, N: Size>(x: &Array<Vector<F, N>>, params: &Slice<F>, out: &mut Array<Vector<F, N>>);
    // x relative to origin(); lanes are points of consecutive cells.
}

impl<'g, G: DeviceGrid> FunctionSpace<'g, G> {
    /// Physical interpolation points per cell block, relative to origin().
    pub fn interpolation_points(&self) -> Result<FunctionFields<G::F>>;
}

impl<'a, G: DeviceGrid, T: FieldScalar<Real = G::F>> GridFunction<'a, G, T> {
    pub fn interpolate<E: DeviceExpression>(&mut self, e: &E) -> Result<()>;
    /// Another space on the same grid, optionally through Grad, Curl or Div of the source.
    pub fn interpolate_from<S: Source<G>>(&mut self, source: &S, op: Op) -> Result<()>;
    /// Parent to child (traces) or child to parent (lifting) through a submesh's EntityMap;
    /// `normal_cross` applies n × to a covariant trace.
    pub fn interpolate_through<H: DeviceGrid<F = G::F>, S: Source<H>>(
        &mut self, map: &EntityMap, source: &S, op: Op, normal_cross: bool) -> Result<()>;
    /// Values at interpolation_points(), [point][component][part] per cell block.
    pub fn interpolate_values(&mut self, values: &FunctionFields<G::F>) -> Result<()>;
    /// Host round trip: absolute points to the host, values back (section 22).
    pub fn interpolate_host(&mut self, f: impl FnMut(&[f64], &mut [T])) -> Result<()>;
}
```

### Behaviour and invariants

- **Element interpolation.** Each element provides interpolation points and the matrix M of section 26. The device pipeline per cell is:
    1. physical points from the factor kernels;
    2. source values;
    3. pull-back (Jᵀu, det J · K u or det J · u);
    4. multiplication by M;
    5. the transformation T_c^{−ᵀ};
    6. the write of the flagged slots.

  Interpolation is exact on the space: a function of the space is reproduced to the tolerances of section 16.
- **Sources:**
    - **Expressions** run at vector size 1 unless `vectorizable()` is true, and then at the size of the Interpolate policy entry.
    - **Same-grid sources** are tabulated at the target's reference points; no point location is involved. A source on a different grid gives `SpaceMismatch`.
    - **`interpolate_through`.** From parent to child (`boundary`, `facet_submesh`, `cell_submesh`):
        - the child cell's reference points are related to the parent facet's through the facet map and `permute_vertices`;
        - a covariant pull-back on the child projects onto the tangent plane, which gives the tangential trace;
        - `normal_cross` applies n × with the child's outward normal (section 15), which gives the rotated trace into surface RT.

      From child to parent, values are written into the DOFs of the parent's entities that the child covers; other DOFs keep their values. Facet children need the parent's (tdim − 1, tdim) connectivity, otherwise `ConnectivityNotCreated`.
    - **Host data.** `interpolation_points` and `interpolate_values` are the building blocks. `interpolate_host` does exactly one download of the points and one upload of the values, and adds `origin()` for the closure.
- **Shared DOFs.** Only flagged slots are written (section 28), with no races and no atomics. A forward scatter then fills the ghosts. The result is bitwise deterministic for a fixed configuration; across different partitions it can differ at rounding level.
- **Complex targets** take complex expressions (`num_values` doubled) and complex or real sources.

### Out of scope

- Interpolation between non-matching meshes and evaluation at physical points (point location).
- L2 projection and averaging quasi-interpolants.
- Traces on edge submeshes.
- Interpolation into the geometry.

## 32. Output of grid functions

### Purpose

Grid functions in VTK output, so they can be inspected in ParaView (ADR-0071).

### Interface

```rust
// tetraloma (VtkWriter, Listing B13)
impl<'a> VtkWriter<'a> {
    /// Adds a grid function to the next write; all functions of one write share one output space.
    pub fn function<G: DeviceGrid, S: Source<G>>(self, name: &str, f: &'a S) -> Self;
}
```

### Behaviour and invariants

- **Direct output.** A continuous Lagrange function whose degree and node family equal the geometry's goes out as point data indexed by geometry node, like `.point_data`.
- **Output space.** Otherwise every function of the write is interpolated on the device into one equispaced Lagrange space of degree max(p_geometry, p of each function). The space is discontinuous if any function is not continuous Lagrange; N1curl and RT go into vector DG.
- **Output points.** The output mesh's points are the geometry view (section 29) interpolated into the output space. Discontinuous output duplicates points per cell.
- **Mixing with buffers.** `.point_data` buffers cannot be combined with an output space other than the geometry's: `SpaceMismatch`.
- **Complex functions** are written as `<name>_re` and `<name>_im`.
- **Formats.** VTU, PVTU and VTKHDF, collective as in section 13. High-order pyramids keep the vertices-only rule of ADR-0024.

### Out of scope

Gmsh `$NodeData` and `$ElementNodeData` output; checkpointing and restart; time series.

## 33. Multilevel partitioning on the host

### Purpose

A graph partitioner in Rust that needs no library: multilevel recursive bisection on one process. It serves three callers: `Multilevel`, the built-in partitioner that reads the edges; the device partitioner of section 34, which gives it the coarsest graph; and the nested dissection of section 35, which starts from its bisection (ADR-0086).

### Interface

**Listing G1 — host graphs and the host partitioner (tetraloma-partition)**

```rust
// tetraloma-partition: host only, no CubeCL (dependency rule 9).

/// A graph on one process in CSR form: symmetric and without self-loops.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Graph {
    /// Row offsets: n + 1 entries, starting at 0.
    pub xadj: Vec<u32>,
    /// Neighbours, as vertex indices below n.
    pub adjncy: Vec<u32>,
    /// Vertex weights; None for unit weights.
    pub vwgt: Option<Vec<u32>>,
    /// Edge weights, at least 1 and equal in both directions of an edge; None for unit weights.
    pub adjwgt: Option<Vec<u32>>,
}
impl Graph {
    pub fn num_vertices(&self) -> usize;
    /// The checks of section 12 on one process: lengths, ranges, self-loops, symmetry and totals.
    pub fn validate(&self) -> Result<()>;
    /// Total weight of the edges whose ends lie in different parts, each edge counted once.
    pub fn edge_cut(&self, parts: &[u32]) -> Result<u64>;
    /// The weight of each of `nparts` parts.
    pub fn part_weights(&self, parts: &[u32], nparts: usize) -> Result<Vec<u64>>;
}

/// Multilevel recursive bisection. On several ranks the graph is gathered on rank 0, as for
/// Metis and Scotch.
#[derive(Clone, Copy, Debug, Default)]
pub struct Multilevel { /* seed */ }
impl Multilevel {
    pub fn seed(self, seed: u32) -> Self;                                  // default 0
    /// The part, in 0..nparts, of every vertex of a graph on this process. Not collective.
    pub fn partition_graph(&self, g: &Graph, nparts: usize) -> Result<Vec<u32>>;
}
impl Partitioner for Multilevel { /* name(): "multilevel" */ }

// Hidden hooks for tetraloma-graph, tetraloma-bench and M23's Scotch reference
// (dependency rule 7; ADR-0090).
/// Section 12's checks under `name`, then the graph gathered on rank 0 with scaled weights:
/// Some on rank 0, None elsewhere. Collective; the result is agreed.
#[doc(hidden)]
pub fn gather_graph(comm: &dyn CommDyn, g: &DistGraph, nparts: usize, name: &'static str)
    -> Result<Option<Graph>>;
/// Rank 0's parts, one per global vertex, sent to the owning ranks. Collective.
#[doc(hidden)]
pub fn scatter_parts(comm: &dyn CommDyn, vtxdist: &[i64], parts: Option<Result<Vec<u32>>>)
    -> Result<Vec<i32>>;
/// Section 12's checks under `name` for distributed device graphs (per-rank, not global, row
/// entries capped at 2^31 − 1; uncapped non-negative i64 vertex weights; exact multiset
/// symmetry), then identical distributed GCD / rounding-up power-of-two vertex-weight scaling
/// across all ranks without gathering. Returns this rank's scaled `u32` weights (unit weights
/// when unweighted) and the global vertex count. Added in M22 with `DeviceGraph::from_dist`.
/// Collective; agreed (ADR-0090).
#[doc(hidden)]
pub fn validate_and_scale_dist(comm: &dyn CommDyn, g: &DistGraph, name: &'static str)
    -> Result<(Vec<u32>, u32)>;
/// Scotch's default ordering (`SCOTCH_graphOrder`, deterministic context under `seed`),
/// for M23's tests and benchmarks (keeps FFI in tetraloma-partition, section 22).
#[cfg(feature = "scotch")]
#[doc(hidden)]
pub fn scotch_order(g: &Graph, seed: u32) -> Result<Vec<u32>>;
```

### Behaviour and invariants

- **Recursive bisection.** A vertex set that must hold k parts is split in two, with target weights in the ratio ⌈k/2⌉ : ⌊k/2⌋, and each side is split again in its induced subgraph until it holds one part.
- **One bisection** is multilevel.
    - *Coarsening* is heavy-edge matching. Vertices are visited in a seeded pseudo-random order. For an unmatched vertex, neighbours whose weight added to its own exceeds ⌈3 · W_s / 128⌉ (with W_s the weight of the subgraph) are filtered out first, and it matches with the remaining unmatched neighbour on its heaviest edge, ties to the lowest index. A matched pair becomes one vertex; coarse vertices are numbered in seeded visit order; parallel edges merge and their weights add. Coarsening stops at 64 or fewer vertices, or when a level removes fewer than 10% of the vertices, discarding the stalled level without contracting (ADR-0090).
    - *The initial bisection* is greedy graph growing, tried from every vertex 0..n without an RNG draw when n ≤ 8, and from 8 distinct seeded start vertices chosen by Floyd sampling otherwise (ADR-0090). A region grows from its start vertex by the frontier vertex that reduces the cut most, ties to the lowest index, until it reaches its target weight. When the frontier is empty it continues from the unassigned vertex of lowest index, so disconnected graphs are handled. Each trial is refined as below, and the trial with the smallest cut within the bounds is kept.
    - *Refinement* on every level is boundary Fiduccia–Mattheyses with at most 8 passes. In a pass every vertex moves at most once, highest gain first, ties to the lowest index. A move is admissible if both sides are within their bounds afterwards, or if it strictly reduces the total excess max(0, w_0 − B_0) + max(0, w_1 − B_1) above the bounds. States are compared lexicographically by (excess, cut), with strict improvement resetting the 100-move counter; a pass ends after 100 consecutive moves without a new best state and returns to the best state (ADR-0090).
- **Balance.** The target is 3%, as for the partitioners of section 12. With d = ⌈log2 nparts⌉, a side with target weight t is bounded by ⌈t · (100 d + 3) / (100 d)⌉. All balance arithmetic is in integers.
- **Weights.** `DistGraph` weights are `i64`, and the algorithms use `u32`. Validation checks that `DistGraph` vertex weights are non-negative `i64` (their unscaled sum may exceed 2^31 − 1). `Partitioner::partition` (via `gather_graph`) divides the weights by their greatest common divisor; if their total then exceeds 2^31 − 1, it divides them by the smallest power of two that brings it below, rounding up. Ceiling rounding adds less than 1 scaled unit per vertex (`Σδ < n` on a scaled total `≳ 2^30`), adding up to about `n / 2^30` (under 1% at 10^7 vertices) on top of the 3% balance target. `Multilevel::partition_graph` uses `Graph`'s `u32` vertex weights as given without GCD division (ADR-0090). `DistGraph` has no edge weights, so input edges weigh 1.
- **Rank-0 path.** `Multilevel` runs section 12's checks (with the weight scaling above), gathers the graph on rank 0, partitions it there and scatters the parts, as `Metis` does. The limits of section 12's rank-0 partitioners apply.
- **Determinism.** The algorithm is sequential and uses integers and one generator (SplitMix64, seeded with the seed) only. The same graph, part count and seed give the same partition on every platform. It holds no process-wide state and takes no mutex.
- **Part counts.** 1 ≤ `nparts` ≤ `i32::MAX`, as for `Block` (`nparts` = 0 returns `LengthMismatch { expected: 1, found: 0 }`). One part gives zeros. Parts may stay empty when `nparts` exceeds the number of vertices.
- **Limits.** At most 2^31 − 1 vertices and 2^31 − 1 `adjncy` entries; the scaled vertex-weight total and the edge-weight total over all `adjncy` entries are each at most 2^31 − 1. Otherwise `TooLarge`.
- **Errors.** `LengthMismatch` (including empty `xadj`, non-zero `xadj[0]`, decreasing `xadj`, `xadj[n] != adjncy.len()`, wrong `vwgt`/`adjwgt` length, or `nparts == 0`), `IndexOutOfRange` and `TooLarge` (including `adjwgt` entries equal to 0) as in section 12; `PartitionerFailed { name, code }` with −2 for a self-loop and −3 for an edge without a matching reverse edge (or unequal reverse edge weight), using `name: "graph"` in `Graph::validate` and `name: "multilevel"` in `Multilevel`; on several ranks the errors of the gather, agreed over the ranks.

### Out of scope

- Direct k-way refinement on the host.
- Host threads.
- Edge weights in `DistGraph`, multi-constraint weights, fixed vertices.
- Repartitioning with a migration cost.

## 34. Multilevel partitioning on devices

### Purpose

k-way graph partitioning on the compute devices of the ranks. The graph is coarsened and refined in kernels, on one device or distributed over the ranks with the halo exchange of section 11. Only the coarsest graph goes to the host, to section 33. It partitions meshes that exceed rank 0's memory, and graphs that already live on a device (ADR-0086).

### Interface

**Listing G2 — device graphs and the device partitioner (tetraloma-graph)**

```rust
// tetraloma-graph: depends on tetraloma-partition, tetraloma-parallel, tetraloma-device and
// cubecl; on no mesh crate (dependency rule 9).

/// GraphError has fourteen variants (ADR-0098, ADR-0110). It includes all twelve from
/// ParallelError (section 11), including BackendMismatch, UnsupportedBackend(&'static str)
/// and, from M27, ConflictingAccess and Bridge(String),
/// plus PartitionerFailed { name, code } and NeedsMpiCommunicator(&'static str), with
/// From<ServerError>, From<CommError>, From<DeviceError>, From<ParallelError> and
/// From<PartitionError>. tetraloma re-exports it.
#[non_exhaustive]
#[derive(Debug, Clone)]
pub enum GraphError { /* ... */ }
pub type Result<T, E = GraphError> = core::result::Result<T, E>;

/// One rank's rows of a graph on a device. Local vertices are the owned vertices, then the
/// ghosts: the neighbours that other ranks own.
pub struct DeviceGraph { /* client, communicator, IndexMap, offsets, (neighbour, weight) pairs,
                            vertex weights, global ids */ }
impl DeviceGraph {
    /// A graph on one process. Not collective.
    pub fn from_graph(client: &Client, g: &Graph) -> Result<DeviceGraph>;
    /// This rank's rows of a distributed graph. Collective: section 12's checks, the weight
    /// scaling of section 33, the IndexMap of the vertices, then the upload.
    pub fn from_dist(client: &Client, comm: &dyn CommDyn, g: &DistGraph) -> Result<DeviceGraph>;
    pub fn index_map(&self) -> &IndexMap;
    /// Edge cut and part weights of `parts` (one part per local vertex), summed over the
    /// ranks. Collective.
    pub fn quality(&self, parts: &DeviceBuffer<u32>, nparts: usize) -> Result<Quality>;
}

/// Edge cut, each edge counted once, and the weight of every part, in scaled weights.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Quality { pub edge_cut: u64, pub part_weights: Vec<u64> }

/// Multilevel k-way partitioner on the devices of the ranks.
#[derive(Clone, Debug)]
pub struct DeviceMultilevel { /* client, seed */ }
impl DeviceMultilevel {
    pub fn new(client: &Client) -> DeviceMultilevel;
    pub fn seed(self, seed: u32) -> Self;                                  // default 0
    /// As Partitioner::partition, with the errors of this crate. Collective.
    pub fn partition_on(&self, comm: &dyn CommDyn, g: &DistGraph, nparts: usize)
        -> Result<Vec<i32>>;
    /// The part of every local vertex of a graph on the device. Collective over the graph's
    /// communicator.
    pub fn partition_device(&self, g: &DeviceGraph, nparts: usize) -> Result<DeviceBuffer<u32>>;
}
impl Partitioner for DeviceMultilevel { /* name(): "device-multilevel" */ }

// Hidden test hooks (feature `testing`; dependency rule 7): tetraloma_graph::testing with
// M20 coarsening hooks (`HostGraph`, `CoarseLevel`, `to_host_graph`, `pair_weight_cap`,
// `coarsen_level`, `coarsen_hierarchy`; ADR-0090), plus M21 refinement hooks (one LP pass, one
// rebalancing pass, the refinement of one level) and M22's override of the gather threshold.
// Milestone staging (ADR-0090): M20 delivers `GraphError` (re-exported at `tetraloma`'s root),
// `Result`, `Quality`, `DeviceGraph::{from_graph, index_map, quality}`, single-device coarsening
// and the M20 testing hooks; M21 adds `DeviceMultilevel` and refinement; M22 adds
// `DeviceGraph::from_dist` (using Listing G1's `validate_and_scale_dist`) and distributed levels.
```

### Behaviour and invariants

- **Layout.** Local vertices are `u32`, owned first, then ghosts, as in the graph's `IndexMap`. Global ids fit one `u32`, because a graph has at most 2^31 − 1 vertices. Vertex and edge weights are `u32`, scaled as in section 33, identically on every rank. Each row stores `(neighbour, weight)` pairs interleaved in one buffer. `DeviceGraph::from_graph` validates `g` via `Graph::validate` and merges parallel edges by summing their weights so level 0 is simple, preserving input row order on simple graphs (ADR-0090).
- **Kernels.** Every kernel plans as `KernelKind::Scalar` and takes its launch shape from `LaunchPlan` (section 8). Kernels use integers only, one writer per output element, and no racing atomics (at most commutative `u32` addition atomics, as in `tetraloma-device`'s `histogram` and `radix_sort`). They bind at most six buffers (section 22). Sorting, scans, run-length encoding, gathers and segmented reductions are the primitives of section 7.
- **Scheme.** Levels are numbered from the input graph, level 0.
    1. Coarsen while a level has more than n_c = max(64 · `nparts`, 1024) vertices and fewer than 47 coarse levels exist (at most 48 levels `0..=47` in total, so `coarsen_hierarchy`'s returned `Vec` holds at most 47 coarse levels). If a candidate coarse level has at most n_c vertices, keep it and stop; if it has more than n_c vertices and removes fewer than 10% of the vertices of the level before (`10 * n_coarse > 9 * n_fine`), discard the stalled level without contracting edges and stop (ADR-0090).
    2. Read the coarsest graph to the host and partition it with `Multilevel::partition_graph` and the same seed. If the coarsest graph's directed edge-weight total exceeds 2^31 − 1, scale its `adjwgt` with section 33's GCD / rounding-up power-of-two scaling (preserving every weight ≥ 1 and reverse-edge equality) before calling `Multilevel::partition_graph` (ADR-0090).
    3. From the coarsest level back to level 0, project the partition to the finer level and refine it there.
- **Matching.** A level is matched in at most 8 rounds; the rounds end early when one forms no pair. In a round every unmatched vertex selects one unmatched neighbour, among those whose weight added to its own is at most W_c = ⌈3 · W / (2 · n_c)⌉, with W the total vertex weight. It selects the edge with the largest key `(edge weight, h, smaller global id, larger global id)`, where `h` is a fixed pure-`u32` mixing function of `(u_min, u_max, seed, level, round)` with no `u64` in kernels, the same on host and device: with `lowbias32(x)` (`x ^= x >> 16; x = x.wrapping_mul(0x7feb_352d); x ^= x >> 15; x = x.wrapping_mul(0x846c_a68b); x ^= x >> 16;`), set `s ← lowbias32(u_min ^ 0x9e37_79b9)`, then update `s ← lowbias32(s ^ x)` for `x = u_max, seed, level, round` in that order, and take `h = s` (ADR-0090). Two vertices that select each other are matched. The key is the same from both ends, so the largest remaining edge always forms a pair, and the result does not depend on how the graph is distributed.
- **Two-hop matching.** If more than 25% of a level's vertices are unmatched after the rounds (`4 * unmatched_global > n_global`), each rank computes for every unmatched owned vertex the global id of the neighbour (matched or unmatched) on its heaviest incident edge — breaking ties to the lowest neighbour global id, and giving isolated unmatched vertices the sentinel `u32::MAX` so the sort uses the `unmatched` count already read — sorts all unmatched owned vertices by `(best_nbr_gid, vertex global id)`, and within each maximal run of equal `best_nbr_gid != u32::MAX` pairs consecutive run-local even-offset entries `(2k, 2k + 1)` subject to W_c (ADR-0090). This is Jet's threshold; it keeps stars and hubs from stalling the coarsening.
- **Contraction.** A pair becomes one coarse vertex, owned by the rank that owns its endpoint of smaller global id; an unmatched vertex becomes a coarse vertex of its own rank. Each rank numbers its coarse vertices in the order of those endpoints, and an exclusive scan over the ranks gives global ids. Rows whose coarse vertex another rank owns are sent to that rank through the host; only rows of interface vertices travel. Coarse rows are sorted by `(coarse vertex, coarse neighbour)`; equal entries merge and their weights add; self-loops are dropped. Every level has its own `IndexMap` and scatterers.
- **Coarsening invariants.** The total vertex weight is conserved. The edge cut of any partition of a coarse graph equals the cut of its projection to the finer graph. Every coarse graph is symmetric, without self-loops and duplicate entries. No coarse vertex is heavier than the larger of W_c and the heaviest vertex of the finer level.
- **Gathered levels.** A level with at most 2^22 vertices in total is held on rank 0's device. The first such level is gathered there through the host, coarser levels are built there, and their refinement runs there; the parts are scattered to the ranks when refinement reaches the coarsest distributed level. A graph with at most 2^22 vertices is gathered at level 0. If coarsening stops for lack of progress on a distributed level, that level is gathered when it has at most 2^24 vertices and at most 2^31 − 1 global row entries; otherwise the partitioner fails with code −6 (ADR-0090).
- **Quality.** `DeviceGraph::quality` checks `parts.len() == self.index_map().num_local()` (`LengthMismatch`), `1 <= nparts <= 4096` (`LengthMismatch { expected: 1, found: 0 }` / `TooLarge`) and every `parts[v] < nparts` (`IndexOutOfRange`, checked via device max reduction), returning `Quality { edge_cut: 0, part_weights: vec![0; nparts] }` for empty graphs without launching kernels over empty inputs. Owned-row cut weights are summed per cube in exact `(lo, hi)` `u32` carry arithmetic (no `u64` and no 64-bit atomics), summed in `u64` across cubes and ranks and divided by 2; owned part weights accumulate per cube in shared-memory `u32` atomics (`<= 16 KiB`) and are summed across cubes and ranks in `u64` (ADR-0090).
- **Refinement of a level** follows Jet, made deterministic as in Krause, Gottesbüren and Maas. L_max = ⌈103 · W / (100 · nparts)⌉. A pass is an LP pass when every part weighs at most L_max, and a rebalancing pass otherwise.
    - *LP pass.* `conn(v, p)` is the weight of v's edges into part p. For every unlocked owned vertex v with a neighbour in another part, `d(v)` is the other part of largest `conn`, ties to the lower part, and `F(v) = conn(v, d(v)) − conn(v, part(v))`. v is a candidate if `F(v) ≥ 0`, or if `−F(v) < ⌊c · conn(v, part(v))⌋`, with `c = 3/4` above level 0 and `c = 1/4` on level 0. Candidates are ordered by `F`, largest first, then by global id. `F2(v)` is `F(v)` recomputed as if every candidate neighbour before v in that order had moved. The vertices with `F2(v) ≥ 0` move, all at once. A forward scatter brings `(d, F)` of ghost candidates before `F2` is computed, and the new parts afterwards. Moved vertices are locked in the next LP pass.
    - *Rebalancing pass.* A part may receive if it weighs at most ⌊W / nparts⌋. For every vertex v of a part above L_max, `t(v)` is the receiving part of largest `conn`, or the lightest receiving part when none is adjacent, ties to the lower part, and its loss is `conn(v, part(v)) − conn(v, t(v))`. The class of a loss ℓ is `32 + sign(ℓ) · ⌈log2(|ℓ| + 1)⌉`. Per overweight part, its vertices are ordered by `(class, global id)`, and the shortest prefix whose weight covers the part's excess over L_max is selected. Per receiving part, the selected vertices bound for it are taken in the same order while the part stays at most L_max. The vertices taken move at once. Global ids are contiguous per rank in rank order, so the order is the same on one rank and on several: ranks all-reduce the weight per `(part, class)` and take their share in rank order by an exclusive scan.
    - *End of a level.* The best partition seen is kept, and the projected partition counts as seen: among those within L_max the one of smallest cut, the earliest on ties; if none is within L_max, the one of smallest maximum part weight. The level ends after 12 consecutive passes without a new best whose cut is below 999/1000 of the previous best (Jet's values), after 256 passes, or at cut 0, and returns the best partition.
    - *Reads.* On a single-device or gathered level, each pass reads back only the cut and the `nparts` part weights. On a distributed level, an LP pass also runs the host-staged halo exchange (`Scatterer::forward`), and a rebalancing pass reads back the local `(part, class)` weight arrays for the rank all-reduce and exclusive scan and uploads the per-rank cutoffs.
- **Balance.** The target is 3%. Rebalancing does not guarantee it for every graph; the roadmap states what is tested.
- **Determinism.** For the same graph, distribution over ranks, part count and seed, the partition is the same on every backend, vector size and CPU thread count. A graph with at most 2^22 vertices also gets the same partition on every number of ranks and for every distribution of its rows.
- **Limits.**
    - 1 ≤ `nparts` ≤ 4096: part weights are accumulated per cube in shared memory (using commutative `u32` addition atomics), of which section 7 assumes 16 KiB. `nparts` = 0 returns `LengthMismatch { expected: 1, found: 0 }`; more than 4096 parts return `TooLarge`; `nparts` = 1 returns zeros without coarsening; an empty graph returns empty output.
    - At most 2^31 − 1 vertices in total. Per rank at most 2^31 − 1 local vertices and 2^31 − 1 row entries (the global sum of row entries across ranks may exceed 2^31 − 1). Scaled vertex-weight total (after section 33's GCD / power-of-two scaling from `i64`) and the weighted degree of every vertex on every level at most 2^31 − 1. Otherwise `TooLarge`.
    - Every array fits the device's largest allocation (section 7); otherwise `AllocationTooLarge`.
- **Errors.** `partition_on`, `partition_device`, `from_dist` and `quality` return `GraphError` and agree on it over the ranks, as section 11's collective operations do. Through `Partitioner::partition`, `AllocationTooLarge` becomes `PartitionerFailed { name: "device-multilevel", code: −4 }`, `UnsupportedPrecision` and `Server` become code −5, and variants shared with `PartitionError` map one to one. M21 must decide how to handle `BackendMismatch`, `UnsupportedBackend`, `ConflictingAccess` and `Bridge(String)` before implementing the host adapter. None of them has a host counterpart (ADR-0098, ADR-0110). Code −6 is stalled coarsening. Codes −2 and −3 are section 12's.

### Out of scope

- GPU-aware exchange (deferred with section 11's).
- Folding distributed levels onto fewer ranks, other than the gather on rank 0.
- Initial partitioning on the device.
- More than 4096 parts.
- Repartitioning with a migration cost, multi-constraint weights, hypergraphs.
- Vertex separators on the device.

## 35. Nested dissection orderings

### Purpose

Fill-reducing elimination orders of symmetric sparse matrices by nested dissection, together with the separator tree, on the host. Sparse direct solvers built on the foundation crates use the order to limit fill, and the top of the tree to split a matrix among ranks (ADR-0086).

### Interface

**Listing G3 — nested dissection (tetraloma-partition)**

```rust
/// An elimination order with its separator tree.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Dissection {
    /// perm[i] is the vertex eliminated at position i.
    pub perm: Vec<u32>,
    /// Tree nodes in postorder: node t holds the positions ranges[t]..ranges[t + 1] of perm.
    /// One entry more than there are nodes.
    pub ranges: Vec<u32>,
    /// The parent of every node; u32::MAX for a root.
    pub parent: Vec<u32>,
}
impl Dissection {
    /// The position of every vertex: inverse[perm[i]] = i.
    pub fn inverse(&self) -> Vec<u32>;
}

/// Nested dissection by multilevel vertex separators, with minimum degree on small subgraphs.
#[derive(Clone, Copy, Debug)]
pub struct NestedDissection { /* seed: 0, leaf_size: 120 */ }
impl Default for NestedDissection { /* ... */ }
impl NestedDissection {
    pub fn seed(self, seed: u32) -> Self;
    /// Subgraphs of at most `n` vertices are ordered by minimum degree; clamped to 1..=65536.
    pub fn leaf_size(self, n: usize) -> Self;
    /// The order of g. Vertex weights are honoured; edge weights are ignored. Not collective.
    pub fn order(&self, g: &Graph) -> Result<Dissection>;
}
```

### Behaviour and invariants

- **Dissection.** A subgraph with more than `leaf_size` vertices is split into A, B and a separator S, with no edge between A and B. Its positions are A's, then B's, then S's, so S is eliminated last. A and B are dissected in the same way. A subgraph of at most `leaf_size` vertices is a leaf.
- **Tree.** Every leaf and every separator is one node. The nodes of A, then those of B, then S's node follow each other in `ranges`; S's node is the parent of the last node of A and of the last node of B. A separator may be empty; its node then holds no position.
- **Separator.** The subgraph is coarsened as in one bisection of section 33 and bisected there. On the coarsest level S is a minimum vertex cover, by vertex count, of the cut edges, found by bipartite matching in vertex-index order. On every finer level the projection of S is refined by vertex Fiduccia–Mattheyses: moving a vertex v of S to a side puts v's neighbours on the other side into S, with gain w(v) minus their weight. Passes, pass ends and tie-breaks are those of section 33. A move is admissible if the heavier side then weighs at most ⌈6 · w / 10⌉, with w the weight of the subgraph, or if it reduces that side. The best state is the lightest separator within the bound.
- **Leaves** are ordered by minimum degree: at each step the vertex with the fewest neighbours in the elimination graph, ties to the lowest index.
- **Invariants.** `perm` is a permutation of the vertices. `ranges` starts at 0, does not decrease and ends at n. `parent[t]` is above t for every node but the roots, and the subtree of a node holds consecutive positions. No edge joins vertices held in the subtrees of two different children of a node.
- **Fill** of an order is the number of entries of the Cholesky factor of a positive definite matrix with the graph's pattern, permuted by `perm`, the diagonal included. The tests compute it symbolically.
- **Unsymmetric matrices.** The caller passes the pattern of A + Aᵀ.
- **Determinism** as in section 33.
- **Limits and errors** as `Graph::validate` in section 33. An empty graph gives an empty order without nodes.

### Out of scope

- Separators computed on devices, and host threads.
- Orders of graphs distributed over ranks.
- Elimination trees, column counts and supernodes, which belong to the solver.
- Approximate minimum degree as an ordering of whole graphs.
- Constrained orderings.
