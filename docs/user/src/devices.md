# Compute devices

Use `tetraloma::Device` to select the built-in CPU backend or wrap a `cubecl::Device`.
Its `client()?` returns the `tetraloma::Client` you pass to mesh and buffer constructors. This chapter describes each backend, how
to choose one, which precisions it supports, how MPI ranks share GPUs, when data moves between
host and device, and which performance settings you can change.

The table summarises the backends. The cubecl feature is the one you turn on in your
`Cargo.toml` ([Installation](getting-started/installation.md#runtime-features-of-cubecl)).

| Backend | cubecl feature | Device | f64 | Tested |
| --- | --- | --- | --- | --- |
| Native CPU | none | `tetraloma::Device::cpu()` | yes | on every change (macOS, Linux) |
| CUDA | `cuda` | `cubecl::Device::cuda(index)` | yes | NVIDIA data-centre GPUs, after every kernel change |
| HIP | `hip` | `cubecl::Device::rocm(index)` | yes | by hand |
| Vulkan | `vulkan` | `cubecl::Device::vulkan(kind)` | if the adapter has `shaderFloat64` | continuous integration, software Vulkan |
| Metal | `metal-native` | `cubecl::Device::metal(kind)` | no | on every change (Apple silicon) |
| Metal through wgpu | `metal` | `cubecl::Device::metal_msl(kind)` | no | not tested; [can give wrong results](#metal) |
| wgpu (WGSL) | `wgpu` | `cubecl::Device::wgpu(kind)` | with `SHADER_F64` | best effort |

The program `devices` of the repository opens a device and prints what this chapter describes:

```sh
cargo run --release -p tetraloma-examples --example devices
```

## The CPU runtime

The built-in CPU backend runs tetraloma on the host's processor, with no GPU and no CubeCL
runtime. It is the default of the book's examples, and every test of a library operation runs on
it, in `f32` and `f64`. It supports buffers and all `tetraloma-device` primitives, including
reductions, prefix sums, histograms, stable radix sorting and grouping. You can also pass a
native client to `IndexMap::scatterer` for forward and reverse
[halo exchange](tutorials/halo-exchange.md#scatterers). With a native client you can build
[mesh topology](concepts/meshes.md#cells-and-entities), create edges and faces, query
connectivity, and match entities by their vertex indices. Cell orientation uses the same
vertex origin IDs as on a GPU.

On the native CPU, use `DeviceGraph::from_graph` to build a graph and
`DeviceGraph::quality` to measure a partition's edge cut and part weights. On a
tagged mesh, select a physical group by value with `mesh.tags().group(dim, value)` or
by name with `mesh.tags().named(codim, name)`.

The geometry kernels run on the native CPU too: physical points, Jacobians and their
determinants and inverses, normals, the [measure](concepts/geometric-factors.md) of a mesh, and the
[pull-back](concepts/pull-back.md) of physical points. They use the CPU's SIMD registers, and
the results do not depend on the register width or the number of threads.

[Manifold orientation](concepts/orientation.md#manifold-orientation) (`Mesh::orient`) and
[submeshes](tutorials/tags-submeshes.md) run on the native CPU as well, and so do reading and
writing meshes.

[Function spaces](fem/function-spaces.md) run on the native CPU too: their numbering, and the
[evaluation and integration](fem/evaluation.md) of real and complex functions at quadrature points
and at points inside cells. The results do not depend on the register width or the number of
threads. [Kernels that you write](tutorials/kernels.md) with CubeCL need a GPU.

```rust
use tetraloma::{Client, DeviceBuffer};
# fn main() -> Result<(), tetraloma::DeviceError> {
let client = Client::cpu_with_threads(2)?;
let data = DeviceBuffer::from_host(&client, &[1.0f64, 2.0])?;
let mut view = data.share();
view.write_host(&[3.0, 4.0])?;
assert_eq!(data.to_host()?, [3.0, 4.0]);
# Ok(())
# }
```

`tetraloma::Client::cpu()?` and `tetraloma::Device::cpu().client()?` share a process-wide worker pool.
Set `TETRALOMA_CPU_THREADS` to a positive integer before opening the first client.
Otherwise the pool uses the parallelism available to the process. To override that setting,
use `Client::cpu_with_threads(n)?` or `Device::cpu_with_threads(n).client()?` for a dedicated
pool of `n` workers. Native clients can share buffers across pools. Copy uses the destination
client's pool. Operations finish before returning. Changing the number of workers preserves
the order of the reduction tree and the bits of the result. A reverse halo sum starts with
the owner's value and adds received contributions in order.

The native backend detects the host SIMD width at run time (NEON, AVX2 with FMA or AVX-512,
with a scalar fallback). Its buffers have at least 64-byte alignment and zero padding.
A native buffer has no CubeCL handle. The contents of a buffer from `DeviceBuffer::uninit` are
unspecified, as on a GPU; `DeviceBuffer::zeros` gives zeros.

A native client keeps the memory of dropped buffers of 1 MiB or more and uses it for later ones,
because fresh memory from the operating system is slow. In use and kept together, it holds at
most as much as was in use at one time. The memory goes back to the system when the client, its
clones and its buffers are dropped.

The kernels are compiled with your program, so the first call of a function is as fast as later
ones. Each thread processes contiguous blocks of cells or elements. Results are bitwise
reproducible, and kernels that compute each cell or point independently, such as the geometric
factors, also give the same bits at every vector width.

CubeCL has a CPU runtime of its own, which you can still link and wrap with
`tetraloma::Device::from_cubecl`. tetraloma neither supports nor tests it. Use
`tetraloma::Device::cpu()` instead.

## Metal

On Apple silicon, use CubeCL's native Metal runtime: the cubecl feature `metal-native`, opened with
`cubecl::Device::metal(MetalDevice::DefaultDevice)`. It needs macOS 15 or newer. tetraloma is tested
on it.

**Warning: Metal through wgpu can give wrong results without an error.** The cubecl feature `metal`
(`cubecl::Device::metal_msl`) reaches the same GPU through wgpu, which compiles kernels with fast
math. On an M3 Max with macOS 27.3, Apple's compiler then dropped a term from a sum in one of
tetraloma's kernels, and the Jacobians were wrong. We know of no wrong result at tetraloma's default
settings, but your own kernels can be affected too, and tetraloma no longer tests this path. If you
use it, compare your results with the CPU backend.

To move a program from wgpu to the native runtime, change the cubecl feature from `metal` to
`metal-native`, and `Device::metal_msl(WgpuDeviceKind::DefaultDevice)` to
`Device::metal(MetalDevice::DefaultDevice)`. Nothing else in tetraloma's interface changes.

Metal has no 64-bit floating-point arithmetic, so meshes on Metal use `f32`; an `f64` mesh is
refused (see [f64 support](#f64-support)).

## CUDA

The cubecl feature `cuda` runs kernels on NVIDIA GPUs, and `cubecl::Device::cuda(index)` opens the GPU
with that index. CUDA supports `f32` and `f64`. CubeCL compiles each kernel to PTX with its own
LLVM, and the NVIDIA driver compiles the PTX for the GPU when the kernel is first loaded.

The build needs the CUDA toolkit, because the CUDA bindings read the CUDA version from the toolkit's
`nvcc` at build time: set `CUDA_PATH` to the toolkit and put its `nvcc` on the `PATH`. At run time
only the driver is needed with `cuda`; `cuda-cpp` also needs the toolkit's NVRTC. Two rules about
versions follow:

- **Volta GPUs (V100) need CUDA 12.** CUDA 13 dropped Volta (compute capability 7.0), so build
  for these GPUs with a CUDA 12.x toolkit. Ampere (A100) and Hopper (GH200) GPUs work with CUDA 12
  and 13.
- **The toolkit must not be newer than the driver with `cuda-cpp`.** CubeCL's alternative CUDA
  compiler, the cubecl feature `cuda-cpp`, compiles CUDA C++ with NVRTC from the toolkit. The
  driver must then understand the PTX that the toolkit emits, so the toolkit's CUDA version must
  not be newer than the one `nvidia-smi` reports for the driver. Otherwise loading a kernel
  fails with `CUDA_ERROR_UNSUPPORTED_PTX_VERSION`. The default `cuda` path has no such rule.

## Vulkan

The cubecl feature `vulkan` runs kernels through wgpu on Vulkan, with kernels compiled to SPIR-V.
`cubecl::Device::vulkan(WgpuDeviceKind::DefaultDevice)` opens the default adapter;
`WgpuDeviceKind::DiscreteGpu(i)` and `IntegratedGpu(i)` choose one of several. Vulkan works on
Linux and Windows with the GPU vendor's driver, and on machines without a GPU with a software
driver such as Mesa's lavapipe, which tetraloma's continuous integration uses.

Whether `f64` works depends on the adapter: it needs the Vulkan feature `shaderFloat64`. Check
for it at run time as [f64 support](#f64-support) shows.

## HIP and wgpu

The cubecl feature `hip` runs kernels on AMD GPUs through ROCm, with `cubecl::Device::rocm(index)`. It
supports `f32` and `f64`. tetraloma tests HIP by hand only, not after every change.

The cubecl feature `wgpu` lets wgpu choose among the graphics APIs the machine offers, such as
DirectX 12 on Windows, and compiles kernels to WGSL.
`cubecl::Device::wgpu(WgpuDeviceKind::DefaultDevice)` opens it. `f64` needs the wgpu feature
`SHADER_F64`. This backend is supported on a best-effort basis. tetraloma's kernels use at most
six buffers each and no 64-bit or floating-point atomics, so they fit WebGPU-class devices.

## Choosing a device at run time

Each `cubecl::Device` constructor exists in every build. When the build does not link a runtime, the
constructor returns `DeviceUnavailable::NotLinked`; when the machine has no such device, it
returns `DeviceUnavailable::NoSuchDevice`. A program can therefore try the devices it prefers in
turn, and the same source works with any set of features. In a build without a GPU runtime,
this falls through to the native CPU:

```rust
use cubecl::Device;
use cubecl::device::{MetalDevice, WgpuDeviceKind};
# fn main() -> Result<(), Box<dyn std::error::Error>> {

// The first device that opens: a CUDA GPU, a Vulkan or Metal GPU, else the CPU.
let device = Device::cuda(0)
    .or_else(|_| Device::vulkan(WgpuDeviceKind::DefaultDevice))
    .or_else(|_| Device::metal(MetalDevice::DefaultDevice))
    .map_or_else(|_| tetraloma::Device::cpu(), tetraloma::Device::from_cubecl);
let client = device.client()?;
println!("running on {}", client.name());
# Ok(())
# }
```

If you already have a CubeCL client, wrap it with `tetraloma::Client::from_cubecl(raw)`.
Cloning the wrapper shares the connection. Use `client.as_cubecl()` to borrow the underlying
client for a [custom kernel](tutorials/kernels.md#the-launch). It returns `None` on the native
CPU, where `client.is_native_cpu()` is `true`.

For CubeCL, use the same client for all buffers in an operation. Mixing backends produces
`DeviceError::BackendMismatch`. An operation that requires a different backend returns
`DeviceError::UnsupportedBackend` with the operation name.

The program `devices` goes one step further and reads the device's name from the environment
variable `TETRALOMA_TEST_DEVICE`, which tetraloma's own tests use for the same purpose. Its
function `open` maps a name to a device; an empty name tries the devices in turn:

```rust,ignore
{{#include ../../../tetraloma-examples/src/devices.rs:open}}
```

Its `main` reads the variable, opens the device and runs the rest of the program in `f64` or
`f32`:

```rust,ignore
{{#include ../../../tetraloma-examples/examples/devices.rs:main}}
```

On a Mac, this runs it on Metal:

```sh
TETRALOMA_TEST_DEVICE=metal-native cargo run --release -p tetraloma-examples --features metal-native --example devices
```

The program then prints the device's properties, read from the client:

```rust,ignore
{{#include ../../../tetraloma-examples/src/devices.rs:properties}}
```

Of these, the largest allocation limits the size of a mesh: every array of a mesh on one device
(on one MPI rank) must fit into a single allocation of this size, or mesh creation fails with
`GridError::AllocationTooLarge`. Spread such a mesh over more ranks. Fields at quadrature points
are split into chunks automatically and have no such limit.

## f64 support

Every mesh has a scalar type, `f32` or `f64`, and tetraloma checks it against the device whenever
a mesh is created. On a device without `f64`, creating an `f64` mesh fails with
[`GridError::UnsupportedPrecision`](api/tetraloma/enum.GridError.html) before any kernel runs.
The program `devices` computes the area of a small mesh on every device. On a device without `f64`
it also checks that a mesh in `f64` is refused.

```rust,ignore
{{#include ../../../tetraloma-examples/src/devices.rs:mesh}}
```

To support every device, write the mesh code generic over the scalar and choose `F` from the
device's properties:

```rust
use cubecl::prelude::CubeElement;
use tetraloma::prelude::*;

/// The length of [0, 2] as a mesh of two intervals, computed in `F`.
fn length<F: Real>(client: &Client) -> tetraloma::Result<f64> {
    let p1 = CoordinateElement::<D1> { cell: Cell1::Interval, degree: 1, family: NodeFamily::Equispaced };
    let mesh: Mesh<F, D1, D1> = MeshBuilder::new(client)
        .nodes(&[0.0, 0.5, 2.0], None)
        .cell_block(p1, &[0, 1, 1, 2], None)
        .build()?;
    mesh.measure(1)
}

# fn main() -> Result<(), Box<dyn std::error::Error>> {
let client = tetraloma::Device::cpu().client()?;
let has_f64 = client.properties().supports_type(<f64 as CubeElement>::cube_type());
// The CPU supports f64; Metal does not.
assert!(has_f64);
let total = if has_f64 { length::<f64>(&client)? } else { length::<f32>(&client)? };
assert!((total - 2.0).abs() < 1e-12);
# Ok(())
# }
```

tetraloma's tests hold results to a relative tolerance of $10^{-5}$ in `f32` and $10^{-12}$ in
`f64`. Quadrature rules and basis tables are computed in `f64` on the host and rounded to
`F` once, and coordinates are stored relative to the mesh's centre, which keeps `f32` results
close to the `f64` ones. [Precision](concepts/precision.md) explains the rules.

## One GPU per MPI rank

An MPI program runs one process, a *rank*, per device. Ranks on the same node must open different
GPUs. [`local_gpu_index`](api/tetraloma/fn.local_gpu_index.html) returns the rank's index among the
ranks of its node, which is the GPU it should open:

```rust
use cubecl::Device;
use tetraloma::prelude::*;
# fn main() -> Result<(), Box<dyn std::error::Error>> {

// Under MPI, `comm` is `Mpi::world(&universe)`; one process alone is `Serial`.
let comm = Serial;
let gpu = local_gpu_index(&comm);
assert_eq!(gpu, 0);
// GPU `gpu` of this node, or the CPU where there is no CUDA GPU.
let device = Device::cuda(gpu)
    .map_or_else(|_| tetraloma::Device::cpu(), tetraloma::Device::from);
let client = device.client()?;
println!("rank {} runs on {}", comm.rank(), client.name());
# Ok(())
# }
```

Start as many ranks per node as the node has GPUs, for example `mpirun -n 4` on a node with four
GPUs. `local_gpu_index` does not know how many GPUs there are: with more ranks than GPUs,
`cubecl::Device::cuda` fails on the extra ranks, and the code above falls back to the CPU there.

Ranks can also share a GPU. The results are correct, but the ranks take turns on the GPU and share
its memory, so do this to test a program, not to make it faster. The error
`DeviceUnavailable::NoSuchDevice` says how many GPUs are `available`. If there is at least one, the
rank can open the GPU `gpu % available` instead. The function `open` of the program `devices`
([Choosing a device at run time](#choosing-a-device-at-run-time)) does this, and so do the
book's MPI programs.

tetraloma's tests run under MPI on the CPU, on 1 to 4 ranks, and on CUDA, on 2 and 4 ranks that share
one GPU. Metal is tested without MPI only: MPI programs can open a Metal device, but no regular test
covers this.

Each rank works on its mesh from one host thread: a [`Mesh`](api/tetraloma/struct.Mesh.html) is not
`Send`, so the compiler stops you from moving it to another thread. tetraloma does not initialise
MPI. Your program requests `mpi::initialize_with_threading(mpi::Threading::Funneled)`
and wraps the world communicator in tetraloma's `Mpi`. If MPI provides only `Single`,
limit native CPU work to one worker per rank ([Distributed meshes](tutorials/distributed.md)). Halo
exchanges copy the values to the host, send them with MPI and copy them back ([Halo
exchange](tutorials/halo-exchange.md)). Sending directly from GPU memory, with a GPU-aware
MPI, is planned but not yet available ([Reserved features](features.md#reserved-features)).

On the CPU, each rank starts one thread per hardware thread that the rank may use. If you run
several ranks per node, bind each rank to its share of the cores (Open MPI:
`--map-by node:PE=<cores per rank> --bind-to core`) or set `TETRALOMA_CPU_THREADS` to the number
of threads per rank, or the ranks' threads compete for the same cores.

## Host–device transfers

The data of a mesh stays on the device, and tetraloma copies between host and device only where
you ask for it or where it cannot be avoided. Every copy blocks until it is done, so a copy inside
a loop over cells is slow; copy whole arrays once instead.

To check whether two buffers share storage, compare their `allocation_id()` values.
A call to `share()` preserves the `AllocationId`, while `deep_clone()?` creates a new allocation.
For CubeCL interoperation, `buffer.as_cubecl()?` borrows a `CubeclBufferView` without copying.
Its `handle()` gives access to the CubeCL allocation.

These calls copy:

- **Mesh creation** uploads the input arrays once. Reading a file reads it on the host and uploads
  the mesh.
- **Quadrature rules** are computed on the host and their tables are uploaded the first time a
  mesh uses them, then cached.
- **Explicit copies**: [`DeviceBuffer::from_host`](api/tetraloma/struct.DeviceBuffer.html),
  `write_host` and `to_host`, and `to_host_cell_major` of a
  [`QuadField`](api/tetraloma/struct.QuadField.html). Use them to give a kernel its input and to
  look at results.
- **`Mesh::read_node`** copies the whole node array to read one node: for tests and debugging only.
- **`measure`** sums each block on the device and reads one number per block, which it adds in
  `f64` on the host.
- **Device graphs**: [`DeviceGraph::from_graph`](api/tetraloma_graph/struct.DeviceGraph.html)
  uploads a host graph, and `DeviceGraph::quality` blocks to read back the range-check maximum,
  per-cube cut partials and per-part weights.
- **File output** and **halo exchange** copy to the host, by their nature.

Everything else, from geometric factors to connectivity, is computed on the device and returned
as device arrays. Distributed meshes add the exchanges between ranks, which go through the host.
Buffers are created, written and read like this:

```rust
use tetraloma::prelude::*;
# fn main() -> Result<(), Box<dyn std::error::Error>> {

let client = tetraloma::Device::cpu().client()?;
// Host to device.
let mut values = DeviceBuffer::from_host(&client, &[1.0f64, 2.0, 3.0])?;
// Overwrite on the device from the host; the length must match.
values.write_host(&[4.0, 5.0, 6.0])?;
// Device to host, blocking.
assert_eq!(values.to_host()?, [4.0f64, 5.0, 6.0]);
# Ok(())
# }
```

Methods of `DeviceBuffer` and the functions of
[`tetraloma-device`](api/tetraloma_device/index.html) (its primitives, `LaunchPlan` and
`check_precision`) return [`DeviceError`](api/tetraloma/enum.DeviceError.html) rather than
`GridError`. In any function that returns `tetraloma::Result`, `?` converts a `DeviceError` into
the matching `GridError` variant.

## Lending buffers to another library

With the feature [`tetrabridge`](features.md#tetrabridge), a program lends a `DeviceBuffer` on a GPU
to another library that is built on CubeCL. Nothing is copied. Make the buffer with the client from
`Client::from_bridge`. Then:

- `buffer.bridge_view()` lends it for reading, as a `tetrabridge::BufferView`.
- `buffer.bridge_view_mut()` lends it for writing, as a `tetrabridge::BufferViewMut`.

Both exist for elements of type `f32`, `f64` and `u32`. A view has the `len()` elements of the
buffer, without the padding, and borrows the buffer for as long as it lives. The page of
[`DeviceBuffer`](api/tetraloma/struct.DeviceBuffer.html) has an example of each.

**One context and one thread.** All libraries use clones of one `tetrabridge::Context`. A view is
bound in a kernel, and `Context::sync` is called, only on the thread that made the context. Other
threads may still use tetraloma's client: its work goes to the context's stream, and `Context::sync`
waits for it. Work through any other CubeCL client of the same GPU is not covered, and a read after
`Context::sync` can then return old data.

**Drop aliases before you lend for writing.** `bridge_view_mut` returns `ConflictingAccess` while a
`share()` of the buffer exists, or a clone of the `handle()` of its `CubeclBufferView`. You need not
wait for work that an alias has submitted, because the other library's kernels run after it. Kernel
arguments from `arg()` and `vector_arg()`, and bindings that you make from the handle yourself, are
not counted. Do not use one while the buffer is lent for writing.

**After a device fault.** If `Context::sync` fails, the context lends no more views, and
`bridge_view` returns `Bridge` with the reason. Drop the buffers and the client. A new context is not
certain to work in the same process: after a fault in a kernel, CUDA refuses the GPU until the
process ends, and on Metal the fault stays with the stream. Restart the program.

**One revision of Tetrabridge.** tetraloma, the other libraries and your program must all use the
same revision. If a library names another one, a `[patch]` section in the `Cargo.toml` of your
program gives all of them the revision that tetraloma uses. Cargo refuses a patch to the same
address, so write the address with a second slash:

```toml
[patch."https://github.com/tetracl/tetrabridge"]
tetrabridge = { git = "https://github.com//tetracl/tetrabridge", rev = "8b5e8b5304e5be3f9437dfde2eda48aad30f9926" }
```

## Performance settings

Build with `--release` to optimise the native CPU kernels and other host code. CubeCL kernels
compile at run time in both profiles.

tetraloma chooses vector widths, tile widths and kernel strategies from built-in policies, which
were measured on CPUs and GPUs of several vendors. The defaults are good on every platform tested,
so you need not change them. To experiment, four environment variables override the policies.
Each is read once, when tetraloma first needs it, and an invalid value stops the program with a
panic that names the valid ones.

| Variable | Values | Overrides |
| --- | --- | --- |
| `TETRALOMA_VECTOR_SIZE` | `policy`, `scalar`, `widest`, or a power of two from 1 to 16 | the number of SIMD lanes of every vectorised kernel |
| `TETRALOMA_QUAD_TILE` | 1, 2, 4, 8 or 16 | how many cells are interleaved in fields at quadrature points |
| `TETRALOMA_GEOM_STRATEGY` | `policy`, `direct`, `loops`, `sumfact`, `shared`, `cooperative`, or a list such as `Jacobian=sumfact,Points=loops` | the strategy of the geometric-factor kernels |
| `TETRALOMA_FUNCTION_STRATEGY` | `policy`, `direct`, `loops`, `sumfact`, `shared`, `cooperative`, or a list such as `FunctionEval=shared,DofTransform=loops` | the strategy of the function-space kernel families |

The vector size is capped by what the device and the data allow, so a large value is safe. A
strategy that does not apply to a cell type, degree or rule falls back to `loops`. These settings are
meant to change speed; results agree within the rounding tolerances whatever you choose. On the
CPU, kernels that treat cells or points independently give the same bits at every vector
size, while sums such as `measure` add their terms in an order that depends on the vector size,
and the strategies of the geometric factors round differently. For a fixed setting on one device,
results are bitwise reproducible.

```sh
TETRALOMA_VECTOR_SIZE=scalar cargo run --release -p tetraloma-examples --example first_program
```

The six function-space kernel families of
[`KernelKind`](api/tetraloma_device/enum.KernelKind.html) (`FunctionGather`, `DofTransform`,
`FunctionEval`, `FunctionEvalComplex`, `FunctionAccumulate` and `Interpolate`) follow the same
policies: `TETRALOMA_VECTOR_SIZE` overrides their vector width and
`TETRALOMA_FUNCTION_STRATEGY` overrides their evaluation strategy like `TETRALOMA_GEOM_STRATEGY`
does for the geometric-factor kernels.

Other choices are yours to make in the program: the polynomial degree of quadrature rules, and,
for distributed meshes, the partitioner and the cell ordering ([Distributed
meshes](tutorials/distributed.md)). Large meshes on one device are limited by the largest
allocation the device allows, which the program `devices` prints.
