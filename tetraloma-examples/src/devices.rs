//! The device a build opens, and what the book's chapter "Compute devices" describes of it.
//!
//! [`open`] turns a device name (for example the value of [`DEVICE_VAR`]) into a tetraloma
//! device, and [`run`] prints the device's properties and builds a small mesh on it.

use std::error::Error;

use cubecl::Device;
use cubecl::device::{DeviceUnavailable, MetalDevice, WgpuDeviceKind};
use cubecl::prelude::CubeElement;
use tetraloma::Client;
use tetraloma::prelude::*;

/// The environment variable that names the device of the `devices` program: `native-cpu`, `cpu`, `cubecl-cpu`, `cuda`,
/// `hip`, `vulkan`, `metal-native`, `metal` or `wgpu`, or unset for the first device the build
/// can open. tetraloma's own tests read the same variable.
pub const DEVICE_VAR: &str = "TETRALOMA_TEST_DEVICE";

// ANCHOR: open
/// The device `name` selects; `gpu` is the GPU index of CUDA and HIP, counted round again from 0
/// if the machine has fewer GPUs. An empty name tries CUDA, HIP, Vulkan, native Metal, Metal
/// through wgpu and the CPU runtime in turn and takes the first that opens.
///
/// # Errors
///
/// `DeviceUnavailable` if the build does not link the runtime (turn on its cubecl feature) or
/// the machine has no such device, and an error for an unknown name.
///
/// # Example
///
/// ```
/// let client = tetraloma_examples::devices::open("cpu", 0)?.client()?;
/// assert_eq!(client.name(), "cpu");
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn open(name: &str, gpu: usize) -> Result<tetraloma::Device, Box<dyn Error>> {
    if name.is_empty() {
        // Each constructor returns NotLinked when its runtime is absent.
        let device = share_gpu(Device::cuda, gpu)
            .or_else(|_| share_gpu(Device::rocm, gpu))
            .or_else(|_| Device::vulkan(WgpuDeviceKind::DefaultDevice))
            .or_else(|_| Device::metal(MetalDevice::DefaultDevice))
            .or_else(|_| Device::metal_msl(WgpuDeviceKind::DefaultDevice))
            .or_else(|_| Device::cpu())?;
        return Ok(device.into());
    }
    let device = named(name, gpu).ok_or_else(|| {
        format!(
            "unknown device '{name}': expected native-cpu, cpu, cubecl-cpu, cuda, hip, vulkan, \
                 metal-native, metal or wgpu"
        )
    })?;
    Ok(device?)
}

// An unrecognised name differs from a recognised device that failed to open.
pub(super) fn named(
    name: &str,
    gpu: usize,
) -> Option<Result<tetraloma::Device, DeviceUnavailable>> {
    let device = match name {
        "native-cpu" => return Some(Ok(tetraloma::Device::cpu())),
        "cpu" | "cubecl-cpu" => Device::cpu(),
        "cuda" => share_gpu(Device::cuda, gpu),
        "hip" => share_gpu(Device::rocm, gpu),
        "vulkan" => Device::vulkan(WgpuDeviceKind::DefaultDevice),
        "metal" => Device::metal_msl(WgpuDeviceKind::DefaultDevice),
        "metal-native" => Device::metal(MetalDevice::DefaultDevice),
        "wgpu" => Device::wgpu(WgpuDeviceKind::DefaultDevice),
        _ => return None,
    };
    Some(device.map(tetraloma::Device::from_cubecl))
}

// Opens GPU `gpu`, or GPU `gpu % available` on a machine with fewer GPUs, so that MPI ranks share
// them. `open` is `Device::cuda` or `Device::rocm`.
pub(super) fn share_gpu<D>(
    open: impl Fn(usize) -> Result<D, DeviceUnavailable>,
    gpu: usize,
) -> Result<D, DeviceUnavailable> {
    match open(gpu) {
        Err(DeviceUnavailable::NoSuchDevice { available, .. }) if available > 0 => {
            open(gpu % available)
        }
        result => result,
    }
}
// ANCHOR_END: open

/// Prints the runtime, the name and the properties of `client`'s device (f64 support, the
/// limits tetraloma respects, the widest vector size for `F`), and builds a small mesh in `F`
/// on it.
///
/// The mesh is the unit square as two triangles. On the native CPU, `run` checks the cell
/// and vertex counts. On CubeCL it checks that the area is 1. On a device
/// without f64 it also checks that an f64 mesh is refused with `UnsupportedPrecision`. It checks
/// that the device offers at least the six buffers per kernel that tetraloma's kernels use.
///
/// # Errors
///
/// The errors of mesh creation and of `measure`; allocation and device errors.
///
/// # Panics
///
/// If a check fails.
pub fn run<F: Real>(client: &Client) -> tetraloma::Result<()> {
    // ANCHOR: properties
    let properties = client.properties();
    let hardware = &properties.hardware;
    let f64_support = properties.supports_type(<f64 as CubeElement>::cube_type());
    println!("runtime:               {}", client.name());
    println!("device:                {}", properties.identity.name);
    println!(
        "f64:                   {}",
        if f64_support { "yes" } else { "no" }
    );
    println!(
        "largest allocation:    {} MiB",
        properties.memory.max_page_size >> 20
    );
    match properties.memory.max_memory() {
        Some(bytes) => println!("memory:                {} MiB", bytes >> 20),
        None => println!("memory:                not reported"),
    }
    println!("buffers per kernel:    {}", hardware.max_bindings);
    println!(
        "shared memory:         {} KiB per cube",
        hardware.max_shared_memory_size >> 10
    );
    println!("units per cube:        {}", hardware.max_units_per_cube);
    println!(
        "plane size:            {} to {}",
        hardware.plane_size_min, hardware.plane_size_max
    );
    match hardware.num_cpu_cores {
        Some(cores) => println!("CPU threads:           {cores}"),
        None => println!(
            "multiprocessors:       {}",
            hardware
                .num_streaming_multiprocessors
                .map_or_else(|| "not reported".to_string(), |n| n.to_string())
        ),
    }
    let widest = properties
        .io_optimized_vector_sizes(size_of::<F>())
        .next()
        .unwrap_or(1);
    println!(
        "widest vector:         {widest} lanes of {}",
        std::any::type_name::<F>()
    );
    // ANCHOR_END: properties
    assert!(
        hardware.max_bindings >= 6,
        "{} offers {} buffers per kernel; tetraloma's kernels use up to 6",
        properties.identity.name,
        hardware.max_bindings
    );
    assert!(properties.memory.max_page_size > 0 && widest.is_power_of_two());

    // ANCHOR: mesh
    // The unit square as two triangles of degree 1.
    let coords = [0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0];
    let triangles = [0, 1, 2, 3, 2, 1];
    let p1 = CoordinateElement::<D2> {
        cell: Cell2::Triangle,
        degree: 1,
        family: NodeFamily::Equispaced,
    };
    let mesh: PlanarMesh<F> = MeshBuilder::new(client)
        .nodes(&coords, None)
        .cell_block(p1, &triangles, None)
        .build()?;
    if client.is_native_cpu() {
        // Geometry kernels currently require CubeCL.
        let cells = mesh.cell_blocks()[0].index_map.num_owned();
        let vertices = mesh.vertex_index_map().num_owned();
        assert_eq!((cells, vertices), (2, 4));
        println!(
            "a mesh in {}: {cells} cells, {vertices} vertices",
            std::any::type_name::<F>()
        );
        return Ok(());
    }
    let area = mesh.measure(1)?;
    println!("a mesh in {}: area {area}", std::any::type_name::<F>());

    if !f64_support {
        // Mesh creation checks the precision: an f64 mesh fails here, before any kernel runs.
        let refused: tetraloma::Result<PlanarMesh<f64>> = MeshBuilder::new(client)
            .nodes(&coords, None)
            .cell_block(p1, &triangles, None)
            .build();
        match refused {
            Err(error @ GridError::UnsupportedPrecision { .. }) => {
                println!("a mesh in f64: refused ({error})");
            }
            other => panic!("an f64 mesh without f64 support: {:?}", other.err()),
        }
    }
    // ANCHOR_END: mesh
    let tol = 10.0 * crate::tol::<F>();
    assert!((area - 1.0).abs() <= tol, "the area is {area}, not 1");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use cubecl::device::RuntimeId;

    /// The GPUs that `ranks` ranks open on a machine with `available` CUDA GPUs.
    fn gpus_of_ranks(ranks: usize, available: usize) -> Vec<Result<usize, DeviceUnavailable>> {
        let open = |index| {
            if index < available {
                Ok(index)
            } else {
                Err(DeviceUnavailable::NoSuchDevice {
                    runtime: RuntimeId::Cuda,
                    available,
                })
            }
        };
        (0..ranks).map(|rank| share_gpu(open, rank)).collect()
    }

    #[test]
    fn ranks_share_the_gpus_only_when_there_are_too_few() {
        let opened = |gpus: &[usize]| gpus.iter().copied().map(Ok).collect::<Vec<_>>();
        // Fewer GPUs than ranks.
        assert_eq!(gpus_of_ranks(4, 1), opened(&[0, 0, 0, 0]));
        assert_eq!(gpus_of_ranks(4, 2), opened(&[0, 1, 0, 1]));
        assert_eq!(gpus_of_ranks(4, 3), opened(&[0, 1, 2, 0]));
        // As many, and more: every rank has its own.
        assert_eq!(gpus_of_ranks(4, 4), opened(&[0, 1, 2, 3]));
        assert_eq!(gpus_of_ranks(2, 4), opened(&[0, 1]));
    }

    #[test]
    fn sharing_does_not_hide_a_missing_gpu_or_runtime() {
        let none = DeviceUnavailable::NoSuchDevice {
            runtime: RuntimeId::Cuda,
            available: 0,
        };
        assert_eq!(gpus_of_ranks(2, 0), [Err(none), Err(none)]);
        let not_linked = DeviceUnavailable::NotLinked(RuntimeId::Hip);
        assert_eq!(
            share_gpu(|_| Err::<usize, _>(not_linked), 1),
            Err(not_linked)
        );
    }

    #[test]
    fn devices_example_on_native_cpu() {
        let client = open("native-cpu", 0).unwrap().client().unwrap();
        run::<f32>(&client).unwrap();
        run::<f64>(&client).unwrap();
    }

    #[test]
    fn explicit_metal_never_falls_back_to_cpu() {
        let selected = crate::device_for("metal", 0);
        assert_eq!(
            selected.is_ok(),
            Device::metal_msl(WgpuDeviceKind::DefaultDevice).is_ok()
        );
        if let Ok(device) = selected {
            assert!(matches!(device, tetraloma::Device::CubeCl(Device::Wgpu(_))));
        }
    }

    #[test]
    fn explicit_native_metal_never_falls_back() {
        let selected = crate::device_for("metal-native", 0);
        assert_eq!(
            selected.is_ok(),
            Device::metal(MetalDevice::DefaultDevice).is_ok()
        );
        if let Ok(device) = selected {
            assert!(matches!(
                device,
                tetraloma::Device::CubeCl(Device::Metal(_))
            ));
        }
    }

    /// Without a name, the native Metal runtime comes before Metal through wgpu and the CPU
    /// runtime in a build that links all three (docs/dev-environment.md, "Test commands").
    #[cfg(all(target_os = "macos", feature = "metal-native", feature = "metal"))]
    #[test]
    fn native_metal_comes_before_wgpu_metal() {
        Device::metal_msl(WgpuDeviceKind::DefaultDevice).expect("Metal through wgpu opens");
        let native = |device| matches!(device, tetraloma::Device::CubeCl(Device::Metal(_)));
        assert!(native(open("", 0).unwrap()));
        assert!(native(crate::device_for("", 0).unwrap()));
    }

    #[test]
    fn cpu_names_select_distinct_backends() {
        use tetraloma::Device as Backend;

        assert!(matches!(
            crate::device_for("native-cpu", 0),
            Ok(Backend::Cpu)
        ));
        #[cfg(feature = "cpu")]
        for name in ["cpu", "cubecl-cpu", ""] {
            assert!(matches!(crate::device_for(name, 0), Ok(Backend::CubeCl(_))));
        }
        assert!(
            open("native-cpu", 0)
                .unwrap()
                .client()
                .unwrap()
                .is_native_cpu()
        );
        #[cfg(feature = "cpu")]
        for name in ["cpu", "cubecl-cpu"] {
            assert!(!open(name, 0).unwrap().client().unwrap().is_native_cpu());
        }
    }
}
