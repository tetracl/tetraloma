//! Interoperability with a GPU through CubeCL: views of its buffers, and a GPU rank among native
//! ranks.

use super::*;
use tetraloma::{AllocationId, CubeclBufferView};

#[test]
fn owned_client_device_and_cubecl_buffer_view_interop() {
    let raw_device = tetraloma_testing::cubecl_test_device();
    let device: Device = tetraloma::Device::from_cubecl(raw_device.clone());
    let opened = device.client().unwrap();
    let converted = Device::from(raw_device).client().unwrap();
    assert!(opened.same_backend_domain(&converted));
    let selected: Client = test_client();
    assert!(opened.same_backend_domain(&selected));
    let raw = selected.as_cubecl().unwrap();
    let client = tetraloma::Client::from_cubecl(raw.clone());
    assert_eq!(client.name(), raw.name());
    assert!(client.properties().memory.max_page_size > 0);
    assert!(!client.is_native_cpu());

    let b = DeviceBuffer::from_host(&client, &[1u32, 2, 3]).unwrap();
    let id: AllocationId = b.allocation_id();
    assert_eq!(id, b.share().allocation_id());
    assert_ne!(id, b.deep_clone().unwrap().allocation_id());
    let view: CubeclBufferView<'_, u32> = b.as_cubecl().unwrap();
    assert_eq!((view.len(), view.padded_len()), (3, 16));
    assert_eq!(view.handle().size_in_used(), 64);
    // SAFETY: neither argument is passed to a kernel, and 4 divides the padded length.
    unsafe {
        let _ = view.arg();
        let _ = view.vector_arg(4);
    }

    let mesh: Mesh<f32, D2, D2> = square_box(Cell2::Triangle, 1, 1).build(&client).unwrap();
    let grid_client: &Client = DeviceGrid::client(&mesh);
    assert!(grid_client.same_backend_domain(&client));
    let space = FunctionSpace::geometry(&mesh).unwrap();
    assert_eq!(space.num_global_dofs(), 4);
    let graph = DeviceGraph::from_graph(
        grid_client,
        &Graph {
            xadj: vec![0, 1, 2],
            adjncy: vec![1, 0],
            vwgt: None,
            adjwgt: None,
        },
    )
    .unwrap();
    assert_eq!(graph.index_map().num_owned(), 2);
    client.sync().unwrap();
}

#[test]
fn native_orientation_works_with_a_gpu_peer() {
    orientation_ranks(
        "native_cpu::gpu::native_orientation_works_with_a_gpu_peer",
        false,
        tetraloma_testing::cubecl_reference_client,
    );
}
