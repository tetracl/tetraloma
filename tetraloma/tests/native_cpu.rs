//! Backend interoperability across the workspace.

use tetraloma::prelude::*;
use tetraloma::{AllocationId, CubeclBufferView, DeviceBuffer};
use tetraloma_graph::DeviceGraph;
use tetraloma_partition::Graph;
use tetraloma_testing::{square_box, test_client};

#[test]
fn owned_client_device_and_cubecl_buffer_view_interop() {
    let device: Device = tetraloma::Device::from_cubecl(cubecl::Device::cpu().unwrap());
    let cpu: Client = device.client().unwrap();
    assert!(!cpu.is_native_cpu());
    let selected = if std::env::var("TETRALOMA_TEST_DEVICE").as_deref() == Ok("native-cpu") {
        cpu
    } else {
        test_client()
    };
    let raw = selected.as_cubecl().unwrap();
    let client = tetraloma::Client::from_cubecl(raw.clone());
    assert_eq!(client.name(), raw.name());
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
fn empty_inputs_still_require_the_mesh_server() {
    use tetraloma_device::{ServerError, SortKeys, testing::foreign_client};
    let client = test_client();
    let other = foreign_client();
    let mut mesh: Mesh<f32, D2, D2> = square_box(Cell2::Triangle, 1, 1).build(&client).unwrap();
    mesh.create_entities(1).unwrap();
    let keys = SortKeys::uninit(&other, 0, 2).unwrap();
    assert!(matches!(
        mesh.topology().match_entities(1, &keys),
        Err(GridError::Server(ServerError::ForeignHandle { .. }))
    ));
    let tags = MeshTags {
        dim: 2,
        indices: DeviceBuffer::uninit(&client, 0).unwrap(),
        values: DeviceBuffer::uninit(&other, 0).unwrap(),
    };
    assert!(matches!(
        mesh.cell_submesh(&tags),
        Err(GridError::Server(ServerError::ForeignHandle { .. }))
    ));
}

#[test]
fn vtk_rejects_foreign_attachments_before_download() {
    use tetraloma_device::{ServerError, testing::foreign_client};
    let mesh: Mesh<f32, D2, D2> = square_box(Cell2::Triangle, 1, 1)
        .build(&test_client())
        .unwrap();
    let data = DeviceBuffer::<f32>::uninit(&foreign_client(), 0).unwrap();
    let result = VtkWriter::vtu("unused.vtu")
        .point_data("foreign", &data, 1)
        .write(&mesh);
    assert!(matches!(
        result,
        Err(GridError::Server(ServerError::ForeignHandle { .. }))
    ));
}
