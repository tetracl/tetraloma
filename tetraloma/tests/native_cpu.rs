//! Backend interoperability across the workspace.

use tetraloma::prelude::*;
use tetraloma::{AllocationId, CubeclBufferView, DeviceBuffer};
use tetraloma_graph::DeviceGraph;
use tetraloma_partition::Graph;
use tetraloma_testing::{square_box, test_client};

#[test]
fn owned_client_device_and_cubecl_buffer_view_interop() {
    let native = std::env::var("TETRALOMA_TEST_DEVICE").as_deref() == Ok("native-cpu");
    let raw_device = if native {
        cubecl::Device::cpu().unwrap()
    } else {
        tetraloma_testing::cubecl_test_device()
    };
    let device: Device = tetraloma::Device::from_cubecl(raw_device.clone());
    let opened = device.client().unwrap();
    let converted = Device::from(raw_device).client().unwrap();
    assert!(opened.same_backend_domain(&converted));
    let selected: Client = if native {
        opened
    } else {
        let selected = test_client();
        assert!(opened.same_backend_domain(&selected));
        selected
    };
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
fn submesh_tag_errors_are_agreed_before_collectives() {
    use tetraloma::CommDyn;
    use tetraloma_device::{ServerError, testing::foreign_client};
    use tetraloma_testing::ThreadComm;

    ThreadComm::run(2, |comm| {
        let rank = comm.rank();
        let client = test_client();
        let mesh: Mesh<f32, D3, D3, _> = MeshBuilder::new(&client).build_on(comm).unwrap();
        let owner = if rank == 0 { foreign_client() } else { client };
        // Facets and edges have not been created. All ranks must still agree
        // on the buffer error before consulting that topology.
        for dim in [2, 1, 3] {
            let tags = MeshTags {
                dim,
                indices: DeviceBuffer::uninit(&owner, 0).unwrap(),
                values: DeviceBuffer::uninit(&owner, 0).unwrap(),
            };
            let error = match dim {
                2 => mesh.facet_submesh(&tags).err(),
                1 => mesh.edge_submesh(&tags).err(),
                _ => mesh.cell_submesh(&tags).err(),
            };
            match rank {
                0 => assert!(matches!(
                    error,
                    Some(GridError::Server(ServerError::ForeignHandle { .. }))
                )),
                _ => assert!(
                    matches!(error, Some(GridError::RemoteFailure { rank: 0 })),
                    "{error:?}"
                ),
            }
        }
    });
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
