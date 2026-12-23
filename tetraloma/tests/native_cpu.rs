//! Backend interoperability across the workspace.

use tetraloma::prelude::*;
use tetraloma::{AllocationId, CubeclBufferView, DeviceBuffer};
use tetraloma_device::{ServerError, testing::foreign_client};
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
        tetraloma_testing::cubecl_cpu_client()
    } else {
        test_client()
    };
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

#[track_caller]
fn assert_foreign_buffer_error(mesh_client: &Client, error: Option<GridError>) {
    let error = error.expect("mesh accepted a foreign buffer");
    // foreign_client() always wraps a separate CubeCL server.
    if mesh_client.is_native_cpu() {
        assert!(matches!(error, GridError::BackendMismatch), "{error:?}");
    } else {
        assert!(
            matches!(error, GridError::Server(ServerError::ForeignHandle { .. })),
            "{error:?}"
        );
    }
}

#[test]
fn empty_inputs_still_require_the_mesh_server() {
    use tetraloma_device::SortKeys;
    let client = test_client();
    let other = foreign_client();
    let mut mesh: Mesh<f32, D2, D2> = square_box(Cell2::Triangle, 1, 1).build(&client).unwrap();
    mesh.create_entities(1).unwrap();
    let keys = SortKeys::uninit(&other, 0, 2).unwrap();
    assert_foreign_buffer_error(
        mesh.client(),
        mesh.topology().match_entities(1, &keys).err(),
    );
    let tags = MeshTags {
        dim: 2,
        indices: DeviceBuffer::uninit(&client, 0).unwrap(),
        values: DeviceBuffer::uninit(&other, 0).unwrap(),
    };
    assert_foreign_buffer_error(mesh.client(), mesh.cell_submesh(&tags).err());
}

#[test]
fn submesh_tag_errors_are_agreed_before_collectives() {
    use tetraloma::CommDyn;
    use tetraloma_testing::run_thread_ranks;

    run_thread_ranks(2, |comm| {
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
                0 => assert_foreign_buffer_error(mesh.client(), error),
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
    let mesh: Mesh<f32, D2, D2> = square_box(Cell2::Triangle, 1, 1)
        .build(&test_client())
        .unwrap();
    let data = DeviceBuffer::<f32>::uninit(&foreign_client(), 0).unwrap();
    let result = VtkWriter::vtu("unused.vtu")
        .point_data("foreign", &data, 1)
        .write(&mesh);
    assert_foreign_buffer_error(mesh.client(), result.err());
}

#[test]
fn native_buffer_contract_and_exhaustive_error_wiring() {
    use tetraloma::{DeviceError, GraphError, ParallelError, VECTOR_PAD};
    use tetraloma_device::{
        copy,
        testing::{record_backend_launches, with_properties},
    };

    let client = Client::cpu().unwrap();
    let other = Client::cpu_with_threads(2).unwrap();
    let reference = tetraloma_testing::cubecl_cpu_client();
    assert!(client.is_native_cpu() && client.as_cubecl().is_none());
    assert!(client.same_backend_domain(&other));
    assert_eq!(VECTOR_PAD, 16);
    for n in [0, 1, 15, 16, 17] {
        let data = vec![7u32; n];
        let original = DeviceBuffer::from_host(&client, &data).unwrap();
        let mut dest = DeviceBuffer::<u32>::uninit(&other, n).unwrap();
        let zero = DeviceBuffer::<u32>::zeros(&client, n).unwrap();
        let padded = n.max(1).next_multiple_of(16);
        for b in [&original, &dest, &zero] {
            assert_eq!((b.len(), b.padded_len()), (n, padded));
            assert!(b.native_data_ptr_align().unwrap() >= 64);
            assert!(matches!(
                b.as_cubecl(),
                Err(DeviceError::UnsupportedBackend(_))
            ));
            assert_eq!(b.read_padded_host().unwrap()[n..], vec![0; padded - n]);
        }
        assert_eq!(dest.to_host().unwrap(), vec![0; n]);
        assert_eq!(zero.to_host().unwrap(), vec![0; n]);
        let mut alias = original.share();
        let independent = original.deep_clone().unwrap();
        assert_eq!(original.allocation_id(), alias.allocation_id());
        assert_ne!(original.allocation_id(), independent.allocation_id());
        tetraloma_device::fill(&mut alias, 99).unwrap();
        assert_eq!(
            alias.read_padded_host().unwrap()[n..],
            vec![if n == 0 { 0 } else { 99 }; padded - n]
        );
        let changed: Vec<_> = (0..n as u32).map(|i| i + 42).collect();
        alias.write_host(&changed).unwrap();
        assert_eq!(original.to_host().unwrap(), changed);
        assert_eq!(
            original.read_padded_host().unwrap()[n..],
            vec![0; padded - n]
        );
        copy(&original, &mut alias).unwrap();
        copy(&original, &mut dest).unwrap();
        assert_eq!(dest.to_host().unwrap(), changed);
        assert_eq!(
            cubecl::future::block_on(original.to_host_async()).unwrap(),
            changed
        );
        assert_eq!(alias.read_padded_host().unwrap()[n..], vec![0; padded - n]);
        assert_eq!(independent.to_host().unwrap(), data);
        let mut foreign = DeviceBuffer::from_host(&reference, &data).unwrap();
        let (_, counts) = record_backend_launches(|| {
            assert!(matches!(
                copy(&original, &mut foreign),
                Err(DeviceError::BackendMismatch)
            ));
            assert!(matches!(
                copy(&foreign, &mut dest),
                Err(DeviceError::BackendMismatch)
            ));
        });
        assert_eq!((counts.native, counts.cubecl), (0, 0));
    }
    let mut limits = client.properties().clone();
    limits.memory.max_page_size = 64;
    with_properties(limits, || {
        assert!(matches!(
            DeviceBuffer::<u32>::uninit(&client, 17),
            Err(DeviceError::AllocationTooLarge {
                bytes: 128,
                max: 64
            })
        ));
    });

    macro_rules! conversions {
        ($variant:ident $(($name:literal))?) => {{
            let err = DeviceError::$variant $(($name))?;
            let parallel = ParallelError::from(err.clone());
            assert!(matches!(parallel, ParallelError::$variant $(($name))?));
            for graph in [GraphError::from(err.clone()), GraphError::from(parallel.clone())] {
                assert!(matches!(graph, GraphError::$variant $(($name))?));
            }
            for grid in [GridError::from(err), GridError::from(parallel)] {
                assert!(matches!(grid, GridError::$variant $(($name))?));
            }
        }};
    }
    conversions!(BackendMismatch);
    conversions!(UnsupportedBackend("CubeCL"));
}

fn topology_snapshot<F: Real>(client: &Client) -> Vec<Vec<u32>> {
    use tetraloma_device::SortKeys;
    use tetraloma_testing::{cube_box, mixed_box};
    let mut rows = Vec::new();
    for host in [cube_box(Cell3::Tetrahedron, 2, 1), mixed_box(2, 1)] {
        let mut mesh: Mesh<F, D3, D3> = host.build(client).unwrap();
        for dim in [1, 2] {
            mesh.create_entities(dim).unwrap();
            mesh.create_connectivity(dim, 3).unwrap();
            let topo = mesh.topology();
            let Connectivity::Upward(up) = topo
                .connectivity(ConnKey {
                    from: dim as u8,
                    to: 3,
                })
                .unwrap()
            else {
                panic!()
            };
            let Connectivity::Downward(down) = topo
                .connectivity(ConnKey {
                    from: 3,
                    to: dim as u8,
                })
                .unwrap()
            else {
                panic!()
            };
            rows.push(up.offsets.to_host().unwrap());
            rows.push(up.indices.to_host().unwrap());
            for block in down {
                rows.push(block.data.to_host().unwrap());
            }
            for block in topo.entity_blocks(dim).unwrap() {
                let mut keys = block.vertices.data.to_host().unwrap();
                for key in keys.chunks_exact_mut(block.vertices.stride as usize) {
                    key.sort_unstable();
                }
                let keys =
                    SortKeys::from_host(client, &keys, block.vertices.stride as usize).unwrap();
                let matched = topo.match_entities(dim, &keys).unwrap().to_host().unwrap();
                assert_eq!(
                    matched,
                    (block.offset..block.offset + keys.len() as u32).collect::<Vec<_>>()
                );
                rows.push(matched);
            }
        }
        for b in 0..host.blocks.len() {
            rows.push(
                mesh.topology()
                    .permutation_info(b)
                    .unwrap()
                    .to_host()
                    .unwrap(),
            );
        }
    }
    rows
}

#[test]
fn native_topology_graph_and_tags_zero_cubecl_launches() {
    use crate::graph_coarsen::{build_spec, format_a10_fixture};
    use tetraloma_device::testing::record_backend_launches;
    use tetraloma_graph::testing::{coarsen_hierarchy, coarsen_level, to_host_graph};
    use tetraloma_testing::{native_m24_mpi, run_thread_ranks};

    let default = Client::cpu().unwrap();
    let (_, _, graph) = build_spec(3);
    // Equal edge weights force hash tie-breaking. Compare the assignments, not
    // just the number of pairs, with CubeCL at a wrapping seed and high level.
    let cycle = Graph {
        xadj: (0..=1024).map(|i| 2 * i).collect(),
        adjncy: (0..1024)
            .flat_map(|i| [(i + 1023) % 1024, (i + 1) % 1024])
            .collect(),
        ..Graph::default()
    };
    let matching = |client: &Client| {
        let graph = DeviceGraph::from_graph(client, &cycle).unwrap();
        coarsen_level(&graph, 2, u32::MAX, 46)
            .unwrap()
            .fine_to_coarse
            .to_host()
            .unwrap()
    };
    let reference = tetraloma_testing::cubecl_cpu_client();
    let expected = matching(&reference);
    let expected_topo = topology_snapshot::<f32>(&reference);
    let mut baseline = None;
    for threads in [
        None,
        Some(1),
        Some(2),
        Some(4),
        Some(std::thread::available_parallelism().unwrap().get()),
    ] {
        let client =
            threads.map_or_else(|| default.clone(), |t| Client::cpu_with_threads(t).unwrap());
        let (snapshot, counts) = record_backend_launches(|| {
            assert_eq!(matching(&client), expected);
            let topo = topology_snapshot::<f32>(&client);
            assert_eq!(topo, expected_topo);
            assert_eq!(topo, topology_snapshot::<f64>(&client));
            let tags = native_m24_mpi::check_mesh(&Serial, &client);
            let dg = DeviceGraph::from_graph(&client, &graph).unwrap();
            let levels = coarsen_hierarchy(&dg, 8, 0).unwrap();
            let first = to_host_graph(&levels[0].graph).unwrap();
            assert_eq!(
                format_a10_fixture(&first),
                include_str!("fixtures/m20_mixed_l1_8parts_seed0.txt")
            );
            let level = coarsen_level(&dg, 8, 0, 0).unwrap();
            assert_eq!(to_host_graph(&level.graph).unwrap(), first);
            let maps = levels
                .iter()
                .map(|l| l.fine_to_coarse.to_host().unwrap())
                .collect::<Vec<_>>();
            (topo, tags, maps)
        });
        assert!(counts.native > 0 && counts.cubecl == 0);
        assert_eq!(baseline.get_or_insert_with(|| snapshot.clone()), &snapshot);
        run_thread_ranks(2, |comm| {
            let (_, counts) =
                record_backend_launches(|| native_m24_mpi::check_graph(&comm, &client));
            assert!(counts.native > 0 && counts.cubecl == 0);
        });
    }
}

#[test]
fn native_m24_mpi_check_suite() {
    let available = std::thread::available_parallelism().map_or(1, usize::from);
    let client = Client::cpu().unwrap();
    for ranks in 1..=4 {
        tetraloma_testing::run_thread_ranks(ranks, |comm| {
            let props = tetraloma_device::testing::device_properties(&client);
            assert!(props.hardware.num_cpu_cores.unwrap() as usize <= (available / ranks).max(1));
            tetraloma_testing::native_m24_mpi::check_all(&comm)
        });
    }
}

// Isolate the rank pool so a hung exchange cannot strand later ThreadComm tests.
fn orientation_ranks(name: &str, empty: bool, mixed: bool) {
    use std::time::Duration;
    use tetraloma_testing::{native_m24_mpi::check_orientation, run_isolated_thread_ranks};

    run_isolated_thread_ranks(name, 2, Duration::from_secs(60), |comm| {
        let client = if mixed && comm.rank() == 0 {
            tetraloma_testing::cubecl_cpu_client()
        } else {
            Client::cpu().unwrap()
        };
        check_orientation::<f32>(&comm, &client, empty);
        check_orientation::<f64>(&comm, &client, empty);
    });
}

#[test]
fn native_orientation_uneven_ranks() {
    orientation_ranks("native_cpu::native_orientation_uneven_ranks", false, false);
}

#[test]
fn native_orientation_all_empty() {
    orientation_ranks("native_cpu::native_orientation_all_empty", true, false);
}

#[test]
fn native_orientation_works_with_cubecl_peer() {
    orientation_ranks(
        "native_cpu::native_orientation_works_with_cubecl_peer",
        false,
        true,
    );
}

/// The words of a mesh as one list per array: rows, origin ids and flags of its cells, their
/// global numbers, dofmaps, the bits of the nodes, and the cell tags.
fn mesh_words<F, TD, GD, C>(mesh: &Mesh<F, TD, GD, C>) -> Vec<Vec<u64>>
where
    F: Real,
    TD: TopoDim + EmbeddedIn<GD>,
    GD: Dim,
    C: Comm,
{
    let wide = |b: &DeviceBuffer<u32>| b.to_host().unwrap().into_iter().map(u64::from).collect();
    let numbers = |map: &IndexMap| {
        let own = [map.num_owned() as u64, map.owned_range().0 as u64];
        let ghosts = map.ghosts().iter().map(|&g| g as u64);
        let owners = map.ghost_owners().iter().map(|&r| r as u64);
        own.into_iter().chain(ghosts).chain(owners).collect()
    };
    let mut out = vec![
        numbers(mesh.topology().vertex_index_map()),
        numbers(mesh.node_index_map()),
        wide(mesh.topology().vertex_origin_ids()),
    ];
    let nodes = mesh.nodes().to_host().unwrap();
    out.push(nodes.iter().map(|x| x.widen().to_bits()).collect());
    for (b, cells) in mesh.cell_blocks().iter().enumerate() {
        out.push(numbers(&cells.index_map));
        for b in [
            &cells.vertices.data,
            &cells.origin_ids,
            &cells.flags,
            &mesh.geometry_block(b).dofmap.data,
        ] {
            out.push(wide(b));
        }
    }
    if let Some(tags) = mesh.tags().physical(TD::N) {
        out.push(wide(&tags.indices));
        let values = tags.values.to_host().unwrap();
        out.push(values.into_iter().map(|v| v as u64).collect());
    }
    out
}

/// The words of a child and of its `EntityMap`.
fn child_words<F, TD, GD, C>((mesh, map): &(Mesh<F, TD, GD, C>, EntityMap)) -> Vec<Vec<u64>>
where
    F: Real,
    TD: TopoDim + EmbeddedIn<GD>,
    GD: Dim,
    C: Comm,
{
    let mut out = mesh_words(mesh);
    let (parents, children) = map.parent_to_child();
    for b in [
        map.child_to_parent(),
        parents,
        children,
        map.vertex_to_parent(),
        map.node_to_parent(),
    ] {
        out.push(b.to_host().unwrap().into_iter().map(u64::from).collect());
    }
    out
}

/// `orient` on a flipped sphere and all four submeshes of a mixed box, on `client`.
fn orient_and_submesh_words<F: Real, C: Comm>(comm: &C, client: &Client) -> Vec<Vec<u64>> {
    use tetraloma_testing::{mixed_box, sphere};

    let sphere = sphere(4, 1).with_flipped_cells(7, 0.5);
    let mut surface = sphere
        .chunk(comm.rank(), comm.size())
        .builder::<F, D2, D3>(client)
        .unwrap()
        .build_on(comm.clone())
        .unwrap();
    surface.orient(OrientationRule::Outward).unwrap();
    let mut out = mesh_words(&surface);

    let mut volume = mixed_box(8, 1)
        .chunk(comm.rank(), comm.size())
        .builder::<F, D3, D3>(client)
        .unwrap()
        .build_on(comm.clone())
        .unwrap();
    volume.create_entities(2).unwrap();
    volume.create_connectivity(1, 3).unwrap();
    let tags = |dim, indices: Vec<u32>| MeshTags {
        dim,
        values: DeviceBuffer::from_host(client, &vec![3; indices.len()]).unwrap(),
        indices: DeviceBuffer::from_host(client, &indices).unwrap(),
    };
    let every = |step, len: usize| (0..len as u32).step_by(step).collect();
    let cells = volume.cell_blocks().iter();
    let cells = cells.map(|b| b.index_map.num_local()).sum();
    let edges = volume.entity_blocks(1).unwrap()[0].index_map.num_local();
    let boundary = volume.boundary().unwrap();
    let facets = boundary.1.child_to_parent().to_host().unwrap();
    let mut facets: Vec<u32> = facets.into_iter().step_by(2).collect();
    facets.sort_unstable();
    out.extend(child_words(&boundary));
    out.extend(child_words(
        &volume.facet_submesh(&tags(2, facets)).unwrap(),
    ));
    out.extend(child_words(
        &volume.edge_submesh(&tags(1, every(3, edges))).unwrap(),
    ));
    out.extend(child_words(
        &volume.cell_submesh(&tags(3, every(2, cells))).unwrap(),
    ));
    out
}

/// Every array of an oriented surface and of the four submeshes is the CubeCL one, word by word,
/// for every number of workers and with launches split into many blocks, on one rank and three.
#[test]
fn native_orient_and_submeshes_equal_cubecl_at_every_thread_count() {
    use tetraloma_device::testing::{record_backend_launches, with_cpu_block_bytes};

    fn check<F: Real, C: Comm>(comm: &C) {
        let want = orient_and_submesh_words::<F, C>(comm, &tetraloma_testing::cubecl_cpu_client());
        let all = std::thread::available_parallelism().unwrap().get();
        for threads in [1, 2, 4, all] {
            let client = Client::cpu_with_threads(threads).unwrap();
            let (got, counts) = record_backend_launches(|| {
                with_cpu_block_bytes(4096, || orient_and_submesh_words::<F, C>(comm, &client))
            });
            assert!(counts.native > 0 && counts.cubecl == 0);
            assert_eq!(got.len(), want.len());
            for (i, (got, want)) in got.iter().zip(&want).enumerate() {
                assert!(got == want, "array {i}, {threads} threads");
            }
        }
    }
    check::<f32, _>(&Serial);
    check::<f64, _>(&Serial);
    tetraloma_testing::run_thread_ranks(3, |comm| check::<f64, _>(&comm));
}

#[test]
fn cubecl_reference_handles_native_cpu_grid() {
    use crate::common::reference::{self, RefFactor};
    use tetraloma::{FacetQuadRule, QuadRule};
    use tetraloma_testing::{cubecl_cpu_client, cubecl_reference_client, mixed_surface, supports};

    fn check<F: Real>() {
        let native = Client::cpu().unwrap();
        let candidate = cubecl_reference_client();
        let cubecl = if supports::<F>(&candidate) {
            candidate
        } else {
            cubecl_cpu_client()
        };

        let host_sq = square_box(Cell2::Triangle, 2, 2).perturbed(0.03);
        let m_nat: Mesh<F, D2, D2> = host_sq.build(&native).unwrap();
        let m_cub: Mesh<F, D2, D2> = host_sq.build(&cubecl).unwrap();
        let r_nat = QuadRule::for_grid(&m_nat, 2).unwrap();
        let r_cub = QuadRule::for_grid(&m_cub, 2).unwrap();
        let pts_nat = r_nat.get(Cell2::Triangle).unwrap();
        let pts_cub = r_cub.get(Cell2::Triangle).unwrap();

        let to_bits = |v: Vec<F>| {
            v.into_iter()
                .map(|x| x.widen().to_bits())
                .collect::<Vec<_>>()
        };
        assert_eq!(
            to_bits(reference::points(&m_nat, 0, pts_nat)),
            to_bits(reference::points(&m_cub, 0, pts_cub))
        );
        for factor in [RefFactor::Jacobian, RefFactor::DetJ, RefFactor::Pinv] {
            assert_eq!(
                to_bits(reference::factor(&m_nat, 0, pts_nat, factor)),
                to_bits(reference::factor(&m_cub, 0, pts_cub, factor)),
                "{} {factor:?}",
                std::any::type_name::<F>()
            );
        }

        let fr_nat = FacetQuadRule::for_grid(&m_nat, 2).unwrap();
        let fr_cub = FacetQuadRule::for_grid(&m_cub, 2).unwrap();
        assert_eq!(
            to_bits(reference::facet_normals(
                &m_nat,
                0,
                fr_nat.get(Cell2::Triangle).unwrap()
            )),
            to_bits(reference::facet_normals(
                &m_cub,
                0,
                fr_cub.get(Cell2::Triangle).unwrap()
            ))
        );

        let host_surf = mixed_surface(1, 2);
        let s_nat: Mesh<F, D2, D3> = host_surf.build(&native).unwrap();
        let s_cub: Mesh<F, D2, D3> = host_surf.build(&cubecl).unwrap();
        let sr_nat = QuadRule::for_grid(&s_nat, 2).unwrap();
        let sr_cub = QuadRule::for_grid(&s_cub, 2).unwrap();
        for (b, blk) in s_nat.cell_blocks().iter().enumerate() {
            assert_eq!(
                to_bits(reference::factor(
                    &s_nat,
                    b,
                    sr_nat.get(blk.cell).unwrap(),
                    RefFactor::Normals
                )),
                to_bits(reference::factor(
                    &s_cub,
                    b,
                    sr_cub.get(blk.cell).unwrap(),
                    RefFactor::Normals
                )),
                "{} surface block {b}",
                std::any::type_name::<F>()
            );
        }
    }

    check::<f32>();
    check::<f64>();
}
