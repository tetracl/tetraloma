//! Collective agreement of the submeshes on the native CPU backend, on uneven and empty ranks and
//! with a GPU peer.

use std::time::Duration;

use tetraloma_device::{
    ServerError,
    testing::{foreign_client, record_backend_launches},
};
use tetraloma_testing::{ThreadComm, mismatched_clients, run_isolated_thread_ranks, selected_gpu};

use super::topology::gather_pairs;
use crate::prelude::*;

// A stuck ThreadComm rank would keep the process-wide rank budget, blocking
// unrelated tests even if the waiting test thread timed out. Isolate the pool.
fn two_ranks(case: &str, check: impl Fn(ThreadComm) + Sync) {
    let name = format!("submesh::native_tests::{case}");
    run_isolated_thread_ranks(&name, 2, Duration::from_secs(30), check);
}

/// All four submeshes of one tetrahedron on rank 0 (`empty`: of no cell anywhere), selected by
/// tags on `tag_client`.
fn check_submeshes<F: Real>(comm: &ThreadComm, client: &Client, tag_client: &Client, empty: bool) {
    let n = usize::from(!empty && comm.rank() == 0);
    // Keep a tetrahedron block even when the global cell count is zero.
    let element = CoordinateElement {
        cell: Cell3::Tetrahedron,
        degree: 1,
        family: NodeFamily::Equispaced,
    };
    let coords = tetraloma_refcell::vertices(CellType::Tetrahedron).concat();
    let mut mesh: VolumeMesh<F, _> = MeshBuilder::new(client)
        .nodes(&coords[..12 * n], None)
        .cell_block(element, &[0, 1, 2, 3][..4 * n], None)
        .destinations(vec![0; n])
        .build_on(comm.clone())
        .unwrap();
    mesh.create_entities(2).unwrap();
    mesh.create_connectivity(1, 3).unwrap();
    assert_eq!(mesh.cell_blocks()[0].index_map.num_owned(), n);
    assert_eq!(
        mesh.entity_blocks(2).unwrap()[0].index_map.num_local(),
        4 * n
    );
    assert_eq!(
        mesh.entity_blocks(1).unwrap()[0].index_map.num_local(),
        6 * n
    );
    let tags = |dim| MeshTags {
        dim,
        indices: DeviceBuffer::from_host(tag_client, &[0][..n]).unwrap(),
        values: DeviceBuffer::from_host(tag_client, &[1][..n]).unwrap(),
    };
    let ((boundary, facet, edge, cell), counts) = record_backend_launches(|| {
        (
            mesh.boundary().unwrap(),
            mesh.facet_submesh(&tags(2)).unwrap(),
            mesh.edge_submesh(&tags(1)).unwrap(),
            mesh.cell_submesh(&tags(3)).unwrap(),
        )
    });
    // The local cells of the child and its parents, then its cells over all ranks.
    let check = |op, parents: &EntityMap, want: usize, global: i64| {
        let parents = parents.child_to_parent().to_host().unwrap();
        let expected: Vec<u32> = (0..(want * n) as u32).collect();
        assert_eq!(parents, expected, "{op}");
        let total = if empty { 0 } else { want as i64 };
        assert_eq!(global, total, "{op}");
        assert_eq!(comm.sum(1 + comm.rank() as u64), 3, "after {op}");
    };
    fn size<F: Real, TD: TopoDim + EmbeddedIn<D3>>(m: &Mesh<F, TD, D3, ThreadComm>) -> i64 {
        let blocks = m.cell_blocks().iter();
        blocks.map(|b| b.index_map.size_global()).sum()
    }
    check("boundary", &boundary.1, 4, size(&boundary.0));
    check("facet", &facet.1, 1, size(&facet.0));
    check("edge", &edge.1, 1, size(&edge.0));
    check("cell", &cell.1, 1, size(&cell.0));
    if client.is_native_cpu() {
        assert_eq!(counts.cubecl, 0);
        assert!(counts.native > 0 || n == 0);
    } else {
        assert_eq!(counts.native, 0);
    }
}

#[test]
fn uneven_ownership() {
    two_ranks("uneven_ownership", |comm| {
        let client = Client::cpu().unwrap();
        check_submeshes::<f32>(&comm, &client, &client, false);
        // Every native client can read the tags of another one.
        let other = Client::cpu_with_threads(2).unwrap();
        check_submeshes::<f32>(&comm, &client, &other, false);
    });
}

#[test]
fn all_empty() {
    two_ranks("all_empty", |comm| {
        let client = Client::cpu().unwrap();
        check_submeshes::<f64>(&comm, &client, &client, true);
    });
}

#[test]
fn tag_errors_precede_backend_and_topology_checks() {
    two_ranks("tag_errors_precede_backend_and_topology_checks", |comm| {
        for client in [Client::cpu().ok(), selected_gpu()].into_iter().flatten() {
            let mesh: VolumeMesh<f32, _> =
                MeshBuilder::new(&client).build_on(comm.clone()).unwrap();
            // Only rank 0's values are invalid. Neither edges nor facets exist yet.
            let owner = if comm.rank() == 0 {
                foreign_client()
            } else {
                client.clone()
            };
            let tags = |dim| MeshTags {
                dim,
                indices: DeviceBuffer::uninit(&client, 0).unwrap(),
                values: DeviceBuffer::uninit(&owner, 0).unwrap(),
            };
            for error in [
                mesh.facet_submesh(&tags(2)).err(),
                mesh.edge_submesh(&tags(1)).err(),
                mesh.cell_submesh(&tags(3)).err(),
            ] {
                match (comm.rank(), client.is_native_cpu()) {
                    (0, true) => assert!(matches!(error, Some(GridError::BackendMismatch))),
                    (0, false) => assert!(matches!(
                        error,
                        Some(GridError::Server(ServerError::ForeignHandle { .. }))
                    )),
                    _ => assert!(matches!(error, Some(GridError::RemoteFailure { rank: 0 }))),
                }
            }
            assert_eq!(comm.sum(1u32), 2);
        }
    });
}

tetraloma_testing::gpu_tests! {
/// Halo exchanges are staged on the host, so the ranks of a mesh may use different backends.
#[test]
fn native_rank_works_with_a_gpu_peer() {
    two_ranks("native_rank_works_with_a_gpu_peer", |comm| {
        let client = if comm.rank() == 0 {
            Client::cpu().unwrap()
        } else {
            tetraloma_testing::cubecl_reference_client()
        };
        for empty in [false, true] {
            check_submeshes::<f32>(&comm, &client, &client, empty);
        }
    });
}
}

#[test]
fn gather_pairs_checks_map_before_empty_return_or_dispatch() {
    for (client, other, servers) in mismatched_clients() {
        // An empty map, a map with an entry, and no ids at all.
        for (ids, indices) in [(&[1, 2][..], &[][..]), (&[1, 2], &[0]), (&[], &[])] {
            let ids = DeviceBuffer::from_host(&client, ids).unwrap();
            let map = DeviceBuffer::from_host(&other, indices).unwrap();
            let error = gather_pairs(&ids, &map).err();
            if servers {
                assert!(matches!(
                    error,
                    Some(GridError::Server(ServerError::ForeignHandle { .. }))
                ));
            } else {
                assert!(matches!(error, Some(GridError::BackendMismatch)));
            }
        }
    }
    let native = Client::cpu().unwrap();
    let ids = DeviceBuffer::from_host(&native, &[1, 2]).unwrap();
    let empty = DeviceBuffer::uninit(&native, 0).unwrap();
    assert_eq!(gather_pairs(&ids, &empty).unwrap().len(), 0);
    let map = DeviceBuffer::from_host(&native, &[0, 0]).unwrap();
    let pairs = gather_pairs(&ids, &map).unwrap();
    assert_eq!(pairs.to_host().unwrap(), [1, 2, 1, 2]);
}
