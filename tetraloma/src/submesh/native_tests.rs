//! Collective rejection of submeshes until the native kernels are available.

use std::process::{Command, Stdio};
use std::thread;
use std::time::{Duration, Instant};

use tetraloma_device::{ServerError, testing::foreign_client};
use tetraloma_testing::{ThreadComm, cubecl_cpu_client, run_thread_ranks};

use super::topology::gather_pairs;
use crate::prelude::*;

// A stuck ThreadComm rank would keep the process-wide rank budget, blocking
// unrelated tests even if the waiting test thread timed out. Isolate the pool.
fn two_ranks(case: &str, check: impl Fn(ThreadComm) + Sync) {
    const CHILD: &str = "TETRALOMA_SUBMESH_TEST_CHILD";
    let name = format!("submesh::native_tests::{case}");
    if std::env::var(CHILD).as_deref() == Ok(name.as_str()) {
        run_thread_ranks(2, check);
        println!("completed {name}");
        return;
    }
    let mut child = Command::new(std::env::current_exe().unwrap())
        .args(["--exact", &name, "--nocapture"])
        .env(CHILD, &name)
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    let stdout = child.stdout.take().unwrap();
    let reader = thread::spawn(move || std::io::read_to_string(stdout).unwrap());
    let start = Instant::now();
    loop {
        if let Some(status) = child.try_wait().unwrap() {
            // An unmatched --exact filter exits successfully without running the check.
            let output = reader.join().unwrap();
            assert!(
                status.success() && output.contains(&format!("completed {name}")),
                "{name} did not complete ({status}): {output}"
            );
            return;
        }
        if start.elapsed() >= Duration::from_secs(30) {
            let _ = child.kill();
            child.wait().unwrap();
            panic!("{name} timed out: {}", reader.join().unwrap());
        }
        thread::sleep(Duration::from_millis(20));
    }
}

fn check_native<F: Real>(comm: ThreadComm, empty: bool) {
    let client = Client::cpu().unwrap();
    let n = usize::from(!empty && comm.rank() == 0);
    // Keep a tetrahedron block even when the global cell count is zero.
    let element = CoordinateElement {
        cell: Cell3::Tetrahedron,
        degree: 1,
        family: NodeFamily::Equispaced,
    };
    let coords = tetraloma_refcell::vertices(CellType::Tetrahedron).concat();
    let mut mesh: VolumeMesh<F, _> = MeshBuilder::new(&client)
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
        indices: DeviceBuffer::from_host(&client, &[0][..n]).unwrap(),
        values: DeviceBuffer::from_host(&client, &[1][..n]).unwrap(),
    };
    let check = |op, error| {
        assert!(
            matches!(error, Some(GridError::UnsupportedBackend(_))),
            "{op}: {error:?}"
        );
        assert_eq!(comm.sum(1 + comm.rank() as u64), 3, "after {op}");
    };
    check("boundary", mesh.boundary().err());
    check("facet", mesh.facet_submesh(&tags(2)).err());
    check("edge", mesh.edge_submesh(&tags(1)).err());
    check("cell", mesh.cell_submesh(&tags(3)).err());
}

#[test]
fn uneven_ownership() {
    two_ranks("uneven_ownership", |comm| check_native::<f32>(comm, false));
}

#[test]
fn all_empty() {
    two_ranks("all_empty", |comm| check_native::<f64>(comm, true));
}

#[test]
fn tag_errors_precede_backend_and_topology_checks() {
    two_ranks("tag_errors_precede_backend_and_topology_checks", |comm| {
        for client in [Client::cpu().unwrap(), cubecl_cpu_client()] {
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

#[test]
fn unsupported_backend_is_agreed_with_cubecl_peer() {
    two_ranks("unsupported_backend_is_agreed_with_cubecl_peer", |comm| {
        let client = if comm.rank() == 0 {
            Client::cpu().unwrap()
        } else {
            cubecl_cpu_client()
        };
        let mesh: VolumeMesh<f32, _> = MeshBuilder::new(&client).build_on(comm.clone()).unwrap();
        let error = mesh.boundary().err();
        if comm.rank() == 0 {
            assert!(
                matches!(error, Some(GridError::UnsupportedBackend(_))),
                "{error:?}"
            );
        } else {
            assert!(
                matches!(error, Some(GridError::RemoteFailure { rank: 0 })),
                "{error:?}"
            );
        }
        assert_eq!(comm.sum(1u32), 2);
    });
}

#[test]
fn gather_pairs_checks_map_before_empty_return_or_dispatch() {
    let native = Client::cpu().unwrap();
    let cube = cubecl_cpu_client();
    let foreign = foreign_client();
    let ids = DeviceBuffer::from_host(&native, &[1, 2]).unwrap();
    for indices in [&[][..], &[0][..]] {
        let map = DeviceBuffer::from_host(&cube, indices).unwrap();
        assert!(matches!(
            gather_pairs(&ids, &map),
            Err(GridError::BackendMismatch)
        ));
    }
    let empty = DeviceBuffer::uninit(&native, 0).unwrap();
    assert!(matches!(
        gather_pairs(&ids, &empty),
        Err(GridError::UnsupportedBackend(_))
    ));
    let ids = DeviceBuffer::uninit(&cube, 0).unwrap();
    let map = DeviceBuffer::uninit(&foreign, 0).unwrap();
    assert!(matches!(
        gather_pairs(&ids, &map),
        Err(GridError::Server(ServerError::ForeignHandle { .. }))
    ));
}
