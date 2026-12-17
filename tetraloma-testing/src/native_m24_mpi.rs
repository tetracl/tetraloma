//! Collective native CPU checks shared by ThreadComm and the MPI test executable.

use std::panic::{AssertUnwindSafe, catch_unwind};
use tetraloma::prelude::*;
use tetraloma_device::{native_exec, testing::record_backend_launches};
use tetraloma_graph::testing::{coarsen_level, path_fixture, to_host_graph};

use crate::{scatter_checks, square_box};

// Single caps active numerical work, even if the default pool is first
// constructed inside f. Rayon may still create the full set of threads.
#[cfg(any(feature = "mpi", test))]
fn with_thread_limit<R>(single: bool, f: impl FnOnce() -> R) -> R {
    if single {
        tetraloma_device::testing::with_native_thread_cap(1, f)
    } else {
        f()
    }
}

/// Run a program on the thread that initialised MPI. Supply the MPI abort
/// function from the binary so this crate needs no direct MPI dependency.
/// The hook is process-wide. Use this once, while the universe is alive.
/// A panic on the rank thread aborts immediately. A worker panic can be
/// caught by the caller. The Single fallback limits concurrent work to one
/// worker, leaving the size of the shared pool unchanged.
#[cfg(feature = "mpi")]
pub fn on_rank_thread<R>(single: bool, abort: fn() -> !, f: impl FnOnce() -> R) -> R {
    use std::{panic, sync::Arc, thread};

    let rank = thread::current().id();
    let previous: Arc<dyn Fn(&panic::PanicHookInfo<'_>) + Send + Sync> = panic::take_hook().into();
    let report = Arc::clone(&previous);
    panic::set_hook(Box::new(move |info| {
        report(info);
        // Rayon transports the payload to the caller. Even constructing
        // the world communicator here would be illegal on a worker.
        if thread::current().id() == rank {
            abort();
        }
    }));

    // Rayon's resume_unwind does not invoke the hook a second time. Let
    // inner handlers recover, but abort before MPI finalises on escape.
    let result = catch_unwind(AssertUnwindSafe(|| with_thread_limit(single, f)));
    panic::set_hook(Box::new(move |info| previous(info)));
    match result {
        Ok(value) => value,
        Err(_) => {
            eprintln!("escaping panic: aborting MPI on the rank thread");
            abort()
        }
    }
}

/// Check ownership and device tag selection on a partitioned triangular grid.
/// The builder needs an owned communicator, so this accepts a cloneable Comm.
pub fn check_mesh(comm: &impl Comm, client: &Client) -> Vec<u32> {
    let n = 4;
    let chunk = square_box(Cell2::Triangle, n, 1).chunk(comm.rank(), comm.size());
    let mut mesh = chunk
        .builder::<f32, D2, D2>(client)
        .unwrap()
        .partitioner(Block)
        .ghosts(GhostMode::SharedFacet)
        .build_on(comm.clone())
        .unwrap();
    mesh.create_entities(1).unwrap();
    let edges = &mesh.topology().entity_blocks(1).unwrap()[0].index_map;
    let total = (3 * n * n + 2 * n) as i64;
    assert_eq!(edges.size_global(), total);
    assert_eq!(comm.sum(edges.num_owned() as i64), total);
    if comm.size() > 1 {
        assert!(comm.sum(edges.num_ghosts() as i64) > 0);
    }
    // Check each ghost's global number against the number supplied by its owner.
    let mut ids = vec![u32::MAX; edges.num_local()];
    for (i, id) in ids[..edges.num_owned()].iter_mut().enumerate() {
        *id = edges.owned_range().0 as u32 + i as u32;
    }
    let mut ids = DeviceBuffer::from_host(client, &ids).unwrap();
    edges
        .scatterer(client, 1)
        .unwrap()
        .forward(&mut ids)
        .unwrap();
    let actual = ids.to_host().unwrap();
    let expected: Vec<_> = edges.ghosts().iter().map(|&v| v as u32).collect();
    assert_eq!(actual[edges.num_owned()..], expected);

    let tags = mesh.tags();
    let physical = tags.physical(2).unwrap();
    let expected: Vec<_> = physical
        .indices
        .to_host()
        .unwrap()
        .into_iter()
        .zip(physical.values.to_host().unwrap())
        .filter_map(|(i, v)| (v == 7).then_some(i))
        .collect();
    for selected in [
        tags.group(2, 7).unwrap(),
        tags.named(Codim::Vol, "cells-7").unwrap(),
    ] {
        assert_eq!(selected.indices.to_host().unwrap(), expected);
        assert_eq!(selected.values.to_host().unwrap(), vec![7; expected.len()]);
    }
    let owned = mesh.topology().cell_blocks()[0].index_map.num_owned();
    let count = expected.iter().filter(|&&i| (i as usize) < owned).count();
    assert_eq!(comm.sum(count as u64), (2 * n * n).div_ceil(4) as u64);
    expected
}

/// A unit-weight path has an odd local cut at either end. Only the global
/// directed sum can be halved. Coarsening is single-device on each rank.
pub fn check_graph(comm: &dyn CommDyn, client: &Client) {
    let (graph, parts) = path_fixture(client, comm).unwrap();
    let q = graph.quality(&parts, 2).unwrap();
    assert_eq!(q.edge_cut, (comm.size() - 1) as u64);
    assert_eq!(
        q.part_weights,
        [comm.size().div_ceil(2) as u64, (comm.size() / 2) as u64]
    );
    let graph = tetraloma_graph::testing::disjoint_pairs(client).unwrap();
    let coarse = coarsen_level(&graph, 2, u32::MAX, 0).unwrap();
    let host = to_host_graph(&coarse.graph).unwrap();
    assert_eq!(host.graph.num_vertices(), 512);
    assert!(host.graph.adjncy.is_empty());
    assert_eq!(host.graph.vwgt.unwrap(), vec![2; 512]);
}

/// One triangle on rank 0 or no cells anywhere. All ranks use native CPU,
/// except that rank 0 may use CubeCL to exercise peer error agreement.
pub fn check_orientation_rejection<F: Real>(comm: &impl Comm, client: &Client, empty: bool) {
    use tetraloma_geometry::{orientation_components, orientation_flags, orientation_neighbours};

    let tri = CoordinateElement::<D2> {
        cell: Cell2::Triangle,
        degree: 1,
        family: NodeFamily::Equispaced,
    };
    let populated = !empty && comm.rank() == 0;
    let builder = MeshBuilder::<F, D2, D3>::new(client);
    let mut mesh = if populated {
        builder
            .nodes(&[0., 0., 0., 1., 0., 0., 0., 1., 0.], None)
            .cell_block(tri, &[0, 1, 2], None)
    } else {
        builder.cell_block(tri, &[], None)
    }
    .build_on(comm.clone())
    .unwrap();
    let block = &mesh.cell_blocks()[0];
    assert_eq!(block.index_map.num_local(), usize::from(populated));
    let flags = block.flags.allocation_id();
    let original = vec![1; block.index_map.num_local()];
    block.flags.share().write_host(&original).unwrap();

    let rejected = |operation: &str, error: Option<GridError>| {
        let expected = if client.is_native_cpu() {
            matches!(error, Some(GridError::UnsupportedBackend("CubeCL")))
        } else {
            matches!(error, Some(GridError::RemoteFailure { rank: 1 }))
        };
        assert!(
            expected,
            "{operation} on rank {} returned error {error:?}",
            comm.rank()
        );
    };
    let rule = OrientationRule::AwayFrom([0., 0., -1.]);
    let (result, launches) = record_backend_launches(|| mesh.orient(rule));
    rejected("orient", result.err());
    assert_eq!((launches.native, launches.cubecl), (0, 0));
    assert!(matches!(
        mesh.entity_blocks(1),
        Err(GridError::EntitiesNotCreated(1))
    ));
    assert_eq!(mesh.cell_blocks()[0].flags.allocation_id(), flags);
    assert_eq!(mesh.cell_blocks()[0].flags.to_host().unwrap(), original);

    // The geometry hooks are callable independently on a prepared grid.
    mesh.create_entities(1).unwrap();
    mesh.create_connectivity(1, 2).unwrap();
    let (_, launches) = record_backend_launches(|| {
        rejected(
            "orientation_neighbours",
            orientation_neighbours(&mesh).err(),
        );
        rejected(
            "orientation_components",
            orientation_components(&mesh).err(),
        );
        rejected("orientation_flags", orientation_flags(&mesh, rule).err());
    });
    assert_eq!((launches.native, launches.cubecl), (0, 0));
    assert_eq!(comm.sum(1_u64), comm.size() as u64);
}

/// Run on every rank. A caught worker panic must return to this thread and
/// leave the communicator usable for the following collective checks.
pub fn check_all(comm: &impl Comm) {
    let client = Client::cpu().unwrap();
    let rank_thread = std::thread::current().id();
    let panic = catch_unwind(AssertUnwindSafe(|| {
        let mut input = [0u32; 16];
        input[0] = 1;
        native_exec::par_chunks(&client, &input, 1, |chunk| {
            if chunk[0] == 0 {
                return;
            }
            std::panic::panic_any(std::thread::current().id());
        });
    }))
    .unwrap_err();
    let worker = panic.downcast::<std::thread::ThreadId>().unwrap();
    assert_ne!(*worker, rank_thread);
    assert_eq!(std::thread::current().id(), rank_thread);

    let (_, counts) = record_backend_launches(|| {
        let layout = scatter_checks::Layout::new(comm, 17, 48);
        scatter_checks::check::<f32>(comm, &client, &layout, 3);
        scatter_checks::check::<f64>(comm, &client, &layout, 3);
        check_mesh(comm, &client);
        check_graph(comm, &client);
    });
    assert!(counts.native > 0);
    assert_eq!(counts.cubecl, 0);
}

/// Check the effective limit seen by the native planner when MPI supplies Single.
pub fn check_single_worker() {
    let client = Client::cpu().unwrap();
    let properties = tetraloma_device::testing::device_properties(&client);
    assert_eq!(properties.hardware.num_cpu_cores, Some(1));
}

/// Trigger the escaping-panic path of the separate MPI failure test.
pub fn panic_on_worker() {
    let rank = std::thread::current().id();
    native_exec::par_chunks(&Client::cpu().unwrap(), &[0], 1, |_| {
        assert_ne!(std::thread::current().id(), rank);
        panic!("intentional uncaught native worker panic");
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn single_limits_even_an_explicit_pool_for_the_rank_scope_only() {
        let client = Client::cpu_with_threads(2).unwrap();
        let workers = || {
            tetraloma_device::testing::device_properties(&client)
                .hardware
                .num_cpu_cores
        };
        with_thread_limit(true, || assert_eq!(workers(), Some(1)));
        with_thread_limit(false, || assert_eq!(workers(), Some(2)));
    }
}
