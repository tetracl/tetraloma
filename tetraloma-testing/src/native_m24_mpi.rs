//! Collective native CPU checks shared by ThreadComm and the MPI test executable.

use std::panic::{AssertUnwindSafe, catch_unwind};
use tetraloma::prelude::*;
use tetraloma::{CellBlock, EVector, EntityBlock, GeometryBlock};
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

/// `orient` and the three geometry hooks behind it, with one triangle on rank 0 or no cells
/// anywhere. All ranks use native CPU, except that rank 0 may use CubeCL: the exchanges are staged
/// on the host, so the ranks need not agree on a backend. A grid that mixes backends on rank 0
/// alone fails there with `BackendMismatch`, and with `RemoteFailure` everywhere else.
pub fn check_orientation<F: Real>(comm: &impl Comm, client: &Client, empty: bool) {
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
    let n = usize::from(populated);
    assert_eq!(mesh.cell_blocks()[0].index_map.num_local(), n);
    let launched = |counts: tetraloma_device::testing::BackendLaunchCounts| {
        if client.is_native_cpu() {
            assert_eq!(counts.cubecl, 0);
            assert!(counts.native > 0 || !populated);
        } else {
            assert_eq!(counts.native, 0);
        }
    };

    // The normal is +z, which points away from the point below and towards the one above.
    let below = OrientationRule::AwayFrom([0., 0., -1.]);
    let above = OrientationRule::AwayFrom([0., 0., 1.]);
    for (rule, flag) in [(above, 1), (below, 0)] {
        let (result, counts) = record_backend_launches(|| mesh.orient(rule));
        result.unwrap();
        launched(counts);
        let flags = mesh.cell_blocks()[0].flags.to_host().unwrap();
        assert_eq!(flags, vec![flag; n]);
    }

    // The geometry hooks are callable independently on a prepared grid.
    let (_, counts) = record_backend_launches(|| {
        let table = orientation_neighbours(&mesh).unwrap();
        assert_eq!(table[0].data.to_host().unwrap(), vec![u32::MAX; 3 * n]);
        assert_eq!(orientation_components(&mesh).unwrap().rounds, 1);
        let flags = orientation_flags(&mesh, above).unwrap();
        assert_eq!(flags[0].to_host().unwrap(), vec![1; n]);
    });
    launched(counts);

    let grid = FaultyGrid {
        mesh: &mesh,
        words: (comm.rank() == 0).then(|| {
            let other = if client.is_native_cpu() {
                tetraloma_device::testing::foreign_client()
            } else {
                Client::cpu().unwrap()
            };
            DeviceBuffer::from_host(&other, &vec![0; n]).unwrap()
        }),
        evector_fails: false,
    };
    let rejected = |operation: &str, error: Option<GridError>| {
        let expected = if comm.rank() == 0 {
            matches!(error, Some(GridError::BackendMismatch))
        } else {
            matches!(error, Some(GridError::RemoteFailure { rank: 0 }))
        };
        assert!(
            expected,
            "{operation} on rank {} returned error {error:?}",
            comm.rank()
        );
    };
    let (_, counts) = record_backend_launches(|| {
        rejected(
            "orientation_neighbours",
            orientation_neighbours(&grid).err(),
        );
        rejected(
            "orientation_components",
            orientation_components(&grid).err(),
        );
        rejected("orientation_flags", orientation_flags(&grid, below).err());
    });
    assert_eq!((counts.native, counts.cubecl), (0, 0));

    // Only a rank with owned cells reads the element vectors, late in the direction step.
    if !empty {
        let grid = FaultyGrid {
            mesh: &mesh,
            words: None,
            evector_fails: populated,
        };
        rejected("orientation_flags", orientation_flags(&grid, below).err());
    }
    assert_eq!(comm.sum(1_u64), comm.size() as u64);
}

/// A surface mesh whose permutation words come from elsewhere where `words` is given, and whose
/// element vectors cannot be used where `evector_fails`.
struct FaultyGrid<'a, F: Real, C: Comm> {
    mesh: &'a Mesh<F, D2, D3, C>,
    words: Option<DeviceBuffer<u32>>,
    evector_fails: bool,
}

impl<F: Real, C: Comm> DeviceGrid for FaultyGrid<'_, F, C> {
    type F = F;
    type TD = D2;
    type GD = D3;

    fn client(&self) -> &Client {
        DeviceGrid::client(self.mesh)
    }
    fn comm(&self) -> &dyn CommDyn {
        DeviceGrid::comm(self.mesh)
    }
    fn cell_blocks(&self) -> &[CellBlock<D2>] {
        DeviceGrid::cell_blocks(self.mesh)
    }
    fn geometry_block(&self, b: usize) -> &GeometryBlock<D2> {
        DeviceGrid::geometry_block(self.mesh, b)
    }
    fn nodes(&self) -> &DeviceBuffer<F> {
        DeviceGrid::nodes(self.mesh)
    }
    fn origin(&self) -> [f64; 3] {
        DeviceGrid::origin(self.mesh)
    }
    fn evector(&self, b: usize) -> Result<&EVector<F>, GridError> {
        if self.evector_fails {
            return Err(GridError::BackendMismatch);
        }
        DeviceGrid::evector(self.mesh, b)
    }
    fn node_index_map(&self) -> &IndexMap {
        DeviceGrid::node_index_map(self.mesh)
    }
    fn vertex_index_map(&self) -> &IndexMap {
        DeviceGrid::vertex_index_map(self.mesh)
    }
    fn vertex_origin_ids(&self) -> &DeviceBuffer<u32> {
        DeviceGrid::vertex_origin_ids(self.mesh)
    }
    fn entity_blocks(&self, dim: usize) -> Result<&[EntityBlock], GridError> {
        DeviceGrid::entity_blocks(self.mesh, dim)
    }
    fn connectivity(&self, key: ConnKey) -> Result<&Connectivity, GridError> {
        DeviceGrid::connectivity(self.mesh, key)
    }
    fn permutation_info(&self, b: usize) -> Option<&DeviceBuffer<u32>> {
        self.words
            .as_ref()
            .or_else(|| DeviceGrid::permutation_info(self.mesh, b))
    }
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
