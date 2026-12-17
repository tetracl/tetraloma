//! Custom grids can supply a dofmap allocated independently of the mesh.
use std::cell::Cell;

use tetraloma::{
    Cell1, Comm, CommDyn, CoordinateElement, D1, GhostMode, Mesh, MeshBuilder, NodeFamily,
};
use tetraloma_device::testing::{foreign_client, record_backend_launches};
use tetraloma_device::{Client, DeviceBuffer, DeviceStrided, ServerError};
use tetraloma_geometry::{DeviceGrid, EVector, GeometryBlock};
use tetraloma_parallel::{IndexMap, Serial};
use tetraloma_testing::{cubecl_cpu_client, run_thread_ranks, test_client};
use tetraloma_topology::{CellBlock, ConnKey, Connectivity, EntityBlock, GridError, Result};

use super::FunctionSpace;

struct Grid<C: Comm> {
    mesh: Mesh<f32, D1, D1, C>,
    block: GeometryBlock<D1>,
    reads: Cell<usize>,
}

impl<C: Comm> Grid<C> {
    fn new(comm: C, client: &Client, source: &Client, empty: bool) -> Self {
        let element = CoordinateElement {
            cell: Cell1::Interval,
            degree: 1,
            family: NodeFamily::Equispaced,
        };
        let dofs: &[u32] = if empty { &[] } else { &[0, 1] };
        let mesh = MeshBuilder::new(client)
            .nodes(if empty { &[] } else { &[0.0, 1.0] }, None)
            .cell_block(element, dofs, None)
            .ghosts(GhostMode::None)
            .build_on(comm)
            .unwrap();
        assert_eq!(
            mesh.cell_blocks()[0].index_map.num_local(),
            usize::from(!empty)
        );
        let block = GeometryBlock {
            element,
            dofmap: DeviceStrided {
                data: DeviceBuffer::from_host(source, dofs).unwrap(),
                stride: 2,
            },
        };
        Self {
            mesh,
            block,
            reads: Cell::new(0),
        }
    }
}

impl<C: Comm> DeviceGrid for Grid<C> {
    type F = f32;
    type TD = D1;
    type GD = D1;

    fn client(&self) -> &Client {
        self.mesh.client()
    }
    fn comm(&self) -> &dyn CommDyn {
        self.mesh.comm()
    }
    fn cell_blocks(&self) -> &[CellBlock<D1>] {
        self.mesh.cell_blocks()
    }
    fn geometry_block(&self, b: usize) -> &GeometryBlock<D1> {
        assert_eq!(b, 0);
        self.reads.set(self.reads.get() + 1);
        &self.block
    }
    fn nodes(&self) -> &DeviceBuffer<f32> {
        self.mesh.nodes()
    }
    fn origin(&self) -> [f64; 1] {
        self.mesh.origin()
    }
    fn evector(&self, b: usize) -> Result<&EVector<f32>> {
        self.mesh.evector(b)
    }
    fn node_index_map(&self) -> &IndexMap {
        self.mesh.node_index_map()
    }
    fn vertex_index_map(&self) -> &IndexMap {
        self.mesh.vertex_index_map()
    }
    fn vertex_origin_ids(&self) -> &DeviceBuffer<u32> {
        self.mesh.vertex_origin_ids()
    }
    fn entity_blocks(&self, dim: usize) -> Result<&[EntityBlock]> {
        self.mesh.entity_blocks(dim)
    }
    fn connectivity(&self, key: ConnKey) -> Result<&Connectivity> {
        self.mesh.connectivity(key)
    }
    fn permutation_info(&self, b: usize) -> Option<&DeviceBuffer<u32>> {
        self.mesh.permutation_info(b)
    }
}

#[derive(Clone, Copy, Debug)]
enum Mismatch {
    NativeGrid,
    CubeclGrid,
    ForeignServer,
}

fn check_mismatch(case: Mismatch, empty: bool) {
    // Only rank 1 has a bad dofmap. Rank 0 always has work it could dispatch if
    // the first agreement missed the error.
    let outcomes = run_thread_ranks(2, |comm| {
        let rank = comm.rank();
        let selected = test_client();
        let cube = if selected.is_native_cpu() {
            cubecl_cpu_client()
        } else {
            selected
        };
        let native = Client::cpu_with_threads(1).unwrap();
        let (client, other) = match case {
            Mismatch::NativeGrid => (native, cube),
            Mismatch::CubeclGrid => (cube, native),
            Mismatch::ForeignServer => (cube, foreign_client()),
        };
        let source = if rank == 1 { &other } else { &client };
        let grid = Grid::new(comm, &client, source, rank == 1 && empty);
        record_backend_launches(|| FunctionSpace::geometry(&grid).err())
    });
    let [(peer, peer_launches), (local, local_launches)] = outcomes.as_slice() else {
        unreachable!()
    };
    match case {
        Mismatch::NativeGrid | Mismatch::CubeclGrid => {
            assert!(
                matches!(local, Some(GridError::BackendMismatch)),
                "{case:?}: {outcomes:?}"
            );
        }
        Mismatch::ForeignServer => {
            assert!(
                matches!(
                    local,
                    Some(GridError::Server(ServerError::ForeignHandle { .. }))
                ),
                "{outcomes:?}"
            );
        }
    }
    assert!(
        matches!(peer, Some(GridError::RemoteFailure { rank: 1 })),
        "{outcomes:?}"
    );
    for counts in [peer_launches, local_launches] {
        assert_eq!((counts.native, counts.cubecl), (0, 0));
    }
}

#[test]
fn empty_dofmap_mismatch_is_agreed_before_transposition() {
    for case in [
        Mismatch::NativeGrid,
        Mismatch::CubeclGrid,
        Mismatch::ForeignServer,
    ] {
        check_mismatch(case, true);
    }
}

#[test]
fn populated_dofmap_mismatch_is_agreed_before_transposition() {
    for case in [
        Mismatch::NativeGrid,
        Mismatch::CubeclGrid,
        Mismatch::ForeignServer,
    ] {
        check_mismatch(case, false);
    }
}

#[test]
fn distinct_native_clients_share_geometry_dofmaps() {
    let client = Client::cpu_with_threads(1).unwrap();
    let source = Client::cpu_with_threads(2).unwrap();
    let empty = Grid::new(Serial, &client, &source, true);
    let space = FunctionSpace::geometry(&empty).unwrap();
    assert_eq!(
        space.dofmap(0).dofs.data.allocation_id(),
        empty.block.dofmap.data.allocation_id()
    );
    // A custom grid need not return the same view on successive calls.
    assert_eq!(empty.reads.get(), 1);

    // A nonempty native block gets past validation to the unported transpose.
    let populated = Grid::new(Serial, &client, &source, false);
    let (error, counts) = record_backend_launches(|| FunctionSpace::geometry(&populated).err());
    assert!(
        matches!(error, Some(GridError::UnsupportedBackend("CubeCL"))),
        "{error:?}"
    );
    assert_eq!((counts.native, counts.cubecl), (0, 0));
}
