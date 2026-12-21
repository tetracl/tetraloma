//! Custom grids can supply vertex, connectivity, permutation and flag buffers independently of
//! the mesh's client.
use std::cell::Cell;

use tetraloma::{
    Cell2, Cell3, Comm, CommDyn, CoordinateElement, D2, D3, GhostMode, Mesh, MeshBuilder,
    NodeFamily, QuadRule,
};
use tetraloma_device::testing::{foreign_client, record_backend_launches};
use tetraloma_device::{Client, DeviceBuffer, DeviceStrided, ServerError};
use tetraloma_element::{Family, Variant};
use tetraloma_geometry::{CellPoints, DeviceGrid, EVector, GeometryBlock};
use tetraloma_parallel::{IndexMap, Serial};
use tetraloma_testing::{cubecl_cpu_client, run_thread_ranks, test_client};
use tetraloma_topology::{CellBlock, ConnKey, Connectivity, EntityBlock, GridError, Result};

use super::FunctionSpace;
use crate::{Continuity, ElementFamily, FunctionFields, GridFunction, Op};

#[derive(Clone, Copy, Debug)]
enum Mismatch {
    NativeGrid,
    CubeclGrid,
    ForeignServer,
}

#[derive(Clone, Copy, Debug)]
enum Input {
    Vertices,
    Downward,
    Permutation,
    Flags,
}

#[derive(Clone, Copy, Debug)]
enum ShapeFault {
    ShortVertices,
    ShortDownward,
    MissingPermutation,
    ShortPermutation,
}

fn p2_lagrange() -> ElementFamily {
    ElementFamily {
        family: Family::Lagrange,
        degree: 2,
        variant: Variant::Nodal(NodeFamily::Equispaced),
        map: None,
    }
}

fn p1_lagrange() -> ElementFamily {
    ElementFamily {
        family: Family::Lagrange,
        degree: 1,
        variant: Variant::Nodal(NodeFamily::Equispaced),
        map: None,
    }
}

struct ContinuousGrid<C: Comm> {
    mesh: Mesh<f32, D2, D2, C>,
    cell_blocks: Vec<CellBlock<D2>>,
    downward: Option<Connectivity>,
    perm: Option<DeviceBuffer<u32>>,
    override_perm: bool,
    perm_reads: Cell<usize>,
}

impl<C: Comm> ContinuousGrid<C> {
    fn new_mesh(comm: C, client: &Client, empty: bool) -> Mesh<f32, D2, D2, C> {
        let element = CoordinateElement {
            cell: Cell2::Triangle,
            degree: 1,
            family: NodeFamily::Equispaced,
        };
        let nodes: &[f64] = if empty {
            &[]
        } else {
            &[0.0, 0.0, 1.0, 0.0, 0.0, 1.0]
        };
        let dofs: &[u32] = if empty { &[] } else { &[0, 1, 2] };
        let mut mesh = MeshBuilder::new(client)
            .nodes(nodes, None)
            .cell_block(element, dofs, None)
            .ghosts(GhostMode::None)
            .build_on(comm)
            .unwrap();
        mesh.create_entities(1).unwrap();
        assert_eq!(
            mesh.cell_blocks()[0].index_map.num_local(),
            usize::from(!empty)
        );
        mesh
    }

    fn with_swapped(
        comm: C,
        client: &Client,
        source: &Client,
        empty: bool,
        which: Option<Input>,
    ) -> Self {
        let mesh = Self::new_mesh(comm, client, empty);
        let cb = &mesh.cell_blocks()[0];
        let verts_data = if matches!(which, Some(Input::Vertices)) {
            DeviceBuffer::from_host(source, &cb.vertices.data.to_host().unwrap()).unwrap()
        } else {
            cb.vertices.data.share()
        };
        let flags = if matches!(which, Some(Input::Flags)) {
            DeviceBuffer::from_host(source, &cb.flags.to_host().unwrap()).unwrap()
        } else {
            cb.flags.share()
        };
        let cell_blocks = vec![CellBlock::new(
            cb.cell,
            cb.index_map.clone(),
            DeviceStrided {
                data: verts_data,
                stride: cb.vertices.stride,
            },
            cb.origin_ids.share(),
            flags,
        )];
        let downward = if matches!(which, Some(Input::Downward)) {
            let Connectivity::Downward(rows) =
                mesh.connectivity(ConnKey { from: 2, to: 1 }).unwrap()
            else {
                unreachable!()
            };
            let swapped = rows
                .iter()
                .map(|r| DeviceStrided {
                    data: DeviceBuffer::from_host(source, &r.data.to_host().unwrap()).unwrap(),
                    stride: r.stride,
                })
                .collect();
            Some(Connectivity::Downward(swapped))
        } else {
            None
        };
        let (override_perm, perm) = if matches!(which, Some(Input::Permutation)) {
            let host = mesh.permutation_info(0).unwrap().to_host().unwrap();
            (true, Some(DeviceBuffer::from_host(source, &host).unwrap()))
        } else {
            (false, None)
        };
        Self {
            mesh,
            cell_blocks,
            downward,
            perm,
            override_perm,
            perm_reads: Cell::new(0),
        }
    }

    fn with_all_on(comm: C, client: &Client, source: &Client, empty: bool) -> Self {
        let mesh = Self::new_mesh(comm, client, empty);
        let cb = &mesh.cell_blocks()[0];
        let cell_blocks = vec![CellBlock::new(
            cb.cell,
            cb.index_map.clone(),
            DeviceStrided {
                data: DeviceBuffer::from_host(source, &cb.vertices.data.to_host().unwrap())
                    .unwrap(),
                stride: cb.vertices.stride,
            },
            cb.origin_ids.share(),
            DeviceBuffer::from_host(source, &cb.flags.to_host().unwrap()).unwrap(),
        )];
        let Connectivity::Downward(rows) = mesh.connectivity(ConnKey { from: 2, to: 1 }).unwrap()
        else {
            unreachable!()
        };
        let downward = Some(Connectivity::Downward(
            rows.iter()
                .map(|r| DeviceStrided {
                    data: DeviceBuffer::from_host(source, &r.data.to_host().unwrap()).unwrap(),
                    stride: r.stride,
                })
                .collect(),
        ));
        let perm = Some(
            DeviceBuffer::from_host(
                source,
                &mesh.permutation_info(0).unwrap().to_host().unwrap(),
            )
            .unwrap(),
        );
        Self {
            mesh,
            cell_blocks,
            downward,
            perm,
            override_perm: true,
            perm_reads: Cell::new(0),
        }
    }

    fn with_shape_fault(
        comm: C,
        client: &Client,
        fault_client: &Client,
        fault: ShapeFault,
    ) -> Self {
        let mesh = Self::new_mesh(comm, client, false);
        let cb = &mesh.cell_blocks()[0];
        let verts = if matches!(fault, ShapeFault::ShortVertices) {
            DeviceStrided {
                data: DeviceBuffer::from_host(fault_client, &[0u32]).unwrap(),
                stride: cb.vertices.stride,
            }
        } else {
            DeviceStrided {
                data: cb.vertices.data.share(),
                stride: cb.vertices.stride,
            }
        };
        let cell_blocks = vec![CellBlock::new(
            cb.cell,
            cb.index_map.clone(),
            verts,
            cb.origin_ids.share(),
            cb.flags.share(),
        )];
        let downward = if matches!(fault, ShapeFault::ShortDownward) {
            Some(Connectivity::Downward(vec![DeviceStrided {
                data: DeviceBuffer::from_host(fault_client, &[0u32]).unwrap(),
                stride: 3,
            }]))
        } else {
            None
        };
        let (override_perm, perm) = match fault {
            ShapeFault::MissingPermutation => (true, None),
            ShapeFault::ShortPermutation => (
                true,
                Some(DeviceBuffer::<u32>::uninit(fault_client, 0).unwrap()),
            ),
            _ => (false, None),
        };
        Self {
            mesh,
            cell_blocks,
            downward,
            perm,
            override_perm,
            perm_reads: Cell::new(0),
        }
    }
}

impl<C: Comm> DeviceGrid for ContinuousGrid<C> {
    type F = f32;
    type TD = D2;
    type GD = D2;

    fn client(&self) -> &Client {
        self.mesh.client()
    }
    fn comm(&self) -> &dyn CommDyn {
        self.mesh.comm()
    }
    fn cell_blocks(&self) -> &[CellBlock<D2>] {
        &self.cell_blocks
    }
    fn geometry_block(&self, b: usize) -> &GeometryBlock<D2> {
        self.mesh.geometry_block(b)
    }
    fn nodes(&self) -> &DeviceBuffer<f32> {
        self.mesh.nodes()
    }
    fn origin(&self) -> [f64; 2] {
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
        if key == (ConnKey { from: 2, to: 1 })
            && let Some(down) = &self.downward
        {
            return Ok(down);
        }
        self.mesh.connectivity(key)
    }
    fn permutation_info(&self, b: usize) -> Option<&DeviceBuffer<u32>> {
        assert_eq!(b, 0);
        self.perm_reads.set(self.perm_reads.get() + 1);
        if self.override_perm {
            self.perm.as_ref()
        } else {
            self.mesh.permutation_info(b)
        }
    }
}

fn client_pair(case: Mismatch) -> (Client, Client) {
    let selected = test_client();
    let cube = if selected.is_native_cpu() {
        cubecl_cpu_client()
    } else {
        selected
    };
    let native = Client::cpu_with_threads(1).unwrap();
    match case {
        Mismatch::NativeGrid => (native, cube),
        Mismatch::CubeclGrid => (cube, native),
        Mismatch::ForeignServer => (cube, foreign_client()),
    }
}

fn assert_mismatch_error(case: Mismatch, err: &Option<GridError>, ctx: &str) {
    match case {
        Mismatch::NativeGrid | Mismatch::CubeclGrid => {
            assert!(
                matches!(err, Some(GridError::BackendMismatch)),
                "{ctx} ({case:?}): {err:?}"
            );
        }
        Mismatch::ForeignServer => {
            assert!(
                matches!(
                    err,
                    Some(GridError::Server(ServerError::ForeignHandle { .. }))
                ),
                "{ctx} ({case:?}): {err:?}"
            );
        }
    }
}

fn check_continuous_mismatch(input: Input, case: Mismatch, empty: bool) {
    let outcomes = run_thread_ranks(2, |comm| {
        let rank = comm.rank();
        let (client, other) = client_pair(case);
        let which = (rank == 1).then_some(input);
        let source = if rank == 1 { &other } else { &client };
        let grid = ContinuousGrid::with_swapped(comm, &client, source, rank == 1 && empty, which);
        record_backend_launches(|| {
            FunctionSpace::new(&grid, p2_lagrange(), Continuity::Continuous, &[]).err()
        })
    });
    let [(peer, peer_launches), (local, local_launches)] = outcomes.as_slice() else {
        unreachable!()
    };
    assert_mismatch_error(case, local, &format!("{input:?} empty={empty}"));
    assert!(
        matches!(peer, Some(GridError::RemoteFailure { rank: 1 })),
        "{input:?} {case:?} empty={empty}: {outcomes:?}"
    );
    for counts in [peer_launches, local_launches] {
        assert_eq!((counts.native, counts.cubecl), (0, 0));
    }
}

#[test]
fn continuous_space_empty_input_mismatches_are_agreed_before_dispatch() {
    for input in [Input::Vertices, Input::Downward, Input::Permutation] {
        for case in [
            Mismatch::NativeGrid,
            Mismatch::CubeclGrid,
            Mismatch::ForeignServer,
        ] {
            check_continuous_mismatch(input, case, true);
        }
    }
}

#[test]
fn continuous_space_populated_input_mismatches_are_agreed_before_dispatch() {
    for input in [Input::Vertices, Input::Downward, Input::Permutation] {
        for case in [
            Mismatch::NativeGrid,
            Mismatch::CubeclGrid,
            Mismatch::ForeignServer,
        ] {
            check_continuous_mismatch(input, case, false);
        }
    }
}

#[test]
fn continuous_space_preserves_shape_errors_and_agrees_across_ranks() {
    for fault in [
        ShapeFault::ShortVertices,
        ShapeFault::ShortDownward,
        ShapeFault::MissingPermutation,
        ShapeFault::ShortPermutation,
    ] {
        // Allocate short buffers on a foreign/mixed client so `SpaceMismatch` proves
        // shape-before-client precedence directly in `validate_continuous_inputs`.
        for use_foreign in [false, true] {
            let outcomes = run_thread_ranks(2, |comm| {
                let rank = comm.rank();
                let (client, other) = client_pair(if use_foreign {
                    Mismatch::ForeignServer
                } else {
                    Mismatch::CubeclGrid
                });
                let grid = if rank == 1 {
                    ContinuousGrid::with_shape_fault(comm, &client, &other, fault)
                } else {
                    ContinuousGrid::with_swapped(comm, &client, &client, false, None)
                };
                record_backend_launches(|| {
                    FunctionSpace::new(&grid, p2_lagrange(), Continuity::Continuous, &[]).err()
                })
            });
            let [(peer, peer_launches), (local, local_launches)] = outcomes.as_slice() else {
                unreachable!()
            };
            assert!(
                matches!(local, Some(GridError::SpaceMismatch(_))),
                "{fault:?} foreign={use_foreign}: {outcomes:?}"
            );
            assert!(
                matches!(peer, Some(GridError::RemoteFailure { rank: 1 })),
                "{fault:?} foreign={use_foreign}: {outcomes:?}"
            );
            for counts in [peer_launches, local_launches] {
                assert_eq!((counts.native, counts.cubecl), (0, 0));
            }
        }
    }
}

#[test]
fn distinct_native_clients_are_accepted_for_continuous_space_inputs() {
    let client = Client::cpu_with_threads(1).unwrap();
    let source = Client::cpu_with_threads(2).unwrap();

    let empty = ContinuousGrid::with_all_on(Serial, &client, &source, true);
    let (space, counts) = record_backend_launches(|| {
        FunctionSpace::new(&empty, p2_lagrange(), Continuity::Continuous, &[])
    });
    let space = space.unwrap();
    assert_eq!(space.index_map().num_local(), 0);
    assert_eq!(counts.cubecl, 0);
    assert_eq!(empty.perm_reads.get(), 1);

    let populated = ContinuousGrid::with_all_on(Serial, &client, &source, false);
    let (error, counts) = record_backend_launches(|| {
        FunctionSpace::new(&populated, p2_lagrange(), Continuity::Continuous, &[]).err()
    });
    assert!(
        matches!(error, Some(GridError::UnsupportedBackend("CubeCL"))),
        "{error:?}"
    );
    assert_eq!((counts.native, counts.cubecl), (0, 0));
    assert_eq!(populated.perm_reads.get(), 1);
}

#[test]
fn custom_grid_flags_mismatch_rejected_before_eval_and_integrate_dispatch() {
    for empty in [true, false] {
        for case in [
            Mismatch::NativeGrid,
            Mismatch::CubeclGrid,
            Mismatch::ForeignServer,
        ] {
            // Evaluation (single rank)
            {
                let (client, other) = client_pair(case);
                // Native populated spaces cannot be built yet, so exercise native-grid eval/integrate
                // on empty blocks and CubeCL-grid eval/integrate on both empty and populated blocks.
                if !(matches!(case, Mismatch::NativeGrid) && !empty) {
                    let grid = ContinuousGrid::with_swapped(
                        Serial,
                        &client,
                        &other,
                        empty,
                        Some(Input::Flags),
                    );
                    let space =
                        FunctionSpace::new(&grid, p1_lagrange(), Continuity::Continuous, &[])
                            .unwrap();
                    let u = GridFunction::<_, f32>::zeros(&space).unwrap();
                    let rule = QuadRule::for_grid(&grid, 1).unwrap();
                    let (err, counts) =
                        record_backend_launches(|| u.evaluate(&rule, Op::Value).err());
                    assert_mismatch_error(case, &err, &format!("eval flags empty={empty}"));
                    assert_eq!((counts.native, counts.cubecl), (0, 0));
                }
            }

            // Integration (2-rank collective agreement)
            if !(matches!(case, Mismatch::NativeGrid) && !empty) {
                let outcomes = run_thread_ranks(2, |comm| {
                    let rank = comm.rank();
                    let (client, other) = client_pair(case);
                    let rank_empty = if matches!(case, Mismatch::NativeGrid) {
                        true
                    } else {
                        rank == 1 && empty
                    };
                    let which = (rank == 1).then_some(Input::Flags);
                    let source = if rank == 1 { &other } else { &client };
                    let grid =
                        ContinuousGrid::with_swapped(comm, &client, source, rank_empty, which);
                    let space =
                        FunctionSpace::new(&grid, p1_lagrange(), Continuity::Continuous, &[])
                            .unwrap();
                    let rule = QuadRule::for_grid(&grid, 1).unwrap();
                    let values = FunctionFields::<f32>::uninit(&grid, &rule, 1).unwrap();
                    record_backend_launches(|| {
                        space.integrate_basis(&rule, &values, Op::Value).err()
                    })
                });
                let [(peer, _peer_launches), (local, local_launches)] = outcomes.as_slice() else {
                    unreachable!()
                };
                assert_mismatch_error(case, local, &format!("integrate flags empty={empty}"));
                assert!(
                    matches!(peer, Some(GridError::RemoteFailure { rank: 1 })),
                    "integrate flags {case:?} empty={empty}: {outcomes:?}"
                );
                // The failing rank rejects flags before dispatch; the healthy peer may run local
                // work before `agree` catches the failure prior to the collective reverse scatter.
                assert_eq!((local_launches.native, local_launches.cubecl), (0, 0));
            }
        }
    }
}

#[test]
fn drivers_validate_custom_grid_geometry_and_permutation_upfront() {
    struct TetDriverGrid<C: Comm> {
        mesh: Mesh<f32, D3, D3, C>,
        alt_nodes: DeviceBuffer<f32>,
        alt_geom_block: GeometryBlock<D3>,
        alt_perm: DeviceBuffer<u32>,
        short_perm: DeviceBuffer<u32>,
        nodes_mode: Cell<u8>,  // 0: ok, 1: alt
        dofmap_mode: Cell<u8>, // 0: ok, 1: alt
        perm_mode: Cell<u8>,   // 0: ok, 1: alt, 2: missing, 3: short
        perm_reads: Cell<usize>,
    }

    impl<C: Comm> TetDriverGrid<C> {
        fn new(
            comm: C,
            client: &Client,
            other: &Client,
            short_client: &Client,
            empty: bool,
        ) -> Self {
            let elem = CoordinateElement {
                cell: Cell3::Tetrahedron,
                degree: 1,
                family: NodeFamily::Equispaced,
            };
            let coords: &[f64] = if empty {
                &[]
            } else {
                &[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
            };
            let dofs: &[u32] = if empty { &[] } else { &[0, 1, 2, 3] };
            let mut mesh = MeshBuilder::new(client)
                .nodes(coords, None)
                .cell_block(elem, dofs, None)
                .ghosts(GhostMode::None)
                .build_on(comm)
                .unwrap();
            mesh.create_entities(1).unwrap();
            mesh.create_entities(2).unwrap();
            let alt_nodes =
                DeviceBuffer::from_host(other, &mesh.nodes().to_host().unwrap()).unwrap();
            let gb = mesh.geometry_block(0);
            let alt_geom_block = GeometryBlock {
                element: gb.element,
                dofmap: DeviceStrided {
                    data: DeviceBuffer::from_host(other, &gb.dofmap.data.to_host().unwrap())
                        .unwrap(),
                    stride: gb.dofmap.stride,
                },
            };
            let alt_perm = DeviceBuffer::from_host(
                other,
                &mesh.permutation_info(0).unwrap().to_host().unwrap(),
            )
            .unwrap();
            let short_perm = DeviceBuffer::<u32>::uninit(short_client, 0).unwrap();
            Self {
                mesh,
                alt_nodes,
                alt_geom_block,
                alt_perm,
                short_perm,
                nodes_mode: Cell::new(0),
                dofmap_mode: Cell::new(0),
                perm_mode: Cell::new(0),
                perm_reads: Cell::new(0),
            }
        }
    }

    impl<C: Comm> DeviceGrid for TetDriverGrid<C> {
        type F = f32;
        type TD = D3;
        type GD = D3;
        fn client(&self) -> &Client {
            self.mesh.client()
        }
        fn comm(&self) -> &dyn CommDyn {
            self.mesh.comm()
        }
        fn cell_blocks(&self) -> &[CellBlock<D3>] {
            self.mesh.cell_blocks()
        }
        fn geometry_block(&self, b: usize) -> &GeometryBlock<D3> {
            if self.dofmap_mode.get() == 1 {
                &self.alt_geom_block
            } else {
                self.mesh.geometry_block(b)
            }
        }
        fn nodes(&self) -> &DeviceBuffer<f32> {
            if self.nodes_mode.get() == 1 {
                &self.alt_nodes
            } else {
                self.mesh.nodes()
            }
        }
        fn origin(&self) -> [f64; 3] {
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
        fn entity_blocks(&self, d: usize) -> Result<&[EntityBlock]> {
            self.mesh.entity_blocks(d)
        }
        fn connectivity(&self, key: ConnKey) -> Result<&Connectivity> {
            self.mesh.connectivity(key)
        }
        fn permutation_info(&self, b: usize) -> Option<&DeviceBuffer<u32>> {
            self.perm_reads.set(self.perm_reads.get() + 1);
            match self.perm_mode.get() {
                0 => self.mesh.permutation_info(b),
                1 => Some(&self.alt_perm),
                2 => None,
                _ => Some(&self.short_perm),
            }
        }
    }

    #[derive(Clone, Copy, Debug)]
    enum Fault {
        Nodes,
        DofmapOnly,
        PermClient,
        PermMissing,
        PermShort,
    }

    impl<C: Comm> TetDriverGrid<C> {
        fn apply_fault(&self, fault: Fault) {
            self.nodes_mode.set(0);
            self.dofmap_mode.set(0);
            self.perm_mode.set(0);
            self.perm_reads.set(0);
            match fault {
                Fault::Nodes => self.nodes_mode.set(1),
                Fault::DofmapOnly => self.dofmap_mode.set(1),
                Fault::PermClient => self.perm_mode.set(1),
                Fault::PermMissing => self.perm_mode.set(2),
                Fault::PermShort => self.perm_mode.set(3),
            }
        }
    }

    let n1curl2 = ElementFamily {
        family: Family::N1curl,
        degree: 2,
        variant: Variant::Legendre,
        map: None,
    };

    let assert_fault_err =
        |case: Mismatch, fault: Fault, err: &Option<GridError>, ctx: &str| match fault {
            Fault::PermMissing | Fault::PermShort => {
                assert!(
                    matches!(err, Some(GridError::SpaceMismatch(_))),
                    "{ctx} ({case:?}, {fault:?}): {err:?}"
                );
            }
            Fault::Nodes | Fault::DofmapOnly | Fault::PermClient => {
                assert_mismatch_error(case, err, &format!("{ctx} ({fault:?})"));
            }
        };

    let make_cp = |client: &Client, n: usize| -> CellPoints<f32, D3> {
        let cells = vec![0u32; n];
        let coords = vec![0.2f32; n * 3];
        CellPoints::new(
            client,
            0,
            DeviceBuffer::from_host(client, &cells).unwrap(),
            DeviceBuffer::from_host(client, &coords).unwrap(),
        )
        .unwrap()
    };

    for empty in [true, false] {
        for case in [
            Mismatch::NativeGrid,
            Mismatch::CubeclGrid,
            Mismatch::ForeignServer,
        ] {
            if matches!(case, Mismatch::NativeGrid) && !empty {
                continue;
            }
            let (client, other) = client_pair(case);
            let short_client = foreign_client();
            let faults: &[Fault] = if empty {
                &[
                    Fault::Nodes,
                    Fault::DofmapOnly,
                    Fault::PermClient,
                    Fault::PermMissing,
                ]
            } else {
                &[
                    Fault::Nodes,
                    Fault::DofmapOnly,
                    Fault::PermClient,
                    Fault::PermMissing,
                    Fault::PermShort,
                ]
            };

            // 1. `evaluate` and `evaluate_at` (both empty and populated `CellPoints`).
            {
                let grid = TetDriverGrid::new(Serial, &client, &other, &short_client, empty);
                let space =
                    FunctionSpace::new(&grid, n1curl2, Continuity::Continuous, &[]).unwrap();
                assert!(space.dofmap(0).dense_transforms);
                let u = GridFunction::<_, f32>::zeros(&space).unwrap();
                let rule = QuadRule::for_grid(&grid, 2).unwrap();
                let cp_empty = make_cp(&client, 0);
                let cp_pop = (!empty).then(|| make_cp(&client, 1));

                for &fault in faults {
                    grid.apply_fault(fault);
                    let (err, counts) =
                        record_backend_launches(|| u.evaluate(&rule, Op::Value).err());
                    assert_fault_err(case, fault, &err, &format!("evaluate empty={empty}"));
                    assert_eq!((counts.native, counts.cubecl), (0, 0));
                    assert!(space.dense_transform_cache(0).get().is_none());
                    if matches!(
                        fault,
                        Fault::PermClient | Fault::PermMissing | Fault::PermShort
                    ) {
                        assert_eq!(grid.perm_reads.get(), 1);
                    }

                    for (cp_label, cp) in std::iter::once(("empty_cp", &cp_empty))
                        .chain(cp_pop.as_ref().map(|c| ("pop_cp", c)))
                    {
                        grid.apply_fault(fault);
                        let (err, counts) =
                            record_backend_launches(|| u.evaluate_at(cp, Op::Value).err());
                        assert_fault_err(
                            case,
                            fault,
                            &err,
                            &format!("evaluate_at {cp_label} empty={empty}"),
                        );
                        assert_eq!((counts.native, counts.cubecl), (0, 0));
                        assert!(space.dense_transform_cache(0).get().is_none());
                        assert!(space.element_coeffs_cache(0).get().is_none());
                        if matches!(
                            fault,
                            Fault::PermClient | Fault::PermMissing | Fault::PermShort
                        ) {
                            assert_eq!(grid.perm_reads.get(), 1);
                        }
                    }
                }

                // Also verify `evaluate_at` validates `nodes()` and `dofmap.data` unconditionally
                // even when `Op::Value` on P1 Lagrange needs no geometric factors.
                grid.nodes_mode.set(0);
                grid.dofmap_mode.set(0);
                grid.perm_mode.set(0);
                let p1_space =
                    FunctionSpace::new(&grid, p1_lagrange(), Continuity::Continuous, &[]).unwrap();
                let p1_u = GridFunction::<_, f32>::zeros(&p1_space).unwrap();
                for fault in [Fault::Nodes, Fault::DofmapOnly] {
                    for (cp_label, cp) in std::iter::once(("empty_cp", &cp_empty))
                        .chain(cp_pop.as_ref().map(|c| ("pop_cp", c)))
                    {
                        grid.apply_fault(fault);
                        let (err, counts) =
                            record_backend_launches(|| p1_u.evaluate_at(cp, Op::Value).err());
                        assert_fault_err(
                            case,
                            fault,
                            &err,
                            &format!("p1 evaluate_at {cp_label} empty={empty}"),
                        );
                        assert_eq!((counts.native, counts.cubecl), (0, 0));
                        assert!(p1_space.element_coeffs_cache(0).get().is_none());
                    }
                }
            }

            // 2. `integrate_basis` (2-rank collective agreement).
            for &fault in faults {
                let outcomes = run_thread_ranks(2, |comm| {
                    let rank = comm.rank();
                    let (client, other) = client_pair(case);
                    let short_client = foreign_client();
                    let rank_empty = if matches!(case, Mismatch::NativeGrid) {
                        true
                    } else {
                        rank == 1 && empty
                    };
                    let grid = TetDriverGrid::new(comm, &client, &other, &short_client, rank_empty);
                    let space =
                        FunctionSpace::new(&grid, n1curl2, Continuity::Continuous, &[]).unwrap();
                    let rule = QuadRule::for_grid(&grid, 2).unwrap();
                    let values = FunctionFields::<f32>::uninit(&grid, &rule, 3).unwrap();
                    if rank == 1 {
                        grid.apply_fault(fault);
                    }
                    let (err, counts) = record_backend_launches(|| {
                        space.integrate_basis(&rule, &values, Op::Value).err()
                    });
                    let cache_untouched = space.dense_transform_cache(0).get().is_none();
                    let perm_reads = grid.perm_reads.get();
                    (err, counts, cache_untouched, perm_reads)
                });
                let [
                    (peer_err, _peer_counts, _, _),
                    (local_err, local_counts, cache_untouched, perm_reads),
                ] = outcomes.as_slice()
                else {
                    unreachable!()
                };
                assert_fault_err(case, fault, local_err, &format!("integrate empty={empty}"));
                assert!(
                    matches!(peer_err, Some(GridError::RemoteFailure { rank: 1 })),
                    "integrate {case:?} {fault:?} empty={empty}: {outcomes:?}"
                );
                assert_eq!((local_counts.native, local_counts.cubecl), (0, 0));
                assert!(cache_untouched);
                if matches!(
                    fault,
                    Fault::PermClient | Fault::PermMissing | Fault::PermShort
                ) {
                    assert_eq!(*perm_reads, 1);
                }
            }
        }
    }
}
