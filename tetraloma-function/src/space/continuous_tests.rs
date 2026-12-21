//! Custom grids can supply vertex, connectivity, permutation and flag buffers independently of
//! the mesh's client.
use std::cell::Cell;

use tetraloma::{
    Cell2, Comm, CommDyn, CoordinateElement, D2, GhostMode, Mesh, MeshBuilder, NodeFamily, QuadRule,
};
use tetraloma_device::testing::{foreign_client, record_backend_launches};
use tetraloma_device::{Client, DeviceBuffer, DeviceStrided, ServerError};
use tetraloma_element::{Family, Variant};
use tetraloma_geometry::{DeviceGrid, EVector, GeometryBlock};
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

    fn with_shape_fault(comm: C, client: &Client, fault: ShapeFault) -> Self {
        let mesh = Self::new_mesh(comm, client, false);
        let cb = &mesh.cell_blocks()[0];
        let verts = if matches!(fault, ShapeFault::ShortVertices) {
            DeviceStrided {
                data: DeviceBuffer::from_host(client, &[0u32]).unwrap(),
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
                data: DeviceBuffer::from_host(client, &[0u32]).unwrap(),
                stride: 3,
            }]))
        } else {
            None
        };
        let (override_perm, perm) = match fault {
            ShapeFault::MissingPermutation => (true, None),
            ShapeFault::ShortPermutation => {
                (true, Some(DeviceBuffer::<u32>::uninit(client, 0).unwrap()))
            }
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
        let outcomes = run_thread_ranks(2, |comm| {
            let rank = comm.rank();
            let selected = test_client();
            let client = if selected.is_native_cpu() {
                cubecl_cpu_client()
            } else {
                selected
            };
            let grid = if rank == 1 {
                ContinuousGrid::with_shape_fault(comm, &client, fault)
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
            "{fault:?}: {outcomes:?}"
        );
        assert!(
            matches!(peer, Some(GridError::RemoteFailure { rank: 1 })),
            "{fault:?}: {outcomes:?}"
        );
        for counts in [peer_launches, local_launches] {
            assert_eq!((counts.native, counts.cubecl), (0, 0));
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
