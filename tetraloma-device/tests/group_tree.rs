//! Cooperating units (docs/design.md, section 8, rule 4): a tree reduction under
//! `LaunchPlan::per_group` gives the same sums for every number of units per group. GPUs only, as
//! `per_group` plans nothing on a CPU (ADR-0106, item 6).

use cubecl::prelude::*;
use tetraloma_device::testing::with_vector_size;
use tetraloma_device::{Client, DeviceBuffer, KernelKind, LaunchPlan, VectorSizeOverride};
use tetraloma_testing_base::primitive_checks::{SplitMix, TestScalar};

/// Leaves per group of the tree kernel (rule 4's comptime L).
const LEAVES: u32 = 64;

/// Rule 4's tree: out[v] sums, lane by lane, the `leaves` leaves of the vector of groups v,
/// leaf l at x[v · leaves + l]. Each unit of a group reduces its consecutive leaves
/// pairwise, then the units combine pairwise in shared memory (at strides t = 1, 2, …, unit
/// u with u mod 2t = 0 adds unit u + t's partial), so the sum is the pairwise tree over the
/// leaves for every `units` dividing `leaves`. Two buffers.
#[cube(launch_unchecked)]
fn group_tree_kernel<F: Float, N: Size>(
    x: &[Vector<F, N>],
    out: &mut [Vector<F, N>],
    num_vectors: u32,
    items_per_unit: u32,
    #[comptime] units: u32,
    #[comptime] cube_dim: u32,
    #[comptime] leaves: u32,
) {
    let per_unit = comptime!((leaves / units) as usize);
    let slots = comptime!((cube_dim / units) as usize);
    let slot = UNIT_POS / units;
    // Not UNIT_POS % units: a remainder by a comptime 1 folds wrongly on the CPU runtime (C3).
    let u = UNIT_POS - slot * units;
    let last = num_vectors as usize - 1;
    let first = (CUBE_POS * slots + slot as usize) * items_per_unit as usize;
    let mut shared = Shared::<[Vector<F, N>]>::new_slice(cube_dim as usize);
    let p = UNIT_POS as usize;
    for i in 0..items_per_unit as usize {
        let v = first + i;
        // Slots past the last vector read the last one and write nothing, so every unit
        // reaches every sync_cube.
        let base = min(v, last) * leaves as usize + u as usize * per_unit;
        let mut a = Array::<Vector<F, N>>::new(per_unit);
        for j in 0..per_unit {
            a[j] = x[base + j];
        }
        let mut s = 1usize;
        while s < per_unit {
            let mut j = 0usize;
            while j < per_unit {
                a[j] = a[j] + a[j + s];
                j += 2 * s;
            }
            s *= 2;
        }
        // The previous vector's reads of `shared` are done.
        sync_cube();
        shared[p] = a[0];
        sync_cube();
        let mut t = 1u32;
        while t < units {
            if (u & (2 * t - 1)) == 0 {
                shared[p] = shared[p] + shared[p + t as usize];
            }
            sync_cube();
            t *= 2;
        }
        if u == 0 && v < num_vectors as usize {
            out[v] = shared[p];
        }
    }
}

/// The pairwise tree over `leaves` on the host, adjacent pairs first, each sum rounded to `T`
/// (through f64, which rounds f32 sums correctly).
fn host_tree<T: TestScalar>(leaves: &[T]) -> T {
    let mut a = leaves.to_vec();
    let mut s = 1;
    while s < a.len() {
        for j in (0..a.len()).step_by(2 * s) {
            a[j] = T::of_f64(a[j].host_f64() + a[j + s].host_f64());
        }
        s *= 2;
    }
    a[0]
}

/// The tree kernel's sums of `groups` groups of `LEAVES` leaves (`leaf(g, l)`) under a
/// `per_group` plan for `units` units at the vector size of `vector`, and the plan.
fn run_group_tree<T: TestScalar + Float>(
    client: &Client,
    groups: usize,
    units: usize,
    vector: VectorSizeOverride,
    leaf: &impl Fn(usize, usize) -> T,
) -> (Vec<T>, LaunchPlan) {
    const MAX_VECTOR: usize = 4;
    let leaves = LEAVES as usize;
    // One vector per unit of a cube of at most 256 units.
    let shared_bytes = 256 * MAX_VECTOR * size_of::<T>();
    let plan = with_vector_size(vector, || {
        LaunchPlan::per_group(
            client,
            KernelKind::GeomFactors,
            groups,
            units,
            size_of::<T>(),
            MAX_VECTOR,
            2,
            shared_bytes,
        )
    })
    .unwrap();
    let n = plan.vector_size;
    let vectors = plan.num_vectors as usize;
    // Lane k of vector v is group v · n + k; padding groups get leaves too.
    let mut host = vec![T::of_f64(0.0); vectors * leaves * n];
    for v in 0..vectors {
        for l in 0..leaves {
            for k in 0..n {
                host[(v * leaves + l) * n + k] = leaf(v * n + k, l);
            }
        }
    }
    let x = DeviceBuffer::from_host(client, &host).unwrap();
    let out = DeviceBuffer::<T>::uninit(client, vectors * n).unwrap();
    tetraloma_device::debug_assert_bindings(client, 2);
    // SAFETY: `x` holds num_vectors · LEAVES vectors of n lanes, and the kernel reads vector
    // min(v, num_vectors − 1) · LEAVES + l with l < LEAVES; `out` holds num_vectors vectors,
    // and the kernel writes only v < num_vectors. The shared array has cube_dim entries,
    // indexed by UNIT_POS and by UNIT_POS + t within the unit's group.
    unsafe {
        group_tree_kernel::launch_unchecked::<T>(
            client.as_cubecl().unwrap(),
            plan.cube_count.clone(),
            plan.cube_dim,
            n,
            x.as_cubecl().unwrap().vector_arg(n),
            out.as_cubecl().unwrap().vector_arg(n),
            plan.num_vectors,
            plan.items_per_unit,
            plan.units_per_group,
            plan.cube_dim.num_elems(),
            LEAVES,
        );
    }
    let mut sums = out.to_host().unwrap();
    sums.truncate(groups);
    (sums, plan)
}

/// Rule 4's tree over L = 64 leaves gives the host tree's sums, within the tolerance, at
/// units_per_group 1, 2 and min(64, limit) and at vector sizes 1 and the policy's (at most 4).
/// Cubes hold several groups where the units allow.
fn group_tree_case<T: TestScalar + Float>(client: &Client) {
    let groups = 3000;
    let leaves = LEAVES as usize;
    // Leaves of random sign and magnitudes up to 2^24, so the order of the sums matters.
    let mut rng = SplitMix::new(0x5eed_0042);
    let values: Vec<T> = (0..groups * leaves)
        .map(|_| {
            let scale = (1u64 << rng.below(25)) as f64;
            T::of_f64((rng.unit() - 0.5) * scale)
        })
        .collect();
    // Padding groups repeat the first ones.
    let leaf = |g: usize, l: usize| values[(g % groups) * leaves + l];
    let want: Vec<T> = (0..groups)
        .map(|g| host_tree(&values[g * leaves..(g + 1) * leaves]))
        .collect();
    let scale: Vec<f64> = (0..groups)
        .map(|g| (0..leaves).map(|l| leaf(g, l).host_f64().abs()).sum())
        .collect();
    // A sequential sum differs from the tree somewhere, so the test tells orders apart.
    let differs = (0..groups).any(|g| {
        let s = (0..leaves).fold(T::of_f64(0.0), |acc, l| {
            T::of_f64(acc.host_f64() + leaf(g, l).host_f64())
        });
        s.bits() != want[g].bits()
    });
    assert!(
        differs,
        "{}: the leaves do not tell summation orders apart",
        T::NAME
    );

    let limit = run_group_tree(client, 1, 64, VectorSizeOverride::Scalar, &leaf)
        .1
        .units_per_group;
    assert!(limit.is_power_of_two() && limit <= 64, "{limit}");
    for vector in [VectorSizeOverride::Scalar, VectorSizeOverride::Policy] {
        for units in [1usize, 2, 64] {
            let (have, plan) = run_group_tree(client, groups, units, vector, &leaf);
            let what = format!(
                "{}, {units} units ({} per group), vector size {}",
                T::NAME,
                plan.units_per_group,
                plan.vector_size
            );
            assert_eq!(plan.units_per_group, (units as u32).min(limit), "{what}");
            for g in 0..groups {
                let err = (have[g].host_f64() - want[g].host_f64()).abs();
                assert!(err <= T::TOL * scale[g], "{what}: group {g}: error {err:e}");
            }
        }
    }
}

#[test]
fn group_tree_is_independent_of_units_per_group() {
    let client = tetraloma_testing_base::cubecl_reference_client();
    group_tree_case::<f32>(&client);
    if tetraloma_testing_base::supports::<f64>(&client) {
        group_tree_case::<f64>(&client);
    } else {
        println!("{}: no f64", client.name());
    }
}
