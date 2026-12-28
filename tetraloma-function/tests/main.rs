//! The integration tests of tetraloma-function, one module per file (Cargo.toml, [[test]]).

use num_complex::Complex;
use tetraloma::{DeviceBuffer, DeviceGrid, Dim, EmbeddedIn, FieldScalar, Mesh, Real, TopoDim};
use tetraloma_device::Client;
use tetraloma_element::{Family, MapType, Variant};
use tetraloma_function::testing::Strategy;
use tetraloma_function::{ElementFamily, FunctionSpace, GridFunction};
use tetraloma_testing::{HostMesh, reference};

mod dofmap;
mod eval;
mod eval_parallel;
mod integrate;
mod native_function;
mod parallel;
mod policy;
mod space;
mod strategies;

pub(crate) fn ef(
    family: Family,
    degree: u32,
    variant: Variant,
    map: Option<MapType>,
) -> ElementFamily {
    ElementFamily {
        family,
        degree,
        variant,
        map,
    }
}

pub(crate) fn synth<F: Real>(n: usize, seed: u64) -> Vec<F> {
    (0..n)
        .map(|i| {
            let x = ((i as u64) ^ seed.wrapping_mul(0x9e37_79b9_7f4a_7c15))
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407)
                >> 33;
            F::narrow(((x % 2001) as f64 - 1000.0) / 500.0)
        })
        .collect()
}

pub(crate) fn bits<F: Real>(xs: &[F]) -> Vec<u64> {
    xs.iter().map(|v| v.widen().to_bits()).collect()
}

pub(crate) fn widen<F: Real>(xs: &[F]) -> Vec<f64> {
    xs.iter().copied().map(Real::widen).collect()
}

pub(crate) fn make_gf<'a, G: DeviceGrid, T: FieldScalar<Real = G::F>>(
    space: &'a FunctionSpace<'a, G>,
    seed: u64,
) -> GridFunction<'a, G, T> {
    let n = space.index_map().num_local() * space.block_size() * T::PARTS;
    let buf = DeviceBuffer::from_host(space.grid().client(), &synth::<G::F>(n, seed)).unwrap();
    GridFunction::from_coefficients(space, buf).unwrap()
}

#[allow(clippy::type_complexity)]
pub(crate) fn make_complex_and_parts<'a, G: DeviceGrid>(
    space: &'a FunctionSpace<'a, G>,
    seed: u64,
) -> (
    GridFunction<'a, G, Complex<G::F>>,
    GridFunction<'a, G, G::F>,
    GridFunction<'a, G, G::F>,
)
where
    G::F: FieldScalar<Real = G::F>,
    Complex<G::F>: FieldScalar<Real = G::F>,
{
    let uc = make_gf::<_, Complex<G::F>>(space, seed);
    let raw = uc.coefficients().to_host().unwrap();
    let re: Vec<G::F> = raw.iter().step_by(2).copied().collect();
    let im: Vec<G::F> = raw.iter().skip(1).step_by(2).copied().collect();
    let c = space.grid().client();
    let ur =
        GridFunction::from_coefficients(space, DeviceBuffer::from_host(c, &re).unwrap()).unwrap();
    let ui =
        GridFunction::from_coefficients(space, DeviceBuffer::from_host(c, &im).unwrap()).unwrap();
    (uc, ur, ui)
}

pub(crate) fn build_with_entities<F: Real, TD: TopoDim + EmbeddedIn<GD>, GD: Dim>(
    host: HostMesh,
    client: &Client,
) -> Mesh<F, TD, GD> {
    let mut mesh = host.build::<F, TD, GD>(client).unwrap();
    for d in 1..TD::N {
        mesh.create_entities(d).unwrap();
    }
    mesh
}

/// The strategy that a launch forced to `strategy` runs on `client`: a native client runs `Loops`.
pub(crate) fn runs_as(client: &Client, strategy: Strategy) -> Strategy {
    if client.is_native_cpu() {
        Strategy::Loops
    } else {
        strategy
    }
}

pub(crate) fn assert_close(label: &str, got: &[f64], want: &[f64], tol: f64) {
    let err = reference::rel_err(got, want);
    assert!(err <= tol, "{label}: rel_err {err:e} > tol {tol:e}");
}

macro_rules! run_real {
    ($f:ident) => {{
        let client = tetraloma_testing::test_client();
        $f::<f32>(&client);
        if tetraloma_testing::supports::<f64>(&client) {
            $f::<f64>(&client);
        }
    }};
}
pub(crate) use run_real;
