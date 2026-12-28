//! The function kinds as workloads of the vector grid (ADR-0106 item 1), on a box of
//! tetrahedra: P2 Lagrange for the gather, the evaluations and the accumulation, and N1curl of
//! degree 2 with permuted vertices for the DOF transformation. The items are quadrature points of
//! the rule of degree 4, as in `function_sweep`.

use std::collections::BTreeMap;

use super::*;
use crate::protocol::Workload;

/// The degree of the elements.
const P: u32 = 2;

type Step = Box<dyn FnMut() -> Result<(), String>>;

/// One kind at one size and scalar type.
struct FunctionWork {
    items: usize,
    /// Makes the outputs of the last configuration wrong for the next check.
    reset: Step,
    prepare: Step,
    run: Step,
    check: Box<dyn FnMut() -> Result<Check, String>>,
}

impl Workload for FunctionWork {
    fn items(&self) -> usize {
        self.items
    }

    fn bytes(&self) -> Option<usize> {
        None
    }

    fn reset(&mut self) -> Result<(), String> {
        (self.reset)()
    }

    fn prepare(&mut self) -> Result<(), String> {
        (self.prepare)()
    }

    fn run(&mut self) -> Result<Box<dyn Any>, String> {
        (self.run)()?;
        Ok(Box::new(()))
    }

    fn check(&mut self, _: Box<dyn Any>) -> Result<(), String> {
        let c = (self.check)()?;
        if c.passed() {
            Ok(())
        } else {
            Err(format!(
                "check: relative error {:e} > {:e}",
                c.error, c.tolerance
            ))
        }
    }
}

/// The workload of `kind` in `scalar` at about `n` quadrature points, or `None` if `kind` is not a
/// function kind.
pub fn workload(
    client: &Client,
    kind: KernelKind,
    scalar: Scalar,
    n: usize,
) -> Option<Result<Box<dyn Workload>, String>> {
    if !crate::record::FUNCTION_KINDS.contains(&kind) {
        return None;
    }
    let work = match scalar {
        Scalar::F32 => work::<f32>(client, kind, n),
        Scalar::F64 => work::<f64>(client, kind, n),
        Scalar::U32 => return None,
    };
    Some(work.map(|w| Box::new(w) as Box<dyn Workload>))
}

type Space<F> = &'static FunctionSpace<'static, Mesh<F, D3, D3>>;

/// Spaces of any real type by (bytes of the real, N1curl, cells asked for).
type Spaces = BTreeMap<(usize, bool, usize), Box<dyn Any>>;

thread_local! {
    /// The spaces of this process: the entries and tiles of a sweep share them.
    static SPACES: RefCell<Spaces> = const { RefCell::new(BTreeMap::new()) };
}

/// The space on a box of about `cells` tetrahedra: N1curl of degree 2 with permuted vertices, or
/// P2 Lagrange.
fn space<F: Real + FieldScalar<Real = F>>(
    client: &Client,
    n1curl: bool,
    cells: usize,
) -> Result<Space<F>, String> {
    let key = (size_of::<F>(), n1curl, cells);
    let made = |spaces: &Spaces| {
        let space = spaces.get(&key)?.downcast_ref::<Space<F>>();
        space.copied()
    };
    let ours = |s: &Space<F>| s.grid().client().same_backend_domain(client);
    if let Some(space) = SPACES.with_borrow(made).filter(ours) {
        return Ok(space);
    }
    let cell = CellType::Tetrahedron;
    let side = nearest_side(cells, |s| box_cells(cell, s));
    let (host, element) = if n1curl {
        let host = cube_box(Cell3::Tetrahedron, side, 1);
        let element = ElementFamily {
            family: Family::N1curl,
            degree: P,
            variant: Variant::Legendre,
            map: None,
        };
        (
            with_permuted_vertices(&host, DOF_TRANSFORM_PERM_SEED),
            element,
        )
    } else {
        (build_host_box(cell, side), lagrange_element(cell, P))
    };
    let mut mesh: Mesh<F, D3, D3> = host.build(client).map_err(err_str)?;
    mesh.create_entities_for(&element, Continuity::Continuous)
        .map_err(err_str)?;
    // A space borrows its mesh, and the workload both, so they live as long as the process.
    let mesh: &'static Mesh<F, D3, D3> = Box::leak(Box::new(mesh));
    let space = FunctionSpace::new(mesh, element, Continuity::Continuous, &[]).map_err(err_str)?;
    let space: &'static FunctionSpace<'static, Mesh<F, D3, D3>> = Box::leak(Box::new(space));
    SPACES.with_borrow_mut(|spaces| spaces.insert(key, Box::new(space)));
    Ok(space)
}

fn work<F>(client: &Client, kind: KernelKind, n: usize) -> Result<FunctionWork, String>
where
    F: Real + FieldScalar<Real = F>,
    Complex<F>: FieldScalar<Real = F>,
{
    let q = points_per_cell(CellType::Tetrahedron, P);
    let space = space::<F>(client, kind == KernelKind::DofTransform, (n / q).max(1))?;
    let mesh = space.grid();
    let cells = mesh.cell_blocks()[0].index_map.num_local();
    let items = cells * q;
    match kind {
        KernelKind::FunctionGather => gather_work(space, cells, items),
        KernelKind::DofTransform => transform_work(mesh, space, cells, items),
        KernelKind::FunctionEval => eval_work::<F, F>(space, cells, items),
        KernelKind::FunctionEvalComplex => eval_work::<F, Complex<F>>(space, cells, items),
        _ => accumulate_work(space, items),
    }
}

/// The first local-to-global map of `space` and the signs that go with it, on the host.
type HostDofs = (Vec<u32>, Option<(usize, Vec<u32>)>);

fn host_dofs<F: Real>(space: Space<F>) -> Result<HostDofs, String> {
    let map = space.dofmap(0);
    let signs = match &map.signs {
        Some(s) => Some((s.stride as usize, s.data.to_host().map_err(err_str)?)),
        None => None,
    };
    Ok((map.dofs.data.to_host().map_err(err_str)?, signs))
}

fn gather_work<F: Real>(
    space: Space<F>,
    cells: usize,
    items: usize,
) -> Result<FunctionWork, String> {
    let host = deterministic_coeffs(space.index_map().num_local(), 1);
    let coefficients = upload_coeffs::<F>(space.grid().client(), &host)?;
    // The values that `reset` changes, so that a stale output never passes the check.
    let input = Rc::new(RefCell::new((host, coefficients)));
    let (rotated, of_run) = (input.clone(), input.clone());
    let out = Rc::new(RefCell::new(
        BenchEVector::uninit(space, 1).map_err(err_str)?,
    ));
    let (dofs, signs) = host_dofs(space)?;
    let dim = space.dofmap(0).element.dim();
    let into = out.clone();
    Ok(FunctionWork {
        items,
        reset: Box::new(move || {
            let mut input = rotated.borrow_mut();
            input.0.iter_mut().for_each(|v| *v += 0.125);
            input.1 = upload_coeffs::<F>(space.grid().client(), &input.0)?;
            Ok(())
        }),
        prepare: Box::new(|| Ok(())),
        run: Box::new(move || {
            gather_into(space, &of_run.borrow().1, &mut into.borrow_mut()).map_err(err_str)
        }),
        check: Box::new(move || {
            let sampled = sample(cells);
            check_gather::<F>(
                out.borrow().block(0),
                &sampled,
                dim,
                &dofs,
                signs.as_ref(),
                &input.borrow().0,
            )
        }),
    })
}

fn eval_work<F, T>(space: Space<F>, cells: usize, items: usize) -> Result<FunctionWork, String>
where
    F: Real,
    T: FieldScalar<Real = F>,
{
    let rule = QuadRule::for_grid(space.grid(), 2 * P).map_err(err_str)?;
    let host = deterministic_coeffs(space.index_map().num_local(), T::PARTS);
    let coefficients = upload_coeffs::<F>(space.grid().client(), &host)?;
    let bench =
        EvalBench::new(space, &coefficients, T::PARTS, &rule, Op::Value).map_err(err_str)?;
    let bench = Rc::new(bench);
    let blank = bench.clone();
    let out = Rc::new(RefCell::new(bench.alloc_zeroed_output().map_err(err_str)?));
    let points = rule
        .get(Cell3::Tetrahedron)
        .map_err(err_str)?
        .points()
        .to_vec();
    let bound = function_tolerance(space, 0, &points, Op::Value).map_err(err_str)?;
    let (dofs, signs) = host_dofs(space)?;
    let (zeroed, into) = (out.clone(), out.clone());
    Ok(FunctionWork {
        items,
        reset: Box::new(move || {
            zeroed.replace(blank.alloc_zeroed_output().map_err(err_str)?);
            Ok(())
        }),
        prepare: Box::new(|| Ok(())),
        run: Box::new(move || bench.run_into(&mut into.borrow_mut()).map_err(err_str)),
        check: Box::new(move || {
            let sampled = sample(cells);
            let got = sampled_fields(&out.borrow(), 0, &sampled)?;
            let want = sampled_identity_reference::<F>(
                &space.dofmap(0).element,
                &points,
                &sampled,
                &dofs,
                signs.as_ref(),
                &host,
                T::PARTS,
            )?;
            Ok(Check {
                error: rel_err(&got, &want),
                tolerance: bound,
            })
        }),
    })
}

fn accumulate_work<F: Real>(space: Space<F>, items: usize) -> Result<FunctionWork, String> {
    let client = space.grid().client();
    let num_dofs = space.index_map().num_local();
    let host = deterministic_coeffs(num_dofs, 1);
    let coefficients = upload_coeffs::<F>(client, &host)?;
    let e_vector = gather(space, &coefficients, 1).map_err(err_str)?;
    let out: Rc<RefCell<Option<DeviceBuffer<F>>>> = Rc::new(RefCell::new(None));
    let (dofs, _) = host_dofs(space)?;
    let (fresh, into) = (out.clone(), out.clone());
    Ok(FunctionWork {
        items,
        // `prepare` makes a new output for every call.
        reset: Box::new(|| Ok(())),
        prepare: Box::new(move || {
            fresh.replace(None);
            fresh.replace(Some(
                DeviceBuffer::zeros(client, num_dofs).map_err(err_str)?,
            ));
            Ok(())
        }),
        run: Box::new(move || {
            let mut out = into.borrow_mut();
            let out = out.as_mut().ok_or("no buffer")?;
            accumulate_into(space, &e_vector, out).map_err(err_str)
        }),
        check: Box::new(move || {
            let out = out.borrow();
            let got = out
                .as_ref()
                .ok_or("no buffer")?
                .to_host()
                .map_err(err_str)?;
            let sampled = sample(num_dofs);
            let counts = count_dof_multiplicities(&dofs, &sampled);
            let most = counts.iter().copied().max().unwrap_or(1).max(1);
            let got: Vec<f64> = sampled.iter().map(|&d| got[d].widen()).collect();
            let want: Vec<f64> = sampled
                .iter()
                .zip(&counts)
                .map(|(&d, &c)| c as f64 * F::narrow(host[d]).widen())
                .collect();
            Ok(Check {
                error: rel_err(&got, &want),
                tolerance: tolerance::<F>(most as f64),
            })
        }),
    })
}

fn transform_work<F: Real>(
    mesh: &'static Mesh<F, D3, D3>,
    space: Space<F>,
    cells: usize,
    items: usize,
) -> Result<FunctionWork, String> {
    let host = deterministic_coeffs(space.index_map().num_local(), 1);
    let coefficients = upload_coeffs::<F>(mesh.client(), &host)?;
    let base = gather(space, &coefficients, 1).map_err(err_str)?;
    let sampled = sample(cells);
    let element = &space.dofmap(0).element;
    let dim = element.dim();
    let before = sampled_evector(base.block(0), &sampled, dim)?;
    let info = mesh.permutation_info(0).ok_or("no permutation info")?;
    let info = info.to_host().map_err(err_str)?;
    let (want, scale) = host_dof_transform_sample(element, &info, &sampled, &before)?;
    let out: Rc<RefCell<Option<BenchEVector<F>>>> = Rc::new(RefCell::new(None));
    let (fresh, into) = (out.clone(), out.clone());
    Ok(FunctionWork {
        items,
        // `prepare` makes a new output for every call.
        reset: Box::new(|| Ok(())),
        prepare: Box::new(move || {
            fresh.replace(None);
            fresh.replace(Some(base.deep_clone().map_err(err_str)?));
            Ok(())
        }),
        run: Box::new(move || {
            let mut out = into.borrow_mut();
            dof_transform(space, out.as_mut().ok_or("no E-vector")?).map_err(err_str)
        }),
        check: Box::new(move || {
            let out = out.borrow();
            let got = sampled_evector(out.as_ref().ok_or("no E-vector")?.block(0), &sampled, dim)?;
            Ok(Check {
                error: rel_err(&got, &want),
                tolerance: tolerance::<F>(scale),
            })
        }),
    })
}
