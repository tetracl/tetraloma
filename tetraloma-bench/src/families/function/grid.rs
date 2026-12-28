//! The function kinds as workloads of the vector grid (ADR-0106 item 1), on a box of
//! tetrahedra: P2 Lagrange for the gather, the evaluations and the accumulation, and N1curl of
//! degree 2 with permuted vertices for the DOF transformation. The items are quadrature points of
//! the rule of degree 4, as in `function_sweep`.

use super::*;
use crate::protocol::Workload;

/// The degree of the elements.
const P: u32 = 2;

type Step = Box<dyn FnMut() -> Result<(), String>>;

/// One kind at one size and scalar type.
struct FunctionWork {
    items: usize,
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

fn work<F>(client: &Client, kind: KernelKind, n: usize) -> Result<FunctionWork, String>
where
    F: Real + FieldScalar<Real = F>,
    Complex<F>: FieldScalar<Real = F>,
{
    let cell = CellType::Tetrahedron;
    let q = points_per_cell(cell, P);
    let side = nearest_side((n / q).max(1), |s| box_cells(cell, s));
    let (host, element) = if kind == KernelKind::DofTransform {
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
    // A space borrows its mesh, and the workload both. A sweep makes each of them once, so they
    // live as long as its process.
    let mesh: &'static Mesh<F, D3, D3> = Box::leak(Box::new(mesh));
    let space = FunctionSpace::new(mesh, element, Continuity::Continuous, &[]).map_err(err_str)?;
    let space: &'static FunctionSpace<'static, Mesh<F, D3, D3>> = Box::leak(Box::new(space));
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

type Space<F> = &'static FunctionSpace<'static, Mesh<F, D3, D3>>;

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
    let out = Rc::new(RefCell::new(
        BenchEVector::uninit(space, 1).map_err(err_str)?,
    ));
    let (dofs, signs) = host_dofs(space)?;
    let dim = space.dofmap(0).element.dim();
    let into = out.clone();
    Ok(FunctionWork {
        items,
        prepare: Box::new(|| Ok(())),
        run: Box::new(move || {
            gather_into(space, &coefficients, &mut into.borrow_mut()).map_err(err_str)
        }),
        check: Box::new(move || {
            let sampled = sample(cells);
            check_gather::<F>(
                out.borrow().block(0),
                &sampled,
                dim,
                &dofs,
                signs.as_ref(),
                &host,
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
    let out = Rc::new(RefCell::new(bench.alloc_zeroed_output().map_err(err_str)?));
    let points = rule
        .get(Cell3::Tetrahedron)
        .map_err(err_str)?
        .points()
        .to_vec();
    let bound = function_tolerance(space, 0, &points, Op::Value).map_err(err_str)?;
    let (dofs, signs) = host_dofs(space)?;
    let into = out.clone();
    Ok(FunctionWork {
        items,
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
