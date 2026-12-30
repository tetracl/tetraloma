//! The M15 function-evaluation sweep (docs/plans/M15.md, T7a; docs/design.md, section 8 & 29;
//! ADR-0087): candidate-protocol timing of `tetraloma-function`'s five kernel families
//! (`FunctionGather`, `DofTransform`, `FunctionEval`, `FunctionEvalComplex`,
//! `FunctionAccumulate`) via the hidden `tetraloma_function::bench` hooks.

use std::any::Any;
use std::cell::RefCell;
use std::collections::HashMap;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::rc::Rc;
use std::time::{Duration, Instant};

use num_complex::Complex;
use tetraloma::{
    Cell2, Cell3, Codim0, Continuity, D1, D2, D3, DeviceBuffer, DeviceGrid, ElementFamily, Family,
    FieldScalar, FunctionFields, FunctionSpace, GridFunction, Mesh, NodeFamily, Op, QuadChunk,
    QuadRule, Real, TopoDim, VECTOR_PAD, Variant,
};
use tetraloma_device::Client;
use tetraloma_device::testing::{record_plans, with_kind_vector_size};
use tetraloma_device::{
    DeviceClass, KernelKind, VectorPolicy, VectorSizeOverride, check_precision,
};
use tetraloma_dims::CellType;
use tetraloma_element::{BaseTransformation, Element, Generator, MapType};
use tetraloma_function::bench::{
    BenchEVector, EvalBench, accumulate_into, dof_transform, gather, gather_into,
};
use tetraloma_function::testing::{
    FunctionStrategyFamily, Strategy, StrategyOverride, record_strategies, with_strategy,
};
use tetraloma_refcell::tdim;
use tetraloma_testing::function_eval::{function_tolerance, reference_evaluate};
use tetraloma_testing::reference::{rel_err, tolerance};
use tetraloma_testing::{cube_box, interval_box, square_box, with_permuted_vertices};

use super::Machine;
use super::degree::{
    MAX_CALL_S, MAX_COMPILE_S, box_cells, max_degree, points_per_cell, sample, stopped_status,
};
use super::mesh::nearest_side;
use super::{FilePolicy, under_policy};
use crate::protocol::{
    CANDIDATE_SIZES, MAX_CALLS_PER_RUN, MIN_RUN, calls_per_run, is_cpu, median, profile, sync,
};
use crate::record::{FunctionRecord, Scalar};

mod grid;

pub use grid::workload;

/// Threshold in `(cells * points_per_cell * dim)` below which `FunctionEval` /
/// `FunctionEvalComplex` warm-up checks call `reference_evaluate` over the entire block directly;
/// larger sweeps check the sampled cells [`sample`] in `f64`.
const FULL_REF_OPS: usize = 2_000_000;

/// Seed for permuting tetrahedral vertices in `DofTransform` benchmarks so all 6 triangular-face
/// orientation slots are exercised.
const DOF_TRANSFORM_PERM_SEED: u64 = 0x15b0;

/// The five M15 function kernel families measured by `function_sweep`, in `FUNCTION_FAMILIES`
/// order.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum FunctionFamily {
    /// L-vector to E-vector gather (`FunctionGather`).
    FunctionGather,
    /// Forward dense tetrahedral face transformation (`DofTransform`).
    DofTransform,
    /// Real evaluation contraction (`FunctionEval`, `Op::Value`).
    FunctionEval,
    /// Complex evaluation contraction (`FunctionEvalComplex`, `Op::Value`).
    FunctionEvalComplex,
    /// E-vector to L-vector accumulation (`FunctionAccumulate`).
    FunctionAccumulate,
}

impl FunctionFamily {
    /// Every M15 family, in record order.
    pub const ALL: [FunctionFamily; 5] = [
        FunctionFamily::FunctionGather,
        FunctionFamily::DofTransform,
        FunctionFamily::FunctionEval,
        FunctionFamily::FunctionEvalComplex,
        FunctionFamily::FunctionAccumulate,
    ];

    /// The record and policy table name.
    pub fn name(self) -> &'static str {
        match self {
            FunctionFamily::FunctionGather => "FunctionGather",
            FunctionFamily::DofTransform => "DofTransform",
            FunctionFamily::FunctionEval => "FunctionEval",
            FunctionFamily::FunctionEvalComplex => "FunctionEvalComplex",
            FunctionFamily::FunctionAccumulate => "FunctionAccumulate",
        }
    }

    /// Parses a family name, ignoring ASCII case.
    pub fn named(name: &str) -> Option<FunctionFamily> {
        FunctionFamily::ALL
            .into_iter()
            .find(|f| f.name().eq_ignore_ascii_case(name))
    }

    /// The `KernelKind` planned by this family.
    pub fn kind(self) -> KernelKind {
        match self {
            FunctionFamily::FunctionGather => KernelKind::FunctionGather,
            FunctionFamily::DofTransform => KernelKind::DofTransform,
            FunctionFamily::FunctionEval => KernelKind::FunctionEval,
            FunctionFamily::FunctionEvalComplex => KernelKind::FunctionEvalComplex,
            FunctionFamily::FunctionAccumulate => KernelKind::FunctionAccumulate,
        }
    }

    /// The `FunctionStrategyFamily` of `tetraloma-function`'s degree policy.
    pub fn strategy_family(self) -> FunctionStrategyFamily {
        match self {
            FunctionFamily::FunctionGather => FunctionStrategyFamily::FunctionGather,
            FunctionFamily::DofTransform => FunctionStrategyFamily::DofTransform,
            FunctionFamily::FunctionEval => FunctionStrategyFamily::FunctionEval,
            FunctionFamily::FunctionEvalComplex => FunctionStrategyFamily::FunctionEvalComplex,
            FunctionFamily::FunctionAccumulate => FunctionStrategyFamily::FunctionAccumulate,
        }
    }

    /// Whether this family is benchmarked on `cell`.
    pub fn applies_to(self, cell: CellType) -> bool {
        self != FunctionFamily::DofTransform || cell == CellType::Tetrahedron
    }

    /// Protocol degrees of this family on `cell` (ADR-0087).
    pub fn default_degrees(self, cell: CellType) -> &'static [u32] {
        if !self.applies_to(cell) {
            return &[];
        }
        match (self, cell) {
            (FunctionFamily::DofTransform, _) => &[2, 4, 8],
            (_, CellType::Pyramid) => &[1, 3],
            _ => &[1, 4, 8],
        }
    }

    /// Whether `degree` is valid for this family on `cell`.
    pub fn supports_degree(self, cell: CellType, degree: u32) -> bool {
        self.applies_to(cell)
            && degree >= 1
            && degree <= max_degree(cell)
            && (self != FunctionFamily::DofTransform || degree >= 2)
    }
}

/// Candidate strategies for `(class, family, degree)` under ADR-0087 §8, in simplicity order.
pub fn function_candidates(
    class: DeviceClass,
    family: FunctionFamily,
    degree: u32,
) -> Vec<&'static str> {
    let mut c: Vec<&'static str> = match (class, family) {
        (_, FunctionFamily::FunctionAccumulate) => vec!["loops"],
        (_, FunctionFamily::FunctionGather) => vec!["direct", "loops"],
        (
            DeviceClass::Cpu,
            FunctionFamily::DofTransform
            | FunctionFamily::FunctionEval
            | FunctionFamily::FunctionEvalComplex,
        ) => vec!["direct", "loops"],
        (DeviceClass::Gpu, FunctionFamily::DofTransform) => vec!["direct", "loops", "shared"],
        (DeviceClass::Gpu, FunctionFamily::FunctionEval | FunctionFamily::FunctionEvalComplex) => {
            vec!["direct", "loops", "shared", "cooperative"]
        }
    };
    if degree > 4 {
        c.retain(|&s| s != "direct");
    }
    c
}

/// Default problem sizes (in quadrature points) for `class` under ADR-0087 §8: `10^6` on `Cpu`,
/// `10^6` and `10^7` on `Gpu`.
pub fn default_sizes(class: DeviceClass) -> Vec<usize> {
    if is_cpu(class) {
        vec![CANDIDATE_SIZES[0]]
    } else {
        CANDIDATE_SIZES.to_vec()
    }
}

/// What the M15 function sweep runs.
#[derive(Clone, Debug)]
pub struct FunctionOptions {
    /// Machine: `macmini`, or a target of `scripts/hpc/remote-test.sh`.
    pub target: String,
    /// Job or local run identifier.
    pub run_id: String,
    /// The vector policy to run under instead of the live one.
    pub vector_policy: Option<FilePolicy>,
    /// Families to measure.
    pub families: Vec<FunctionFamily>,
    /// Cell types to measure.
    pub cells: Vec<CellType>,
    /// Explicit degrees to measure; `None` uses each `(family, cell)`'s protocol degrees.
    pub degrees: Option<Vec<u32>>,
    /// Scalar types to measure (`F32`, `F64`).
    pub scalars: Vec<Scalar>,
    /// Problem sizes in quadrature points, ascending.
    pub sizes: Vec<usize>,
    /// Explicit strategy list; `None` uses [`function_candidates`].
    pub strategies: Option<Vec<String>>,
    /// `(family, strategy)` pairs skipped without running or recording.
    pub skip: Vec<(FunctionFamily, String)>,
    /// Warm-up and check plus one calibration call, no timed runs.
    pub launch_only: bool,
    /// Timed runs per configuration (`CANDIDATE_RUNS` = 5 by default).
    pub runs: usize,
    /// Alternate timed runs across candidate strategies (enabled on `Cpu` per ADR-0055).
    pub interleave: bool,
    /// Why a fallback target ran in place of the primary one.
    pub fallback_reason: Option<String>,
    /// Records already present in `--out` (`--resume`).
    pub done: Vec<FunctionRecord>,
    /// `--stopped-after S`: run nothing and record missing configurations as stopped after `S` s.
    pub stopped_after: Option<f64>,
}

/// The strategy name of a run at the live degree policy.
pub const POLICY: &str = "policy";

/// Runs `f` with `family` forced to `name` (one of `STRATEGIES`) and returns the strategy
/// actually observed by `record_strategies` for `family`, or an error if no launch of `family`
/// was recorded or launches disagreed on strategy. `policy` is the live policy, whatever the
/// environment sets.
fn under_strategy<R>(
    family: FunctionStrategyFamily,
    name: &str,
    f: impl FnOnce() -> R,
) -> (R, Result<&'static str, String>) {
    let strategy = if name == POLICY {
        StrategyOverride::Policy
    } else {
        let forced = Strategy::ALL.into_iter().find(|s| s.name() == name);
        StrategyOverride::Fixed(forced.unwrap_or_else(|| panic!("unknown strategy {name}")))
    };
    let (result, ran) = record_strategies(|| with_strategy(family, strategy, f));
    let mut observed: Option<Strategy> = None;
    for (fam, strat) in ran {
        if fam != family {
            continue;
        }
        match observed {
            None => observed = Some(strat),
            Some(prev) if prev == strat => {}
            Some(prev) => {
                return (
                    result,
                    Err(format!(
                        "inconsistent recorded strategies for {}: {} vs {}",
                        family.name(),
                        prev.name(),
                        strat.name()
                    )),
                );
            }
        }
    }
    match observed {
        Some(s) => (result, Ok(s.name())),
        None => (
            result,
            Err(format!("no kernel launch recorded for {}", family.name())),
        ),
    }
}

fn fallback_strategy_ran(family: FunctionFamily, requested: &str) -> &'static str {
    if family == FunctionFamily::FunctionAccumulate {
        return "loops";
    }
    Strategy::ALL
        .into_iter()
        .find(|s| s.name() == requested)
        .map_or("loops", Strategy::name)
}

/// Runs the M15 function-evaluation sweep and passes each record to `on_record` as soon as it is
/// measured. Failures become `failed: ...` records rather than aborting the sweep.
///
/// # Errors
///
/// An unknown strategy name, `Scalar::U32`, or non-ascending `sizes`.
pub fn function_sweep(
    client: &Client,
    machine: &Machine,
    options: &FunctionOptions,
    on_record: &mut dyn FnMut(&FunctionRecord),
) -> Result<Vec<FunctionRecord>, String> {
    if let Some(strategies) = &options.strategies
        && let Some(bad) = strategies
            .iter()
            .find(|s| *s != POLICY && !Strategy::ALL.iter().any(|t| t.name() == *s))
    {
        return Err(format!("unknown strategy {bad}"));
    }
    if !options.sizes.is_sorted() {
        return Err("sizes must ascend (compile times land on the smallest)".to_owned());
    }
    if options.scalars.contains(&Scalar::U32) {
        return Err("the function sweep has no u32".to_owned());
    }
    let has_f64 = check_precision::<f64>(client).is_ok();
    let mut records = Vec::new();
    for &cell in &options.cells {
        let degrees = degrees_for_cell(options, cell);
        for degree in degrees {
            for &scalar in &options.scalars {
                if scalar == Scalar::F64 && !has_f64 {
                    eprintln!("function_sweep: f64 skipped: the device has no f64");
                    continue;
                }
                let mut history = History::new();
                for &nominal in &options.sizes {
                    let point = Point {
                        cell,
                        degree,
                        scalar,
                        nominal,
                    };
                    let mut ctx = PointCtx {
                        client,
                        machine,
                        options,
                        point,
                        history: &mut history,
                    };
                    let new = match scalar {
                        Scalar::F32 => ctx.run::<f32>(on_record),
                        Scalar::F64 => ctx.run::<f64>(on_record),
                        Scalar::U32 => unreachable!(),
                    };
                    records.extend(new);
                }
            }
        }
    }
    Ok(records)
}

fn degrees_for_cell(options: &FunctionOptions, cell: CellType) -> Vec<u32> {
    if let Some(explicit) = &options.degrees {
        let mut out = Vec::new();
        for &p in explicit {
            if options.families.iter().any(|f| f.supports_degree(cell, p)) && !out.contains(&p) {
                out.push(p);
            }
        }
        return out;
    }
    let mut out = Vec::new();
    for p in [1u32, 2, 3, 4, 8] {
        if options
            .families
            .iter()
            .any(|f| f.default_degrees(cell).contains(&p))
        {
            out.push(p);
        }
    }
    out
}

#[derive(Clone, Copy, Debug)]
struct Point {
    cell: CellType,
    degree: u32,
    scalar: Scalar,
    nominal: usize,
}

type History = HashMap<(FunctionFamily, String, usize), (usize, f64, String)>;
type Pending = (String, usize, &'static str, Shape, Outcome);

#[derive(Clone, Copy, Debug)]
struct Shape {
    cells: usize,
    points_per_cell: usize,
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct Check {
    error: f64,
    tolerance: f64,
}

impl Check {
    fn passed(self) -> bool {
        self.error <= self.tolerance
    }
}

#[derive(Clone, Debug)]
struct Outcome {
    status: String,
    vector_size_ran: usize,
    units_per_group: u32,
    check: Option<Check>,
    times_s: Vec<f64>,
    median_s: f64,
    calls_per_run: usize,
    calibration_s: f64,
    compile_s: f64,
}

impl Outcome {
    fn failed(message: String) -> Self {
        Self {
            status: format!("failed: {message}"),
            vector_size_ran: 0,
            units_per_group: 0,
            check: None,
            times_s: Vec::new(),
            median_s: 0.0,
            calls_per_run: 0,
            calibration_s: 0.0,
            compile_s: 0.0,
        }
    }
}

type CheckFn<'a> = Box<dyn FnMut(Box<dyn Any>) -> Result<Check, String> + 'a>;

struct Work<'a> {
    shape: Shape,
    reset: Box<dyn FnMut() -> Result<(), String> + 'a>,
    prepare: Box<dyn FnMut() -> Result<(), String> + 'a>,
    run: Box<dyn FnMut() -> Result<Box<dyn Any>, String> + 'a>,
    check: CheckFn<'a>,
}

struct PointCtx<'a> {
    client: &'a Client,
    machine: &'a Machine,
    options: &'a FunctionOptions,
    point: Point,
    history: &'a mut History,
}

impl PointCtx<'_> {
    fn run<F>(&mut self, on_record: &mut dyn FnMut(&FunctionRecord)) -> Vec<FunctionRecord>
    where
        F: Real + FieldScalar<Real = F>,
        Complex<F>: FieldScalar<Real = F>,
    {
        let p = self.point;
        let active: Vec<FunctionFamily> = self
            .options
            .families
            .iter()
            .copied()
            .filter(|f| self.family_selected_here(*f))
            .collect();
        let lagrange: Vec<FunctionFamily> = active
            .iter()
            .copied()
            .filter(|&f| f != FunctionFamily::DofTransform)
            .collect();
        let has_dof_transform = active.contains(&FunctionFamily::DofTransform);

        let mut out = Vec::new();
        if !lagrange.is_empty() {
            match tdim(p.cell) {
                1 => out.extend(self.run_lagrange::<F, D1>(&lagrange, on_record)),
                2 => out.extend(self.run_lagrange::<F, D2>(&lagrange, on_record)),
                _ => out.extend(self.run_lagrange::<F, D3>(&lagrange, on_record)),
            }
        }
        if has_dof_transform {
            out.extend(self.run_dof_transform::<F>(on_record));
        }
        out
    }

    fn family_selected_here(&self, family: FunctionFamily) -> bool {
        let p = self.point;
        match &self.options.degrees {
            Some(_) => family.supports_degree(p.cell, p.degree),
            None => family.default_degrees(p.cell).contains(&p.degree),
        }
    }

    fn strategies(&self, family: FunctionFamily) -> Vec<String> {
        match &self.options.strategies {
            Some(list) => list.clone(),
            None => function_candidates(self.machine.class, family, self.point.degree)
                .into_iter()
                .map(str::to_owned)
                .collect(),
        }
    }

    fn needs_live_work(&self, family: FunctionFamily) -> bool {
        let p = self.point;
        let policy_v = self.policy_vector_size(family.kind(), p.scalar.bytes());
        for s in self.strategies(family) {
            if self.options.skip.contains(&(family, s.clone())) {
                continue;
            }
            if self.done(family, &s, policy_v).is_some() {
                continue;
            }
            let key = (family, s, policy_v);
            if self.carried(&key, is_cpu(self.machine.class)).is_some()
                || self.stopped(&key).is_some()
            {
                continue;
            }
            return true;
        }
        false
    }

    fn fail_all(
        &mut self,
        families: &[FunctionFamily],
        msg: &str,
        on_record: &mut dyn FnMut(&FunctionRecord),
    ) -> Vec<FunctionRecord> {
        let mut out = Vec::new();
        for &fam in families {
            out.extend(self.run_family_records(fam, || Err(msg.to_owned()), on_record));
        }
        out
    }

    fn run_lagrange<F, TD>(
        &mut self,
        families: &[FunctionFamily],
        on_record: &mut dyn FnMut(&FunctionRecord),
    ) -> Vec<FunctionRecord>
    where
        F: Real + FieldScalar<Real = F>,
        Complex<F>: FieldScalar<Real = F>,
        TD: TopoDim + Codim0<TD>,
    {
        if !families.iter().any(|&f| self.needs_live_work(f)) {
            return self.fail_all(families, "unused", on_record);
        }

        let p = self.point;
        let q = points_per_cell(p.cell, p.degree);
        let side = nearest_side((p.nominal / q).max(1), |s| box_cells(p.cell, s));
        let ef = lagrange_element(p.cell, p.degree);

        let setup: Result<_, String> = (|| {
            let host = build_host_box(p.cell, side);
            let mut mesh: Mesh<F, TD, TD> = host.build(self.client).map_err(err_str)?;
            mesh.create_entities_for(&ef, Continuity::Continuous)
                .map_err(err_str)?;
            let rule = QuadRule::for_grid(&mesh, 2 * p.degree).map_err(err_str)?;
            Ok((mesh, rule))
        })();

        let (mesh, rule) = match setup {
            Ok(v) => v,
            Err(e) => return self.fail_all(families, &e, on_record),
        };

        let space = match FunctionSpace::new(&mesh, ef, Continuity::Continuous, &[]) {
            Ok(s) => s,
            Err(e) => return self.fail_all(families, &e.to_string(), on_record),
        };

        let num_cells = mesh.cell_blocks()[0].index_map.num_local();
        let num_dofs = space.index_map().num_local();
        let dim = space.dofmap(0).element.dim();
        let shape = Shape {
            cells: num_cells,
            points_per_cell: q,
        };
        let real_host = deterministic_coeffs(num_dofs, 1);
        let real_buf = match upload_coeffs::<F>(self.client, &real_host) {
            Ok(b) => b,
            Err(e) => return self.fail_all(families, &e, on_record),
        };
        let dofs_host: Rc<Vec<u32>> = match space.dofmap(0).dofs.data.to_host() {
            Ok(d) => Rc::new(d),
            Err(e) => return self.fail_all(families, &e.to_string(), on_record),
        };
        let signs_host: Option<Rc<(usize, Vec<u32>)>> = match &space.dofmap(0).signs {
            Some(s) => match s.data.to_host() {
                Ok(v) => Some(Rc::new((s.stride as usize, v))),
                Err(e) => return self.fail_all(families, &e.to_string(), on_record),
            },
            None => None,
        };

        let mut out = Vec::new();
        for &fam in families {
            let fam_records = match fam {
                FunctionFamily::FunctionGather => {
                    let client = self.client;
                    let space_r = &space;
                    let real_h = &real_host;
                    let dofs_h = dofs_host.clone();
                    let signs_h = signs_host.clone();
                    self.run_family_records(
                        fam,
                        move || {
                            let sampled_cells = sample(num_cells);
                            let ev_out = Rc::new(RefCell::new(
                                BenchEVector::uninit(space_r, 1).map_err(err_str)?,
                            ));
                            let (ev_run, ev_chk) = (ev_out.clone(), ev_out);
                            // Rotate coefficient values in `reset` so stale values in `ev_out`
                            // from an earlier strategy can never pass the bitwise warm-up check.
                            struct GatherInput<F: Real> {
                                epoch: usize,
                                host: Vec<f64>,
                                device: Option<DeviceBuffer<F>>,
                            }
                            let state = Rc::new(RefCell::new(GatherInput::<F> {
                                epoch: 0,
                                host: Vec::new(),
                                device: None,
                            }));
                            let (st1, st2, st3) = (state.clone(), state.clone(), state);
                            Ok(Work {
                                shape,
                                reset: Box::new(move || {
                                    let mut s = st1.borrow_mut();
                                    s.epoch += 1;
                                    let shift = 0.125 * s.epoch as f64;
                                    s.host = real_h.iter().map(|&v| v + shift).collect();
                                    s.device = Some(upload_coeffs::<F>(client, &s.host)?);
                                    Ok(())
                                }),
                                prepare: Box::new(|| Ok(())),
                                run: Box::new(move || {
                                    let s = st2.borrow();
                                    let buf = s.device.as_ref().ok_or("no gather input buffer")?;
                                    let mut ev = ev_run.borrow_mut();
                                    gather_into(space_r, buf, &mut ev).map_err(err_str)?;
                                    Ok(Box::new(()))
                                }),
                                check: Box::new(move |_| {
                                    let ev = ev_chk.borrow();
                                    let s = st3.borrow();
                                    check_gather::<F>(
                                        ev.block(0),
                                        &sampled_cells,
                                        dim,
                                        &dofs_h,
                                        signs_h.as_deref(),
                                        &s.host,
                                    )
                                }),
                            })
                        },
                        on_record,
                    )
                }
                FunctionFamily::FunctionEval => self.run_eval_family::<F, F, TD>(
                    fam,
                    &space,
                    &rule,
                    &real_buf,
                    &real_host,
                    &dofs_host,
                    signs_host.as_deref(),
                    shape,
                    on_record,
                ),
                FunctionFamily::FunctionEvalComplex => {
                    let cx_host = deterministic_coeffs(num_dofs, 2);
                    match upload_coeffs::<F>(self.client, &cx_host) {
                        Ok(cx_buf) => self.run_eval_family::<F, Complex<F>, TD>(
                            fam,
                            &space,
                            &rule,
                            &cx_buf,
                            &cx_host,
                            &dofs_host,
                            signs_host.as_deref(),
                            shape,
                            on_record,
                        ),
                        Err(e) => self.run_family_records(fam, || Err(e.clone()), on_record),
                    }
                }
                FunctionFamily::FunctionAccumulate => {
                    let client = self.client;
                    let space_r = &space;
                    let real_b = &real_buf;
                    let real_h = &real_host;
                    let dofs_h = dofs_host.clone();
                    self.run_family_records(
                        fam,
                        move || {
                            let e_vec = gather(space_r, real_b, 1).map_err(err_str)?;
                            let l_out: Rc<RefCell<Option<DeviceBuffer<F>>>> =
                                Rc::new(RefCell::new(None));
                            let (lo1, lo2, lo3) = (l_out.clone(), l_out.clone(), l_out);
                            let sampled_dofs = sample(num_dofs);
                            let counts = count_dof_multiplicities(&dofs_h, &sampled_dofs);
                            let max_count = counts.iter().copied().max().unwrap_or(1).max(1);
                            Ok(Work {
                                shape,
                                reset: Box::new(|| Ok(())),
                                prepare: Box::new(move || {
                                    *lo1.borrow_mut() = None;
                                    *lo1.borrow_mut() = Some(
                                        DeviceBuffer::<F>::zeros(client, num_dofs)
                                            .map_err(err_str)?,
                                    );
                                    Ok(())
                                }),
                                run: Box::new(move || {
                                    let mut guard = lo2.borrow_mut();
                                    let buf = guard.as_mut().ok_or("no accumulate buffer")?;
                                    accumulate_into(space_r, &e_vec, buf).map_err(err_str)?;
                                    Ok(Box::new(()))
                                }),
                                check: Box::new(move |_| {
                                    let guard = lo3.borrow();
                                    let buf = guard.as_ref().ok_or("no accumulate buffer")?;
                                    let host = buf.to_host().map_err(err_str)?;
                                    let got: Vec<f64> =
                                        sampled_dofs.iter().map(|&d| host[d].widen()).collect();
                                    let want: Vec<f64> = sampled_dofs
                                        .iter()
                                        .zip(&counts)
                                        .map(|(&d, &c)| c as f64 * F::narrow(real_h[d]).widen())
                                        .collect();
                                    Ok(Check {
                                        error: rel_err(&got, &want),
                                        tolerance: tolerance::<F>(max_count as f64),
                                    })
                                }),
                            })
                        },
                        on_record,
                    )
                }
                FunctionFamily::DofTransform => unreachable!(),
            };
            out.extend(fam_records);
        }
        out
    }

    #[allow(clippy::too_many_arguments)]
    fn run_eval_family<F, T, TD>(
        &mut self,
        fam: FunctionFamily,
        space: &FunctionSpace<'_, Mesh<F, TD, TD>>,
        rule: &QuadRule<F, TD>,
        coeffs: &DeviceBuffer<F>,
        coeffs_host: &[f64],
        dofs_host: &[u32],
        signs_host: Option<&(usize, Vec<u32>)>,
        shape: Shape,
        on_record: &mut dyn FnMut(&FunctionRecord),
    ) -> Vec<FunctionRecord>
    where
        F: Real + FieldScalar<Real = F>,
        T: FieldScalar<Real = F>,
        TD: TopoDim + Codim0<TD>,
    {
        self.run_family_records(
            fam,
            move || {
                let eval_bench = Rc::new(
                    EvalBench::new(space, coeffs, T::PARTS, rule, Op::Value).map_err(err_str)?,
                );
                let out_cell: Rc<RefCell<FunctionFields<F>>> =
                    Rc::new(RefCell::new(eval_bench.alloc_output().map_err(err_str)?));
                let (eb1, eb2) = (eval_bench.clone(), eval_bench);
                let (o1, o2, o3) = (out_cell.clone(), out_cell.clone(), out_cell);
                let td_cell = space.grid().cell_blocks()[0].cell;
                let pts = rule.get(td_cell).map_err(err_str)?.points().to_vec();
                let tol = function_tolerance(space, 0, &pts, Op::Value).map_err(err_str)?;
                let el = &space.dofmap(0).element;
                let dim = el.dim();
                let ops = shape
                    .cells
                    .saturating_mul(shape.points_per_cell)
                    .saturating_mul(dim);
                Ok(Work {
                    shape,
                    reset: Box::new(move || {
                        *o1.borrow_mut() = eb1.alloc_zeroed_output().map_err(err_str)?;
                        Ok(())
                    }),
                    prepare: Box::new(|| Ok(())),
                    run: Box::new(move || {
                        eb2.run_into(&mut o2.borrow_mut()).map_err(err_str)?;
                        Ok(Box::new(()))
                    }),
                    check: Box::new(move |_| {
                        let out = o3.borrow();
                        let (got, want) = if ops <= FULL_REF_OPS {
                            let gf = GridFunction::<_, T>::from_coefficients(space, coeffs.share())
                                .map_err(err_str)?;
                            let want =
                                reference_evaluate(&gf, 0, &pts, Op::Value).map_err(err_str)?;
                            let got: Vec<f64> = out
                                .to_host_cell_major(0)
                                .map_err(err_str)?
                                .into_iter()
                                .map(Real::widen)
                                .collect();
                            (got, want)
                        } else {
                            let sampled_cells = sample(shape.cells);
                            let got = sampled_fields(&out, 0, &sampled_cells)?;
                            let want = sampled_identity_reference::<F>(
                                el,
                                &pts,
                                &sampled_cells,
                                dofs_host,
                                signs_host,
                                coeffs_host,
                                T::PARTS,
                            )?;
                            (got, want)
                        };
                        Ok(Check {
                            error: rel_err(&got, &want),
                            tolerance: tol,
                        })
                    }),
                })
            },
            on_record,
        )
    }

    fn run_dof_transform<F>(
        &mut self,
        on_record: &mut dyn FnMut(&FunctionRecord),
    ) -> Vec<FunctionRecord>
    where
        F: Real + FieldScalar<Real = F>,
    {
        let fam = FunctionFamily::DofTransform;
        if !self.needs_live_work(fam) {
            return self.run_family_records(fam, || Err("unused".to_owned()), on_record);
        }
        let p = self.point;
        let q = points_per_cell(p.cell, p.degree);
        let side = nearest_side((p.nominal / q).max(1), |s| box_cells(p.cell, s));
        let ef = ElementFamily {
            family: Family::N1curl,
            degree: p.degree,
            variant: Variant::Legendre,
            map: None,
        };
        let setup: Result<Mesh<F, D3, D3>, String> = (|| {
            let host = with_permuted_vertices(
                &cube_box(Cell3::Tetrahedron, side, 1),
                DOF_TRANSFORM_PERM_SEED,
            );
            let mut mesh: Mesh<F, D3, D3> = host.build(self.client).map_err(err_str)?;
            mesh.create_entities_for(&ef, Continuity::Continuous)
                .map_err(err_str)?;
            Ok(mesh)
        })();
        let mesh = match setup {
            Ok(m) => m,
            Err(e) => return self.run_family_records(fam, || Err(e.clone()), on_record),
        };
        let space = match FunctionSpace::new(&mesh, ef, Continuity::Continuous, &[]) {
            Ok(s) => s,
            Err(e) => return self.run_family_records(fam, || Err(e.to_string()), on_record),
        };
        let num_cells = mesh.cell_blocks()[0].index_map.num_local();
        let shape = Shape {
            cells: num_cells,
            points_per_cell: q,
        };
        let space_r = &space;
        let mesh_r = &mesh;
        self.run_family_records(
            fam,
            move || {
                let num_dofs = space_r.index_map().num_local();
                let coeffs_h = deterministic_coeffs(num_dofs, 1);
                let coeffs = upload_coeffs::<F>(mesh_r.client(), &coeffs_h)?;
                let base_ev = Rc::new(gather(space_r, &coeffs, 1).map_err(err_str)?);
                let sampled_cells = sample(num_cells);
                let el = &space_r.dofmap(0).element;
                let dim = el.dim();
                let base_sample = sampled_evector(base_ev.block(0), &sampled_cells, dim)?;
                let perm_info = mesh_r
                    .permutation_info(0)
                    .ok_or("missing permutation_info")?
                    .to_host()
                    .map_err(err_str)?;
                let (want, scale) =
                    host_dof_transform_sample(el, &perm_info, &sampled_cells, &base_sample)?;
                let tol = tolerance::<F>(scale);
                let scratch: Rc<RefCell<Option<BenchEVector<F>>>> = Rc::new(RefCell::new(None));
                let (s1, s2, s3) = (scratch.clone(), scratch.clone(), scratch);
                let base_p = base_ev.clone();
                Ok(Work {
                    shape,
                    reset: Box::new(|| Ok(())),
                    prepare: Box::new(move || {
                        *s1.borrow_mut() = None;
                        *s1.borrow_mut() = Some(base_p.deep_clone().map_err(err_str)?);
                        Ok(())
                    }),
                    run: Box::new(move || {
                        let mut guard = s2.borrow_mut();
                        let ev = guard.as_mut().ok_or("no DofTransform scratch E-vector")?;
                        dof_transform(space_r, ev).map_err(err_str)?;
                        Ok(Box::new(()))
                    }),
                    check: Box::new(move |_| {
                        let guard = s3.borrow();
                        let ev = guard.as_ref().ok_or("no DofTransform scratch E-vector")?;
                        let got = sampled_evector(ev.block(0), &sampled_cells, dim)?;
                        Ok(Check {
                            error: rel_err(&got, &want),
                            tolerance: tol,
                        })
                    }),
                })
            },
            on_record,
        )
    }

    fn policy_vector_size(&self, kind: KernelKind, bytes: usize) -> usize {
        match &self.options.vector_policy {
            Some(policy) => policy.config(self.machine, kind, bytes).vector_size,
            None => VectorPolicy::for_client(self.client).vector_size(kind, bytes),
        }
    }

    fn run_family_records<'w>(
        &mut self,
        family: FunctionFamily,
        build_work: impl FnOnce() -> Result<Work<'w>, String>,
        on_record: &mut dyn FnMut(&FunctionRecord),
    ) -> Vec<FunctionRecord> {
        let entry = (family.kind(), self.point.scalar.bytes());
        under_policy(
            self.options.vector_policy.as_ref(),
            self.machine,
            entry,
            || self.run_strategies(family, build_work, on_record),
        )
    }

    fn run_strategies<'w>(
        &mut self,
        family: FunctionFamily,
        build_work: impl FnOnce() -> Result<Work<'w>, String>,
        on_record: &mut dyn FnMut(&FunctionRecord),
    ) -> Vec<FunctionRecord> {
        let p = self.point;
        let kind = family.kind();
        let bytes = p.scalar.bytes();
        let policy_v = self.policy_vector_size(kind, bytes);
        let strategies = self.strategies(family);
        let interleave = self.options.interleave && !self.options.launch_only;
        let runs = if interleave { 0 } else { self.options.runs };

        let mut build_work = Some(build_work);
        let mut work: Option<Result<Work<'w>, String>> = None;
        let mut pending: Vec<Pending> = Vec::new();
        let mut out = Vec::new();

        for strategy in strategies {
            if self.options.skip.contains(&(family, strategy.clone())) {
                continue;
            }
            let key = (family, strategy.clone(), policy_v);
            if let Some(r) = self.done(family, &strategy, policy_v) {
                let time = if r.status == "ok" {
                    r.median_s
                } else {
                    r.calibration_s
                };
                self.history
                    .insert(key, (p.nominal, time, r.status.clone()));
                continue;
            }
            let carried = self
                .carried(&key, is_cpu(self.machine.class))
                .or_else(|| self.stopped(&key));
            let (outcome, ran, shape) = match carried {
                Some(outcome) => (outcome, fallback_strategy_ran(family, &strategy), None),
                None => {
                    let w = work.get_or_insert_with(|| build_work.take().expect("build once")());
                    match w {
                        Ok(w) => {
                            let (mut outcome, observed) =
                                under_strategy(family.strategy_family(), &strategy, || {
                                    with_kind_vector_size(
                                        kind,
                                        VectorSizeOverride::Fixed(policy_v),
                                        || self.measure(kind, w, runs),
                                    )
                                });
                            let ran = match observed {
                                Ok(s) => s,
                                Err(e) => {
                                    if outcome.status == "ok" {
                                        outcome.status = format!("failed: {e}");
                                    }
                                    fallback_strategy_ran(family, &strategy)
                                }
                            };
                            (outcome, ran, Some(w.shape))
                        }
                        Err(e) => (
                            Outcome::failed(e.clone()),
                            fallback_strategy_ran(family, &strategy),
                            None,
                        ),
                    }
                }
            };
            let shape = shape.unwrap_or_else(|| self.shape_estimate());
            pending.push((strategy, policy_v, ran, shape, outcome));
            if !interleave {
                let rec = pending.pop().expect("pushed");
                out.push(self.finish(family, policy_v, rec, on_record));
            }
        }
        if interleave && let Some(Ok(w)) = work.as_mut() {
            self.interleaved_runs(family, w, &mut pending);
        }
        for rec in pending {
            out.push(self.finish(family, policy_v, rec, on_record));
        }
        out
    }

    fn interleaved_runs(
        &self,
        family: FunctionFamily,
        work: &mut Work<'_>,
        pending: &mut [Pending],
    ) {
        let kind = family.kind();
        let sf = family.strategy_family();
        for _ in 0..self.options.runs {
            for (strategy, v, ran, _, outcome) in pending.iter_mut() {
                if outcome.status != "ok" || outcome.calls_per_run == 0 {
                    continue;
                }
                let calls = outcome.calls_per_run;
                let (result, observed) = under_strategy(sf, strategy, || {
                    with_kind_vector_size(kind, VectorSizeOverride::Fixed(*v), || {
                        catch_unwind(AssertUnwindSafe(|| timed_run(self.client, work, calls)))
                    })
                });
                match (result, observed) {
                    (Ok(Ok(t)), Ok(obs)) if obs == *ran => outcome.times_s.push(t),
                    (Ok(Ok(_)), Ok(obs)) => {
                        outcome.status = format!(
                            "failed: interleaved strategy for {} changed from {ran} to {obs}",
                            sf.name()
                        );
                    }
                    (Ok(Ok(_)), Err(e)) => outcome.status = format!("failed: {e}"),
                    (Ok(Err(e)), _) => outcome.status = format!("failed: {e}"),
                    (Err(_), _) => outcome.status = "failed: panic in a timed run".to_owned(),
                }
            }
        }
        for (_, _, _, _, outcome) in pending.iter_mut() {
            if outcome.status == "ok" && !outcome.times_s.is_empty() {
                let warmup = outcome.compile_s + outcome.calibration_s;
                outcome.median_s = median(&outcome.times_s);
                outcome.compile_s = (warmup - outcome.median_s).max(0.0);
            }
        }
    }

    fn finish(
        &mut self,
        family: FunctionFamily,
        policy_v: usize,
        (strategy, v, ran, shape, outcome): Pending,
        on_record: &mut dyn FnMut(&FunctionRecord),
    ) -> FunctionRecord {
        let key = (family, strategy.clone(), v);
        let time = if outcome.status == "ok" {
            outcome.median_s
        } else {
            outcome.calibration_s
        };
        self.history
            .insert(key, (self.point.nominal, time, outcome.status.clone()));
        let rec = self.record(family, &strategy, ran, v, policy_v, shape, outcome);
        on_record(&rec);
        rec
    }

    fn carried(&self, key: &(FunctionFamily, String, usize), cpu: bool) -> Option<Outcome> {
        let (n, t, status) = self.history.get(key)?;
        let estimate = t * self.point.nominal as f64 / *n as f64;
        if status.starts_with("too slow") {
            let mut o = Outcome::failed(String::new());
            o.status = status.clone();
            o.calibration_s = estimate;
            Some(o)
        } else if cpu && status == "ok" && estimate > MAX_CALL_S {
            let mut o = Outcome::failed(String::new());
            o.status = "too slow".to_owned();
            o.calibration_s = estimate;
            Some(o)
        } else {
            None
        }
    }

    fn done(
        &self,
        family: FunctionFamily,
        strategy: &str,
        vector_size: usize,
    ) -> Option<&FunctionRecord> {
        let p = self.point;
        let cell = format!("{:?}", p.cell);
        self.options.done.iter().find(|r| {
            r.family == family.name()
                && r.cell == cell
                && r.degree == p.degree
                && r.scalar == p.scalar
                && r.strategy == strategy
                && r.nominal_points == p.nominal
                && r.vector_size == vector_size
                && r.launch_only == self.options.launch_only
        })
    }

    fn stopped(&self, key: &(FunctionFamily, String, usize)) -> Option<Outcome> {
        let limit = self.options.stopped_after?;
        let mut o = Outcome::failed(String::new());
        o.status = stopped_status(self.history.contains_key(key), limit);
        o.calibration_s = limit;
        Some(o)
    }

    fn shape_estimate(&self) -> Shape {
        let p = self.point;
        let q = points_per_cell(p.cell, p.degree);
        Shape {
            cells: (p.nominal / q).max(1),
            points_per_cell: q,
        }
    }

    fn measure(&self, kind: KernelKind, work: &mut Work<'_>, runs: usize) -> Outcome {
        let mut out = Outcome::failed(String::new());
        out.status = "ok".to_owned();
        let result = catch_unwind(AssertUnwindSafe(|| {
            measure_into(
                self.client,
                kind,
                self.options,
                is_cpu(self.machine.class),
                work,
                runs,
                &mut out,
            )
        }));
        match result {
            Ok(Ok(())) => {}
            Ok(Err(e)) => out.status = format!("failed: {e}"),
            Err(panic) => {
                let message = panic
                    .downcast_ref::<String>()
                    .cloned()
                    .or_else(|| panic.downcast_ref::<&str>().map(|s| (*s).to_owned()))
                    .unwrap_or_else(|| "a panic".to_owned());
                out.status = format!("failed: panic: {message}");
            }
        }
        out
    }

    #[allow(clippy::too_many_arguments)]
    fn record(
        &self,
        family: FunctionFamily,
        strategy: &str,
        ran: &str,
        vector_size: usize,
        policy_vector_size: usize,
        shape: Shape,
        outcome: Outcome,
    ) -> FunctionRecord {
        let p = self.point;
        let m = self.machine;
        let bytes = p.scalar.bytes();
        let policy = VectorPolicy::for_client(self.client);
        FunctionRecord {
            backend: m.backend.clone(),
            device: m.device.clone(),
            device_class: m.class,
            target: self.options.target.clone(),
            run_id: self.options.run_id.clone(),
            family: family.name().to_owned(),
            cell: format!("{:?}", p.cell),
            degree: p.degree,
            scalar: p.scalar,
            strategy: strategy.to_owned(),
            strategy_ran: ran.to_owned(),
            nominal_points: p.nominal,
            cells: shape.cells,
            points_per_cell: shape.points_per_cell,
            vector_size,
            vector_size_ran: outcome.vector_size_ran,
            policy_vector_size,
            tile: policy.quad_tile(bytes),
            block_bytes: policy.cpu_block_bytes(family.kind(), bytes),
            units_per_group: outcome.units_per_group,
            status: outcome.status,
            launch_only: self.options.launch_only,
            interleaved: self.options.interleave && !self.options.launch_only,
            check_error: outcome.check.map(|c| c.error),
            check_tolerance: outcome.check.map(|c| c.tolerance),
            times_s: outcome.times_s,
            median_s: outcome.median_s,
            calls_per_run: outcome.calls_per_run,
            calibration_s: outcome.calibration_s,
            compile_s: outcome.compile_s,
            kernel_cache: kernel_cache(m),
            commit: m.commit.clone(),
            profile: profile().to_owned(),
            cores: m.cores.clone(),
            load_width: Some(m.load_width),
            fallback_reason: self.options.fallback_reason.clone(),
            node_load: None,
        }
    }
}

fn measure_into(
    client: &Client,
    kind: KernelKind,
    options: &FunctionOptions,
    cpu: bool,
    work: &mut Work<'_>,
    runs: usize,
    out: &mut Outcome,
) -> Result<(), String> {
    (work.reset)()?;
    (work.prepare)()?;
    sync(client)?;
    let start = Instant::now();
    let (result, plans) = record_plans(|| -> Result<Box<dyn Any>, String> {
        let o = (work.run)()?;
        sync(client)?;
        Ok(o)
    });
    let warmup = start.elapsed().as_secs_f64();
    let output = result?;
    if plans.is_empty() {
        return Err(format!("the warm-up made no {kind:?} plan"));
    }
    if let Some((other, _)) = plans.iter().find(|(k, _)| *k != kind) {
        return Err(format!(
            "the warm-up launched unexpected kernel {other:?} instead of {kind:?}"
        ));
    }
    out.vector_size_ran = plans.iter().map(|(_, p)| p.vector_size).max().unwrap_or(1);
    out.units_per_group = plans
        .iter()
        .map(|(_, p)| p.units_per_group)
        .max()
        .unwrap_or(1);
    let check = (work.check)(output)?;
    out.check = Some(check);
    if !check.passed() {
        return Err(format!(
            "check: relative error {:e} > {:e}",
            check.error, check.tolerance
        ));
    }
    let first = timed_call(client, work)?.as_secs_f64();
    out.calibration_s = first;
    out.median_s = first;
    out.calls_per_run = 1;
    out.compile_s = (warmup - first).max(0.0);
    if options.launch_only {
        return Ok(());
    }
    if out.compile_s > MAX_COMPILE_S {
        out.status = "too slow to compile".to_owned();
        return Ok(());
    }
    if cpu && first > MAX_CALL_S {
        out.status = "too slow".to_owned();
        return Ok(());
    }
    let calibration = calibrate_steady(first, |k| timed_run(client, work, k))?;
    out.calibration_s = calibration;
    out.median_s = calibration;
    out.compile_s = (warmup - calibration).max(0.0);
    let calls = calls_per_run(Duration::from_secs_f64(calibration));
    out.calls_per_run = calls;
    for _ in 0..runs {
        out.times_s.push(timed_run(client, work, calls)?);
    }
    if !out.times_s.is_empty() {
        out.median_s = median(&out.times_s);
        out.compile_s = (warmup - out.median_s).max(0.0);
    }
    Ok(())
}

/// Refines a single post-check calibration call (`first`, in seconds) into a steady-state per-call
/// estimate so `calls_per_run(calibration)` produces timed runs near [`MIN_RUN`] (ADR-0018) even
/// when the first post-check call hits cold caches or idle CPU clocks.
fn calibrate_steady<E>(
    first: f64,
    mut run_batch: impl FnMut(usize) -> Result<f64, E>,
) -> Result<f64, E> {
    let min_run_s = MIN_RUN.as_secs_f64();
    let mut calibration = first;
    if calibration < 5.0 * min_run_s {
        for _ in 0..4 {
            let k = calls_per_run(Duration::from_secs_f64(calibration)).max(2);
            let steady = run_batch(k)?;
            calibration = calibration.min(steady);
            if steady * k as f64 >= min_run_s * 0.9 || k >= MAX_CALLS_PER_RUN {
                break;
            }
        }
    }
    Ok(calibration)
}

fn timed_run(client: &Client, work: &mut Work<'_>, calls: usize) -> Result<f64, String> {
    let mut run = Duration::ZERO;
    for _ in 0..calls {
        run += timed_call(client, work)?;
    }
    Ok(run.as_secs_f64() / calls as f64)
}

fn timed_call(client: &Client, work: &mut Work<'_>) -> Result<Duration, String> {
    (work.prepare)()?;
    sync(client)?;
    let start = Instant::now();
    let out = (work.run)()?;
    sync(client)?;
    let elapsed = start.elapsed();
    drop(out);
    Ok(elapsed)
}

fn kernel_cache(machine: &Machine) -> String {
    if std::env::var("CUDA_CACHE_DISABLE").is_ok_and(|v| v == "1") {
        "disabled".to_owned()
    } else {
        machine.kernel_cache.clone()
    }
}

fn err_str(e: impl core::fmt::Display) -> String {
    e.to_string()
}

fn lagrange_element(cell: CellType, degree: u32) -> ElementFamily {
    let variant = if cell == CellType::Pyramid {
        Variant::Nodal(NodeFamily::Equispaced)
    } else {
        Variant::Nodal(NodeFamily::Gll)
    };
    ElementFamily {
        family: Family::Lagrange,
        degree,
        variant,
        map: None,
    }
}

fn build_host_box(cell: CellType, side: usize) -> tetraloma_testing::HostMesh {
    match cell {
        CellType::Interval => interval_box(side, 1),
        CellType::Triangle => square_box(Cell2::Triangle, side, 1),
        CellType::Quadrilateral => square_box(Cell2::Quadrilateral, side, 1),
        CellType::Tetrahedron => cube_box(Cell3::Tetrahedron, side, 1),
        CellType::Hexahedron => cube_box(Cell3::Hexahedron, side, 1),
        CellType::Prism => cube_box(Cell3::Prism, side, 1),
        _ => cube_box(Cell3::Pyramid, side, 1),
    }
}

fn deterministic_coeffs(num_dofs: usize, parts: usize) -> Vec<f64> {
    (0..num_dofs * parts)
        .map(|i| 1.0 + ((i.wrapping_mul(2_654_435_761) >> 22) & 1023) as f64 / 1024.0)
        .collect()
}

fn upload_coeffs<F: Real>(client: &Client, host: &[f64]) -> Result<DeviceBuffer<F>, String> {
    let narrowed: Vec<F> = host.iter().map(|&v| F::narrow(v)).collect();
    DeviceBuffer::from_host(client, &narrowed).map_err(err_str)
}

fn sampled_evector<F: Real>(
    chunks: &[QuadChunk<F>],
    cells: &[usize],
    dim: usize,
) -> Result<Vec<f64>, String> {
    let mut out = Vec::with_capacity(cells.len() * dim);
    for ch in chunks {
        let range = ch.first_cell..ch.first_cell + ch.num_cells;
        let here: Vec<usize> = cells
            .iter()
            .copied()
            .filter(|c| range.contains(c))
            .collect();
        if here.is_empty() {
            continue;
        }
        let data = ch.data.to_host().map_err(err_str)?;
        let stride = ch.num_cells.next_multiple_of(VECTOR_PAD);
        for c in here {
            let local = c - ch.first_cell;
            for k in 0..dim {
                out.push(data[k * stride + local].widen());
            }
        }
    }
    if out.len() != cells.len() * dim {
        return Err(format!(
            "evector sample: {} of {} values",
            out.len(),
            cells.len() * dim
        ));
    }
    Ok(out)
}

fn check_gather<F: Real>(
    chunks: &[QuadChunk<F>],
    cells: &[usize],
    dim: usize,
    dofs: &[u32],
    signs: Option<&(usize, Vec<u32>)>,
    coeffs_host: &[f64],
) -> Result<Check, String> {
    let got = sampled_evector(chunks, cells, dim)?;
    let mut want = Vec::with_capacity(got.len());
    for &c in cells {
        for k in 0..dim {
            let d = dofs[c * dim + k] as usize;
            let neg = signs.is_some_and(|(st, w)| (w[c * st + k / 32] >> (k % 32)) & 1 != 0);
            let raw = F::narrow(coeffs_host[d]).widen();
            want.push(if neg { -raw } else { raw });
        }
    }
    let exact = got
        .iter()
        .zip(&want)
        .all(|(a, b)| a.to_bits() == b.to_bits());
    let error = if exact {
        0.0
    } else {
        rel_err(&got, &want).max(f64::MIN_POSITIVE)
    };
    Ok(Check {
        error,
        tolerance: 0.0,
    })
}

fn sampled_fields<F: Real>(
    fields: &FunctionFields<F>,
    block: usize,
    cells: &[usize],
) -> Result<Vec<f64>, String> {
    let (tile, nq, comps) = (fields.tile(), fields.num_points(block), fields.components());
    let mut out = Vec::with_capacity(cells.len() * nq * comps);
    for ch in fields.block(block) {
        let range = ch.first_cell..ch.first_cell + ch.num_cells;
        let here: Vec<usize> = cells
            .iter()
            .copied()
            .filter(|c| range.contains(c))
            .collect();
        if here.is_empty() {
            continue;
        }
        let data = ch.data.to_host().map_err(err_str)?;
        for cell in here {
            let c = cell - ch.first_cell;
            for q in 0..nq {
                for comp in 0..comps {
                    let idx = ((c / tile) * nq * comps + q * comps + comp) * tile + c % tile;
                    out.push(data[idx].widen());
                }
            }
        }
    }
    if out.len() != cells.len() * nq * comps {
        return Err(format!(
            "fields sample: {} of {} values",
            out.len(),
            cells.len() * nq * comps
        ));
    }
    Ok(out)
}

/// Host `f64` reference for sampled cells of `MapType::Identity` `Op::Value` evaluation
/// (scalar continuous Lagrange), avoiding full-mesh host evaluation above [`FULL_REF_OPS`].
fn sampled_identity_reference<F: Real>(
    el: &Element,
    points: &[f64],
    cells: &[usize],
    dofs: &[u32],
    signs: Option<&(usize, Vec<u32>)>,
    coeffs_host: &[f64],
    parts: usize,
) -> Result<Vec<f64>, String> {
    if el.map_type() != MapType::Identity {
        return Err(format!(
            "sampled_identity_reference requires MapType::Identity, got {:?}",
            el.map_type()
        ));
    }
    let tab = el.tabulate(points, 0).map_err(err_str)?;
    let (dim, nq) = (el.dim(), tab.num_points);
    let mut out = Vec::with_capacity(cells.len() * nq * parts);
    let mut e_local = vec![0.0f64; dim * parts];
    for &c in cells {
        for k in 0..dim {
            let d = dofs[c * dim + k] as usize;
            let sign = if signs.is_some_and(|(st, w)| (w[c * st + k / 32] >> (k % 32)) & 1 != 0) {
                -1.0
            } else {
                1.0
            };
            for part in 0..parts {
                e_local[k * parts + part] = sign * F::narrow(coeffs_host[d * parts + part]).widen();
            }
        }
        for q in 0..nq {
            let base = q * dim * tab.value_size;
            for part in 0..parts {
                let sum: f64 = (0..dim)
                    .map(|k| e_local[k * parts + part] * tab.values[base + k * tab.value_size])
                    .sum();
                out.push(sum);
            }
        }
    }
    Ok(out)
}

fn count_dof_multiplicities(dofs: &[u32], sampled_dofs: &[usize]) -> Vec<usize> {
    let mut pos: HashMap<u32, usize> = HashMap::with_capacity(sampled_dofs.len());
    for (idx, &d) in sampled_dofs.iter().enumerate() {
        pos.insert(d as u32, idx);
    }
    let mut counts = vec![0usize; sampled_dofs.len()];
    for &d in dofs {
        if let Some(&idx) = pos.get(&d) {
            counts[idx] += 1;
        }
    }
    counts
}

fn left_mul_bt(bt: &BaseTransformation, m: &[f64], k: usize) -> Vec<f64> {
    let mut out = vec![0.0; k * k];
    match bt {
        BaseTransformation::SignedPermutation { perm, negate } => {
            for i in 0..k {
                let (src, s) = (perm[i] as usize, if negate[i] { -1.0 } else { 1.0 });
                for j in 0..k {
                    out[i * k + j] = s * m[src * k + j];
                }
            }
        }
        BaseTransformation::Dense { matrix, .. } => {
            for i in 0..k {
                for j in 0..k {
                    out[i * k + j] = (0..k).map(|l| matrix[i * k + l] * m[l * k + j]).sum();
                }
            }
        }
    }
    out
}

fn host_dof_transform_sample(
    el: &Element,
    perm_info: &[u32],
    cells: &[usize],
    base_sample: &[f64],
) -> Result<(Vec<f64>, f64), String> {
    let dim = el.dim();
    let k_face = el.entity_dofs(2, 0).len();
    let bt_s = el.base_transformation(CellType::Triangle, Generator::Reflection);
    let bt_r = el.base_transformation(CellType::Triangle, Generator::Rotation);
    let mut mats = Vec::with_capacity(8);
    let mut max_row_l1 = 1.0f64;
    for field in 0..8u32 {
        let (rot, refl) = (field & 3, (field >> 2) & 1 != 0);
        let mut m: Vec<f64> = (0..k_face * k_face)
            .map(|idx| {
                if idx / k_face == idx % k_face {
                    1.0
                } else {
                    0.0
                }
            })
            .collect();
        if rot < 3 {
            if refl && let Some(bs) = bt_s {
                m = left_mul_bt(bs, &m, k_face);
            }
            if let Some(br) = bt_r {
                for _ in 0..rot {
                    m = left_mul_bt(br, &m, k_face);
                }
            }
        }
        for i in 0..k_face {
            let l1: f64 = (0..k_face).map(|j| m[i * k_face + j].abs()).sum();
            max_row_l1 = max_row_l1.max(l1);
        }
        mats.push(m);
    }
    let face_slots: Vec<&[usize]> = (0..4).map(|f| el.entity_dofs(2, f)).collect();
    let mut out = base_sample.to_vec();
    let mut tmp = vec![0.0f64; k_face];
    for (ci, &c) in cells.iter().enumerate() {
        let row = &mut out[ci * dim..(ci + 1) * dim];
        let info = perm_info[c];
        for (f, slots) in face_slots.iter().enumerate() {
            let orient = ((info >> (6 + 3 * f as u32)) & 7) as usize;
            let mat = &mats[orient];
            for (i, &s) in slots.iter().enumerate() {
                tmp[i] = row[s];
            }
            for (i, &s) in slots.iter().enumerate() {
                row[s] = (0..k_face).map(|j| mat[i * k_face + j] * tmp[j]).sum();
            }
        }
    }
    Ok((out, max_row_l1))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::families::degree::CELLS;
    use crate::record::FUNCTION_FAMILIES;

    #[test]
    fn family_names_candidates_and_degrees_match_protocol() {
        let names: Vec<&str> = FunctionFamily::ALL.iter().map(|f| f.name()).collect();
        assert_eq!(names, FUNCTION_FAMILIES);
        for f in FunctionFamily::ALL {
            assert_eq!(FunctionFamily::named(&f.name().to_lowercase()), Some(f));
        }
        assert_eq!(FunctionFamily::named("Points"), None);
        assert_eq!(default_sizes(DeviceClass::Cpu), [1_000_000]);
        assert_eq!(default_sizes(DeviceClass::Gpu), [1_000_000, 10_000_000]);

        for cell in CELLS {
            assert_eq!(
                FunctionFamily::DofTransform.applies_to(cell),
                cell == CellType::Tetrahedron
            );
            let eval_degs = FunctionFamily::FunctionEval.default_degrees(cell);
            assert_eq!(
                eval_degs,
                if cell == CellType::Pyramid {
                    &[1, 3][..]
                } else {
                    &[1, 4, 8][..]
                }
            );
        }
        assert_eq!(
            FunctionFamily::DofTransform.default_degrees(CellType::Tetrahedron),
            &[2, 4, 8]
        );
        assert_eq!(
            function_candidates(DeviceClass::Cpu, FunctionFamily::FunctionEval, 4),
            ["direct", "loops"]
        );
        assert_eq!(
            function_candidates(DeviceClass::Cpu, FunctionFamily::FunctionEval, 8),
            ["loops"]
        );
        assert_eq!(
            function_candidates(DeviceClass::Gpu, FunctionFamily::FunctionEval, 4),
            ["direct", "loops", "shared", "cooperative"]
        );
        assert_eq!(
            function_candidates(DeviceClass::Gpu, FunctionFamily::FunctionEval, 8),
            ["loops", "shared", "cooperative"]
        );
        assert_eq!(
            function_candidates(DeviceClass::Gpu, FunctionFamily::DofTransform, 2),
            ["direct", "loops", "shared"]
        );
        assert_eq!(
            function_candidates(DeviceClass::Gpu, FunctionFamily::DofTransform, 8),
            ["loops", "shared"]
        );
        assert_eq!(
            function_candidates(DeviceClass::Gpu, FunctionFamily::FunctionAccumulate, 1),
            ["loops"]
        );
    }

    #[test]
    fn smoke_function_sweep_covers_all_five_families_and_resume() {
        let _guard = crate::device_test_lock();
        let client = tetraloma_testing::test_client();
        let machine = Machine::new(&client);
        let has_f64 = check_precision::<f64>(&client).is_ok();
        let scalars = if has_f64 {
            vec![Scalar::F32, Scalar::F64]
        } else {
            vec![Scalar::F32]
        };
        let base_opts = FunctionOptions {
            vector_policy: None,
            target: "test".to_owned(),
            run_id: "smoke".to_owned(),
            families: FunctionFamily::ALL.to_vec(),
            cells: vec![CellType::Triangle, CellType::Tetrahedron],
            degrees: Some(vec![1, 2]),
            scalars: scalars.clone(),
            sizes: vec![200],
            strategies: None,
            skip: Vec::new(),
            launch_only: false,
            runs: 2,
            interleave: is_cpu(machine.class),
            fallback_reason: None,
            done: Vec::new(),
            stopped_after: None,
        };
        // Restrict to Triangle p=1 (4 Lagrange families) and Tetrahedron p=2 (DofTransform only)
        // via two quick passes to keep the unit test fast.
        let tri_opts = FunctionOptions {
            vector_policy: None,
            cells: vec![CellType::Triangle],
            degrees: Some(vec![1]),
            ..base_opts.clone()
        };
        let tri_records = function_sweep(&client, &machine, &tri_opts, &mut |_| ()).unwrap();
        assert!(!tri_records.is_empty());
        for &sc in &scalars {
            for f in [
                FunctionFamily::FunctionGather,
                FunctionFamily::FunctionEval,
                FunctionFamily::FunctionEvalComplex,
                FunctionFamily::FunctionAccumulate,
            ] {
                let want_cands = function_candidates(machine.class, f, 1);
                let got: Vec<_> = tri_records
                    .iter()
                    .filter(|r| r.family == f.name() && r.scalar == sc)
                    .collect();
                assert_eq!(got.len(), want_cands.len(), "{f:?} {sc:?}");
                for r in got {
                    assert_eq!(r.status, "ok", "{r:?}");
                    assert_eq!(r.times_s.len(), 2);
                    assert_eq!(r.interleaved, is_cpu(machine.class));
                    assert!(r.median_s > 0.0);
                    if client.is_native_cpu() {
                        assert_eq!(r.strategy_ran, "loops");
                    } else {
                        assert_eq!(r.strategy_ran, r.strategy);
                    }
                }
            }
        }
        assert!(
            tri_records.iter().all(|r| r.family != "DofTransform"),
            "DofTransform does not apply to Triangle"
        );

        // Resume skips already-completed records; stopped_after marks missing ones.
        let resumed = FunctionOptions {
            vector_policy: None,
            done: tri_records.clone(),
            ..tri_opts.clone()
        };
        assert!(
            function_sweep(&client, &machine, &resumed, &mut |_| ())
                .unwrap()
                .is_empty()
        );
        let stopped = FunctionOptions {
            vector_policy: None,
            done: tri_records[..1].to_vec(),
            stopped_after: Some(60.0),
            ..tri_opts
        };
        let stopped_recs = function_sweep(&client, &machine, &stopped, &mut |_| ()).unwrap();
        assert_eq!(stopped_recs.len(), tri_records.len() - 1);
        assert!(
            stopped_recs
                .iter()
                .all(|r| r.status == "too slow to compile (process stopped after 60 s)")
        );

        // DofTransform on Tetrahedron p=2 (f32 and f64 where supported).
        let tet_opts = FunctionOptions {
            vector_policy: None,
            families: vec![FunctionFamily::DofTransform],
            cells: vec![CellType::Tetrahedron],
            degrees: Some(vec![2]),
            ..base_opts
        };
        let tet_records = function_sweep(&client, &machine, &tet_opts, &mut |_| ()).unwrap();
        let want_dof = function_candidates(machine.class, FunctionFamily::DofTransform, 2);
        assert_eq!(tet_records.len(), want_dof.len() * scalars.len());
        for r in &tet_records {
            assert_eq!(r.status, "ok", "{r:?}");
            assert_eq!(r.family, "DofTransform");
            assert_eq!(r.cell, "Tetrahedron");
            assert_eq!(r.degree, 2);
            let ran = if client.is_native_cpu() {
                "loops"
            } else {
                r.strategy.as_str()
            };
            assert_eq!(r.strategy_ran, ran);
        }
    }

    #[test]
    fn sampled_identity_reference_matches_full_reference_evaluate() {
        let _guard = crate::device_test_lock();
        let client = tetraloma_testing::test_client();
        for (cell, degree, side) in [
            (CellType::Triangle, 1u32, 2usize),
            (CellType::Pyramid, 1, 2),
            (CellType::Pyramid, 3, 1),
            (CellType::Hexahedron, 4, 2),
            (CellType::Hexahedron, 8, 1),
        ] {
            let ef = lagrange_element(cell, degree);
            let host = build_host_box(cell, side);
            if cell == CellType::Triangle {
                check_sampled_ref::<f32, D2>(&client, &host, ef, degree);
                if check_precision::<f64>(&client).is_ok() {
                    check_sampled_ref::<f64, D2>(&client, &host, ef, degree);
                }
            } else {
                check_sampled_ref::<f32, D3>(&client, &host, ef, degree);
                if check_precision::<f64>(&client).is_ok() {
                    check_sampled_ref::<f64, D3>(&client, &host, ef, degree);
                }
            }
        }
    }

    fn check_sampled_ref<F, TD>(
        client: &Client,
        host: &tetraloma_testing::HostMesh,
        ef: ElementFamily,
        degree: u32,
    ) where
        F: Real + FieldScalar<Real = F>,
        Complex<F>: FieldScalar<Real = F>,
        TD: TopoDim + Codim0<TD>,
    {
        let mut mesh: Mesh<F, TD, TD> = host.build(client).unwrap();
        mesh.create_entities_for(&ef, Continuity::Continuous)
            .unwrap();
        let space = FunctionSpace::new(&mesh, ef, Continuity::Continuous, &[]).unwrap();
        let rule = QuadRule::for_grid(&mesh, 2 * degree).unwrap();
        let td_cell = mesh.cell_blocks()[0].cell;
        let pts = rule.get(td_cell).unwrap().points();
        let num_cells = mesh.cell_blocks()[0].index_map.num_local();
        let num_dofs = space.index_map().num_local();
        let dofs_host = space.dofmap(0).dofs.data.to_host().unwrap();
        let el = &space.dofmap(0).element;
        let all_cells: Vec<usize> = (0..num_cells).collect();

        // Real: sampled_identity_reference == reference_evaluate and sampled_fields == to_host_cell_major.
        let r_host = deterministic_coeffs(num_dofs, 1);
        let r_buf = upload_coeffs::<F>(client, &r_host).unwrap();
        let gf_r = GridFunction::<_, F>::from_coefficients(&space, r_buf).unwrap();
        let full_r = reference_evaluate(&gf_r, 0, pts, Op::Value).unwrap();
        let samp_r =
            sampled_identity_reference::<F>(el, pts, &all_cells, &dofs_host, None, &r_host, 1)
                .unwrap();
        assert!(rel_err(&samp_r, &full_r) <= 1e-14);
        let dev_r = gf_r.evaluate(&rule, Op::Value).unwrap();
        let flat_r: Vec<f64> = dev_r
            .to_host_cell_major(0)
            .unwrap()
            .into_iter()
            .map(Real::widen)
            .collect();
        let samp_dev_r = sampled_fields(&dev_r, 0, &all_cells).unwrap();
        assert_eq!(
            samp_dev_r.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            flat_r.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
        );

        // Complex: same checks for 2-part interleaved fields.
        let c_host = deterministic_coeffs(num_dofs, 2);
        let c_buf = upload_coeffs::<F>(client, &c_host).unwrap();
        let gf_c = GridFunction::<_, Complex<F>>::from_coefficients(&space, c_buf).unwrap();
        let full_c = reference_evaluate(&gf_c, 0, pts, Op::Value).unwrap();
        let samp_c =
            sampled_identity_reference::<F>(el, pts, &all_cells, &dofs_host, None, &c_host, 2)
                .unwrap();
        assert!(rel_err(&samp_c, &full_c) <= 1e-14);
        let dev_c = gf_c.evaluate(&rule, Op::Value).unwrap();
        let flat_c: Vec<f64> = dev_c
            .to_host_cell_major(0)
            .unwrap()
            .into_iter()
            .map(Real::widen)
            .collect();
        let samp_dev_c = sampled_fields(&dev_c, 0, &all_cells).unwrap();
        assert_eq!(
            samp_dev_c.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            flat_c.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
        );
    }

    #[test]
    fn calibrate_steady_recovers_from_cold_post_check_spike() {
        // Cold first call (7.72 ms) vs steady-state 46.8 us (165x faster): should converge to
        // steady state so calls_per_run produces ~20 ms runs.
        let mut batches = Vec::new();
        let cal = calibrate_steady::<()>(7.72e-3, |k| {
            batches.push(k);
            Ok(46.8e-6)
        })
        .unwrap();
        assert!((cal - 46.8e-6).abs() < 1e-12);
        let k = calls_per_run(Duration::from_secs_f64(cal));
        assert!(k as f64 * 46.8e-6 >= MIN_RUN.as_secs_f64());
        assert_eq!(batches, vec![3, k]);

        // Slightly cold 21.4 ms call vs 14.2 ms steady state still gets refined to k = 2.
        let cal2 = calibrate_steady::<()>(21.4e-3, |_| Ok(14.2e-3)).unwrap();
        assert!((cal2 - 14.2e-3).abs() < 1e-12);
        assert_eq!(calls_per_run(Duration::from_secs_f64(cal2)), 2);

        // Slow calls (>= 5 * MIN_RUN = 100 ms) skip extra calibration batches.
        let mut ran = false;
        let cal3 = calibrate_steady::<()>(0.15, |_| {
            ran = true;
            Ok(0.15)
        })
        .unwrap();
        assert!(!ran);
        assert!((cal3 - 0.15).abs() < 1e-12);
    }

    #[test]
    fn under_strategy_requires_recorded_launch_evidence() {
        // No launch recorded -> Err (must not fabricate forced strategy or `loops`).
        let ((), err_eval) = under_strategy(FunctionStrategyFamily::FunctionEval, "direct", || ());
        assert!(
            err_eval
                .as_ref()
                .is_err_and(|m| m.contains("no kernel launch recorded")),
            "expected missing launch error, got {err_eval:?}"
        );
        let ((), err_acc) =
            under_strategy(FunctionStrategyFamily::FunctionAccumulate, "loops", || ());
        assert!(
            err_acc
                .as_ref()
                .is_err_and(|m| m.contains("no kernel launch recorded")),
            "expected missing launch error for FunctionAccumulate, got {err_acc:?}"
        );

        // Real launches of FunctionGather, FunctionAccumulate, and conflicting FunctionEval.
        let _guard = crate::device_test_lock();
        let client = tetraloma_testing::test_client();
        let host = build_host_box(CellType::Triangle, 2);
        let ef = lagrange_element(CellType::Triangle, 1);
        let mut mesh: Mesh<f32, D2, D2> = host.build(&client).unwrap();
        mesh.create_entities_for(&ef, Continuity::Continuous)
            .unwrap();
        let space = FunctionSpace::new(&mesh, ef, Continuity::Continuous, &[]).unwrap();
        let coeffs = upload_coeffs::<f32>(
            &client,
            &deterministic_coeffs(space.index_map().num_local(), 1),
        )
        .unwrap();
        let (ev, obs_g) = under_strategy(FunctionStrategyFamily::FunctionGather, "direct", || {
            gather(&space, &coeffs, 1).unwrap()
        });
        // The native CPU backend has one strategy, `loops`.
        let native = client.is_native_cpu();
        let direct = if native { "loops" } else { "direct" };
        assert_eq!(obs_g.as_deref(), Ok(direct));
        let mut out = DeviceBuffer::<f32>::zeros(&client, space.index_map().num_local()).unwrap();
        let ((), obs_a) =
            under_strategy(FunctionStrategyFamily::FunctionAccumulate, "direct", || {
                accumulate_into(&space, &ev, &mut out).unwrap();
            });
        // Direct does not apply to FunctionAccumulate, so observed launch is `loops`.
        assert_eq!(obs_a.as_deref(), Ok("loops"));

        // Divergent launches within one `under_strategy` scope fail instead of taking `.last()`.
        let rule = QuadRule::for_grid(&mesh, 2).unwrap();
        let gf = GridFunction::<_, f32>::from_coefficients(&space, coeffs).unwrap();
        let ((), err_mix) = under_strategy(FunctionStrategyFamily::FunctionEval, "direct", || {
            let _ = gf.evaluate(&rule, Op::Value).unwrap();
            with_strategy(
                FunctionStrategyFamily::FunctionEval,
                StrategyOverride::Fixed(Strategy::Loops),
                || {
                    let _ = gf.evaluate(&rule, Op::Value).unwrap();
                },
            );
        });
        if native {
            assert_eq!(err_mix.as_deref(), Ok("loops"));
        } else {
            assert!(
                err_mix
                    .as_ref()
                    .is_err_and(|m| m.contains("inconsistent recorded strategies")),
                "expected inconsistent strategy error, got {err_mix:?}"
            );
        }
    }
}
