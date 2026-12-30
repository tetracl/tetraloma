// Design: section 29 ("Degree policy"); ADR-0071, ADR-0087.
//! Degree policy and strategy selection for `tetraloma-function` kernel families.

use std::collections::HashMap;
use std::sync::OnceLock;

use tetraloma_device::Client;
use tetraloma_device::DeviceClass;
use tetraloma_dims::CellType;
use tetraloma_geometry::policy::{
    Strategy, StrategyOverride, parse_policy_table, parse_strategy_env,
};
use tetraloma_topology::Result;

/// All seven cell types supported by general function kernel families.
const ALL_CELLS: [CellType; 7] = [
    CellType::Interval,
    CellType::Triangle,
    CellType::Quadrilateral,
    CellType::Tetrahedron,
    CellType::Hexahedron,
    CellType::Prism,
    CellType::Pyramid,
];

/// Environment variable overriding `tetraloma-function/degree-policy.toml`.
pub(crate) const STRATEGY_VAR: &str = "TETRALOMA_FUNCTION_STRATEGY";

/// Kernel families governed by `tetraloma-function/degree-policy.toml`.
///
/// Not part of the stable API.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum FunctionStrategyFamily {
    /// L → E gather with folded signed permutations.
    FunctionGather,
    /// Dense tetrahedral face DOF transformations (`p >= 2`).
    DofTransform,
    /// Real evaluation and basis integration (`PARTS = 1`).
    FunctionEval,
    /// Complex evaluation and basis integration (`PARTS = 2`).
    FunctionEvalComplex,
    /// Fixed-order E → L accumulation.
    FunctionAccumulate,
    /// Interpolation kernels.
    Interpolate,
}

impl FunctionStrategyFamily {
    /// Every family, in the order of `degree-policy.toml`.
    pub const ALL: [FunctionStrategyFamily; 6] = [
        FunctionStrategyFamily::FunctionGather,
        FunctionStrategyFamily::DofTransform,
        FunctionStrategyFamily::FunctionEval,
        FunctionStrategyFamily::FunctionEvalComplex,
        FunctionStrategyFamily::FunctionAccumulate,
        FunctionStrategyFamily::Interpolate,
    ];

    /// Table key in `degree-policy.toml` (accepted case-insensitively in
    /// `TETRALOMA_FUNCTION_STRATEGY`).
    pub fn name(self) -> &'static str {
        match self {
            FunctionStrategyFamily::FunctionGather => "FunctionGather",
            FunctionStrategyFamily::DofTransform => "DofTransform",
            FunctionStrategyFamily::FunctionEval => "FunctionEval",
            FunctionStrategyFamily::FunctionEvalComplex => "FunctionEvalComplex",
            FunctionStrategyFamily::FunctionAccumulate => "FunctionAccumulate",
            FunctionStrategyFamily::Interpolate => "Interpolate",
        }
    }

    /// Cell types covered by this family in `degree-policy.toml`.
    pub fn cells(self) -> &'static [CellType] {
        match self {
            FunctionStrategyFamily::DofTransform => &[CellType::Tetrahedron],
            _ => &ALL_CELLS,
        }
    }
}

/// Compiled-in degree policy table.
pub(crate) const POLICY_TOML: &str = include_str!("../degree-policy.toml");

type PolicyKey = (FunctionStrategyFamily, CellType, DeviceClass, usize);

#[derive(Debug)]
struct DegreePolicy {
    ranges: HashMap<PolicyKey, Vec<(u32, Strategy)>>,
}

impl DegreePolicy {
    fn get() -> &'static DegreePolicy {
        static POLICY: OnceLock<DegreePolicy> = OnceLock::new();
        POLICY.get_or_init(|| {
            DegreePolicy::parse(POLICY_TOML)
                .unwrap_or_else(|e| panic!("tetraloma-function/degree-policy.toml: {e}"))
        })
    }

    fn parse(text: &str) -> std::result::Result<DegreePolicy, String> {
        let families: Vec<_> = FunctionStrategyFamily::ALL
            .into_iter()
            .map(|f| (f, f.name(), f.cells()))
            .collect();
        let ranges = parse_policy_table(text, &families)?;
        Ok(DegreePolicy { ranges })
    }

    fn strategy(
        &self,
        family: FunctionStrategyFamily,
        cell: CellType,
        class: DeviceClass,
        elem_bytes: usize,
        degree: u32,
    ) -> Option<Strategy> {
        // Degree 0 (DG0) uses the first range, which always starts at 1.
        let p = degree.max(1);
        self.ranges
            .get(&(family, cell, class, elem_bytes))?
            .iter()
            .rev()
            .find(|(first, _)| *first <= p)
            .map(|(_, s)| *s)
    }
}

fn parse_env(
    value: &str,
) -> std::result::Result<HashMap<FunctionStrategyFamily, StrategyOverride>, String> {
    let families: Vec<_> = FunctionStrategyFamily::ALL
        .into_iter()
        .map(|f| (f, f.name()))
        .collect();
    parse_strategy_env(STRATEGY_VAR, value, &families)
}

fn env_override(family: FunctionStrategyFamily) -> Option<StrategyOverride> {
    static ENV: OnceLock<HashMap<FunctionStrategyFamily, StrategyOverride>> = OnceLock::new();
    ENV.get_or_init(|| match std::env::var(STRATEGY_VAR) {
        Ok(v) if !v.is_empty() => parse_env(&v).unwrap_or_else(|e| panic!("{e}")),
        _ => HashMap::new(),
    })
    .get(&family)
    .copied()
}

/// Maximum element degree at which `Strategy::Direct` applies (C18/C20).
pub(crate) const DIRECT_MAX_DEGREE: u32 = 4;

fn applies(
    strategy: Strategy,
    family: FunctionStrategyFamily,
    cell: CellType,
    degree: u32,
) -> bool {
    match strategy {
        Strategy::Loops => true,
        Strategy::Direct => {
            degree <= DIRECT_MAX_DEGREE
                && match family {
                    FunctionStrategyFamily::FunctionGather
                    | FunctionStrategyFamily::FunctionEval
                    | FunctionStrategyFamily::FunctionEvalComplex => true,
                    FunctionStrategyFamily::DofTransform => cell == CellType::Tetrahedron,
                    // `FunctionAccumulate` walks a CSR transposed dofmap; `Interpolate` stays
                    // loops-only until M16 benchmarks it.
                    FunctionStrategyFamily::FunctionAccumulate
                    | FunctionStrategyFamily::Interpolate => false,
                }
        }
        Strategy::Shared => match family {
            FunctionStrategyFamily::FunctionEval | FunctionStrategyFamily::FunctionEvalComplex => {
                true
            }
            FunctionStrategyFamily::DofTransform => cell == CellType::Tetrahedron,
            FunctionStrategyFamily::FunctionGather
            | FunctionStrategyFamily::FunctionAccumulate
            | FunctionStrategyFamily::Interpolate => false,
        },
        Strategy::Cooperative => matches!(
            family,
            FunctionStrategyFamily::FunctionEval | FunctionStrategyFamily::FunctionEvalComplex
        ),
        Strategy::SumFactorised => false,
    }
}

/// Chooses the evaluation strategy for a launch of `family` on `(cell, degree, elem_bytes)`:
/// scoped test hook, then `TETRALOMA_FUNCTION_STRATEGY`, then `degree-policy.toml`; falls back to
/// `Strategy::Loops` when a strategy does not apply or does not fit shared memory.
///
/// Under `StrategyOverride::Policy`, `degree == 0` (discontinuous Lagrange `p = 0`) resolves to
/// the first policy range starting at `1` (`degree.max(1)`).
///
/// `table` returns the staged element count for `Strategy::Shared` (`None` when the launch has no
/// shared table) and is evaluated only when `Strategy::Shared` is requested and applicable.
///
/// Does not record a launch: callers call [`record_launch`] once per actual kernel launch so
/// zero-chunk blocks, failed launch plans, and dry strategy queries emit no spurious records.
pub(crate) fn choose(
    client: &Client,
    family: FunctionStrategyFamily,
    cell: CellType,
    degree: u32,
    elem_bytes: usize,
    table: impl FnOnce() -> Result<Option<usize>>,
) -> Result<Strategy> {
    let wanted = match hook::get(family)
        .or_else(|| env_override(family))
        .unwrap_or(StrategyOverride::Policy)
    {
        StrategyOverride::Policy => {
            let class = DeviceClass::for_client(client);
            DegreePolicy::get()
                .strategy(family, cell, class, elem_bytes, degree)
                .unwrap_or_else(|| {
                    panic!(
                        "tetraloma-function/degree-policy.toml has no entry \
                         {class:?}.{}.{cell:?} for {elem_bytes}-byte scalars",
                        family.name()
                    )
                })
        }
        StrategyOverride::Fixed(s) => s,
    };
    // The native CPU backend has kernels for `loops` only (ADR-0092, contract 8).
    let ok = applies(wanted, family, cell, degree)
        && (!client.is_native_cpu() || wanted == Strategy::Loops)
        && (wanted != Strategy::Shared
            || table()?
                .is_some_and(|len| tetraloma_geometry::shared_mem::fits(client, len, elem_bytes)))
        && (wanted != Strategy::Cooperative || tetraloma_geometry::coop::fits(client, elem_bytes));
    let chosen = if ok { wanted } else { Strategy::Loops };
    Ok(chosen)
}

/// Records an actual kernel launch of `family` using `strategy` for `testing::record_strategies`.
pub(crate) fn record_launch(family: FunctionStrategyFamily, strategy: Strategy) {
    hook::record(family, strategy);
}

/// The strategy that a launch forced to `strategy` runs on `client`: a native client runs `Loops`.
#[cfg(test)]
pub(crate) fn runs_as(client: &Client, strategy: Strategy) -> Strategy {
    if client.is_native_cpu() {
        Strategy::Loops
    } else {
        strategy
    }
}

#[cfg(feature = "testing")]
pub(crate) mod hook {
    use std::cell::RefCell;

    use super::{FunctionStrategyFamily, Strategy, StrategyOverride};

    thread_local! {
        static HOOKS: RefCell<Vec<(FunctionStrategyFamily, StrategyOverride)>> =
            const { RefCell::new(Vec::new()) };
        static RECORD: RefCell<Option<Vec<(FunctionStrategyFamily, Strategy)>>> =
            const { RefCell::new(None) };
    }

    pub(crate) fn get(family: FunctionStrategyFamily) -> Option<StrategyOverride> {
        HOOKS.with(|h| {
            h.borrow()
                .iter()
                .rev()
                .find(|(f, _)| *f == family)
                .map(|(_, s)| *s)
        })
    }

    pub(crate) fn record(family: FunctionStrategyFamily, s: Strategy) {
        RECORD.with(|r| {
            if let Some(r) = r.borrow_mut().as_mut() {
                r.push((family, s));
            }
        });
    }

    pub(crate) fn with<R>(
        family: FunctionStrategyFamily,
        s: StrategyOverride,
        f: impl FnOnce() -> R,
    ) -> R {
        struct Pop;
        impl Drop for Pop {
            fn drop(&mut self) {
                HOOKS.with(|h| h.borrow_mut().pop());
            }
        }
        HOOKS.with(|h| h.borrow_mut().push((family, s)));
        let _pop = Pop;
        f()
    }

    pub(crate) fn recording<R>(
        f: impl FnOnce() -> R,
    ) -> (R, Vec<(FunctionStrategyFamily, Strategy)>) {
        struct Restore {
            previous: Option<Vec<(FunctionStrategyFamily, Strategy)>>,
        }
        impl Drop for Restore {
            fn drop(&mut self) {
                let mut previous = self.previous.take();
                RECORD.with(|r| {
                    let mut r = r.borrow_mut();
                    if let (Some(outer), Some(inner)) = (previous.as_mut(), r.take()) {
                        outer.extend(inner);
                    }
                    *r = previous;
                });
            }
        }
        let previous = RECORD.with(|r| r.borrow_mut().replace(Vec::new()));
        let restore = Restore { previous };
        let result = f();
        let ran = RECORD.with(|r| r.borrow().clone().unwrap_or_default());
        drop(restore);
        (result, ran)
    }
}

#[cfg(not(feature = "testing"))]
mod hook {
    use super::{FunctionStrategyFamily, Strategy, StrategyOverride};

    pub(crate) fn get(_: FunctionStrategyFamily) -> Option<StrategyOverride> {
        None
    }

    pub(crate) fn record(_: FunctionStrategyFamily, _: Strategy) {}
}

#[cfg(test)]
mod tests {
    use tetraloma_device::testing::{device_properties, foreign_client, with_properties};
    use tetraloma_testing::{gpu_properties, selected_gpu};

    use super::*;

    #[test]
    fn degree_policy_parses_all_six_families_and_non_direct_tails() {
        let policy = DegreePolicy::parse(POLICY_TOML).unwrap();
        // 2 classes × (5 × 7 + 1) cells × 2 scalar sizes = 144 entries.
        assert_eq!(policy.ranges.len(), 144);
        for class in [DeviceClass::Cpu, DeviceClass::Gpu] {
            for family in FunctionStrategyFamily::ALL {
                for &cell in family.cells() {
                    for elem_bytes in [4, 8] {
                        for degree in 0..=10 {
                            assert!(
                                policy
                                    .strategy(family, cell, class, elem_bytes, degree)
                                    .is_some(),
                                "{class:?} {family:?} {cell:?} {elem_bytes} p={degree}"
                            );
                        }
                    }
                }
            }
        }
        for (key, ranges) in &policy.ranges {
            assert_ne!(
                ranges.last().map(|r| r.1),
                Some(Strategy::Direct),
                "{key:?}: open-ended tail range must not select direct: {ranges:?}"
            );
        }
    }

    /// Builds a complete synthetic degree policy independent of the committed `degree-policy.toml`.
    fn uniform_policy(strategy: &str) -> String {
        let mut out = String::new();
        for class in ["Cpu", "Gpu"] {
            for family in FunctionStrategyFamily::ALL {
                out.push_str(&format!("[{class}.{}]\n", family.name()));
                for cell in family.cells() {
                    out.push_str(&format!(
                        "{cell:?} = {{ 4 = [[1, \"{strategy}\"]], 8 = [[1, \"{strategy}\"]] }}\n"
                    ));
                }
            }
        }
        out
    }

    #[test]
    fn degree_ranges_and_dg0_resolve_correctly() {
        let base = uniform_policy("loops");
        let needle = "[Gpu.FunctionEval]\nInterval = { 4 = [[1, \"loops\"]],";
        let text = base.replace(
            needle,
            "[Gpu.FunctionEval]\nInterval = { 4 = [[1, \"direct\"], [5, \"shared\"], [8, \"cooperative\"]],",
        );
        assert_ne!(text, base, "synthetic policy replacement must match");
        let policy = DegreePolicy::parse(&text).unwrap();
        let at = |p| {
            policy
                .strategy(
                    FunctionStrategyFamily::FunctionEval,
                    CellType::Interval,
                    DeviceClass::Gpu,
                    4,
                    p,
                )
                .unwrap()
        };
        assert_eq!(at(0), Strategy::Direct);
        assert_eq!(at(1), Strategy::Direct);
        assert_eq!(at(4), Strategy::Direct);
        assert_eq!(at(5), Strategy::Shared);
        assert_eq!(at(7), Strategy::Shared);
        assert_eq!(at(8), Strategy::Cooperative);
        assert_eq!(at(10), Strategy::Cooperative);
    }

    #[test]
    fn environment_values_parse_and_reject_invalid() {
        let all = |s| {
            FunctionStrategyFamily::ALL
                .into_iter()
                .map(|f| (f, s))
                .collect::<HashMap<_, _>>()
        };
        assert_eq!(parse_env("policy").unwrap(), all(StrategyOverride::Policy));
        for s in Strategy::ALL {
            assert_eq!(
                parse_env(s.name()).unwrap(),
                all(StrategyOverride::Fixed(s))
            );
        }
        assert_eq!(
            parse_env("functioneval=shared, DofTransform = direct, interpolate = policy").unwrap(),
            HashMap::from([
                (
                    FunctionStrategyFamily::FunctionEval,
                    StrategyOverride::Fixed(Strategy::Shared)
                ),
                (
                    FunctionStrategyFamily::DofTransform,
                    StrategyOverride::Fixed(Strategy::Direct)
                ),
                (
                    FunctionStrategyFamily::Interpolate,
                    StrategyOverride::Policy
                ),
            ])
        );
        for bad in [
            "fast",
            "Direct",
            "loops,",
            "FunctionEval",
            "FunctionEval=fast",
            "Points=loops",
            "FunctionEval=loops,functioneval=direct",
        ] {
            let err = parse_env(bad).unwrap_err();
            assert!(
                err.starts_with(&format!("TETRALOMA_FUNCTION_STRATEGY={bad}: expected")),
                "{err}"
            );
        }
    }

    #[cfg(feature = "testing")]
    #[test]
    fn with_strategy_and_record_strategies_override_policy() {
        // Nothing is launched, so a client that runs nothing does under the properties of a GPU.
        with_properties(gpu_properties(), || {
            strategies_override_policy(&foreign_client());
        });
        if let Some(gpu) = selected_gpu() {
            strategies_override_policy(&gpu);
        }
    }

    #[cfg(feature = "testing")]
    fn strategies_override_policy(client: &Client) {
        use crate::testing::{record_strategies, with_strategy};

        let class = DeviceClass::for_client(client);
        let eval = FunctionStrategyFamily::FunctionEval;
        let eval_cx = FunctionStrategyFamily::FunctionEvalComplex;
        let gather = FunctionStrategyFamily::FunctionGather;
        let dof = FunctionStrategyFamily::DofTransform;
        let acc = FunctionStrategyFamily::FunctionAccumulate;
        let interp = FunctionStrategyFamily::Interpolate;

        // Expected strategy under `StrategyOverride::Policy`, independent of the committed policy
        // entries so future benchmark updates never break this hook test.
        let policy_expected = |family: FunctionStrategyFamily,
                               cell: CellType,
                               degree: u32,
                               elem_bytes: usize,
                               table_len: Option<usize>| {
            let wanted = DegreePolicy::get()
                .strategy(family, cell, class, elem_bytes, degree)
                .unwrap();
            let ok = applies(wanted, family, cell, degree)
                && (wanted != Strategy::Shared
                    || table_len.is_some_and(|len| {
                        tetraloma_geometry::shared_mem::fits(client, len, elem_bytes)
                    }))
                && (wanted != Strategy::Cooperative
                    || tetraloma_geometry::coop::fits(client, elem_bytes));
            if ok { wanted } else { Strategy::Loops }
        };

        // Default policy resolves according to `degree-policy.toml` (with DG0 mapped to range 1);
        // `choose` alone does not record until `record_launch` is called at an actual launch.
        let want_p0 = policy_expected(eval, CellType::Triangle, 0, 4, Some(8));
        let (s, ran_dry) = record_strategies(|| {
            choose(client, eval, CellType::Triangle, 0, 4, || Ok(Some(8))).unwrap()
        });
        assert_eq!(s, want_p0);
        assert!(
            ran_dry.is_empty(),
            "choose alone must not record: {ran_dry:?}"
        );

        let (s, ran) = record_strategies(|| {
            let s = choose(client, eval, CellType::Triangle, 0, 4, || Ok(Some(8))).unwrap();
            record_launch(eval, s);
            s
        });
        assert_eq!(s, want_p0);
        assert_eq!(ran, vec![(eval, want_p0)]);

        // Direct applies up to p = 4 on FunctionGather/DofTransform/FunctionEval*, falls back at
        // p = 5, and falls back on FunctionAccumulate/Interpolate and non-Tet DofTransform.
        // Pick an outer override distinct from Policy at p = 2 so nested `Policy` proves switching.
        let want_p2 = policy_expected(eval, CellType::Triangle, 2, 4, None);
        let alt = if want_p2 == Strategy::Direct {
            Strategy::Loops
        } else {
            Strategy::Direct
        };
        let choose_and_record = |fam, cell, deg, bytes, tab: Option<usize>| {
            let s = choose(client, fam, cell, deg, bytes, || Ok(tab)).unwrap();
            record_launch(fam, s);
            s
        };
        let (_, ran) = record_strategies(|| {
            let fixed = StrategyOverride::Fixed(Strategy::Direct);
            with_strategy(eval, fixed, || {
                assert_eq!(
                    choose_and_record(eval, CellType::Triangle, 4, 4, None),
                    Strategy::Direct
                );
                assert_eq!(
                    choose_and_record(eval, CellType::Triangle, 5, 4, None),
                    Strategy::Loops
                );
            });
            with_strategy(eval, StrategyOverride::Fixed(alt), || {
                assert_eq!(choose_and_record(eval, CellType::Triangle, 2, 4, None), alt);
                // Nested override replaces outer and restores it on exit.
                with_strategy(eval, StrategyOverride::Policy, || {
                    assert_eq!(
                        choose_and_record(eval, CellType::Triangle, 2, 4, None),
                        want_p2
                    );
                });
                assert_eq!(choose_and_record(eval, CellType::Triangle, 2, 4, None), alt);
            });
            with_strategy(gather, fixed, || {
                assert_eq!(
                    choose_and_record(gather, CellType::Hexahedron, 4, 8, None),
                    Strategy::Direct
                );
                assert_eq!(
                    choose_and_record(gather, CellType::Hexahedron, 5, 8, None),
                    Strategy::Loops
                );
            });
            with_strategy(dof, fixed, || {
                assert_eq!(
                    choose_and_record(dof, CellType::Tetrahedron, 3, 4, None),
                    Strategy::Direct
                );
                assert_eq!(
                    choose_and_record(dof, CellType::Triangle, 3, 4, None),
                    Strategy::Loops
                );
            });
            for loops_only in [acc, interp] {
                with_strategy(loops_only, fixed, || {
                    assert_eq!(
                        choose_and_record(loops_only, CellType::Triangle, 1, 4, None),
                        Strategy::Loops
                    );
                });
            }
        });
        assert_eq!(
            ran,
            vec![
                (eval, Strategy::Direct),
                (eval, Strategy::Loops),
                (eval, alt),
                (eval, want_p2),
                (eval, alt),
                (gather, Strategy::Direct),
                (gather, Strategy::Loops),
                (dof, Strategy::Direct),
                (dof, Strategy::Loops),
                (acc, Strategy::Loops),
                (interp, Strategy::Loops),
            ]
        );

        // `Shared` needs a table that fits the shared memory and `Cooperative` a vector per unit in it;
        // `SumFactorised` falls back to `Loops`.
        let mut tiny = (*device_properties(client)).clone();
        tiny.hardware.max_shared_memory_size = 0;
        let (_, ran) = record_strategies(|| {
            with_strategy(eval_cx, StrategyOverride::Fixed(Strategy::Shared), || {
                assert_eq!(
                    choose_and_record(eval_cx, CellType::Triangle, 2, 4, Some(16)),
                    Strategy::Shared
                );
                assert_eq!(
                    choose_and_record(eval_cx, CellType::Triangle, 2, 4, None),
                    Strategy::Loops
                );
                with_properties(tiny.clone(), || {
                    assert_eq!(
                        choose_and_record(eval_cx, CellType::Triangle, 2, 4, Some(16)),
                        Strategy::Loops
                    );
                });
            });
            with_strategy(eval, StrategyOverride::Fixed(Strategy::Cooperative), || {
                assert_eq!(
                    choose_and_record(eval, CellType::Triangle, 2, 4, None),
                    Strategy::Cooperative
                );
                with_properties(tiny.clone(), || {
                    assert_eq!(
                        choose_and_record(eval, CellType::Triangle, 2, 4, None),
                        Strategy::Loops
                    );
                });
            });
            with_strategy(
                eval,
                StrategyOverride::Fixed(Strategy::SumFactorised),
                || {
                    assert_eq!(
                        choose_and_record(eval, CellType::Quadrilateral, 4, 4, None),
                        Strategy::Loops
                    );
                },
            );
        });
        assert_eq!(
            ran,
            vec![
                (eval_cx, Strategy::Shared),
                (eval_cx, Strategy::Loops),
                (eval_cx, Strategy::Loops),
                (eval, Strategy::Cooperative),
                (eval, Strategy::Loops),
                (eval, Strategy::Loops),
            ]
        );

        // Panic unwinds both with_strategy and nested record_strategies cleanly.
        let want_p1 = policy_expected(eval, CellType::Triangle, 1, 4, None);
        let panic_override = if want_p1 == Strategy::Direct {
            Strategy::Loops
        } else {
            Strategy::Direct
        };
        let (_, outer) = record_strategies(|| {
            let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let _ = record_strategies(|| {
                    with_strategy(eval, StrategyOverride::Fixed(panic_override), || {
                        let _ = choose_and_record(eval, CellType::Triangle, 1, 4, None);
                        panic!("unwind");
                    });
                });
            }));
            assert!(res.is_err());
            // Outer hook stack was restored after panic.
            assert_eq!(
                choose_and_record(eval, CellType::Triangle, 1, 4, None),
                want_p1
            );
        });
        assert_eq!(outer, vec![(eval, panic_override), (eval, want_p1)]);
    }
}
