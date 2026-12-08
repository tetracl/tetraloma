//! Protected-path policy test for `tetraloma-function/degree-policy.toml`
//! (docs/design.md, section 23 row 7; ADR-0071, ADR-0087).

use tetraloma::CellType;
use tetraloma_function::testing::{
    FunctionStrategyFamily, Strategy, StrategyOverride, with_strategy,
};
use tetraloma_geometry::policy::parse_policy_table;

const ALL_CELLS: [CellType; 7] = [
    CellType::Interval,
    CellType::Triangle,
    CellType::Quadrilateral,
    CellType::Tetrahedron,
    CellType::Hexahedron,
    CellType::Prism,
    CellType::Pyramid,
];

/// Section 23 row 7: `tetraloma-function/degree-policy.toml` holds exactly the four generic sets
/// (`[Cpu.<family>]` and `[Gpu.<family>]` for 4- and 8-byte scalars) across all six families
/// (`DofTransform` on `Tetrahedron` only; the rest on all seven cells), with ascending ranges
/// starting at 1, distinct adjacent strategies, and non-`direct` open-ended tails.
#[test]
#[ignore = "pending M15.T1a"]
fn function_degree_policy_has_four_sets() {
    let text = include_str!("../degree-policy.toml");
    let expected_names = [
        "FunctionGather",
        "DofTransform",
        "FunctionEval",
        "FunctionEvalComplex",
        "FunctionAccumulate",
        "Interpolate",
    ];
    let families: Vec<_> = FunctionStrategyFamily::ALL
        .into_iter()
        .map(|f| (f, f.name(), f.cells()))
        .collect();
    assert_eq!(
        families.iter().map(|&(_, n, _)| n).collect::<Vec<_>>(),
        expected_names
    );
    for &(f, name, cells) in &families {
        let want: &[CellType] = if f == FunctionStrategyFamily::DofTransform {
            &[CellType::Tetrahedron]
        } else {
            &ALL_CELLS
        };
        assert_eq!(cells, want, "{name}: cell set");
    }
    // Parse through `with_strategy` solely so this ignored test fails with `pending M15.T1a`
    // before T1a lands (T1a's lib unit test `policy::tests::with_strategy_and_record_strategies_override_policy`
    // verifies override and recording behaviour).
    let table = with_strategy(
        FunctionStrategyFamily::FunctionEval,
        StrategyOverride::Policy,
        || parse_policy_table(text, &families).expect("degree-policy.toml parses"),
    );
    // 2 classes × (5 × 7 + 1) cells × 2 scalar sizes = 144 entries.
    assert_eq!(table.len(), 144);
    for (key, ranges) in &table {
        assert_eq!(ranges.first().map(|r| r.0), Some(1), "{key:?}: start at 1");
        for w in ranges.windows(2) {
            assert!(w[0].0 < w[1].0, "{key:?}: not ascending");
            assert_ne!(w[0].1, w[1].1, "{key:?}: duplicate adjacent strategy");
        }
        assert_ne!(
            ranges.last().map(|r| r.1),
            Some(Strategy::Direct),
            "{key:?}: open-ended tail must not select direct"
        );
    }
}
