// Design: section 29 ("Degree policy"); ADR-0071, ADR-0087.
//! Degree policy and strategy selection for `tetraloma-function` kernel families.

use cubecl::prelude::Client;
use tetraloma_dims::CellType;
use tetraloma_geometry::policy::Strategy;
use tetraloma_topology::Result;

/// All seven cell types supported by general function kernel families.
#[allow(dead_code)] // wired in M15.T1a
const ALL_CELLS: [CellType; 7] = [
    CellType::Interval,
    CellType::Triangle,
    CellType::Quadrilateral,
    CellType::Tetrahedron,
    CellType::Hexahedron,
    CellType::Prism,
    CellType::Pyramid,
];

/// Kernel families governed by `tetraloma-function/degree-policy.toml`.
///
/// Not part of the stable API.
#[allow(dead_code)] // wired in M15.T1a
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

#[allow(dead_code)] // wired in M15.T1a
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
#[allow(dead_code)] // wired in M15.T1a
pub(crate) const POLICY_TOML: &str = include_str!("../degree-policy.toml");

/// Chooses the evaluation strategy for a launch of `family` on `(cell, degree, elem_bytes)`.
#[allow(dead_code)] // stub until M15.T1a
pub(crate) fn choose(
    _client: &Client,
    _family: FunctionStrategyFamily,
    _cell: CellType,
    _degree: u32,
    _elem_bytes: usize,
    _table: impl FnOnce() -> Result<Option<usize>>,
) -> Result<Strategy> {
    unimplemented!("pending M15.T1a")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn degree_policy_parses_all_six_families_and_non_direct_tails() {
        let families: Vec<_> = FunctionStrategyFamily::ALL
            .into_iter()
            .map(|f| (f, f.name(), f.cells()))
            .collect();
        let table = tetraloma_geometry::policy::parse_policy_table(POLICY_TOML, &families).unwrap();
        // 2 classes × (5 × 7 + 1) cells × 2 scalar sizes = 144 entries.
        assert_eq!(table.len(), 144);
        for (key, ranges) in &table {
            assert_ne!(
                ranges.last().map(|r| r.1),
                Some(Strategy::Direct),
                "{key:?}: open-ended tail range must not select direct: {ranges:?}"
            );
        }
    }
}
