// Design: section 29, Listing F2; ADR-0087, ADR-0089.
//! Grid-function evaluation pipeline.

use tetraloma_geometry::{CellPoints, DeviceGrid, FacetQuadRule, QuadRule};
use tetraloma_topology::Result;

use crate::{FunctionFields, Op, Source};

pub(crate) fn evaluate_source<G: DeviceGrid, S: Source<G>>(
    _source: &S,
    _rule: &QuadRule<G::F, G::TD>,
    _op: Op,
) -> Result<FunctionFields<G::F>> {
    unimplemented!("pending M15.T2")
}

pub(crate) fn evaluate_source_facets<G: DeviceGrid, S: Source<G>>(
    _source: &S,
    _rule: &FacetQuadRule<G::F, G::TD>,
    _op: Op,
) -> Result<FunctionFields<G::F>> {
    unimplemented!("pending M15.T2")
}

pub(crate) fn evaluate_source_at<G: DeviceGrid, S: Source<G>>(
    _source: &S,
    _points: &CellPoints<G::F, G::TD>,
    _op: Op,
) -> Result<FunctionFields<G::F>> {
    unimplemented!("pending M15.T5")
}
