// Design: section 29, Listing F2; ADR-0087.
//! Evaluation operators (`Op`) and tiled point fields (`FunctionFields`).

use std::marker::PhantomData;

use tetraloma_device::Real;
use tetraloma_geometry::{DeviceGrid, QuadChunk, QuadRule};
use tetraloma_topology::Result;

/// Differential or evaluation operator applied to a grid function.
#[doc(hidden)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Op {
    /// Function value.
    Value,
    /// Physical gradient (identity-mapped spaces).
    Grad,
    /// Physical curl or 2D/surface scalar rot (covariant Piola spaces).
    Curl,
    /// Physical divergence (contravariant Piola spaces).
    Div,
}

/// Values at points per cell block in the tiled `QuadField` layout with a runtime component count.
#[doc(hidden)]
pub struct FunctionFields<F: Real> {
    _scalar: PhantomData<F>,
}

impl<F: Real> FunctionFields<F> {
    /// Allocates uninitialised tiled chunks for every block of `grid` and `rule`.
    #[doc(hidden)]
    pub fn uninit<G: DeviceGrid<F = F>>(
        _grid: &G,
        _rule: &QuadRule<F, G::TD>,
        _components: usize,
    ) -> Result<Self> {
        unimplemented!("pending M15.T1a")
    }

    /// Number of flat real components per `(cell, point)`.
    #[doc(hidden)]
    pub fn components(&self) -> usize {
        unimplemented!("pending M15.T1a")
    }

    /// Number of cell blocks.
    #[doc(hidden)]
    pub fn num_blocks(&self) -> usize {
        unimplemented!("pending M15.T1a")
    }

    /// Number of cells (excluding padding) in block `b`.
    #[doc(hidden)]
    pub fn num_cells(&self, _b: usize) -> usize {
        unimplemented!("pending M15.T1a")
    }

    /// Number of points per cell in block `b`.
    #[doc(hidden)]
    pub fn num_points(&self, _b: usize) -> usize {
        unimplemented!("pending M15.T1a")
    }

    /// Cell tile width.
    #[doc(hidden)]
    pub fn tile(&self) -> usize {
        unimplemented!("pending M15.T1a")
    }

    /// Device chunks of block `b`.
    #[doc(hidden)]
    pub fn block(&self, _b: usize) -> &[QuadChunk<F>] {
        unimplemented!("pending M15.T1a")
    }

    /// Mutable device chunks of block `b`.
    #[doc(hidden)]
    pub fn block_mut(&mut self, _b: usize) -> &mut [QuadChunk<F>] {
        unimplemented!("pending M15.T1a")
    }

    /// Host copy of block `b` in `[cell][point][component]` order.
    #[doc(hidden)]
    pub fn to_host_cell_major(&self, _b: usize) -> Result<Vec<F>> {
        unimplemented!("pending M15.T1a")
    }
}
