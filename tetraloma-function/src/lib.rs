// Design: sections 28 and 29, Listings F1 and F2; ADR-0071, ADR-0074, ADR-0085.
//! Function spaces, degree-of-freedom maps and grid functions on the meshes of tetraloma.
//!
//! This crate pairs the reference finite elements of `tetraloma-element` ([Finite elements]) with
//! device meshes to build distributed degree-of-freedom numberings, device dofmaps and real or
//! complex grid functions over [`FieldScalar`] ([Coefficient scalars]).
//!
//! # Example
//!
//! ```
//! use num_complex::Complex;
//! use tetraloma_function::FieldScalar;
//!
//! assert_eq!(<f32 as FieldScalar>::PARTS, 1);
//! assert_eq!(<f64 as FieldScalar>::PARTS, 1);
//! assert_eq!(<Complex<f32> as FieldScalar>::PARTS, 2);
//! assert_eq!(<Complex<f64> as FieldScalar>::PARTS, 2);
//! ```
//!
//! [Finite elements]: https://tetracl.github.io/tetraloma/fem/elements.html
//! [Coefficient scalars]: https://tetracl.github.io/tetraloma/concepts/precision.html#coefficient-scalars

use std::marker::PhantomData;
use std::sync::Arc;

use tetraloma_device::{DeviceBuffer, DeviceStrided};
use tetraloma_dims::CellType;
use tetraloma_element::{Element, Family, MapType, Variant};
use tetraloma_geometry::DeviceGrid;
use tetraloma_parallel::IndexMap;
use tetraloma_topology::Result;

mod kernels;

pub use tetraloma_device::FieldScalar;

// Stubs of Listing F1 and M14's Listing F2 subset; unhidden and documented as T1, T4b and T6 land.

#[doc(hidden)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Continuity {
    Continuous,
    Discontinuous,
}

#[doc(hidden)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ElementFamily {
    pub family: Family,
    pub degree: u32,
    pub variant: Variant,
    pub map: Option<MapType>,
}

impl ElementFamily {
    #[doc(hidden)]
    pub fn element(&self, _cell: CellType) -> Result<Arc<Element>> {
        unimplemented!("pending M14.T1")
    }

    #[doc(hidden)]
    pub fn dof_dimensions(&self, _cells: &[CellType], _continuity: Continuity) -> Vec<usize> {
        unimplemented!("pending M14.T1")
    }
}

#[doc(hidden)]
pub struct DofMap {
    pub element: Arc<Element>,
    pub dofs: DeviceStrided<u32>,
    pub signs: Option<DeviceStrided<u32>>,
    pub writers: DeviceStrided<u32>,
    pub dense_transforms: bool,
}

#[doc(hidden)]
pub struct FunctionSpace<'g, G: DeviceGrid> {
    _grid: PhantomData<&'g G>,
}

impl<'g, G: DeviceGrid> FunctionSpace<'g, G> {
    #[doc(hidden)]
    pub fn new(
        _grid: &'g G,
        _family: ElementFamily,
        _continuity: Continuity,
        _block_shape: &[usize],
    ) -> Result<Self> {
        unimplemented!("pending M14.T2")
    }

    #[doc(hidden)]
    pub fn geometry(_grid: &'g G) -> Result<Self> {
        unimplemented!("pending M14.T3")
    }

    #[doc(hidden)]
    pub fn grid(&self) -> &'g G {
        unimplemented!("pending M14.T2")
    }

    #[doc(hidden)]
    pub fn family(&self) -> ElementFamily {
        unimplemented!("pending M14.T2")
    }

    #[doc(hidden)]
    pub fn continuity(&self) -> Continuity {
        unimplemented!("pending M14.T2")
    }

    #[doc(hidden)]
    pub fn block_shape(&self) -> &[usize] {
        unimplemented!("pending M14.T2")
    }

    #[doc(hidden)]
    pub fn block_size(&self) -> usize {
        unimplemented!("pending M14.T2")
    }

    #[doc(hidden)]
    pub fn dofmap(&self, _b: usize) -> &DofMap {
        unimplemented!("pending M14.T2")
    }

    #[doc(hidden)]
    pub fn index_map(&self) -> &IndexMap {
        unimplemented!("pending M14.T2")
    }

    #[doc(hidden)]
    pub fn num_global_dofs(&self) -> u64 {
        unimplemented!("pending M14.T2")
    }
}

#[doc(hidden)]
pub struct GridFunction<'a, G: DeviceGrid, T: FieldScalar<Real = G::F>> {
    _space: PhantomData<&'a FunctionSpace<'a, G>>,
    _scalar: PhantomData<T>,
}

impl<'a, G: DeviceGrid, T: FieldScalar<Real = G::F>> GridFunction<'a, G, T> {
    #[doc(hidden)]
    pub fn zeros(_space: &'a FunctionSpace<'a, G>) -> Result<Self> {
        unimplemented!("pending M14.T6")
    }

    #[doc(hidden)]
    pub fn from_coefficients(
        _space: &'a FunctionSpace<'a, G>,
        _values: DeviceBuffer<G::F>,
    ) -> Result<Self> {
        unimplemented!("pending M14.T6")
    }

    #[doc(hidden)]
    pub fn space(&self) -> &FunctionSpace<'a, G> {
        unimplemented!("pending M14.T6")
    }

    #[doc(hidden)]
    pub fn coefficients(&self) -> &DeviceBuffer<G::F> {
        unimplemented!("pending M14.T6")
    }

    #[doc(hidden)]
    pub fn coefficients_mut(&mut self) -> &mut DeviceBuffer<G::F> {
        unimplemented!("pending M14.T6")
    }

    #[doc(hidden)]
    pub fn update_ghosts(&mut self) -> Result<()> {
        unimplemented!("pending M14.T6")
    }

    #[doc(hidden)]
    pub fn accumulate_ghosts(&mut self) -> Result<()> {
        unimplemented!("pending M14.T6")
    }
}
