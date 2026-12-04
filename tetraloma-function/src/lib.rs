// Design: sections 28 and 29, Listings F1 and F2; ADR-0071, ADR-0074, ADR-0085.
//! Function spaces, degree-of-freedom maps and grid functions on the meshes of tetraloma.
//!
//! This crate pairs the reference finite elements of `tetraloma-element` ([Finite elements]) with
//! device meshes through [`ElementFamily`], [`Continuity`], [`FunctionSpace`] and [`DofMap`]
//! ([Function spaces]), and re-exports [`FieldScalar`] ([Coefficient scalars]) for real and
//! complex coefficient vectors.
//!
//! # Example
//!
//! ```
//! use tetraloma::prelude::*;
//!
//! // `mesh`: a 2×2 triangular unit square on the test device; see "Building a mesh".
//! # let client = tetraloma_testing::test_client();
//! # let mut mesh = tetraloma_testing::square_box(Cell2::Triangle, 2, 1).build::<f32, D2, D2>(&client)?;
//! let p2 = ElementFamily {
//!     family: Family::Lagrange,
//!     degree: 2,
//!     variant: Variant::Nodal(NodeFamily::Equispaced),
//!     map: None,
//! };
//! mesh.create_entities_for(&p2, Continuity::Continuous)?;
//! let space = FunctionSpace::new(&mesh, p2, Continuity::Continuous, &[])?;
//! assert_eq!(space.num_global_dofs(), 25);
//! assert_eq!(space.dofmap(0).element.dim(), 6);
//! # Ok::<(), GridError>(())
//! ```
//!
//! [Finite elements]: https://tetracl.github.io/tetraloma/fem/elements.html
//! [Function spaces]: https://tetracl.github.io/tetraloma/fem/function-spaces.html
//! [Coefficient scalars]: https://tetracl.github.io/tetraloma/concepts/precision.html#coefficient-scalars

use std::marker::PhantomData;

use tetraloma_device::DeviceBuffer;
use tetraloma_geometry::DeviceGrid;
use tetraloma_topology::Result;

mod dofmap;
mod family;
mod kernels;
mod numbering;
mod space;
mod transpose;

pub use family::{Continuity, ElementFamily};
pub use space::{DofMap, FunctionSpace};
pub use tetraloma_device::FieldScalar;

// Stub of M14's Listing F2 subset; unhidden and documented as T6 lands.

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
