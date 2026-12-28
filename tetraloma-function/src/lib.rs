// Design: sections 28 and 29, Listings F1 and F2; ADR-0071, ADR-0074, ADR-0085.
//! Function spaces, degree-of-freedom maps and grid functions on the meshes of tetraloma.
//!
//! This crate pairs the reference finite elements of `tetraloma-element` ([Finite elements]) with
//! device meshes through [`ElementFamily`], [`Continuity`], [`FunctionSpace`], [`DofMap`] and
//! [`GridFunction`] ([Function spaces]), exposes [`Op`], [`FunctionFields`], [`GridFunctionRef`]
//! and [`Source`] ([Evaluating grid functions]), and re-exports [`FieldScalar`]
//! ([Coefficient scalars]) for real and complex coefficient vectors.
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
//! [Evaluating grid functions]: https://tetracl.github.io/tetraloma/fem/evaluation.html
//! [Coefficient scalars]: https://tetracl.github.io/tetraloma/concepts/precision.html#coefficient-scalars

#[cfg(feature = "bench")]
#[doc(hidden)]
pub mod bench;
mod dof_transform;
mod dofmap;
mod eval;
mod eval_at;
mod family;
mod fields;
mod function;
mod integrate;
mod kernels;
mod native;
mod numbering;
mod policy;
mod space;
#[cfg(feature = "testing")]
#[doc(hidden)]
pub mod testing;
mod transpose;
mod util;

#[doc(hidden)]
pub use family::validate_family_cells;
pub use family::{Continuity, ElementFamily};
pub use fields::{FunctionFields, Op};
pub use function::{GridFunction, GridFunctionRef, Source};
pub use space::{DofMap, FunctionSpace};
pub use tetraloma_device::FieldScalar;
