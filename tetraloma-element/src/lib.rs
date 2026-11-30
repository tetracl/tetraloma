// Design: section 26 ("Finite elements"), Listing E1; ADR-0071, ADR-0072.
//! Finite elements in Ciarlet's sense on the reference cells of tetraloma.
//!
//! This crate computes finite-element definitions on the host in `f64`, with no device
//! dependency. Elements are identified by an [`ElementKey`] and looked up through
//! [`Element::get`], which caches each element process-wide.
//!
//! The chapter [Finite elements] introduces the families, degree ranges, variants and DOF
//! layouts of this crate.
//!
//! # Example
//!
//! ```
//! use tetraloma_dims::CellType;
//! use tetraloma_element::{Element, ElementKey, Family, MapType, Variant};
//! use tetraloma_refcell::NodeFamily;
//!
//! let key = ElementKey {
//!     family: Family::Lagrange,
//!     cell: CellType::Triangle,
//!     degree: 2,
//!     variant: Variant::Nodal(NodeFamily::Gll),
//! };
//! let el = Element::get(key)?;
//! assert_eq!(el.dim(), 6);
//! assert_eq!(el.map_type(), MapType::Identity);
//! assert_eq!(el.entity_closure_dofs(1, 0), &[0, 1, 3]);
//! # Ok::<(), tetraloma_element::ElementError>(())
//! ```
//!
//! [Finite elements]: https://tetracl.github.io/tetraloma/fem/elements.html

use std::collections::HashMap;
use std::fmt;
use std::sync::{Arc, OnceLock, RwLock};

use tetraloma_dims::CellType;
use tetraloma_refcell::{NodeFamily, tdim};

mod ciarlet;
mod error;
mod layout;
mod moments;
mod simplex;
mod tensor;
mod transform;

pub use error::ElementError;
pub use tensor::{Factor1d, TensorFactors};

// Design: section 26 ("Finite elements"), Listing E1.
/// A finite-element family on the reference cells of tetraloma.
///
/// One value names the family across every cell type. On quadrilaterals and hexahedra,
/// `N1curl` and `RaviartThomas` are the tensor-product spaces (DefElement's RTCE, RTCF, NCE
/// and NCF). See [Families and degrees] for the cells, degree ranges and variants each family
/// supports.
///
/// [Families and degrees]: https://tetracl.github.io/tetraloma/fem/elements.html#families-and-degrees
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Family {
    /// Scalar Lagrange spaces (continuous H¹ and discontinuous L²).
    Lagrange,
    /// First-kind Nédélec H(curl) spaces (RTCE on quadrilaterals, NCE on hexahedra).
    N1curl,
    /// Raviart–Thomas H(div) spaces (RTCF on quadrilaterals, NCF on hexahedra).
    RaviartThomas,
}

// Design: section 26 ("Finite elements"), Listing E1, "Variants".
/// The basis and DOF variant of a finite element.
///
/// See [Variants] for how the nodal and Legendre variants differ in their DOF layouts and
/// conditioning.
///
/// [Variants]: https://tetracl.github.io/tetraloma/fem/elements.html#variants
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Variant {
    /// Point evaluations at a `tetraloma-refcell` point family (`Equispaced` or `Gll`), offered
    /// for [`Family::Lagrange`] only.
    ///
    /// At degree 0 there is one interior DOF, the value at the cell's midpoint, and the element
    /// is discontinuous only. `Nodal(NodeFamily::Gll)` is not offered on pyramids.
    Nodal(NodeFamily),
    /// Integral moments against an orthonormal basis.
    ///
    /// For [`Family::Lagrange`], this gives an L²-orthonormal basis with all DOFs in the cell
    /// interior (`discontinuous_only()` is `true`). For [`Family::N1curl`] and
    /// [`Family::RaviartThomas`], this is their only variant, with Legendre moments on every
    /// sub-entity (`discontinuous_only()` is `false`).
    Legendre,
}

// Design: section 26 ("Finite elements"), Listing E1, "Map types".
/// How values and derivatives of a finite element map between the reference cell and a physical
/// cell.
///
/// See [Elements and DOFs] for the push-forward and pull-back formulas of each map type.
///
/// [Elements and DOFs]: https://tetracl.github.io/tetraloma/fem/elements.html#elements-and-dofs
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MapType {
    /// Scalar push-forward: values copy unchanged (`u(x) = û(ξ)`). Used by Lagrange elements.
    Identity,
    /// Covariant Piola map (`u = Kᵀ û`), preserving tangential traces for H(curl) elements.
    CovariantPiola,
    /// Contravariant Piola map (`u = J û / det J`), preserving normal traces for H(div) elements.
    ContravariantPiola,
    /// L² Piola map (`u = û / det J`), used by discontinuous elements in exact sequences.
    L2Piola,
}

// Design: section 26 ("Finite elements", "DOF transformations"), Listing E1.
/// Classification of an element's sub-entity DOF transformations.
///
/// Returned by [`Element::transformation_kind`]. See [Classification] for how each finite-element
/// family and degree is classified.
///
/// [Classification]: https://tetracl.github.io/tetraloma/fem/dof-transformations.html#classification
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TransformationKind {
    /// Every sub-entity base transformation is the identity (or the element has no shared
    /// sub-entity DOFs).
    Identity,
    /// Every sub-entity base transformation is a signed permutation, and at least one is
    /// non-trivial.
    SignedPermutation,
    /// At least one sub-entity base transformation is a dense matrix block.
    ///
    /// Produced on triangular faces of tetrahedral [`Family::N1curl`] and
    /// [`Family::RaviartThomas`] elements at degree `p ≥ 2`.
    Dense,
}

// Design: section 26 ("Finite elements", "DOF transformations"), Listing E1; Appendix A.6.
/// A generator of a sub-entity's symmetry group.
///
/// Passed to [`Element::base_transformation`]: [`Generator::Reversal`] applies to intervals
/// (edges), while [`Generator::Rotation`] and [`Generator::Reflection`] apply to triangles and
/// quadrilaterals (faces). See [Base transformations].
///
/// [Base transformations]: https://tetracl.github.io/tetraloma/fem/dof-transformations.html#base-transformations
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Generator {
    /// Reversal of an interval (`ξ ↦ 1 − ξ`).
    Reversal,
    /// Cyclic rotation of a triangle (`(s, t) ↦ (t, 1 − s − t)`) or quadrilateral
    /// (`(s, t) ↦ (t, 1 − s)`).
    Rotation,
    /// Reflection of a triangle or quadrilateral (`(s, t) ↦ (t, s)`).
    Reflection,
}

// Design: section 26 ("Finite elements"), Listing E1.
/// The key that uniquely identifies a reference finite element in [`Element::get`].
///
/// `degree` uses the polyset-superdegree convention: degree 1 is the lowest-order continuous
/// Lagrange, N1curl and Raviart–Thomas element, and degree 0 is the lowest-order discontinuous
/// (piecewise-constant) Lagrange element. See [Families and degrees].
///
/// [Families and degrees]: https://tetracl.github.io/tetraloma/fem/elements.html#families-and-degrees
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ElementKey {
    /// The finite-element family.
    pub family: Family,
    /// The reference cell type.
    pub cell: CellType,
    /// The polyset superdegree.
    pub degree: u32,
    /// The basis and DOF variant.
    pub variant: Variant,
}

/// One per-key slot in the process-wide cache: inserted under the map lock and initialised
/// outside it via `OnceLock`, guaranteeing each key is built strictly once without holding
/// the map lock across construction (so recursive lookups of other keys cannot deadlock).
type CacheSlot = Arc<OnceLock<Result<Arc<Element>, ElementError>>>;

static ELEMENT_CACHE: OnceLock<RwLock<HashMap<ElementKey, CacheSlot>>> = OnceLock::new();

fn element_cache() -> &'static RwLock<HashMap<ElementKey, CacheSlot>> {
    ELEMENT_CACHE.get_or_init(|| RwLock::new(HashMap::new()))
}

fn cache_get_or_build<F>(
    cache: &RwLock<HashMap<ElementKey, CacheSlot>>,
    key: ElementKey,
    build: F,
) -> Result<Arc<Element>, ElementError>
where
    F: FnOnce(ElementKey) -> Result<Element, ElementError>,
{
    if let Some(res) = cache
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .get(&key)
        .and_then(|slot| slot.get().cloned())
    {
        return res;
    }
    let slot = {
        let mut guard = cache.write().unwrap_or_else(|e| e.into_inner());
        Arc::clone(
            guard
                .entry(key)
                .or_insert_with(|| Arc::new(OnceLock::new())),
        )
    };
    slot.get_or_init(|| build(key).map(Arc::new)).clone()
}

fn get_dofs<'a>(
    table: &'a [Vec<Vec<usize>>],
    cell: CellType,
    method: &str,
    d: usize,
    e: usize,
) -> &'a [usize] {
    let entities = table.get(d).unwrap_or_else(|| {
        panic!(
            "{method}: {cell:?} has no sub-entities of dimension {d} (topological dimension is {})",
            table.len() - 1,
        )
    });
    entities.get(e).unwrap_or_else(|| {
        panic!(
            "{method}: {cell:?} has {} sub-entities of dimension {d}, not index {e}",
            entities.len(),
        )
    })
}

// Design: section 26 ("Finite elements"), Listing E1.
/// A Ciarlet finite element on one reference cell, in `f64`.
///
/// Obtain an element through [`Element::get`]. Each element is built once per [`ElementKey`]
/// and stored in a process-wide thread-safe cache, so repeated lookups return a handle to the
/// same allocation. See [Elements and DOFs].
///
/// # Example
///
/// ```
/// use tetraloma_dims::CellType;
/// use tetraloma_element::{Element, ElementKey, Family, MapType, Variant};
/// use tetraloma_refcell::NodeFamily;
///
/// let key = ElementKey {
///     family: Family::Lagrange,
///     cell: CellType::Tetrahedron,
///     degree: 2,
///     variant: Variant::Nodal(NodeFamily::Equispaced),
/// };
/// let el = Element::get(key)?;
/// assert_eq!(el.dim(), 10);
/// assert_eq!(el.reference_value_size(), 1);
/// assert_eq!(el.map_type(), MapType::Identity);
/// assert_eq!(el.entity_dofs(0, 0), &[0]);
/// assert_eq!(el.entity_dofs(1, 0), &[4]);
/// # Ok::<(), tetraloma_element::ElementError>(())
/// ```
///
/// [Elements and DOFs]: https://tetracl.github.io/tetraloma/fem/elements.html#elements-and-dofs
pub struct Element {
    key: ElementKey,
    map_type: MapType,
    reference_value_size: usize,
    dim: usize,
    discontinuous_only: bool,
    embedded_superdegree: u32,
    entity_dofs: Vec<Vec<Vec<usize>>>,
    entity_closure_dofs: Vec<Vec<Vec<usize>>>,
    coefficients: OnceLock<Vec<f64>>,
    interpolation_points: Vec<f64>,
    interpolation_matrix: OnceLock<Vec<f64>>,
    transformations: transform::BaseTransformations,
    tensor_factors: Option<TensorFactors>,
}

impl fmt::Debug for Element {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Element")
            .field("key", &self.key)
            .field("dim", &self.dim)
            .finish_non_exhaustive()
    }
}

impl Element {
    // Design: section 26 ("Finite elements"), Listing E1.
    /// Returns the finite element for `key`, building and caching it on first use.
    ///
    /// Repeated calls with the same `key` return clones of the same [`Arc<Element>`] from a
    /// process-wide thread-safe cache.
    ///
    /// Across the supported degree table:
    ///
    /// - [`Family::Lagrange`] with [`Variant::Nodal`] (`NodeFamily::Gll`) and
    ///   [`Variant::Legendre`] are validated to `10⁻¹²` across every degree up to `p = 10`
    ///   (pyramids: `p = 8`, `Legendre` only) for interpolation identity (plus orthonormal mass
    ///   matrices for `Legendre` and base transformations for `Nodal(Gll)`), and at sampled higher
    ///   degrees (`p = 12, 15` on triangles, tetrahedra and prisms; `p = 12, 16, 20` on intervals,
    ///   quadrilaterals and hexahedra) for interpolation identity and degree-`p` polynomial
    ///   reproduction (on sampled rows for high-degree prisms and hexahedra, and through the 1D
    ///   tensor factors, tensor-product interpolation points and orthonormal basis for hexahedral
    ///   `Legendre` so dense tables remain lazy). `Nodal(Equispaced)` is validated to `10⁻¹²` for
    ///   interpolation identity up to `p = 6` and for base transformations up to `p = 10`
    ///   (pyramids: `p = 8`); higher equispaced degrees up to each cell's maximum are also
    ///   accepted, but lose conditioning as `p` grows.
    /// - [`Family::N1curl`] and [`Family::RaviartThomas`] (`Variant::Legendre`, `p = 1..=15` on
    ///   triangles and tetrahedra; `p = 1..=20` on quadrilaterals and hexahedra) are validated to
    ///   `10⁻¹²` for interpolation identity across every degree up to `p = 10` (and space
    ///   reproduction to `10⁻¹¹`), de Rham inclusions and tensor-factor agreement up to `p = 8`,
    ///   inter-element continuity up to `p = 6`, and at sampled higher degrees (`p = 12, 15` on
    ///   simplices; `p = 12, 16, 20` on tensor cells, keeping dense tables lazy).
    ///
    /// See [Families and degrees].
    ///
    /// # Errors
    ///
    /// Returns [`ElementError::Unsupported`] if `key` is outside the supported table, or
    /// [`ElementError::RefCell`] if element construction fails (for example a singular dual
    /// matrix).
    ///
    /// # Panics
    ///
    /// Panics if an internal construction invariant is violated—specifically, if a nodal Lagrange
    /// base transformation does not classify as a pure permutation, or if an `N1curl` or
    /// `RaviartThomas` base transformation on an edge, a quadrilateral face, or a degree-1
    /// triangular face does not classify as a signed permutation within the crate's internal
    /// classification tolerance. Every supported key in the table satisfies these invariants.
    ///
    /// # Example
    ///
    /// ```
    /// use std::sync::Arc;
    /// use tetraloma_dims::CellType;
    /// use tetraloma_element::{Element, ElementKey, Family, Variant};
    /// use tetraloma_refcell::NodeFamily;
    ///
    /// let key = ElementKey {
    ///     family: Family::Lagrange,
    ///     cell: CellType::Quadrilateral,
    ///     degree: 3,
    ///     variant: Variant::Nodal(NodeFamily::Gll),
    /// };
    /// let a = Element::get(key)?;
    /// let b = Element::get(key)?;
    /// assert!(Arc::ptr_eq(&a, &b));
    /// assert_eq!(a.dim(), 16);
    /// # Ok::<(), tetraloma_element::ElementError>(())
    /// ```
    ///
    /// [Families and degrees]: https://tetracl.github.io/tetraloma/fem/elements.html#families-and-degrees
    pub fn get(key: ElementKey) -> Result<Arc<Element>, ElementError> {
        layout::validate_key(key)?;
        cache_get_or_build(element_cache(), key, Self::build)
    }

    fn build(key: ElementKey) -> Result<Self, ElementError> {
        match key.family {
            Family::Lagrange => {
                let dofs = layout::build_lagrange_layout(key);
                if tensor::is_tensor_cell(key.cell) {
                    let tf = tensor::build_lagrange_tensor_factors(key, dofs.dim)?;
                    let interpolation_points =
                        ciarlet::lagrange_interpolation_points(key.cell, key.degree, key.variant)?;
                    let transformations = transform::build_lagrange_transformations(
                        key,
                        dofs.dim,
                        &dofs.entity_dofs,
                        |pts| tensor::tabulate_tensor(key.cell, dofs.dim, &tf, pts, 0),
                    )?;
                    Ok(Self {
                        key,
                        map_type: MapType::Identity,
                        reference_value_size: 1,
                        dim: dofs.dim,
                        discontinuous_only: dofs.discontinuous_only,
                        embedded_superdegree: key.degree,
                        entity_dofs: dofs.entity_dofs,
                        entity_closure_dofs: dofs.entity_closure_dofs,
                        coefficients: OnceLock::new(),
                        interpolation_points,
                        interpolation_matrix: OnceLock::new(),
                        transformations,
                        tensor_factors: Some(tf),
                    })
                } else {
                    let data = ciarlet::build_lagrange_dense(key, dofs.dim)?;
                    let transformations = transform::build_lagrange_transformations(
                        key,
                        dofs.dim,
                        &dofs.entity_dofs,
                        |pts| {
                            ciarlet::tabulate_from_coefficients(
                                key.cell,
                                key.degree,
                                dofs.dim,
                                1,
                                &data.coefficients,
                                pts,
                                0,
                            )
                        },
                    )?;
                    Ok(Self {
                        key,
                        map_type: MapType::Identity,
                        reference_value_size: 1,
                        dim: dofs.dim,
                        discontinuous_only: dofs.discontinuous_only,
                        embedded_superdegree: key.degree,
                        entity_dofs: dofs.entity_dofs,
                        entity_closure_dofs: dofs.entity_closure_dofs,
                        coefficients: OnceLock::from(data.coefficients),
                        interpolation_points: data.interpolation_points,
                        interpolation_matrix: OnceLock::from(data.interpolation_matrix),
                        transformations,
                        tensor_factors: None,
                    })
                }
            }
            Family::N1curl | Family::RaviartThomas => {
                let dofs = layout::build_hcurl_hdiv_layout(key);
                let td = tdim(key.cell);
                let map_type = match key.family {
                    Family::N1curl => MapType::CovariantPiola,
                    Family::RaviartThomas => MapType::ContravariantPiola,
                    Family::Lagrange => unreachable!(),
                };
                if tensor::is_tensor_cell(key.cell) {
                    let tf = tensor::build_hcurl_hdiv_tensor_factors(key, dofs.dim);
                    let interpolation_points =
                        moments::interpolation_points(key.family, key.cell, key.degree);
                    let transformations = transform::build_hcurl_hdiv_transformations(
                        key,
                        &dofs.entity_dofs,
                        |sub_dofs, pts| {
                            tensor::tabulate_dofs_tensor(key.cell, dofs.dim, &tf, sub_dofs, pts)
                        },
                    )?;
                    Ok(Self {
                        key,
                        map_type,
                        reference_value_size: td,
                        dim: dofs.dim,
                        discontinuous_only: dofs.discontinuous_only,
                        embedded_superdegree: key.degree,
                        entity_dofs: dofs.entity_dofs,
                        entity_closure_dofs: dofs.entity_closure_dofs,
                        coefficients: OnceLock::new(),
                        interpolation_points,
                        interpolation_matrix: OnceLock::new(),
                        transformations,
                        tensor_factors: Some(tf),
                    })
                } else {
                    let data = simplex::build_simplex_hcurl_hdiv(key, dofs.dim)?;
                    let transformations = transform::build_hcurl_hdiv_transformations(
                        key,
                        &dofs.entity_dofs,
                        |sub_dofs, pts| {
                            ciarlet::tabulate_dofs_from_coefficients(
                                key.cell,
                                key.degree,
                                dofs.dim,
                                td,
                                &data.coefficients,
                                sub_dofs,
                                pts,
                            )
                        },
                    )?;
                    Ok(Self {
                        key,
                        map_type,
                        reference_value_size: td,
                        dim: dofs.dim,
                        discontinuous_only: dofs.discontinuous_only,
                        embedded_superdegree: key.degree,
                        entity_dofs: dofs.entity_dofs,
                        entity_closure_dofs: dofs.entity_closure_dofs,
                        coefficients: OnceLock::from(data.coefficients),
                        interpolation_points: data.interpolation_points,
                        interpolation_matrix: OnceLock::new(),
                        transformations,
                        tensor_factors: None,
                    })
                }
            }
        }
    }

    // Design: section 26 ("Finite elements"), Listing E1.
    /// The [`ElementKey`] this element was looked up with. See [Families and degrees].
    ///
    /// # Example
    ///
    /// ```
    /// use tetraloma_dims::CellType;
    /// use tetraloma_element::{Element, ElementKey, Family, Variant};
    ///
    /// let key = ElementKey {
    ///     family: Family::Lagrange,
    ///     cell: CellType::Interval,
    ///     degree: 2,
    ///     variant: Variant::Legendre,
    /// };
    /// assert_eq!(Element::get(key)?.key(), key);
    /// # Ok::<(), tetraloma_element::ElementError>(())
    /// ```
    ///
    /// [Families and degrees]: https://tetracl.github.io/tetraloma/fem/elements.html#families-and-degrees
    pub fn key(&self) -> ElementKey {
        self.key
    }

    // Design: section 26 ("Finite elements"), Listing E1, "Map types".
    /// The push-forward and pull-back map type of this element ([`MapType::Identity`] for
    /// [`Family::Lagrange`], [`MapType::CovariantPiola`] for [`Family::N1curl`], and
    /// [`MapType::ContravariantPiola`] for [`Family::RaviartThomas`]). See [Elements and DOFs].
    ///
    /// # Example
    ///
    /// ```
    /// use tetraloma_dims::CellType;
    /// use tetraloma_element::{Element, ElementKey, Family, MapType, Variant};
    /// use tetraloma_refcell::NodeFamily;
    ///
    /// let lag = Element::get(ElementKey {
    ///     family: Family::Lagrange,
    ///     cell: CellType::Triangle,
    ///     degree: 1,
    ///     variant: Variant::Nodal(NodeFamily::Equispaced),
    /// })?;
    /// let curl = Element::get(ElementKey {
    ///     family: Family::N1curl,
    ///     cell: CellType::Triangle,
    ///     degree: 1,
    ///     variant: Variant::Legendre,
    /// })?;
    /// assert_eq!(lag.map_type(), MapType::Identity);
    /// assert_eq!(curl.map_type(), MapType::CovariantPiola);
    /// # Ok::<(), tetraloma_element::ElementError>(())
    /// ```
    ///
    /// [Elements and DOFs]: https://tetracl.github.io/tetraloma/fem/elements.html#elements-and-dofs
    pub fn map_type(&self) -> MapType {
        self.map_type
    }

    // Design: section 26 ("Finite elements"), Listing E1.
    /// The number of scalar components of a reference basis function: `1` for [`Family::Lagrange`],
    /// and the cell's topological dimension for [`Family::N1curl`] and [`Family::RaviartThomas`].
    /// See [Elements and DOFs].
    ///
    /// # Example
    ///
    /// ```
    /// use tetraloma_dims::CellType;
    /// use tetraloma_element::{Element, ElementKey, Family, Variant};
    /// use tetraloma_refcell::NodeFamily;
    ///
    /// let lag = Element::get(ElementKey {
    ///     family: Family::Lagrange,
    ///     cell: CellType::Hexahedron,
    ///     degree: 2,
    ///     variant: Variant::Nodal(NodeFamily::Gll),
    /// })?;
    /// let curl = Element::get(ElementKey {
    ///     family: Family::N1curl,
    ///     cell: CellType::Hexahedron,
    ///     degree: 1,
    ///     variant: Variant::Legendre,
    /// })?;
    /// assert_eq!(lag.reference_value_size(), 1);
    /// assert_eq!(curl.reference_value_size(), 3);
    /// # Ok::<(), tetraloma_element::ElementError>(())
    /// ```
    ///
    /// [Elements and DOFs]: https://tetracl.github.io/tetraloma/fem/elements.html#elements-and-dofs
    pub fn reference_value_size(&self) -> usize {
        self.reference_value_size
    }

    // Design: section 26 ("Finite elements"), Listing E1.
    /// The number of degrees of freedom (the dimension of the element's function space).
    /// See [Elements and DOFs].
    ///
    /// # Example
    ///
    /// ```
    /// use tetraloma_dims::CellType;
    /// use tetraloma_element::{Element, ElementKey, Family, Variant};
    /// use tetraloma_refcell::NodeFamily;
    ///
    /// let key = ElementKey {
    ///     family: Family::Lagrange,
    ///     cell: CellType::Prism,
    ///     degree: 2,
    ///     variant: Variant::Nodal(NodeFamily::Equispaced),
    /// };
    /// assert_eq!(Element::get(key)?.dim(), 18);
    /// # Ok::<(), tetraloma_element::ElementError>(())
    /// ```
    ///
    /// [Elements and DOFs]: https://tetracl.github.io/tetraloma/fem/elements.html#elements-and-dofs
    pub fn dim(&self) -> usize {
        self.dim
    }

    // Design: section 26 ("Finite elements"), Listing E1.
    /// The local DOF indices associated with the interior of sub-entity `e` of dimension `d`,
    /// excluding its boundary. Across all `(d, e)`, these slices partition `0..self.dim()`.
    /// See [Elements and DOFs].
    ///
    /// # Panics
    ///
    /// Panics if `d` exceeds the cell's topological dimension or `e` is out of range for `d`.
    ///
    /// # Example
    ///
    /// ```
    /// use tetraloma_dims::CellType;
    /// use tetraloma_element::{Element, ElementKey, Family, Variant};
    /// use tetraloma_refcell::NodeFamily;
    ///
    /// let key = ElementKey {
    ///     family: Family::Lagrange,
    ///     cell: CellType::Triangle,
    ///     degree: 3,
    ///     variant: Variant::Nodal(NodeFamily::Equispaced),
    /// };
    /// let el = Element::get(key)?;
    /// assert_eq!(el.entity_dofs(0, 2), &[2]);
    /// assert_eq!(el.entity_dofs(1, 0), &[3, 4]);
    /// assert_eq!(el.entity_dofs(2, 0), &[9]);
    /// # Ok::<(), tetraloma_element::ElementError>(())
    /// ```
    ///
    /// [Elements and DOFs]: https://tetracl.github.io/tetraloma/fem/elements.html#elements-and-dofs
    pub fn entity_dofs(&self, d: usize, e: usize) -> &[usize] {
        get_dofs(&self.entity_dofs, self.key.cell, "entity_dofs", d, e)
    }

    // Design: section 26 ("Finite elements"), Listing E1.
    /// The local DOF indices on the closure of sub-entity `e` of dimension `d`: all DOFs
    /// belonging to `(d, e)` and every lower-dimensional sub-entity contained in it, in
    /// ascending dimension and sub-entity order. See [Elements and DOFs].
    ///
    /// # Panics
    ///
    /// Panics if `d` exceeds the cell's topological dimension or `e` is out of range for `d`.
    ///
    /// # Example
    ///
    /// ```
    /// use tetraloma_dims::CellType;
    /// use tetraloma_element::{Element, ElementKey, Family, Variant};
    /// use tetraloma_refcell::NodeFamily;
    ///
    /// let key = ElementKey {
    ///     family: Family::Lagrange,
    ///     cell: CellType::Triangle,
    ///     degree: 3,
    ///     variant: Variant::Nodal(NodeFamily::Equispaced),
    /// };
    /// assert_eq!(Element::get(key)?.entity_closure_dofs(1, 2), &[1, 2, 7, 8]);
    /// # Ok::<(), tetraloma_element::ElementError>(())
    /// ```
    ///
    /// [Elements and DOFs]: https://tetracl.github.io/tetraloma/fem/elements.html#elements-and-dofs
    pub fn entity_closure_dofs(&self, d: usize, e: usize) -> &[usize] {
        get_dofs(
            &self.entity_closure_dofs,
            self.key.cell,
            "entity_closure_dofs",
            d,
            e,
        )
    }

    // Design: section 26 ("Finite elements"), Listing E1, "Variants"; ADR-0072.
    /// Returns `true` if every DOF lies in the cell interior ([`Family::Lagrange`] with
    /// [`Variant::Legendre`] at every degree, and nodal [`Family::Lagrange`] at degree 0; always
    /// `false` for [`Family::N1curl`] and [`Family::RaviartThomas`]). See [Variants].
    ///
    /// # Example
    ///
    /// ```
    /// use tetraloma_dims::CellType;
    /// use tetraloma_element::{Element, ElementKey, Family, Variant};
    /// use tetraloma_refcell::NodeFamily;
    ///
    /// let p0 = Element::get(ElementKey {
    ///     family: Family::Lagrange,
    ///     cell: CellType::Triangle,
    ///     degree: 0,
    ///     variant: Variant::Nodal(NodeFamily::Gll),
    /// })?;
    /// let p2 = Element::get(ElementKey {
    ///     family: Family::Lagrange,
    ///     cell: CellType::Triangle,
    ///     degree: 2,
    ///     variant: Variant::Nodal(NodeFamily::Gll),
    /// })?;
    /// assert!(p0.discontinuous_only());
    /// assert!(!p2.discontinuous_only());
    /// # Ok::<(), tetraloma_element::ElementError>(())
    /// ```
    ///
    /// [Variants]: https://tetracl.github.io/tetraloma/fem/elements.html#variants
    pub fn discontinuous_only(&self) -> bool {
        self.discontinuous_only
    }

    // Design: section 26 ("Finite elements"), Listing E1.
    /// The smallest Lagrange degree whose space contains this element's space (equals
    /// [`ElementKey::degree`] for Lagrange, `N1curl` and `RaviartThomas`). See
    /// [Families and degrees].
    ///
    /// # Example
    ///
    /// ```
    /// use tetraloma_dims::CellType;
    /// use tetraloma_element::{Element, ElementKey, Family, Variant};
    /// use tetraloma_refcell::NodeFamily;
    ///
    /// let key = ElementKey {
    ///     family: Family::Lagrange,
    ///     cell: CellType::Pyramid,
    ///     degree: 3,
    ///     variant: Variant::Nodal(NodeFamily::Equispaced),
    /// };
    /// assert_eq!(Element::get(key)?.embedded_superdegree(), 3);
    /// # Ok::<(), tetraloma_element::ElementError>(())
    /// ```
    ///
    /// [Families and degrees]: https://tetracl.github.io/tetraloma/fem/elements.html#families-and-degrees
    pub fn embedded_superdegree(&self) -> u32 {
        self.embedded_superdegree
    }

    // Design: section 26 ("Finite elements"), Listing E1.
    /// Basis expansion coefficients in `tetraloma-refcell`'s orthonormal polynomial set,
    /// row-major `[dim][component][polyset]` (`[dim][reference_value_size · polyset_dim]`). On
    /// quadrilaterals and hexahedra, this table is assembled from the 1D tensor factors on first
    /// use. See [Tabulation] and [Tensor factors].
    ///
    /// # Example
    ///
    /// ```
    /// use tetraloma_dims::CellType;
    /// use tetraloma_element::{Element, ElementKey, Family, Variant};
    /// use tetraloma_refcell::NodeFamily;
    ///
    /// // On [0, 1], ψ₀ = 1 and ψ₁ = √3 (2ξ − 1), so φ₀ = 1 − ξ = ½ ψ₀ − ψ₁ / (2√3).
    /// let el = Element::get(ElementKey {
    ///     family: Family::Lagrange,
    ///     cell: CellType::Interval,
    ///     degree: 1,
    ///     variant: Variant::Nodal(NodeFamily::Equispaced),
    /// })?;
    /// let c = el.coefficients();
    /// assert_eq!(c.len(), 4);
    /// assert!((c[0] - 0.5).abs() < 1e-15);
    /// assert!((c[1] + 0.5 / 3.0_f64.sqrt()).abs() < 1e-15);
    /// # Ok::<(), tetraloma_element::ElementError>(())
    /// ```
    ///
    /// [Tabulation]: https://tetracl.github.io/tetraloma/fem/elements.html#tabulation
    /// [Tensor factors]: https://tetracl.github.io/tetraloma/fem/elements.html#tensor-factors
    pub fn coefficients(&self) -> &[f64] {
        self.coefficients.get_or_init(|| {
            let tf = self
                .tensor_factors
                .as_ref()
                .expect("non-tensor element coefficients are initialised eagerly");
            tensor::assemble_coefficients(self.key, self.dim, tf)
        })
    }

    // Design: section 26 ("Finite elements"), Listing E1, "Derivative orders"; ADR-0072.
    /// Tabulates basis values (`nderivs == 0`) or values and first partial derivatives
    /// (`nderivs == 1`) at flat node-major `points` (`[num_points][tdim]`), returning entries in
    /// `[derivative][point][basis][component]` order. See [Tabulation].
    ///
    /// # Errors
    ///
    /// Returns [`ElementError::RefCell`] wrapping `UnsupportedDerivativeOrder` if `nderivs > 1`
    /// or `PointsShape` if `points.len()` is not a multiple of the cell's topological dimension.
    ///
    /// # Example
    ///
    /// ```
    /// use tetraloma_dims::CellType;
    /// use tetraloma_element::{Element, ElementKey, Family, Variant};
    /// use tetraloma_refcell::NodeFamily;
    ///
    /// let el = Element::get(ElementKey {
    ///     family: Family::Lagrange,
    ///     cell: CellType::Triangle,
    ///     degree: 1,
    ///     variant: Variant::Nodal(NodeFamily::Equispaced),
    /// })?;
    /// let tab = el.tabulate(&[1.0 / 3.0, 1.0 / 3.0], 1)?;
    /// assert_eq!((tab.nderivs, tab.num_points, tab.dim, tab.value_size), (1, 1, 3, 1));
    /// assert!(tab.values[0..3].iter().all(|&v| (v - 1.0 / 3.0).abs() < 1e-14));
    /// assert!(tab.values[3..6].iter().zip([-1.0, 1.0, 0.0]).all(|(&g, w)| (g - w).abs() < 1e-14));
    ///
    /// let curl = Element::get(ElementKey {
    ///     family: Family::N1curl,
    ///     cell: CellType::Triangle,
    ///     degree: 1,
    ///     variant: Variant::Legendre,
    /// })?;
    /// let vtab = curl.tabulate(&[0.25, 0.25], 0)?;
    /// assert_eq!((vtab.nderivs, vtab.num_points, vtab.dim, vtab.value_size), (0, 1, 3, 2));
    /// # Ok::<(), tetraloma_element::ElementError>(())
    /// ```
    ///
    /// [Tabulation]: https://tetracl.github.io/tetraloma/fem/elements.html#tabulation
    pub fn tabulate(
        &self,
        points: &[f64],
        nderivs: u32,
    ) -> Result<ElementTabulation, ElementError> {
        if let Some(tf) = &self.tensor_factors {
            tensor::tabulate_tensor(self.key.cell, self.dim, tf, points, nderivs)
        } else {
            ciarlet::tabulate_from_coefficients(
                self.key.cell,
                self.key.degree,
                self.dim,
                self.reference_value_size,
                self.coefficients(),
                points,
                nderivs,
            )
        }
    }

    // Design: section 26 ("Finite elements"), Listing E1.
    /// Reference sample points `[m][tdim]` paired with [`Element::interpolation_matrix`] so that
    /// the DOF vector of a reference function û is `M û(points)`. See [Interpolation].
    ///
    /// # Example
    ///
    /// ```
    /// use tetraloma_dims::CellType;
    /// use tetraloma_element::{Element, ElementKey, Family, Variant};
    /// use tetraloma_refcell::NodeFamily;
    ///
    /// let el = Element::get(ElementKey {
    ///     family: Family::Lagrange,
    ///     cell: CellType::Interval,
    ///     degree: 2,
    ///     variant: Variant::Nodal(NodeFamily::Equispaced),
    /// })?;
    /// assert_eq!(el.interpolation_points(), &[0.0, 1.0, 0.5]);
    /// # Ok::<(), tetraloma_element::ElementError>(())
    /// ```
    ///
    /// [Interpolation]: https://tetracl.github.io/tetraloma/fem/elements.html#interpolation
    pub fn interpolation_points(&self) -> &[f64] {
        &self.interpolation_points
    }

    // Design: section 26 ("Finite elements"), Listing E1.
    /// Row-major interpolation matrix M of shape `[dim][point][component]`
    /// (`[dim][m · reference_value_size]`) mapping samples `û(interpolation_points())` in
    /// `[point][component]` order to DOF values. Assembled on first use for all quadrilateral and
    /// hexahedral elements and for simplex `N1curl` and `RaviartThomas` elements. See
    /// [Interpolation] and [Tensor factors].
    ///
    /// # Example
    ///
    /// ```
    /// use tetraloma_dims::CellType;
    /// use tetraloma_element::{Element, ElementKey, Family, Variant};
    ///
    /// let el = Element::get(ElementKey {
    ///     family: Family::N1curl,
    ///     cell: CellType::Triangle,
    ///     degree: 2,
    ///     variant: Variant::Legendre,
    /// })?;
    /// let (dim, vs) = (el.dim(), el.reference_value_size());
    /// let (pts, mat) = (el.interpolation_points(), el.interpolation_matrix());
    /// let (m, tab) = (pts.len() / 2, el.tabulate(pts, 0)?);
    /// for i in 0..dim {
    ///     let mut diag = 0.0;
    ///     for q in 0..m {
    ///         for c in 0..vs {
    ///             diag += mat[(i * m + q) * vs + c] * tab.values[(q * dim + i) * vs + c];
    ///         }
    ///     }
    ///     assert!((diag - 1.0).abs() < 1e-12);
    /// }
    /// # Ok::<(), tetraloma_element::ElementError>(())
    /// ```
    ///
    /// [Interpolation]: https://tetracl.github.io/tetraloma/fem/elements.html#interpolation
    /// [Tensor factors]: https://tetracl.github.io/tetraloma/fem/elements.html#tensor-factors
    pub fn interpolation_matrix(&self) -> &[f64] {
        self.interpolation_matrix
            .get_or_init(|| match self.key.family {
                Family::N1curl | Family::RaviartThomas => moments::assemble_interpolation_matrix(
                    self.key.family,
                    self.key.cell,
                    self.key.degree,
                    self.dim,
                ),
                Family::Lagrange => {
                    let _ = self
                        .tensor_factors
                        .as_ref()
                        .expect("non-tensor Lagrange interpolation_matrix is initialised eagerly");
                    tensor::assemble_interpolation_matrix(self.key, self.dim)
                }
            })
    }

    // Design: section 26 ("Finite elements", "DOF transformations"), Listing E1.
    /// The classification of this element's sub-entity DOF transformations.
    ///
    /// Returns [`TransformationKind::Identity`] when every base transformation is trivial (such as
    /// Lagrange elements of degree at most 2, intervals, and discontinuous `Legendre` elements),
    /// [`TransformationKind::SignedPermutation`] when every transformation is a signed permutation
    /// and at least one is non-trivial, and [`TransformationKind::Dense`] when at least one
    /// transformation is a dense block. See [Classification].
    ///
    /// # Example
    ///
    /// ```
    /// use tetraloma_dims::CellType;
    /// use tetraloma_element::{Element, ElementKey, Family, TransformationKind, Variant};
    /// use tetraloma_refcell::NodeFamily;
    ///
    /// let p2 = Element::get(ElementKey {
    ///     family: Family::Lagrange,
    ///     cell: CellType::Triangle,
    ///     degree: 2,
    ///     variant: Variant::Nodal(NodeFamily::Gll),
    /// })?;
    /// let p3 = Element::get(ElementKey {
    ///     family: Family::Lagrange,
    ///     cell: CellType::Triangle,
    ///     degree: 3,
    ///     variant: Variant::Nodal(NodeFamily::Gll),
    /// })?;
    /// let tet_curl = Element::get(ElementKey {
    ///     family: Family::N1curl,
    ///     cell: CellType::Tetrahedron,
    ///     degree: 2,
    ///     variant: Variant::Legendre,
    /// })?;
    /// assert_eq!(p2.transformation_kind(), TransformationKind::Identity);
    /// assert_eq!(p3.transformation_kind(), TransformationKind::SignedPermutation);
    /// assert_eq!(tet_curl.transformation_kind(), TransformationKind::Dense);
    /// # Ok::<(), tetraloma_element::ElementError>(())
    /// ```
    ///
    /// [Classification]: https://tetracl.github.io/tetraloma/fem/dof-transformations.html#classification
    pub fn transformation_kind(&self) -> TransformationKind {
        self.transformations.kind
    }

    // Design: section 26 ("Finite elements", "DOF transformations"), Listing E1.
    /// The base DOF transformation for sub-entities of type `entity` under `generator`, or `None`
    /// if the cell has no lower-dimensional sub-entities of that type, the element places no
    /// interior DOFs on them, or `generator` does not apply to `entity`.
    ///
    /// See [Base transformations] for the generator definitions and [Neighbouring cells] for how
    /// they compose from a cell's orientation bits.
    ///
    /// # Example
    ///
    /// ```
    /// use tetraloma_dims::CellType;
    /// use tetraloma_element::{
    ///     BaseTransformation, Element, ElementKey, Family, Generator, Variant,
    /// };
    /// use tetraloma_refcell::NodeFamily;
    ///
    /// let el = Element::get(ElementKey {
    ///     family: Family::Lagrange,
    ///     cell: CellType::Tetrahedron,
    ///     degree: 4,
    ///     variant: Variant::Nodal(NodeFamily::Equispaced),
    /// })?;
    /// assert_eq!(
    ///     el.base_transformation(CellType::Interval, Generator::Reversal),
    ///     Some(&BaseTransformation::SignedPermutation {
    ///         perm: vec![2, 1, 0],
    ///         negate: vec![false, false, false],
    ///     })
    /// );
    /// assert_eq!(
    ///     el.base_transformation(CellType::Triangle, Generator::Rotation),
    ///     Some(&BaseTransformation::SignedPermutation {
    ///         perm: vec![2, 0, 1],
    ///         negate: vec![false, false, false],
    ///     })
    /// );
    /// assert!(el.base_transformation(CellType::Quadrilateral, Generator::Rotation).is_none());
    /// # Ok::<(), tetraloma_element::ElementError>(())
    /// ```
    ///
    /// [Base transformations]: https://tetracl.github.io/tetraloma/fem/dof-transformations.html#base-transformations
    /// [Neighbouring cells]: https://tetracl.github.io/tetraloma/fem/dof-transformations.html#neighbouring-cells
    pub fn base_transformation(
        &self,
        entity: CellType,
        generator: Generator,
    ) -> Option<&BaseTransformation> {
        self.transformations.get(entity, generator)
    }

    // Design: section 26 ("Finite elements", "Tensor factors"), Listing E1.
    /// Tensor-product decomposition into one-dimensional factors on quadrilaterals and hexahedra,
    /// or `None` on all other reference cells. See [Tensor factors].
    ///
    /// # Example
    ///
    /// ```
    /// use tetraloma_dims::CellType;
    /// use tetraloma_element::{Element, ElementKey, Factor1d, Family, Variant};
    /// use tetraloma_refcell::NodeFamily;
    ///
    /// let hex = Element::get(ElementKey {
    ///     family: Family::Lagrange,
    ///     cell: CellType::Hexahedron,
    ///     degree: 3,
    ///     variant: Variant::Nodal(NodeFamily::Gll),
    /// })?;
    /// let tf = hex.tensor_factors().expect("hexahedron has tensor factors");
    /// assert_eq!(tf.factors[0], vec![(Factor1d::NodalH1(NodeFamily::Gll), 3); 3]);
    ///
    /// let rtcf = Element::get(ElementKey {
    ///     family: Family::RaviartThomas,
    ///     cell: CellType::Quadrilateral,
    ///     degree: 2,
    ///     variant: Variant::Legendre,
    /// })?;
    /// let rtf = rtcf.tensor_factors().expect("quadrilateral has tensor factors");
    /// assert_eq!(rtf.factors[0], vec![(Factor1d::MomentH1, 2), (Factor1d::LegendreL2, 1)]);
    /// assert_eq!(rtf.negate, vec![true, false]);
    ///
    /// let tri = Element::get(ElementKey {
    ///     family: Family::Lagrange,
    ///     cell: CellType::Triangle,
    ///     degree: 3,
    ///     variant: Variant::Nodal(NodeFamily::Gll),
    /// })?;
    /// assert!(tri.tensor_factors().is_none());
    /// # Ok::<(), tetraloma_element::ElementError>(())
    /// ```
    ///
    /// [Tensor factors]: https://tetracl.github.io/tetraloma/fem/elements.html#tensor-factors
    pub fn tensor_factors(&self) -> Option<&TensorFactors> {
        self.tensor_factors.as_ref()
    }

    #[cfg(test)]
    pub(crate) fn lazy_tables_initialised(&self) -> (bool, bool) {
        (
            self.coefficients.get().is_some(),
            self.interpolation_matrix.get().is_some(),
        )
    }
}

// Design: section 26 ("Finite elements"), Listing E1, "Derivative orders"; ADR-0072.
/// Basis values and (optionally) first partial derivatives returned by [`Element::tabulate`].
///
/// Entries in `values` are laid out as `[derivative][point][basis][component]`, where derivative
/// block `0` holds values and (when `nderivs == 1`) block `1 + d` holds ∂φ/∂ξ_d. See [Tabulation].
///
/// # Example
///
/// ```
/// use tetraloma_dims::CellType;
/// use tetraloma_element::{Element, ElementKey, Family, Variant};
/// use tetraloma_refcell::NodeFamily;
///
/// let el = Element::get(ElementKey {
///     family: Family::Lagrange,
///     cell: CellType::Quadrilateral,
///     degree: 1,
///     variant: Variant::Nodal(NodeFamily::Equispaced),
/// })?;
/// let tab = el.tabulate(&[0.5, 0.5], 1)?;
/// assert_eq!((tab.nderivs, tab.num_points, tab.dim, tab.value_size), (1, 1, 4, 1));
/// assert_eq!(tab.values.len(), 3 * 1 * 4 * 1);
/// # Ok::<(), tetraloma_element::ElementError>(())
/// ```
///
/// [Tabulation]: https://tetracl.github.io/tetraloma/fem/elements.html#tabulation
#[derive(Clone, Debug, PartialEq)]
pub struct ElementTabulation {
    /// Highest derivative order stored (`0` for values only; `1` for values and first derivatives).
    pub nderivs: u32,
    /// Number of evaluation points.
    pub num_points: usize,
    /// Number of basis functions (`Element::dim`).
    pub dim: usize,
    /// Number of reference components per basis function (`Element::reference_value_size`).
    pub value_size: usize,
    /// Flat table in `[derivative][point][basis][component]` order.
    pub values: Vec<f64>,
}

// Design: section 26 ("Finite elements", "DOF transformations"), Listing E1.
/// A base DOF transformation acting on the interior DOFs of one sub-entity.
///
/// Returned by [`Element::base_transformation`]. Applying a transformation `M` to a sub-entity's
/// canonical DOF vector `x` produces the cell-local vector `y = M x`. See [Base transformations].
///
/// [Base transformations]: https://tetracl.github.io/tetraloma/fem/dof-transformations.html#base-transformations
#[derive(Clone, Debug, PartialEq)]
pub enum BaseTransformation {
    /// A signed permutation matrix: `y[i] = −x[perm[i]]` if `negate[i]`, else `x[perm[i]]`.
    SignedPermutation {
        /// Source index in the canonical sub-entity DOF ordering for each local DOF `i`.
        perm: Vec<u32>,
        /// Whether entry `i` is negated (`false` everywhere for Lagrange elements; may be `true`
        /// for `N1curl` and `RaviartThomas`).
        negate: Vec<bool>,
    },
    /// A row-major `n × n` dense matrix block: `y[i] = Σ_j matrix[i * n + j] * x[j]`.
    ///
    /// Constructed on triangular faces of tetrahedral [`Family::N1curl`] and
    /// [`Family::RaviartThomas`] elements at degree `p ≥ 2`.
    Dense {
        /// Number of interior DOFs on the sub-entity.
        n: usize,
        /// Row-major `n × n` entries.
        matrix: Vec<f64>,
    },
}

#[cfg(test)]
mod tests {
    use std::error::Error;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::{Arc, Barrier};

    use tetraloma_dims::CellType;
    use tetraloma_refcell::{NodeFamily, RefCellError, tdim};

    use super::*;

    /// Independent literal Lagrange dimensions for degrees 0..=3 on each cell (Appendix A.4).
    const CELL_DIMS_0_TO_3: [(CellType, [usize; 4]); 7] = [
        (CellType::Interval, [1, 2, 3, 4]),
        (CellType::Triangle, [1, 3, 6, 10]),
        (CellType::Quadrilateral, [1, 4, 9, 16]),
        (CellType::Tetrahedron, [1, 4, 10, 20]),
        (CellType::Hexahedron, [1, 8, 27, 64]),
        (CellType::Prism, [1, 6, 18, 40]),
        (CellType::Pyramid, [1, 5, 14, 30]),
    ];

    fn lagrange(cell: CellType, degree: u32, variant: Variant) -> ElementKey {
        ElementKey {
            family: Family::Lagrange,
            cell,
            degree,
            variant,
        }
    }

    #[test]
    fn cache_builds_strictly_once_and_returns_same_arc_across_threads() {
        let local_cache = Arc::new(RwLock::new(HashMap::new()));
        let builds = Arc::new(AtomicUsize::new(0));
        let barrier = Arc::new(Barrier::new(8));
        let key = lagrange(CellType::Triangle, 4, Variant::Nodal(NodeFamily::Gll));

        let handles: Vec<_> = (0..8)
            .map(|_| {
                let c = Arc::clone(&local_cache);
                let b = Arc::clone(&builds);
                let bar = Arc::clone(&barrier);
                std::thread::spawn(move || {
                    bar.wait();
                    cache_get_or_build(&c, key, |k| {
                        b.fetch_add(1, Ordering::SeqCst);
                        Element::build(k)
                    })
                    .unwrap()
                })
            })
            .collect();
        let results: Vec<Arc<Element>> = handles.into_iter().map(|h| h.join().unwrap()).collect();
        assert_eq!(builds.load(Ordering::SeqCst), 1);
        assert!(results[1..].iter().all(|el| Arc::ptr_eq(&results[0], el)));

        // Global cache also returns identical handles across threads.
        let global: Vec<Arc<Element>> = (0..8)
            .map(|_| std::thread::spawn(move || Element::get(key).unwrap()))
            .collect::<Vec<_>>()
            .into_iter()
            .map(|h| h.join().unwrap())
            .collect();
        assert!(global[1..].iter().all(|el| Arc::ptr_eq(&global[0], el)));

        // A failed build is also cached so the closure runs strictly once.
        let err_cache = RwLock::new(HashMap::new());
        let err_builds = AtomicUsize::new(0);
        let want_err = ElementError::RefCell(RefCellError::Singular);
        for _ in 0..2 {
            let got = cache_get_or_build(&err_cache, key, |_| {
                err_builds.fetch_add(1, Ordering::SeqCst);
                Err(want_err.clone())
            })
            .unwrap_err();
            assert_eq!(got, want_err);
        }
        assert_eq!(err_builds.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn lagrange_accessors_and_degree_zero_behaviour() {
        // Keep degrees <= 3 on 3D cells here so non-tensor dense builds stay fast; high-degree
        // hexahedra are tested in `tensor::tests`.
        for (cell, expected_dims) in CELL_DIMS_0_TO_3 {
            let td = tdim(cell);
            let variants: &[Variant] = if cell == CellType::Pyramid {
                &[Variant::Nodal(NodeFamily::Equispaced), Variant::Legendre]
            } else {
                &[
                    Variant::Nodal(NodeFamily::Equispaced),
                    Variant::Nodal(NodeFamily::Gll),
                    Variant::Legendre,
                ]
            };
            for &variant in variants {
                for (degree, &want_dim) in expected_dims.iter().enumerate() {
                    let degree = degree as u32;
                    let key = lagrange(cell, degree, variant);
                    let el = Element::get(key).unwrap();
                    assert_eq!(el.key(), key);
                    assert_eq!(el.map_type(), MapType::Identity);
                    assert_eq!(el.reference_value_size(), 1);
                    assert_eq!(el.dim(), want_dim, "{key:?}");
                    assert_eq!(el.embedded_superdegree(), degree);
                    assert_eq!(
                        el.discontinuous_only(),
                        matches!(variant, Variant::Legendre) || degree == 0
                    );
                    if degree == 0 {
                        assert_eq!(el.entity_dofs(td, 0), &[0]);
                        assert_eq!(el.entity_closure_dofs(td, 0), &[0]);
                        for d in 0..td {
                            assert!(el.entity_dofs(d, 0).is_empty());
                            assert!(el.entity_closure_dofs(d, 0).is_empty());
                        }
                    }
                }
            }
        }
        // Independent literal dimensions at the upper degree boundary of small cells.
        for (cell, max_p, want_dim) in [
            (CellType::Interval, 20, 21),
            (CellType::Triangle, 15, 136),
            (CellType::Pyramid, 8, 285),
        ] {
            let el = Element::get(lagrange(
                cell,
                max_p,
                Variant::Nodal(NodeFamily::Equispaced),
            ))
            .unwrap();
            assert_eq!(el.dim(), want_dim, "{cell:?} p={max_p}");
        }
    }

    #[test]
    fn error_display_source_and_from_refcell() {
        let unsupported = Element::get(ElementKey {
            family: Family::N1curl,
            cell: CellType::Prism,
            degree: 1,
            variant: Variant::Legendre,
        })
        .unwrap_err();
        assert!(unsupported.to_string().contains("N1curl"));
        assert!(unsupported.source().is_none());

        let inner = RefCellError::UnsupportedDerivativeOrder(2);
        let wrapped: ElementError = inner.into();
        assert_eq!(wrapped, ElementError::RefCell(inner));
        assert_eq!(wrapped.to_string(), inner.to_string());
        assert!(wrapped.source().is_some());
    }

    #[test]
    fn hcurl_hdiv_accessors_tensor_factors_and_lazy_tables() {
        for family in [Family::N1curl, Family::RaviartThomas] {
            let want_map = match family {
                Family::N1curl => MapType::CovariantPiola,
                Family::RaviartThomas => MapType::ContravariantPiola,
                Family::Lagrange => unreachable!(),
            };
            for cell in [
                CellType::Triangle,
                CellType::Quadrilateral,
                CellType::Tetrahedron,
                CellType::Hexahedron,
            ] {
                let td = tdim(cell);
                let is_tensor = tensor::is_tensor_cell(cell);
                for degree in [1u32, 2, 3] {
                    let key = ElementKey {
                        family,
                        cell,
                        degree,
                        variant: Variant::Legendre,
                    };
                    let fresh = Element::build(key).unwrap();
                    assert_eq!(
                        fresh.lazy_tables_initialised(),
                        (!is_tensor, false),
                        "{key:?}: before calling coefficients/interpolation_matrix"
                    );
                    let el = Element::get(key).unwrap();
                    assert_eq!(el.key(), key);
                    assert_eq!(el.map_type(), want_map);
                    assert_eq!(el.reference_value_size(), td);
                    assert_eq!(el.embedded_superdegree(), degree);
                    assert!(!el.discontinuous_only());
                    if is_tensor {
                        assert_eq!(
                            el.tensor_factors(),
                            Some(&tensor::build_hcurl_hdiv_tensor_factors(key, el.dim())),
                            "{key:?}: Element::get tensor_factors matches A11 builder"
                        );
                    } else {
                        assert!(el.tensor_factors().is_none());
                    }
                    // Accessing interpolation_matrix initialises the lazy cache on both simplices
                    // and tensor cells.
                    let m = fresh.interpolation_points().len() / td;
                    assert_eq!(fresh.interpolation_matrix().len(), fresh.dim() * m * td);
                    assert_eq!(fresh.lazy_tables_initialised(), (!is_tensor, true));
                    let _ = fresh.coefficients();
                    assert_eq!(fresh.lazy_tables_initialised(), (true, true));
                }
            }
            // High-degree simplex vector elements keep interpolation_matrix lazy even after build
            // and tabulation.
            for (cell, degree) in [(CellType::Triangle, 15), (CellType::Tetrahedron, 12)] {
                let key = ElementKey {
                    family,
                    cell,
                    degree,
                    variant: Variant::Legendre,
                };
                let fresh = Element::build(key).unwrap();
                let pt = vec![0.2; tdim(cell)];
                let _ = fresh.tabulate(&pt, 0).unwrap();
                assert_eq!(
                    fresh.lazy_tables_initialised(),
                    (true, false),
                    "{key:?}: simplex interpolation_matrix stays lazy"
                );
            }
        }
    }

    #[test]
    #[should_panic(expected = "entity_dofs: Triangle has no sub-entities of dimension 3")]
    fn entity_dofs_panics_on_dim_out_of_range() {
        let el = Element::get(lagrange(
            CellType::Triangle,
            1,
            Variant::Nodal(NodeFamily::Equispaced),
        ))
        .unwrap();
        let _ = el.entity_dofs(3, 0);
    }

    #[test]
    #[should_panic(expected = "entity_dofs: Triangle has 3 sub-entities of dimension 1")]
    fn entity_dofs_panics_on_index_out_of_range() {
        let el = Element::get(lagrange(
            CellType::Triangle,
            1,
            Variant::Nodal(NodeFamily::Equispaced),
        ))
        .unwrap();
        let _ = el.entity_dofs(1, 3);
    }

    #[test]
    #[should_panic(expected = "entity_closure_dofs: Interval has no sub-entities of dimension 2")]
    fn entity_closure_dofs_panics_on_dim_out_of_range() {
        let el = Element::get(lagrange(
            CellType::Interval,
            1,
            Variant::Nodal(NodeFamily::Equispaced),
        ))
        .unwrap();
        let _ = el.entity_closure_dofs(2, 0);
    }

    #[test]
    #[should_panic(expected = "entity_closure_dofs: Interval has 2 sub-entities of dimension 0")]
    fn entity_closure_dofs_panics_on_index_out_of_range() {
        let el = Element::get(lagrange(
            CellType::Interval,
            1,
            Variant::Nodal(NodeFamily::Equispaced),
        ))
        .unwrap();
        let _ = el.entity_closure_dofs(0, 2);
    }
}
