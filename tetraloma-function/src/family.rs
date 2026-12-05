// Design: section 28, Listing F1; ADR-0071, ADR-0085.
//! Element families, continuity and space-argument validation.

use std::sync::Arc;

use tetraloma_dims::CellType;
use tetraloma_element::{Element, ElementError, ElementKey, Family, MapType, Variant};
use tetraloma_geometry::{cell_name, map_refcell_error};
use tetraloma_refcell::{NodeFamily, num_sub_entities, tdim};
use tetraloma_topology::{GridError, Result};

// Design: section 28, Listing F1.
/// Whether a function space shares degrees of freedom across neighbouring cells.
///
/// See [Element families and continuity] for how continuity interacts with element families,
/// variants and entity creation.
///
/// # Example
///
/// ```
/// use tetraloma_dims::CellType;
/// use tetraloma_element::{Family, Variant};
/// use tetraloma_function::{Continuity, ElementFamily};
/// use tetraloma_refcell::NodeFamily;
///
/// let p2 = ElementFamily {
///     family: Family::Lagrange,
///     degree: 2,
///     variant: Variant::Nodal(NodeFamily::Equispaced),
///     map: None,
/// };
/// assert_eq!(p2.dof_dimensions(&[CellType::Triangle], Continuity::Continuous), [1]);
/// assert!(p2.dof_dimensions(&[CellType::Triangle], Continuity::Discontinuous).is_empty());
/// ```
///
/// [Element families and continuity]: https://tetracl.github.io/tetraloma/fem/function-spaces.html#element-families-and-continuity
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Continuity {
    /// Degrees of freedom on shared vertices, edges and faces are shared between neighbouring
    /// cells, enforcing inter-element continuity.
    Continuous,
    /// Every cell owns an independent set of degrees of freedom; no sub-entity topology is
    /// required.
    Discontinuous,
}

// Design: section 28, Listing F1; ADR-0085.
/// A finite-element family, polyset superdegree, variant and optional map override across all
/// cell types of a mesh.
///
/// Pairing an `ElementFamily` with a [`Continuity`] selects one [`Element`] per cell block and
/// determines which intermediate mesh entities must exist before building a function space.
/// `map` overrides the family's default [`MapType`] when the function space evaluates or
/// maps fields: use `None` for the family's own map, or `Some(MapType::L2Piola)` for
/// discontinuous [`Family::Lagrange`] spaces only. See [Element families and continuity].
///
/// # Example
///
/// ```
/// use tetraloma_dims::CellType;
/// use tetraloma_element::{Family, MapType, Variant};
/// use tetraloma_function::ElementFamily;
/// use tetraloma_topology::GridError;
///
/// let rt1 = ElementFamily {
///     family: Family::RaviartThomas,
///     degree: 1,
///     variant: Variant::Legendre,
///     map: None,
/// };
/// let el = rt1.element(CellType::Tetrahedron)?;
/// assert_eq!((el.dim(), el.map_type()), (4, MapType::ContravariantPiola));
/// # Ok::<(), GridError>(())
/// ```
///
/// [Element families and continuity]: https://tetracl.github.io/tetraloma/fem/function-spaces.html#element-families-and-continuity
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ElementFamily {
    /// The finite-element family (such as [`Family::Lagrange`], [`Family::N1curl`] or
    /// [`Family::RaviartThomas`]).
    pub family: Family,
    /// The polyset superdegree (from 1 for continuous spaces, and from 0 for discontinuous
    /// Lagrange).
    pub degree: u32,
    /// The basis and DOF variant ([`Variant::Nodal`] or [`Variant::Legendre`]).
    pub variant: Variant,
    /// Optional map override: `None` for the family's default map, or `Some(MapType::L2Piola)`
    /// for discontinuous [`Family::Lagrange`] only.
    pub map: Option<MapType>,
}

impl ElementFamily {
    // Design: section 28, Listing F1; ADR-0085.
    /// Returns the cached reference [`Element`] of this family on `cell`.
    ///
    /// The returned [`Element`] carries its family's natural [`MapType`]; any [`map`](Self::map)
    /// override is validated here and applied by the function space. See
    /// [Element families and continuity] for supported families, variants, degree ranges and
    /// map overrides.
    ///
    /// # Errors
    ///
    /// - [`GridError::SpaceMismatch`] if [`map`](Self::map) is `Some(_)` other than
    ///   `Some(MapType::L2Piola)` on [`Family::Lagrange`].
    /// - [`GridError::UnsupportedElement`] if `(family, cell, degree, variant)` is outside the
    ///   supported element table or cannot be constructed, or the matching reference-cell
    ///   `GridError` variant if reference-cell validation fails.
    ///
    /// # Example
    ///
    /// ```
    /// use tetraloma_dims::CellType;
    /// use tetraloma_element::{Family, MapType, Variant};
    /// use tetraloma_function::ElementFamily;
    /// use tetraloma_refcell::NodeFamily;
    /// use tetraloma_topology::GridError;
    ///
    /// let p2 = ElementFamily {
    ///     family: Family::Lagrange,
    ///     degree: 2,
    ///     variant: Variant::Nodal(NodeFamily::Equispaced),
    ///     map: None,
    /// };
    /// let tri = p2.element(CellType::Triangle)?;
    /// assert_eq!((tri.dim(), tri.map_type()), (6, MapType::Identity));
    /// # Ok::<(), GridError>(())
    /// ```
    ///
    /// [Element families and continuity]: https://tetracl.github.io/tetraloma/fem/function-spaces.html#element-families-and-continuity
    pub fn element(&self, cell: CellType) -> Result<Arc<Element>> {
        validate_map(self.family, self.map)?;
        let key = ElementKey {
            family: self.family,
            cell,
            degree: self.degree,
            variant: self.variant,
        };
        Element::get(key).map_err(|err| map_element_error(key, err))
    }

    // Design: section 28, Listing F1; ADR-0085.
    /// Sorted, deduplicated intermediate entity dimensions `1 ≤ d < tdim(cell)` that carry
    /// degrees of freedom for `cells` under `continuity`.
    ///
    /// Vertices (`d = 0`) and cells (`d = tdim`) are already present on every mesh, so only
    /// intermediate dimensions (edges and faces) appear here. Returns an empty vector for
    /// [`Continuity::Discontinuous`] and for degree-1 continuous Lagrange; unsupported cell types
    /// (and invalid [`map`](Self::map) overrides) contribute no dimensions. This method inspects
    /// element layouts without validating continuity compatibility. See
    /// [Element families and continuity].
    ///
    /// # Example
    ///
    /// ```
    /// use tetraloma_dims::CellType;
    /// use tetraloma_element::{Family, Variant};
    /// use tetraloma_function::{Continuity, ElementFamily};
    /// use tetraloma_refcell::NodeFamily;
    ///
    /// let p2 = ElementFamily {
    ///     family: Family::Lagrange,
    ///     degree: 2,
    ///     variant: Variant::Nodal(NodeFamily::Equispaced),
    ///     map: None,
    /// };
    /// assert_eq!(p2.dof_dimensions(&[CellType::Tetrahedron], Continuity::Continuous), [1]);
    /// assert!(p2.dof_dimensions(&[CellType::Tetrahedron], Continuity::Discontinuous).is_empty());
    ///
    /// let rt1 = ElementFamily {
    ///     family: Family::RaviartThomas,
    ///     degree: 1,
    ///     variant: Variant::Legendre,
    ///     map: None,
    /// };
    /// assert_eq!(rt1.dof_dimensions(&[CellType::Tetrahedron], Continuity::Continuous), [2]);
    /// ```
    ///
    /// [Element families and continuity]: https://tetracl.github.io/tetraloma/fem/function-spaces.html#element-families-and-continuity
    pub fn dof_dimensions(&self, cells: &[CellType], continuity: Continuity) -> Vec<usize> {
        if continuity == Continuity::Discontinuous {
            return Vec::new();
        }
        let mut dims = Vec::new();
        for &cell in cells {
            let Ok(el) = self.element(cell) else {
                continue;
            };
            let td = tdim(cell);
            for d in 1..td {
                if !dims.contains(&d)
                    && (0..num_sub_entities(cell, d)).any(|e| !el.entity_dofs(d, e).is_empty())
                {
                    dims.push(d);
                }
            }
        }
        dims.sort_unstable();
        dims
    }
}

fn family_name(family: Family) -> &'static str {
    match family {
        Family::Lagrange => "Lagrange",
        Family::N1curl => "N1curl",
        Family::RaviartThomas => "RaviartThomas",
        _ => "unknown",
    }
}

fn variant_name(variant: Variant) -> &'static str {
    match variant {
        Variant::Nodal(NodeFamily::Equispaced) => "Nodal(Equispaced)",
        Variant::Nodal(NodeFamily::Gll) => "Nodal(Gll)",
        Variant::Nodal(_) => "Nodal(unknown)",
        Variant::Legendre => "Legendre",
    }
}

fn validate_map(family: Family, map: Option<MapType>) -> Result<()> {
    match (family, map) {
        (_, None) | (Family::Lagrange, Some(MapType::L2Piola)) => Ok(()),
        (_, Some(MapType::L2Piola)) => Err(GridError::SpaceMismatch(
            "MapType::L2Piola override is supported for Family::Lagrange only",
        )),
        (_, Some(_)) => Err(GridError::SpaceMismatch(
            "ElementFamily::map must be None or Some(MapType::L2Piola) for Family::Lagrange",
        )),
    }
}

// Delegates direct `RefCellError -> GridError` variants to `tetraloma_geometry::map_refcell_error`;
// any other construction failure (such as `RefCellError::Singular`) falls back to `UnsupportedElement`.
pub(crate) fn map_element_error(key: ElementKey, err: ElementError) -> GridError {
    let unsupported = |family, cell, degree, variant| GridError::UnsupportedElement {
        family: family_name(family),
        cell: cell_name(cell),
        degree,
        variant: variant_name(variant),
    };
    match err {
        ElementError::Unsupported {
            family,
            cell,
            degree,
            variant,
        } => unsupported(family, cell, degree, variant),
        ElementError::RefCell(e) => map_refcell_error(e)
            .unwrap_or_else(|| unsupported(key.family, key.cell, key.degree, key.variant)),
        _ => unsupported(key.family, key.cell, key.degree, key.variant),
    }
}

// Dependency rule 7: workspace helper shared with `tetraloma` (`Mesh::create_entities_for`,
// M14 gate G5).
/// Validates `family` and `continuity` against every cell type in `cells` and returns the
/// resolved reference elements.
///
/// Not part of the stable API; exposed for workspace crates (`tetraloma`).
#[doc(hidden)]
pub fn validate_family_cells(
    family: ElementFamily,
    continuity: Continuity,
    cells: &[CellType],
) -> Result<Vec<Arc<Element>>> {
    validate_map(family.family, family.map)?;
    if continuity == Continuity::Continuous && family.map == Some(MapType::L2Piola) {
        return Err(GridError::SpaceMismatch(
            "MapType::L2Piola requires Continuity::Discontinuous",
        ));
    }
    let mut elements = Vec::with_capacity(cells.len());
    for &cell in cells {
        let el = family.element(cell)?;
        if continuity == Continuity::Continuous && el.discontinuous_only() {
            return Err(GridError::SpaceMismatch(
                "discontinuous-only element cannot be used in a continuous space",
            ));
        }
        elements.push(el);
    }
    Ok(elements)
}

pub(crate) fn validate_space_args(
    family: ElementFamily,
    continuity: Continuity,
    block_shape: &[usize],
    cells: &[CellType],
) -> Result<Vec<Arc<Element>>> {
    if block_shape.len() > 2 || block_shape.iter().any(|&n| !(1..=3).contains(&n)) {
        return Err(GridError::SpaceMismatch(
            "block_shape must have rank 0, 1 or 2 with extents in 1..=3",
        ));
    }
    validate_family_cells(family, continuity, cells)
}

#[cfg(test)]
mod tests {
    use super::*;
    use CellType::*;
    use Family::*;
    use MapType::*;
    use tetraloma_refcell::{NodeFamily::*, QuadratureType, RefCellError};

    fn ef(family: Family, degree: u32, variant: Variant, map: Option<MapType>) -> ElementFamily {
        ElementFamily {
            family,
            degree,
            variant,
            map,
        }
    }

    #[test]
    fn element_covers_all_family_variant_cell_degree_boundaries() {
        let (eq, gll, leg) = (
            Variant::Nodal(Equispaced),
            Variant::Nodal(Gll),
            Variant::Legendre,
        );
        // (cell, sample_hi_deg, max_deg, has_gll); Tet/Prism cap sample_hi to keep debug runs fast.
        for (cell, hi, max_deg, has_gll) in [
            (Interval, 20, 20, true),
            (Triangle, 15, 15, true),
            (Quadrilateral, 20, 20, true),
            (Tetrahedron, 3, 15, true),
            (Hexahedron, 20, 20, true),
            (Prism, 3, 15, true),
            (Pyramid, 8, 8, false),
        ] {
            for (v, ok) in [(eq, true), (leg, true), (gll, has_gll)] {
                for deg in [0, 1, hi] {
                    assert_eq!(ef(Lagrange, deg, v, None).element(cell).is_ok(), ok);
                }
                assert!(matches!(
                    ef(Lagrange, max_deg + 1, v, None).element(cell),
                    Err(GridError::UnsupportedElement { family: "Lagrange", degree, .. })
                        if degree == max_deg + 1
                ));
            }
        }
        assert!(matches!(
            ef(Lagrange, 2, gll, None).element(Pyramid),
            Err(GridError::UnsupportedElement {
                family: "Lagrange",
                cell: "Pyramid",
                degree: 2,
                variant: "Nodal(Gll)",
            })
        ));
        assert!(matches!(
            ef(Lagrange, 9, eq, None).element(Pyramid),
            Err(GridError::UnsupportedElement {
                family: "Lagrange",
                cell: "Pyramid",
                degree: 9,
                variant: "Nodal(Equispaced)",
            })
        ));
        for fam in [Lagrange, N1curl, RaviartThomas] {
            assert!(matches!(
                ef(fam, 1, leg, None).element(Point),
                Err(GridError::UnsupportedElement { cell: "Point", .. })
            ));
        }
        for (fam, name) in [(N1curl, "N1curl"), (RaviartThomas, "RaviartThomas")] {
            for (cell, hi, max_deg) in [
                (Triangle, 15, 15),
                (Quadrilateral, 20, 20),
                (Tetrahedron, 3, 15),
                (Hexahedron, 20, 20),
            ] {
                assert!(ef(fam, 1, leg, None).element(cell).is_ok());
                assert!(ef(fam, hi, leg, None).element(cell).is_ok());
                for bad in [0, max_deg + 1] {
                    assert!(matches!(
                        ef(fam, bad, leg, None).element(cell),
                        Err(GridError::UnsupportedElement { family, degree, variant: "Legendre", .. })
                            if family == name && degree == bad
                    ));
                }
                for v in [eq, gll] {
                    assert!(matches!(
                        ef(fam, 1, v, None).element(cell),
                        Err(GridError::UnsupportedElement { family, .. }) if family == name
                    ));
                }
            }
            for cell in [Interval, Prism, Pyramid] {
                assert!(matches!(
                    ef(fam, 1, leg, None).element(cell),
                    Err(GridError::UnsupportedElement { family, .. }) if family == name
                ));
            }
        }
    }

    #[test]
    fn map_overrides_and_refcell_error_mapping() {
        let (eq, leg) = (Variant::Nodal(Equispaced), Variant::Legendre);
        assert!(ef(Lagrange, 2, eq, Some(L2Piola)).element(Triangle).is_ok());
        assert!(
            ef(Lagrange, 0, leg, Some(L2Piola))
                .element(Tetrahedron)
                .is_ok()
        );
        for bad in [
            ef(Lagrange, 1, eq, Some(Identity)),
            ef(Lagrange, 1, eq, Some(CovariantPiola)),
            ef(Lagrange, 1, eq, Some(ContravariantPiola)),
            ef(N1curl, 1, leg, Some(L2Piola)),
            ef(N1curl, 1, leg, Some(CovariantPiola)),
            ef(RaviartThomas, 1, leg, Some(L2Piola)),
            ef(RaviartThomas, 1, leg, Some(ContravariantPiola)),
        ] {
            assert!(matches!(
                bad.element(Triangle),
                Err(GridError::SpaceMismatch(_))
            ));
        }
        let key = ElementKey {
            family: Lagrange,
            cell: Pyramid,
            degree: 2,
            variant: Variant::Nodal(Gll),
        };
        let map = |e| map_element_error(key, ElementError::RefCell(e));
        assert!(matches!(
            map(RefCellError::UnsupportedNodeFamily {
                cell: Pyramid,
                family: Gll
            }),
            GridError::UnsupportedNodeFamily {
                cell: "Pyramid",
                family: "Gll"
            }
        ));
        assert!(matches!(
            map(RefCellError::UnsupportedDegree {
                cell: Prism,
                degree: 0
            }),
            GridError::UnsupportedDegree {
                cell: "Prism",
                degree: 0
            }
        ));
        assert!(matches!(
            map(RefCellError::UnsupportedDerivativeOrder(2)),
            GridError::UnsupportedDerivativeOrder(2)
        ));
        assert!(matches!(
            map(RefCellError::UnsupportedQuadratureType {
                cell: Pyramid,
                kind: QuadratureType::Symmetric,
            }),
            GridError::UnsupportedQuadratureType {
                cell: "Pyramid",
                kind: "Symmetric",
            }
        ));
        assert!(matches!(
            map(RefCellError::CellMismatch {
                expected: Triangle,
                found: Quadrilateral
            }),
            GridError::CellMismatch {
                expected: "Triangle",
                found: "Quadrilateral"
            }
        ));
        assert!(matches!(
            map(RefCellError::Singular),
            GridError::UnsupportedElement {
                family: "Lagrange",
                cell: "Pyramid",
                degree: 2,
                variant: "Nodal(Gll)",
            }
        ));
    }

    #[test]
    fn dof_dimensions_covers_1d_2d_3d_mixed_and_discontinuous() {
        let (eq, leg) = (Variant::Nodal(Equispaced), Variant::Legendre);
        let (c, dc) = (Continuity::Continuous, Continuity::Discontinuous);
        let lag = |p| ef(Lagrange, p, eq, None);
        let n1 = |p| ef(N1curl, p, leg, None);
        let rt = |p| ef(RaviartThomas, p, leg, None);
        let cases: &[(ElementFamily, &[CellType], Continuity, &[usize])] = &[
            (lag(1), &[Interval], c, &[]),
            (lag(3), &[Interval], c, &[]),
            (lag(1), &[Triangle], c, &[]),
            (lag(2), &[Triangle, Quadrilateral], c, &[1]),
            (n1(1), &[Triangle], c, &[1]),
            (rt(1), &[Quadrilateral], c, &[1]),
            (lag(1), &[Tetrahedron], c, &[]),
            (lag(2), &[Tetrahedron], c, &[1]),
            (lag(2), &[Hexahedron], c, &[1, 2]),
            (lag(2), &[Prism], c, &[1, 2]),
            (lag(2), &[Pyramid], c, &[1, 2]),
            (lag(2), &[Tetrahedron, Pyramid, Hexahedron], c, &[1, 2]),
            (lag(3), &[Tetrahedron], c, &[1, 2]),
            (rt(1), &[Tetrahedron], c, &[2]),
            (rt(2), &[Hexahedron], c, &[2]),
            (n1(1), &[Tetrahedron], c, &[1]),
            (n1(2), &[Tetrahedron], c, &[1, 2]),
            (ef(Lagrange, 2, leg, None), &[Tetrahedron], c, &[]),
            (lag(3), &[Tetrahedron], dc, &[]),
            (n1(2), &[Tetrahedron], dc, &[]),
            (rt(2), &[Hexahedron], dc, &[]),
            (n1(1), &[Pyramid, Tetrahedron], c, &[1]),
            (lag(2), &[], c, &[]),
        ];
        for &(f, cells, cont, want) in cases {
            assert_eq!(f.dof_dimensions(cells, cont), want, "{f:?} {cells:?}");
        }
    }

    #[test]
    fn validate_family_cells_checks_map_continuity_and_cells() {
        let (eq, leg) = (Variant::Nodal(Equispaced), Variant::Legendre);
        let (c, dc) = (Continuity::Continuous, Continuity::Discontinuous);
        let els = validate_family_cells(ef(Lagrange, 2, eq, None), c, &[Triangle, Quadrilateral])
            .unwrap();
        assert_eq!(els.len(), 2);
        assert!(
            validate_family_cells(ef(Lagrange, 0, leg, Some(L2Piola)), dc, &[Triangle]).is_ok()
        );
        assert!(validate_family_cells(ef(Lagrange, 1, eq, None), c, &[]).is_ok());
        for bad in [
            ef(Lagrange, 0, eq, None),
            ef(Lagrange, 2, leg, None),
            ef(Lagrange, 2, eq, Some(L2Piola)),
            ef(N1curl, 1, leg, Some(L2Piola)),
            ef(Lagrange, 1, eq, Some(Identity)),
        ] {
            assert!(matches!(
                validate_family_cells(bad, c, &[Triangle]),
                Err(GridError::SpaceMismatch(_))
            ));
        }
        assert!(matches!(
            validate_family_cells(ef(N1curl, 1, leg, None), c, &[Tetrahedron, Pyramid]),
            Err(GridError::UnsupportedElement {
                family: "N1curl",
                cell: "Pyramid",
                ..
            })
        ));
        assert!(matches!(
            validate_family_cells(ef(Lagrange, 2, eq, Some(L2Piola)), c, &[]),
            Err(GridError::SpaceMismatch(_))
        ));
    }

    #[test]
    fn validate_space_args_checks_continuity_map_and_block_shape() {
        let (eq, leg) = (Variant::Nodal(Equispaced), Variant::Legendre);
        let (c, dc) = (Continuity::Continuous, Continuity::Discontinuous);
        let tri = &[Triangle];
        for shape in [&[][..], &[1][..], &[3][..], &[2, 2][..], &[3, 3][..]] {
            assert_eq!(
                validate_space_args(ef(Lagrange, 2, eq, None), c, shape, tri)
                    .unwrap()
                    .len(),
                1
            );
        }
        assert!(validate_space_args(ef(Lagrange, 0, leg, Some(L2Piola)), dc, &[], tri).is_ok());
        for bad in [&[0][..], &[4][..], &[2, 0][..], &[1, 4][..], &[1, 1, 1][..]] {
            assert!(matches!(
                validate_space_args(ef(Lagrange, 1, eq, None), c, bad, tri),
                Err(GridError::SpaceMismatch(_))
            ));
        }
        for f in [
            ef(Lagrange, 0, eq, None),
            ef(Lagrange, 2, leg, None),
            ef(Lagrange, 2, eq, Some(L2Piola)),
        ] {
            assert!(matches!(
                validate_space_args(f, c, &[], tri),
                Err(GridError::SpaceMismatch(_))
            ));
        }
        assert!(matches!(
            validate_space_args(ef(Lagrange, 2, eq, Some(L2Piola)), c, &[], &[]),
            Err(GridError::SpaceMismatch(_))
        ));
    }
}
