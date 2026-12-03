//! Static names of cell types, node families and quadrature types in `GridError`s, and the
//! mapping of `RefCellError` and `ElementError` onto `GridError` (ADR-0012; ADR-0081).

use tetraloma_dims::CellType;
use tetraloma_element::ElementError;
use tetraloma_refcell::{NodeFamily, QuadratureType, RefCellError};
use tetraloma_topology::GridError;

// Dependency rule 7: workspace helper shared with tetraloma-function (docs/plans/M14.md, T1).
/// The canonical name of a cell type in errors: its `CellType` variant name.
///
/// Not part of the stable API; exposed for workspace crates that construct `GridError` values.
#[doc(hidden)]
pub fn cell_name(cell: CellType) -> &'static str {
    match cell {
        CellType::Point => "Point",
        CellType::Interval => "Interval",
        CellType::Triangle => "Triangle",
        CellType::Quadrilateral => "Quadrilateral",
        CellType::Tetrahedron => "Tetrahedron",
        CellType::Hexahedron => "Hexahedron",
        CellType::Prism => "Prism",
        CellType::Pyramid => "Pyramid",
    }
}

// Dependency rule 7: workspace helper shared with tetraloma-function (docs/plans/M14.md, T1).
/// The canonical name of a node family in errors.
///
/// Not part of the stable API; exposed for workspace crates that construct `GridError` values.
#[doc(hidden)]
pub fn node_family_name(family: NodeFamily) -> &'static str {
    match family {
        NodeFamily::Equispaced => "Equispaced",
        NodeFamily::Gll => "Gll",
        _ => "unknown",
    }
}

/// The name of a quadrature rule type in errors.
fn quadrature_type_name(kind: QuadratureType) -> &'static str {
    match kind {
        QuadratureType::Default => "Default",
        QuadratureType::Gauss => "Gauss",
        QuadratureType::Symmetric => "Symmetric",
        QuadratureType::GaussLobatto => "GaussLobatto",
        _ => "unknown",
    }
}

/// `GridError` of an element tetraloma-refcell does not offer.
///
/// # Panics
///
/// On the other `RefCellError`s, which a valid element and a well-shaped point array never
/// produce.
pub(crate) fn element_error(e: RefCellError) -> GridError {
    match e {
        RefCellError::UnsupportedNodeFamily { cell, family } => GridError::UnsupportedNodeFamily {
            cell: cell_name(cell),
            family: node_family_name(family),
        },
        RefCellError::UnsupportedDegree { cell, degree } => GridError::UnsupportedDegree {
            cell: cell_name(cell),
            degree,
        },
        other => unreachable!("tetraloma-refcell returned {other}"),
    }
}

/// `GridError` of a quadrature rule tetraloma-refcell does not offer.
///
/// # Panics
///
/// On the other `RefCellError`s, which `quadrature_rule` never returns.
pub(crate) fn quadrature_error(e: RefCellError) -> GridError {
    match e {
        RefCellError::UnsupportedQuadratureType { cell, kind } => {
            GridError::UnsupportedQuadratureType {
                cell: cell_name(cell),
                kind: quadrature_type_name(kind),
            }
        }
        RefCellError::UnsupportedDegree { cell, degree } => GridError::UnsupportedDegree {
            cell: cell_name(cell),
            degree,
        },
        other => unreachable!("tetraloma-refcell returned {other}"),
    }
}

/// `GridError` of an `Element::get` error for a Lagrange coordinate element.
///
/// # Panics
///
/// On errors that a Lagrange coordinate element lookup never produces.
pub(crate) fn element_get_error(e: ElementError) -> GridError {
    match e {
        ElementError::Unsupported { cell, degree, .. } => GridError::UnsupportedDegree {
            cell: cell_name(cell),
            degree,
        },
        ElementError::RefCell(e) => element_error(e),
        other => unreachable!("tetraloma-element returned {other}"),
    }
}

/// `GridError` of an `Element::tabulate` error.
///
/// # Panics
///
/// On errors that a valid element and a well-shaped point array never produce.
pub(crate) fn element_tabulation_error(e: ElementError) -> GridError {
    match e {
        ElementError::RefCell(RefCellError::UnsupportedDerivativeOrder(n)) => {
            GridError::UnsupportedDerivativeOrder(n)
        }
        other => unreachable!("tetraloma-element returned {other}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cell_and_node_family_names_match_variants() {
        for (cell, want) in [
            (CellType::Point, "Point"),
            (CellType::Interval, "Interval"),
            (CellType::Triangle, "Triangle"),
            (CellType::Quadrilateral, "Quadrilateral"),
            (CellType::Tetrahedron, "Tetrahedron"),
            (CellType::Hexahedron, "Hexahedron"),
            (CellType::Prism, "Prism"),
            (CellType::Pyramid, "Pyramid"),
        ] {
            assert_eq!(cell_name(cell), want);
        }
        assert_eq!(node_family_name(NodeFamily::Equispaced), "Equispaced");
        assert_eq!(node_family_name(NodeFamily::Gll), "Gll");
    }

    #[test]
    fn refcell_errors_map_to_static_names() {
        let e = element_error(RefCellError::UnsupportedNodeFamily {
            cell: CellType::Pyramid,
            family: NodeFamily::Gll,
        });
        assert!(matches!(
            e,
            GridError::UnsupportedNodeFamily {
                cell: "Pyramid",
                family: "Gll"
            }
        ));
        let e = element_error(RefCellError::UnsupportedDegree {
            cell: CellType::Prism,
            degree: 0,
        });
        assert!(matches!(
            e,
            GridError::UnsupportedDegree {
                cell: "Prism",
                degree: 0
            }
        ));
        for (kind, name) in [
            (QuadratureType::Default, "Default"),
            (QuadratureType::Gauss, "Gauss"),
            (QuadratureType::Symmetric, "Symmetric"),
            (QuadratureType::GaussLobatto, "GaussLobatto"),
        ] {
            let e = quadrature_error(RefCellError::UnsupportedQuadratureType {
                cell: CellType::Pyramid,
                kind,
            });
            assert!(
                matches!(
                    e,
                    GridError::UnsupportedQuadratureType {
                        cell: "Pyramid",
                        kind: k,
                    } if k == name
                ),
                "{kind:?}: {e}"
            );
        }
        let e = quadrature_error(RefCellError::UnsupportedDegree {
            cell: CellType::Triangle,
            degree: 61,
        });
        assert!(matches!(
            e,
            GridError::UnsupportedDegree {
                cell: "Triangle",
                degree: 61
            }
        ));
        let e = element_tabulation_error(ElementError::RefCell(
            RefCellError::UnsupportedDerivativeOrder(2),
        ));
        assert!(matches!(e, GridError::UnsupportedDerivativeOrder(2)));
        let e = element_get_error(ElementError::Unsupported {
            family: tetraloma_element::Family::Lagrange,
            cell: CellType::Quadrilateral,
            degree: 21,
            variant: tetraloma_element::Variant::Nodal(NodeFamily::Equispaced),
        });
        assert!(matches!(
            e,
            GridError::UnsupportedDegree {
                cell: "Quadrilateral",
                degree: 21
            }
        ));
        let e = element_get_error(ElementError::RefCell(RefCellError::UnsupportedNodeFamily {
            cell: CellType::Pyramid,
            family: NodeFamily::Gll,
        }));
        assert!(matches!(
            e,
            GridError::UnsupportedNodeFamily {
                cell: "Pyramid",
                family: "Gll"
            }
        ));
        let e = element_get_error(ElementError::RefCell(RefCellError::UnsupportedDegree {
            cell: CellType::Hexahedron,
            degree: 0,
        }));
        assert!(matches!(
            e,
            GridError::UnsupportedDegree {
                cell: "Hexahedron",
                degree: 0
            }
        ));
    }
}
