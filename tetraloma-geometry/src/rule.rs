//! `QuadRule` (Listing B4b).

use cubecl::prelude::Client;
use tetraloma_device::{Real, check_precision};
use tetraloma_dims::{CellType, TopoDim};
use tetraloma_refcell::{QuadratureType, gauss_rule, quadrature_rule};
use tetraloma_topology::{GridError, Result};

use crate::names::{cell_name, quadrature_error};
use crate::sumfact::TensorFactors;
use crate::{DeviceGrid, PointSet};

/// The distinct cell types of `cells`, in order of first appearance.
pub(crate) fn distinct<C: PartialEq + Copy>(cells: impl IntoIterator<Item = C>) -> Vec<C> {
    let mut out = Vec::new();
    for c in cells {
        if !out.contains(&c) {
            out.push(c);
        }
    }
    out
}

// Design: "Geometry", "Tabulation and quadrature", Listing B4b; section 27, Listing Q1; ADR-0081.
/// A quadrature rule on the reference cells of one dimension: one [`PointSet`] per cell type,
/// so that one rule serves a mesh with several cell types.
///
/// [`QuadRule::new`] selects the rule family via [`QuadratureType`] (symmetric rules on simplices,
/// Gauss rules on every cell, or Gauss–Lobatto rules on intervals, quadrilaterals and hexahedra);
/// [`QuadRule::gauss`] and [`QuadRule::for_grid`] build Gauss rules. A rule of degree k integrates
/// polynomials of degree k exactly. [Quadrature rules] gives the details, and [Rules] shows how
/// to use them on a mesh.
///
/// # Example
///
/// ```
/// use tetraloma_dims::{Cell2, D2};
/// use tetraloma_geometry::{QuadRule, QuadratureType};
///
/// // `client`: a CubeCL client, for example `cubecl::Device::cpu()?.client()`.
/// # let client = tetraloma_testing::test_client();
/// let rule = QuadRule::<f32, D2>::new(
///     &client,
///     &[Cell2::Triangle, Cell2::Quadrilateral],
///     4,
///     QuadratureType::Default,
/// )
/// .unwrap();
/// // Default uses the 6-point symmetric rule on the degree-4 triangle; weights sum to area 1/2.
/// let tri = rule.get(Cell2::Triangle).unwrap();
/// assert_eq!(tri.len(), 6);
/// let area: f64 = tri.weights().iter().sum();
/// assert!((area - 0.5).abs() < 1e-14);
/// ```
///
/// [Quadrature rules]: https://tetracl.github.io/tetraloma/concepts/quadrature.html#quadrature-rules
/// [Rules]: https://tetracl.github.io/tetraloma/tutorials/quadrature.html#rules
pub struct QuadRule<F: Real, TD: TopoDim> {
    sets: Vec<PointSet<F, TD>>,
}

impl<F: Real, TD: TopoDim> QuadRule<F, TD> {
    // Design: section 27 ("Quadrature rules and point sets"), Listing Q1; ADR-0081.
    /// Quadrature rules of `kind` exact for polynomials of `degree`, for the given cell types.
    ///
    /// A repeated cell type gets one point set; the sets keep the order of first appearance. The
    /// points and weights stay on the host in f64; the weights are also uploaded to `client`,
    /// narrowed to `F`. Tensor rules (`Default`, `Gauss` and `GaussLobatto` on quadrilaterals and
    /// hexahedra; `Default` and `Gauss` on prisms) record their tensor factors for sum-factorised
    /// evaluation. See [Quadrature rules] and [Rules].
    ///
    /// # Errors
    ///
    /// `UnsupportedPrecision` if the client does not support `F`; `UnsupportedQuadratureType` if
    /// `kind` is not offered on one of `cells`; `UnsupportedDegree` if `degree` lies outside the
    /// supported range of `kind`; allocation and device errors.
    ///
    /// # Example
    ///
    /// ```
    /// use tetraloma_dims::{Cell2, D2};
    /// use tetraloma_geometry::{QuadRule, QuadratureType};
    ///
    /// // `client`: a CubeCL client, for example `cubecl::Device::cpu()?.client()`.
    /// # let client = tetraloma_testing::test_client();
    /// let rule = QuadRule::<f32, D2>::new(
    ///     &client,
    ///     &[Cell2::Quadrilateral],
    ///     3,
    ///     QuadratureType::GaussLobatto,
    /// )
    /// .unwrap();
    /// // 3 Gauss–Lobatto points per direction (exact to degree 3).
    /// assert_eq!(rule.get(Cell2::Quadrilateral).unwrap().len(), 9);
    /// ```
    ///
    /// [Quadrature rules]: https://tetracl.github.io/tetraloma/concepts/quadrature.html#quadrature-rules
    /// [Rules]: https://tetracl.github.io/tetraloma/tutorials/quadrature.html#rules
    pub fn new(
        client: &Client,
        cells: &[TD::Cell],
        degree: u32,
        kind: QuadratureType,
    ) -> Result<Self> {
        check_precision::<F>(client)?;
        let sets = distinct(cells.iter().copied())
            .into_iter()
            .map(|cell| {
                let cell_type: CellType = cell.into();
                let rule = quadrature_rule(cell_type, degree, kind).map_err(quadrature_error)?;
                let set = PointSet::new(client, cell, rule.points, rule.weights)?;
                // Tensor rules on quadrilaterals and hexahedra (Gauss/Default and GaussLobatto)
                // record their 1D factor, and the prism's Gauss/Default rule records its triangle
                // and interval Gauss factors (ADR-0042, item 5; ADR-0081).
                Ok(match (cell_type, kind) {
                    (
                        CellType::Quadrilateral | CellType::Hexahedron,
                        QuadratureType::Default
                        | QuadratureType::Gauss
                        | QuadratureType::GaussLobatto,
                    ) => {
                        let line = quadrature_rule(CellType::Interval, degree, kind)
                            .map_err(quadrature_error)?
                            .points;
                        set.with_tensor(TensorFactors::cube(TD::N, &line))
                    }
                    // `quadrature_rule(Prism, _, Default)` delegates to `gauss_rule` (triangle
                    // Gauss × interval Gauss), which `with_tensor` checks pointwise.
                    (CellType::Prism, QuadratureType::Default | QuadratureType::Gauss) => {
                        let triangle =
                            quadrature_rule(CellType::Triangle, degree, QuadratureType::Gauss)
                                .map_err(quadrature_error)?
                                .points;
                        let line =
                            quadrature_rule(CellType::Interval, degree, QuadratureType::Gauss)
                                .map_err(quadrature_error)?
                                .points;
                        set.with_tensor(TensorFactors::prism(&triangle, &line))
                    }
                    _ => set,
                })
            })
            .collect::<Result<_>>()?;
        Ok(Self { sets })
    }

    /// Gauss rules exact for polynomials of `degree`, for the given cell types.
    ///
    /// Equivalent to [`QuadRule::new`] with [`QuadratureType::Gauss`]: each rule has
    /// m = ⌊degree / 2⌋ + 1 points per direction, for degrees 0–60. A repeated cell type gets one
    /// point set; the sets keep the order of first appearance. The points and weights stay on
    /// the host in f64; the weights are also uploaded to `client`, narrowed to `F`. See
    /// [Quadrature rules].
    ///
    /// # Errors
    ///
    /// `UnsupportedPrecision` if the client does not support `F`; `UnsupportedDegree` if `degree`
    /// exceeds 60; allocation and device errors.
    ///
    /// # Example
    ///
    /// ```
    /// use tetraloma_dims::{Cell3, D3};
    /// use tetraloma_geometry::QuadRule;
    ///
    /// // `client`: a CubeCL client, for example `cubecl::Device::cpu()?.client()`.
    /// # let client = tetraloma_testing::test_client();
    /// let rule = QuadRule::<f32, D3>::gauss(&client, &[Cell3::Hexahedron], 3).unwrap();
    /// // 2 Gauss points per direction.
    /// assert_eq!(rule.get(Cell3::Hexahedron).unwrap().len(), 8);
    /// ```
    ///
    /// [Quadrature rules]: https://tetracl.github.io/tetraloma/concepts/quadrature.html#quadrature-rules
    pub fn gauss(client: &Client, cells: &[TD::Cell], degree: u32) -> Result<Self> {
        Self::new(client, cells, degree, QuadratureType::Gauss)
    }

    /// Gauss rules of `degree` for every cell type of `grid`'s cell blocks, on the grid's
    /// client.
    ///
    /// This is the usual way to make a rule for a mesh; see [Rules].
    ///
    /// # Errors
    ///
    /// As [`gauss`](QuadRule::gauss).
    ///
    /// # Example
    ///
    /// ```
    /// use tetraloma::prelude::*;
    ///
    /// // `mesh`: the unit cube in pyramids and tetrahedra, one block per cell type, on the
    /// // test device; the tutorial "Building a mesh" shows how to make one.
    /// # let client = tetraloma_testing::test_client();
    /// # let mesh = tetraloma_testing::mixed_box(1, 1).build::<f32, D3, D3>(&client)?;
    /// let rule = QuadRule::for_grid(&mesh, 2)?;
    /// for block in mesh.cell_blocks() {
    ///     assert_eq!(rule.get(block.cell)?.cell(), block.cell);
    /// }
    /// # Ok::<(), GridError>(())
    /// ```
    ///
    /// [Rules]: https://tetracl.github.io/tetraloma/tutorials/quadrature.html#rules
    pub fn for_grid<G: DeviceGrid<F = F, TD = TD>>(grid: &G, degree: u32) -> Result<Self> {
        let cells: Vec<TD::Cell> = grid.cell_blocks().iter().map(|b| b.cell).collect();
        Self::gauss(grid.client(), &cells, degree)
    }

    /// Gauss rules of `degree` without the `QuadRule::new` degree-60 cap, for internal callers
    /// (such as `orient`, which integrates at Gauss degree 3p for arbitrary geometry degree p).
    pub(crate) fn for_grid_gauss_unbounded<G: DeviceGrid<F = F, TD = TD>>(
        grid: &G,
        degree: u32,
    ) -> Result<Self> {
        let client = grid.client();
        check_precision::<F>(client)?;
        let cells: Vec<TD::Cell> = grid.cell_blocks().iter().map(|b| b.cell).collect();
        let sets = distinct(cells)
            .into_iter()
            .map(|cell| {
                let cell_type: CellType = cell.into();
                let rule = gauss_rule(cell_type, degree);
                let set = PointSet::new(client, cell, rule.points, rule.weights)?;
                Ok(match cell_type {
                    CellType::Quadrilateral | CellType::Hexahedron => {
                        let line = gauss_rule(CellType::Interval, degree).points;
                        set.with_tensor(TensorFactors::cube(TD::N, &line))
                    }
                    CellType::Prism => {
                        let triangle = gauss_rule(CellType::Triangle, degree).points;
                        let line = gauss_rule(CellType::Interval, degree).points;
                        set.with_tensor(TensorFactors::prism(&triangle, &line))
                    }
                    _ => set,
                })
            })
            .collect::<Result<_>>()?;
        Ok(Self { sets })
    }

    /// The point set of `cell`.
    ///
    /// See [Quadrature rules].
    ///
    /// # Errors
    ///
    /// `CellNotInRule` if the rule has no point set for `cell`.
    ///
    /// # Example
    ///
    /// ```
    /// use tetraloma_topology::GridError;
    /// use tetraloma_dims::{Cell3, D3};
    /// use tetraloma_geometry::QuadRule;
    ///
    /// // `client`: a CubeCL client, for example `cubecl::Device::cpu()?.client()`.
    /// # let client = tetraloma_testing::test_client();
    /// let rule = QuadRule::<f32, D3>::gauss(&client, &[Cell3::Hexahedron], 1).unwrap();
    /// assert_eq!(rule.get(Cell3::Hexahedron).unwrap().len(), 1);
    /// assert!(matches!(
    ///     rule.get(Cell3::Tetrahedron),
    ///     Err(GridError::CellNotInRule("Tetrahedron"))
    /// ));
    /// ```
    ///
    /// [Quadrature rules]: https://tetracl.github.io/tetraloma/concepts/quadrature.html#quadrature-rules
    pub fn get(&self, cell: TD::Cell) -> Result<&PointSet<F, TD>> {
        self.sets
            .iter()
            .find(|s| s.cell() == cell)
            .ok_or_else(|| GridError::CellNotInRule(cell_name(cell.into())))
    }
}
