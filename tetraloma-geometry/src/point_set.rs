//! `PointSet` (Listing B4b; ADR-0012).

use core::cell::RefCell;
use std::collections::HashMap;

use tetraloma_device::Client;
use tetraloma_device::{DeviceBuffer, Real, check_precision};
use tetraloma_dims::{CellType, TopoDim};
use tetraloma_element::{Element, ElementKey};
use tetraloma_refcell::LagrangeElement;
use tetraloma_topology::{GridError, Result};

use crate::CoordinateElement;
use crate::names::{cell_name, element_error, element_tabulation_error};
use crate::sumfact::TensorFactors;

/// Which table of an element a cache entry holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Table {
    /// Values, `[q][k]`.
    Values,
    /// Reference derivatives, `[q][k][d]`.
    Derivatives,
    /// The table of the sum-factorised kernels (`TensorFactors::table`).
    Tensor,
}

/// The uploaded tables of a point set, per coordinate element and table.
type TableCache<F, TD> = HashMap<(CoordinateElement<TD>, Table), DeviceBuffer<F>>;

/// The uploaded tables of a point set, per finite element, derivative order and weight folding.
type ElementTableCache<F> = HashMap<(ElementKey, u32, bool), DeviceBuffer<F>>;

// Design: "Geometry", "Tabulation and quadrature", Listing B4b; section 27, Listing Q1;
// ADR-0012, ADR-0081.
/// Points and optional weights on one reference cell, with cached device tabulations of
/// coordinate and finite elements at the points.
///
/// The points and weights stay on the host in f64. A tabulation — the values or first
/// derivatives of a coordinate element ([`tabulate`](Self::tabulate),
/// [`tabulate_derivatives`](Self::tabulate_derivatives)) or of any finite element
/// ([`tabulate_element`](Self::tabulate_element)) — is computed on the host in f64, narrowed
/// to `F` and uploaded the first time it is asked for; the point set keeps it, so later calls
/// with the same element reuse it. [`QuadRule::get`](crate::QuadRule::get),
/// [`FacetPointSet::points`](crate::FacetPointSet::points) and
/// [`PointSet::from_points`] return point sets. See [Quadrature rules], [Tabulation] and
/// [Point sets].
///
/// # Example
///
/// ```
/// use tetraloma_dims::{Cell2, D2};
/// use tetraloma_geometry::QuadRule;
///
/// // A client from `tetraloma_device::Device::from(cubecl::Device::cpu()?).client()?`.
/// # let client = tetraloma_testing::test_client();
/// let rule = QuadRule::<f32, D2>::gauss(&client, &[Cell2::Triangle], 2).unwrap();
/// let ps = rule.get(Cell2::Triangle).unwrap();
/// assert_eq!(ps.cell(), Cell2::Triangle);
/// // Two reference coordinates per point.
/// assert_eq!(ps.points().len(), 2 * ps.len());
/// ```
///
/// [Quadrature rules]: https://tetracl.github.io/tetraloma/concepts/quadrature.html#quadrature-rules
/// [Tabulation]: https://tetracl.github.io/tetraloma/concepts/quadrature.html#tabulation
/// [Point sets]: https://tetracl.github.io/tetraloma/concepts/quadrature.html#point-sets
pub struct PointSet<F: Real, TD: TopoDim> {
    cell: TD::Cell,
    points: Vec<f64>,
    weights: Vec<f64>,
    client: Client,
    /// The weights narrowed to `F`, uploaded with the rule (empty when `weights` is empty).
    weights_device: DeviceBuffer<F>,
    /// Uploaded tabulations, per coordinate element and table.
    cache: RefCell<TableCache<F, TD>>,
    /// Uploaded tabulations, per finite element key, derivative order and weight-folding flag.
    element_cache: RefCell<ElementTableCache<F>>,
    /// The tensor structure of the points, recorded by the rules that build tensor products
    /// (ADR-0042, item 5); `None` for every other point set.
    tensor: Option<TensorFactors>,
}

impl<F: Real, TD: TopoDim> PointSet<F, TD> {
    /// Assembles a `PointSet` from its validated host arrays and device weight buffer.
    fn from_parts(
        client: &Client,
        cell: TD::Cell,
        points: Vec<f64>,
        weights: Vec<f64>,
        weights_device: DeviceBuffer<F>,
    ) -> Self {
        debug_assert!(points.len().is_multiple_of(TD::N));
        debug_assert!(weights.is_empty() || weights.len() == points.len() / TD::N);
        debug_assert_eq!(weights_device.len(), weights.len());
        Self {
            cell,
            points,
            weights,
            client: client.clone(),
            weights_device,
            cache: RefCell::new(HashMap::new()),
            element_cache: RefCell::new(HashMap::new()),
            tensor: None,
        }
    }

    /// Narrows host weights to `F`, uploads them, and builds the point set.
    fn from_uploaded(
        client: &Client,
        cell: TD::Cell,
        points: Vec<f64>,
        weights: Vec<f64>,
    ) -> Result<Self> {
        let narrowed: Vec<F> = weights.iter().map(|&w| F::narrow(w)).collect();
        let weights_device = DeviceBuffer::from_host(client, &narrowed)?;
        Ok(Self::from_parts(
            client,
            cell,
            points,
            weights,
            weights_device,
        ))
    }

    /// A point set of `cell` with points `[q][tdim]` and one weight per point.
    pub(crate) fn new(
        client: &Client,
        cell: TD::Cell,
        points: Vec<f64>,
        weights: Vec<f64>,
    ) -> Result<Self> {
        debug_assert_eq!(points.len(), weights.len() * TD::N);
        Self::from_uploaded(client, cell, points, weights)
    }

    /// A point set of `cell` with points `[q][tdim]` and zero weights, made on the device
    /// without an upload: an interpolation lattice (`equispaced_nodes`), whose weights no
    /// kernel reads.
    pub(crate) fn lattice(client: &Client, cell: TD::Cell, points: Vec<f64>) -> Result<Self> {
        debug_assert!(points.len().is_multiple_of(TD::N));
        let num_points = points.len() / TD::N;
        let weights_device = DeviceBuffer::zeros(client, num_points)?;
        Ok(Self::from_parts(
            client,
            cell,
            points,
            vec![0.0; num_points],
            weights_device,
        ))
    }

    /// The point set with the tensor structure `factors` recorded.
    ///
    /// # Panics
    ///
    /// If `factors` do not describe exactly the points of the set.
    pub(crate) fn with_tensor(mut self, factors: TensorFactors) -> Self {
        assert!(
            factors.points(TD::N, self.len()).as_deref() == Some(self.points.as_slice()),
            "tensor factors that do not describe the points"
        );
        self.tensor = Some(factors);
        self
    }

    /// The tensor structure of the points, if a rule recorded one.
    pub(crate) fn tensor(&self) -> Option<&TensorFactors> {
        self.tensor.as_ref()
    }

    /// The table of the sum-factorised kernels for `e`, `[TensorFactors::table]` narrowed to
    /// `F`, uploaded on first use and cached like the tabulations.
    ///
    /// # Errors
    ///
    /// As [`tabulate`](PointSet::tabulate), and `TooLarge` for a table whose integers reach
    /// 2^24.
    ///
    /// # Panics
    ///
    /// If the set records no tensor structure.
    pub(crate) fn tabulate_tensor(&self, e: &CoordinateElement<TD>) -> Result<DeviceBuffer<F>> {
        self.cached(e, Table::Tensor)
    }

    /// The weights on the device, narrowed to `F` (uploaded when the rule was created).
    pub(crate) fn weights_device(&self) -> &DeviceBuffer<F> {
        &self.weights_device
    }

    /// The reference cell of the points.
    ///
    /// See [Quadrature rules].
    ///
    /// # Example
    ///
    /// ```
    /// use tetraloma_dims::{Cell3, D3};
    /// use tetraloma_geometry::QuadRule;
    ///
    /// // A client from `tetraloma_device::Device::from(cubecl::Device::cpu()?).client()?`.
    /// # let client = tetraloma_testing::test_client();
    /// let rule = QuadRule::<f32, D3>::gauss(&client, &[Cell3::Prism], 1).unwrap();
    /// assert_eq!(rule.get(Cell3::Prism).unwrap().cell(), Cell3::Prism);
    /// ```
    ///
    /// [Quadrature rules]: https://tetracl.github.io/tetraloma/concepts/quadrature.html#quadrature-rules
    pub fn cell(&self) -> TD::Cell {
        self.cell
    }

    /// The number of points.
    ///
    /// A Gauss rule of degree k has ⌊k / 2⌋ + 1 points per direction; see [Quadrature rules].
    ///
    /// # Example
    ///
    /// ```
    /// use tetraloma_dims::{Cell1, D1};
    /// use tetraloma_geometry::QuadRule;
    ///
    /// // A client from `tetraloma_device::Device::from(cubecl::Device::cpu()?).client()?`.
    /// # let client = tetraloma_testing::test_client();
    /// // Gauss–Legendre with 2 points is exact for degree 3.
    /// let rule = QuadRule::<f32, D1>::gauss(&client, &[Cell1::Interval], 3).unwrap();
    /// assert_eq!(rule.get(Cell1::Interval).unwrap().len(), 2);
    /// ```
    ///
    /// [Quadrature rules]: https://tetracl.github.io/tetraloma/concepts/quadrature.html#quadrature-rules
    pub fn len(&self) -> usize {
        self.points.len() / TD::N
    }

    /// Whether the set has no points.
    ///
    /// Every Gauss rule has at least one point; see [Quadrature rules].
    ///
    /// # Example
    ///
    /// ```
    /// use tetraloma_dims::{Cell1, D1};
    /// use tetraloma_geometry::QuadRule;
    ///
    /// // A client from `tetraloma_device::Device::from(cubecl::Device::cpu()?).client()?`.
    /// # let client = tetraloma_testing::test_client();
    /// let rule = QuadRule::<f32, D1>::gauss(&client, &[Cell1::Interval], 1).unwrap();
    /// assert!(!rule.get(Cell1::Interval).unwrap().is_empty());
    /// ```
    ///
    /// [Quadrature rules]: https://tetracl.github.io/tetraloma/concepts/quadrature.html#quadrature-rules
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The reference coordinates ξ of the points, in f64: `tdim` values per point, point
    /// after point.
    ///
    /// All points of a Gauss rule lie inside the reference cell; see [Quadrature rules].
    ///
    /// # Example
    ///
    /// ```
    /// use tetraloma_dims::{Cell2, D2};
    /// use tetraloma_geometry::QuadRule;
    ///
    /// // A client from `tetraloma_device::Device::from(cubecl::Device::cpu()?).client()?`.
    /// # let client = tetraloma_testing::test_client();
    /// let rule = QuadRule::<f32, D2>::gauss(&client, &[Cell2::Quadrilateral], 3).unwrap();
    /// let ps = rule.get(Cell2::Quadrilateral).unwrap();
    /// assert!(ps.points().iter().all(|&x| (0.0..=1.0).contains(&x)));
    /// ```
    ///
    /// [Quadrature rules]: https://tetracl.github.io/tetraloma/concepts/quadrature.html#quadrature-rules
    pub fn points(&self) -> &[f64] {
        &self.points
    }

    /// The weights w_q, one per point, in f64 (or empty for a weightless point set built with
    /// [`PointSet::from_points`]).
    ///
    /// The weights of a Gauss rule are positive and add up to the volume of the reference
    /// cell; see [Quadrature rules] and [Point sets].
    ///
    /// # Example
    ///
    /// ```
    /// use tetraloma_dims::{Cell3, D3};
    /// use tetraloma_geometry::QuadRule;
    ///
    /// // A client from `tetraloma_device::Device::from(cubecl::Device::cpu()?).client()?`.
    /// # let client = tetraloma_testing::test_client();
    /// let rule = QuadRule::<f32, D3>::gauss(&client, &[Cell3::Tetrahedron], 2).unwrap();
    /// let volume: f64 = rule.get(Cell3::Tetrahedron).unwrap().weights().iter().sum();
    /// assert!((volume - 1.0 / 6.0).abs() < 1e-14);
    /// ```
    ///
    /// [Quadrature rules]: https://tetracl.github.io/tetraloma/concepts/quadrature.html#quadrature-rules
    /// [Point sets]: https://tetracl.github.io/tetraloma/concepts/quadrature.html#point-sets
    pub fn weights(&self) -> &[f64] {
        &self.weights
    }

    /// The client that holds the uploaded weights and tabulations.
    ///
    /// See [Tabulation].
    ///
    /// # Example
    ///
    /// ```
    /// use tetraloma_dims::{Cell1, D1};
    /// use tetraloma_geometry::QuadRule;
    ///
    /// // A client from `tetraloma_device::Device::from(cubecl::Device::cpu()?).client()?`.
    /// # let client = tetraloma_testing::test_client();
    /// let rule = QuadRule::<f32, D1>::gauss(&client, &[Cell1::Interval], 1).unwrap();
    /// let ps = rule.get(Cell1::Interval).unwrap();
    /// assert_eq!(ps.client().name(), client.name());
    /// ```
    ///
    /// [Tabulation]: https://tetracl.github.io/tetraloma/concepts/quadrature.html#tabulation
    pub fn client(&self) -> &Client {
        &self.client
    }

    /// The values φ_k(ξ_q) of the basis functions of `e` at the points, on the device:
    /// point-major `[q][k]`, narrowed to `F`.
    ///
    /// The first call for an element computes the table in f64 and uploads it; later calls
    /// return a share of the same buffer. See [Tabulation].
    ///
    /// # Errors
    ///
    /// `UnsupportedNodeFamily` or `UnsupportedDegree` for an element that tetraloma does not
    /// offer; allocation and device errors.
    ///
    /// # Example
    ///
    /// ```
    /// use tetraloma_dims::{Cell2, D2};
    /// use tetraloma_geometry::{CoordinateElement, NodeFamily, QuadRule};
    ///
    /// // A client from `tetraloma_device::Device::from(cubecl::Device::cpu()?).client()?`.
    /// # let client = tetraloma_testing::test_client();
    /// let rule = QuadRule::<f32, D2>::gauss(&client, &[Cell2::Triangle], 2).unwrap();
    /// let ps = rule.get(Cell2::Triangle).unwrap();
    /// let e = CoordinateElement::<D2> { cell: Cell2::Triangle, degree: 1, family: NodeFamily::Equispaced };
    /// // A copy to the host, for inspection.
    /// let phi = ps.tabulate(&e).unwrap().to_host().unwrap();
    /// assert_eq!(phi.len(), ps.len() * 3);
    /// // The basis is a partition of unity at every point.
    /// for row in phi.chunks(3) {
    ///     assert!((row.iter().sum::<f32>() - 1.0).abs() < 1e-6);
    /// }
    /// ```
    ///
    /// [Tabulation]: https://tetracl.github.io/tetraloma/concepts/quadrature.html#tabulation
    pub fn tabulate(&self, e: &CoordinateElement<TD>) -> Result<DeviceBuffer<F>> {
        self.cached(e, Table::Values)
    }

    /// The first derivatives ∂φ_k/∂ξ_d(ξ_q) of the basis functions of `e` at the points, on
    /// the device: `[q][k][d]`, narrowed to `F`.
    ///
    /// The first call for an element computes the table in f64 and uploads it; later calls
    /// return a share of the same buffer. See [Tabulation].
    ///
    /// # Errors
    ///
    /// As [`tabulate`](PointSet::tabulate).
    ///
    /// # Example
    ///
    /// ```
    /// use tetraloma_dims::{Cell2, D2};
    /// use tetraloma_geometry::{CoordinateElement, NodeFamily, QuadRule};
    ///
    /// // A client from `tetraloma_device::Device::from(cubecl::Device::cpu()?).client()?`.
    /// # let client = tetraloma_testing::test_client();
    /// let rule = QuadRule::<f32, D2>::gauss(&client, &[Cell2::Quadrilateral], 3).unwrap();
    /// let ps = rule.get(Cell2::Quadrilateral).unwrap();
    /// let e = CoordinateElement::<D2> { cell: Cell2::Quadrilateral, degree: 2, family: NodeFamily::Gll };
    /// // A copy to the host, for inspection: 9 basis functions, 2 derivatives each.
    /// let dphi = ps.tabulate_derivatives(&e).unwrap().to_host().unwrap();
    /// assert_eq!(dphi.len(), ps.len() * 9 * 2);
    /// // The basis functions add up to 1, so their derivatives add up to 0.
    /// for q in 0..ps.len() {
    ///     for d in 0..2 {
    ///         let sum: f32 = (0..9).map(|k| dphi[(q * 9 + k) * 2 + d]).sum();
    ///         assert!(sum.abs() < 1e-5);
    ///     }
    /// }
    /// ```
    ///
    /// [Tabulation]: https://tetracl.github.io/tetraloma/concepts/quadrature.html#tabulation
    pub fn tabulate_derivatives(&self, e: &CoordinateElement<TD>) -> Result<DeviceBuffer<F>> {
        self.cached(e, Table::Derivatives)
    }

    // Design: section 27 ("Quadrature rules and point sets"), Listing Q1; ADR-0081.
    /// A custom point set on `cell` with reference coordinates `points` (`[q][tdim]`, in f64)
    /// and optional `weights` (either empty or one weight per point).
    ///
    /// Each custom point set keeps its own device tabulation cache, just like the point sets of
    /// built-in quadrature rules (each table is uploaded on first use and reused by later calls
    /// on that set), and works with geometric-factor kernels such as
    /// [`physical_points_block`](crate::physical_points_block) and
    /// [`jacobians_block`](crate::jacobians_block). Passing a non-empty weightless point set to
    /// [`measure_block`](crate::measure_block) returns `LengthMismatch`. See [Point sets].
    ///
    /// # Errors
    ///
    /// `UnsupportedPrecision` if `client` does not support `F`; `LengthMismatch` if
    /// `points.len()` is not a multiple of `TD::N` or if `weights` is non-empty and its length
    /// does not equal the number of points; allocation and device errors.
    ///
    /// # Example
    ///
    /// ```
    /// use tetraloma_dims::{Cell2, D2};
    /// use tetraloma_geometry::PointSet;
    ///
    /// // A client from `tetraloma_device::Device::from(cubecl::Device::cpu()?).client()?`.
    /// # let client = tetraloma_testing::test_client();
    /// // Two custom points on the reference triangle, without weights.
    /// let ps = PointSet::<f32, D2>::from_points(
    ///     &client,
    ///     Cell2::Triangle,
    ///     vec![0.25, 0.25, 0.5, 0.25],
    ///     Vec::new(),
    /// )
    /// .unwrap();
    /// assert_eq!(ps.len(), 2);
    /// assert!(ps.weights().is_empty());
    /// ```
    ///
    /// [Point sets]: https://tetracl.github.io/tetraloma/concepts/quadrature.html#point-sets
    pub fn from_points(
        client: &Client,
        cell: TD::Cell,
        points: Vec<f64>,
        weights: Vec<f64>,
    ) -> Result<Self> {
        check_precision::<F>(client)?;
        if !points.len().is_multiple_of(TD::N) {
            return Err(GridError::LengthMismatch {
                expected: points.len().next_multiple_of(TD::N),
                found: points.len(),
            });
        }
        let num_points = points.len() / TD::N;
        if !weights.is_empty() && weights.len() != num_points {
            return Err(GridError::LengthMismatch {
                expected: num_points,
                found: weights.len(),
            });
        }
        Self::from_uploaded(client, cell, points, weights)
    }

    // Design: section 27 ("Quadrature rules and point sets"), Listing Q1; ADR-0081.
    /// Tabulation of any finite element `e` at the points of this set, on the device:
    /// `[derivative][q][k][component]`, computed on the host in f64, narrowed to `F` and cached
    /// per `(e.key(), nderivs)`.
    ///
    /// Derivative block `0` holds values φ_k(ξ_q); when `nderivs == 1`, blocks `1..=tdim` hold
    /// the first reference derivatives ∂φ_k/∂ξ_d(ξ_q). The first call computes and uploads the
    /// table; later calls with the same element key and derivative order return a share of the
    /// same buffer. See [Point sets] and [Tabulation].
    ///
    /// # Errors
    ///
    /// `CellMismatch` if `e.key().cell` differs from this point set's cell;
    /// `UnsupportedDerivativeOrder` if `nderivs > 1`; allocation and device errors.
    ///
    /// # Example
    ///
    /// ```
    /// use tetraloma_dims::{Cell2, CellType, D2};
    /// use tetraloma_element::{Element, ElementKey, Family, Variant};
    /// use tetraloma_geometry::{NodeFamily, PointSet};
    ///
    /// // A client from `tetraloma_device::Device::from(cubecl::Device::cpu()?).client()?`.
    /// # let client = tetraloma_testing::test_client();
    /// let ps = PointSet::<f32, D2>::from_points(
    ///     &client,
    ///     Cell2::Triangle,
    ///     vec![1.0 / 3.0, 1.0 / 3.0],
    ///     Vec::new(),
    /// )
    /// .unwrap();
    /// let el = Element::get(ElementKey {
    ///     family: Family::Lagrange,
    ///     cell: CellType::Triangle,
    ///     degree: 1,
    ///     variant: Variant::Nodal(NodeFamily::Equispaced),
    /// })
    /// .unwrap();
    /// // A copy to the host, for inspection: values at the centroid are all 1/3.
    /// let values = ps.tabulate_element(&el, 0).unwrap().to_host().unwrap();
    /// assert_eq!(values.len(), 3);
    /// assert!(values.iter().all(|&v| (v - 1.0 / 3.0).abs() < 1e-6));
    /// ```
    ///
    /// [Point sets]: https://tetracl.github.io/tetraloma/concepts/quadrature.html#point-sets
    /// [Tabulation]: https://tetracl.github.io/tetraloma/concepts/quadrature.html#tabulation
    pub fn tabulate_element(&self, e: &Element, nderivs: u32) -> Result<DeviceBuffer<F>> {
        let expected: CellType = self.cell.into();
        let found = e.key().cell;
        if found != expected {
            return Err(GridError::CellMismatch {
                expected: cell_name(expected),
                found: cell_name(found),
            });
        }
        let key = (e.key(), nderivs, false);
        if let Some(buffer) = self.element_cache.borrow().get(&key) {
            return Ok(buffer.share());
        }
        let tab = e
            .tabulate(&self.points, nderivs)
            .map_err(element_tabulation_error)?;
        let narrowed: Vec<F> = tab.values.iter().map(|&v| F::narrow(v)).collect();
        let buffer = DeviceBuffer::from_host(&self.client, &narrowed)?;
        let share = buffer.share();
        self.element_cache.borrow_mut().insert(key, buffer);
        Ok(share)
    }

    // Dependency rule 7: workspace helper shared with tetraloma-function (section 10; ADR-0087).
    /// Weighted tabulation `w_q · tab[d, q, k, comp]` of `e` at the points of this set, computed
    /// in `f64`, narrowed to `F`, and cached per `(e.key(), nderivs)`.
    ///
    /// Not part of the stable API; exposed for workspace crates (`tetraloma-function`'s
    /// `integrate_basis`).
    ///
    /// # Errors
    ///
    /// `CellMismatch` if `e.key().cell` differs from this point set's cell; `LengthMismatch` if
    /// this point set is non-empty and weightless; `UnsupportedDerivativeOrder` if `nderivs > 1`;
    /// allocation and device errors.
    #[doc(hidden)]
    pub fn tabulate_element_weighted(&self, e: &Element, nderivs: u32) -> Result<DeviceBuffer<F>> {
        let expected: CellType = self.cell.into();
        let found = e.key().cell;
        if found != expected {
            return Err(GridError::CellMismatch {
                expected: cell_name(expected),
                found: cell_name(found),
            });
        }
        if self.weights.len() != self.len() {
            return Err(GridError::LengthMismatch {
                expected: self.len(),
                found: self.weights.len(),
            });
        }
        let key = (e.key(), nderivs, true);
        if let Some(buffer) = self.element_cache.borrow().get(&key) {
            return Ok(buffer.share());
        }
        let tab = e
            .tabulate(&self.points, nderivs)
            .map_err(element_tabulation_error)?;
        let num_points = tab.num_points;
        let per_point = tab.dim * tab.value_size;
        let mut narrowed = Vec::with_capacity(tab.values.len());
        if num_points > 0 && per_point > 0 {
            debug_assert!(tab.values.len().is_multiple_of(num_points * per_point));
            for deriv_block in tab.values.chunks_exact(num_points * per_point) {
                for (q, point_slice) in deriv_block.chunks_exact(per_point).enumerate() {
                    let w = self.weights[q];
                    narrowed.extend(point_slice.iter().map(|&v| F::narrow(w * v)));
                }
            }
        }
        let buffer = DeviceBuffer::from_host(&self.client, &narrowed)?;
        let share = buffer.share();
        self.element_cache.borrow_mut().insert(key, buffer);
        Ok(share)
    }

    /// A share of the cached table of `e`, computed and uploaded on first use.
    fn cached(&self, e: &CoordinateElement<TD>, table: Table) -> Result<DeviceBuffer<F>> {
        let key = (*e, table);
        if let Some(buffer) = self.cache.borrow().get(&key) {
            return Ok(buffer.share());
        }
        let host = self.compute(e, table)?;
        let buffer = DeviceBuffer::from_host(&self.client, &host)?;
        let share = buffer.share();
        self.cache.borrow_mut().insert(key, buffer);
        Ok(share)
    }

    /// The table of `e` at the points, in f64, narrowed to `F`.
    fn compute(&self, e: &CoordinateElement<TD>, table: Table) -> Result<Vec<F>> {
        let cell: CellType = e.cell.into();
        if table == Table::Tensor {
            let factors = self.tensor.as_ref().expect("a tensor point set");
            let host = factors.table(cell, e.degree, e.family)?;
            return Ok(host.into_iter().map(F::narrow).collect());
        }
        let element = LagrangeElement::new(cell, e.degree, e.family).map_err(element_error)?;
        let nderivs = match table {
            Table::Values => 0,
            Table::Derivatives | Table::Tensor => 1,
        };
        let tab = element
            .tabulate(&self.points, nderivs)
            .map_err(element_error)?;
        let num_points = self.len();
        let k_count = element.dim();
        let tdim = TD::N;
        let out = match table {
            Table::Values => (0..num_points)
                .flat_map(|q| (0..k_count).map(move |k| (q, k)))
                .map(|(q, k)| F::narrow(tab.get(0, q, k)))
                .collect(),
            Table::Derivatives | Table::Tensor => (0..num_points)
                .flat_map(|q| (0..k_count).map(move |k| (q, k)))
                .flat_map(|(q, k)| (0..tdim).map(move |d| (q, k, d)))
                .map(|(q, k, d)| F::narrow(tab.get(1 + d, q, k)))
                .collect(),
        };
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use tetraloma_dims::{Cell2, Cell3, D2, D3};
    use tetraloma_element::{Element, ElementKey, Family, Variant};
    use tetraloma_refcell::NodeFamily;

    use super::*;

    #[test]
    fn an_empty_point_set_tabulates_to_empty_buffers() {
        let client = tetraloma_testing::test_client();
        let ps =
            PointSet::<f32, D2>::new(&client, Cell2::Triangle, Vec::new(), Vec::new()).unwrap();
        assert!(ps.is_empty());
        assert_eq!(ps.len(), 0);
        let e = CoordinateElement::<D2> {
            cell: Cell2::Triangle,
            degree: 2,
            family: NodeFamily::Equispaced,
        };
        assert_eq!(ps.tabulate(&e).unwrap().len(), 0);
        assert_eq!(ps.tabulate_derivatives(&e).unwrap().len(), 0);

        let el = Element::get(ElementKey {
            family: Family::Lagrange,
            cell: CellType::Triangle,
            degree: 2,
            variant: Variant::Nodal(NodeFamily::Equispaced),
        })
        .unwrap();
        assert_eq!(ps.tabulate_element(&el, 0).unwrap().len(), 0);
        assert_eq!(ps.tabulate_element(&el, 1).unwrap().len(), 0);
        assert!(matches!(
            ps.tabulate_element(&el, 2),
            Err(GridError::UnsupportedDerivativeOrder(2))
        ));
    }

    #[test]
    fn from_points_validates_lengths_and_supports_weightless_sets() {
        let client = tetraloma_testing::test_client();
        let ps = PointSet::<f32, D2>::from_points(
            &client,
            Cell2::Triangle,
            vec![0.1, 0.2, 0.3, 0.4],
            Vec::new(),
        )
        .unwrap();
        assert_eq!(ps.len(), 2);
        assert!(!ps.is_empty());
        assert!(ps.weights().is_empty());
        assert_eq!(ps.weights_device().len(), 0);

        let empty =
            PointSet::<f32, D2>::from_points(&client, Cell2::Triangle, Vec::new(), Vec::new())
                .unwrap();
        assert_eq!(empty.len(), 0);
        assert!(empty.is_empty());

        assert!(matches!(
            PointSet::<f32, D2>::from_points(
                &client,
                Cell2::Triangle,
                vec![0.1, 0.2, 0.3],
                Vec::new(),
            ),
            Err(GridError::LengthMismatch {
                expected: 4,
                found: 3
            })
        ));
        assert!(matches!(
            PointSet::<f32, D3>::from_points(
                &client,
                Cell3::Tetrahedron,
                vec![0.1, 0.2, 0.3, 0.4],
                Vec::new(),
            ),
            Err(GridError::LengthMismatch {
                expected: 6,
                found: 4
            })
        ));
        assert!(matches!(
            PointSet::<f32, D2>::from_points(
                &client,
                Cell2::Triangle,
                vec![0.1, 0.2, 0.3, 0.4],
                vec![0.5],
            ),
            Err(GridError::LengthMismatch {
                expected: 2,
                found: 1
            })
        ));
        assert!(matches!(
            PointSet::<f32, D2>::from_points(&client, Cell2::Triangle, Vec::new(), vec![1.0]),
            Err(GridError::LengthMismatch {
                expected: 0,
                found: 1
            })
        ));
        if !tetraloma_testing::supports::<f64>(&client) {
            assert!(matches!(
                PointSet::<f64, D2>::from_points(&client, Cell2::Triangle, Vec::new(), Vec::new()),
                Err(GridError::UnsupportedPrecision { .. })
            ));
        }

        let weighted = PointSet::<f32, D2>::from_points(
            &client,
            Cell2::Triangle,
            vec![0.1, 0.2, 0.3, 0.4],
            vec![0.25, 0.75],
        )
        .unwrap();
        assert_eq!(weighted.weights(), &[0.25, 0.75]);
        assert_eq!(
            weighted.weights_device().to_host().unwrap(),
            vec![0.25, 0.75]
        );
        assert!(weighted.tensor().is_none());

        if tetraloma_testing::supports::<f64>(&client) {
            let weighted64 = PointSet::<f64, D2>::from_points(
                &client,
                Cell2::Triangle,
                vec![0.1, 0.2, 0.3, 0.4],
                vec![0.25, 0.75],
            )
            .unwrap();
            assert_eq!(weighted64.weights(), &[0.25, 0.75]);
            assert_eq!(
                weighted64.weights_device().to_host().unwrap(),
                vec![0.25, 0.75]
            );
            assert!(weighted64.tensor().is_none());
        }
    }

    #[test]
    fn lattice_initialises_zero_weights_on_device() {
        let client = tetraloma_testing::test_client();
        let lattice =
            PointSet::<f32, D2>::lattice(&client, Cell2::Triangle, vec![0.1, 0.2, 0.3, 0.4])
                .unwrap();
        assert_eq!(lattice.len(), 2);
        assert_eq!(lattice.weights(), &[0.0, 0.0]);
        assert_eq!(lattice.weights_device().to_host().unwrap(), vec![0.0, 0.0]);
        assert!(lattice.tensor().is_none());

        if tetraloma_testing::supports::<f64>(&client) {
            let lattice64 =
                PointSet::<f64, D2>::lattice(&client, Cell2::Triangle, vec![0.1, 0.2, 0.3, 0.4])
                    .unwrap();
            assert_eq!(lattice64.len(), 2);
            assert_eq!(lattice64.weights(), &[0.0, 0.0]);
            assert_eq!(
                lattice64.weights_device().to_host().unwrap(),
                vec![0.0, 0.0]
            );
            assert!(lattice64.tensor().is_none());
        }
    }

    #[test]
    fn tabulate_element_checks_errors_and_caches_per_key_and_nderivs() {
        let client = tetraloma_testing::test_client();
        let ps = PointSet::<f32, D2>::from_points(
            &client,
            Cell2::Triangle,
            vec![1.0 / 3.0, 1.0 / 3.0],
            Vec::new(),
        )
        .unwrap();
        let tri = Element::get(ElementKey {
            family: Family::Lagrange,
            cell: CellType::Triangle,
            degree: 1,
            variant: Variant::Nodal(NodeFamily::Equispaced),
        })
        .unwrap();
        let quad = Element::get(ElementKey {
            family: Family::Lagrange,
            cell: CellType::Quadrilateral,
            degree: 1,
            variant: Variant::Nodal(NodeFamily::Equispaced),
        })
        .unwrap();
        let tet = Element::get(ElementKey {
            family: Family::Lagrange,
            cell: CellType::Tetrahedron,
            degree: 1,
            variant: Variant::Nodal(NodeFamily::Equispaced),
        })
        .unwrap();

        assert!(matches!(
            ps.tabulate_element(&quad, 0),
            Err(GridError::CellMismatch {
                expected: "Triangle",
                found: "Quadrilateral"
            })
        ));
        assert!(matches!(
            ps.tabulate_element(&tet, 0),
            Err(GridError::CellMismatch {
                expected: "Triangle",
                found: "Tetrahedron"
            })
        ));
        assert!(matches!(
            ps.tabulate_element(&tri, 2),
            Err(GridError::UnsupportedDerivativeOrder(2))
        ));

        // nderivs = 0 and nderivs = 1 occupy distinct cache entries.
        let mut buf0 = ps.tabulate_element(&tri, 0).unwrap();
        let want1 = ps.tabulate_element(&tri, 1).unwrap().to_host().unwrap();
        tetraloma_device::fill(&mut buf0, 7.0f32).unwrap();
        assert_eq!(
            ps.tabulate_element(&tri, 0).unwrap().to_host().unwrap(),
            vec![7.0f32; 3]
        );
        assert_eq!(
            ps.tabulate_element(&tri, 1).unwrap().to_host().unwrap(),
            want1
        );
    }

    fn check_tabulate_element_weighted<F: Real + tetraloma_device::DeviceScalar>(client: &Client) {
        let pts = vec![0.1, 0.2, 0.5, 0.25, 0.2, 0.7];
        let weights = vec![0.125, 0.375, 0.5];
        let ps =
            PointSet::<F, D2>::from_points(client, Cell2::Triangle, pts.clone(), weights.clone())
                .unwrap();
        let lag = Element::get(ElementKey {
            family: Family::Lagrange,
            cell: CellType::Triangle,
            degree: 2,
            variant: Variant::Nodal(NodeFamily::Equispaced),
        })
        .unwrap();
        let n1 = Element::get(ElementKey {
            family: Family::N1curl,
            cell: CellType::Triangle,
            degree: 2,
            variant: Variant::Legendre,
        })
        .unwrap();
        for el in [&lag, &n1] {
            for nderivs in [0, 1] {
                let host = el.tabulate(&pts, nderivs).unwrap();
                let num_derivs = if nderivs == 0 { 1 } else { 1 + 2 };
                let mut want = Vec::with_capacity(host.values.len());
                for d in 0..num_derivs {
                    for (q, &w) in weights.iter().enumerate() {
                        for k in 0..host.dim {
                            for c in 0..host.value_size {
                                let idx = ((d * host.num_points + q) * host.dim + k)
                                    * host.value_size
                                    + c;
                                want.push(F::narrow(w * host.values[idx]));
                            }
                        }
                    }
                }
                let got = ps
                    .tabulate_element_weighted(el, nderivs)
                    .unwrap()
                    .to_host()
                    .unwrap();
                assert_eq!(got.len(), want.len());
                for (g, w) in got.iter().zip(&want) {
                    assert_eq!(g.widen().to_bits(), w.widen().to_bits());
                }
            }
        }

        // Also check a tensor cell (Quadrilateral) with a GLL element.
        let q_pts = vec![0.25, 0.75, 0.6, 0.4];
        let q_weights = vec![0.3, 0.7];
        let q_ps = PointSet::<F, D2>::from_points(
            client,
            Cell2::Quadrilateral,
            q_pts.clone(),
            q_weights.clone(),
        )
        .unwrap();
        let q_el = Element::get(ElementKey {
            family: Family::Lagrange,
            cell: CellType::Quadrilateral,
            degree: 2,
            variant: Variant::Nodal(NodeFamily::Gll),
        })
        .unwrap();
        let q_host = q_el.tabulate(&q_pts, 1).unwrap();
        let q_got = q_ps
            .tabulate_element_weighted(&q_el, 1)
            .unwrap()
            .to_host()
            .unwrap();
        assert_eq!(q_got.len(), q_host.values.len());
        for d in 0..3 {
            for (q, &w) in q_weights.iter().enumerate() {
                for k in 0..q_host.dim {
                    let idx = (d * q_host.num_points + q) * q_host.dim + k;
                    assert_eq!(
                        q_got[idx].widen().to_bits(),
                        F::narrow(w * q_host.values[idx]).widen().to_bits()
                    );
                }
            }
        }

        // Weighted and unweighted caches are separate, and weighted calls reuse their cached buffer.
        let unw = ps.tabulate_element(&lag, 0).unwrap().to_host().unwrap();
        let mut wbuf = ps.tabulate_element_weighted(&lag, 0).unwrap();
        tetraloma_device::fill(&mut wbuf, F::narrow(3.0)).unwrap();
        assert_eq!(
            ps.tabulate_element_weighted(&lag, 0)
                .unwrap()
                .to_host()
                .unwrap()
                .iter()
                .map(|x| x.widen())
                .collect::<Vec<_>>(),
            vec![3.0; unw.len()]
        );
        assert_eq!(
            ps.tabulate_element(&lag, 0)
                .unwrap()
                .to_host()
                .unwrap()
                .iter()
                .map(|x| x.widen().to_bits())
                .collect::<Vec<_>>(),
            unw.iter().map(|x| x.widen().to_bits()).collect::<Vec<_>>()
        );

        // Weightless non-empty sets fail with LengthMismatch; empty sets return empty buffers.
        let weightless =
            PointSet::<F, D2>::from_points(client, Cell2::Triangle, pts, Vec::new()).unwrap();
        assert!(matches!(
            weightless.tabulate_element_weighted(&lag, 0),
            Err(GridError::LengthMismatch {
                expected: 3,
                found: 0
            })
        ));
        let empty = PointSet::<F, D2>::from_points(client, Cell2::Triangle, Vec::new(), Vec::new())
            .unwrap();
        assert_eq!(empty.tabulate_element_weighted(&lag, 0).unwrap().len(), 0);
        assert!(matches!(
            empty.tabulate_element_weighted(&lag, 2),
            Err(GridError::UnsupportedDerivativeOrder(2))
        ));
        let quad = Element::get(ElementKey {
            family: Family::Lagrange,
            cell: CellType::Quadrilateral,
            degree: 1,
            variant: Variant::Nodal(NodeFamily::Equispaced),
        })
        .unwrap();
        assert!(matches!(
            ps.tabulate_element_weighted(&quad, 0),
            Err(GridError::CellMismatch {
                expected: "Triangle",
                found: "Quadrilateral"
            })
        ));
    }

    #[test]
    fn tabulate_element_weighted_matches_host() {
        let client = tetraloma_testing::test_client();
        check_tabulate_element_weighted::<f32>(&client);
        if tetraloma_testing::supports::<f64>(&client) {
            check_tabulate_element_weighted::<f64>(&client);
        }
    }
}
