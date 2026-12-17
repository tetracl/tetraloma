// Design: section 29, Listing F2; ADR-0071, ADR-0074, ADR-0085.
//! Device-resident grid functions and real/complex halo exchanges.

use std::marker::PhantomData;

use tetraloma_device::{DeviceBuffer, FieldScalar};
use tetraloma_geometry::{CellPoints, DeviceGrid, FacetQuadRule, QuadRule};
use tetraloma_topology::{GridError, Result};

use crate::util::{check_parts, fit_u32, reverse_add, zero_ghosts};
use crate::{FunctionFields, FunctionSpace, Op};

fn expected_len<G: DeviceGrid, T: FieldScalar<Real = G::F>>(
    space: &FunctionSpace<'_, G>,
) -> Result<usize> {
    check_parts(T::PARTS)?;
    let width = space
        .block_size()
        .checked_mul(T::PARTS)
        .ok_or(GridError::TooLarge)?;
    let len = space
        .index_map()
        .num_local()
        .checked_mul(width)
        .ok_or(GridError::TooLarge)?;
    fit_u32(len)?;
    Ok(len)
}

// Design: section 29, Listing F2; ADR-0071, ADR-0074, ADR-0085.
/// A finite-element function on a [`FunctionSpace`], storing its degree-of-freedom coefficients on
/// the compute device.
///
/// The coefficient type `T` implements [`FieldScalar`] with `T::Real = G::F`: real (`f32`, `f64`,
/// `PARTS = 1`) or complex (`num_complex::Complex<f32>`, `num_complex::Complex<f64>`, `PARTS = 2`)
/// in the mesh's real precision. The device buffer stores
/// `index_map().num_local() * block_size() * T::PARTS` real scalars in interleaved
/// `[dof][component][part]` order (owned DOFs first, then ghost DOFs), so real and complex
/// functions share the same real [`DeviceBuffer`] layout and deterministic halo exchanges. See
/// [Grid functions and halo exchange].
///
/// # Example
///
/// ```
/// use num_complex::Complex;
/// use tetraloma::prelude::*;
///
/// // `mesh`: a 2×2 triangular unit square on the test device; see "Building a mesh".
/// # let client = tetraloma_testing::test_client();
/// # let mesh = tetraloma_testing::square_box(Cell2::Triangle, 2, 1).build::<f32, D2, D2>(&client)?;
/// let p1 = ElementFamily { family: Family::Lagrange, degree: 1, variant: Variant::Nodal(NodeFamily::Equispaced), map: None };
/// let space = FunctionSpace::new(&mesh, p1, Continuity::Continuous, &[])?;
/// let real_fn = GridFunction::<_, f32>::zeros(&space)?;
/// let complex_fn = GridFunction::<_, Complex<f32>>::zeros(&space)?;
/// assert_eq!((real_fn.coefficients().len(), complex_fn.coefficients().len()), (9, 18));
/// # Ok::<(), GridError>(())
/// ```
///
/// [Grid functions and halo exchange]: https://tetracl.github.io/tetraloma/fem/function-spaces.html#grid-functions-and-halo-exchange
pub struct GridFunction<'a, G: DeviceGrid, T: FieldScalar<Real = G::F>> {
    space: &'a FunctionSpace<'a, G>,
    values: DeviceBuffer<G::F>,
    _scalar: PhantomData<T>,
}

impl<'a, G: DeviceGrid, T: FieldScalar<Real = G::F>> GridFunction<'a, G, T> {
    // Design: section 29, Listing F2.
    /// Allocates a zero-initialised grid function on `space`
    /// (`num_local() * block_size() * T::PARTS` real scalars on the device).
    ///
    /// See [Grid functions and halo exchange].
    ///
    /// # Errors
    ///
    /// Returns [`GridError::SpaceMismatch`] if `T::PARTS` is not `1` or `2`,
    /// [`GridError::TooLarge`] if the coefficient-vector length
    /// `space.index_map().num_local() * space.block_size() * T::PARTS` exceeds `u32::MAX`, or a
    /// device allocation error such as [`GridError::AllocationTooLarge`].
    ///
    /// # Example
    ///
    /// ```
    /// use tetraloma::prelude::*;
    ///
    /// // `mesh`: a 2×2 triangular unit square on the test device; see "Building a mesh".
    /// # let client = tetraloma_testing::test_client();
    /// # let mesh = tetraloma_testing::square_box(Cell2::Triangle, 2, 1).build::<f32, D2, D2>(&client)?;
    /// let p1 = ElementFamily { family: Family::Lagrange, degree: 1, variant: Variant::Nodal(NodeFamily::Equispaced), map: None };
    /// let space = FunctionSpace::new(&mesh, p1, Continuity::Continuous, &[2])?;
    /// let u = GridFunction::<_, f32>::zeros(&space)?;
    /// assert_eq!(u.coefficients().to_host()?, vec![0.0f32; 18]);
    /// # Ok::<(), GridError>(())
    /// ```
    ///
    /// [Grid functions and halo exchange]: https://tetracl.github.io/tetraloma/fem/function-spaces.html#grid-functions-and-halo-exchange
    pub fn zeros(space: &'a FunctionSpace<'a, G>) -> Result<Self> {
        let len = expected_len::<G, T>(space)?;
        let values = DeviceBuffer::<G::F>::zeros(space.grid().client(), len)?;
        Ok(Self {
            space,
            values,
            _scalar: PhantomData,
        })
    }

    // Design: section 29, Listing F2.
    /// Wraps an existing device coefficient buffer `values` on the space's device, laid out as
    /// `[dof][component][part]` (owned DOFs followed by ghost DOFs).
    ///
    /// See [Grid functions and halo exchange].
    ///
    /// # Errors
    ///
    /// Returns [`GridError::SpaceMismatch`] if `T::PARTS` is not `1` or `2`,
    /// [`GridError::TooLarge`] if the coefficient-vector length
    /// `space.index_map().num_local() * space.block_size() * T::PARTS` exceeds `u32::MAX`, or
    /// [`GridError::LengthMismatch`] if `values.len()` does not equal that product.
    /// If `values` and the grid mix native CPU and CubeCL, this returns [`GridError::BackendMismatch`].
    /// Different CubeCL servers give [`GridError::Server`] with `ServerError::ForeignHandle`.
    ///
    /// # Example
    ///
    /// ```
    /// use num_complex::Complex;
    /// use tetraloma::prelude::*;
    ///
    /// // `mesh`: a 2×2 triangular unit square on the test device; see "Building a mesh".
    /// # let client = tetraloma_testing::test_client();
    /// # let mesh = tetraloma_testing::square_box(Cell2::Triangle, 2, 1).build::<f32, D2, D2>(&client)?;
    /// let p1 = ElementFamily { family: Family::Lagrange, degree: 1, variant: Variant::Nodal(NodeFamily::Equispaced), map: None };
    /// let space = FunctionSpace::new(&mesh, p1, Continuity::Continuous, &[])?;
    /// let data: Vec<f32> = (0..18).map(|i| i as f32).collect();
    /// let u = GridFunction::<_, Complex<f32>>::from_coefficients(&space, DeviceBuffer::from_host(mesh.client(), &data)?)?;
    /// assert_eq!(u.coefficients().to_host()?, data);
    /// # Ok::<(), GridError>(())
    /// ```
    ///
    /// [Grid functions and halo exchange]: https://tetracl.github.io/tetraloma/fem/function-spaces.html#grid-functions-and-halo-exchange
    pub fn from_coefficients(
        space: &'a FunctionSpace<'a, G>,
        values: DeviceBuffer<G::F>,
    ) -> Result<Self> {
        let expected = expected_len::<G, T>(space)?;
        space.grid().client().check_buffer(&values)?;
        if values.len() != expected {
            return Err(GridError::LengthMismatch {
                expected,
                found: values.len(),
            });
        }
        Ok(Self {
            space,
            values,
            _scalar: PhantomData,
        })
    }

    // Design: section 29, Listing F2.
    /// Returns the [`FunctionSpace`] this grid function belongs to.
    ///
    /// See [Grid functions and halo exchange].
    ///
    /// # Example
    ///
    /// ```
    /// use tetraloma::prelude::*;
    ///
    /// // `mesh`: a 2×2 triangular unit square on the test device; see "Building a mesh".
    /// # let client = tetraloma_testing::test_client();
    /// # let mesh = tetraloma_testing::square_box(Cell2::Triangle, 2, 1).build::<f32, D2, D2>(&client)?;
    /// let p1 = ElementFamily { family: Family::Lagrange, degree: 1, variant: Variant::Nodal(NodeFamily::Equispaced), map: None };
    /// let space = FunctionSpace::new(&mesh, p1, Continuity::Continuous, &[])?;
    /// let u = GridFunction::<_, f32>::zeros(&space)?;
    /// assert_eq!(u.space().num_global_dofs(), 9);
    /// # Ok::<(), GridError>(())
    /// ```
    ///
    /// [Grid functions and halo exchange]: https://tetracl.github.io/tetraloma/fem/function-spaces.html#grid-functions-and-halo-exchange
    pub fn space(&self) -> &FunctionSpace<'a, G> {
        self.space
    }

    // Design: section 29, Listing F2.
    /// Returns a shared reference to the device coefficient buffer in `[dof][component][part]`
    /// layout (owned DOFs followed by ghost DOFs).
    ///
    /// See [Grid functions and halo exchange].
    ///
    /// # Example
    ///
    /// ```
    /// use tetraloma::prelude::*;
    ///
    /// // `mesh`: a 2×2 triangular unit square on the test device; see "Building a mesh".
    /// # let client = tetraloma_testing::test_client();
    /// # let mesh = tetraloma_testing::square_box(Cell2::Triangle, 2, 1).build::<f32, D2, D2>(&client)?;
    /// let p1 = ElementFamily { family: Family::Lagrange, degree: 1, variant: Variant::Nodal(NodeFamily::Equispaced), map: None };
    /// let space = FunctionSpace::new(&mesh, p1, Continuity::Continuous, &[])?;
    /// let u = GridFunction::<_, f32>::zeros(&space)?;
    /// assert_eq!(u.coefficients().len(), space.index_map().num_local());
    /// # Ok::<(), GridError>(())
    /// ```
    ///
    /// [Grid functions and halo exchange]: https://tetracl.github.io/tetraloma/fem/function-spaces.html#grid-functions-and-halo-exchange
    pub fn coefficients(&self) -> &DeviceBuffer<G::F> {
        &self.values
    }

    // Design: section 29, Listing F2.
    /// Returns a mutable reference to the device coefficient buffer in `[dof][component][part]`
    /// layout (owned DOFs followed by ghost DOFs).
    ///
    /// See [Grid functions and halo exchange].
    ///
    /// # Example
    ///
    /// ```
    /// use tetraloma::prelude::*;
    ///
    /// // `mesh`: a 2×2 triangular unit square on the test device; see "Building a mesh".
    /// # let client = tetraloma_testing::test_client();
    /// # let mesh = tetraloma_testing::square_box(Cell2::Triangle, 2, 1).build::<f32, D2, D2>(&client)?;
    /// let p1 = ElementFamily { family: Family::Lagrange, degree: 1, variant: Variant::Nodal(NodeFamily::Equispaced), map: None };
    /// let space = FunctionSpace::new(&mesh, p1, Continuity::Continuous, &[])?;
    /// let mut u = GridFunction::<_, f32>::zeros(&space)?;
    /// u.coefficients_mut().write_host(&[1.0f32; 9])?;
    /// assert_eq!(u.coefficients().to_host()?, vec![1.0f32; 9]);
    /// # Ok::<(), GridError>(())
    /// ```
    ///
    /// [Grid functions and halo exchange]: https://tetracl.github.io/tetraloma/fem/function-spaces.html#grid-functions-and-halo-exchange
    pub fn coefficients_mut(&mut self) -> &mut DeviceBuffer<G::F> {
        &mut self.values
    }

    // Design: section 29, Listing F2.
    /// Forward halo exchange (owner → ghosts): overwrites every ghost DOF's entries with the
    /// owning rank's values while leaving owned entries unchanged.
    ///
    /// Collective over the mesh's communicator. Reuses a cached
    /// [`Scatterer`](tetraloma_parallel::Scatterer) on the space with scatter block size
    /// `block_size() * T::PARTS`, so complex functions exchange real and imaginary parts
    /// identically to two real functions. See [Grid functions and halo exchange] and [Forward].
    ///
    /// # Errors
    ///
    /// Returns [`GridError::LengthMismatch`] if the coefficient buffer length was changed via
    /// [`coefficients_mut`](Self::coefficients_mut), [`GridError::SpaceMismatch`] if `T::PARTS` is
    /// not `1` or `2`, or a communication or device error.
    ///
    /// # Example
    ///
    /// ```
    /// use tetraloma::prelude::*;
    ///
    /// // `mesh`: a 2×2 triangular unit square on the test device; see "Building a mesh".
    /// # let client = tetraloma_testing::test_client();
    /// # let mesh = tetraloma_testing::square_box(Cell2::Triangle, 2, 1).build::<f32, D2, D2>(&client)?;
    /// let p1 = ElementFamily { family: Family::Lagrange, degree: 1, variant: Variant::Nodal(NodeFamily::Equispaced), map: None };
    /// let space = FunctionSpace::new(&mesh, p1, Continuity::Continuous, &[])?;
    /// let mut u = GridFunction::<_, f32>::from_coefficients(&space, DeviceBuffer::from_host(mesh.client(), &[2.0f32; 9])?)?;
    /// u.update_ghosts()?;
    /// assert_eq!(u.coefficients().to_host()?, vec![2.0f32; 9]);
    /// # Ok::<(), GridError>(())
    /// ```
    ///
    /// [Grid functions and halo exchange]: https://tetracl.github.io/tetraloma/fem/function-spaces.html#grid-functions-and-halo-exchange
    /// [Forward]: https://tetracl.github.io/tetraloma/tutorials/halo-exchange.html#forward
    pub fn update_ghosts(&mut self) -> Result<()> {
        let scatterer = self.space.scatterer(T::PARTS)?;
        scatterer.forward(&mut self.values)?;
        Ok(())
    }

    // Design: section 29, Listing F2.
    /// Reverse halo exchange (ghosts → owner, [`ReverseOp::Add`](tetraloma_parallel::ReverseOp::Add))
    /// followed by zeroing all ghost entries on the device with `+0.0`.
    ///
    /// Collective over the mesh's communicator. Contributions are summed deterministically in
    /// ascending neighbouring-rank and receive order, and complex real/imaginary parts are summed
    /// bitwise identically to two separate real grid functions. See
    /// [Grid functions and halo exchange] and [Reverse].
    ///
    /// # Errors
    ///
    /// Returns [`GridError::LengthMismatch`] if the coefficient buffer length was changed via
    /// [`coefficients_mut`](Self::coefficients_mut), [`GridError::SpaceMismatch`] if `T::PARTS` is
    /// not `1` or `2`, [`GridError::UnsupportedPrecision`] if `G::F` is not `f32` or `f64` (or is
    /// unsupported by the device), or a communication or device error.
    ///
    /// # Example
    ///
    /// ```
    /// use num_complex::Complex;
    /// use tetraloma::prelude::*;
    ///
    /// // `mesh`: a 2×2 triangular unit square on the test device; see "Building a mesh".
    /// # let client = tetraloma_testing::test_client();
    /// # let mesh = tetraloma_testing::square_box(Cell2::Triangle, 2, 1).build::<f32, D2, D2>(&client)?;
    /// let p1 = ElementFamily { family: Family::Lagrange, degree: 1, variant: Variant::Nodal(NodeFamily::Equispaced), map: None };
    /// let space = FunctionSpace::new(&mesh, p1, Continuity::Continuous, &[])?;
    /// let mut u = GridFunction::<_, Complex<f32>>::zeros(&space)?;
    /// u.accumulate_ghosts()?;
    /// assert_eq!(u.coefficients().to_host()?, vec![0.0f32; 18]);
    /// # Ok::<(), GridError>(())
    /// ```
    ///
    /// [Grid functions and halo exchange]: https://tetracl.github.io/tetraloma/fem/function-spaces.html#grid-functions-and-halo-exchange
    /// [Reverse]: https://tetracl.github.io/tetraloma/tutorials/halo-exchange.html#reverse
    pub fn accumulate_ghosts(&mut self) -> Result<()> {
        let scatterer = self.space.scatterer(T::PARTS)?;
        reverse_add(scatterer, &mut self.values)?;
        let im = self.space.index_map();
        let width = self
            .space
            .block_size()
            .checked_mul(T::PARTS)
            .ok_or(GridError::TooLarge)?;
        zero_ghosts(&mut self.values, im.num_owned(), im.num_ghosts(), width)?;
        Ok(())
    }

    // Design: section 29, Listing F2; ADR-0087.
    /// Evaluates `op` applied to this grid function at the quadrature points of `rule` for every
    /// cell block of the mesh.
    ///
    /// Applies the space's finite-element push-forward (identity, covariant Piola, contravariant
    /// Piola or L² Piola, including dense face transformations on tetrahedral spaces and the
    /// signed surface determinant detₛ J on oriented 3D surfaces) and returns a tiled
    /// [`FunctionFields`] with `block_size() * op_val_size * T::PARTS` flat components per
    /// `(cell, point)` in `[block_comp][op_comp][part]` order. See
    /// [Evaluating at quadrature points] and [Geometry views and complex functions].
    ///
    /// # Errors
    ///
    /// - [`GridError::SpaceMismatch`] if `op` is not supported for the space's map type and mesh
    ///   dimensions, or if `T::PARTS` is not `1` or `2`.
    /// - [`GridError::CellNotInRule`] if `rule` omits a cell type present in the mesh.
    /// - [`GridError::BackendMismatch`] if the grid, coefficients or rule's point sets mix
    ///   native CPU and CubeCL. On a different CubeCL server, point sets give
    ///   [`GridError::SpaceMismatch`] and coefficients give [`GridError::Server`] with
    ///   `ServerError::ForeignHandle`.
    /// - [`GridError::UnsupportedBackend`] if a required kernel needs CubeCL on a native grid.
    /// - [`GridError::LengthMismatch`] if the coefficient buffer length was changed via
    ///   [`coefficients_mut`](Self::coefficients_mut).
    /// - Allocation, overflow (`TooLarge`) or device errors.
    ///
    /// # Example
    ///
    /// ```
    /// use tetraloma::prelude::*;
    ///
    /// // `mesh`: a 2×2 triangular unit square on the test device; see "Building a mesh".
    /// # let client = tetraloma_testing::test_client();
    /// # let mesh = tetraloma_testing::square_box(Cell2::Triangle, 2, 1).build::<f32, D2, D2>(&client)?;
    /// let p1 = ElementFamily {
    ///     family: Family::Lagrange,
    ///     degree: 1,
    ///     variant: Variant::Nodal(NodeFamily::Equispaced),
    ///     map: None,
    /// };
    /// let space = FunctionSpace::new(&mesh, p1, Continuity::Continuous, &[])?;
    /// let u = GridFunction::<_, f32>::from_coefficients(
    ///     &space,
    ///     DeviceBuffer::from_host(mesh.client(), &vec![3.0f32; space.index_map().num_local()])?,
    /// )?;
    /// let rule = QuadRule::for_grid(&mesh, 2)?;
    /// let vals = u.evaluate(&rule, Op::Value)?;
    /// assert!(vals.to_host_cell_major(0)?.iter().all(|&v| (v - 3.0).abs() < 1e-5));
    /// let grad = u.evaluate(&rule, Op::Grad)?;
    /// assert_eq!(grad.components(), 2);
    /// assert!(grad.to_host_cell_major(0)?.iter().all(|&v| v.abs() < 1e-5));
    /// # Ok::<(), GridError>(())
    /// ```
    ///
    /// [Evaluating at quadrature points]: https://tetracl.github.io/tetraloma/fem/evaluation.html#evaluating-at-quadrature-points
    /// [Geometry views and complex functions]: https://tetracl.github.io/tetraloma/fem/evaluation.html#geometry-views-and-complex-functions
    pub fn evaluate(&self, rule: &QuadRule<G::F, G::TD>, op: Op) -> Result<FunctionFields<G::F>> {
        crate::eval::evaluate_source(self, rule, op)
    }

    // Design: section 29, Listing F2; ADR-0089.
    /// Evaluates `op` applied to this grid function at every facet quadrature point of `rule` for
    /// every cell block of the mesh.
    ///
    /// Block `b` of the returned [`FunctionFields`] holds `rule.get(cell)?.points().len()` points
    /// per cell in facet-major order, matching
    /// [`FacetPointSet::facet_offsets`](tetraloma_geometry::FacetPointSet::facet_offsets). See
    /// [Evaluating at quadrature points].
    ///
    /// # Errors
    ///
    /// - [`GridError::SpaceMismatch`] if `op` is not supported for the space's map type and mesh
    ///   dimensions, or if `T::PARTS` is not `1` or `2`.
    /// - [`GridError::CellNotInRule`] if `rule` omits a cell type present in the mesh.
    /// - [`GridError::BackendMismatch`] if the grid, coefficients or rule's point sets mix
    ///   native CPU and CubeCL. On a different CubeCL server, point sets give
    ///   [`GridError::SpaceMismatch`] and coefficients give [`GridError::Server`] with
    ///   `ServerError::ForeignHandle`.
    /// - [`GridError::UnsupportedBackend`] if a required kernel needs CubeCL on a native grid.
    /// - [`GridError::LengthMismatch`] if the coefficient buffer length was changed via
    ///   [`coefficients_mut`](Self::coefficients_mut).
    /// - Allocation, overflow (`TooLarge`) or device errors.
    ///
    /// # Example
    ///
    /// ```
    /// use tetraloma::prelude::*;
    ///
    /// // `mesh`: a 2×2 triangular unit square on the test device; see "Building a mesh".
    /// # let client = tetraloma_testing::test_client();
    /// # let mesh = tetraloma_testing::square_box(Cell2::Triangle, 2, 1).build::<f32, D2, D2>(&client)?;
    /// let p1 = ElementFamily {
    ///     family: Family::Lagrange,
    ///     degree: 1,
    ///     variant: Variant::Nodal(NodeFamily::Equispaced),
    ///     map: None,
    /// };
    /// let space = FunctionSpace::new(&mesh, p1, Continuity::Continuous, &[])?;
    /// let u = GridFunction::<_, f32>::from_coefficients(
    ///     &space,
    ///     DeviceBuffer::from_host(mesh.client(), &vec![2.0f32; space.index_map().num_local()])?,
    /// )?;
    /// let frule = FacetQuadRule::for_grid(&mesh, 2)?;
    /// let vals = u.evaluate_facets(&frule, Op::Value)?;
    /// assert_eq!(vals.num_points(0), frule.get(Cell2::Triangle)?.points().len());
    /// assert!(vals.to_host_cell_major(0)?.iter().all(|&v| (v - 2.0).abs() < 1e-5));
    /// # Ok::<(), GridError>(())
    /// ```
    ///
    /// [Evaluating at quadrature points]: https://tetracl.github.io/tetraloma/fem/evaluation.html#evaluating-at-quadrature-points
    pub fn evaluate_facets(
        &self,
        rule: &FacetQuadRule<G::F, G::TD>,
        op: Op,
    ) -> Result<FunctionFields<G::F>> {
        crate::eval::evaluate_source_facets(self, rule, op)
    }

    // Design: section 29, Listing F2; ADR-0087.
    /// Evaluates `op` applied to this grid function at the per-cell reference points `points` of
    /// block `points.block()`, directly on the device without downloading `points`.
    ///
    /// Uses the device orthogonal-basis evaluator with the element's cached expansion coefficients
    /// and per-point geometric factors (clamping pyramid reference coordinate `ξ₂ ≤ 1 − 2⁻¹⁰`,
    /// matching the coordinate pull-back). The returned [`FunctionFields`] has
    /// `grid.cell_blocks().len()` blocks: block `points.block()` holds `points.len()` tiled
    /// single-point items (`num_cells(b0) == points.len()`, `num_points(b0) == 1`, so
    /// `to_host_cell_major(b0)` returns flat `[i][component]` order), and every other block is
    /// empty. Every index `cells[i]` in `points` must lie in `0..cell_blocks[b0].index_map.num_local()`;
    /// cell indices are not downloaded to the host, so out-of-range indices yield unspecified
    /// (but memory-safe) values. See [Evaluating at per-cell points].
    ///
    /// # Errors
    ///
    /// - [`GridError::SpaceMismatch`] if `op` is not supported for the space's map type and mesh
    ///   dimensions, if `T::PARTS` is not `1` or `2`, if `points.block()` is out of range for the
    ///   mesh, or if `points` is non-empty for a block with zero cells.
    /// - [`GridError::BackendMismatch`] if the cell indices, coordinates or coefficients mix
    ///   native CPU and CubeCL with the grid, or [`GridError::Server`] with
    ///   `ServerError::ForeignHandle` for a different CubeCL server, even for empty inputs.
    /// - [`GridError::UnsupportedBackend`] if evaluation requires a CubeCL kernel on a native grid.
    /// - [`GridError::LengthMismatch`] if the coefficient buffer length was changed via
    ///   [`coefficients_mut`](Self::coefficients_mut).
    /// - Allocation, overflow (`TooLarge`) or device errors.
    ///
    /// # Example
    ///
    /// ```
    /// use tetraloma::prelude::*;
    ///
    /// // `mesh`: a 2×2 triangular unit square on the test device; see "Building a mesh".
    /// # let client = tetraloma_testing::test_client();
    /// # let mesh = tetraloma_testing::square_box(Cell2::Triangle, 2, 1).build::<f32, D2, D2>(&client)?;
    /// let p1 = ElementFamily {
    ///     family: Family::Lagrange,
    ///     degree: 1,
    ///     variant: Variant::Nodal(NodeFamily::Equispaced),
    ///     map: None,
    /// };
    /// let space = FunctionSpace::new(&mesh, p1, Continuity::Continuous, &[])?;
    /// let u = GridFunction::<_, f32>::from_coefficients(
    ///     &space,
    ///     DeviceBuffer::from_host(mesh.client(), &vec![4.0f32; space.index_map().num_local()])?,
    /// )?;
    /// let cells = DeviceBuffer::from_host(mesh.client(), &[0u32, 3])?;
    /// let coords = DeviceBuffer::from_host(mesh.client(), &[0.25f32, 0.25, 0.5, 0.25])?;
    /// let cp = CellPoints::<f32, D2>::new(mesh.client(), 0, cells, coords)?;
    /// let vals = u.evaluate_at(&cp, Op::Value)?;
    /// assert_eq!((vals.num_cells(0), vals.num_points(0)), (2, 1));
    /// assert!(vals.to_host_cell_major(0)?.iter().all(|&v| (v - 4.0).abs() < 1e-5));
    /// # Ok::<(), GridError>(())
    /// ```
    ///
    /// [Evaluating at per-cell points]: https://tetracl.github.io/tetraloma/fem/evaluation.html#evaluating-at-per-cell-points
    pub fn evaluate_at(
        &self,
        points: &CellPoints<G::F, G::TD>,
        op: Op,
    ) -> Result<FunctionFields<G::F>> {
        crate::eval_at::evaluate_source_at(self, points, op)
    }
}

mod private {
    pub trait Sealed {}
}

// Design: section 29, Listing F2; ADR-0087.
/// Read-only view of a grid function that borrows its [`FunctionSpace`] and device coefficient
/// buffer without copying, such as a mesh's coordinate geometry ([`GridFunctionRef::geometry`]).
///
/// Like [`GridFunction`], `GridFunctionRef` implements [`Source`] so evaluation and generic code
/// can accept owned and borrowed grid functions uniformly. See [Operators and fields] and
/// [Geometry spaces].
///
/// # Example
///
/// ```
/// use tetraloma::prelude::*;
///
/// // `mesh`: a 2×2 triangular unit square on the test device; see "Building a mesh".
/// # let client = tetraloma_testing::test_client();
/// # let mesh = tetraloma_testing::square_box(Cell2::Triangle, 2, 1).build::<f32, D2, D2>(&client)?;
/// let space = FunctionSpace::geometry(&mesh)?;
/// let coords = GridFunctionRef::geometry(&space)?;
/// assert_eq!(coords.coefficients().len(), mesh.nodes().len());
/// # Ok::<(), GridError>(())
/// ```
///
/// [Operators and fields]: https://tetracl.github.io/tetraloma/fem/evaluation.html#operators-and-fields
/// [Geometry spaces]: https://tetracl.github.io/tetraloma/fem/function-spaces.html#geometry-spaces
pub struct GridFunctionRef<'a, G: DeviceGrid, T: FieldScalar<Real = G::F>> {
    space: &'a FunctionSpace<'a, G>,
    values: &'a DeviceBuffer<G::F>,
    _scalar: PhantomData<T>,
}

impl<'a, G: DeviceGrid> GridFunctionRef<'a, G, G::F>
where
    G::F: FieldScalar<Real = G::F>, // ADR-0088
{
    // Design: section 29, Listing F2; ADR-0087, ADR-0088.
    /// Borrows the mesh's coordinate buffer (`grid.nodes()`) as a read-only grid function on a
    /// geometry [`FunctionSpace`].
    ///
    /// No device memory is copied. Coordinate values are stored relative to `grid.origin()`,
    /// matching [`DeviceGrid::nodes`]. See [Operators and fields] and [Geometry spaces].
    ///
    /// # Errors
    ///
    /// Returns [`GridError::SpaceMismatch`] if `space` was not created by
    /// [`FunctionSpace::geometry`], [`GridError::TooLarge`] if the node-coordinate buffer length
    /// exceeds `u32::MAX`, or [`GridError::LengthMismatch`] if the grid's node buffer does not
    /// match `space.index_map().num_local() * space.block_size()`.
    /// If the node buffer and the grid client mix native CPU and CubeCL, this returns
    /// [`GridError::BackendMismatch`]. Different CubeCL servers give [`GridError::Server`]
    /// with `ServerError::ForeignHandle`.
    ///
    /// # Example
    ///
    /// ```
    /// use tetraloma::prelude::*;
    ///
    /// // `mesh`: a 2×2 triangular unit square on the test device; see "Building a mesh".
    /// # let client = tetraloma_testing::test_client();
    /// # let mesh = tetraloma_testing::square_box(Cell2::Triangle, 2, 1).build::<f32, D2, D2>(&client)?;
    /// let geom_space = FunctionSpace::geometry(&mesh)?;
    /// let geom = GridFunctionRef::geometry(&geom_space)?;
    /// assert_eq!(geom.coefficients().to_host()?, mesh.nodes().to_host()?);
    ///
    /// let p1 = ElementFamily {
    ///     family: Family::Lagrange,
    ///     degree: 1,
    ///     variant: Variant::Nodal(NodeFamily::Equispaced),
    ///     map: None,
    /// };
    /// let regular = FunctionSpace::new(&mesh, p1, Continuity::Continuous, &[2])?;
    /// assert!(matches!(GridFunctionRef::geometry(&regular), Err(GridError::SpaceMismatch(_))));
    /// # Ok::<(), GridError>(())
    /// ```
    ///
    /// [Operators and fields]: https://tetracl.github.io/tetraloma/fem/evaluation.html#operators-and-fields
    /// [Geometry spaces]: https://tetracl.github.io/tetraloma/fem/function-spaces.html#geometry-spaces
    pub fn geometry(space: &'a FunctionSpace<'a, G>) -> Result<Self> {
        if !space.is_geometry() {
            return Err(GridError::SpaceMismatch(
                "GridFunctionRef::geometry requires a space created by FunctionSpace::geometry",
            ));
        }
        let expected = expected_len::<G, G::F>(space)?;
        let values = space.grid().nodes();
        space.grid().client().check_buffer(values)?;
        if values.len() != expected {
            return Err(GridError::LengthMismatch {
                expected,
                found: values.len(),
            });
        }
        Ok(Self {
            space,
            values,
            _scalar: PhantomData,
        })
    }
}

impl<'a, G: DeviceGrid, T: FieldScalar<Real = G::F>> GridFunctionRef<'a, G, T> {
    // Design: section 29, Listing F2; ADR-0087.
    /// Returns the [`FunctionSpace`] this read-only view belongs to.
    ///
    /// See [Operators and fields].
    ///
    /// # Example
    ///
    /// ```
    /// use tetraloma::prelude::*;
    ///
    /// // `mesh`: a 2×2 triangular unit square on the test device; see "Building a mesh".
    /// # let client = tetraloma_testing::test_client();
    /// # let mesh = tetraloma_testing::square_box(Cell2::Triangle, 2, 1).build::<f32, D2, D2>(&client)?;
    /// let space = FunctionSpace::geometry(&mesh)?;
    /// let geom = GridFunctionRef::geometry(&space)?;
    /// assert_eq!(geom.space().block_shape(), &[2]);
    /// # Ok::<(), GridError>(())
    /// ```
    ///
    /// [Operators and fields]: https://tetracl.github.io/tetraloma/fem/evaluation.html#operators-and-fields
    pub fn space(&self) -> &FunctionSpace<'a, G> {
        self.space
    }

    // Design: section 29, Listing F2; ADR-0087.
    /// Returns a shared reference to the borrowed device coefficient buffer in
    /// `[dof][component][part]` layout.
    ///
    /// See [Operators and fields].
    ///
    /// # Example
    ///
    /// ```
    /// use tetraloma::prelude::*;
    ///
    /// // `mesh`: a 2×2 triangular unit square on the test device; see "Building a mesh".
    /// # let client = tetraloma_testing::test_client();
    /// # let mesh = tetraloma_testing::square_box(Cell2::Triangle, 2, 1).build::<f32, D2, D2>(&client)?;
    /// let space = FunctionSpace::geometry(&mesh)?;
    /// let geom = GridFunctionRef::geometry(&space)?;
    /// assert_eq!(geom.coefficients().len(), 9 * 2);
    /// # Ok::<(), GridError>(())
    /// ```
    ///
    /// [Operators and fields]: https://tetracl.github.io/tetraloma/fem/evaluation.html#operators-and-fields
    pub fn coefficients(&self) -> &DeviceBuffer<G::F> {
        self.values
    }

    // Design: section 29, Listing F2; ADR-0087.
    /// Evaluates `op` applied to this read-only grid-function view at the quadrature points of
    /// `rule` for every cell block of the mesh.
    ///
    /// For a geometry view created by [`GridFunctionRef::geometry`], `Op::Value` returns physical
    /// point coordinates relative to `grid.origin()`. See [Evaluating at quadrature points] and
    /// [Geometry views and complex functions].
    ///
    /// # Errors
    ///
    /// - [`GridError::SpaceMismatch`] if `op` is not supported for the space's map type and mesh
    ///   dimensions, or if `T::PARTS` is not `1` or `2`.
    /// - [`GridError::CellNotInRule`] if `rule` omits a cell type present in the mesh.
    /// - [`GridError::BackendMismatch`] if the grid, coefficients or rule's point sets mix
    ///   native CPU and CubeCL. On a different CubeCL server, point sets give
    ///   [`GridError::SpaceMismatch`] and coefficients give [`GridError::Server`] with
    ///   `ServerError::ForeignHandle`.
    /// - [`GridError::UnsupportedBackend`] if a required kernel needs CubeCL on a native grid.
    /// - [`GridError::LengthMismatch`] if the borrowed buffer length does not match the space.
    /// - Allocation, overflow (`TooLarge`) or device errors.
    ///
    /// # Example
    ///
    /// ```
    /// use tetraloma::prelude::*;
    ///
    /// // `mesh`: a 2×2 triangular unit square on the test device; see "Building a mesh".
    /// # let client = tetraloma_testing::test_client();
    /// # let mesh = tetraloma_testing::square_box(Cell2::Triangle, 2, 1).build::<f32, D2, D2>(&client)?;
    /// let geom_space = FunctionSpace::geometry(&mesh)?;
    /// let geom = GridFunctionRef::geometry(&geom_space)?;
    /// let rule = QuadRule::for_grid(&mesh, 2)?;
    /// let rel = geom.evaluate(&rule, Op::Value)?.to_host_cell_major(0)?;
    /// let phys = mesh.physical_points(&rule)?.blocks[0].to_host_cell_major()?;
    /// let origin = mesh.origin();
    /// for (q, &[x, y]) in phys.iter().enumerate() {
    ///     assert!((rel[2 * q] as f64 - (x as f64 - origin[0])).abs() < 1e-5);
    ///     assert!((rel[2 * q + 1] as f64 - (y as f64 - origin[1])).abs() < 1e-5);
    /// }
    /// # Ok::<(), GridError>(())
    /// ```
    ///
    /// [Evaluating at quadrature points]: https://tetracl.github.io/tetraloma/fem/evaluation.html#evaluating-at-quadrature-points
    /// [Geometry views and complex functions]: https://tetracl.github.io/tetraloma/fem/evaluation.html#geometry-views-and-complex-functions
    pub fn evaluate(&self, rule: &QuadRule<G::F, G::TD>, op: Op) -> Result<FunctionFields<G::F>> {
        crate::eval::evaluate_source(self, rule, op)
    }

    // Design: section 29, Listing F2; ADR-0089.
    /// Evaluates `op` applied to this read-only grid-function view at every facet quadrature point
    /// of `rule` for every cell block of the mesh.
    ///
    /// Block `b` of the returned [`FunctionFields`] holds `rule.get(cell)?.points().len()` points
    /// per cell in facet-major order, matching
    /// [`FacetPointSet::facet_offsets`](tetraloma_geometry::FacetPointSet::facet_offsets). See
    /// [Evaluating at quadrature points] and [Geometry views and complex functions].
    ///
    /// # Errors
    ///
    /// - [`GridError::SpaceMismatch`] if `op` is not supported for the space's map type and mesh
    ///   dimensions, or if `T::PARTS` is not `1` or `2`.
    /// - [`GridError::CellNotInRule`] if `rule` omits a cell type present in the mesh.
    /// - [`GridError::BackendMismatch`] if the grid, coefficients or rule's point sets mix
    ///   native CPU and CubeCL. On a different CubeCL server, point sets give
    ///   [`GridError::SpaceMismatch`] and coefficients give [`GridError::Server`] with
    ///   `ServerError::ForeignHandle`.
    /// - [`GridError::UnsupportedBackend`] if a required kernel needs CubeCL on a native grid.
    /// - [`GridError::LengthMismatch`] if the borrowed buffer length does not match the space.
    /// - Allocation, overflow (`TooLarge`) or device errors.
    ///
    /// # Example
    ///
    /// ```
    /// use tetraloma::prelude::*;
    ///
    /// // `mesh`: a 2×2 triangular unit square on the test device; see "Building a mesh".
    /// # let client = tetraloma_testing::test_client();
    /// # let mesh = tetraloma_testing::square_box(Cell2::Triangle, 2, 1).build::<f32, D2, D2>(&client)?;
    /// let geom_space = FunctionSpace::geometry(&mesh)?;
    /// let geom = GridFunctionRef::geometry(&geom_space)?;
    /// let frule = FacetQuadRule::for_grid(&mesh, 2)?;
    /// let vals = geom.evaluate_facets(&frule, Op::Value)?;
    /// assert_eq!(vals.num_points(0), frule.get(Cell2::Triangle)?.points().len());
    /// assert_eq!(vals.components(), 2);
    /// # Ok::<(), GridError>(())
    /// ```
    ///
    /// [Evaluating at quadrature points]: https://tetracl.github.io/tetraloma/fem/evaluation.html#evaluating-at-quadrature-points
    /// [Geometry views and complex functions]: https://tetracl.github.io/tetraloma/fem/evaluation.html#geometry-views-and-complex-functions
    pub fn evaluate_facets(
        &self,
        rule: &FacetQuadRule<G::F, G::TD>,
        op: Op,
    ) -> Result<FunctionFields<G::F>> {
        crate::eval::evaluate_source_facets(self, rule, op)
    }

    // Design: section 29, Listing F2; ADR-0087.
    /// Evaluates `op` applied to this read-only grid-function view at the per-cell reference
    /// points `points` of block `points.block()`, directly on the device without downloading
    /// `points`.
    ///
    /// For a geometry view created by [`GridFunctionRef::geometry`], `Op::Value` returns physical
    /// coordinates relative to `grid.origin()` at each per-cell point. The returned
    /// [`FunctionFields`] has `grid.cell_blocks().len()` blocks, with `points.len()` single-point
    /// items in block `points.block()` and empty other blocks. Every index `cells[i]` in `points`
    /// must lie in `0..cell_blocks[points.block()].index_map.num_local()`; out-of-range indices
    /// yield unspecified (but memory-safe) values because `points` is never downloaded to the
    /// host. See [Evaluating at per-cell points].
    ///
    /// # Errors
    ///
    /// - [`GridError::SpaceMismatch`] if `op` is not supported for the space's map type and mesh
    ///   dimensions, if `T::PARTS` is not `1` or `2`, if `points.block()` is out of range for the
    ///   mesh, or if `points` is non-empty for a block with zero cells.
    /// - [`GridError::BackendMismatch`] if the cell indices, coordinates or coefficients mix
    ///   native CPU and CubeCL with the grid, or [`GridError::Server`] with
    ///   `ServerError::ForeignHandle` for a different CubeCL server, even for empty inputs.
    /// - [`GridError::UnsupportedBackend`] if evaluation requires a CubeCL kernel on a native grid.
    /// - [`GridError::LengthMismatch`] if the borrowed buffer length does not match the space.
    /// - Allocation, overflow (`TooLarge`) or device errors.
    ///
    /// # Example
    ///
    /// ```
    /// use tetraloma::prelude::*;
    ///
    /// // `mesh`: a 2×2 triangular unit square on the test device; see "Building a mesh".
    /// # let client = tetraloma_testing::test_client();
    /// # let mesh = tetraloma_testing::square_box(Cell2::Triangle, 2, 1).build::<f32, D2, D2>(&client)?;
    /// let geom_space = FunctionSpace::geometry(&mesh)?;
    /// let geom = GridFunctionRef::geometry(&geom_space)?;
    /// let cells = DeviceBuffer::from_host(mesh.client(), &[0u32, 1])?;
    /// let coords = DeviceBuffer::from_host(mesh.client(), &[1.0 / 3.0_f32, 1.0 / 3.0, 0.25, 0.25])?;
    /// let cp = CellPoints::<f32, D2>::new(mesh.client(), 0, cells, coords)?;
    /// let vals = geom.evaluate_at(&cp, Op::Value)?;
    /// assert_eq!((vals.num_cells(0), vals.num_points(0), vals.components()), (2, 1, 2));
    /// # Ok::<(), GridError>(())
    /// ```
    ///
    /// [Evaluating at per-cell points]: https://tetracl.github.io/tetraloma/fem/evaluation.html#evaluating-at-per-cell-points
    pub fn evaluate_at(
        &self,
        points: &CellPoints<G::F, G::TD>,
        op: Op,
    ) -> Result<FunctionFields<G::F>> {
        crate::eval_at::evaluate_source_at(self, points, op)
    }
}

// Design: section 29, Listing F2; ADR-0087.
/// Read-only access to a grid function's [`FunctionSpace`] and device coefficient buffer.
///
/// This sealed trait is implemented by [`GridFunction`] and [`GridFunctionRef`] so evaluation and
/// generic finite-element routines can read owned and borrowed functions uniformly. See
/// [Operators and fields].
///
/// # Example
///
/// ```
/// use tetraloma::prelude::*;
///
/// fn coeff_len<G: DeviceGrid, S: Source<G>>(src: &S) -> usize {
///     src.coefficients().len()
/// }
///
/// // `mesh`: a 2×2 triangular unit square on the test device; see "Building a mesh".
/// # let client = tetraloma_testing::test_client();
/// # let mesh = tetraloma_testing::square_box(Cell2::Triangle, 2, 1).build::<f32, D2, D2>(&client)?;
/// let geom_space = FunctionSpace::geometry(&mesh)?;
/// let owned = GridFunction::<_, f32>::zeros(&geom_space)?;
/// let borrowed = GridFunctionRef::geometry(&geom_space)?;
/// assert_eq!(coeff_len(&owned), coeff_len(&borrowed));
/// # Ok::<(), GridError>(())
/// ```
///
/// [Operators and fields]: https://tetracl.github.io/tetraloma/fem/evaluation.html#operators-and-fields
pub trait Source<G: DeviceGrid>: private::Sealed {
    /// Coefficient scalar type (`f32`, `f64`, `Complex<f32>`, or `Complex<f64>`).
    type Scalar: FieldScalar<Real = G::F>;

    /// Returns the underlying [`FunctionSpace`].
    ///
    /// See [Operators and fields].
    ///
    /// # Example
    ///
    /// ```
    /// use tetraloma::prelude::*;
    ///
    /// fn global_dofs<G: DeviceGrid, S: Source<G>>(src: &S) -> u64 {
    ///     src.space().num_global_dofs()
    /// }
    ///
    /// // `mesh`: a 2×2 triangular unit square on the test device; see "Building a mesh".
    /// # let client = tetraloma_testing::test_client();
    /// # let mesh = tetraloma_testing::square_box(Cell2::Triangle, 2, 1).build::<f32, D2, D2>(&client)?;
    /// let space = FunctionSpace::geometry(&mesh)?;
    /// let geom = GridFunctionRef::geometry(&space)?;
    /// assert_eq!(global_dofs(&geom), 9);
    /// # Ok::<(), GridError>(())
    /// ```
    ///
    /// [Operators and fields]: https://tetracl.github.io/tetraloma/fem/evaluation.html#operators-and-fields
    fn space(&self) -> &FunctionSpace<'_, G>;

    /// Returns the underlying device coefficient buffer in `[dof][component][part]` layout.
    ///
    /// See [Operators and fields].
    ///
    /// # Example
    ///
    /// ```
    /// use tetraloma::prelude::*;
    ///
    /// fn buffer_len<G: DeviceGrid, S: Source<G>>(src: &S) -> usize {
    ///     src.coefficients().len()
    /// }
    ///
    /// // `mesh`: a 2×2 triangular unit square on the test device; see "Building a mesh".
    /// # let client = tetraloma_testing::test_client();
    /// # let mesh = tetraloma_testing::square_box(Cell2::Triangle, 2, 1).build::<f32, D2, D2>(&client)?;
    /// let space = FunctionSpace::geometry(&mesh)?;
    /// let owned = GridFunction::<_, f32>::zeros(&space)?;
    /// assert_eq!(buffer_len(&owned), 18);
    /// # Ok::<(), GridError>(())
    /// ```
    ///
    /// [Operators and fields]: https://tetracl.github.io/tetraloma/fem/evaluation.html#operators-and-fields
    fn coefficients(&self) -> &DeviceBuffer<G::F>;
}

impl<G: DeviceGrid, T: FieldScalar<Real = G::F>> private::Sealed for GridFunction<'_, G, T> {}

impl<G: DeviceGrid, T: FieldScalar<Real = G::F>> Source<G> for GridFunction<'_, G, T> {
    type Scalar = T;

    fn space(&self) -> &FunctionSpace<'_, G> {
        self.space
    }

    fn coefficients(&self) -> &DeviceBuffer<G::F> {
        &self.values
    }
}

impl<G: DeviceGrid, T: FieldScalar<Real = G::F>> private::Sealed for GridFunctionRef<'_, G, T> {}

impl<G: DeviceGrid, T: FieldScalar<Real = G::F>> Source<G> for GridFunctionRef<'_, G, T> {
    type Scalar = T;

    fn space(&self) -> &FunctionSpace<'_, G> {
        self.space
    }

    fn coefficients(&self) -> &DeviceBuffer<G::F> {
        self.values
    }
}

#[cfg(test)]
mod tests {
    use num_complex::Complex;
    use tetraloma::{Cell2, D2, DeviceGrid, GhostMode, MeshBuilder, PlanarMesh};
    use tetraloma_device::{Client, DeviceBuffer, FieldScalar, Real};
    use tetraloma_element::{Family, Variant};
    use tetraloma_parallel::{CommDyn, CommExt};
    use tetraloma_refcell::NodeFamily;
    use tetraloma_testing::{ThreadComm, square_box, supports, test_client};
    use tetraloma_topology::GridError;

    use crate::{Continuity, ElementFamily, FunctionSpace, GridFunction, GridFunctionRef, Source};

    fn p1() -> ElementFamily {
        ElementFamily {
            family: Family::Lagrange,
            degree: 1,
            variant: Variant::Nodal(NodeFamily::Equispaced),
            map: None,
        }
    }

    fn bits<F: Real>(xs: &[F]) -> Vec<u64> {
        xs.iter().map(|v| v.widen().to_bits()).collect()
    }

    fn check_constructors_and_serial<F: Real + FieldScalar<Real = F>>(client: &Client)
    where
        Complex<F>: FieldScalar<Real = F>,
    {
        let mesh = square_box(Cell2::Triangle, 2, 1)
            .build::<F, D2, D2>(client)
            .unwrap();
        let sp = FunctionSpace::new(&mesh, p1(), Continuity::Continuous, &[]).unwrap();
        let sp_vec = FunctionSpace::new(&mesh, p1(), Continuity::Continuous, &[3]).unwrap();
        let n = sp.index_map().num_local();
        assert_eq!(n, 9);

        let zr = GridFunction::<_, F>::zeros(&sp).unwrap();
        let zc = GridFunction::<_, Complex<F>>::zeros(&sp_vec).unwrap();
        assert_eq!(
            (zr.space().num_global_dofs(), zr.coefficients().len()),
            (9, n)
        );
        assert_eq!(zc.coefficients().len(), n * 6);
        assert!(
            bits(&zr.coefficients().to_host().unwrap())
                .iter()
                .all(|&b| b == 0)
        );
        assert!(
            bits(&zc.coefficients().to_host().unwrap())
                .iter()
                .all(|&b| b == 0)
        );

        // LengthMismatch on short/long buffers.
        assert!(matches!(
            GridFunction::<_, F>::from_coefficients(&sp, DeviceBuffer::<F>::zeros(client, n - 1).unwrap()),
            Err(GridError::LengthMismatch { expected, found }) if expected == n && found == n - 1
        ));
        assert!(matches!(
            GridFunction::<_, Complex<F>>::from_coefficients(&sp, DeviceBuffer::<F>::zeros(client, n * 2 + 1).unwrap()),
            Err(GridError::LengthMismatch { expected, found }) if expected == n * 2 && found == n * 2 + 1
        ));

        // Serial 0-ghost no-ops leave coefficients untouched (including -0.0).
        let vals: Vec<F> = (0..n * 2)
            .map(|i| F::narrow(if i == 0 { -0.0 } else { (i as f64) - 4.5 }))
            .collect();
        let mut gf = GridFunction::<_, Complex<F>>::from_coefficients(
            &sp,
            DeviceBuffer::from_host(client, &vals).unwrap(),
        )
        .unwrap();
        gf.update_ghosts().unwrap();
        gf.accumulate_ghosts().unwrap();
        assert_eq!(bits(&gf.coefficients().to_host().unwrap()), bits(&vals));

        // Wrong buffer length via coefficients_mut fails both halo calls.
        *gf.coefficients_mut() = DeviceBuffer::<F>::zeros(client, 1).unwrap();
        assert!(matches!(
            gf.update_ghosts(),
            Err(GridError::LengthMismatch { expected, found }) if expected == n * 2 && found == 1
        ));
        assert!(matches!(
            gf.accumulate_ghosts(),
            Err(GridError::LengthMismatch { expected, found }) if expected == n * 2 && found == 1
        ));

        // Empty mesh (0 local DOFs) works cleanly.
        let empty: PlanarMesh<F> = MeshBuilder::new(client).build().unwrap();
        let sp_empty = FunctionSpace::new(&empty, p1(), Continuity::Continuous, &[2]).unwrap();
        let mut gf_empty = GridFunction::<_, Complex<F>>::zeros(&sp_empty).unwrap();
        assert_eq!(gf_empty.coefficients().len(), 0);
        gf_empty.update_ghosts().unwrap();
        gf_empty.accumulate_ghosts().unwrap();
    }

    #[test]
    fn constructors_and_serial_noops() {
        let client = test_client();
        check_constructors_and_serial::<f32>(&client);
        if supports::<f64>(&client) {
            check_constructors_and_serial::<f64>(&client);
        }
    }

    fn check_distributed_ghost_zeroing<F: Real + FieldScalar<Real = F>>()
    where
        Complex<F>: FieldScalar<Real = F>,
    {
        let host = square_box(Cell2::Triangle, 3, 1);
        for (ranks, mode) in [
            (2, GhostMode::SharedFacet),
            (3, GhostMode::SharedFacet),
            (2, GhostMode::None),
        ] {
            ThreadComm::run(ranks, |comm| {
                let c = test_client();
                let mut chunk = host.chunk(comm.rank(), comm.size());
                chunk.tags.clear();
                chunk.tag_names.clear();
                let mesh = chunk
                    .builder::<F, D2, D2>(&c)
                    .unwrap()
                    .ghosts(mode)
                    .build_on(comm.clone())
                    .unwrap();
                let sp = FunctionSpace::new(&mesh, p1(), Continuity::Continuous, &[2]).unwrap();
                let im = sp.index_map();
                let (owned, local) = (im.num_owned(), im.num_local());
                if mode == GhostMode::SharedFacet {
                    assert!(comm.sum(im.num_ghosts() as u64) > 0);
                }

                // Real and complex functions share space's cached scatterers; repeated calls reuse them.
                let mut gf_re = GridFunction::<_, F>::zeros(&sp).unwrap();
                let mut gf_cx = GridFunction::<_, Complex<F>>::zeros(&sp).unwrap();
                let mut init_re = vec![F::narrow(-0.0); local * 2];
                let mut init_cx = vec![F::narrow(-0.0); local * 4];
                for i in 0..owned {
                    let g = (im.owned_range().0 + i as i64) as f64;
                    (init_re[i * 2], init_re[i * 2 + 1]) = (F::narrow(g + 1.0), F::narrow(2.0 * g));
                    init_cx[i * 4..i * 4 + 4].copy_from_slice(&[
                        F::narrow(g + 1.0),
                        F::narrow(-(g + 0.5)),
                        F::narrow(2.0 * g + 3.0),
                        F::narrow(0.25 * g - 1.0),
                    ]);
                }
                for g in 0..im.num_ghosts() {
                    let (br, bc) = ((owned + g) * 2, (owned + g) * 4);
                    (init_re[br], init_re[br + 1]) = (F::narrow(-9.0), F::narrow(-0.0));
                    init_cx[bc..bc + 4].copy_from_slice(&[
                        F::narrow(-99.0),
                        F::narrow(-0.0),
                        F::narrow(42.5),
                        F::narrow(-7.25),
                    ]);
                }
                gf_re.coefficients_mut().write_host(&init_re).unwrap();
                gf_cx.coefficients_mut().write_host(&init_cx).unwrap();
                gf_re.update_ghosts().unwrap();
                gf_cx.update_ghosts().unwrap();
                let fwd_re = gf_re.coefficients().to_host().unwrap();
                let fwd_cx = gf_cx.coefficients().to_host().unwrap();
                for (g, &gid) in im.ghosts().iter().enumerate() {
                    let gf = gid as f64;
                    let (br, bc) = ((owned + g) * 2, (owned + g) * 4);
                    assert_eq!(fwd_re[br].widen(), F::narrow(gf + 1.0).widen());
                    assert_eq!(fwd_re[br + 1].widen(), F::narrow(2.0 * gf).widen());
                    assert_eq!(fwd_cx[bc].widen(), F::narrow(gf + 1.0).widen());
                    assert_eq!(fwd_cx[bc + 1].widen(), F::narrow(-(gf + 0.5)).widen());
                    assert_eq!(fwd_cx[bc + 2].widen(), F::narrow(2.0 * gf + 3.0).widen());
                    assert_eq!(fwd_cx[bc + 3].widen(), F::narrow(0.25 * gf - 1.0).widen());
                }

                // Accumulate twice: first adds ghosts and zeroes them strictly to +0.0; second is a no-op.
                gf_re.accumulate_ghosts().unwrap();
                gf_cx.accumulate_ghosts().unwrap();
                let acc1_re = gf_re.coefficients().to_host().unwrap();
                let acc1_cx = gf_cx.coefficients().to_host().unwrap();
                assert!(bits(&acc1_re[owned * 2..local * 2]).iter().all(|&b| b == 0));
                assert!(bits(&acc1_cx[owned * 4..local * 4]).iter().all(|&b| b == 0));
                gf_re.accumulate_ghosts().unwrap();
                gf_cx.accumulate_ghosts().unwrap();
                assert_eq!(
                    bits(&gf_re.coefficients().to_host().unwrap()),
                    bits(&acc1_re)
                );
                assert_eq!(
                    bits(&gf_cx.coefficients().to_host().unwrap()),
                    bits(&acc1_cx)
                );
            });
        }
    }

    #[test]
    fn distributed_update_and_accumulate_zero_ghosts() {
        let client = test_client();
        check_distributed_ghost_zeroing::<f32>();
        if supports::<f64>(&client) {
            check_distributed_ghost_zeroing::<f64>();
        }
    }

    /// M14 gate G4: coefficient-vector length `num_local * block_size * PARTS > u32::MAX`
    /// returns `TooLarge` across `GridFunction`, `Scatterer`, `zero_ghosts` and E-vector kernels.
    #[test]
    fn grid_function_rejects_coeff_len_above_u32_max() {
        if usize::BITS <= u32::BITS {
            return;
        }
        let client = test_client();
        let half_plus_one = (u32::MAX as usize / 2) + 1;
        let big_map = || {
            tetraloma_parallel::IndexMap::new(&tetraloma_parallel::Serial, half_plus_one).unwrap()
        };
        let empty_mesh: PlanarMesh<f32> = MeshBuilder::new(&client).build().unwrap();
        let sp_vec = FunctionSpace::new(&empty_mesh, p1(), Continuity::Continuous, &[2])
            .unwrap()
            .with_test_index_map(big_map());
        let sp_sca = FunctionSpace::new(&empty_mesh, p1(), Continuity::Continuous, &[])
            .unwrap()
            .with_test_index_map(big_map());
        let mut empty = DeviceBuffer::<f32>::uninit(&client, 0).unwrap();

        assert!(matches!(
            GridFunction::<_, f32>::zeros(&sp_vec),
            Err(GridError::TooLarge)
        ));
        assert!(matches!(
            GridFunction::<_, f32>::from_coefficients(
                &sp_vec,
                DeviceBuffer::<f32>::uninit(&client, 0).unwrap()
            ),
            Err(GridError::TooLarge)
        ));
        assert!(matches!(sp_vec.scatterer(1), Err(GridError::TooLarge)));
        assert!(matches!(
            GridFunction::<_, Complex<f32>>::zeros(&sp_sca),
            Err(GridError::TooLarge)
        ));
        assert!(matches!(
            GridFunction::<_, Complex<f32>>::from_coefficients(
                &sp_sca,
                DeviceBuffer::<f32>::uninit(&client, 0).unwrap()
            ),
            Err(GridError::TooLarge)
        ));
        assert!(matches!(sp_sca.scatterer(2), Err(GridError::TooLarge)));
        assert!(matches!(
            super::zero_ghosts(&mut empty, half_plus_one, 1, 2),
            Err(GridError::TooLarge)
        ));
        assert!(matches!(
            crate::kernels::gather_to_evector(&sp_vec, &empty, 1),
            Err(GridError::TooLarge)
        ));
        assert!(matches!(
            crate::kernels::accumulate_from_evector(
                &sp_vec,
                &crate::kernels::FunctionEVector { blocks: vec![] },
                1
            ),
            Err(GridError::TooLarge)
        ));
        let sp_geom_big = FunctionSpace::geometry(&empty_mesh)
            .unwrap()
            .with_test_index_map(big_map());
        assert!(matches!(
            GridFunctionRef::geometry(&sp_geom_big),
            Err(GridError::TooLarge)
        ));
    }

    fn check_geometry_ref_and_source<F: Real + FieldScalar<Real = F>>(client: &Client)
    where
        Complex<F>: FieldScalar<Real = F>,
    {
        fn source_summary<G: tetraloma_geometry::DeviceGrid, S: Source<G>>(
            s: &S,
        ) -> (u64, usize, usize) {
            (
                s.space().num_global_dofs(),
                s.coefficients().len(),
                S::Scalar::PARTS,
            )
        }

        let mesh = square_box(Cell2::Triangle, 2, 2)
            .build::<F, D2, D2>(client)
            .unwrap();
        let geom_sp = FunctionSpace::geometry(&mesh).unwrap();
        let geom = GridFunctionRef::geometry(&geom_sp).unwrap();
        assert_eq!(geom.space().block_shape(), &[2]);
        assert_eq!(
            bits(&geom.coefficients().to_host().unwrap()),
            bits(&mesh.nodes().to_host().unwrap())
        );
        let owned = GridFunction::<_, F>::zeros(&geom_sp).unwrap();
        let owned_cx = GridFunction::<_, Complex<F>>::zeros(&geom_sp).unwrap();
        assert_eq!(source_summary(&geom), (25, 50, 1));
        assert_eq!(source_summary(&owned), (25, 50, 1));
        assert_eq!(source_summary(&owned_cx), (25, 100, 2));

        // FunctionSpace::new with identical family and block_shape [GD] is still rejected.
        let m1 = square_box(Cell2::Triangle, 2, 1)
            .build::<F, D2, D2>(client)
            .unwrap();
        let non_geom = FunctionSpace::new(&m1, p1(), Continuity::Continuous, &[2]).unwrap();
        assert!(matches!(
            GridFunctionRef::geometry(&non_geom),
            Err(GridError::SpaceMismatch(_))
        ));

        // Empty mesh geometry view works with 0-length node buffer.
        let empty: PlanarMesh<F> = MeshBuilder::new(client).build().unwrap();
        let empty_geom_sp = FunctionSpace::geometry(&empty).unwrap();
        let empty_geom = GridFunctionRef::geometry(&empty_geom_sp).unwrap();
        assert_eq!(empty_geom.coefficients().len(), 0);
    }

    #[test]
    fn geometry_ref_and_source_trait() {
        let client = test_client();
        check_geometry_ref_and_source::<f32>(&client);
        if supports::<f64>(&client) {
            check_geometry_ref_and_source::<f64>(&client);
        }
    }
}
