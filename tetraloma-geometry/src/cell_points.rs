//! `CellPoints` (Listing Q1; ADR-0081).

use core::marker::PhantomData;

use tetraloma_device::Client;
use tetraloma_device::{DeviceBuffer, Real, check_precision};
use tetraloma_dims::TopoDim;
use tetraloma_topology::{GridError, Result};

// Design: section 27 ("Quadrature rules and point sets"), Listing Q1; ADR-0081.
/// Per-cell reference points of one cell block, stored on the device: point `i` lies in local
/// cell `cells[i]` at reference coordinates `points[i * tdim .. (i + 1) * tdim]`.
///
/// Unlike a [`PointSet`](crate::PointSet), which evaluates every cell at the same reference
/// points, `CellPoints` associates each point with its own cell in a single block (for example
/// for singular quadrature or probe evaluation). Pass it to `GridFunction::evaluate_at` or
/// `GridFunctionRef::evaluate_at` to evaluate a grid function or its derivatives at these points
/// on the device. See [Point sets] and [Evaluating at per-cell points].
///
/// # Example
///
/// ```
/// use tetraloma_device::DeviceBuffer;
/// use tetraloma_dims::D2;
/// use tetraloma_geometry::CellPoints;
///
/// // A client from `tetraloma_device::Device::from(cubecl::Device::cpu()?).client()?`.
/// # let client = tetraloma_testing::test_client();
/// let cells = DeviceBuffer::from_host(&client, &[0u32, 1]).unwrap();
/// let coords = DeviceBuffer::from_host(&client, &[0.25f32, 0.25, 0.5, 0.25]).unwrap();
/// let cp = CellPoints::<f32, D2>::new(&client, 0, cells, coords).unwrap();
/// assert_eq!((cp.block(), cp.len()), (0, 2));
/// ```
///
/// [Point sets]: https://tetracl.github.io/tetraloma/concepts/quadrature.html#point-sets
/// [Evaluating at per-cell points]: https://tetracl.github.io/tetraloma/fem/evaluation.html#evaluating-at-per-cell-points
pub struct CellPoints<F: Real, TD: TopoDim> {
    block: usize,
    cells: DeviceBuffer<u32>,
    points: DeviceBuffer<F>,
    client: Client,
    _td: PhantomData<TD>,
}

impl<F: Real, TD: TopoDim> CellPoints<F, TD> {
    // Design: section 27 ("Quadrature rules and point sets"), Listing Q1; ADR-0081.
    /// Creates a container of per-cell reference points for cell block `block`.
    ///
    /// Point `i` lies in local cell `cells[i]` at reference coordinates
    /// `points[i * TD::N .. (i + 1) * TD::N]`. Both buffers must be compatible with
    /// `client`, even when empty. See [Point sets].
    ///
    /// # Errors
    ///
    /// Mixing native CPU and CubeCL gives [`GridError::BackendMismatch`]. A buffer from
    /// another CubeCL server gives [`GridError::Server`] with `ServerError::ForeignHandle`.
    /// Other errors are `UnsupportedPrecision` if `client` does not support `F`, `TooLarge` if
    /// `cells.len() * TD::N` overflows `usize` and `LengthMismatch` if
    /// `points.len() != cells.len() * TD::N`.
    ///
    /// # Example
    ///
    /// ```
    /// use tetraloma_device::DeviceBuffer;
    /// use tetraloma_dims::D2;
    /// use tetraloma_geometry::CellPoints;
    ///
    /// // A client from `tetraloma_device::Device::from(cubecl::Device::cpu()?).client()?`.
    /// # let client = tetraloma_testing::test_client();
    /// let cells = DeviceBuffer::from_host(&client, &[0u32, 0, 1]).unwrap();
    /// let points = DeviceBuffer::from_host(&client, &[0.1f32, 0.2, 0.3, 0.4, 0.5, 0.1]).unwrap();
    /// let cp = CellPoints::<f32, D2>::new(&client, 0, cells, points).unwrap();
    /// assert_eq!(cp.len(), 3);
    /// ```
    ///
    /// [Point sets]: https://tetracl.github.io/tetraloma/concepts/quadrature.html#point-sets
    pub fn new(
        client: &Client,
        block: usize,
        cells: DeviceBuffer<u32>,
        points: DeviceBuffer<F>,
    ) -> Result<Self> {
        client.check_buffer(&cells)?;
        client.check_buffer(&points)?;
        check_precision::<F>(client)?;
        let expected = cells.len().checked_mul(TD::N).ok_or(GridError::TooLarge)?;
        if points.len() != expected {
            return Err(GridError::LengthMismatch {
                expected,
                found: points.len(),
            });
        }
        Ok(Self {
            block,
            cells,
            points,
            client: client.clone(),
            _td: PhantomData,
        })
    }

    // Design: section 27 ("Quadrature rules and point sets"), Listing Q1; ADR-0081.
    /// The index of the cell block that `cells` indexes into. See [Point sets].
    ///
    /// # Example
    ///
    /// ```
    /// use tetraloma_device::DeviceBuffer;
    /// use tetraloma_dims::D2;
    /// use tetraloma_geometry::CellPoints;
    ///
    /// // A client from `tetraloma_device::Device::from(cubecl::Device::cpu()?).client()?`.
    /// # let client = tetraloma_testing::test_client();
    /// let cells = DeviceBuffer::from_host(&client, &[0u32]).unwrap();
    /// let points = DeviceBuffer::from_host(&client, &[0.25f32, 0.25]).unwrap();
    /// let cp = CellPoints::<f32, D2>::new(&client, 1, cells, points).unwrap();
    /// assert_eq!(cp.block(), 1);
    /// ```
    ///
    /// [Point sets]: https://tetracl.github.io/tetraloma/concepts/quadrature.html#point-sets
    pub fn block(&self) -> usize {
        self.block
    }

    // Design: section 27 ("Quadrature rules and point sets"), Listing Q1; ADR-0081.
    /// The number of `(cell, ξ)` pairs held by this container. See [Point sets].
    ///
    /// # Example
    ///
    /// ```
    /// use tetraloma_device::DeviceBuffer;
    /// use tetraloma_dims::D1;
    /// use tetraloma_geometry::CellPoints;
    ///
    /// // A client from `tetraloma_device::Device::from(cubecl::Device::cpu()?).client()?`.
    /// # let client = tetraloma_testing::test_client();
    /// let cells = DeviceBuffer::from_host(&client, &[0u32, 2]).unwrap();
    /// let points = DeviceBuffer::from_host(&client, &[0.25f32, 0.75]).unwrap();
    /// let cp = CellPoints::<f32, D1>::new(&client, 0, cells, points).unwrap();
    /// assert_eq!(cp.len(), 2);
    /// ```
    ///
    /// [Point sets]: https://tetracl.github.io/tetraloma/concepts/quadrature.html#point-sets
    pub fn len(&self) -> usize {
        self.cells.len()
    }

    // Design: section 27 ("Quadrature rules and point sets"), Listing Q1; ADR-0081.
    /// Whether this container holds no points. See [Point sets].
    ///
    /// # Example
    ///
    /// ```
    /// use tetraloma_device::DeviceBuffer;
    /// use tetraloma_dims::D2;
    /// use tetraloma_geometry::CellPoints;
    ///
    /// // A client from `tetraloma_device::Device::from(cubecl::Device::cpu()?).client()?`.
    /// # let client = tetraloma_testing::test_client();
    /// let cells = DeviceBuffer::<u32>::from_host(&client, &[]).unwrap();
    /// let points = DeviceBuffer::<f32>::from_host(&client, &[]).unwrap();
    /// let cp = CellPoints::<f32, D2>::new(&client, 0, cells, points).unwrap();
    /// assert!(cp.is_empty());
    /// ```
    ///
    /// [Point sets]: https://tetracl.github.io/tetraloma/concepts/quadrature.html#point-sets
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    // Design: section 27 ("Quadrature rules and point sets"), Listing Q1; ADR-0081.
    /// The local cell indices `[len]` on the device. See [Point sets].
    ///
    /// # Example
    ///
    /// ```
    /// use tetraloma_device::DeviceBuffer;
    /// use tetraloma_dims::D1;
    /// use tetraloma_geometry::CellPoints;
    ///
    /// // A client from `tetraloma_device::Device::from(cubecl::Device::cpu()?).client()?`.
    /// # let client = tetraloma_testing::test_client();
    /// let cells = DeviceBuffer::from_host(&client, &[1u32, 3]).unwrap();
    /// let points = DeviceBuffer::from_host(&client, &[0.2f32, 0.8]).unwrap();
    /// let cp = CellPoints::<f32, D1>::new(&client, 0, cells, points).unwrap();
    /// assert_eq!(cp.cells().to_host().unwrap(), vec![1, 3]);
    /// ```
    ///
    /// [Point sets]: https://tetracl.github.io/tetraloma/concepts/quadrature.html#point-sets
    pub fn cells(&self) -> &DeviceBuffer<u32> {
        &self.cells
    }

    // Design: section 27 ("Quadrature rules and point sets"), Listing Q1; ADR-0081.
    /// The flat reference coordinates `[len][tdim]` on the device. See [Point sets].
    ///
    /// # Example
    ///
    /// ```
    /// use tetraloma_device::DeviceBuffer;
    /// use tetraloma_dims::D2;
    /// use tetraloma_geometry::CellPoints;
    ///
    /// // A client from `tetraloma_device::Device::from(cubecl::Device::cpu()?).client()?`.
    /// # let client = tetraloma_testing::test_client();
    /// let cells = DeviceBuffer::from_host(&client, &[0u32]).unwrap();
    /// let points = DeviceBuffer::from_host(&client, &[0.25f32, 0.5]).unwrap();
    /// let cp = CellPoints::<f32, D2>::new(&client, 0, cells, points).unwrap();
    /// assert_eq!(cp.points().to_host().unwrap(), vec![0.25, 0.5]);
    /// ```
    ///
    /// [Point sets]: https://tetracl.github.io/tetraloma/concepts/quadrature.html#point-sets
    pub fn points(&self) -> &DeviceBuffer<F> {
        &self.points
    }

    // Design: section 27 ("Quadrature rules and point sets"), Listing Q1; ADR-0081.
    /// The client that holds the device buffers. See [Point sets].
    ///
    /// # Example
    ///
    /// ```
    /// use tetraloma_device::DeviceBuffer;
    /// use tetraloma_dims::D1;
    /// use tetraloma_geometry::CellPoints;
    ///
    /// // A client from `tetraloma_device::Device::from(cubecl::Device::cpu()?).client()?`.
    /// # let client = tetraloma_testing::test_client();
    /// let cells = DeviceBuffer::from_host(&client, &[0u32]).unwrap();
    /// let points = DeviceBuffer::from_host(&client, &[0.5f32]).unwrap();
    /// let cp = CellPoints::<f32, D1>::new(&client, 0, cells, points).unwrap();
    /// assert_eq!(cp.client().name(), client.name());
    /// ```
    ///
    /// [Point sets]: https://tetracl.github.io/tetraloma/concepts/quadrature.html#point-sets
    pub fn client(&self) -> &Client {
        &self.client
    }
}

#[cfg(test)]
mod tests {
    use tetraloma_dims::{D1, D2, D3};

    use super::*;

    #[test]
    fn empty_and_non_empty_cell_points_and_validation() {
        let client = tetraloma_testing::test_client();

        let empty = CellPoints::<f32, D2>::new(
            &client,
            2,
            DeviceBuffer::from_host(&client, &[]).unwrap(),
            DeviceBuffer::from_host(&client, &[]).unwrap(),
        )
        .unwrap();
        assert_eq!(empty.block(), 2);
        assert_eq!(empty.len(), 0);
        assert!(empty.is_empty());
        assert_eq!(empty.cells().len(), 0);
        assert_eq!(empty.points().len(), 0);
        assert_eq!(empty.client().name(), client.name());

        let cp1 = CellPoints::<f32, D1>::new(
            &client,
            0,
            DeviceBuffer::from_host(&client, &[3u32, 1]).unwrap(),
            DeviceBuffer::from_host(&client, &[0.25f32, 0.75]).unwrap(),
        )
        .unwrap();
        assert_eq!((cp1.block(), cp1.len(), cp1.is_empty()), (0, 2, false));
        assert_eq!(cp1.cells().to_host().unwrap(), vec![3, 1]);
        assert_eq!(cp1.points().to_host().unwrap(), vec![0.25, 0.75]);

        let cp3 = CellPoints::<f32, D3>::new(
            &client,
            1,
            DeviceBuffer::from_host(&client, &[0u32]).unwrap(),
            DeviceBuffer::from_host(&client, &[0.1f32, 0.2, 0.3]).unwrap(),
        )
        .unwrap();
        assert_eq!((cp3.block(), cp3.len(), cp3.is_empty()), (1, 1, false));
        assert_eq!(cp3.points().to_host().unwrap(), vec![0.1, 0.2, 0.3]);

        assert!(matches!(
            CellPoints::<f32, D2>::new(
                &client,
                0,
                DeviceBuffer::from_host(&client, &[0u32, 1]).unwrap(),
                DeviceBuffer::from_host(&client, &[0.1f32, 0.2, 0.3]).unwrap(),
            ),
            Err(GridError::LengthMismatch {
                expected: 4,
                found: 3
            })
        ));
        assert!(matches!(
            CellPoints::<f32, D2>::new(
                &client,
                0,
                DeviceBuffer::from_host(&client, &[]).unwrap(),
                DeviceBuffer::from_host(&client, &[0.1f32, 0.2]).unwrap(),
            ),
            Err(GridError::LengthMismatch {
                expected: 0,
                found: 2
            })
        ));
        assert!(matches!(
            CellPoints::<f32, D3>::new(
                &client,
                0,
                DeviceBuffer::from_host(&client, &[0u32, 1]).unwrap(),
                DeviceBuffer::from_host(&client, &[0.1f32; 5]).unwrap(),
            ),
            Err(GridError::LengthMismatch {
                expected: 6,
                found: 5
            })
        ));

        if !tetraloma_testing::supports::<f64>(&client) {
            let cells = DeviceBuffer::<u32>::uninit(&client, 0).unwrap();
            let points = DeviceBuffer::<f64>::uninit(&client, 0).unwrap();
            assert!(matches!(
                CellPoints::<f64, D2>::new(&client, 0, cells, points),
                Err(GridError::UnsupportedPrecision { .. })
            ));
        }
    }

    #[test]
    fn cell_points_rejects_mixed_backend_and_foreign_server_buffers() {
        use tetraloma_device::{ServerError, testing::foreign_client};
        use tetraloma_testing::cubecl_reference_client;

        let cubecl = cubecl_reference_client();
        let foreign = foreign_client();
        let native = Client::cpu().unwrap();
        let native_other = Client::cpu_with_threads(2).unwrap();

        // Separately constructed native clients share the host memory domain.
        let ok_native = CellPoints::<f32, D2>::new(
            &native,
            0,
            DeviceBuffer::from_host(&native_other, &[0u32]).unwrap(),
            DeviceBuffer::from_host(&native_other, &[0.25f32, 0.25]).unwrap(),
        )
        .unwrap();
        assert_eq!(ok_native.len(), 1);

        // Both empty and non-empty buffers must reject mixed backends in either direction.
        for len in [0usize, 2] {
            let c_cells = DeviceBuffer::<u32>::zeros(&cubecl, len).unwrap();
            let c_pts = DeviceBuffer::<f32>::zeros(&cubecl, len * 2).unwrap();
            let n_cells = DeviceBuffer::<u32>::zeros(&native, len).unwrap();
            let n_pts = DeviceBuffer::<f32>::zeros(&native, len * 2).unwrap();
            let f_cells = DeviceBuffer::<u32>::zeros(&foreign, len).unwrap();
            let f_pts = DeviceBuffer::<f32>::zeros(&foreign, len * 2).unwrap();

            assert!(matches!(
                CellPoints::<f32, D2>::new(&cubecl, 0, n_cells.share(), c_pts.share()),
                Err(GridError::BackendMismatch)
            ));
            assert!(matches!(
                CellPoints::<f32, D2>::new(&cubecl, 0, c_cells.share(), n_pts.share()),
                Err(GridError::BackendMismatch)
            ));
            assert!(matches!(
                CellPoints::<f32, D2>::new(&native, 0, c_cells.share(), n_pts.share()),
                Err(GridError::BackendMismatch)
            ));
            assert!(matches!(
                CellPoints::<f32, D2>::new(&native, 0, n_cells.share(), c_pts.share()),
                Err(GridError::BackendMismatch)
            ));

            // Foreign CubeCL server buffers fail with ForeignHandle even when empty.
            assert!(matches!(
                CellPoints::<f32, D2>::new(&cubecl, 0, f_cells.share(), c_pts.share()),
                Err(GridError::Server(ServerError::ForeignHandle { .. }))
            ));
            assert!(matches!(
                CellPoints::<f32, D2>::new(&cubecl, 0, c_cells.share(), f_pts.share()),
                Err(GridError::Server(ServerError::ForeignHandle { .. }))
            ));
        }
    }
}
