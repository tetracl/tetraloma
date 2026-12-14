//! `QuadField`, `QuadChunk` and `BlockFields` (Listing B4b; ADR-0012).

use core::marker::PhantomData;

use tetraloma_device::Client;
use tetraloma_device::{DeviceBuffer, Real, VECTOR_PAD, device_properties};
use tetraloma_topology::{GridError, Result};

use crate::{EVector, FieldShape};

// Dependency rule 7: workspace helper shared with tetraloma-function (docs/plans/M14.md, T5).
/// Cells per chunk: the most whole multiples of `align` cells of `per_cell` elements of `F`
/// whose padded allocation fits the device's `max_page_size`.
///
/// Not part of the stable API; exposed for workspace crates that build chunked device buffers.
#[doc(hidden)]
pub fn chunk_cells<F: Real>(client: &Client, per_cell: usize, align: usize) -> Result<usize> {
    assert!(align > 0, "chunk_cells: align must be non-zero");
    let max = device_properties(client).memory.max_page_size;
    // Elements in one allocation, rounded down to whole VECTOR_PAD blocks, so the padding of
    // `DeviceBuffer` never pushes a chunk over the limit.
    let elems = usize::try_from(max / size_of::<F>() as u64).unwrap_or(usize::MAX) / VECTOR_PAD
        * VECTOR_PAD;
    if per_cell == 0 {
        return Ok(usize::MAX / align * align);
    }
    let cells = elems / per_cell / align * align;
    if cells == 0 {
        let bytes = align
            .checked_mul(per_cell)
            .and_then(|e| e.checked_mul(size_of::<F>()))
            .ok_or(GridError::TooLarge)?;
        return Err(GridError::AllocationTooLarge { bytes, max });
    }
    Ok(cells)
}

// Dependency rule 7: workspace helper shared with tetraloma-function (docs/plans/M14.md, T5).
/// Chunks of `num_cells` cells of `per_cell` elements, `per_chunk` cells each, every chunk
/// padded to whole multiples of `align` cells.
///
/// Not part of the stable API; exposed for workspace crates that build chunked device buffers.
#[doc(hidden)]
pub fn alloc_chunks<F: Real>(
    client: &Client,
    num_cells: usize,
    per_cell: usize,
    align: usize,
    per_chunk: usize,
) -> Result<Vec<QuadChunk<F>>> {
    assert!(
        align > 0 && per_chunk > 0,
        "alloc_chunks: align ({align}) and per_chunk ({per_chunk}) must be non-zero"
    );
    let mut chunks = Vec::new();
    let mut first = 0;
    while first < num_cells {
        let n = per_chunk.min(num_cells - first);
        let padded = n
            .checked_next_multiple_of(align)
            .ok_or(GridError::TooLarge)?;
        let len = padded.checked_mul(per_cell).ok_or(GridError::TooLarge)?;
        chunks.push(QuadChunk {
            first_cell: first,
            num_cells: n,
            data: DeviceBuffer::uninit(client, len)?,
        });
        first += n;
    }
    Ok(chunks)
}

// Dependency rule 7: workspace helper shared with tetraloma-function (section 10; ADR-0087).
/// A tile-aligned cell range lying inside one chunk of every intersected chunk slice.
///
/// Borrowed from [`ChunkRanges`]; copying a range copies only its metadata and slice reference
/// (no per-range heap allocation).
///
/// Not part of the stable API; exposed for workspace crates (`tetraloma-function`).
#[doc(hidden)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ChunkRange<'a> {
    /// Global index of the range's first cell.
    pub first_cell: usize,
    /// Number of actual (unpadded) cells in the range.
    pub num_cells: usize,
    /// `num_cells` rounded up to a whole multiple of `tile`.
    pub padded_cells: usize,
    /// Covering chunk indices for the intersected slices (in input order).
    chunks: &'a [usize],
}

impl<'a> ChunkRange<'a> {
    /// Index of the covering chunk in each input slice (in input order).
    pub fn chunks(&self) -> &'a [usize] {
        self.chunks
    }
}

// Dependency rule 7: workspace helper shared with tetraloma-function (section 10; ADR-0087).
/// Owned result of [`chunk_pairs_raw`]: stores all range headers and flat covering chunk indices
/// for arbitrary slice arity without per-range heap allocations.
///
/// Not part of the stable API; exposed for workspace crates (`tetraloma-function`).
#[doc(hidden)]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ChunkRanges {
    spans: Vec<(usize, usize, usize)>,
    chunks: Vec<usize>,
    arity: usize,
}

impl ChunkRanges {
    fn empty(arity: usize) -> Self {
        Self {
            spans: Vec::new(),
            chunks: Vec::new(),
            arity,
        }
    }

    /// Number of intersected cell ranges.
    pub fn len(&self) -> usize {
        self.spans.len()
    }

    /// Whether no ranges were produced (zero target cells).
    pub fn is_empty(&self) -> bool {
        self.spans.is_empty()
    }

    /// Returns range `idx`, or `None` if out of bounds.
    pub fn get(&self, idx: usize) -> Option<ChunkRange<'_>> {
        let &(first_cell, num_cells, padded_cells) = self.spans.get(idx)?;
        let start = idx * self.arity;
        Some(ChunkRange {
            first_cell,
            num_cells,
            padded_cells,
            chunks: &self.chunks[start..start + self.arity],
        })
    }

    /// Iterates over the intersected ranges in cell order.
    pub fn iter(&self) -> ChunkRangesIter<'_> {
        ChunkRangesIter {
            ranges: self,
            pos: 0,
        }
    }
}

/// Zero-allocation iterator over [`ChunkRanges`].
///
/// Not part of the stable API; exposed for workspace crates (`tetraloma-function`).
#[doc(hidden)]
#[derive(Clone, Debug)]
pub struct ChunkRangesIter<'a> {
    ranges: &'a ChunkRanges,
    pos: usize,
}

impl<'a> Iterator for ChunkRangesIter<'a> {
    type Item = ChunkRange<'a>;

    fn next(&mut self) -> Option<Self::Item> {
        let item = self.ranges.get(self.pos)?;
        self.pos += 1;
        Some(item)
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        let rem = self.ranges.spans.len().saturating_sub(self.pos);
        (rem, Some(rem))
    }
}

impl ExactSizeIterator for ChunkRangesIter<'_> {}

impl<'a> IntoIterator for &'a ChunkRanges {
    type Item = ChunkRange<'a>;
    type IntoIter = ChunkRangesIter<'a>;

    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

// Dependency rule 7: workspace helper shared with tetraloma-function (section 10; ADR-0087).
/// Tile-aligned cell ranges that each lie inside one chunk of every slice in `slices`, in cell
/// order.
///
/// Every slice in `slices` must partition a contiguous cell range `0..slice_total` without gaps
/// or overlaps, with every chunk starting on a multiple of `tile` and every non-final chunk
/// having a non-zero multiple of `tile` cells. When `limit` is `None`, every slice must cover the
/// same total cell count and ranges cover `0..total`; only the final range can have
/// `padded_cells > num_cells`, and its padding stays inside the trailing padding of every slice's
/// covering chunk. When `limit` is `Some(max_cells)`, every slice must cover at least `max_cells`
/// cells and ranges cover the owned prefix `0..max_cells`; the final range's `padded_cells` still
/// fits within every covering chunk's allocation, but lanes in `max_cells..first_cell +
/// padded_cells` may overlap live cells beyond the prefix (such as ghost cells) in slices longer
/// than `max_cells`, so any kernel writing to a longer slice must mask writes beyond `max_cells`.
///
/// # Panics
///
/// Panics if `tile == 0`, `slices.is_empty()` with `limit > Some(0)`, or any slice violates the
/// contiguous, tile-aligned partition or coverage contract.
///
/// Not part of the stable API; exposed for workspace crates (`tetraloma-function`).
#[doc(hidden)]
pub fn chunk_pairs_raw<F: Real>(
    slices: &[&[QuadChunk<F>]],
    tile: usize,
    limit: Option<usize>,
) -> ChunkRanges {
    assert!(tile > 0, "chunk_pairs_raw: tile must be non-zero");
    if slices.is_empty() {
        assert_eq!(
            limit.unwrap_or(0),
            0,
            "chunk_pairs_raw: non-zero limit {} with no slices",
            limit.unwrap_or(0)
        );
        return ChunkRanges::empty(0);
    }
    let mut expected_total: Option<usize> = None;
    for (si, s) in slices.iter().enumerate() {
        let mut next = 0usize;
        for (ci, ch) in s.iter().enumerate() {
            assert_eq!(
                ch.first_cell, next,
                "chunk_pairs_raw: slice {si} chunk {ci} starts at {}, expected {next}",
                ch.first_cell
            );
            assert!(
                ch.first_cell.is_multiple_of(tile),
                "chunk_pairs_raw: slice {si} chunk {ci} first_cell {} is not a multiple of tile {tile}",
                ch.first_cell
            );
            let is_last = ci + 1 == s.len();
            assert!(
                is_last || (ch.num_cells > 0 && ch.num_cells.is_multiple_of(tile)),
                "chunk_pairs_raw: slice {si} non-final chunk {ci} has num_cells {} not a positive multiple of tile {tile}",
                ch.num_cells
            );
            next = ch
                .first_cell
                .checked_add(ch.num_cells)
                .expect("chunk_pairs_raw: chunk cell range overflow");
        }
        match limit {
            Some(max_cells) => assert!(
                next >= max_cells,
                "chunk_pairs_raw: slice {si} covers {next} cells, expected at least {max_cells}"
            ),
            None => match expected_total {
                None => expected_total = Some(next),
                Some(total) => assert_eq!(
                    next, total,
                    "chunk_pairs_raw: slice {si} covers {next} cells, expected {total}"
                ),
            },
        }
    }
    let arity = slices.len();
    let target = limit.unwrap_or_else(|| expected_total.unwrap_or(0));
    if target == 0 {
        return ChunkRanges::empty(arity);
    }
    let mut idx = vec![0usize; arity];
    let mut spans = Vec::new();
    let mut chunks = Vec::new();
    let mut cur = 0usize;
    while cur < target {
        for (si, s) in slices.iter().enumerate() {
            while idx[si] < s.len() && s[idx[si]].first_cell + s[idx[si]].num_cells <= cur {
                idx[si] += 1;
            }
        }
        let end = slices
            .iter()
            .enumerate()
            .map(|(si, s)| s[idx[si]].first_cell + s[idx[si]].num_cells)
            .min()
            .unwrap()
            .min(target);
        let num_cells = end - cur;
        let padded_cells = num_cells
            .checked_next_multiple_of(tile)
            .expect("chunk_pairs_raw: padded cell count overflow");
        spans.push((cur, num_cells, padded_cells));
        chunks.extend_from_slice(&idx);
        cur = end;
    }
    ChunkRanges {
        spans,
        chunks,
        arity,
    }
}

/// A tile-aligned cell range that lies in one E-vector chunk and one field chunk (Listing B5).
#[allow(dead_code)] // the factor kernels of T13 use it
pub(crate) struct ChunkPair<'a, F: Real> {
    /// The E-vector chunk.
    pub x: &'a DeviceBuffer<F>,
    /// The range's first cell within the E-vector chunk.
    pub x_first_cell: usize,
    /// The E-vector chunk's row stride in cells (its padded cell count).
    pub x_stride_cells: usize,
    /// The field chunk.
    pub out: &'a DeviceBuffer<F>,
    /// The range's first cell within the field chunk; a multiple of the tile.
    pub out_first_cell: usize,
    /// The global index of the range's first cell.
    pub first_cell: usize,
    /// The range's cells rounded up to whole tiles.
    pub padded_cells: usize,
}

/// The tile-aligned cell ranges that each lie in one E-vector chunk and one field chunk, in
/// cell order. E-vector chunks start on multiples of `VECTOR_PAD` and field chunks on multiples
/// of the tile, which divides `VECTOR_PAD`, so every range starts on a tile boundary.
#[allow(dead_code)] // the factor kernels of T13 use it
pub(crate) fn chunk_pairs<'a, F: Real, S: FieldShape>(
    xe: &'a EVector<F>,
    out: &'a QuadField<F, S>,
) -> Vec<ChunkPair<'a, F>> {
    let tile = out.tile();
    let (xs, os) = (xe.chunks(), out.chunks());
    chunk_pairs_raw(&[xs, os], tile, None)
        .iter()
        .map(|r| {
            let chunks = r.chunks();
            let (x, o) = (&xs[chunks[0]], &os[chunks[1]]);
            ChunkPair {
                x: &x.data,
                x_first_cell: r.first_cell - x.first_cell,
                x_stride_cells: x.num_cells.next_multiple_of(VECTOR_PAD),
                out: &o.data,
                out_first_cell: r.first_cell - o.first_cell,
                first_cell: r.first_cell,
                padded_cells: r.padded_cells,
            }
        })
        .collect()
}

// Design: "Geometry", "Padding and tiles", Listing B4b; ADR-0012.
/// Values at the quadrature points of one cell block, on the device: one value of shape `S`
/// per cell and point, for example det J ([`ScalarShape`](crate::ScalarShape)) or the
/// Jacobian ([`JacShape`](crate::JacShape)).
///
/// The cells are stored in tiles of `tile` consecutive cells (1, 2, 4, 8 or 16, chosen per
/// scalar type by tetraloma's vector policy), so that the lanes of a kernel over consecutive
/// cells read and write contiguous memory. Component k at point q of cell c is stored at
///
/// ```text
/// ((c / tile) * num_points * LEN + q * LEN + k) * tile + c % tile
/// ```
///
/// counted from the first cell of its chunk, where `LEN` is the number of components of `S`.
/// `tile` = 1 is the plain `[cell][point][component]` layout. The field is stored in chunks of
/// whole tiles, so that no chunk exceeds the device's largest allocation, and the cell count is
/// padded to whole tiles. [`to_host_cell_major`](QuadField::to_host_cell_major) undoes the
/// tiling on the host. [Geometric data] shows the methods that return fields, and
/// [Writing kernels] reads them in a kernel.
///
/// # Example
///
/// ```
/// use tetraloma::prelude::*;
/// use tetraloma::ScalarShape;
///
/// // `mesh`: the unit square in 2 × 2 quadrilaterals, on the test device; the tutorial
/// // "Building a mesh" shows how to make one.
/// # let client = tetraloma_testing::test_client();
/// # let mesh = tetraloma_testing::square_box(Cell2::Quadrilateral, 2, 1).build::<f32, D2, D2>(&client)?;
/// let rule = QuadRule::for_grid(&mesh, 1)?;
/// let detj = mesh.detj(&rule)?;
/// let field: &QuadField<f32, ScalarShape> = &detj.blocks[0];
/// assert_eq!((field.num_cells(), field.num_points()), (4, 1));
/// // Squares of side 1/2. The copy to the host is for inspection.
/// assert!(field.to_host_cell_major()?.iter().all(|d| (d - 0.25).abs() < 1e-6));
/// # Ok::<(), GridError>(())
/// ```
///
/// [Geometric data]: https://tetracl.github.io/tetraloma/tutorials/geometric-data.html
/// [Writing kernels]: https://tetracl.github.io/tetraloma/tutorials/kernels.html#blockfields
pub struct QuadField<F: Real, S: FieldShape> {
    chunks: Vec<QuadChunk<F>>,
    num_cells: usize,
    num_points: usize,
    tile: usize,
    _s: PhantomData<S>,
}

// Design: "Padding and tiles", Listing B4b.
/// One chunk of a [`QuadField`] or [`EVector`](crate::EVector): a device buffer that holds
/// whole tiles of consecutive cells.
///
/// A kernel launches once per chunk; [Writing kernels] shows how to walk the chunks.
///
/// # Example
///
/// ```
/// use tetraloma::prelude::*;
/// use tetraloma::ScalarShape;
///
/// // A client from `tetraloma_device::Device::from(cubecl::Device::cpu()?).client()?`.
/// # let client = tetraloma_testing::test_client();
/// let field = QuadField::<f32, ScalarShape>::uninit(&client, 5, 3, 4)?;
/// let chunk = &field.chunks()[0];
/// assert_eq!((chunk.first_cell, chunk.num_cells), (0, 5));
/// // 5 cells padded to two tiles of 4, 3 points each.
/// assert_eq!(chunk.data.len(), 8 * 3);
/// # Ok::<(), GridError>(())
/// ```
///
/// [Writing kernels]: https://tetracl.github.io/tetraloma/tutorials/kernels.html#blockfields
pub struct QuadChunk<F: Real> {
    /// The first cell of the chunk.
    pub first_cell: usize,
    /// The cells of the chunk, padding excluded.
    pub num_cells: usize,
    /// The values.
    pub data: DeviceBuffer<F>,
}

impl<F: Real, S: FieldShape> QuadField<F, S> {
    /// An uninitialised field of `num_cells` cells with `num_points` points each, in tiles of
    /// `tile` cells, chunked by the device's largest allocation.
    ///
    /// Use it for the output of a kernel of your own; [Writing kernels] shows one.
    ///
    /// # Errors
    ///
    /// `AllocationTooLarge` if one tile does not fit one allocation; `TooLarge` if a size
    /// overflows; allocation and device errors.
    ///
    /// # Panics
    ///
    /// If `tile` is not 1, 2, 4, 8 or 16.
    ///
    /// # Example
    ///
    /// ```
    /// use tetraloma::prelude::*;
    /// use tetraloma::VecShape;
    ///
    /// // A client from `tetraloma_device::Device::from(cubecl::Device::cpu()?).client()?`.
    /// # let client = tetraloma_testing::test_client();
    /// // 20 cells, 4 points of 3 components each, in tiles of 16 cells.
    /// let field = QuadField::<f32, VecShape<D3>>::uninit(&client, 20, 4, 16)?;
    /// assert_eq!((field.num_cells(), field.num_points(), field.tile()), (20, 4, 16));
    /// // One chunk, its 20 cells padded to 32.
    /// assert_eq!(field.chunks()[0].data.len(), 32 * 4 * 3);
    /// # Ok::<(), GridError>(())
    /// ```
    ///
    /// [Writing kernels]: https://tetracl.github.io/tetraloma/tutorials/kernels.html#blockfields
    pub fn uninit(
        client: &Client,
        num_cells: usize,
        num_points: usize,
        tile: usize,
    ) -> Result<Self> {
        assert!(
            tile.is_power_of_two() && tile <= VECTOR_PAD,
            "QuadField::uninit: tile {tile} is not 1, 2, 4, 8 or 16"
        );
        let per_cell = num_points.checked_mul(S::LEN).ok_or(GridError::TooLarge)?;
        let per_chunk = chunk_cells::<F>(client, per_cell, tile)?;
        Ok(QuadField {
            chunks: alloc_chunks(client, num_cells, per_cell, tile, per_chunk)?,
            num_cells,
            num_points,
            tile,
            _s: PhantomData,
        })
    }

    /// The number of cells per tile: 1, 2, 4, 8 or 16.
    ///
    /// See [Writing kernels] for the layout.
    ///
    /// # Example
    ///
    /// ```
    /// use tetraloma::prelude::*;
    /// use tetraloma::ScalarShape;
    ///
    /// // A client from `tetraloma_device::Device::from(cubecl::Device::cpu()?).client()?`.
    /// # let client = tetraloma_testing::test_client();
    /// let field = QuadField::<f32, ScalarShape>::uninit(&client, 10, 6, 8)?;
    /// assert_eq!(field.tile(), 8);
    /// # Ok::<(), GridError>(())
    /// ```
    ///
    /// [Writing kernels]: https://tetracl.github.io/tetraloma/tutorials/kernels.html#blockfields
    pub fn tile(&self) -> usize {
        self.tile
    }

    /// The number of cells, padding excluded.
    ///
    /// A field of a mesh's cell block has one cell per local cell; see [Geometric data].
    ///
    /// # Example
    ///
    /// ```
    /// use tetraloma::prelude::*;
    /// use tetraloma::ScalarShape;
    ///
    /// // A client from `tetraloma_device::Device::from(cubecl::Device::cpu()?).client()?`.
    /// # let client = tetraloma_testing::test_client();
    /// let field = QuadField::<f32, ScalarShape>::uninit(&client, 10, 6, 8)?;
    /// assert_eq!(field.num_cells(), 10);
    /// # Ok::<(), GridError>(())
    /// ```
    ///
    /// [Geometric data]: https://tetracl.github.io/tetraloma/tutorials/geometric-data.html
    pub fn num_cells(&self) -> usize {
        self.num_cells
    }

    /// The number of points per cell.
    ///
    /// A field computed with a rule has the point count of the rule's point set; see
    /// [Geometric data].
    ///
    /// # Example
    ///
    /// ```
    /// use tetraloma::prelude::*;
    /// use tetraloma::ScalarShape;
    ///
    /// // A client from `tetraloma_device::Device::from(cubecl::Device::cpu()?).client()?`.
    /// # let client = tetraloma_testing::test_client();
    /// let field = QuadField::<f32, ScalarShape>::uninit(&client, 10, 6, 8)?;
    /// assert_eq!(field.num_points(), 6);
    /// # Ok::<(), GridError>(())
    /// ```
    ///
    /// [Geometric data]: https://tetracl.github.io/tetraloma/tutorials/geometric-data.html
    pub fn num_points(&self) -> usize {
        self.num_points
    }

    /// The chunks, in cell order.
    ///
    /// A field has one chunk unless it exceeds the device's largest allocation; see
    /// [Writing kernels].
    ///
    /// # Example
    ///
    /// ```
    /// use tetraloma::prelude::*;
    /// use tetraloma::ScalarShape;
    ///
    /// // A client from `tetraloma_device::Device::from(cubecl::Device::cpu()?).client()?`.
    /// # let client = tetraloma_testing::test_client();
    /// let field = QuadField::<f32, ScalarShape>::uninit(&client, 10, 6, 8)?;
    /// // The chunks cover the cells in order.
    /// let cells: usize = field.chunks().iter().map(|c| c.num_cells).sum();
    /// assert_eq!(cells, 10);
    /// # Ok::<(), GridError>(())
    /// ```
    ///
    /// [Writing kernels]: https://tetracl.github.io/tetraloma/tutorials/kernels.html#blockfields
    pub fn chunks(&self) -> &[QuadChunk<F>] {
        &self.chunks
    }

    /// A copy on the host in plain `[cell][point]` order, whatever the tile width, padding
    /// excluded: one `S::Host<F>` per cell and point, for example `[[F; GD]; TD]` for a
    /// Jacobian (column-major).
    ///
    /// It waits for the device and copies the whole field, so use it for inspection, tests
    /// and output, not inside a loop over the mesh ([Reading data back to the host]).
    ///
    /// # Errors
    ///
    /// Device errors of the copy.
    ///
    /// # Example
    ///
    /// ```
    /// use tetraloma::prelude::*;
    ///
    /// // `mesh`: the unit square in 2 × 2 quadrilaterals, on the test device; the tutorial
    /// // "Building a mesh" shows how to make one.
    /// # let client = tetraloma_testing::test_client();
    /// # let mesh = tetraloma_testing::square_box(Cell2::Quadrilateral, 2, 1).build::<f32, D2, D2>(&client)?;
    /// let rule = QuadRule::for_grid(&mesh, 2)?;
    /// let jac = mesh.jacobians(&rule)?;
    /// let values = jac.blocks[0].to_host_cell_major()?;
    /// // 4 cells × 4 points; J = I / 2, column-major.
    /// assert_eq!(values.len(), 16);
    /// for j in values {
    ///     assert!((j[0][0] - 0.5).abs() < 1e-6 && j[0][1].abs() < 1e-6);
    ///     assert!(j[1][0].abs() < 1e-6 && (j[1][1] - 0.5).abs() < 1e-6);
    /// }
    /// # Ok::<(), GridError>(())
    /// ```
    ///
    /// [Reading data back to the host]: https://tetracl.github.io/tetraloma/tutorials/iterate.html#reading-data-back-to-the-host
    pub fn to_host_cell_major(&self) -> Result<Vec<S::Host<F>>> {
        let len = S::LEN;
        assert_eq!(
            (size_of::<S::Host<F>>(), align_of::<S::Host<F>>()),
            (len * size_of::<F>(), align_of::<F>()),
            "FieldShape::Host<T> must be LEN values of T"
        );
        let (q_len, tile) = (self.num_points, self.tile);
        let mut out = Vec::with_capacity(self.num_cells * q_len);
        for chunk in &self.chunks {
            let data = chunk.data.to_host()?;
            for c in 0..chunk.num_cells {
                for q in 0..q_len {
                    let mut value = S::Host::<F>::default();
                    // SAFETY: Host<F> is LEN values of F in an array (FieldShape's contract;
                    // size and alignment checked above), so it is LEN initialised, aligned
                    // values of F, any of which may be overwritten.
                    let parts = unsafe {
                        core::slice::from_raw_parts_mut((&raw mut value).cast::<F>(), len)
                    };
                    for (k, part) in parts.iter_mut().enumerate() {
                        *part = data[((c / tile) * q_len * len + q * len + k) * tile + c % tile];
                    }
                    out.push(value);
                }
            }
        }
        Ok(out)
    }
}

// Design: "Geometry", "Geometric factors", Listing B4b.
/// One [`QuadField`] per cell block, indexed like
/// [`cell_blocks()`](crate::DeviceGrid::cell_blocks).
///
/// The geometric methods of `Mesh` (`physical_points`, `jacobians`, `detj`, …) return one;
/// [Geometric data] calls each of them, and [Writing kernels] passes one to a kernel.
///
/// # Example
///
/// ```
/// use tetraloma::prelude::*;
///
/// // `mesh`: the unit cube in pyramids and tetrahedra, one block per cell type, on the test
/// // device; the tutorial "Building a mesh" shows how to make one.
/// # let client = tetraloma_testing::test_client();
/// # let mesh = tetraloma_testing::mixed_box(1, 1).build::<f32, D3, D3>(&client)?;
/// let rule = QuadRule::for_grid(&mesh, 1)?;
/// let detj = mesh.detj(&rule)?;
/// assert_eq!(detj.blocks.len(), mesh.cell_blocks().len());
/// for (field, block) in detj.blocks.iter().zip(mesh.cell_blocks()) {
///     assert_eq!(field.num_cells(), block.index_map.num_local());
/// }
/// # Ok::<(), GridError>(())
/// ```
///
/// [Geometric data]: https://tetracl.github.io/tetraloma/tutorials/geometric-data.html
/// [Writing kernels]: https://tetracl.github.io/tetraloma/tutorials/kernels.html#blockfields
pub struct BlockFields<F: Real, S: FieldShape> {
    /// The fields, one per cell block.
    pub blocks: Vec<QuadField<F, S>>,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ScalarShape;
    use tetraloma_device::testing::with_properties;

    /// The pairs cover every cell once, start on tile boundaries and stay inside both chunks.
    #[test]
    fn chunk_pairs_tile_both_chunkings() {
        let client = tetraloma_testing::test_client();
        let num_cells = 203;
        let nodes = DeviceBuffer::from_host(&client, &[0.0f32; 2]).unwrap();
        let dofmap = DeviceBuffer::from_host(&client, &vec![0u32; num_cells]).unwrap();
        for (x_limit, f_limit) in [
            (None, None),
            (Some(64 * 4), Some(36 * 4)),
            (Some(32 * 4), Some(100 * 4)),
        ] {
            for tile in [1, 2, 4, 8, 16] {
                let mut props = client.properties().clone();
                if let Some(l) = x_limit {
                    props.memory.max_page_size = l;
                }
                let xe = with_properties(props, || {
                    crate::evector::build(
                        &nodes,
                        &dofmap,
                        num_cells,
                        1,
                        1,
                        nodes.share(),
                        crate::strategy::Strategy::Direct,
                    )
                })
                .unwrap();
                let mut props = client.properties().clone();
                if let Some(l) = f_limit {
                    props.memory.max_page_size = l;
                }
                let out = with_properties(props, || {
                    QuadField::<f32, ScalarShape>::uninit(&client, num_cells, 1, tile)
                })
                .unwrap();
                let pairs = chunk_pairs(&xe, &out);
                let mut next = 0;
                for p in &pairs {
                    assert_eq!(p.first_cell, next, "contiguous");
                    assert_eq!(p.out_first_cell % tile, 0);
                    assert_eq!(p.first_cell % tile, 0);
                    assert_eq!(p.x_stride_cells % VECTOR_PAD, 0);
                    assert!(p.x_first_cell + p.padded_cells <= p.x_stride_cells);
                    assert!(p.out_first_cell + p.padded_cells <= p.out.len());
                    next = (p.first_cell + p.padded_cells).min(num_cells);
                }
                assert_eq!(next, num_cells, "tile {tile}: cells covered");
            }
        }
    }

    fn check_chunk_helpers<F: Real>(client: &Client) {
        let per_cell = 6usize;
        let align = VECTOR_PAD;
        let two_blocks = 2 * align * per_cell * size_of::<F>();

        let mut props = client.properties().clone();
        props.memory.max_page_size = two_blocks as u64;
        let (per_chunk, chunks) = with_properties(props.clone(), || {
            let pc = chunk_cells::<F>(client, per_cell, align).unwrap();
            let ch = alloc_chunks::<F>(client, 100, per_cell, align, pc).unwrap();
            (pc, ch)
        });
        assert_eq!(per_chunk, 2 * align);
        assert_eq!(chunks.len(), 4);
        let mut next = 0;
        for ch in &chunks {
            assert_eq!(ch.first_cell, next);
            let padded = ch.num_cells.next_multiple_of(align);
            assert_eq!(ch.data.len(), padded * per_cell);
            assert!(
                (ch.data.padded_len() * size_of::<F>()) as u64 <= props.memory.max_page_size,
                "chunk allocation exceeds max_page_size"
            );
            next += ch.num_cells;
        }
        assert_eq!(next, 100);

        // Empty input produces no chunks.
        let empty = alloc_chunks::<F>(client, 0, per_cell, align, per_chunk).unwrap();
        assert!(empty.is_empty());

        // Zero elements per cell returns the largest multiple of `align`.
        assert_eq!(
            chunk_cells::<F>(client, 0, align).unwrap(),
            usize::MAX / align * align
        );

        // A page limit below one aligned block fails with AllocationTooLarge.
        let mut tiny = client.properties().clone();
        tiny.memory.max_page_size = (align * per_cell * size_of::<F>() - 1) as u64;
        let err = with_properties(tiny, || chunk_cells::<F>(client, per_cell, align)).unwrap_err();
        assert!(matches!(err, GridError::AllocationTooLarge { .. }));
    }

    #[test]
    fn chunk_cells_and_alloc_chunks_respect_page_limit() {
        let client = tetraloma_testing::test_client();
        check_chunk_helpers::<f32>(&client);
        if tetraloma_testing::supports::<f64>(&client) {
            check_chunk_helpers::<f64>(&client);
        }
    }

    #[test]
    fn chunk_pairs_raw_tiles_arbitrary_chunk_slices() {
        let client = tetraloma_testing::test_client();
        let num_cells = 133;
        let tile = 4;
        let a = alloc_chunks::<f32>(&client, num_cells, 1, VECTOR_PAD, 48).unwrap();
        let b = alloc_chunks::<f32>(&client, num_cells, 1, tile, 28).unwrap();
        let c = alloc_chunks::<f32>(&client, num_cells, 1, tile, 36).unwrap();

        fn assert_copy<T: Copy>(_: T) {}

        let ranges = chunk_pairs_raw(&[a.as_slice(), b.as_slice(), c.as_slice()], tile, None);
        let mut next = 0;
        for r in &ranges {
            assert_copy(r);
            assert_eq!(r.first_cell, next);
            assert_eq!(r.first_cell % tile, 0);
            assert_eq!(r.padded_cells, r.num_cells.next_multiple_of(tile));
            assert_eq!(r.chunks().len(), 3);
            for (slice, &ci) in [a.as_slice(), b.as_slice(), c.as_slice()]
                .iter()
                .zip(r.chunks())
            {
                let ch = &slice[ci];
                assert!(r.first_cell >= ch.first_cell);
                assert!(r.first_cell + r.num_cells <= ch.first_cell + ch.num_cells);
            }
            next += r.num_cells;
        }
        assert_eq!(next, num_cells);
        for (i, r) in ranges.iter().enumerate() {
            if i + 1 < ranges.len() {
                assert_eq!(r.padded_cells, r.num_cells);
            }
        }
        assert!(chunk_pairs_raw::<f32>(&[], tile, None).is_empty());
        assert!(chunk_pairs_raw::<f32>(&[], tile, Some(0)).is_empty());
        assert!(chunk_pairs_raw::<f32>(&[&[], &[]], tile, None).is_empty());
        assert!(chunk_pairs_raw::<f32>(&[a.as_slice(), b.as_slice()], tile, Some(0)).is_empty());

        // Arbitrary arity (> 6 slices) works without per-range heap allocations.
        let d = alloc_chunks::<f32>(&client, num_cells, 1, tile, 20).unwrap();
        let e = alloc_chunks::<f32>(&client, num_cells, 1, tile, 44).unwrap();
        let f = alloc_chunks::<f32>(&client, num_cells, 1, tile, 52).unwrap();
        let g = alloc_chunks::<f32>(&client, num_cells, 1, tile, 60).unwrap();
        let seven = [
            a.as_slice(),
            b.as_slice(),
            c.as_slice(),
            d.as_slice(),
            e.as_slice(),
            f.as_slice(),
            g.as_slice(),
        ];
        let seven_ranges = chunk_pairs_raw(&seven, tile, None);
        let mut seven_next = 0;
        for r in &seven_ranges {
            assert_eq!(r.first_cell, seven_next);
            assert_eq!(r.first_cell % tile, 0);
            assert_eq!(r.chunks().len(), 7);
            for (slice, &ci) in seven.iter().zip(r.chunks()) {
                let ch = &slice[ci];
                assert!(r.first_cell >= ch.first_cell);
                assert!(r.first_cell + r.num_cells <= ch.first_cell + ch.num_cells);
            }
            seven_next += r.num_cells;
        }
        assert_eq!(seven_next, num_cells);

        // Owned-cell prefix mode (`Some(num_owned)`) pairs an owned slice (`0..num_owned`) with
        // longer local slices (`0..num_local > num_owned`), both non-tile-aligned and tile-aligned.
        for owned_cells in [53usize, 64] {
            let owned = alloc_chunks::<f32>(&client, owned_cells, 1, VECTOR_PAD, 32).unwrap();
            let pref = chunk_pairs_raw(
                &[owned.as_slice(), b.as_slice(), c.as_slice()],
                tile,
                Some(owned_cells),
            );
            let mut covered = 0usize;
            for (i, r) in pref.iter().enumerate() {
                assert_eq!(r.first_cell, covered);
                assert_eq!(r.first_cell % tile, 0);
                assert_eq!(r.padded_cells, r.num_cells.next_multiple_of(tile));
                if i + 1 < pref.len() {
                    assert_eq!(r.padded_cells, r.num_cells);
                }
                assert_eq!(r.chunks().len(), 3);
                for (slice, &ci) in [owned.as_slice(), b.as_slice(), c.as_slice()]
                    .iter()
                    .zip(r.chunks())
                {
                    let ch = &slice[ci];
                    assert!(r.first_cell >= ch.first_cell);
                    assert!(r.first_cell + r.num_cells <= ch.first_cell + ch.num_cells);
                }
                covered += r.num_cells;
            }
            assert_eq!(covered, owned_cells);
        }

        // Prefix truncation when every input slice extends strictly past `limit` (`b` and `c`
        // both cover 133 cells; `b` splits at 28, 56, ... and `c` at 36, 72, ..., so `Some(53)`
        // must truncate at 53 with final range `(36, 17, 20)` rather than extending to 56).
        let trunc = chunk_pairs_raw(&[b.as_slice(), c.as_slice()], tile, Some(53));
        let mut trunc_covered = 0usize;
        for (i, r) in trunc.iter().enumerate() {
            assert_eq!(r.first_cell, trunc_covered);
            assert_eq!(r.first_cell % tile, 0);
            assert_eq!(r.padded_cells, r.num_cells.next_multiple_of(tile));
            if i + 1 < trunc.len() {
                assert_eq!(r.padded_cells, r.num_cells);
            }
            trunc_covered += r.num_cells;
        }
        assert_eq!(trunc_covered, 53);
        let last = trunc.get(trunc.len() - 1).unwrap();
        assert_eq!(
            (last.first_cell, last.num_cells, last.padded_cells),
            (36, 17, 20)
        );
        assert_eq!(last.chunks(), &[1, 1]);

        // Contract violations (mismatched totals, short prefix slice, non-zero limit with empty
        // slices, gaps, misaligned boundaries) panic in all builds.
        assert!(
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                chunk_pairs_raw(&[a.as_slice(), &[]], tile, None)
            }))
            .is_err()
        );
        assert!(
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                chunk_pairs_raw(&[a.as_slice(), b.as_slice()], tile, Some(num_cells + 1))
            }))
            .is_err()
        );
        assert!(
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                chunk_pairs_raw::<f32>(&[], tile, Some(4))
            }))
            .is_err()
        );
        let gapped = [
            QuadChunk {
                first_cell: 0,
                num_cells: 8,
                data: DeviceBuffer::<f32>::uninit(&client, 8).unwrap(),
            },
            QuadChunk {
                first_cell: 12,
                num_cells: num_cells - 12,
                data: DeviceBuffer::<f32>::uninit(&client, (num_cells - 12).next_multiple_of(tile))
                    .unwrap(),
            },
        ];
        assert!(
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                chunk_pairs_raw(&[gapped.as_slice(), b.as_slice()], tile, None)
            }))
            .is_err()
        );
        let misaligned = [
            QuadChunk {
                first_cell: 0,
                num_cells: 6,
                data: DeviceBuffer::<f32>::uninit(&client, 8).unwrap(),
            },
            QuadChunk {
                first_cell: 6,
                num_cells: num_cells - 6,
                data: DeviceBuffer::<f32>::uninit(&client, (num_cells - 6).next_multiple_of(tile))
                    .unwrap(),
            },
        ];
        assert!(
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                chunk_pairs_raw(&[misaligned.as_slice(), b.as_slice()], tile, None)
            }))
            .is_err()
        );
    }
}
