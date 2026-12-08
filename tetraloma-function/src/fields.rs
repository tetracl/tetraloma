// Design: section 26, section 29, Listing F2; ADR-0087.
//! Evaluation operators (`Op`) and tiled point fields (`FunctionFields`).

use cubecl::prelude::Client;
use tetraloma_device::{Real, VectorPolicy};
use tetraloma_element::MapType;
use tetraloma_geometry::{DeviceGrid, QuadChunk, QuadRule, alloc_chunks, chunk_cells};
use tetraloma_topology::{GridError, Result};

// Design: section 29, Listing F2.
/// Differential or evaluation operator applied to a grid function.
///
/// Each operator is paired with the [`MapType`](tetraloma_element::MapType) of the function space:
/// `Value` applies to every map type, `Grad` to `MapType::Identity`, `Curl` to
/// `MapType::CovariantPiola` (returning a scalar in 2D and on 3D surfaces, and a 3-vector in 3D),
/// and `Div` to `MapType::ContravariantPiola`. Passing any other combination to evaluation or
/// basis integration returns [`GridError::SpaceMismatch`]. See [Operators and fields].
///
/// # Example
///
/// ```
/// use tetraloma::prelude::*;
///
/// fn needs_derivatives(op: Op) -> bool {
///     !matches!(op, Op::Value)
/// }
/// assert!(!needs_derivatives(Op::Value));
/// assert!(needs_derivatives(Op::Grad));
/// assert!(needs_derivatives(Op::Curl));
/// assert!(needs_derivatives(Op::Div));
/// ```
///
/// [Operators and fields]: https://tetracl.github.io/tetraloma/fem/evaluation.html#operators-and-fields
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Op {
    /// Function value.
    Value,
    /// Physical gradient (identity-mapped spaces).
    Grad,
    /// Physical curl in 3D or scalar rot in 2D and on 3D surfaces (covariant Piola spaces).
    Curl,
    /// Physical divergence (contravariant Piola spaces).
    Div,
}

/// Number of physical operator components per block component for `(map_type, op)` on `(td, gd)`.
///
/// # Errors
///
/// Returns [`GridError::SpaceMismatch`] if `(td, gd)` is invalid or `op` does not apply to
/// `map_type` in dimension `(td, gd)`.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn op_value_size(map_type: MapType, op: Op, td: usize, gd: usize) -> Result<usize> {
    if td == 0 || td > gd || gd > 3 {
        return Err(GridError::SpaceMismatch("unsupported (TD, GD) dimensions"));
    }
    match (map_type, op) {
        (MapType::Identity | MapType::L2Piola, Op::Value)
        | (MapType::ContravariantPiola, Op::Div) => Ok(1),
        (MapType::Identity, Op::Grad)
        | (MapType::CovariantPiola | MapType::ContravariantPiola, Op::Value) => Ok(gd),
        (MapType::CovariantPiola, Op::Curl) if td == 2 => Ok(1),
        (MapType::CovariantPiola, Op::Curl) if td == 3 => Ok(3),
        _ => Err(GridError::SpaceMismatch(
            "operator is not supported for this map type and dimension",
        )),
    }
}

/// Validates that `op` applies to `map_type` in topological dimension `td` and geometric
/// dimension `gd`.
///
/// # Errors
///
/// Returns [`GridError::SpaceMismatch`] when `(map_type, op, td, gd)` is unsupported.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn validate_op(map_type: MapType, op: Op, td: usize, gd: usize) -> Result<()> {
    op_value_size(map_type, op, td, gd).map(|_| ())
}

struct FieldBlock<F: Real> {
    chunks: Vec<QuadChunk<F>>,
    num_cells: usize,
    num_points: usize,
}

// Design: section 29, Listing F2; ADR-0087.
/// Values of a grid function or operator at points of every cell block, stored on the device in
/// tiled chunks with a runtime component count.
///
/// Each block uses the same cell-tiled layout as [`QuadField`](tetraloma_geometry::QuadField):
/// component `k` (`0 <= k < components()`) at point `q` of local chunk cell `c` sits at
///
/// ```text
/// ((c / tile) * num_points * components + q * components + k) * tile + c % tile
/// ```
///
/// where `tile = field.tile()` is chosen from the device's vector policy (1, 2, 4, 8 or 16) and
/// chunks split large blocks to stay within the device's largest allocation. Flat components per
/// `(cell, point)` follow `[block_comp][op_comp][part]` order with the real/imaginary `part`
/// innermost (`components() = block_size * op_val_size * PARTS`). Use
/// [`to_host_cell_major`](Self::to_host_cell_major) to unpack a block to plain
/// `[cell][point][component]` order on the host. See [Operators and fields].
///
/// # Example
///
/// ```
/// use tetraloma::prelude::*;
///
/// // `mesh`: a 2×2 triangular unit square on the test device; see "Building a mesh".
/// # let client = tetraloma_testing::test_client();
/// # let mesh = tetraloma_testing::square_box(Cell2::Triangle, 2, 1).build::<f32, D2, D2>(&client)?;
/// let rule = QuadRule::for_grid(&mesh, 2)?;
/// let fields = FunctionFields::uninit(&mesh, &rule, 2)?;
/// assert_eq!(fields.num_blocks(), 1);
/// assert_eq!(fields.num_cells(0), 8);
/// assert_eq!(fields.num_points(0), rule.get(Cell2::Triangle)?.len());
/// assert_eq!(fields.components(), 2);
/// # Ok::<(), GridError>(())
/// ```
///
/// [Operators and fields]: https://tetracl.github.io/tetraloma/fem/evaluation.html#operators-and-fields
pub struct FunctionFields<F: Real> {
    blocks: Vec<FieldBlock<F>>,
    components: usize,
    tile: usize,
}

impl<F: Real> FunctionFields<F> {
    /// Allocates uninitialised tiled chunks for blocks with `(num_cells, num_points)` shapes.
    pub(crate) fn uninit_with_shapes(
        client: &Client,
        shapes: &[(usize, usize)],
        components: usize,
    ) -> Result<Self> {
        let tile = VectorPolicy::for_client(client).quad_tile(size_of::<F>());
        let mut blocks = Vec::with_capacity(shapes.len());
        for &(num_cells, num_points) in shapes {
            let per_cell = num_points
                .checked_mul(components)
                .ok_or(GridError::TooLarge)?;
            let per_chunk = chunk_cells::<F>(client, per_cell, tile)?;
            let chunks = alloc_chunks::<F>(client, num_cells, per_cell, tile, per_chunk)?;
            blocks.push(FieldBlock {
                chunks,
                num_cells,
                num_points,
            });
        }
        Ok(Self {
            blocks,
            components,
            tile,
        })
    }

    // Design: section 29, Listing F2; ADR-0087.
    /// Allocates uninitialised tiled chunks for every cell block of `grid` at the points of
    /// `rule`, with `components` flat real scalars per `(cell, point)`.
    ///
    /// Use this constructor to allocate input fields for basis integration or custom device
    /// kernels. Each block holds `cell_block.index_map.num_local()` cells (owned and ghost) and
    /// `rule.get(cell_block.cell)?.len()` points per cell, tiled by the device's quadrature tile
    /// width. See [Operators and fields].
    ///
    /// # Errors
    ///
    /// Returns [`GridError::CellNotInRule`] if `rule` does not cover a cell block of `grid`,
    /// [`GridError::TooLarge`] if a block size overflows `usize`, [`GridError::AllocationTooLarge`]
    /// if a single tile exceeds the device's largest allocation, or a device allocation error.
    ///
    /// # Example
    ///
    /// ```
    /// use tetraloma::prelude::*;
    ///
    /// // `mesh`: a 1×1×1 mixed pyramid/tetrahedron cube on the test device; see "Building a mesh".
    /// # let client = tetraloma_testing::test_client();
    /// # let mesh = tetraloma_testing::mixed_box(1, 1).build::<f32, D3, D3>(&client)?;
    /// let rule = QuadRule::for_grid(&mesh, 2)?;
    /// let fields = FunctionFields::uninit(&mesh, &rule, 3)?;
    /// assert_eq!(fields.num_blocks(), mesh.cell_blocks().len());
    /// assert_eq!(fields.components(), 3);
    /// # Ok::<(), GridError>(())
    /// ```
    ///
    /// [Operators and fields]: https://tetracl.github.io/tetraloma/fem/evaluation.html#operators-and-fields
    pub fn uninit<G: DeviceGrid<F = F>>(
        grid: &G,
        rule: &QuadRule<F, G::TD>,
        components: usize,
    ) -> Result<Self> {
        let mut shapes = Vec::with_capacity(grid.cell_blocks().len());
        for cb in grid.cell_blocks() {
            let ps = rule.get(cb.cell)?;
            shapes.push((cb.index_map.num_local(), ps.len()));
        }
        Self::uninit_with_shapes(grid.client(), &shapes, components)
    }

    // Design: section 29, Listing F2.
    /// Number of flat real scalars stored per `(cell, point)` in `[block_comp][op_comp][part]`
    /// order.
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
    /// let rule = QuadRule::for_grid(&mesh, 1)?;
    /// let fields = FunctionFields::uninit(&mesh, &rule, 4)?;
    /// assert_eq!(fields.components(), 4);
    /// # Ok::<(), GridError>(())
    /// ```
    ///
    /// [Operators and fields]: https://tetracl.github.io/tetraloma/fem/evaluation.html#operators-and-fields
    pub fn components(&self) -> usize {
        self.components
    }

    // Design: section 29, Listing F2; ADR-0087.
    /// Number of cell blocks in this field (matching the mesh's `cell_blocks().len()`).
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
    /// let rule = QuadRule::for_grid(&mesh, 1)?;
    /// let fields = FunctionFields::uninit(&mesh, &rule, 1)?;
    /// assert_eq!(fields.num_blocks(), 1);
    /// # Ok::<(), GridError>(())
    /// ```
    ///
    /// [Operators and fields]: https://tetracl.github.io/tetraloma/fem/evaluation.html#operators-and-fields
    pub fn num_blocks(&self) -> usize {
        self.blocks.len()
    }

    // Design: section 29, Listing F2; ADR-0087.
    /// Number of cells (padding excluded) in block `b`.
    ///
    /// See [Operators and fields].
    ///
    /// # Panics
    ///
    /// Panics if `b >= self.num_blocks()`.
    ///
    /// # Example
    ///
    /// ```
    /// use tetraloma::prelude::*;
    ///
    /// // `mesh`: a 2×2 triangular unit square on the test device; see "Building a mesh".
    /// # let client = tetraloma_testing::test_client();
    /// # let mesh = tetraloma_testing::square_box(Cell2::Triangle, 2, 1).build::<f32, D2, D2>(&client)?;
    /// let rule = QuadRule::for_grid(&mesh, 1)?;
    /// let fields = FunctionFields::uninit(&mesh, &rule, 1)?;
    /// assert_eq!(fields.num_cells(0), 8);
    /// # Ok::<(), GridError>(())
    /// ```
    ///
    /// [Operators and fields]: https://tetracl.github.io/tetraloma/fem/evaluation.html#operators-and-fields
    pub fn num_cells(&self, b: usize) -> usize {
        self.blocks[b].num_cells
    }

    // Design: section 29, Listing F2.
    /// Number of evaluation points per cell in block `b`.
    ///
    /// See [Operators and fields].
    ///
    /// # Panics
    ///
    /// Panics if `b >= self.num_blocks()`.
    ///
    /// # Example
    ///
    /// ```
    /// use tetraloma::prelude::*;
    ///
    /// // `mesh`: a 2×2 triangular unit square on the test device; see "Building a mesh".
    /// # let client = tetraloma_testing::test_client();
    /// # let mesh = tetraloma_testing::square_box(Cell2::Triangle, 2, 1).build::<f32, D2, D2>(&client)?;
    /// let rule = QuadRule::for_grid(&mesh, 2)?;
    /// let fields = FunctionFields::uninit(&mesh, &rule, 1)?;
    /// assert_eq!(fields.num_points(0), rule.get(Cell2::Triangle)?.len());
    /// # Ok::<(), GridError>(())
    /// ```
    ///
    /// [Operators and fields]: https://tetracl.github.io/tetraloma/fem/evaluation.html#operators-and-fields
    pub fn num_points(&self, b: usize) -> usize {
        self.blocks[b].num_points
    }

    // Design: section 29, Listing F2; ADR-0087.
    /// Cell tile width (1, 2, 4, 8 or 16) shared by every block of this field.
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
    /// let rule = QuadRule::for_grid(&mesh, 1)?;
    /// let fields = FunctionFields::uninit(&mesh, &rule, 1)?;
    /// assert!(fields.tile().is_power_of_two() && fields.tile() <= 16);
    /// # Ok::<(), GridError>(())
    /// ```
    ///
    /// [Operators and fields]: https://tetracl.github.io/tetraloma/fem/evaluation.html#operators-and-fields
    pub fn tile(&self) -> usize {
        self.tile
    }

    // Design: section 29, Listing F2.
    /// Device chunks of block `b`, in cell order.
    ///
    /// See [Operators and fields].
    ///
    /// # Panics
    ///
    /// Panics if `b >= self.num_blocks()`.
    ///
    /// # Example
    ///
    /// ```
    /// use tetraloma::prelude::*;
    ///
    /// // `mesh`: a 2×2 triangular unit square on the test device; see "Building a mesh".
    /// # let client = tetraloma_testing::test_client();
    /// # let mesh = tetraloma_testing::square_box(Cell2::Triangle, 2, 1).build::<f32, D2, D2>(&client)?;
    /// let rule = QuadRule::for_grid(&mesh, 1)?;
    /// let fields = FunctionFields::uninit(&mesh, &rule, 2)?;
    /// let total_cells: usize = fields.block(0).iter().map(|ch| ch.num_cells).sum();
    /// assert_eq!(total_cells, 8);
    /// # Ok::<(), GridError>(())
    /// ```
    ///
    /// [Operators and fields]: https://tetracl.github.io/tetraloma/fem/evaluation.html#operators-and-fields
    pub fn block(&self, b: usize) -> &[QuadChunk<F>] {
        &self.blocks[b].chunks
    }

    // Design: section 29, Listing F2; ADR-0087.
    /// Mutable device chunks of block `b`, in cell order, for populating fields on the device.
    ///
    /// See [Operators and fields].
    ///
    /// # Panics
    ///
    /// Panics if `b >= self.num_blocks()`.
    ///
    /// # Example
    ///
    /// ```
    /// use tetraloma::prelude::*;
    ///
    /// // `mesh`: a 2×2 triangular unit square on the test device; see "Building a mesh".
    /// # let client = tetraloma_testing::test_client();
    /// # let mesh = tetraloma_testing::square_box(Cell2::Triangle, 2, 1).build::<f32, D2, D2>(&client)?;
    /// let rule = QuadRule::for_grid(&mesh, 1)?;
    /// let mut fields = FunctionFields::uninit(&mesh, &rule, 1)?;
    /// for chunk in fields.block_mut(0) {
    ///     chunk.data.write_host(&vec![1.0f32; chunk.data.len()])?;
    /// }
    /// assert_eq!(fields.to_host_cell_major(0)?, vec![1.0f32; 8]);
    /// # Ok::<(), GridError>(())
    /// ```
    ///
    /// [Operators and fields]: https://tetracl.github.io/tetraloma/fem/evaluation.html#operators-and-fields
    pub fn block_mut(&mut self, b: usize) -> &mut [QuadChunk<F>] {
        &mut self.blocks[b].chunks
    }

    // Design: section 29, Listing F2.
    /// Copies block `b` to the host and unpacks its tiles into plain `[cell][point][component]`
    /// order, padding excluded.
    ///
    /// This waits for the device and downloads the entire block, so use it for inspection, tests
    /// and output rather than inside hot loops. See [Operators and fields] and
    /// [Reading data back to the host].
    ///
    /// # Errors
    ///
    /// Returns [`GridError::TooLarge`] if the flat host length overflows `usize`,
    /// [`GridError::LengthMismatch`] if any chunk's metadata or buffer length was invalidated via
    /// [`block_mut`](Self::block_mut), or a device copy error.
    ///
    /// # Panics
    ///
    /// Panics if `b >= self.num_blocks()`.
    ///
    /// # Example
    ///
    /// ```
    /// use tetraloma::prelude::*;
    ///
    /// // `mesh`: a 2×2 triangular unit square on the test device; see "Building a mesh".
    /// # let client = tetraloma_testing::test_client();
    /// # let mesh = tetraloma_testing::square_box(Cell2::Triangle, 2, 1).build::<f32, D2, D2>(&client)?;
    /// let rule = QuadRule::for_grid(&mesh, 1)?;
    /// let mut fields = FunctionFields::uninit(&mesh, &rule, 2)?;
    /// for chunk in fields.block_mut(0) {
    ///     chunk.data.write_host(&vec![2.5f32; chunk.data.len()])?;
    /// }
    /// assert_eq!(fields.to_host_cell_major(0)?, vec![2.5f32; 8 * 2]);
    /// # Ok::<(), GridError>(())
    /// ```
    ///
    /// [Operators and fields]: https://tetracl.github.io/tetraloma/fem/evaluation.html#operators-and-fields
    /// [Reading data back to the host]: https://tetracl.github.io/tetraloma/tutorials/iterate.html#reading-data-back-to-the-host
    pub fn to_host_cell_major(&self, b: usize) -> Result<Vec<F>> {
        let blk = &self.blocks[b];
        let (nq, comps, tile) = (blk.num_points, self.components, self.tile);
        let total = blk
            .num_cells
            .checked_mul(nq)
            .and_then(|n| n.checked_mul(comps))
            .ok_or(GridError::TooLarge)?;
        if total == 0 {
            return Ok(Vec::new());
        }
        let mut out = Vec::with_capacity(total);
        let mut seen_cells = 0usize;
        for chunk in &blk.chunks {
            if chunk.first_cell != seen_cells {
                return Err(GridError::LengthMismatch {
                    expected: seen_cells,
                    found: chunk.first_cell,
                });
            }
            let padded = chunk
                .num_cells
                .checked_next_multiple_of(tile)
                .ok_or(GridError::TooLarge)?;
            let expected = padded
                .checked_mul(nq)
                .and_then(|n| n.checked_mul(comps))
                .ok_or(GridError::TooLarge)?;
            if chunk.data.len() != expected {
                return Err(GridError::LengthMismatch {
                    expected,
                    found: chunk.data.len(),
                });
            }
            seen_cells = seen_cells
                .checked_add(chunk.num_cells)
                .ok_or(GridError::TooLarge)?;
            let data = chunk.data.to_host()?;
            for c in 0..chunk.num_cells {
                for q in 0..nq {
                    for k in 0..comps {
                        out.push(data[((c / tile) * nq * comps + q * comps + k) * tile + c % tile]);
                    }
                }
            }
        }
        if seen_cells != blk.num_cells {
            return Err(GridError::LengthMismatch {
                expected: blk.num_cells,
                found: seen_cells,
            });
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use tetraloma::{Cell2, D2, D3, DeviceBuffer, DeviceGrid, MeshBuilder, PlanarMesh, QuadRule};
    use tetraloma_device::Real;
    use tetraloma_device::testing::{with_properties, with_quad_tile};
    use tetraloma_element::MapType;
    use tetraloma_testing::{mixed_box, square_box, supports, test_client};
    use tetraloma_topology::GridError;

    use super::{FunctionFields, Op, op_value_size, validate_op};

    #[test]
    fn validate_op_and_value_size_cover_all_maps_ops_and_dims() {
        use MapType::{
            ContravariantPiola as Contra, CovariantPiola as Cov, Identity as Id, L2Piola,
        };
        use Op::{Curl, Div, Grad, Value};

        // Explicit independent table of every valid (MapType, Op, TD, GD) -> op_value_size.
        let allowed: &[(MapType, Op, usize, usize, usize)] = &[
            // Identity Value: scalar across all (TD, GD).
            (Id, Value, 1, 1, 1),
            (Id, Value, 1, 2, 1),
            (Id, Value, 1, 3, 1),
            (Id, Value, 2, 2, 1),
            (Id, Value, 2, 3, 1),
            (Id, Value, 3, 3, 1),
            // Identity Grad: GD components across all (TD, GD).
            (Id, Grad, 1, 1, 1),
            (Id, Grad, 1, 2, 2),
            (Id, Grad, 1, 3, 3),
            (Id, Grad, 2, 2, 2),
            (Id, Grad, 2, 3, 3),
            (Id, Grad, 3, 3, 3),
            // CovariantPiola Value: GD components; Curl: 1 for TD = 2 (rot), 3 for TD = 3.
            (Cov, Value, 1, 1, 1),
            (Cov, Value, 1, 2, 2),
            (Cov, Value, 1, 3, 3),
            (Cov, Value, 2, 2, 2),
            (Cov, Value, 2, 3, 3),
            (Cov, Value, 3, 3, 3),
            (Cov, Curl, 2, 2, 1),
            (Cov, Curl, 2, 3, 1),
            (Cov, Curl, 3, 3, 3),
            // ContravariantPiola Value: GD components; Div: 1 across all (TD, GD).
            (Contra, Value, 1, 1, 1),
            (Contra, Value, 1, 2, 2),
            (Contra, Value, 1, 3, 3),
            (Contra, Value, 2, 2, 2),
            (Contra, Value, 2, 3, 3),
            (Contra, Value, 3, 3, 3),
            (Contra, Div, 1, 1, 1),
            (Contra, Div, 1, 2, 1),
            (Contra, Div, 1, 3, 1),
            (Contra, Div, 2, 2, 1),
            (Contra, Div, 2, 3, 1),
            (Contra, Div, 3, 3, 1),
            // L2Piola Value: scalar across all (TD, GD).
            (L2Piola, Value, 1, 1, 1),
            (L2Piola, Value, 1, 2, 1),
            (L2Piola, Value, 1, 3, 1),
            (L2Piola, Value, 2, 2, 1),
            (L2Piola, Value, 2, 3, 1),
            (L2Piola, Value, 3, 3, 1),
        ];
        let maps = [Id, Cov, Contra, L2Piola];
        let ops = [Value, Grad, Curl, Div];
        let dims = [(1, 1), (1, 2), (1, 3), (2, 2), (2, 3), (3, 3)];
        for map in maps {
            for op in ops {
                for (td, gd) in dims {
                    let expected = allowed
                        .iter()
                        .find(|&&(m, o, t, g, _)| (m, o, t, g) == (map, op, td, gd))
                        .map(|&(_, _, _, _, sz)| sz);
                    match expected {
                        Some(sz) => {
                            assert_eq!(
                                op_value_size(map, op, td, gd).unwrap(),
                                sz,
                                "{map:?} {op:?} ({td},{gd})"
                            );
                            assert!(validate_op(map, op, td, gd).is_ok());
                        }
                        None => {
                            assert!(
                                matches!(
                                    op_value_size(map, op, td, gd),
                                    Err(GridError::SpaceMismatch(_))
                                ),
                                "{map:?} {op:?} ({td},{gd})"
                            );
                            assert!(matches!(
                                validate_op(map, op, td, gd),
                                Err(GridError::SpaceMismatch(_))
                            ));
                        }
                    }
                }
            }
        }
        for bad in [(0, 1), (2, 1), (3, 4), (4, 4)] {
            assert!(matches!(
                op_value_size(Id, Value, bad.0, bad.1),
                Err(GridError::SpaceMismatch(_))
            ));
        }
    }

    fn check_fields_round_trip<F: Real>(client: &cubecl::prelude::Client) {
        let mesh = mixed_box(2, 1).build::<F, D3, D3>(client).unwrap();
        let rule = QuadRule::for_grid(&mesh, 2).unwrap();
        let comps = 6;
        // Force multiple chunks per block and test tile widths 1, 4, 16.
        for tile in [1, 4, 16] {
            let mut props = client.properties().clone();
            // Small enough to split a 2×2×2 mixed_box block into multiple chunks while fitting 1 tile.
            let max_nq = mesh
                .cell_blocks()
                .iter()
                .map(|cb| rule.get(cb.cell).unwrap().len())
                .max()
                .unwrap();
            let one_tile_bytes = (tile * max_nq * comps).next_multiple_of(16) * size_of::<F>();
            props.memory.max_page_size = one_tile_bytes as u64;
            let mut fields = with_quad_tile(tile, || {
                with_properties(props.clone(), || {
                    FunctionFields::uninit(&mesh, &rule, comps)
                })
            })
            .unwrap();
            assert_eq!(fields.tile(), tile);
            assert_eq!(fields.components(), comps);
            assert_eq!(fields.num_blocks(), mesh.cell_blocks().len());
            assert!(
                (0..fields.num_blocks()).any(|b| fields.block(b).len() > 1),
                "expected at least one multi-chunk block at tile={tile}"
            );

            // Also verify `uninit_with_shapes` with a non-tile-multiple count and an empty block
            // (the layout used by `evaluate_at`).
            let shaped = with_quad_tile(tile, || {
                with_properties(props, || {
                    FunctionFields::<F>::uninit_with_shapes(client, &[(0, 0), (37, max_nq)], comps)
                })
            })
            .unwrap();
            assert_eq!(
                (
                    shaped.num_blocks(),
                    shaped.num_cells(0),
                    shaped.num_points(0)
                ),
                (2, 0, 0)
            );
            assert!(shaped.block(0).is_empty());
            assert!(shaped.to_host_cell_major(0).unwrap().is_empty());
            assert_eq!((shaped.num_cells(1), shaped.num_points(1)), (37, max_nq));
            assert!(shaped.block(1).len() > 1);

            for b in 0..fields.num_blocks() {
                let (nc, nq) = (fields.num_cells(b), fields.num_points(b));
                assert_eq!(nc, mesh.cell_blocks()[b].index_map.num_local());
                assert_eq!(nq, rule.get(mesh.cell_blocks()[b].cell).unwrap().len());
                let want: Vec<F> = (0..nc * nq * comps)
                    .map(|i| F::narrow((i as f64) * 0.25 - (b as f64) * 10.0))
                    .collect();
                for ch in fields.block_mut(b) {
                    let mut tiled = vec![F::narrow(-999.0); ch.data.len()];
                    for lc in 0..ch.num_cells {
                        let gc = ch.first_cell + lc;
                        for q in 0..nq {
                            for k in 0..comps {
                                let dst =
                                    ((lc / tile) * nq * comps + q * comps + k) * tile + lc % tile;
                                tiled[dst] = want[(gc * nq + q) * comps + k];
                            }
                        }
                    }
                    ch.data.write_host(&tiled).unwrap();
                }
                let got = fields.to_host_cell_major(b).unwrap();
                assert_eq!(
                    got.iter().map(|x| x.widen().to_bits()).collect::<Vec<_>>(),
                    want.iter().map(|x| x.widen().to_bits()).collect::<Vec<_>>()
                );
            }
        }

        // Empty mesh and zero-component fields succeed with empty host vectors.
        let empty: PlanarMesh<F> = MeshBuilder::new(client).build().unwrap();
        let empty_rule = QuadRule::<F, D2>::for_grid(&empty, 1).unwrap();
        let ef = FunctionFields::uninit(&empty, &empty_rule, 2).unwrap();
        assert_eq!(ef.num_blocks(), 0);

        let sq = square_box(Cell2::Triangle, 2, 1)
            .build::<F, D2, D2>(client)
            .unwrap();
        let sq_rule = QuadRule::for_grid(&sq, 1).unwrap();
        let zc = FunctionFields::uninit(&sq, &sq_rule, 0).unwrap();
        assert!(zc.to_host_cell_major(0).unwrap().is_empty());

        // CellNotInRule error when rule omits the mesh's cell type.
        let quad_only = QuadRule::<F, D2>::new(
            client,
            &[Cell2::Quadrilateral],
            1,
            tetraloma::QuadratureType::Default,
        )
        .unwrap();
        assert!(matches!(
            FunctionFields::uninit(&sq, &quad_only, 1),
            Err(GridError::CellNotInRule(_))
        ));

        // Mutating chunk buffer length, cell count, or chunk ordering (`first_cell`) via
        // `block_mut` returns `LengthMismatch`.
        let mut bad = FunctionFields::uninit(&sq, &sq_rule, 1).unwrap();
        bad.block_mut(0)[0].data = DeviceBuffer::<F>::zeros(client, 1).unwrap();
        assert!(matches!(
            bad.to_host_cell_major(0),
            Err(GridError::LengthMismatch { .. })
        ));
        let mut bad2 = FunctionFields::uninit(&sq, &sq_rule, 1).unwrap();
        bad2.block_mut(0)[0].num_cells = 0;
        bad2.block_mut(0)[0].data = DeviceBuffer::<F>::zeros(client, 0).unwrap();
        assert!(matches!(
            bad2.to_host_cell_major(0),
            Err(GridError::LengthMismatch { .. })
        ));
        let mut props_swap = client.properties().clone();
        props_swap.memory.max_page_size = (16 * size_of::<F>()) as u64;
        let mut swapped = with_quad_tile(4, || {
            with_properties(props_swap, || FunctionFields::uninit(&sq, &sq_rule, 4))
        })
        .unwrap();
        assert_eq!(swapped.block(0).len(), 2);
        swapped.block_mut(0).swap(0, 1);
        assert!(matches!(
            swapped.to_host_cell_major(0),
            Err(GridError::LengthMismatch {
                expected: 0,
                found: 4
            })
        ));
    }

    #[test]
    fn function_fields_uninit_round_trip_multi_block_multi_chunk_and_tiles() {
        let client = test_client();
        check_fields_round_trip::<f32>(&client);
        if supports::<f64>(&client) {
            check_fields_round_trip::<f64>(&client);
        }
    }
}
