//! Public orthonormal polynomial sets (`polyset`) and dense LU (`DenseLu`) tests.

use tetraloma_dims::CellType;
use tetraloma_refcell::{DenseLu, RefCellError, gauss_rule, polyset, tdim};

const ALL_CELLS: [CellType; 8] = [
    CellType::Point,
    CellType::Interval,
    CellType::Triangle,
    CellType::Quadrilateral,
    CellType::Tetrahedron,
    CellType::Hexahedron,
    CellType::Prism,
    CellType::Pyramid,
];

const NON_POINT_CELLS: [CellType; 7] = [
    CellType::Interval,
    CellType::Triangle,
    CellType::Quadrilateral,
    CellType::Tetrahedron,
    CellType::Hexahedron,
    CellType::Prism,
    CellType::Pyramid,
];

#[test]
fn polyset_dim_matches_space_dimensions() {
    // Independent dimensions for degrees 0..=4 on every cell type.
    let expected: [(CellType, [usize; 5]); 8] = [
        (CellType::Point, [1, 1, 1, 1, 1]),
        (CellType::Interval, [1, 2, 3, 4, 5]),
        (CellType::Triangle, [1, 3, 6, 10, 15]),
        (CellType::Quadrilateral, [1, 4, 9, 16, 25]),
        (CellType::Tetrahedron, [1, 4, 10, 20, 35]),
        (CellType::Hexahedron, [1, 8, 27, 64, 125]),
        (CellType::Prism, [1, 6, 18, 40, 75]),
        (CellType::Pyramid, [1, 5, 14, 30, 55]),
    ];
    for (cell, counts) in expected {
        let rule = gauss_rule(cell, 1);
        let npts = rule.weights.len();
        for (degree, &want) in counts.iter().enumerate() {
            let d = degree as u32;
            assert_eq!(polyset::dim(cell, d), want, "{cell:?} p = {d}");
            let table = polyset::tabulate(cell, d, &rule.points, 0);
            assert_eq!(table.len(), want * npts, "{cell:?} p = {d}");
        }
    }
}

#[test]
fn polyset_is_orthonormal_under_gauss_rule() {
    for cell in ALL_CELLS {
        for degree in 0..=6 {
            let rule = gauss_rule(cell, 2 * degree);
            let nb = polyset::dim(cell, degree);
            let npts = rule.weights.len();
            let table = polyset::tabulate(cell, degree, &rule.points, 0);
            assert_eq!(table.len(), nb * npts, "{cell:?} p = {degree}");

            for k in 0..nb {
                let row_k = &table[k * npts..(k + 1) * npts];
                for l in k..nb {
                    let row_l = &table[l * npts..(l + 1) * npts];
                    let integral: f64 = row_k
                        .iter()
                        .zip(row_l)
                        .zip(&rule.weights)
                        .map(|((a, b), w)| w * a * b)
                        .sum();
                    let want = if k == l { 1.0 } else { 0.0 };
                    assert!(
                        (integral - want).abs() < 1e-12,
                        "{cell:?} p = {degree}: <{k}, {l}> = {integral}"
                    );
                }
            }
        }
    }
}

#[test]
fn polyset_handles_point_cell_and_empty_points() {
    for nderivs in [0, 1] {
        assert_eq!(polyset::tabulate(CellType::Point, 0, &[], nderivs), [1.0]);
        assert_eq!(polyset::tabulate(CellType::Point, 3, &[], nderivs), [1.0]);
        for cell in NON_POINT_CELLS {
            assert!(
                polyset::tabulate(cell, 2, &[], nderivs).is_empty(),
                "{cell:?} nderivs = {nderivs}"
            );
        }
    }
}

#[test]
fn polyset_first_derivatives_have_expected_layout() {
    // On [0, 1], φ_0(t) = 1, φ_1(t) = √3 (2t − 1), so φ_0' = 0, φ_1' = 2√3.
    let pts = [0.0, 0.25, 1.0];
    let table = polyset::tabulate(CellType::Interval, 1, &pts, 1);
    let nb = polyset::dim(CellType::Interval, 1);
    let npts = pts.len();
    assert_eq!(nb, 2);
    assert_eq!(table.len(), (1 + tdim(CellType::Interval)) * nb * npts);

    let s3 = 3.0_f64.sqrt();
    for (q, &t) in pts.iter().enumerate() {
        // [deriv][basis][point]
        assert!((table[q] - 1.0).abs() < 1e-15);
        assert!((table[npts + q] - s3 * (2.0 * t - 1.0)).abs() < 1e-15);
        assert!(table[2 * npts + q].abs() < 1e-15);
        assert!((table[3 * npts + q] - 2.0 * s3).abs() < 1e-14);
    }
}

#[test]
fn polyset_basis_ordering_matches_dubiner_nesting_and_x_fastest_tensor_contract() {
    // Interval: ascending degree j = 0..=p nests polyset(Interval, p - 1) as exact prefix.
    let pts_1d = [0.0, 0.19, 0.53, 0.87, 1.0];
    let npts_1d = pts_1d.len();
    for p in 1..=6u32 {
        let prev = polyset::tabulate(CellType::Interval, p - 1, &pts_1d, 1);
        let curr = polyset::tabulate(CellType::Interval, p, &pts_1d, 1);
        let (nb_prev, nb_curr) = (
            polyset::dim(CellType::Interval, p - 1),
            polyset::dim(CellType::Interval, p),
        );
        for d in 0..=1 {
            for k in 0..nb_prev {
                for q in 0..npts_1d {
                    let g = curr[(d * nb_curr + k) * npts_1d + q];
                    let w = prev[(d * nb_prev + k) * npts_1d + q];
                    assert!((g - w).abs() <= 1e-14, "Interval p={p} d={d} k={k} q={q}");
                }
            }
        }
        // Pin Legendre sign/normalisation at ξ = 1: ψ_j(1) = +√(2j + 1).
        for j in 0..nb_curr {
            let at_one = curr[j * npts_1d + (npts_1d - 1)];
            let want = ((2 * j + 1) as f64).sqrt();
            assert!(
                (at_one - want).abs() <= 1e-13,
                "Interval p={p} j={j}: ψ_j(1) = {at_one} vs {want}"
            );
        }
    }

    // Closed-form Triangle p = 2 Dubiner basis in exact (i, j) order:
    // (0, 0), (0, 1), (0, 2), (1, 0), (1, 1), (2, 0), catching any same-degree swap.
    let tri_p2 = polyset::tabulate(CellType::Triangle, 2, &[0.13, 0.27, 0.41, 0.37], 0);
    for (q, &[x, y]) in [[0.13_f64, 0.27], [0.41, 0.37]].iter().enumerate() {
        let s = 1.0 - y;
        let a1 = 2.0 * x - s;
        let want = [
            2.0_f64.sqrt(),
            2.0 * (3.0 * y - 1.0),
            6.0_f64.sqrt() * (10.0 * y * y - 8.0 * y + 1.0),
            2.0 * 3.0_f64.sqrt() * a1,
            3.0 * 2.0_f64.sqrt() * a1 * (5.0 * y - 1.0),
            30.0_f64.sqrt() * 0.5 * (3.0 * a1 * a1 - s * s),
        ];
        for (k, &w) in want.iter().enumerate() {
            let g = tri_p2[k * 2 + q];
            assert!(
                (g - w).abs() <= 1e-14,
                "Triangle p=2 basis {k} pt {q}: {g} vs {w}"
            );
        }
    }

    // Triangle & Tetrahedron: Dubiner (i, j) / (i, j, k) nesting — the degree <= p - 1 subset
    // in (i, j[, k]) order equals polyset(cell, p - 1) for both values and first derivatives, and
    // basis functions with i == 0 have zero x-derivative (and on Tetrahedron, i == 0 && j == 0
    // also have zero y-derivative), pinning the axis nesting order.
    let tri_pts = [0.0, 0.0, 0.13, 0.27, 0.41, 0.37, 0.71, 0.19, 0.0, 1.0];
    let tet_pts = [
        0.0, 0.0, 0.0, 0.11, 0.17, 0.23, 0.31, 0.29, 0.19, 0.53, 0.13, 0.21, 0.0, 0.0, 1.0,
    ];
    for (cell, pts) in [
        (CellType::Triangle, tri_pts.as_slice()),
        (CellType::Tetrahedron, tet_pts.as_slice()),
    ] {
        let td = tdim(cell);
        let npts = pts.len() / td;
        for p in 1..=6u32 {
            let prev = polyset::tabulate(cell, p - 1, pts, 1);
            let curr = polyset::tabulate(cell, p, pts, 1);
            let (nb_prev, nb_curr) = (polyset::dim(cell, p - 1), polyset::dim(cell, p));
            let pu = p as usize;
            let mut low_in_p = Vec::with_capacity(nb_prev);
            let mut zero_dx = Vec::new();
            let mut zero_dy = Vec::new();
            let mut idx = 0usize;
            if cell == CellType::Triangle {
                for i in 0..=pu {
                    for j in 0..=(pu - i) {
                        if i + j < pu {
                            low_in_p.push(idx);
                        }
                        if i == 0 {
                            zero_dx.push(idx);
                        }
                        idx += 1;
                    }
                }
            } else {
                for i in 0..=pu {
                    for j in 0..=(pu - i) {
                        for k in 0..=(pu - i - j) {
                            if i + j + k < pu {
                                low_in_p.push(idx);
                            }
                            if i == 0 {
                                zero_dx.push(idx);
                                if j == 0 {
                                    zero_dy.push(idx);
                                }
                            }
                            idx += 1;
                        }
                    }
                }
            }
            assert_eq!(idx, nb_curr);
            assert_eq!(low_in_p.len(), nb_prev);
            for d in 0..=td {
                for (m, &k_p) in low_in_p.iter().enumerate() {
                    for q in 0..npts {
                        let g = curr[(d * nb_curr + k_p) * npts + q];
                        let w = prev[(d * nb_prev + m) * npts + q];
                        assert!(
                            (g - w).abs() <= 1e-14,
                            "{cell:?} p={p} d={d} m={m} k_p={k_p} q={q}: {g} vs {w}"
                        );
                    }
                }
            }
            for &k_p in &zero_dx {
                for q in 0..npts {
                    let dx = curr[(nb_curr + k_p) * npts + q];
                    assert!(dx.abs() <= 1e-14, "{cell:?} p={p} k_p={k_p} q={q}: dx={dx}");
                }
            }
            for &k_p in &zero_dy {
                for q in 0..npts {
                    let dy = curr[(2 * nb_curr + k_p) * npts + q];
                    assert!(dy.abs() <= 1e-14, "{cell:?} p={p} k_p={k_p} q={q}: dy={dy}");
                }
            }
            // Pin that the first i == 1 basis function (index p + 1 on Triangle,
            // (p + 1)(p + 2)/2 on Tetrahedron) has non-zero ∂/∂x at interior points.
            let first_i1 = if cell == CellType::Triangle {
                pu + 1
            } else {
                (pu + 1) * (pu + 2) / 2
            };
            let dx_i1 = curr[(nb_curr + first_i1) * npts + 1];
            assert!(
                dx_i1.abs() > 1.0,
                "{cell:?} p={p}: expected non-zero dx at first i=1 index {first_i1}, got {dx_i1}"
            );
        }
    }

    // Quadrilateral & Hexahedron: x-fastest tensor product j_0 + (p + 1)(j_1 + (p + 1) j_2)
    // of 1D orthonormal Legendre polynomials (values and first derivatives).
    let quad_pts = [0.0, 0.0, 0.17, 0.83, 0.61, 0.29, 1.0, 0.43];
    let hex_pts = [
        0.0, 0.0, 0.0, 0.17, 0.41, 0.79, 0.67, 0.23, 0.53, 1.0, 0.89, 0.13,
    ];
    for (cell, pts) in [
        (CellType::Quadrilateral, quad_pts.as_slice()),
        (CellType::Hexahedron, hex_pts.as_slice()),
    ] {
        let td = tdim(cell);
        let npts = pts.len() / td;
        let axis_coords: Vec<Vec<f64>> = (0..td)
            .map(|d| (0..npts).map(|q| pts[q * td + d]).collect())
            .collect();
        for p in 0..=5u32 {
            let n1 = p as usize + 1;
            let nb = polyset::dim(cell, p);
            let tab = polyset::tabulate(cell, p, pts, 1);
            let t1d: Vec<Vec<f64>> = axis_coords
                .iter()
                .map(|c| polyset::tabulate(CellType::Interval, p, c, 1))
                .collect();
            let val_1d = |axis: usize, deriv: usize, j: usize, q: usize| {
                t1d[axis][(deriv * n1 + j) * npts + q]
            };

            for k in 0..nb {
                let mut rem = k;
                let mut j = [0usize; 3];
                for jd in j.iter_mut().take(td) {
                    *jd = rem % n1;
                    rem /= n1;
                }
                for deriv in 0..=td {
                    for q in 0..npts {
                        let want: f64 = (0..td)
                            .map(|d| val_1d(d, usize::from(deriv == 1 + d), j[d], q))
                            .product();
                        let got = tab[(deriv * nb + k) * npts + q];
                        let scale = want.abs().max(1.0);
                        assert!(
                            (got - want).abs() <= 1e-13 * scale,
                            "{cell:?} p={p} k={k} j={j:?} deriv={deriv} q={q}: {got} vs {want}"
                        );
                    }
                }
            }
        }
    }
}

#[test]
#[should_panic(expected = "derivative order 2")]
fn polyset_panics_above_first_derivative() {
    let _ = polyset::tabulate(CellType::Triangle, 1, &[0.2, 0.3], 2);
}

#[test]
#[should_panic(expected = "point array")]
fn polyset_panics_on_bad_point_length() {
    let _ = polyset::tabulate(CellType::Triangle, 1, &[0.2, 0.3, 0.4], 0);
}

#[test]
#[should_panic(expected = "point array")]
fn polyset_point_cell_panics_on_non_empty_points() {
    let _ = polyset::tabulate(CellType::Point, 0, &[0.0], 0);
}

#[test]
fn dense_lu_solves_multiple_right_hand_sides_and_reports_singular() {
    // 3 x 3 matrix requiring pivoting, solved for 2 right-hand sides simultaneously.
    let a = vec![0.0, 2.0, 1.0, 1.0, -2.0, -3.0, -1.0, 1.0, 2.0];
    let want = [
        // row-major 3 x 2: columns are [-1, 2, 0] and [3, -1, 4]
        -1.0, 3.0, 2.0, -1.0, 0.0, 4.0,
    ];
    let mut b = vec![0.0; 6];
    for i in 0..3 {
        for j in 0..2 {
            b[i * 2 + j] = (0..3).map(|k| a[i * 3 + k] * want[k * 2 + j]).sum();
        }
    }
    let lu = DenseLu::factor(a, 3).unwrap();
    lu.solve(&mut b, 2);
    for (got, expected) in b.iter().zip(want) {
        assert!((got - expected).abs() < 1e-14, "got {b:?}, want {want:?}");
    }

    let singular = vec![1.0, 2.0, 3.0, 2.0, 4.0, 6.0, 0.0, 1.0, 1.0];
    assert_eq!(
        DenseLu::factor(singular, 3).unwrap_err(),
        RefCellError::Singular
    );
}

#[test]
#[should_panic(expected = "DenseLu::factor")]
fn dense_lu_factor_panics_on_wrong_length() {
    let _ = DenseLu::factor(vec![1.0, 2.0, 3.0], 2);
}

#[test]
#[should_panic(expected = "DenseLu::solve")]
fn dense_lu_solve_panics_on_wrong_length() {
    let lu = DenseLu::factor(vec![1.0, 0.0, 0.0, 1.0], 2).unwrap();
    let mut b = vec![1.0, 2.0, 3.0];
    lu.solve(&mut b, 2);
}
