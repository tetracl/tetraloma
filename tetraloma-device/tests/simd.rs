//! Bitwise Scalar / detected ISA parity, including inactive lanes and tail tiles.

use tetraloma_device::simd_test::{self, Op::*};

#[test]
fn native_isa_matches_scalar_on_adversarial_and_masked_inputs() {
    let tier = simd_test::active_tier();
    if let Ok(expected) = std::env::var("TETRALOMA_EXPECT_SIMD_TIER") {
        assert_eq!(tier, expected);
    }
    #[cfg(target_arch = "aarch64")]
    assert_eq!(tier, "neon");

    #[cfg(target_arch = "x86_64")]
    {
        let expected = if is_x86_feature_detected!("avx512f")
            && is_x86_feature_detected!("avx512bw")
            && is_x86_feature_detected!("avx512dq")
            && is_x86_feature_detected!("avx512vl")
        {
            "avx512"
        } else if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            "avx2-fma"
        } else {
            "scalar"
        };
        assert_eq!(tier, expected);
    }

    macro_rules! compare {
        ($t:ty, $eval:ident) => {{
            let eps = <$t>::EPSILON;
            let tiny = <$t>::from_bits(1);
            let inputs = [
                [1.0 + eps, 1.0 - eps, -1.0],
                [-0.0, 0.0, -0.0],
                [0.0, -0.0, 0.0],
                [tiny, 2.0, -tiny],
                [4.0, -3.0, 0.5],
                [0.25, 0.5, 2.0], // Both mask predicates hold.
            ];
            let lanes = simd_test::lanes(size_of::<$t>());
            let expected_lanes = match tier {
                "scalar" => 1,
                "neon" => 16 / size_of::<$t>(),
                "avx2-fma" => 32 / size_of::<$t>(),
                "avx512" => 64 / size_of::<$t>(),
                _ => panic!("unknown tier {tier}"),
            };
            assert_eq!(lanes, expected_lanes);
            for tile in [1, 2, 4, 8, 16] {
                for valid in 0..=lanes.min(tile) {
                    for op in [
                        Splat, LoadStore, Add, Sub, Mul, Div, Fma, MulThenAdd, Sqrt, Min, Max, Abs,
                        Lt, Le, Eq, Select, MaskAnd, MaskOr, ReduceAdd, ReduceMin, ReduceMax,
                    ] {
                        let data = std::array::from_fn(|i| {
                            let [a, b, c] = inputs[i % inputs.len()];
                            // Avoid 0/0, whose NaN payload is unspecified.
                            [
                                a,
                                if matches!(op, Div) && b == 0.0 {
                                    1.0
                                } else {
                                    b
                                },
                                c,
                            ]
                        });
                        let run =
                            |isa| simd_test::$eval(isa, op, &data, tile, valid).map(<$t>::to_bits);
                        let scalar = run("scalar");
                        assert_eq!(run(tier), scalar, "{op:?} tile={tile} valid={valid}");
                        #[cfg(target_arch = "x86_64")]
                        if tier == "avx512"
                            && is_x86_feature_detected!("avx2")
                            && is_x86_feature_detected!("fma")
                        {
                            assert_eq!(
                                run("avx2-fma"),
                                scalar,
                                "AVX2 {op:?} tile={tile} valid={valid}"
                            );
                        }
                        if valid > 0 {
                            match op {
                                Fma => assert_eq!(scalar[0], (-eps * eps).to_bits()),
                                MulThenAdd => assert_eq!(scalar[0], (0.0 as $t).to_bits()),
                                _ => {}
                            }
                        }
                    }
                }
            }
        }};
    }
    compare!(f32, eval_f32);
    compare!(f64, eval_f64);
}

// Independent oracles for results where parity alone could hide the same
// error on both paths. Only the last register of each tile is partial.
macro_rules! check_tiles {
    ($name:ident, $t:ty, $eval:ident) => {
        #[test]
        fn $name() {
            let tier = simd_test::active_tier();
            let lanes = simd_test::lanes(size_of::<$t>());
            let data: [[$t; 3]; 16] = std::array::from_fn(|i| {
                let a = [1e30, 1., -1e30, 3., 5., -7., 2., -1.][i % 8];
                [a, i as $t, -a]
            });
            for tile in [1, 2, 4, 8, 16] {
                let step = tile.min(lanes);
                for valid in 0..=step {
                    let n = tile - step + valid;
                    for op in [LoadStore, Splat, ReduceAdd, ReduceMin, ReduceMax, Select] {
                        let out = simd_test::$eval(tier, op, &data, tile, valid);
                        for (i, &value) in out.iter().enumerate() {
                            let base = i / tile * tile;
                            let active = &data[base..base + n];
                            let [a, b, c] = data[i];
                            let expected: $t = if i - base >= n {
                                0.
                            } else {
                                let reduce = |f: fn($t, $t) -> $t| {
                                    active.iter().map(|row| row[0]).reduce(f).unwrap()
                                };
                                match op {
                                    LoadStore => a,
                                    Splat => data[base][0],
                                    ReduceAdd => reduce(|x, y| x + y),
                                    ReduceMin => reduce(<$t>::min),
                                    ReduceMax => reduce(<$t>::max),
                                    Select => {
                                        if a < b {
                                            c
                                        } else {
                                            b
                                        }
                                    }
                                    _ => unreachable!(),
                                }
                            };
                            assert_eq!(
                                value.to_bits(),
                                expected.to_bits(),
                                "{op:?} tile={tile} valid={valid} i={i}"
                            );
                        }
                    }
                }
            }
            for [a, b] in [[-0., 0.], [0., -0.]] {
                for (op, expected) in [(Min, -0.0 as $t), (Max, 0.), (Abs, 0.)] {
                    let out = simd_test::$eval(tier, op, &[[a, b, 1.]; 16], 16, lanes);
                    assert_eq!(out.map(<$t>::to_bits), [expected.to_bits(); 16]);
                }
            }
        }
    };
}
check_tiles!(tile_oracle_f32, f32, eval_f32);
check_tiles!(tile_oracle_f64, f64, eval_f64);
