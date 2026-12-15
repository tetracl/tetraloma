//! Bitwise Scalar / detected ISA parity, including inactive lanes and tail tiles.

use tetraloma_device::simd_test::{self, Op::*};

#[test]
#[ignore = "pending M24.T1"]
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
                        Lt, Le, Eq, Select, ReduceAdd, ReduceMin, ReduceMax,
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
