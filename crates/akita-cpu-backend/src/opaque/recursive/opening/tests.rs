use super::*;
use jolt_field::{One, Prime128Offset6A23801F as F, Ring};

fn canonical_round(witness: &[F], factor: &[F]) -> (F, F) {
    witness.chunks_exact(2).zip(factor.chunks_exact(2)).fold(
        (F::zero(), F::zero()),
        |(constant, quadratic), (w, a)| {
            (
                constant + w[0] * a[0],
                quadratic + (w[1] - w[0]) * (a[1] - a[0]),
            )
        },
    )
}

fn canonical_fold(values: &[F], challenge: F) -> Vec<F> {
    values
        .chunks_exact(2)
        .map(|pair| pair[0] + challenge * (pair[1] - pair[0]))
        .collect()
}

#[test]
fn fp128_deferred_dense_and_fused_rounds_match_canonical_field_arithmetic() {
    const { assert!(F::SUM_IS_EXACT) };
    // 2^16 entries reaches the parallel fused-fold threshold. Smaller
    // tables exercise the serial loop even in a parallel build.
    for len in [4, 8, 1 << 16] {
        let values = |seed: u128| {
            (0..len)
                .map(|index| match index % 11 {
                    0 => F::zero(),
                    1 => F::one(),
                    2 => -F::one(),
                    _ => F::from_u128(
                        seed.wrapping_mul((index as u128).wrapping_add(1))
                            .rotate_left((index % 128) as u32),
                    ),
                })
                .collect::<Vec<_>>()
        };
        let witness = values(0x1234_5678_9abc_def0_fedc_ba98_7654_3211);
        let factor = values(0xe137_6a02_c5de_198b_3359_781f_6b04_d2e1);
        let (constant, quadratic) = canonical_round(&witness, &factor);
        for coefficient in [F::zero(), F::one(), -F::one(), F::from_u64(17)] {
            assert_eq!(
                accumulate_dense_round(&witness, &factor, coefficient),
                (coefficient * constant, coefficient * quadratic)
            );
        }
        for challenge in [F::zero(), F::one(), -F::one(), F::from_u128(u128::MAX / 3)] {
            let expected_witness = canonical_fold(&witness, challenge);
            let expected_factor = canonical_fold(&factor, challenge);
            let expected_round = canonical_round(&expected_witness, &expected_factor);
            let mut folded_witness = witness.clone();
            let mut folded_factor = factor.clone();
            assert_eq!(
                fused_fold_group_head_and_accumulate(
                    &mut folded_witness,
                    &mut folded_factor,
                    challenge
                ),
                expected_round
            );
            assert_eq!(folded_witness, expected_witness);
            assert_eq!(folded_factor, expected_factor);
            let mut next_witness = witness.clone();
            assert_eq!(
                fused_fold_witness_and_accumulate(&mut next_witness, &folded_factor, challenge),
                expected_round
            );
            assert_eq!(next_witness, expected_witness);
        }
    }
}
