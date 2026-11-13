#![cfg(target_os = "macos")]

use akita_algebra::{ring::cyclotomic::BalancedDecomposePow2Params, CyclotomicRing};
use akita_metal::{dense, AkitaMetal};
use akita_params::FlatMatrix;
use akita_types::{prepare_ntt_cache, NttCacheMode};
use jolt_field::{Prime128Offset6A23801F as F, Ring};

#[test]
fn dense_commit_matches_cpu_with_implicit_tail_and_rejects_bad_input() {
    const D: usize = 512;
    const WIDTH: usize = 2560;
    const BLOCK: usize = 512 * D;
    let q = u128::MAX - (F::C - 1);
    let mut state = 0x6738c5d2ea14bf09u64;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    let matrix = FlatMatrix::from_flat_data(
        (0..2 * WIDTH * D)
            .map(|i| {
                let random = (u128::from(next()) << 64) | u128::from(next());
                F::from_u128(match i % 8 {
                    0 => q / 2,
                    1 => q / 2 + 1,
                    2 => q - 1,
                    3 => 0,
                    _ => random,
                })
            })
            .collect(),
    );
    let source: Vec<F> = (0..8 * BLOCK + 17)
        .map(|i| {
            let x = if i % 4 < 2 {
                F::from_u128(1 << 68)
            } else {
                F::from_u64(next())
            };
            if i % 2 == 0 {
                x
            } else {
                -x
            }
        })
        .collect();
    let cache = prepare_ntt_cache(
        matrix.ring_view::<D>(2, WIDTH).unwrap(),
        NttCacheMode::ExactNegacyclic {
            width: WIDTH,
            rhs_abs_bound: 8192,
        },
    )
    .unwrap();
    let digit_params = BalancedDecomposePow2Params::new(5, 14);
    let mut expected = Vec::new();
    for block in 0..13 {
        let mut digits = vec![[0i16; D]; WIDTH];
        for position in 0..512 {
            let ring = CyclotomicRing::from_coefficients(std::array::from_fn(|c| {
                source
                    .get(block * BLOCK + position * D + c)
                    .copied()
                    .unwrap_or_else(|| F::from_u64(0))
            }));
            ring.balanced_decompose_pow2_i16_into(
                &mut digits[position * 5..position * 5 + 5],
                &digit_params,
            );
        }
        for row in cache.mat_vec_i16::<F>(14, 2, &digits).unwrap() {
            expected.extend_from_slice(row.coefficients());
        }
    }
    let metal = AkitaMetal::new().unwrap();
    assert_eq!(
        dense::commit(&metal, matrix.as_field_slice(), &source, 13).unwrap(),
        expected
    );
    assert!(dense::commit(&metal, matrix.as_field_slice(), &source, 1).is_err());
    assert!(dense::commit(&metal, &matrix.as_field_slice()[..10], &[], 1).is_err());
    assert!(dense::commit(&metal, matrix.as_field_slice(), &[], 0).is_err());
    assert!(dense::commit(
        &metal,
        matrix.as_field_slice(),
        &[F::from_u128(1 << 100)],
        1
    )
    .is_err());
    let mut invalid = source;
    invalid[4 * BLOCK] = F::from_u128(1 << 100);
    assert!(dense::commit(&metal, matrix.as_field_slice(), &invalid, 9).is_err());
    assert_eq!(
        dense::commit(&metal, matrix.as_field_slice(), &[], 1).unwrap(),
        vec![F::from_u64(0); 2 * D]
    );
}
