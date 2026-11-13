#![cfg(target_os = "macos")]
use akita_algebra::{ring::cyclotomic::BalancedDecomposePow2Params, CyclotomicRing};
use akita_challenges::SparseChallenge;
use akita_cpu_backend::benchmark_support::balanced_ring_decompose_fold_partitioned;
use akita_metal::{dense_fold, onehot_fold::OneHotFoldChallenge, AkitaMetal};
use jolt_field::{Prime128Offset6A23801F as F, Ring};

#[test]
fn dense_opening_matches_cpu_across_windows_and_implicit_tail() {
    let metal = AkitaMetal::new().unwrap();
    for blocks in [1usize, 35] {
        let positions = 3;
        let source: Vec<F> = (0..blocks * positions * 512 - 17)
            .map(|i| {
                let x = F::from_u128((1u128 << 68) + (i as u128 * 1234567));
                if i % 2 == 0 {
                    x
                } else {
                    -x
                }
            })
            .collect();
        let challenges: Vec<_> = (0..blocks)
            .map(|b| SparseChallenge {
                positions: vec![0, 1, 511].into(),
                coeffs: vec![if b % 2 == 0 { 1 } else { -1 }, -2, 7].into(),
            })
            .collect();
        let borrowed: Vec<_> = challenges
            .iter()
            .map(|c| OneHotFoldChallenge {
                positions: &c.positions,
                coefficients: &c.coeffs,
            })
            .collect();
        let rings: Vec<CyclotomicRing<F, 512>> = (0..source.len().div_ceil(512))
            .map(|r| {
                CyclotomicRing::from_coefficients(std::array::from_fn(|c| {
                    source
                        .get(r * 512 + c)
                        .copied()
                        .unwrap_or_else(|| F::from_u64(0))
                }))
            })
            .collect();
        let expected = balanced_ring_decompose_fold_partitioned(
            &rings,
            &challenges,
            positions,
            &BalancedDecomposePow2Params::new(5, 14),
        )
        .unwrap()
        .into_flattened();
        assert_eq!(
            dense_fold::fold(&metal, &source, positions, &borrowed).unwrap(),
            expected
        );
    }
}

#[test]
fn dense_opening_checks_bounds_terms_and_source_digits() {
    let metal = AkitaMetal::new().unwrap();
    let one = OneHotFoldChallenge {
        positions: &[0],
        coefficients: &[1],
    };
    assert_eq!(
        dense_fold::fold(&metal, &[], 1, &[one]).unwrap(),
        vec![0; 5 * 512]
    );
    assert!(dense_fold::fold(&metal, &[F::from_u128(1 << 100)], 1, &[one]).is_err());
    assert!(dense_fold::fold(&metal, &[], 0, &[one]).is_err());
    assert!(dense_fold::fold(&metal, &vec![F::from_u64(0); 513], 1, &[one]).is_err());
    for bad in [
        OneHotFoldChallenge {
            positions: &[512],
            coefficients: &[1],
        },
        OneHotFoldChallenge {
            positions: &[0, 0],
            coefficients: &[1, 1],
        },
        OneHotFoldChallenge {
            positions: &[0],
            coefficients: &[0],
        },
        OneHotFoldChallenge {
            positions: &[0, 1],
            coefficients: &[1],
        },
    ] {
        assert!(dense_fold::fold(&metal, &[], 1, &[bad]).is_err());
    }
    let positions: Vec<_> = (0..512).collect();
    let heavy = vec![127; 512];
    let c = OneHotFoldChallenge {
        positions: &positions,
        coefficients: &heavy,
    };
    assert!(!dense_fold::supports_bound(&[c, c]));
    assert!(dense_fold::fold(&metal, &[], 1, &[c, c]).is_err());
}
