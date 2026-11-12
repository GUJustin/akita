//! Root folds checked against polynomial multiplication by ring monomials.
#![cfg(target_os = "macos")]

use akita_algebra::CyclotomicRing;
use akita_metal::onehot::{DeviceK16Sources, DeviceK256Sources};
use akita_metal::onehot_fold::{OneHotFoldChallenge, OneHotFoldShape, OneHotFoldWorkspace};
use akita_metal::AkitaMetal;
use jolt_field::{Prime128Offset6A23801F as F, Ring, Zero};

#[test]
fn windowed_root_fold_matches_negacyclic_monomials() {
    let metal = AkitaMetal::new().expect("Metal shaders");
    check_root_fold::<512>(&metal, &[16, 256]);
    check_root_fold::<128>(&metal, &[256]);
    check_root_fold::<256>(&metal, &[256]);
}

fn check_root_fold<const D: usize>(metal: &AkitaMetal, kinds: &[usize]) {
    const P: usize = 4;
    const C: usize = 20;
    const B: usize = 4;
    for &k in kinds {
        let shape = OneHotFoldShape {
            one_hot_k: k,
            ring_dimension: D,
            num_positions: P,
            blocks_per_column: B,
            num_columns: C,
        };
        let ranges = [0..2, 2..3, 3..4, 4..4];
        let rows_per_block = P * D / k;
        let challenge_terms: Vec<(Vec<u32>, Vec<i8>)> = (0..C * B)
            .map(|index| {
                let terms = 41;
                let positions = (0..terms)
                    .map(|term| ((term * 83 + index * 17) % D) as u32)
                    .collect();
                let coeffs = (0..terms)
                    .map(|term| match term % 4 {
                        0 => -128,
                        1 => 127,
                        2 => -3,
                        _ => 2,
                    })
                    .collect();
                (positions, coeffs)
            })
            .collect();
        let challenges: Vec<_> = challenge_terms
            .iter()
            .map(|(positions, coefficients)| OneHotFoldChallenge {
                positions,
                coefficients,
            })
            .collect();
        let challenge_rings: Vec<_> = challenges
            .iter()
            .map(|challenge| {
                let mut coefficients = [F::zero(); D];
                for (&position, &value) in challenge.positions.iter().zip(challenge.coefficients) {
                    let absolute = F::from_u64(u64::from(value.unsigned_abs()));
                    coefficients[position as usize] = if value < 0 { -absolute } else { absolute };
                }
                CyclotomicRing::<F, D>::from_slice(&coefficients)
            })
            .collect();
        for prefix in [2 * rows_per_block + rows_per_block / 2 + 1, 0] {
            let mut selectors = vec![0; prefix * C];
            let mut masks = vec![0; prefix];
            for row in 0..prefix {
                selectors[row * C] = ((row * 73) % k) as u8;
                masks[row] = 1; // The first column commits zero, including row zero.
                selectors[row * C + 1] = if row % 5 == 0 { 0 } else { (k - 1) as u8 };
                selectors[row * C + 3] = 7;
                if row % 3 == 0 {
                    masks[row] |= 1 << 2;
                }
                // Column two varies zero-presence independently; column four is absent.
            }
            let mut expected = vec![CyclotomicRing::<F, D>::zero(); P * ranges.len()];
            for row in 0..prefix {
                for column in 0..C {
                    let hot = selectors[row * C + column];
                    if hot == 0 && masks[row] & (1 << column) == 0 {
                        continue;
                    }
                    let field = row * k + usize::from(hot);
                    let ring = field / D;
                    let block = ring / P;
                    let chunk = ranges
                        .iter()
                        .position(|range| range.contains(&block))
                        .unwrap();
                    expected[(ring % P) * ranges.len() + chunk] +=
                        challenge_rings[column * B + block].negacyclic_shift(field % D);
                }
            }
            let mut workspace =
                OneHotFoldWorkspace::new(metal, shape, &challenges, &ranges).expect("workspace");
            for (first, blocks) in [(0, 1), (1, 2), (3, 1)] {
                let start = (first * rows_per_block).min(prefix);
                let end = ((first + blocks) * rows_per_block).min(prefix);
                if k == 16 {
                    let sources = DeviceK16Sources::from_row_major(
                        metal,
                        selectors[start * C..end * C].to_vec(),
                        &masks[start..end],
                        C,
                        blocks * rows_per_block,
                    )
                    .expect("source");
                    workspace.accumulate(&sources, first).expect("fold window");
                    assert!(
                        workspace.accumulate(&sources, first).is_err(),
                        "overlap violates accumulation bounds"
                    );
                } else {
                    let sources = DeviceK256Sources::from_row_major_producer(
                        metal,
                        C,
                        end - start,
                        blocks * rows_per_block,
                        |first, hot, zero_masks| {
                            let row = start + first;
                            hot.copy_from_slice(&selectors[row * C..row * C + hot.len()]);
                            zero_masks.copy_from_slice(&masks[row..row + zero_masks.len()]);
                            Ok(())
                        },
                    )
                    .expect("K256 source");
                    workspace
                        .accumulate(&sources, first)
                        .expect("K256 fold window");
                    assert!(workspace.accumulate(&sources, first).is_err());
                }
            }
            let output: Vec<_> = workspace
                .read()
                .expect("read coefficients")
                .into_iter()
                .map(|value| {
                    let absolute = F::from_u64(u64::from(value.unsigned_abs()));
                    if value < 0 {
                        -absolute
                    } else {
                        absolute
                    }
                })
                .collect();
            let expected: Vec<_> = expected
                .iter()
                .flat_map(|ring| *ring.coefficients())
                .collect();
            assert_eq!(output, expected, "K={k}, prefix={prefix}");
        }
    }
}

/// Reuse the canonical CPU OneHotBatchView oracle. It accumulates the tensor
/// product of the position/packing weights per nonzero, independently of the
/// GPU's coefficient tiles and two-pass reduction.
#[test]
fn retained_coefficient_packing_matches_cpu_onehot() {
    let metal = AkitaMetal::new().expect("Metal shaders");
    check_packing::<512>(
        &metal,
        &[
            (16, 2048, 1025 * 32 + 7, &[128, 512]),
            (256, 32768, 32769, &[128]),
        ],
    );
    check_packing::<128>(&metal, &[(256, 131072, 32769, &[64])]);
    check_packing::<256>(&metal, &[(256, 65536, 32769, &[64])]);
}

fn check_packing<const D: usize>(metal: &AkitaMetal, cases: &[(usize, usize, usize, &[usize])]) {
    use akita_cpu_backend::custom_source::{
        OneHotBatchView, RootOpeningSource, SubringCoefficientPackingBatchKernel,
        SubringCoefficientPackingPlan,
    };
    use akita_cpu_backend::{AkitaProverSetup, CpuBackend, OneHotPoly};
    use akita_metal::onehot_packing::{OneHotPackingShape, OneHotPackingWorkspace};
    use akita_params::{BasisMode, SetupMatrixCapacity, SubringCoefficientPackingGeometry};
    use akita_types::{PreparedSubringCoefficientPackingPoint, SubringCoefficientPackingTables};

    const B: usize = 4;
    const C: usize = 3;
    let setup = AkitaProverSetup::<F>::generate_with_capacity(
        1,
        1,
        SetupMatrixCapacity {
            num_field_elements: 1,
        },
    )
    .expect("minimal CPU setup");
    let backend = CpuBackend::<F, F>::new(setup.expanded).expect("CPU backend");
    for &(k, positions, extra_rows, subrings) in cases {
        let rows_per_block = positions * D / k;
        let rows = rows_per_block * B;
        for prefix in [rows_per_block + extra_rows, 0] {
            let mut selectors = vec![0; prefix * C];
            let mut masks = vec![0; prefix];
            let mut indices = vec![vec![None; rows]; C];
            for row in 0..prefix {
                selectors[row * C] = ((row * 73) % k) as u8;
                masks[row] = 1; // Distinguish committed zero from an absent zero.
                if row % 7 == 0 {
                    masks[row] |= 1 << 2;
                }
                selectors[row * C + 1] = if row % 5 == 0 { 0 } else { (k - 1) as u8 };
                for column in 0..C {
                    let hot = selectors[row * C + column];
                    if hot != 0 || (masks[row] >> column) & 1 != 0 {
                        indices[column][row] = Some(hot);
                    }
                }
            }
            let polys = indices
                .into_iter()
                .map(|indices| OneHotPoly::<F, u8>::new(k, indices).unwrap())
                .collect::<Vec<_>>();
            let refs = polys.iter().collect::<Vec<_>>();
            let source_vars = (rows * k).trailing_zeros() as usize;
            let point = (0..source_vars)
                .map(|index| -F::from_u64((index + 2) as u64))
                .collect::<Vec<_>>();
            // Both packing and no-packing limits, with nontrivial near-modulus
            // field values. Tile1024 and block boundaries occur within the prefix.
            for &subring in subrings {
                let geometry = SubringCoefficientPackingGeometry::try_new(1, D, subring).unwrap();
                let prepared = PreparedSubringCoefficientPackingPoint::new(
                    geometry,
                    BasisMode::Lagrange,
                    positions * B,
                    positions,
                    source_vars,
                    &point,
                )
                .unwrap();
                let tables = SubringCoefficientPackingTables::new(prepared).unwrap();
                let expected = <CpuBackend<F, F> as SubringCoefficientPackingBatchKernel<
                    OneHotBatchView<'_, F, D, u8>,
                    F,
                    F,
                    D,
                >>::coefficient_packing_partials_batch(
                    &backend,
                    None,
                    <OneHotPoly<F, u8> as RootOpeningSource<F, D>>::opening_batch(&refs).unwrap(),
                    SubringCoefficientPackingPlan { tables: &tables },
                )
                .unwrap();
                let shape = OneHotPackingShape {
                    one_hot_k: k,
                    ring_dimension: D,
                    num_positions: positions,
                    blocks_per_column: B,
                    num_columns: C,
                    subring_dimension: subring,
                };
                let mut workspace = OneHotPackingWorkspace::new(
                    metal,
                    shape,
                    tables.position_weights(),
                    tables.packing_weights(),
                )
                .unwrap();
                for (first, blocks) in [(0, 2), (2, 1)] {
                    let start = (first * rows_per_block).min(prefix);
                    let end = ((first + blocks) * rows_per_block).min(prefix);
                    if k == 16 {
                        let sources = DeviceK16Sources::from_row_major(
                            metal,
                            selectors[start * C..end * C].to_vec(),
                            &masks[start..end],
                            C,
                            blocks * rows_per_block,
                        )
                        .unwrap();
                        workspace.accumulate(&sources, first).unwrap();
                        assert!(workspace.accumulate(&sources, first).is_err());
                    } else {
                        let sources = DeviceK256Sources::from_row_major_producer(
                            metal,
                            C,
                            end - start,
                            blocks * rows_per_block,
                            |first, hot, zero_masks| {
                                let row = start + first;
                                hot.copy_from_slice(&selectors[row * C..row * C + hot.len()]);
                                zero_masks.copy_from_slice(&masks[row..row + zero_masks.len()]);
                                Ok(())
                            },
                        )
                        .unwrap();
                        workspace.accumulate(&sources, first).unwrap();
                        assert!(workspace.accumulate(&sources, first).is_err());
                    }
                    // The operation only borrows sources; the same owner remains
                    // usable by the already independently checked root fold.
                }
                let got = workspace.read().unwrap();
                let expected = expected
                    .iter()
                    .flat_map(|column| column.coordinates().iter().copied())
                    .collect::<Vec<_>>();
                assert_eq!(got, expected, "K={k}, subring={subring}, prefix={prefix}");
            }
        }
    }
}
