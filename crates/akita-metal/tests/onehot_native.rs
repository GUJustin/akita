//! Packed selectors checked against direct field sums and integer monomials.
#![cfg(target_os = "macos")]

use akita_metal::onehot::OneHotCommitShape;
use akita_metal::onehot_fold::{OneHotFoldChallenge, OneHotFoldShape, OneHotFoldWorkspace};
use akita_metal::onehot_native::{DeviceNativeK16Sources, NativeK16Column, NativeK16Mode};
use akita_metal::onehot_ntt::{DeviceOneHotNttKey, SharedKeyNttWorkspace};
use akita_metal::onehot_packing::{OneHotPackingShape, OneHotPackingWorkspace};
use akita_metal::{AkitaMetal, AkitaMetalError};
use jolt_field::{Prime128Offset6A23801F as F, Ring, Zero};

const C: usize = 6;
const D: usize = 512;

#[test]
fn native_windows_preserve_commitment_packing_and_fold() {
    let metal = AkitaMetal::new().expect("Metal shaders");
    let descriptors = [
        (0, 0, NativeK16Mode::Raw64),
        (1, 60, NativeK16Mode::Raw64),
        (2, 0, NativeK16Mode::Low56),
        (2, 52, NativeK16Mode::Low56),
        (3, 0, NativeK16Mode::OptionalPlusOne64),
        (3, 60, NativeK16Mode::OptionalPlusOne64),
    ]
    .map(|(word, shift, mode)| NativeK16Column::new(word, shift, mode).unwrap());
    assert!(NativeK16Column::new(4, 0, NativeK16Mode::Raw64).is_err());
    assert!(NativeK16Column::new(2, 56, NativeK16Mode::Low56).is_err());
    assert!(NativeK16Column::new(0, 3, NativeK16Mode::Raw64).is_err());
    assert!(NativeK16Column::new(0, 64, NativeK16Mode::Raw64).is_err());
    for (positions, blocks) in [(8, 3), (512, 1)] {
        // The larger key also crosses reconstruction-span boundaries.
        let logical = positions * 32 * blocks;
        let key: Vec<_> = (0..positions * D)
            .map(|i| {
                if i % 7 == 0 {
                    -F::from_u64(1)
                } else {
                    F::from_u64((i * 37 + 19) as u64)
                }
            })
            .collect();
        let prepared_key = DeviceOneHotNttKey::new(&metal, &key).unwrap();
        for prefix in [0, 31, logical - 17] {
            let words: Vec<[u64; 4]> = (0..prefix)
                .map(|row| {
                    if row < 32 {
                        return [7, 9 << 60, 0xab80_0000_0000_0004, 1];
                    }
                    if row < 64 {
                        return if row % 11 == 0 {
                            [7, 9 << 60, 0xab80_0000_0000_0004, 1]
                        } else {
                            [0; 4]
                        };
                    }
                    let value = (row as u64).wrapping_mul(0xfedc_ba98_7654_3211);
                    [
                        value,
                        value.rotate_left(17),
                        0xab00_0000_0000_0000 | (value & 0x00ff_ffff_ffff_ffff),
                        [0, 1, u64::MAX, 17, (1u64 << 63) + 1][row % 5],
                    ]
                })
                .collect();
            // Independent semantic projection, not the shader descriptor codec.
            let selected: Vec<[Option<usize>; C]> = words
                .iter()
                .map(|w| {
                    let raw = |digit: u64| (digit != 0).then_some(digit as usize);
                    [
                        raw(w[0] % 16),
                        raw(w[1] / (1u64 << 60)),
                        raw(w[2] % 16),
                        raw((w[2] & 0x00ff_ffff_ffff_ffff) / (1u64 << 52)),
                        w[3].checked_sub(1).map(|v| (v % 16) as usize),
                        w[3].checked_sub(1).map(|v| (v / (1u64 << 60)) as usize),
                    ]
                })
                .collect();
            let terms: Vec<_> = (0..C * blocks)
                .map(|i| {
                    (
                        vec![0, 127, 511],
                        vec![1, -3, if i % 2 == 0 { -2 } else { 5 }],
                    )
                })
                .collect();
            let challenges: Vec<_> = terms
                .iter()
                .map(|(positions, coefficients)| OneHotFoldChallenge {
                    positions,
                    coefficients,
                })
                .collect();
            let ranges = [0..blocks, blocks..blocks];
            let mut fold = OneHotFoldWorkspace::new(
                &metal,
                OneHotFoldShape {
                    one_hot_k: 16,
                    ring_dimension: D,
                    num_positions: positions,
                    blocks_per_column: blocks,
                    num_columns: C,
                },
                &challenges,
                &ranges,
            )
            .unwrap();
            let position_weights: Vec<_> = (0..positions)
                .map(|i| -F::from_u64((i + 1) as u64))
                .collect();
            let mut packers: Vec<_> = [64, 128]
                .map(|subring| {
                    let weights: Vec<_> = (0..D / subring)
                        .map(|i| F::from_u64((i * 3 + 2) as u64))
                        .collect();
                    OneHotPackingWorkspace::new(
                        &metal,
                        OneHotPackingShape {
                            one_hot_k: 16,
                            ring_dimension: D,
                            num_positions: positions,
                            blocks_per_column: blocks,
                            num_columns: C,
                            subring_dimension: subring,
                        },
                        &position_weights,
                        &weights,
                    )
                    .unwrap()
                })
                .into_iter()
                .collect();
            let mut expected_commit = vec![F::zero(); C * blocks * D];
            let mut expected_fold = vec![0i32; positions * 2 * D];
            let mut expected_packing: Vec<_> = [64, 128]
                .map(|s| vec![F::zero(); C * blocks * s])
                .into_iter()
                .collect();
            for (row, selectors) in selected.iter().enumerate() {
                let ring = row / 32;
                let block = ring / positions;
                let position = ring % positions;
                for (column, hot) in selectors.iter().enumerate() {
                    let Some(hot) = hot else { continue };
                    let exponent = row % 32 * 16 + hot;
                    for coefficient in 0..D {
                        let target = coefficient + exponent;
                        let value = key[position * D + coefficient];
                        expected_commit[(column * blocks + block) * D + target % D] +=
                            if target < D { value } else { -value };
                    }
                    for (&offset, &value) in terms[column * blocks + block]
                        .0
                        .iter()
                        .zip(&terms[column * blocks + block].1)
                    {
                        let target = exponent + offset as usize;
                        expected_fold[(position * 2) * D + target % D] += if target < D {
                            i32::from(value)
                        } else {
                            -i32::from(value)
                        };
                    }
                    for (index, subring) in [64, 128].into_iter().enumerate() {
                        let stride = D / subring;
                        expected_packing[index]
                            [(column * blocks + block) * subring + exponent / stride] +=
                            position_weights[position]
                                * F::from_u64(((exponent % stride) * 3 + 2) as u64);
                    }
                }
            }
            let mut workspace = SharedKeyNttWorkspace::new(&metal);
            for block in 0..blocks {
                let first = block * positions * 32;
                let stored = prefix.saturating_sub(first).min(positions * 32);
                let native = DeviceNativeK16Sources::from_row_major_producer(
                    &metal,
                    &descriptors,
                    stored,
                    positions * 32,
                    |offset, dst| {
                        dst.copy_from_slice(&words[first + offset..first + offset + dst.len()]);
                        Ok(())
                    },
                )
                .unwrap();
                let (result, _) = workspace
                    .try_commit(
                        &prepared_key,
                        &native,
                        OneHotCommitShape {
                            n_a: 1,
                            active_a_cols: positions,
                            num_digits_inner: 1,
                        },
                        None,
                    )
                    .unwrap()
                    .expect("native admission");
                let actual = result.read().unwrap();
                for column in 0..C {
                    assert_eq!(
                        &actual[column * D..(column + 1) * D],
                        &expected_commit
                            [(column * blocks + block) * D..(column * blocks + block + 1) * D]
                    );
                }
                for packer in &mut packers {
                    packer.accumulate(&native, block).unwrap();
                }
                fold.accumulate(&native, block).unwrap();
            }
            for (mut packer, expected) in packers.into_iter().zip(expected_packing) {
                assert_eq!(packer.read().unwrap(), expected);
            }
            assert_eq!(fold.read().unwrap(), expected_fold);
        }
    }
    let failed = DeviceNativeK16Sources::from_row_major_producer(
        &metal,
        &descriptors,
        8193,
        8224,
        |first, rows| {
            if first != 0 {
                return Err(AkitaMetalError::Shape("injected failure".into()));
            }
            rows.fill([0; 4]);
            Ok(())
        },
    );
    assert!(failed.is_err());
}
