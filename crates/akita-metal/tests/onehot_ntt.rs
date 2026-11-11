//! Compare compact source commitments with multiplication by ring monomials.
#![cfg(target_os = "macos")]

use akita_algebra::CyclotomicRing;
use akita_metal::onehot::{DeviceK16Sources, DeviceK256Sources, OneHotCommitShape};
use akita_metal::onehot_ntt::{DeviceOneHotNttKey, OneHotNttWorkspace, SharedKeyNttWorkspace};
use akita_metal::onehot_panel::{OneHotPanelWorkspace, RawDeviceOneHotPanelKey};
use akita_metal::{AkitaMetal, AkitaMetalError};
use jolt_field::{Prime128Offset6A23801F as F, Ring, Zero};
use jolt_metal::runtime::{Batch, DeviceBuffer, TimestampSampling};

const COLUMNS: usize = 9;

#[test]
fn row_major_commitments_preserve_zeros_prefixes_and_reconstruction_boundaries() {
    let metal = AkitaMetal::new().expect("Metal device and shaders");
    check_shapes::<512>(
        &metal,
        &[
            (4, 2, 3, 16, 2),
            (512, 1, 1, 16, 2),
            (64, 1, 1, 256, 2),
            (512, 1, 1, 256, 12),
        ],
        None,
    );
    check_shapes::<128>(&metal, &[(64, 4, 1, 256, 2), (1024, 4, 1, 256, 19)], None);
    check_shapes::<256>(&metal, &[(64, 2, 1, 256, 2), (1024, 2, 1, 256, 19)], None);
    // Failure after an earlier chunk may have completed must not publish a
    // partially initialized source. This adds no new proof fixture.
    let failed = DeviceK16Sources::from_row_major_producer(
        &metal,
        COLUMNS,
        8193,
        8224,
        |first, selected, masks| {
            if first != 0 {
                return Err(AkitaMetalError::Shape("injected producer failure".into()));
            }
            selected.fill(0);
            masks.fill(1);
            Ok(())
        },
    );
    assert!(failed.is_err());
    let failed = DeviceK256Sources::from_row_major_producer(
        &metal,
        COLUMNS,
        8193,
        8194,
        |first, selected, masks| {
            if first != 0 {
                return Err(AkitaMetalError::Shape(
                    "injected K256 producer failure".into(),
                ));
            }
            selected.fill(255);
            masks.fill(0);
            Ok(())
        },
    );
    assert!(failed.is_err());
}

#[test]
fn panel_commitments_normalize_long_signed_sums() {
    let metal = AkitaMetal::new().expect("Metal device and shaders");
    for value in [-F::from_u64(1), F::from_u128((1u128 << 127) - 1)] {
        check_shapes::<128>(&metal, &[(2048, 4, 1, 256, 2)], Some(value));
        check_shapes::<256>(&metal, &[(2048, 2, 1, 256, 2)], Some(value));
        check_shapes::<512>(&metal, &[(2048, 1, 1, 256, 2)], Some(value));
    }
}

fn check_shapes<const D: usize>(
    metal: &AkitaMetal,
    cases: &[(usize, usize, usize, usize, usize)],
    dense_key_value: Option<F>,
) {
    let mut workspace = OneHotNttWorkspace::new(metal);
    let mut shared = SharedKeyNttWorkspace::new(metal);
    for &(positions, rank, digits, k, blocks) in cases {
        let shape = OneHotCommitShape {
            n_a: rank,
            active_a_cols: positions * digits,
            num_digits_inner: digits,
        };
        let mut state = 901u128;
        let key: Vec<F> = (0..rank * shape.active_a_cols * D)
            .map(|i| {
                state = state.wrapping_mul(0xda942042e4dd58b5).wrapping_add(1);
                if let Some(value) = dense_key_value {
                    value
                } else if i % 7 == 0 {
                    -F::from_u64(1)
                } else {
                    F::from_u128(state)
                }
            })
            .collect();
        let rows_per_block = positions * D / k;
        let logical_rows = rows_per_block * blocks;
        let prefix = rows_per_block * (blocks - 1) + if k == 256 { 1 } else { 7 };
        let mut selectors = vec![0; prefix * COLUMNS];
        let mut masks = vec![0; prefix];
        for row in 0..prefix {
            // The larger case is sparse so the independent ring oracle stays
            // cheap while crossing both 252-position and block boundaries.
            if dense_key_value.is_some()
                || positions == 4
                || (k == 256 && row < 64)
                || [
                    0,
                    1,
                    // Three-entry direct path and four-entry NTT fallback.
                    32,
                    33,
                    34,
                    64,
                    65,
                    66,
                    67,
                    251 * D / k,
                    252 * D / k,
                    511 * D / k,
                    8192,
                    prefix - 1,
                ]
                .contains(&row)
            {
                selectors[row * COLUMNS] = if row < 32 { 0 } else { (row % k) as u8 };
                masks[row] = 1; // column zero commits digit zero too
                selectors[row * COLUMNS + 1] = (k - 1) as u8;
                // The last column reaches the second sixteen-output tile.
                selectors[row * COLUMNS + COLUMNS - 1] = 7;
                // Columns two through seven remain absent despite zero selectors.
            }
        }
        let mut expected = Vec::new();
        for column in 0..COLUMNS {
            let mut rings = vec![CyclotomicRing::<F, D>::zero(); blocks * rank];
            for row in 0..prefix {
                let hot = selectors[row * COLUMNS + column];
                if hot == 0 && masks[row] & (1 << column) == 0 {
                    continue;
                }
                let exponent = row * k + usize::from(hot);
                let ring = exponent / D;
                for a_row in 0..rank {
                    let offset = (a_row * shape.active_a_cols + (ring % positions) * digits) * D;
                    let term = CyclotomicRing::<F, D>::from_slice(&key[offset..offset + D])
                        .negacyclic_shift(exponent % D);
                    rings[(ring / positions) * rank + a_row] += term;
                }
            }
            expected.extend(rings.iter().flat_map(|ring| *ring.coefficients()));
        }
        if k == 256 {
            let raw = DeviceBuffer::from_slice(metal.device(), &key).expect("raw key");
            let key = RawDeviceOneHotPanelKey::new(&raw, D).expect("panel key view");
            let mut panel = OneHotPanelWorkspace::new(metal);
            let source = DeviceK256Sources::from_row_major_producer(
                metal,
                COLUMNS,
                prefix,
                logical_rows,
                |first, output, output_masks| {
                    let start = first * COLUMNS;
                    output.copy_from_slice(&selectors[start..start + output.len()]);
                    output_masks.copy_from_slice(&masks[first..first + output_masks.len()]);
                    Ok(())
                },
            )
            .expect("K256 source");
            let (out, _) = panel
                .try_commit(&key, &source, shape)
                .expect("K256 commitment")
                .expect("supported panel geometry/resources");
            assert_eq!(out.read().expect("panel output"), expected.as_slice());
            let empty = DeviceK256Sources::from_row_major_producer(
                metal,
                COLUMNS,
                0,
                logical_rows,
                |_, _, _| Ok(()),
            )
            .expect("empty K256 source");
            let (out, _) = panel
                .try_commit(&key, &empty, shape)
                .expect("empty panel commitment")
                .expect("supported empty panel");
            assert!(out
                .read()
                .expect("empty panel output")
                .iter()
                .all(Zero::is_zero));
            continue;
        }
        let device_key = DeviceOneHotNttKey::new(metal, &key).expect("key");
        for direct in [false, true] {
            let source = if direct {
                DeviceK16Sources::from_row_major_producer(
                    metal,
                    COLUMNS,
                    prefix,
                    logical_rows,
                    |first, output, output_masks| {
                        let start = first * COLUMNS;
                        output.copy_from_slice(&selectors[start..start + output.len()]);
                        output_masks.copy_from_slice(&masks[first..first + output_masks.len()]);
                        Ok(())
                    },
                )
            } else {
                DeviceK16Sources::from_row_major(
                    metal,
                    selectors.clone(),
                    &masks,
                    COLUMNS,
                    logical_rows,
                )
            }
            .expect("row-major source");
            let (out, _) = workspace
                .commit(&device_key, &source, shape)
                .expect("commit");
            assert_eq!(out.read().expect("read output"), expected.as_slice());
            let sampling = if direct
                && rank == 1
                && digits == 1
                && Batch::with_timestamps(metal.device(), 4, TimestampSampling::EncoderBoundary)
                    .expect("timestamp capability")
                    .is_some()
            {
                Some(TimestampSampling::EncoderBoundary)
            } else {
                None
            };
            let shared_result = shared
                .try_commit(&device_key, &source, shape, sampling)
                .expect("shared-key admission and execution");
            if rank == 1 && digits == 1 {
                let (out, timings) = shared_result.expect("supported shared-key commit");
                assert_eq!(out.read().expect("shared-key output"), expected.as_slice());
                assert_eq!(timings.dispatch_timestamps.is_some(), sampling.is_some());
                if let Some(samples) = timings.dispatch_timestamps {
                    assert!(!samples.is_empty() && samples.len().is_multiple_of(4));
                    for sample in samples {
                        assert!(sample.start <= sample.end && sample.end != u64::MAX);
                    }
                }
            } else {
                assert!(
                    shared_result.is_none(),
                    "valid unsupported geometry must decline"
                );
            }
        }
        let empty = DeviceK16Sources::from_row_major(metal, Vec::new(), &[], COLUMNS, logical_rows)
            .expect("implicit zero suffix");
        let (out, _) = workspace
            .commit(&device_key, &empty, shape)
            .expect("zero commit");
        assert!(out.read().expect("zero output").iter().all(Zero::is_zero));
        if rank == 1 && digits == 1 {
            let (out, _) = shared
                .try_commit(&device_key, &empty, shape, None)
                .expect("shared-key empty reuse")
                .expect("supported shared-key empty reuse");
            assert!(out
                .read()
                .expect("shared-key zero output")
                .iter()
                .all(Zero::is_zero));
        }
    }
}
