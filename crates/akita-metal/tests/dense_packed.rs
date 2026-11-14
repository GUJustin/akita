#![cfg(target_os = "macos")]

use akita_metal::dense::packed::{self, PackedDigits};
use akita_metal::AkitaMetal;
use jolt_field::{Prime128Offset6A23801F as F, Ring};

const D: usize = 512;

/// Fields of `bits` bits, least significant bit first.
fn pack(digits: &[i8], bits: usize) -> Vec<u8> {
    let mut storage = vec![0u8; (digits.len() * bits).div_ceil(8)];
    for (index, &digit) in digits.iter().enumerate() {
        for bit in 0..bits {
            if (digit as u8 >> bit) & 1 == 1 {
                storage[(index * bits + bit) / 8] |= 1 << ((index * bits + bit) % 8);
            }
        }
    }
    storage
}

/// `A·w` per block by the schoolbook negacyclic product.
fn schoolbook(
    matrix: &[F],
    rows: usize,
    width: usize,
    blocks: usize,
    digit: impl Fn(usize) -> i8,
) -> Vec<F> {
    let mut output = Vec::new();
    for block in 0..blocks {
        for row in 0..rows {
            let mut acc = vec![F::from_u64(0); D];
            for column in 0..width {
                let key = &matrix[(row * width + column) * D..][..D];
                for j in 0..D {
                    let value = digit((block * width + column) * D + j);
                    if value == 0 {
                        continue;
                    }
                    let value = F::from_i64(i64::from(value));
                    for (i, &coefficient) in key.iter().enumerate() {
                        if i + j < D {
                            acc[i + j] += coefficient * value;
                        } else {
                            acc[i + j - D] -= coefficient * value;
                        }
                    }
                }
            }
            output.extend(acc);
        }
    }
    output
}

#[test]
fn packed_commit_matches_schoolbook_across_windows_offsets_and_widths() {
    let q = u128::MAX - (F::C - 1);
    let mut state = 0x51a7c3e94d02b86fu64;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    let metal = AkitaMetal::new().unwrap();
    // (rows, width, blocks, bits, first, stored, len): two windows with a
    // zero tail inside the last block; one window of full-range bytes; a
    // view that starts past its stored digits.
    for (rows, width, blocks, bits, first, stored, len) in [
        (2, 6, 21, 3, 5, 5 + 20 * 6 * D + 1000, 20 * 6 * D + 1700),
        (1, 38, 3, 8, 0, 3 * 38 * D, 3 * 38 * D),
        (1, 2, 5, 4, 9, 9, 2 * D),
    ] {
        let matrix: Vec<F> = (0..rows * width * D)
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
            .collect();
        let low = -(1i16 << (bits - 1));
        let digits: Vec<i8> = (0..stored)
            .map(|i| match i % 5 {
                0 => low as i8,
                1 => (-low - 1) as i8,
                _ => (low + (next() % (1 << bits)) as i16) as i8,
            })
            .collect();
        let storage = pack(&digits, bits);
        let packed = PackedDigits {
            storage: &storage,
            bit_width: bits as u8,
            first,
            stored,
            len,
            abs_bound: low.unsigned_abs() as u8,
        };
        let expected = schoolbook(&matrix, rows, width, blocks, |index| {
            if index < len {
                digits.get(first + index).copied().unwrap_or(0)
            } else {
                0
            }
        });
        assert_eq!(
            packed::commit(&metal, &matrix, rows, width, blocks, packed).unwrap(),
            expected,
            "rows {rows} width {width} blocks {blocks} bits {bits}"
        );
        assert!(packed::commit(&metal, &matrix[D..], rows, width, blocks, packed).is_err());
        assert!(packed::commit(&metal, &matrix, rows, width, 0, packed).is_err());
        let long = PackedDigits {
            len: blocks * width * D + 1,
            ..packed
        };
        assert!(packed::commit(&metal, &matrix, rows, width, blocks, long).is_err());
    }
    assert!(!packed::supports(1, 7, 4));
    assert!(!packed::supports(0, 8, 4));
    assert!(packed::supports(1, 2048, 4));
}
