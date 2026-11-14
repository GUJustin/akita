//! Reusable field-key preparation; no witness dimensions enter this step.

use std::mem::MaybeUninit;

use akita_algebra::ntt::butterfly::forward_ntt;
use akita_algebra::ntt::{NttTwiddles, I32_LAZY_DOT_BATCH};
use akita_algebra::tables::Q128_RAW_PRIMES;
use akita_algebra::{NttKernelPlan, NttPrime};
use akita_error::checked;
use jolt_field::Prime128Offset6A23801F;
use jolt_metal::runtime::{Batch, Binding, DeviceBuffer, Grid};

use super::DevicePrime;
use crate::onehot::to_u32;

use crate::{AkitaMetal, AkitaMetalError};

pub(super) const D: usize = 512;
pub(super) const LIMBS: usize = 8;
pub(super) const PREPARE_KEY: &str = "akita_onehot_prepare_key_fp128";
pub(super) const ROWS: usize = D / 16;
const KEY_COPY_THREADS: usize = 4;

/// All rings of a flat Fp128 key, split into 16-bit limbs and transformed.
///
/// Preparation depends only on the supplied key. A commitment may view any
/// validated prefix and matrix geometry, independently of its trace length.
/// The transformed key uses twice the coefficient storage of the field key.
pub struct DeviceOneHotNttKey {
    pub(super) coefficient_count: usize,
    pub(super) transformed: DeviceBuffer<u32>,
    pub(super) tables: DeviceBuffer<u32>,
    pub(super) prime: NttPrime<i32>,
    pub(super) reconstruction_positions: usize,
}

impl DeviceOneHotNttKey {
    /// Prepares every complete degree-512 ring, with no source-length input.
    #[expect(
        clippy::arithmetic_side_effects,
        reason = "fixed-size limbs/rings and checked allocation dimensions bound every operation"
    )]
    pub fn new(
        metal: &AkitaMetal,
        coefficients: &[Prime128Offset6A23801F],
    ) -> Result<Self, AkitaMetalError> {
        if !coefficients.len().is_multiple_of(D) {
            return Err(AkitaMetalError::Shape(
                "the limb-NTT key must contain complete degree-512 rings".into(),
            ));
        }
        let modulus = Q128_RAW_PRIMES
            .first()
            .copied()
            .ok_or_else(|| AkitaMetalError::Shape("the Q128 profile has no NTT prime".into()))?;
        if modulus <= 0 || modulus >= 1 << 30 || (modulus - 1) % (2 * D as i32) != 0 {
            return Err(AkitaMetalError::Shape(
                "the limb kernel requires a sub-30-bit NTT prime admitting degree 512".into(),
            ));
        }
        let prime = NttPrime::new(modulus);
        let twiddles = NttTwiddles::<i32, D>::compute(prime);
        // Centering must recover the integer convolution without wraparound.
        // Round down to complete lazy-dot batches; this is 252 positions for
        // the current Q128 prime and six-product batch.
        let max_positions = (modulus as usize / 2) / (ROWS * u16::MAX as usize);
        let reconstruction_positions = max_positions / I32_LAZY_DOT_BATCH * I32_LAZY_DOT_BATCH;
        if reconstruction_positions == 0 || I32_LAZY_DOT_BATCH > 8 {
            return Err(AkitaMetalError::Shape(
                "the NTT prime/dot batch cannot support the limb reconstruction bound".into(),
            ));
        }
        let len = checked::product([coefficients.len(), LIMBS]).ok_or_else(|| {
            AkitaMetalError::Shape("the transformed key length overflows usize".into())
        })?;
        let device = metal.device();
        let pipeline = metal.pipeline(PREPARE_KEY)?;
        if pipeline.max_total_threads_per_threadgroup() < D / 2
            || pipeline.static_threadgroup_memory_length()
                > device.limits().max_threadgroup_memory_length
        {
            return Err(AkitaMetalError::Shape(
                "the key transform exceeds the device threadgroup limits".into(),
            ));
        }
        let transformed = DeviceBuffer::<MaybeUninit<u32>>::uninit(device, len)?;
        if !coefficients.is_empty() {
            let threads = checked::product([coefficients.len() / D, D / 2])
                .ok_or_else(|| AkitaMetalError::Shape("the key grid overflows usize".into()))?;
            to_u32(threads)?;
            // The field key is half a gigabyte at D = 512 and 2^16 positions,
            // and the first commitment window waits for it: a few threads
            // copy it in a third of the time one takes.
            let mut source = DeviceBuffer::<MaybeUninit<Prime128Offset6A23801F>>::uninit(
                device,
                coefficients.len(),
            )?;
            let chunk = coefficients.len().div_ceil(KEY_COPY_THREADS);
            std::thread::scope(|scope| {
                for (slots, values) in source
                    .write_uninit()?
                    .chunks_mut(chunk)
                    .zip(coefficients.chunks(chunk))
                {
                    let _copy = scope.spawn(move || {
                        let _ = slots.write_copy_of_slice(values);
                    });
                }
                Ok::<_, AkitaMetalError>(())
            })?;
            // SAFETY: the chunk pairs cover every coefficient, and the scope
            // joined every copy.
            let coefficients = unsafe { source.assume_init()? };
            let ntt_tables: Vec<_> = twiddles
                .negacyclic_tables()
                .into_iter()
                .flat_map(|row| row.iter().map(|value| value.raw()))
                .collect();
            let ntt_tables = DeviceBuffer::from_slice(device, &ntt_tables)?;
            let device_prime = DevicePrime::from(prime);
            let mut batch = Batch::new(device)?;
            // SAFETY: each group reads one complete 512-coefficient ring and
            // writes all eight limb spectra. Fp128 stores canonical little-endian
            // limbs, matching the shader's uint4 view. All bindings live to wait.
            unsafe {
                batch.dispatch_unchecked(
                    pipeline,
                    &[
                        Binding::buffer(&coefficients),
                        Binding::buffer(&ntt_tables),
                        Binding::buffer(&transformed),
                        Binding::value(&device_prime),
                    ],
                    Grid::linear(threads, D / 2),
                )?;
            }
            let _ = batch.commit_and_wait()?;
        }
        // SAFETY: successful completion writes every word; an empty key has
        // no logical elements to initialize.
        let transformed = unsafe { transformed.assume_init()? };
        let tables = transform_tables(prime, &twiddles);
        Ok(Self {
            coefficient_count: coefficients.len(),
            transformed,
            tables: DeviceBuffer::from_slice(metal.device(), &tables)?,
            prime,
            reconstruction_positions,
        })
    }
}

#[expect(
    clippy::arithmetic_side_effects,
    clippy::indexing_slicing,
    reason = "fixed-size roots and K16/D512 table indices are bounded by construction"
)]
fn transform_tables(prime: NttPrime<i32>, twiddles: &NttTwiddles<i32, D>) -> Vec<u32> {
    let [_, _, psi, untwist] = twiddles.negacyclic_tables();
    let modulus = prime.p as u32;
    let powers: [u32; 2 * D] = std::array::from_fn(|i| {
        let value = prime.to_canonical(psi[i % D]) as u32;
        if i < D {
            value
        } else {
            modulus - value
        }
    });
    let mut tables = Vec::with_capacity(
        16 * ROWS * ROWS + 16 + D + 2 * D + 16 * D + 2 * D + 16 * 4 * 256 * ROWS,
    );
    for digit in 0..16 {
        for row in 0..ROWS {
            for frequency in 0..ROWS {
                tables.push(powers[((2 * frequency + 1) * (16 * row + digit)) % (2 * D)]);
            }
        }
    }
    let small_twiddles: Vec<_> = (0..8).map(|j| powers[64 * j]).collect();
    let inverse: Vec<_> = (0..D / 2)
        .map(|j| powers[(2 * D - 2 * j) % (2 * D)])
        .collect();
    let untwist: Vec<_> = untwist
        .iter()
        .map(|&x| prime.to_canonical(x) as u32)
        .collect();
    for values in [&small_twiddles, &inverse, &untwist] {
        tables.extend(values);
        tables.extend(
            values
                .iter()
                .map(|&value| ((u64::from(value) << 32) / u64::from(modulus)) as u32),
        );
    }
    // A uniform ring has the same selected digit in every K16 row. Source
    // spectra are canonical residues in natural frequency order, whereas
    // the prepared key retains Montgomery residues for the dot product.
    let plan = NttKernelPlan::detect::<i32>();
    for digit in 0..16 {
        let mut values = std::array::from_fn(|i| prime.from_canonical(i32::from(i % 16 == digit)));
        forward_ntt(&mut values, prime, twiddles, plan);
        for frequency in 0..D {
            let reversed = frequency.reverse_bits() >> (usize::BITS - D.ilog2());
            tables.push(prime.to_canonical(values[reversed]) as u32);
        }
    }
    tables.extend(powers);
    // The source shader indexes these canonical subset sums from word 27152,
    // in digit / eight-row group / byte mask / root-class order. Clearing the
    // lowest mask bit refers to an earlier entry in the same group.
    let subset_start = tables.len();
    for digit in 0..16 {
        for group in 0..4 {
            tables.extend([0; ROWS]);
            for mask in 1usize..256 {
                let row = group * 8 + mask.trailing_zeros() as usize;
                let previous = mask & (mask - 1);
                for frequency in 0..ROWS {
                    let sum = tables
                        [subset_start + ((digit * 4 + group) * 256 + previous) * ROWS + frequency]
                        + tables[(digit * ROWS + row) * ROWS + frequency];
                    tables.push(if sum >= modulus { sum - modulus } else { sum });
                }
            }
        }
    }
    tables
}
