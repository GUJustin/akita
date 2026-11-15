//! Exact single-prime challenge folding of five balanced base-2^14 digits.
mod tables;
use crate::{onehot_fold::OneHotFoldChallenge, AkitaMetal, AkitaMetalError};
use akita_error::checked;
use bytemuck::{Pod, Zeroable};
use jolt_field::{Prime128Offset6A23801F as F, Ring};
use jolt_metal::runtime::{Batch, Binding, DeviceBuffer, Grid};
#[cfg(feature = "parallel")]
use rayon::prelude::*;
use std::mem::MaybeUninit;

const D: usize = 512;
const DIGITS: usize = 5;
const WINDOW: usize = 32;
const P: u32 = 1_073_707_009;
pub(crate) const PIPELINES: [&str; 3] = [
    "akita_dense_fold_forward",
    "akita_dense_fold_accumulate",
    "akita_dense_fold_inverse",
];
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Params {
    prime: [i32; 4],
    blocks: u32,
    positions: u32,
    first_block: u32,
}
fn shape(message: &str) -> AkitaMetalError {
    AkitaMetalError::Shape(message.into())
}

/// Whether all exact integer output coefficients fit the centered prime range.
/// Term shape validation is separate; each digit is bounded by 8192.
pub fn supports_bound(challenges: &[OneHotFoldChallenge<'_>]) -> bool {
    challenges
        .iter()
        .flat_map(|c| c.coefficients)
        .try_fold(0u64, |s, c| s.checked_add(u64::from(c.unsigned_abs())))
        .and_then(|l1| l1.checked_mul(8192))
        .is_some_and(|bound| bound < u64::from(P / 2))
}

/// Fold an implicitly zero-padded source into position/digit/coefficient order.
/// Reject malformed challenges, non-recoverable bounds and overflowing digits.
#[tracing::instrument(skip_all, name = "metal_dense_decompose_fold", fields(blocks = challenges.len(), positions))]
#[expect(
    clippy::arithmetic_side_effects,
    clippy::indexing_slicing,
    reason = "validated positive dimensions cap all windows and grids; checked products establish buffer extents"
)]
pub fn fold(
    metal: &AkitaMetal,
    coefficients: &[F],
    positions: usize,
    challenges: &[OneHotFoldChallenge<'_>],
) -> Result<Vec<i32>, AkitaMetalError> {
    if positions == 0
        || positions > 512
        || challenges.is_empty()
        || challenges.len() > u32::MAX as usize / D
        || !supports_bound(challenges)
    {
        return Err(shape(
            "dense fold geometry or centered-prime bound exceeded",
        ));
    }
    let block_fields =
        checked::product([positions, D]).ok_or_else(|| shape("dense fold block overflow"))?;
    let logical = checked::product([challenges.len(), block_fields])
        .ok_or_else(|| shape("dense fold extent overflow"))?;
    if coefficients.len() > logical {
        return Err(shape("dense fold source exceeds logical extent"));
    }
    for c in challenges {
        if c.positions.len() != c.coefficients.len() {
            return Err(shape("dense fold challenge lengths differ"));
        }
        let mut seen = [false; D];
        for (&pos, &coeff) in c.positions.iter().zip(c.coefficients) {
            if pos >= D as u32 || coeff == 0 || seen[pos as usize] {
                return Err(shape("dense fold challenge is malformed"));
            }
            seen[pos as usize] = true;
        }
    }
    for name in PIPELINES {
        let pipeline = metal.pipeline(name)?;
        if pipeline.max_total_threads_per_threadgroup() < 256
            || pipeline.static_threadgroup_memory_length()
                > metal.device().limits().max_threadgroup_memory_length
        {
            return Err(shape("dense fold exceeds device threadgroup capacity"));
        }
    }
    let device = metal.device();
    let capacity = challenges.len().min(WINDOW) * block_fields;
    let count = positions * DIGITS * D;
    let challenge_bytes = checked::product([challenges.len(), D, 4])
        .ok_or_else(|| shape("dense fold challenge storage overflow"))?;
    let peak = checked::sum([
        capacity * 16,
        capacity * 16,
        capacity * DIGITS * 4,
        count * 8,
        challenge_bytes,
        challenge_bytes,
        4 * D * 4 + 4,
    ])
    .ok_or_else(|| shape("dense fold storage overflow"))?;
    device.check_additional_peak(peak)?;
    let tables = tables::Tables::new();
    #[cfg(feature = "parallel")]
    let challenge_values: Vec<u32> = challenges
        .par_iter()
        .flat_map_iter(|c| tables.challenge(c))
        .collect();
    #[cfg(not(feature = "parallel"))]
    let challenge_values: Vec<u32> = challenges
        .iter()
        .flat_map(|c| tables.challenge(c))
        .collect();
    let challenge = DeviceBuffer::from_slice(device, &challenge_values)?;
    let twist = DeviceBuffer::from_slice(device, &tables.twist)?;
    let roots = DeviceBuffer::from_slice(device, &tables.roots)?;
    let inverse_roots = DeviceBuffer::from_slice(device, &tables.inverse_roots)?;
    let untwist = DeviceBuffer::from_slice(device, &tables.untwist)?;
    // Two source windows: the host fills the next one while the device
    // folds the current one.
    let mut fields = DeviceBuffer::<MaybeUninit<F>>::uninit(device, capacity)?;
    let mut staged = DeviceBuffer::<MaybeUninit<F>>::uninit(device, capacity)?;
    let spectra = DeviceBuffer::<MaybeUninit<u32>>::uninit(device, capacity * DIGITS)?;
    let folded = DeviceBuffer::<MaybeUninit<u32>>::uninit(device, count)?;
    let output = DeviceBuffer::<MaybeUninit<i32>>::uninit(device, count)?;
    let mut error = DeviceBuffer::from_slice(device, &[0u32])?;
    let mut gpu = std::time::Duration::ZERO;
    // Writes the window of blocks from `first` on, zero past the source.
    let fill_window =
        |window: &mut DeviceBuffer<MaybeUninit<F>>, first: usize| -> Result<(), AkitaMetalError> {
            let blocks = WINDOW.min(challenges.len() - first);
            let start = first * block_fields;
            let slots = &mut window.write_uninit()?[..blocks * block_fields];
            let fill = |(i, chunk): (usize, &mut [MaybeUninit<F>])| {
                let offset = start + i * 16_384;
                let live = coefficients.get(offset..).unwrap_or(&[]);
                let n = live.len().min(chunk.len());
                for (slot, &value) in chunk[..n].iter_mut().zip(&live[..n]) {
                    slot.write(value);
                }
                for slot in &mut chunk[n..] {
                    slot.write(F::from_u64(0));
                }
            };
            #[cfg(feature = "parallel")]
            slots.par_chunks_mut(16_384).enumerate().for_each(fill);
            #[cfg(not(feature = "parallel"))]
            slots.chunks_mut(16_384).enumerate().for_each(fill);
            Ok(())
        };
    fill_window(&mut fields, 0)?;
    for first in (0..challenges.len()).step_by(WINDOW) {
        let blocks = WINDOW.min(challenges.len() - first);
        let params = Params {
            prime: tables.prime,
            blocks: blocks as u32,
            positions: positions as u32,
            first_block: first as u32,
        };
        let mut batch = Batch::new(device)?;
        // SAFETY: input is initialized for every dispatched ring including zero
        // tails. Forward writes each used spectrum; accumulate initializes every
        // folded coefficient on the first window and updates it thereafter. The
        // final inverse initializes the complete output. Owners survive completion.
        unsafe {
            batch.dispatch_unchecked(
                metal.pipeline(PIPELINES[0])?,
                &[
                    Binding::buffer(&fields),
                    Binding::buffer(&spectra),
                    Binding::buffer(&twist),
                    Binding::buffer(&roots),
                    Binding::value(&params),
                    Binding::buffer(&error),
                ],
                Grid::linear(blocks * positions * 256, 256),
            )?;
            batch.dispatch_unchecked(
                metal.pipeline(PIPELINES[1])?,
                &[
                    Binding::buffer(&spectra),
                    Binding::buffer(&challenge),
                    Binding::buffer(&folded),
                    Binding::value(&params),
                ],
                Grid::linear(count, 256),
            )?;
            if first + blocks == challenges.len() {
                batch.dispatch_unchecked(
                    metal.pipeline(PIPELINES[2])?,
                    &[
                        Binding::buffer(&folded),
                        Binding::buffer(&output),
                        Binding::buffer(&untwist),
                        Binding::buffer(&inverse_roots),
                        Binding::value(&params),
                    ],
                    Grid::linear(positions * DIGITS * 256, 256),
                )?;
            }
        }
        // The batch stays on this thread; a helper stages the next window.
        let next = first + WINDOW;
        let (completed, staged_next) = std::thread::scope(|scope| {
            let staging =
                (next < challenges.len()).then(|| scope.spawn(|| fill_window(&mut staged, next)));
            let completed = batch.commit_and_wait();
            let staged_next = staging.map_or(Ok(()), |helper| {
                helper
                    .join()
                    .unwrap_or_else(|panic| std::panic::resume_unwind(panic))
            });
            (completed, staged_next)
        });
        gpu = gpu.saturating_add(completed?);
        staged_next?;
        if error.read()?.iter().any(|&v| v != 0) {
            return Err(shape("dense fold source exceeds five balanced digits"));
        }
        std::mem::swap(&mut fields, &mut staged);
    }
    // SAFETY: the final inverse completed and initialized all output coefficients.
    let result = unsafe { output.assume_init()? }.read()?.to_vec();
    tracing::info!(
        gpu_s = gpu.as_secs_f64(),
        "dense opening Metal commands completed"
    );
    Ok(result)
}
