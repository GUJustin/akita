//! Bounded dense degree-512 commitments over five balanced base-2^14 digits.
mod key;
mod window;

use crate::{AkitaMetal, AkitaMetalError};
use akita_algebra::ntt::tables::Q32_PRIMES;
use akita_algebra::CrtCapacity;
use akita_error::checked;
use jolt_field::{Prime128Offset6A23801F as F, Ring};
use key::DenseKey;
use std::sync::mpsc::sync_channel;
use std::time::Duration;
use window::Window;

pub(crate) const PIPELINES: [&str; 4] = [
    "akita_dense_key",
    "akita_dense_source",
    "akita_dense_matvec",
    "akita_dense_inverse",
];
const D: usize = 512;
const WIDTH: usize = 2560;
const ROWS: usize = 2;
const LIMBS: usize = 5;
const WINDOW_BLOCKS: usize = 4;
const BLOCK_FIELDS: usize = D * 512;
const WINDOW_FIELDS: usize = BLOCK_FIELDS * WINDOW_BLOCKS;

fn shape(message: &str) -> AkitaMetalError {
    AkitaMetalError::Shape(message.into())
}

/// Commit an implicitly zero-padded field prefix. The source must fit five
/// balanced base-2^14 digits; device validation rejects overflow before output
/// publication. Public matrix rows contain 2560 degree-512 rings.
#[tracing::instrument(skip_all, name = "metal_dense_commit", fields(blocks))]
pub fn commit(
    metal: &AkitaMetal,
    matrix: &[F],
    coefficients: &[F],
    blocks: usize,
) -> Result<Vec<F>, AkitaMetalError> {
    let logical = checked::product([blocks, BLOCK_FIELDS])
        .ok_or_else(|| shape("dense source extent overflow"))?;
    let output_len =
        checked::product([blocks, ROWS, D]).ok_or_else(|| shape("dense output extent overflow"))?;
    if blocks == 0 || coefficients.len() > logical || matrix.len() != ROWS * WIDTH * D {
        return Err(shape("dense commitment extent mismatch"));
    }
    let active_blocks = coefficients.len().div_ceil(BLOCK_FIELDS);
    let active_output_len = checked::product([active_blocks, ROWS, D])
        .ok_or_else(|| shape("dense active output extent overflow"))?;
    if active_blocks == 0 {
        return Ok(vec![F::from_u64(0); output_len]);
    }
    if !CrtCapacity::from_prime_moduli(Q32_PRIMES.map(|p| p.p as u128)).supports_modulus(
        WIDTH,
        D,
        1u128 << 26,
        8192,
    ) {
        return Err(shape("dense limb product exceeds exact CRT capacity"));
    }
    for name in PIPELINES {
        if metal.pipeline(name)?.max_total_threads_per_threadgroup() < 256 {
            return Err(shape("dense commitment requires 256 threads per group"));
        }
    }
    metal.device().check_additional_peak(320 << 20)?;
    let key = DenseKey::new(metal, matrix)?;
    let (free_tx, free_rx) = sync_channel(2);
    let (ready_tx, ready_rx) = sync_channel::<Window>(2);
    let (done_tx, done_rx) = sync_channel::<Window>(2);
    for _ in 0..2 {
        free_tx
            .send(Window::new(metal)?)
            .map_err(|_| shape("dense free queue disconnected"))?;
    }
    let windows = active_blocks.div_ceil(WINDOW_BLOCKS);
    let mut output = Vec::with_capacity(output_len);
    let mut gpu = Duration::ZERO;
    std::thread::scope(|scope| {
        let producer = scope.spawn(move || -> Result<(), AkitaMetalError> {
            for index in 0..windows {
                let slot = free_rx
                    .recv()
                    .map_err(|_| shape("dense producer disconnected"))?;
                let slot = slot.fill(coefficients, index)?;
                ready_tx
                    .send(slot)
                    .map_err(|_| shape("dense device queue disconnected"))?;
            }
            Ok(())
        });
        let inverse = key.inverse;
        let worker = scope.spawn(move || -> Result<(), AkitaMetalError> {
            for mut slot in ready_rx {
                slot.execute(metal, &key)?;
                done_tx
                    .send(slot)
                    .map_err(|_| shape("dense readback queue disconnected"))?;
            }
            Ok(())
        });
        let result: Result<(), AkitaMetalError> = (|| {
            for index in 0..windows {
                let mut slot = done_rx
                    .recv()
                    .map_err(|_| shape("dense execution disconnected"))?;
                gpu = gpu.saturating_add(slot.gpu);
                slot.append(active_blocks, &mut output, inverse)?;
                if index < windows.saturating_sub(2) {
                    free_tx
                        .send(slot)
                        .map_err(|_| shape("dense recycle queue disconnected"))?;
                }
            }
            Ok(())
        })();
        drop(free_tx);
        drop(done_rx);
        let worker_result = worker
            .join()
            .map_err(|_| shape("dense GPU worker panicked"))?;
        let producer_result = producer
            .join()
            .map_err(|_| shape("dense producer panicked"))?;
        worker_result?;
        producer_result?;
        result
    })?;
    if output.len() != active_output_len {
        return Err(shape("dense output length mismatch"));
    }
    output.resize(output_len, F::from_u64(0));
    tracing::info!(gpu_s = gpu.as_secs_f64(), "dense Metal commands completed");
    Ok(output)
}
