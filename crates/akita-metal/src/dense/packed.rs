//! Commitment rows of bit-packed signed digits over degree-512 rings: the
//! dense two-prime product with the block geometry in a buffer, so one kernel
//! set serves every recursive witness width.
use super::key::PrimeTables;
use super::*;
use bytemuck::{Pod, Zeroable};
use jolt_metal::runtime::{Batch, Binding, DeviceBuffer, Grid};
#[cfg(feature = "parallel")]
use rayon::prelude::*;
use std::mem::MaybeUninit;

pub(crate) const PIPELINES: [&str; 4] = [
    "akita_packed_key",
    "akita_packed_source",
    "akita_packed_matvec",
    "akita_packed_inverse",
];
/// Blocks transformed per source dispatch. Their spectra are the largest
/// buffer: sixteen 2048-wide blocks take 128 MiB.
const WINDOW_BLOCKS: usize = 16;
const PARTS: usize = 8;
const THREADS: usize = 256;
/// Packed digit bytes one worker uploads at a time.
const UPLOAD_TILE: usize = 1 << 20;

/// Signed digits of `bit_width` bits each, little-endian two's complement.
/// Digit `i` of the logical vector is field `first + i` of `storage`, or zero
/// from field `stored` on.
#[derive(Clone, Copy, Debug)]
pub struct PackedDigits<'a> {
    /// The packed fields, from field zero.
    pub storage: &'a [u8],
    /// Bits per field, one to eight.
    pub bit_width: u8,
    /// The field that holds the logical vector's first digit.
    pub first: usize,
    /// The fields `storage` holds.
    pub stored: usize,
    /// The logical vector's length.
    pub len: usize,
    /// No stored digit exceeds this magnitude.
    pub abs_bound: u8,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Params {
    width: u32,
    key_rows: u32,
    window_blocks: u32,
    bit_width: u32,
    first_digit: u64,
    end_digit: u64,
    first_bit: u64,
}

struct Window {
    params: Params,
    partial: DeviceBuffer<MaybeUninit<i32>>,
    result: DeviceBuffer<MaybeUninit<i32>>,
}

/// Whether [`commit`] takes a `rows × width` matrix against digits of this
/// magnitude: the two primes must hold every exact coefficient.
pub fn supports(rows: usize, width: usize, abs_bound: u8) -> bool {
    rows != 0
        && width >= 2
        && width.is_multiple_of(2)
        && u32::try_from(width).is_ok()
        && CrtCapacity::from_prime_moduli(Q32_PRIMES.map(|p| p.p as u128)).supports_modulus(
            width,
            D,
            1u128 << 26,
            u64::from(abs_bound.max(1)),
        )
}

fn extent(factors: impl IntoIterator<Item = usize>) -> Result<usize, AkitaMetalError> {
    checked::product(factors).ok_or_else(|| shape("packed commitment extent overflow"))
}

/// The rows `A·w` of every block, block-major then row then coefficient.
/// `matrix` holds `rows × width` rings row-major; block `b` of the witness is
/// rings `b·width ..` of `digits`, implicitly zero past its length.
#[tracing::instrument(skip_all, name = "metal_packed_commit", fields(rows, width, blocks))]
pub fn commit(
    metal: &AkitaMetal,
    matrix: &[F],
    rows: usize,
    width: usize,
    blocks: usize,
    digits: PackedDigits<'_>,
) -> Result<Vec<F>, AkitaMetalError> {
    let bits = usize::from(digits.bit_width);
    let stored_bytes = extent([digits.stored, bits])?.div_ceil(8);
    if !supports(rows, width, digits.abs_bound)
        || blocks == 0
        || matrix.len() != extent([rows, width, D])?
        || digits.len > extent([blocks, width, D])?
        || !(1..=8).contains(&bits)
        || digits.storage.len() < stored_bytes
    {
        return Err(shape("packed commitment extent mismatch"));
    }
    let key_rows = extent([rows, LIMBS])?;
    let output_len = extent([blocks, rows, D])?;
    let live = digits.stored.saturating_sub(digits.first).min(digits.len);
    if live == 0 {
        return Ok(vec![F::from_u64(0); output_len]);
    }
    for name in PIPELINES {
        if metal.pipeline(name)?.max_total_threads_per_threadgroup() < THREADS {
            return Err(shape("packed commitment requires 256 threads per group"));
        }
    }
    let window_blocks = WINDOW_BLOCKS.min(blocks.next_multiple_of(4));
    let windows = blocks.div_ceil(window_blocks);
    let first_bit = extent([digits.first, bits])?;
    let first_byte = first_bit / 8;
    let last_byte = checked::sum([first_bit, extent([live, bits])?])
        .ok_or_else(|| shape("packed commitment extent overflow"))?
        .div_ceil(8);
    let payload = digits
        .storage
        .get(first_byte..last_byte)
        .ok_or_else(|| shape("packed digits end before their stored length"))?;
    let word = |value: usize| {
        u32::try_from(value).map_err(|_| shape("packed commitment extent exceeds 32 bits"))
    };
    let spectra_len = extent([2, window_blocks, width, D])?;
    let partial_len = extent([2, window_blocks, key_rows, PARTS, D])?;
    let result_len = extent([2, window_blocks, key_rows, D])?;
    let key_len = extent([2, key_rows, width, D])?;
    let peak = checked::sum([
        extent([spectra_len, size_of::<i32>()])?,
        extent([key_len, size_of::<i32>()])?,
        extent([matrix.len(), size_of::<F>()])?,
        extent([windows, partial_len, size_of::<i32>()])?,
        extent([windows, result_len, size_of::<i32>()])?,
        payload.len(),
    ])
    .ok_or_else(|| shape("packed workspace extent overflow"))?;
    let device = metal.device();
    device.check_additional_peak(peak)?;

    let tables = PrimeTables::new(metal)?;
    let fields = DeviceBuffer::from_slice(device, matrix)?;
    let key = DeviceBuffer::<MaybeUninit<i32>>::uninit(device, key_len)?;
    let mut error = DeviceBuffer::from_slice(device, &[0u32])?;
    // The decoder reads one byte past each field's first.
    let mut storage =
        DeviceBuffer::<MaybeUninit<u8>>::uninit(device, payload.len().saturating_add(1))?;
    let (body, tail) = storage.write_uninit()?.split_at_mut(payload.len());
    #[cfg(feature = "parallel")]
    let tiles = body
        .par_chunks_mut(UPLOAD_TILE)
        .zip(payload.par_chunks(UPLOAD_TILE));
    #[cfg(not(feature = "parallel"))]
    let tiles = body
        .chunks_mut(UPLOAD_TILE)
        .zip(payload.chunks(UPLOAD_TILE));
    tiles.for_each(|(slots, bytes)| {
        let _ = slots.write_copy_of_slice(bytes);
    });
    for slot in tail {
        let _ = slot.write(0);
    }
    // SAFETY: the tiles wrote the payload and the loop the single tail byte.
    let storage = unsafe { storage.assume_init()? };
    let spectra = DeviceBuffer::<MaybeUninit<i32>>::uninit(device, spectra_len)?;
    let window_digits = extent([window_blocks, width, D])?;
    let windows = (0..windows)
        .map(|index| {
            Ok(Window {
                params: Params {
                    width: word(width)?,
                    key_rows: word(key_rows)?,
                    window_blocks: word(window_blocks)?,
                    bit_width: u32::from(digits.bit_width),
                    first_digit: extent([index, window_digits])? as u64,
                    end_digit: live as u64,
                    first_bit: (first_bit % 8) as u64,
                },
                partial: DeviceBuffer::uninit(device, partial_len)?,
                result: DeviceBuffer::uninit(device, result_len)?,
            })
        })
        .collect::<Result<Vec<_>, AkitaMetalError>>()?;
    let geometry = windows
        .first()
        .map(|window| window.params)
        .ok_or_else(|| shape("packed commitment has no window"))?;
    let groups = |factors: &[usize]| {
        extent(factors.iter().copied().chain([THREADS]))
            .map(|threads| Grid::linear(threads, THREADS))
    };
    let mut batch = Batch::new(device)?;
    // SAFETY: the extents above size every buffer for its kernel's grid. The
    // key dispatch writes all of `key` before any window reads it. Each
    // window's source writes all of `spectra`, its product all of `partial`
    // and its inverse all of `result`; the commands run in order, so a window
    // reads the shared spectra before the next window's source replaces them.
    unsafe {
        batch.dispatch_unchecked(
            metal.pipeline("akita_packed_key")?,
            &[
                Binding::buffer(&fields),
                Binding::buffer(&key),
                Binding::buffer(&tables.primes),
                Binding::buffer(&tables.tables),
                Binding::buffer(&error),
                Binding::value(&geometry),
            ],
            groups(&[width / 2, key_rows, 2])?,
        )?;
        for window in &windows {
            batch.dispatch_unchecked(
                metal.pipeline("akita_packed_source")?,
                &[
                    Binding::buffer(&storage),
                    Binding::buffer(&spectra),
                    Binding::buffer(&tables.primes),
                    Binding::buffer(&tables.tables),
                    Binding::value(&window.params),
                ],
                groups(&[width / 2, window_blocks, 2])?,
            )?;
            batch.dispatch_unchecked(
                metal.pipeline("akita_packed_matvec")?,
                &[
                    Binding::buffer(&spectra),
                    Binding::buffer(&key),
                    Binding::buffer(&window.partial),
                    Binding::buffer(&tables.primes),
                    Binding::value(&window.params),
                ],
                groups(&[key_rows, PARTS, window_blocks / 4, 2])?,
            )?;
            batch.dispatch_unchecked(
                metal.pipeline("akita_packed_inverse")?,
                &[
                    Binding::buffer(&window.partial),
                    Binding::buffer(&window.result),
                    Binding::buffer(&tables.primes),
                    Binding::buffer(&tables.tables),
                    Binding::value(&window.params),
                ],
                groups(&[key_rows, window_blocks, 2])?,
            )?;
        }
    }
    let gpu = batch.commit_and_wait()?;
    tracing::info!(gpu_s = gpu.as_secs_f64(), "packed Metal commands completed");
    if error.read()?.iter().any(|&flag| flag != 0) {
        return Err(shape("packed public key decomposition overflow"));
    }
    let mut output = Vec::with_capacity(output_len);
    let mut remaining = blocks;
    for window in windows {
        // SAFETY: the completed inverse dispatch wrote every residue.
        let mut result = unsafe { window.result.assume_init()? };
        let residues = result.read()?;
        let live_blocks = remaining.min(window_blocks);
        remaining = remaining.saturating_sub(live_blocks);
        append(
            &mut output,
            residues,
            [live_blocks, window_blocks, rows],
            tables.inverse,
        )?;
    }
    Ok(output)
}

/// Recomposes the first `live` blocks of one window's residues.
#[expect(
    clippy::arithmetic_side_effects,
    reason = "indices stay inside the window's checked residue extent"
)]
fn append(
    output: &mut Vec<F>,
    residues: &[i32],
    [live, window_blocks, rows]: [usize; 3],
    inverse: u64,
) -> Result<(), AkitaMetalError> {
    let key_rows = rows * LIMBS;
    let residue = |prime: usize, block: usize, key_row: usize, coefficient: usize| {
        residues
            .get(((prime * window_blocks + block) * key_rows + key_row) * D + coefficient)
            .copied()
            .ok_or_else(|| shape("packed residue index outside its window"))
    };
    let count = live * rows * D;
    let slots = output
        .spare_capacity_mut()
        .get_mut(..count)
        .ok_or_else(|| shape("packed output exceeds its reserved extent"))?;
    #[cfg(feature = "parallel")]
    let rings = slots.par_chunks_mut(D);
    #[cfg(not(feature = "parallel"))]
    let mut rings = slots.chunks_mut(D);
    rings.enumerate().try_for_each(|(ring, slots)| {
        let (block, row) = (ring / rows, ring % rows);
        for (coefficient, slot) in slots.iter_mut().enumerate() {
            let mut limbs = [(0, 0); LIMBS];
            for (limb, pair) in limbs.iter_mut().enumerate() {
                let key_row = row * LIMBS + limb;
                *pair = (
                    residue(0, block, key_row, coefficient)?,
                    residue(1, block, key_row, coefficient)?,
                );
            }
            let _ = slot.write(recompose(limbs, inverse)?);
        }
        Ok::<(), AkitaMetalError>(())
    })?;
    // SAFETY: `count` is a multiple of `D`, so the rings above cover exactly
    // the first `count` spare slots, and each wrote all of its own.
    unsafe { output.set_len(output.len() + count) };
    Ok(())
}
