//! Packed K16 selectors retained without expanding one byte per column.

use std::mem::MaybeUninit;

use akita_error::checked;
use jolt_metal::runtime::DeviceBuffer;

use crate::onehot::SourceLayout;
use crate::{AkitaMetal, AkitaMetalError};

/// Interpretation of a selected word in a packed row.
#[derive(Clone, Copy, Debug)]
pub enum NativeK16Mode {
    /// A zero nibble represents an absent selector.
    Raw64,
    /// Only the low 56 bits carry selectors; the high byte is unrelated data.
    Low56,
    /// Zero means absent; otherwise subtract one and retain zero nibbles.
    OptionalPlusOne64,
}

/// A validated nibble projection from one of four explicit 64-bit words.
#[derive(Clone, Copy, Debug)]
pub struct NativeK16Column {
    encoded: [u32; 2],
}

impl NativeK16Column {
    pub fn new(word: u32, shift: u32, mode: NativeK16Mode) -> Result<Self, AkitaMetalError> {
        let maximum = if matches!(mode, NativeK16Mode::Low56) {
            52
        } else {
            60
        };
        if word >= 4 || shift > maximum || !shift.is_multiple_of(4) {
            return Err(AkitaMetalError::Shape(
                "packed K16 column exceeds its word or nibble extent".into(),
            ));
        }
        let optional = u32::from(matches!(mode, NativeK16Mode::OptionalPlusOne64));
        Ok(Self {
            encoded: [word | (optional << 2), shift],
        })
    }
}

/// Proof-owned packed rows and their checked column descriptors.
/// The omitted logical suffix is absent, rather than a repeated final row.
pub struct DeviceNativeK16Sources {
    pub(crate) rows: DeviceBuffer<[u64; 4]>,
    pub(crate) descriptors: DeviceBuffer<[u32; 2]>,
    pub(crate) sources: Vec<SourceLayout>,
}

impl DeviceNativeK16Sources {
    /// Fills explicit packed words on the caller using bounded, initialized scratch.
    /// A pipelined source producer can run while the GPU consumes its previous
    /// window without waiting for unrelated work in the global Rayon pool.
    pub fn from_row_major_producer(
        metal: &AkitaMetal,
        columns: &[NativeK16Column],
        stored_rows: usize,
        logical_rows: usize,
        fill: impl Fn(usize, &mut [[u64; 4]]) -> Result<(), AkitaMetalError> + Send + Sync,
    ) -> Result<Self, AkitaMetalError> {
        const ROWS_PER_TASK: usize = 8192;
        const PRODUCER_THREADS: usize = 4;
        if !(1..=64).contains(&columns.len()) || stored_rows > logical_rows {
            return Err(AkitaMetalError::Shape(
                "packed K16 source prefix or columns disagree with geometry".into(),
            ));
        }
        let fields = checked::product([logical_rows, 16])
            .ok_or_else(|| AkitaMetalError::Shape("packed K16 logical extent overflows".into()))?;
        let _span = tracing::info_span!(
            "metal_native_onehot_source_prepare",
            stored_rows,
            columns = columns.len()
        )
        .entered();
        let mut rows =
            DeviceBuffer::<MaybeUninit<[u64; 4]>>::uninit(metal.device(), stored_rows.max(1))?;
        let destination = rows.write_uninit()?;
        // Metal validates one complete argument element even when every lane
        // skips an empty physical prefix. Keep a typed, initialized dummy row.
        if stored_rows == 0 {
            let first = destination.first_mut().ok_or_else(|| {
                AkitaMetalError::Shape("packed K16 empty allocation is unavailable".into())
            })?;
            let _ = first.write([0; 4]);
        }
        let destination = destination.get_mut(..stored_rows).ok_or_else(|| {
            AkitaMetalError::Shape("packed K16 allocation is shorter than its prefix".into())
        })?;
        let produce =
            |scratch: &mut Vec<[u64; 4]>,
             (index, destination): (usize, &mut [MaybeUninit<[u64; 4]>])| {
                let first = checked::product([index, ROWS_PER_TASK]).ok_or_else(|| {
                    AkitaMetalError::Shape("packed K16 source offset overflows".into())
                })?;
                let scratch = scratch.get_mut(..destination.len()).ok_or_else(|| {
                    AkitaMetalError::Shape("packed K16 producer scratch is too short".into())
                })?;
                fill(first, scratch)?;
                for (slot, value) in destination.iter_mut().zip(scratch) {
                    let _ = slot.write(*value);
                }
                Ok::<_, AkitaMetalError>(())
            };
        // A window is filled while a trace commitment's other host work
        // holds the shared pool, where a parallel iterator started here would
        // wait its turn. A few threads of this call's own fill disjoint row
        // ranges instead, each through its own scratch.
        let tasks_per_thread = destination
            .len()
            .div_ceil(ROWS_PER_TASK)
            .div_ceil(PRODUCER_THREADS)
            .max(1);
        let rows_per_thread = checked::product([tasks_per_thread, ROWS_PER_TASK])
            .ok_or_else(|| AkitaMetalError::Shape("packed K16 producer extent overflows".into()))?;
        std::thread::scope(|scope| {
            let produce = &produce;
            let workers: Vec<_> = destination
                .chunks_mut(rows_per_thread)
                .enumerate()
                .map(|(part, rows)| {
                    scope.spawn(move || {
                        let mut scratch = vec![[0; 4]; ROWS_PER_TASK];
                        let first_task =
                            checked::product([part, tasks_per_thread]).ok_or_else(|| {
                                AkitaMetalError::Shape("packed K16 task index overflows".into())
                            })?;
                        for (offset, task) in rows.chunks_mut(ROWS_PER_TASK).enumerate() {
                            let index = checked::sum([first_task, offset]).ok_or_else(|| {
                                AkitaMetalError::Shape("packed K16 task index overflows".into())
                            })?;
                            produce(&mut scratch, (index, task))?;
                        }
                        Ok::<_, AkitaMetalError>(())
                    })
                })
                .collect();
            workers.into_iter().try_for_each(|worker| {
                worker
                    .join()
                    .map_err(|_| AkitaMetalError::Shape("packed K16 producer panicked".into()))?
            })
        })?;
        // SAFETY: the completed loop covers every row and writes all four words
        // from initialized scratch (or the empty dummy above). An error returns
        // before this point. No GPU work has been submitted.
        let rows = unsafe { rows.assume_init()? };
        let descriptors = DeviceBuffer::from_slice(
            metal.device(),
            &columns
                .iter()
                .map(|column| column.encoded)
                .collect::<Vec<_>>(),
        )?;
        let sources = (0..columns.len())
            .map(|column| SourceLayout {
                hot_offset: column,
                hot_stride: columns.len(),
                chunks: stored_rows,
                fields,
            })
            .collect();
        Ok(Self {
            rows,
            descriptors,
            sources,
        })
    }
}
