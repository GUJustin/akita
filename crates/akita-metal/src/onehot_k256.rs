//! Full-byte selectors with explicit committed-zero masks.

use std::mem::MaybeUninit;

use akita_error::checked;
use jolt_metal::runtime::DeviceBuffer;
#[cfg(feature = "parallel")]
use rayon::prelude::*;

use crate::{AkitaMetal, AkitaMetalError};

const PRODUCER_ROWS: usize = 8192;

/// Positive bytes, including 255, select that coefficient. Zero selects only
/// when the corresponding row-mask bit is set. Omitted suffix rows are absent.
pub struct DeviceK256Sources {
    pub(crate) hot: DeviceBuffer<u8>,
    pub(crate) zero_masks: DeviceBuffer<u64>,
    pub(crate) num_columns: usize,
    pub(crate) stored_rows: usize,
    pub(crate) logical_rows: usize,
}

struct ProducerScratch {
    selected: Vec<u8>,
    masks: Vec<u64>,
}
struct ProducerChunk<'a> {
    index: usize,
    hot: &'a mut [MaybeUninit<u8>],
    masks: &'a mut [MaybeUninit<u64>],
}

impl DeviceK256Sources {
    /// Fills bounded initialized scratch and publishes both device buffers only
    /// after every chunk succeeds. Calls may run concurrently and out of order.
    pub fn from_row_major_producer(
        metal: &AkitaMetal,
        columns: usize,
        stored_rows: usize,
        logical_rows: usize,
        fill: impl Fn(usize, &mut [u8], &mut [u64]) -> Result<(), AkitaMetalError> + Send + Sync,
    ) -> Result<Self, AkitaMetalError> {
        if !(1..=64).contains(&columns) || stored_rows > logical_rows {
            return Err(AkitaMetalError::Shape("invalid K256 source extent".into()));
        }
        let hot_len = checked::product([stored_rows, columns])
            .ok_or_else(|| AkitaMetalError::Shape("K256 selector size overflows".into()))?;
        let tile_bytes = checked::product([PRODUCER_ROWS, columns])
            .ok_or_else(|| AkitaMetalError::Shape("K256 producer size overflows".into()))?;
        let _span = tracing::info_span!("metal_onehot_source", one_hot_k = 256).entered();
        let allocation = tracing::info_span!(
            "metal_onehot_source_allocate",
            hot_len,
            mask_len = stored_rows
        )
        .entered();
        let mut hot = DeviceBuffer::<MaybeUninit<u8>>::uninit(metal.device(), hot_len)?;
        let mut zero_masks = DeviceBuffer::<MaybeUninit<u64>>::uninit(metal.device(), stored_rows)?;
        drop(allocation);
        let filling = tracing::info_span!("metal_onehot_source_fill").entered();
        let hot_slots = hot.write_uninit()?;
        let mask_slots = zero_masks.write_uninit()?;
        let scratch = || ProducerScratch {
            selected: vec![0u8; tile_bytes],
            masks: vec![0u64; PRODUCER_ROWS],
        };
        let produce =
            |scratch: &mut ProducerScratch,
             ProducerChunk { index, hot, masks }: ProducerChunk<'_>| {
                let first = checked::product([index, PRODUCER_ROWS])
                    .ok_or_else(|| AkitaMetalError::Shape("K256 source offset overflows".into()))?;
                let selected = scratch.selected.get_mut(..hot.len()).ok_or_else(|| {
                    AkitaMetalError::Shape("K256 selector scratch too short".into())
                })?;
                let source_masks = scratch
                    .masks
                    .get_mut(..masks.len())
                    .ok_or_else(|| AkitaMetalError::Shape("K256 mask scratch too short".into()))?;
                fill(first, selected, source_masks)?;
                for (out, value) in hot.iter_mut().zip(selected) {
                    let _ = out.write(*value);
                }
                for (out, value) in masks.iter_mut().zip(source_masks) {
                    let _ = out.write(*value);
                }
                Ok::<_, AkitaMetalError>(())
            };
        #[cfg(feature = "parallel")]
        hot_slots
            .par_chunks_mut(tile_bytes)
            .zip(mask_slots.par_chunks_mut(PRODUCER_ROWS))
            .enumerate()
            .map(|(index, (hot, masks))| ProducerChunk { index, hot, masks })
            .map_init(scratch, produce)
            .try_for_each(|result| result)?;
        #[cfg(not(feature = "parallel"))]
        {
            let mut scratch = scratch();
            for task in hot_slots
                .chunks_mut(tile_bytes)
                .zip(mask_slots.chunks_mut(PRODUCER_ROWS))
                .enumerate()
            {
                let (index, (hot, masks)) = task;
                produce(&mut scratch, ProducerChunk { index, hot, masks })?;
            }
        }
        drop(filling);
        // SAFETY: disjoint chunks cover both destinations exactly. Success means
        // every slot was written; parallel work has joined before publication.
        let (hot, zero_masks) = unsafe { (hot.assume_init()?, zero_masks.assume_init()?) };
        Ok(Self {
            hot,
            zero_masks,
            num_columns: columns,
            stored_rows,
            logical_rows,
        })
    }
}
