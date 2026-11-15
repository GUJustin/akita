//! Integer root folding of K16/D512 and K256/D128/D256/D512 sources by sparse ring challenges.

use std::{ops::Range, time::Duration};

use akita_error::checked;
use bytemuck::{Pod, Zeroable};
use jolt_metal::runtime::{Batch, Binding, DeviceBuffer, Grid};
#[cfg(feature = "parallel")]
use rayon::prelude::*;

use crate::onehot::{to_u32, to_u64, OneHotSources};
use crate::{AkitaMetal, AkitaMetalError};

/// Borrowed terms of a degree-selected challenge polynomial. Repeated positions
/// add their coefficients; sampler-family validation stays with the caller.
#[derive(Clone, Copy, Debug)]
pub struct OneHotFoldChallenge<'a> {
    pub positions: &'a [u32],
    pub coefficients: &'a [i8],
}

pub(crate) const FOLD: &str = "akita_k16_sparse_fold";
pub(crate) const FOLD_NATIVE: &str = "akita_k16_native_sparse_fold";
pub(crate) const FOLD_K256: &str = "akita_k256_sparse_fold";
const THREADS: usize = 256;
/// Output coefficients one worker copies out of the device buffer at a time.
#[cfg(feature = "parallel")]
const COPY_TILE: usize = 1 << 18;

/// Logical geometry shared by every column; chunk ranges partition its blocks.
#[derive(Clone, Copy, Debug)]
pub struct OneHotFoldShape {
    pub one_hot_k: usize,
    pub ring_dimension: usize,
    pub num_positions: usize,
    pub blocks_per_column: usize,
    pub num_columns: usize,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct FoldParams {
    prefix_rows: u64,
    positions: u32,
    columns: u32,
    blocks_per_column: u32,
    first_block: u32,
    chunks: u32,
    ring_dimension: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct SparseTerm {
    position: u16,
    coefficient: i16,
}

/// Owns one compressed integer output, reused across consecutive trace windows.
/// Challenges are sparse degree-selected rings in column/block order, without an
/// embedding restriction. Output is position/chunk/coefficient.
pub struct OneHotFoldWorkspace<'a> {
    metal: &'a AkitaMetal,
    shape: OneHotFoldShape,
    ranges: Vec<Range<usize>>,
    terms: DeviceBuffer<SparseTerm>,
    offsets: DeviceBuffer<u32>,
    output: DeviceBuffer<i32>,
    next_block: usize,
}

impl<'a> OneHotFoldWorkspace<'a> {
    pub fn new(
        metal: &'a AkitaMetal,
        shape: OneHotFoldShape,
        challenges: &[OneHotFoldChallenge<'_>],
        chunk_ranges: &[Range<usize>],
    ) -> Result<Self, AkitaMetalError> {
        let OneHotFoldShape {
            one_hot_k,
            ring_dimension,
            num_positions,
            blocks_per_column,
            num_columns,
        } = shape;
        let count = checked::product([num_columns, blocks_per_column])
            .ok_or_else(|| AkitaMetalError::Shape("fold challenge count overflows".into()))?;
        if !matches!(
            (one_hot_k, ring_dimension),
            (16, 512) | (256, 128 | 256 | 512)
        ) || checked::product([num_positions, ring_dimension])
            .and_then(|fields| checked::exact_div(fields, one_hot_k))
            .is_none_or(|rows| rows == 0)
            || num_positions == 0
            || blocks_per_column == 0
            || !(1..=64).contains(&num_columns)
            || count >= 1 << 26
            || count != challenges.len()
            || chunk_ranges.is_empty()
        {
            return Err(AkitaMetalError::Shape(
                "invalid sparse fold geometry".into(),
            ));
        }
        let mut terms = Vec::new();
        let mut offsets = Vec::with_capacity(challenges.len().saturating_add(1));
        offsets.push(0);
        for challenge in challenges {
            if challenge.positions.len() != challenge.coefficients.len()
                || challenge
                    .positions
                    .iter()
                    .any(|&position| position >= ring_dimension as u32)
            {
                return Err(AkitaMetalError::Shape(
                    "invalid sparse challenge terms".into(),
                ));
            }
            for (&position, &coefficient) in challenge.positions.iter().zip(challenge.coefficients)
            {
                terms.push(SparseTerm {
                    position: u16::try_from(position).map_err(|_| {
                        AkitaMetalError::Shape("challenge index exceeds u16".into())
                    })?,
                    coefficient: i16::from(coefficient),
                });
            }
            offsets.push(to_u32(terms.len())?);
        }
        let mut end = 0;
        for range in chunk_ranges {
            if range.start != end || range.start > range.end || range.end > blocks_per_column {
                return Err(AkitaMetalError::Shape(
                    "fold chunks must partition the blocks".into(),
                ));
            }
            end = range.end;
            // Each challenge coefficient can contribute at most once to a
            // fixed output coefficient: one-hot row exponents are distinct.
            let bound = challenges
                .iter()
                .enumerate()
                .filter(|(index, _)| {
                    index
                        .checked_rem(blocks_per_column)
                        .is_some_and(|block| range.contains(&block))
                })
                .flat_map(|(_, challenge)| challenge.coefficients)
                .try_fold(0u32, |sum, value| {
                    sum.checked_add(u32::from(value.unsigned_abs()))
                });
            if bound.is_none_or(|value| value > i32::MAX as u32) {
                return Err(AkitaMetalError::Shape(
                    "fold coefficients exceed i32 accumulation".into(),
                ));
            }
        }
        if end != blocks_per_column {
            return Err(AkitaMetalError::Shape(
                "fold chunks omit logical blocks".into(),
            ));
        }
        let len = checked::product([num_positions, chunk_ranges.len(), ring_dimension])
            .ok_or_else(|| AkitaMetalError::Shape("fold output size overflows".into()))?;
        to_u32(len)?;
        to_u32(num_positions)?;
        to_u32(blocks_per_column)?;
        to_u32(chunk_ranges.len())?;
        let pipeline = metal.pipeline(if one_hot_k == 16 { FOLD } else { FOLD_K256 })?;
        if pipeline.thread_execution_width() != 32
            || pipeline.max_total_threads_per_threadgroup() < THREADS
            || pipeline.static_threadgroup_memory_length()
                > metal.device().limits().max_threadgroup_memory_length
        {
            return Err(AkitaMetalError::Shape(
                "root fold requires SIMD32, 256 threads and supported scratch".into(),
            ));
        }
        Ok(Self {
            metal,
            shape,
            ranges: chunk_ranges.to_vec(),
            terms: DeviceBuffer::from_slice(metal.device(), &terms)?,
            offsets: DeviceBuffer::from_slice(metal.device(), &offsets)?,
            output: DeviceBuffer::zeroed(metal.device(), len)?,
            next_block: 0,
        })
    }

    /// Adds the next whole-block window, whose stored suffix may be omitted.
    /// Consecutive windows prevent double counting and preserve the checked
    /// integer bound. The final window may contain an incomplete block.
    pub fn accumulate<'s>(
        &mut self,
        sources: impl Into<OneHotSources<'s>>,
        first_block: usize,
    ) -> Result<Duration, AkitaMetalError> {
        let sources = sources.into();
        let fields = checked::product([sources.logical_rows(), sources.one_hot_k()])
            .ok_or_else(|| AkitaMetalError::Shape("fold source size overflows".into()))?;
        let rings = checked::exact_div(fields, self.shape.ring_dimension)
            .ok_or_else(|| AkitaMetalError::Shape("fold sources require whole rings".into()))?;
        let blocks = checked::div_ceil(rings, self.shape.num_positions)
            .ok_or_else(|| AkitaMetalError::Shape("fold window size overflows".into()))?;
        let end = checked::sum([first_block, blocks])
            .ok_or_else(|| AkitaMetalError::Shape("fold window end overflows".into()))?;
        if first_block != self.next_block
            || end > self.shape.blocks_per_column
            || blocks == 0
            || sources.one_hot_k() != self.shape.one_hot_k
            || sources.num_columns() != self.shape.num_columns
            || sources.stored_rows() > sources.logical_rows()
            || (!rings.is_multiple_of(self.shape.num_positions)
                && end != self.shape.blocks_per_column)
        {
            return Err(AkitaMetalError::Shape(
                "fold source window disagrees with geometry".into(),
            ));
        }
        let ranges = self
            .ranges
            .iter()
            .map(|range| {
                let start = range.start.max(first_block).min(end);
                let end = range.end.min(end).max(start);
                Ok([to_u32(start)?, to_u32(end)?])
            })
            .collect::<Result<Vec<_>, AkitaMetalError>>()?;
        let params = FoldParams {
            prefix_rows: to_u64(sources.stored_rows())?,
            positions: to_u32(self.shape.num_positions)?,
            columns: to_u32(self.shape.num_columns)?,
            blocks_per_column: to_u32(self.shape.blocks_per_column)?,
            first_block: to_u32(first_block)?,
            chunks: to_u32(self.ranges.len())?,
            ring_dimension: to_u32(self.shape.ring_dimension)?,
        };
        let grid = checked::product([self.shape.num_positions, self.ranges.len(), THREADS])
            .ok_or_else(|| AkitaMetalError::Shape("fold grid size overflows".into()))?;
        let device_ranges = DeviceBuffer::from_slice(self.metal.device(), &ranges)?;
        let (pipeline, zero_masks) = match sources.one_hot_k() {
            16 => (
                if matches!(sources, OneHotSources::NativeK16(_)) {
                    FOLD_NATIVE
                } else {
                    FOLD
                },
                None,
            ),
            256 => (
                FOLD_K256,
                Some(sources.zero_masks().ok_or_else(|| {
                    AkitaMetalError::Shape("K256 fold requires zero-selection masks".into())
                })?),
            ),
            _ => return Err(AkitaMetalError::Shape("unsupported fold source K".into())),
        };
        let mut bindings = vec![
            sources.binding(),
            Binding::buffer(&self.terms),
            Binding::buffer(&self.output),
            Binding::value(&params),
            Binding::buffer(&device_ranges),
            Binding::buffer(&self.offsets),
        ];
        if let Some(masks) = zero_masks {
            bindings.push(Binding::buffer(masks));
        } else {
            bindings.push(sources.metadata());
        }
        let mut batch = Batch::new(self.metal.device())?;
        // SAFETY: each group owns one position/chunk pair and writes exactly
        // ring_dimension coefficients. Prefix checks guard selectors and K256 masks.
        // Constructor bounds cover every signed partial sum. Consecutive
        // completed windows preserve that bound without double counting.
        unsafe {
            batch.dispatch_unchecked(
                self.metal.pipeline(pipeline)?,
                &bindings,
                Grid::linear(grid, THREADS),
            )?;
        }
        let duration = batch.commit_and_wait()?;
        self.next_block = end;
        Ok(duration)
    }

    pub fn read(&mut self) -> Result<Vec<i32>, AkitaMetalError> {
        let values = self.output.read()?;
        #[cfg(feature = "parallel")]
        if values.len() >= 2 * COPY_TILE {
            let mut copy = Vec::with_capacity(values.len());
            copy.spare_capacity_mut()
                .par_chunks_mut(COPY_TILE)
                .zip(values.par_chunks(COPY_TILE))
                .for_each(|(slots, tile)| {
                    let _ = slots.write_copy_of_slice(tile);
                });
            // SAFETY: the capacity holds `values.len()` slots and the tiles
            // above wrote every one of them.
            unsafe { copy.set_len(values.len()) };
            return Ok(copy);
        }
        Ok(values.to_vec())
    }
}
