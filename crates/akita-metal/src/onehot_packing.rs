//! Base-field coefficient packing over retained K16/D512 and K256/D128/D256/D512 trace selectors.

use std::time::Duration;

use akita_error::checked;
use bytemuck::{Pod, Zeroable};
use jolt_field::Prime128Offset6A23801F as F;
use jolt_metal::runtime::{Batch, Binding, DeviceBuffer, Grid};

use crate::library::Instance;
use crate::onehot::{to_u32, to_u64, OneHotSources};
use crate::{AkitaMetal, AkitaMetalError};

const D: usize = 512;
// Each unsigned radix-16 atomic sum is at most 32768 * 65535 < i32::MAX.
const ROWS_PER_PARTIAL: usize = 32768;
const BUCKETS: &str = "akita_k256_packing_partials_fp128";
const REDUCE: &str = "akita_k256_packing_reduce_fp128";
const TILE: usize = 1024;
const THREADS: usize = 256;
const MAX_BUFFER_BYTES: usize = 64 << 20;
const GATHER: &str = "akita_onehot_packing_gather_fp128";
const COMBINE: &str = "akita_onehot_packing_combine_fp128";
const BIN_WEIGHTS: &str = "akita_onehot_packing_weights_fp128";
const BIN_GATHER: &str = "akita_onehot_packing_bins_fp128";
const BIN_COMBINE: &str = "akita_onehot_packing_bins_combine_fp128";
const GATHER_NATIVE: &str = "akita_onehot_packing_native_gather_fp128";
const BIN_GATHER_NATIVE: &str = "akita_onehot_packing_native_bins_fp128";
const BIN_SUBRING: usize = 128;
const BIN_STRIDE: usize = 4;

pub(crate) fn instances() -> Vec<Instance> {
    let mut instances: Vec<_> = [
        ("akita_k256_packing_partials", BUCKETS),
        ("akita_k256_packing_reduce", REDUCE),
        ("akita_onehot_packing_gather", GATHER),
        ("akita_onehot_packing_combine", COMBINE),
        ("akita_onehot_packing_weights", BIN_WEIGHTS),
        ("akita_onehot_packing_bins", BIN_GATHER),
        ("akita_onehot_packing_bins_combine", BIN_COMBINE),
    ]
    .into_iter()
    .map(|(template, host)| Instance {
        template,
        args: if matches!(host, GATHER | BIN_GATHER) {
            format!("{}u, false", F::C)
        } else {
            format!("{}u", F::C)
        },
        host_name: host.into(),
    })
    .collect();
    for (template, host) in [
        ("akita_onehot_packing_gather", GATHER_NATIVE),
        ("akita_onehot_packing_bins", BIN_GATHER_NATIVE),
    ] {
        instances.push(Instance {
            template,
            args: format!("{}u, true", F::C),
            host_name: host.into(),
        });
    }
    instances
}

/// Output order is column / block / subring coefficient. The caller owns the
/// prepared opening point and supplies its canonical position/packing weights.
#[derive(Clone, Copy, Debug)]
pub struct OneHotPackingShape {
    pub one_hot_k: usize,
    pub ring_dimension: usize,
    pub num_positions: usize,
    pub blocks_per_column: usize,
    pub num_columns: usize,
    pub subring_dimension: usize,
}

impl OneHotPackingShape {
    /// Arithmetic and memory admission, without allocations or GPU work.
    pub fn is_supported(self) -> bool {
        let k256 = self.one_hot_k == 256;
        let rows = checked::product([self.num_positions, self.ring_dimension])
            .and_then(|fields| checked::exact_div(fields, self.one_hot_k));
        matches!(
            (self.one_hot_k, self.ring_dimension),
            (16, 512) | (256, 128 | 256 | 512)
        ) && self.num_positions.is_power_of_two()
            && u32::try_from(self.num_positions).is_ok()
            && self.blocks_per_column > 0
            && u32::try_from(self.blocks_per_column).is_ok()
            && (1..=64).contains(&self.num_columns)
            && self.subring_dimension.is_power_of_two()
            && self.subring_dimension <= self.ring_dimension
            && (!k256 || self.subring_dimension <= 256)
            && [
                if k256 {
                    checked::exact_div(self.ring_dimension, self.subring_dimension)
                        .and_then(|stride| checked::product([self.num_positions, stride]))
                } else {
                    Some(self.num_positions)
                },
                if k256 {
                    rows.and_then(|rows| {
                        checked::product([
                            self.num_columns,
                            rows.div_ceil(ROWS_PER_PARTIAL),
                            self.subring_dimension,
                        ])
                    })
                } else {
                    checked::product([self.num_columns, self.num_positions.div_ceil(TILE), D])
                },
                checked::product([
                    self.num_columns,
                    self.blocks_per_column,
                    self.subring_dimension,
                ]),
            ]
            .into_iter()
            .all(|len| {
                len.and_then(|len| len.checked_mul(size_of::<F>()))
                    .is_some_and(|bytes| bytes <= MAX_BUFFER_BYTES)
            })
    }
}

impl OneHotPackingShape {
    // Both kernels use this exact checked source/window and output ordering.
    fn window(
        self,
        sources: OneHotSources<'_>,
        first_block: usize,
        next_block: usize,
    ) -> Result<PackingWindow, AkitaMetalError> {
        let fields = checked::product([sources.logical_rows(), sources.one_hot_k()])
            .ok_or_else(|| shape_error("packing source extent overflows"))?;
        let rings = checked::exact_div(fields, self.ring_dimension)
            .ok_or_else(|| shape_error("packing sources require whole rings"))?;
        let blocks = rings.div_ceil(self.num_positions);
        let end = first_block
            .checked_add(blocks)
            .ok_or_else(|| shape_error("packing window end overflows"))?;
        if first_block != next_block
            || blocks == 0
            || end > self.blocks_per_column
            || sources.one_hot_k() != self.one_hot_k
            || sources.num_columns() != self.num_columns
            || sources.stored_rows() > sources.logical_rows()
            || (!rings.is_multiple_of(self.num_positions) && end != self.blocks_per_column)
        {
            return Err(shape_error("packing source window disagrees with geometry"));
        }
        let base_params = PackingParams {
            prefix_rows: to_u64(sources.stored_rows())?,
            positions: to_u32(self.num_positions)?,
            columns: to_u32(self.num_columns)?,
            blocks_per_column: to_u32(self.blocks_per_column)?,
            subring: to_u32(self.subring_dimension)?,
            tiles: to_u32(if self.one_hot_k == 256 {
                checked::product([self.num_positions, self.ring_dimension])
                    .and_then(|fields| checked::exact_div(fields, 256))
                    .ok_or_else(|| shape_error("packing rows overflow"))?
                    .div_ceil(ROWS_PER_PARTIAL)
            } else {
                self.num_positions.div_ceil(TILE)
            })?,
            local_block: 0,
            output_block: 0,
            logical_rings: to_u32(rings)?,
            ring_dimension: to_u32(self.ring_dimension)?,
            padding: 0,
        };
        // Binding borrows include inline values until command completion.
        let params = (0..blocks)
            .map(|block| {
                Ok(PackingParams {
                    local_block: to_u32(block)?,
                    output_block: to_u32(
                        first_block
                            .checked_add(block)
                            .ok_or_else(|| shape_error("packing output block overflows"))?,
                    )?,
                    ..base_params
                })
            })
            .collect::<Result<Vec<_>, AkitaMetalError>>()?;
        Ok(PackingWindow { params, end })
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct PackingParams {
    prefix_rows: u64,
    positions: u32,
    columns: u32,
    blocks_per_column: u32,
    subring: u32,
    tiles: u32,
    local_block: u32,
    output_block: u32,
    logical_rings: u32,
    ring_dimension: u32,
    padding: u32,
}

struct PackingWindow {
    params: Vec<PackingParams>,
    end: usize,
}

/// One bounded block of tile partials, reused across consecutive windows.
/// Source buffers remain borrowed so later opening operations can reuse them.
pub struct OneHotPackingWorkspace<'a> {
    metal: &'a AkitaMetal,
    shape: OneHotPackingShape,
    positions: DeviceBuffer<F>,
    packing: DeviceBuffer<F>,
    combined: Option<DeviceBuffer<F>>,
    prepared: bool,
    partials: DeviceBuffer<F>,
    output: DeviceBuffer<F>,
    gather_len: usize,
    combine_len: usize,
    next_block: usize,
}

impl<'a> OneHotPackingWorkspace<'a> {
    pub fn new(
        metal: &'a AkitaMetal,
        shape: OneHotPackingShape,
        position_weights: &[F],
        packing_weights: &[F],
    ) -> Result<Self, AkitaMetalError> {
        if !shape.is_supported()
            || position_weights.len() != shape.num_positions
            || checked::product([packing_weights.len(), shape.subring_dimension])
                != Some(shape.ring_dimension)
        {
            return Err(shape_error("unsupported coefficient-packing geometry"));
        }
        // The bounded four-bin route is selected before either route's
        // private buffers. Unsupported tables/resources retain ordinary packing;
        // pipeline lookup and allocation failures remain real errors.
        let k256 = shape.one_hot_k == 256;
        let stride = packing_weights.len();
        let combined_len = checked::product([shape.num_positions, stride]);
        let mut bins = !k256
            && shape.subring_dimension == BIN_SUBRING
            && combined_len
                .and_then(|len| len.checked_mul(size_of::<F>()))
                .is_some_and(|bytes| bytes <= MAX_BUFFER_BYTES);
        if bins {
            for name in [BIN_WEIGHTS, BIN_GATHER, BIN_COMBINE] {
                let pipeline = metal.pipeline(name)?;
                if pipeline.max_total_threads_per_threadgroup() < THREADS
                    || pipeline.static_threadgroup_memory_length()
                        > metal.device().limits().max_threadgroup_memory_length
                {
                    bins = false;
                    break;
                }
            }
        }
        if !bins {
            for name in if k256 {
                [BIN_WEIGHTS, BUCKETS, REDUCE].as_slice()
            } else {
                [GATHER, COMBINE].as_slice()
            } {
                let pipeline = metal.pipeline(name)?;
                if pipeline.max_total_threads_per_threadgroup() < THREADS
                    || pipeline.static_threadgroup_memory_length()
                        > metal.device().limits().max_threadgroup_memory_length
                {
                    return Err(shape_error("unsupported coefficient-packing resources"));
                }
            }
        }
        let tiles = if k256 {
            checked::product([shape.num_positions, shape.ring_dimension])
                .and_then(|fields| checked::exact_div(fields, 256))
                .ok_or_else(|| shape_error("packing rows overflow"))?
                .div_ceil(ROWS_PER_PARTIAL)
        } else {
            shape.num_positions.div_ceil(TILE)
        };
        let partial_len = checked::product([
            shape.num_columns,
            tiles,
            if bins || k256 {
                shape.subring_dimension
            } else {
                D
            },
        ])
        .ok_or_else(|| shape_error("packing partial size overflows"))?;
        let combine_len = checked::product([shape.num_columns, shape.subring_dimension])
            .ok_or_else(|| shape_error("packing block size overflows"))?;
        let output_len = checked::product([combine_len, shape.blocks_per_column])
            .ok_or_else(|| shape_error("packing output size overflows"))?;
        let combined = if bins || k256 {
            Some(DeviceBuffer::zeroed(
                metal.device(),
                combined_len.ok_or_else(|| shape_error("combined weight size overflows"))?,
            )?)
        } else {
            None
        };
        let gather_len = if k256 {
            checked::product([shape.num_columns, tiles, THREADS])
                .ok_or_else(|| shape_error("packing bucket grid overflows"))?
        } else if bins {
            checked::exact_div(partial_len, BIN_STRIDE)
                .ok_or_else(|| shape_error("binned gather size is not exact"))?
        } else {
            partial_len
        };
        Ok(Self {
            metal,
            shape,
            positions: DeviceBuffer::from_slice(metal.device(), position_weights)?,
            packing: DeviceBuffer::from_slice(metal.device(), packing_weights)?,
            combined,
            prepared: false,
            partials: DeviceBuffer::zeroed(metal.device(), partial_len)?,
            output: DeviceBuffer::zeroed(metal.device(), output_len)?,
            gather_len,
            combine_len,
            next_block: 0,
        })
    }

    /// Writes the next window's block partials. Missing stored rows contribute
    /// zero, and unvisited trailing logical blocks keep their initialized zero.
    pub fn accumulate<'s>(
        &mut self,
        sources: impl Into<OneHotSources<'s>>,
        first_block: usize,
    ) -> Result<Duration, AkitaMetalError> {
        let sources = sources.into();
        let window = self.shape.window(sources, first_block, self.next_block)?;
        let _span = tracing::info_span!(
            "metal_trace_packing_kernel",
            algorithm = if self.shape.one_hot_k == 256 {
                "k256_buckets"
            } else if self.combined.is_some() {
                "four_bins"
            } else {
                "coefficient"
            },
            first_block,
            window_blocks = window.params.len(),
            positions = self.shape.num_positions,
            columns = self.shape.num_columns,
            subring = self.shape.subring_dimension,
            prepare_weights = self.combined.is_some() && !self.prepared,
        )
        .entered();
        let weight_shape = [
            to_u32(self.shape.num_positions)?,
            to_u32(self.packing.len())?,
        ];
        let mut batch = Batch::new(self.metal.device())?;
        if let Some(combined) = &self.combined {
            if !self.prepared {
                // SAFETY: stride lanes per position fully initialize combined.
                // Canonical input weights cover every load; all readers follow
                // this complete writer in the same tracked compute encoder.
                unsafe {
                    batch.dispatch_unchecked(
                        self.metal.pipeline(BIN_WEIGHTS)?,
                        &[
                            Binding::buffer(&self.positions),
                            Binding::buffer(&self.packing),
                            Binding::buffer(combined),
                            Binding::value(&weight_shape),
                        ],
                        Grid::linear(combined.len(), THREADS),
                    )?;
                }
            }
        }
        for params in &window.params {
            if let Some(masks) = sources.zero_masks() {
                let weights = self
                    .combined
                    .as_ref()
                    .ok_or_else(|| shape_error("K256 packing weights unavailable"))?;
                // SAFETY: each tile writes every bucket before reduction. At
                // most 32768 unsigned 16-bit values enter an atomic digit;
                // prefix and half-ring guards bound every source/weight read.
                unsafe {
                    batch.dispatch_unchecked(
                        self.metal.pipeline(BUCKETS)?,
                        &[
                            sources.binding(),
                            Binding::buffer(weights),
                            Binding::buffer(&self.partials),
                            Binding::buffer(masks),
                            Binding::value(params),
                        ],
                        Grid::linear(self.gather_len, THREADS),
                    )?;
                    batch.dispatch_unchecked(
                        self.metal.pipeline(REDUCE)?,
                        &[
                            Binding::buffer(&self.partials),
                            Binding::buffer(&self.output),
                            Binding::value(params),
                        ],
                        Grid::linear(self.combine_len, THREADS),
                    )?;
                }
                continue;
            }
            let (gather, combine, weights) = match &self.combined {
                Some(combined) => (BIN_GATHER, BIN_COMBINE, combined),
                None => (GATHER, COMBINE, &self.positions),
            };
            let gather = if matches!(sources, OneHotSources::NativeK16(_)) {
                if self.combined.is_some() {
                    BIN_GATHER_NATIVE
                } else {
                    GATHER_NATIVE
                }
            } else {
                gather
            };
            // SAFETY: shared checked row-major window bounds guard every load.
            // Each gather fully writes its disjoint coefficient or four-bin
            // tile; the following combine reads only that complete footprint.
            // All inline params and input buffers live through the single wait.
            unsafe {
                batch.dispatch_unchecked(
                    self.metal.pipeline(gather)?,
                    &[
                        sources.binding(),
                        Binding::buffer(weights),
                        Binding::buffer(&self.partials),
                        Binding::value(params),
                        sources.metadata(),
                    ],
                    Grid::linear(self.gather_len, THREADS),
                )?;
                if self.combined.is_some() {
                    batch.dispatch_unchecked(
                        self.metal.pipeline(combine)?,
                        &[
                            Binding::buffer(&self.partials),
                            Binding::buffer(&self.output),
                            Binding::value(params),
                        ],
                        Grid::linear(self.combine_len, THREADS),
                    )?;
                } else {
                    batch.dispatch_unchecked(
                        self.metal.pipeline(combine)?,
                        &[
                            Binding::buffer(&self.partials),
                            Binding::buffer(&self.packing),
                            Binding::buffer(&self.output),
                            Binding::value(params),
                        ],
                        Grid::linear(self.combine_len, THREADS),
                    )?;
                }
            }
        }
        let duration = batch.commit_and_wait()?;
        self.next_block = window.end;
        self.prepared = true;
        Ok(duration)
    }

    pub fn read(&mut self) -> Result<Vec<F>, AkitaMetalError> {
        Ok(self.output.read()?.to_vec())
    }
}

fn shape_error(message: &str) -> AkitaMetalError {
    AkitaMetalError::Shape(message.into())
}
