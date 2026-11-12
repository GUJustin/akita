//! Bounded K256 radix26 panels over a borrowed raw setup key.
//!
//! D128 uses the donor four-position/32-task schedule with the canonical rank4
//! setup; D256 uses two positions and one task per SIMD, with a capability-only
//! 32-task/1024-thread to 16-task/512-thread fallback. D512 retains the
//! one-position/16-task schedule. All share the
//! current field reduction and explicit committed-zero source representation.
use std::time::Duration;

use akita_error::checked;
use bytemuck::{Pod, Zeroable};
use jolt_field::Prime128Offset6A23801F as F;
use jolt_metal::runtime::{Batch, Binding, DeviceBuffer, Grid, Pipeline};

use crate::library::Instance;
use crate::onehot::{to_u32, to_u64, DeviceK256Sources, Geometry, OneHotCommitShape};
use crate::{AkitaMetal, AkitaMetalError};

const PARTS: usize = 16;
const SHARED_BYTES: usize = 512 * 5 * size_of::<u32>();
const COMMIT_D512: &str = "akita_k256_panel_radix26_fp128";
const COMMIT_D128: &str = "akita_k256_panel_d128_radix26_fp128";
const COMMIT_D256_32: &str = "akita_k256_panel_d256_radix26_32_fp128";
const COMMIT_D256_16: &str = "akita_k256_panel_d256_radix26_16_fp128";
const REDUCE: &str = "akita_k256_panel_reduce_fp128";

pub(crate) fn instances() -> Vec<Instance> {
    let mut instances = [
        ("akita_k256_panel_radix26", COMMIT_D512),
        ("akita_k256_panel_d128_radix26", COMMIT_D128),
        ("akita_k256_panel_reduce", REDUCE),
    ]
    .into_iter()
    .map(|(template, host)| Instance {
        template,
        args: format!("{}u", F::C),
        host_name: host.into(),
    })
    .collect::<Vec<_>>();
    instances.extend(
        [(32, COMMIT_D256_32), (16, COMMIT_D256_16)].map(|(tasks, host)| Instance {
            template: "akita_k256_panel_d256_radix26",
            args: format!("{}u, {tasks}u", F::C),
            host_name: host.into(),
        }),
    );
    instances
}

/// Arithmetic admission only; runtime resource admission precedes allocation.
pub fn supports_shape(ring_dimension: usize, shape: OneHotCommitShape) -> bool {
    Geometry::new(shape).is_ok_and(|geometry| {
        matches!(
            (ring_dimension, geometry.rows),
            (128, 4) | (256, 2) | (512, 1)
        ) && geometry.digits == 1
            && geometry.positions >= 64
    })
}

/// A checked degree view into the caller's existing raw-key device allocation.
/// No transform or second key upload is performed.
pub struct RawDeviceOneHotPanelKey<'a> {
    coefficients: &'a DeviceBuffer<F>,
    ring_dimension: usize,
}

impl<'a> RawDeviceOneHotPanelKey<'a> {
    pub fn new(
        coefficients: &'a DeviceBuffer<F>,
        ring_dimension: usize,
    ) -> Result<Self, AkitaMetalError> {
        if !matches!(ring_dimension, 128 | 256 | 512)
            || coefficients.is_empty()
            || !coefficients.len().is_multiple_of(ring_dimension)
        {
            return Err(AkitaMetalError::Shape(
                "panel key needs complete supported rings".into(),
            ));
        }
        Ok(Self {
            coefficients,
            ring_dimension,
        })
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct PanelParams {
    prefix_rows: u64,
    positions: u32,
    columns: u32,
    blocks: u32,
    streams: u32,
    output_coefficients: u32,
    rank: u32,
}
const _: () = assert!(size_of::<PanelParams>() == 32);

/// Window-local sixteen field partials and column/block/A-row/coefficient output.
/// Allocation reuse does not cache a commitment or source identity.
pub struct OneHotPanelWorkspace<'a> {
    metal: &'a AkitaMetal,
    out: Option<DeviceBuffer<F>>,
    partials: Option<DeviceBuffer<F>>,
    tasks_per_group: usize,
}

impl<'a> OneHotPanelWorkspace<'a> {
    pub fn new(metal: &'a AkitaMetal) -> Self {
        Self {
            metal,
            out: None,
            partials: None,
            tasks_per_group: 0,
        }
    }

    /// Task count selected by the last successful commitment, or zero before one.
    #[must_use]
    pub const fn tasks_per_group(&self) -> usize {
        self.tasks_per_group
    }

    /// Unsupported geometry/resources decline before allocation or dispatch.
    /// Malformed extents, allocation errors and command failures propagate.
    pub fn try_commit(
        &mut self,
        matrix: &RawDeviceOneHotPanelKey<'_>,
        sources: &DeviceK256Sources,
        shape: OneHotCommitShape,
    ) -> Result<Option<(&mut DeviceBuffer<F>, Duration)>, AkitaMetalError> {
        let geometry = Geometry::new(shape)?;
        let degree = matrix.ring_dimension;
        if !supports_shape(degree, shape) {
            return Ok(None);
        }
        let (mut tasks_per_group, mut threads, bands, kernel) = match degree {
            128 => (32, 512, 1, COMMIT_D128),
            256 => (32, 1024, 1, COMMIT_D256_32),
            _ => (16, 512, 2, COMMIT_D512),
        };
        let supported = |pipeline: &Pipeline, threads| {
            pipeline.max_total_threads_per_threadgroup() >= threads
                && pipeline.thread_execution_width() == 32
                && pipeline.static_threadgroup_memory_length() >= SHARED_BYTES
                && pipeline.static_threadgroup_memory_length()
                    <= self.metal.device().limits().max_threadgroup_memory_length
        };
        let mut commit = self.metal.pipeline(kernel)?;
        if degree == 256 && !supported(commit, threads) {
            commit = self.metal.pipeline(COMMIT_D256_16)?;
            tasks_per_group = 16;
            threads = 512;
        }
        let rows_per_block = checked::product([geometry.positions, degree])
            .and_then(|fields| checked::exact_div(fields, 256))
            .ok_or_else(|| {
                AkitaMetalError::Shape("K256 block rows overflow or are fractional".into())
            })?;
        let logical_fields = checked::product([sources.logical_rows, 256])
            .ok_or_else(|| AkitaMetalError::Shape("K256 logical fields overflow".into()))?;
        if !logical_fields.is_multiple_of(degree) {
            return Err(AkitaMetalError::Shape(
                "K256 panels need complete logical rings".into(),
            ));
        }
        let blocks = sources.logical_rows.div_ceil(rows_per_block);
        let key_len = checked::product([geometry.rows, geometry.positions, degree])
            .ok_or_else(|| AkitaMetalError::Shape("panel key length overflows".into()))?;
        if matrix.coefficients.len() < key_len {
            return Err(AkitaMetalError::Shape(
                "panel key prefix is shorter than the plan".into(),
            ));
        }
        let tasks = checked::product([sources.num_columns, blocks])
            .ok_or_else(|| AkitaMetalError::Shape("panel task count overflows".into()))?;
        let len = checked::product([tasks, geometry.rows, degree])
            .ok_or_else(|| AkitaMetalError::Shape("panel output length overflows".into()))?;
        let partial_len = checked::product([len, PARTS])
            .ok_or_else(|| AkitaMetalError::Shape("panel partial length overflows".into()))?;
        let _ = to_u32(partial_len)?;
        let _ = checked::product([partial_len, size_of::<F>()])
            .ok_or_else(|| AkitaMetalError::Shape("panel partial bytes overflow".into()))?;
        let streams = tasks.div_ceil(tasks_per_group);
        let grid = checked::product([streams, PARTS, geometry.rows, bands, threads])
            .ok_or_else(|| AkitaMetalError::Shape("panel grid size overflows".into()))?;
        let _ = to_u32(grid)?;
        let params = PanelParams {
            prefix_rows: to_u64(sources.stored_rows)?,
            positions: to_u32(geometry.positions)?,
            columns: to_u32(sources.num_columns)?,
            blocks: to_u32(blocks)?,
            streams: to_u32(streams)?,
            output_coefficients: to_u32(len)?,
            rank: to_u32(geometry.rows)?,
        };
        let reduce = self.metal.pipeline(REDUCE)?;
        if !supported(commit, threads) || reduce.max_total_threads_per_threadgroup() < 256 {
            return Ok(None);
        }
        let device = self.metal.device();
        if self.out.as_ref().is_none_or(|out| out.len() != len) {
            self.out = Some(DeviceBuffer::zeroed(device, len)?);
        }
        if self
            .partials
            .as_ref()
            .is_none_or(|buffer| buffer.len() != partial_len)
        {
            self.partials = Some(DeviceBuffer::zeroed(device, partial_len)?);
        }
        let out = self
            .out
            .as_mut()
            .ok_or_else(|| AkitaMetalError::Shape("panel output unavailable".into()))?;
        if tasks == 0 {
            self.tasks_per_group = tasks_per_group;
            return Ok(Some((out, Duration::ZERO)));
        }
        let partials = self
            .partials
            .as_ref()
            .ok_or_else(|| AkitaMetalError::Shape("panel partials unavailable".into()))?;
        let mut batch = Batch::new(device)?;
        // SAFETY: grids cover all16 partials, rank rows and coefficients.
        // Rounded task slots never load/store source or output; all lanes reach
        // tile barriers. Each valid output, including absent suffixes, is fully
        // written before the same ordered batch performs its final reduction.
        unsafe {
            batch.dispatch_unchecked(
                commit,
                &[
                    Binding::buffer(matrix.coefficients),
                    Binding::buffer(&sources.hot),
                    Binding::buffer(partials),
                    Binding::value(&params),
                    Binding::buffer(&sources.zero_masks),
                ],
                Grid::linear(grid, threads),
            )?;
            batch.dispatch_unchecked(
                reduce,
                &[
                    Binding::buffer(partials),
                    Binding::buffer(out),
                    Binding::value(&params),
                ],
                Grid::linear(len, 256),
            )?;
        }
        let time = batch.commit_and_wait()?;
        self.tasks_per_group = tasks_per_group;
        Ok(Some((out, time)))
    }
}
