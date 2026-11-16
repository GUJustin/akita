//! Bounded source spectra and shared-key dots at the existing K16 parameters.

use std::mem::MaybeUninit;
use std::time::Duration;

use super::key::reconstruction_positions;
use super::{
    CommitLayout, CommitParams, DeviceOneHotNttKey, SourceParams, COMBINE, D, F,
    I32_LAZY_DOT_BATCH, MAX_BATCH_PARTS, Q128_RAW_PRIMES,
};
use crate::library::Instance;
use crate::onehot::{to_u32, OneHotCommitShape, OneHotSources};
use crate::{AkitaMetal, AkitaMetalError};
use akita_error::checked;
use jolt_metal::runtime::{Batch, BatchTimings, Binding, DeviceBuffer, Grid, TimestampSampling};
use jolt_metal::MetalError;

const SOURCE: &str = "akita_onehot_shared_source_fp128";
const SOURCE_NATIVE: &str = "akita_onehot_shared_native_source_fp128";
const DOT: &str = "akita_onehot_shared_dot_fp128";
const INVERSE: &str = "akita_onehot_shared_inverse_fp128";
const WORKSPACE_BYTES: usize = 256 << 20;
const OUTPUT_TILE: usize = 16;
const FREQUENCY_TILE: usize = 32;
const DOT_THREADS: usize = 512;
const SOURCE_THREADS: usize = 128;
const INVERSE_THREADS: usize = 256;

pub(super) fn instances() -> Vec<Instance> {
    Q128_RAW_PRIMES
        .first()
        .into_iter()
        .flat_map(|prime| {
            [
                Instance {
                    template: "akita_onehot_shared_source",
                    args: format!("{prime}u, false"),
                    host_name: SOURCE.into(),
                },
                Instance {
                    template: "akita_onehot_shared_source",
                    args: format!("{prime}u, true"),
                    host_name: SOURCE_NATIVE.into(),
                },
                Instance {
                    template: "akita_onehot_shared_dot",
                    args: format!("{prime}u, {I32_LAZY_DOT_BATCH}u"),
                    host_name: DOT.into(),
                },
                Instance {
                    template: "akita_onehot_shared_inverse",
                    args: format!("{}u, {prime}u", F::C),
                    host_name: INVERSE.into(),
                },
            ]
        })
        .collect()
}

/// Residue limbs the dot writes per output coefficient.
const RESIDUE_LIMBS: usize = 8;

/// Workspace bytes one output ring takes.
#[derive(Clone, Copy)]
struct RingBytes {
    /// In each reconstruction part of a batch: its spectra, residues and
    /// partial sums.
    per_part: usize,
    /// Once per commit: its output and its source-map entry.
    per_commit: usize,
}

impl RingBytes {
    fn new(reconstruction_positions: usize) -> Option<Self> {
        let limbs = checked::sum([reconstruction_positions, RESIDUE_LIMBS])?;
        let ring = checked::product([D, size_of::<F>()])?;
        Some(Self {
            per_part: checked::sum([checked::product([limbs, D, size_of::<u32>()])?, ring])?,
            per_commit: checked::sum([ring, size_of::<u32>()])?,
        })
    }
}

struct Buffers {
    // These never expose host reads. Each GPU consumer follows its writer in
    // the same batch. The source marks every ring-position cell in `occupied`
    // and writes spectra only for marked cells; the dot reads only those.
    spectra: DeviceBuffer<MaybeUninit<u32>>,
    occupied: DeviceBuffer<MaybeUninit<u8>>,
    residues: DeviceBuffer<MaybeUninit<u32>>,
    partials: DeviceBuffer<MaybeUninit<F>>,
    out: DeviceBuffer<F>,
}

/// Rank-one, single-digit K16 commitments with a bounded source-NTT workspace.
///
/// Uses the same key, prime, limb widths and reconstruction span as
/// [`super::OneHotNttWorkspace`]. All dispatches share one batch and one wait.
pub struct SharedKeyNttWorkspace<'a> {
    metal: &'a AkitaMetal,
    buffers: Option<Buffers>,
}

impl<'a> SharedKeyNttWorkspace<'a> {
    pub fn new(metal: &'a AkitaMetal) -> Self {
        Self {
            metal,
            buffers: None,
        }
    }

    /// Most output rings (source blocks times columns, at rank one) of one
    /// commit from `sources` sources that [`Self::try_commit`] admits. It
    /// declines a commit whose single reconstruction part exceeds the
    /// workspace, so a caller that windows its sources keeps a window at or
    /// below this.
    pub fn max_rings(sources: usize) -> usize {
        Q128_RAW_PRIMES
            .first()
            .and_then(|&modulus| RingBytes::new(reconstruction_positions(modulus)))
            .and_then(|bytes| {
                let metadata = checked::product([sources, size_of::<SourceParams>()])?;
                WORKSPACE_BYTES
                    .checked_sub(metadata)?
                    .checked_div(checked::sum([bytes.per_part, bytes.per_commit])?)
            })
            .unwrap_or(0)
    }

    /// Commits in the existing source/block/A-row/coefficient order.
    /// Returns `None` before GPU execution when valid geometry, reflected
    /// pipeline limits, or the bounded workspace do not support this path.
    /// Invalid inputs and allocation or execution errors remain errors.
    /// Explicit sampling changes encoder structure only for the requested mode.
    /// Unsupported sampling is an error before execution, not a silent downgrade.
    /// Raw intervals are diagnostic and may overlap; ordinary callers pass `None`.
    #[expect(
        clippy::arithmetic_side_effects,
        reason = "checked geometry and allocation extents bound dispatch products and batch differences"
    )]
    pub fn try_commit<'s>(
        &mut self,
        matrix: &DeviceOneHotNttKey,
        sources: impl Into<OneHotSources<'s>>,
        shape: OneHotCommitShape,
        sampling: Option<TimestampSampling>,
    ) -> Result<Option<(&mut DeviceBuffer<F>, BatchTimings)>, AkitaMetalError> {
        let sources = sources.into();
        let (layouts, source_name) = match sources {
            OneHotSources::K16(s) => (&s.sources, SOURCE),
            OneHotSources::NativeK16(s) => (&s.sources, SOURCE_NATIVE),
            OneHotSources::K256(_) => return Ok(None),
        };
        let layout = CommitLayout::new(matrix, layouts, shape)?;
        if layout.geometry.rows != 1 || layout.geometry.digits != 1 {
            return Ok(None);
        }
        if I32_LAZY_DOT_BATCH != 6 {
            return Err(AkitaMetalError::Shape(
                "shared key tile requires six positions".into(),
            ));
        }
        let source = self.metal.pipeline(source_name)?;
        let dot = self.metal.pipeline(DOT)?;
        let inverse = self.metal.pipeline(INVERSE)?;
        let combine = self.metal.pipeline(COMBINE)?;
        let device = self.metal.device();
        for (pipeline, threads) in [
            (source, SOURCE_THREADS),
            (dot, DOT_THREADS),
            (inverse, INVERSE_THREADS),
            (combine, INVERSE_THREADS),
        ] {
            if pipeline.thread_execution_width() != 32
                || pipeline.max_total_threads_per_threadgroup() < threads
                || pipeline.static_threadgroup_memory_length()
                    > device.limits().max_threadgroup_memory_length
            {
                return Ok(None);
            }
        }
        let spectrum_per_part =
            checked::product([layout.rings, matrix.reconstruction_positions, D])
                .ok_or_else(|| AkitaMetalError::Shape("source spectrum extent overflows".into()))?;
        let residue_per_part = checked::product([layout.rings, RESIDUE_LIMBS, D])
            .ok_or_else(|| AkitaMetalError::Shape("residue extent overflows".into()))?;
        let ring_bytes = RingBytes::new(matrix.reconstruction_positions);
        let per_part_bytes = ring_bytes
            .and_then(|bytes| checked::product([layout.rings, bytes.per_part]))
            .ok_or_else(|| AkitaMetalError::Shape("workspace part extent overflows".into()))?;
        let fixed_bytes = ring_bytes
            .and_then(|bytes| {
                checked::sum([
                    checked::product([layout.rings, bytes.per_commit])?,
                    checked::product([layout.layouts.len(), size_of::<SourceParams>()])?,
                ])
            })
            .ok_or_else(|| AkitaMetalError::Shape("workspace metadata extent overflows".into()))?;
        let Some(available) = WORKSPACE_BYTES.checked_sub(fixed_bytes) else {
            return Ok(None);
        };
        let parts = if layout.rings == 0 {
            1
        } else {
            available
                .checked_div(per_part_bytes)
                .unwrap_or(0)
                .min(MAX_BATCH_PARTS)
                .min(layout.chunks)
        };
        if parts == 0 {
            return Ok(None);
        }
        let spectrum_len = checked::product([parts, spectrum_per_part])
            .ok_or_else(|| AkitaMetalError::Shape("source workspace extent overflows".into()))?;
        let occupied_len = checked::product([parts, matrix.reconstruction_positions, layout.rings])
            .ok_or_else(|| AkitaMetalError::Shape("occupancy extent overflows".into()))?;
        let residue_len = checked::product([parts, residue_per_part])
            .ok_or_else(|| AkitaMetalError::Shape("residue workspace extent overflows".into()))?;
        let partial_len = checked::product([parts, layout.len])
            .ok_or_else(|| AkitaMetalError::Shape("partial workspace extent overflows".into()))?;
        let source_threads =
            checked::product([parts, matrix.reconstruction_positions, layout.rings, 32])
                .ok_or_else(|| AkitaMetalError::Shape("source grid overflows".into()))?;
        let output_tiles = checked::div_ceil(layout.rings, OUTPUT_TILE)
            .ok_or_else(|| AkitaMetalError::Shape("dot tiles overflow".into()))?;
        let dot_threads = checked::product([parts, D / FREQUENCY_TILE, output_tiles, DOT_THREADS])
            .ok_or_else(|| AkitaMetalError::Shape("dot grid overflows".into()))?;
        let inverse_threads = checked::product([parts, layout.rings, INVERSE_THREADS])
            .ok_or_else(|| AkitaMetalError::Shape("inverse grid overflows".into()))?;
        for length in [
            spectrum_len,
            residue_len,
            partial_len,
            layout.len,
            source_threads,
            dot_threads,
            inverse_threads,
        ] {
            to_u32(length)?;
        }
        let params = CommitParams {
            prime: matrix.prime.into(),
            positions: to_u32(layout.geometry.positions)?,
            columns: to_u32(layout.geometry.columns)?,
            digits: 1,
            rows: 1,
            rings: to_u32(layout.rings)?,
            reconstruction_positions: to_u32(matrix.reconstruction_positions)?,
            first_chunk: 0,
            parts: to_u32(parts)?,
            direct_output: 0,
        };
        let windows = (0..if layout.rings == 0 { 0 } else { layout.chunks })
            .step_by(parts)
            .map(|first| {
                Ok(CommitParams {
                    first_chunk: to_u32(first)?,
                    parts: to_u32(parts.min(layout.chunks - first))?,
                    ..params
                })
            })
            .collect::<Result<Vec<_>, AkitaMetalError>>()?;
        if self.buffers.as_ref().is_none_or(|buffers| {
            buffers.spectra.len() != spectrum_len
                || buffers.occupied.len() != occupied_len
                || buffers.residues.len() != residue_len
                || buffers.partials.len() != partial_len
                || buffers.out.len() != layout.len
        }) {
            self.buffers = None;
            self.buffers = Some(Buffers {
                spectra: DeviceBuffer::uninit(device, spectrum_len)?,
                occupied: DeviceBuffer::uninit(device, occupied_len.max(1))?,
                residues: DeviceBuffer::uninit(device, residue_len)?,
                partials: DeviceBuffer::uninit(device, partial_len)?,
                out: DeviceBuffer::zeroed(device, layout.len)?,
            });
        }
        let buffers = self
            .buffers
            .as_mut()
            .ok_or_else(|| AkitaMetalError::Shape("shared-key workspace unavailable".into()))?;
        if layout.rings == 0 {
            return Ok(Some((
                &mut buffers.out,
                BatchTimings {
                    gpu_time: Duration::ZERO,
                    dispatch_timestamps: None,
                },
            )));
        }
        let layouts = DeviceBuffer::from_slice(device, &layout.layouts)?;
        let source_map = DeviceBuffer::from_slice(device, &layout.source_map)?;
        let mut batch = if let Some(mode) = sampling {
            let dispatches = checked::product([windows.len(), 4]).ok_or_else(|| {
                AkitaMetalError::Shape("timestamp dispatch count overflows".into())
            })?;
            Batch::with_timestamps(device, dispatches, mode)?.ok_or_else(|| {
                MetalError::Unavailable {
                    reason: format!("requested K16 timestamp sampling {mode:?} is unsupported"),
                }
            })?
        } else {
            Batch::new(device)?
        };
        for params in &windows {
            let active = params.parts as usize;
            // SAFETY: all source/key extents are validated by CommitLayout.
            // Producer marks every cell of the active parts and writes each
            // marked cell's spectrum; dot reads spectra only for marked cells.
            // Dot and inverse each write all active outputs before the next
            // consumer. Unused capacity is never read.
            // All 512 dot threads reach barriers; buffers/params live to wait.
            unsafe {
                batch.dispatch_unchecked(
                    source,
                    &[
                        sources.binding(),
                        sources.metadata(),
                        Binding::buffer(&matrix.tables),
                        Binding::buffer(&layouts),
                        Binding::buffer(&source_map),
                        Binding::buffer(&buffers.spectra),
                        Binding::value(params),
                        Binding::buffer(&buffers.occupied),
                    ],
                    Grid::linear(
                        active * matrix.reconstruction_positions * layout.rings * 32,
                        SOURCE_THREADS,
                    ),
                )?;
                batch.dispatch_unchecked(
                    dot,
                    &[
                        Binding::buffer(&buffers.spectra),
                        Binding::buffer(&matrix.transformed),
                        Binding::buffer(&buffers.residues),
                        Binding::value(params),
                        Binding::buffer(&buffers.occupied),
                    ],
                    Grid::linear(
                        active * (D / FREQUENCY_TILE) * output_tiles * DOT_THREADS,
                        DOT_THREADS,
                    ),
                )?;
                batch.dispatch_unchecked(
                    inverse,
                    &[
                        Binding::buffer(&buffers.residues),
                        Binding::buffer(&matrix.tables),
                        Binding::buffer(&buffers.partials),
                        Binding::value(params),
                    ],
                    Grid::linear(active * layout.rings * INVERSE_THREADS, INVERSE_THREADS),
                )?;
                batch.dispatch_unchecked(
                    combine,
                    &[
                        Binding::buffer(&buffers.partials),
                        Binding::buffer(&buffers.out),
                        Binding::value(params),
                    ],
                    Grid::linear(layout.len, INVERSE_THREADS),
                )?;
            }
        }
        let elapsed = batch.commit_and_wait_profiled()?;
        Ok(Some((&mut buffers.out, elapsed)))
    }
}
