use super::*;
use jolt_field::Ring;
use jolt_metal::runtime::{Batch, Binding, DeviceBuffer, Grid};

pub(super) struct Window {
    fields: DeviceBuffer<F>,
    spectra: DeviceBuffer<i32>,
    partial: DeviceBuffer<i32>,
    result: DeviceBuffer<i32>,
    error: DeviceBuffer<u32>,
    index: usize,
    pub(super) gpu: Duration,
}
impl Window {
    pub(super) fn new(metal: &AkitaMetal) -> Result<Self, AkitaMetalError> {
        let d = metal.dense_device();
        Ok(Self {
            fields: DeviceBuffer::zeroed(d, WINDOW_FIELDS)?,
            spectra: DeviceBuffer::zeroed(d, 2 * 4 * WIDTH * D)?,
            partial: DeviceBuffer::zeroed(d, 2 * 4 * 10 * 8 * D)?,
            result: DeviceBuffer::zeroed(d, 2 * 4 * 10 * D)?,
            error: DeviceBuffer::zeroed(d, 1)?,
            index: 0,
            gpu: Duration::ZERO,
        })
    }
    #[expect(
        clippy::indexing_slicing,
        reason = "source slices and bounded windows are checked before access"
    )]
    pub(super) fn fill(
        mut self,
        coefficients: &[F],
        index: usize,
    ) -> Result<Self, AkitaMetalError> {
        let start = checked::product([index, WINDOW_FIELDS])
            .ok_or_else(|| shape("dense window offset overflow"))?;
        let prefix = coefficients.get(start..).unwrap_or(&[]);
        let prefix = &prefix[..prefix.len().min(WINDOW_FIELDS)];
        let mut fields = self.fields.recycle_uninit(WINDOW_FIELDS)?;
        let slots = fields.write_uninit()?;
        for (slot, &value) in slots.iter_mut().zip(prefix) {
            slot.write(value);
        }
        for slot in &mut slots[prefix.len()..] {
            slot.write(F::from_u64(0));
        }
        // SAFETY: both loops cover every element, including implicit tails.
        self.fields = unsafe { fields.assume_init()? };
        let mut error = self.error.recycle_uninit(1)?;
        error.write_uninit()?[0].write(0);
        // SAFETY: the single validation flag was initialized above.
        self.error = unsafe { error.assume_init()? };
        self.index = index;
        Ok(self)
    }
    /// Runs the filled `windows` in one command buffer, in order. The device
    /// time of the whole group is recorded on its first window.
    pub(super) fn execute(
        windows: &mut [Self],
        metal: &AkitaMetal,
        key: &DenseKey,
    ) -> Result<(), AkitaMetalError> {
        let mut batch = Batch::new(metal.dense_device())?;
        for window in windows.iter() {
            // SAFETY: fixed geometry is allocated by new; fill initializes the
            // full input. Ordered dispatches initialize one window's spectra,
            // partials and residues; windows own disjoint buffers.
            unsafe {
                batch.dispatch_unchecked(
                    metal.pipeline("akita_dense_source")?,
                    &[
                        Binding::buffer(&window.fields),
                        Binding::buffer(&window.spectra),
                        Binding::buffer(&key.primes),
                        Binding::buffer(&key.tables),
                        Binding::buffer(&window.error),
                    ],
                    Grid::linear(1280 * 4 * 2 * 256, 256),
                )?;
                batch.dispatch_unchecked(
                    metal.pipeline("akita_dense_matvec")?,
                    &[
                        Binding::buffer(&window.spectra),
                        Binding::buffer(&key.transformed),
                        Binding::buffer(&window.partial),
                        Binding::buffer(&key.primes),
                    ],
                    Grid::linear(10 * 8 * 2 * 256, 256),
                )?;
                batch.dispatch_unchecked(
                    metal.pipeline("akita_dense_inverse")?,
                    &[
                        Binding::buffer(&window.partial),
                        Binding::buffer(&window.result),
                        Binding::buffer(&key.primes),
                        Binding::buffer(&key.tables),
                    ],
                    Grid::linear(10 * 4 * 2 * 256, 256),
                )?;
            }
        }
        let gpu = batch.commit_and_wait()?;
        for (index, window) in windows.iter_mut().enumerate() {
            window.gpu = if index == 0 { gpu } else { Duration::ZERO };
            if window.error.read()?.iter().any(|&x| x != 0) {
                return Err(shape("dense source exceeds five balanced digits"));
            }
        }
        Ok(())
    }
    #[expect(
        clippy::indexing_slicing,
        clippy::arithmetic_side_effects,
        reason = "fixed residue geometry and sub-30-bit primes bound all indices and CRT products"
    )]
    pub(super) fn append(
        &mut self,
        blocks: usize,
        out: &mut Vec<F>,
        inverse: u64,
    ) -> Result<(), AkitaMetalError> {
        let residues = self.result.read()?;
        let p0 = Q32_PRIMES[0].p as u64;
        let p1 = Q32_PRIMES[1].p as u64;
        let product = p0 * p1;
        for b in 0..WINDOW_BLOCKS.min(blocks - self.index * WINDOW_BLOCKS) {
            for row in 0..ROWS {
                for c in 0..D {
                    let mut acc = F::from_u64(0);
                    for limb in (0..LIMBS).rev() {
                        let a = residues[((b * 10 + row * 5 + limb) * D) + c] as u64;
                        let z = residues[(((4 + b) * 10 + row * 5 + limb) * D) + c] as u64;
                        if a >= p0 || z >= p1 {
                            return Err(shape("dense CRT residue outside prime"));
                        }
                        let x = a + p0 * ((z + p1 - a % p1) % p1 * inverse % p1);
                        let centered = if x > product / 2 {
                            -((product - x) as i64)
                        } else {
                            x as i64
                        };
                        let v = acc.to_canonical_u128();
                        acc = F::from_u128(v << 26)
                            + F::from_u128((v >> 102) * F::C)
                            + F::from_i64(centered);
                    }
                    out.push(acc);
                }
            }
        }
        Ok(())
    }
}
