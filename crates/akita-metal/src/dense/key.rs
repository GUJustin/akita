use super::*;
use akita_algebra::ntt::prime::MontCoeff;
use akita_algebra::{CrtNttParamSet, NttPrime};
use jolt_metal::runtime::{Batch, Binding, DeviceBuffer, Grid};

pub(super) struct DenseKey {
    pub(super) inverse: u64,
    pub(super) transformed: DeviceBuffer<i32>,
    pub(super) tables: DeviceBuffer<i32>,
    pub(super) primes: DeviceBuffer<[i32; 4]>,
}

/// The two primes, their seven transform tables each, and the CRT constant.
pub(super) struct PrimeTables {
    pub(super) inverse: u64,
    pub(super) tables: DeviceBuffer<i32>,
    pub(super) primes: DeviceBuffer<[i32; 4]>,
}

impl PrimeTables {
    #[expect(
        clippy::arithmetic_side_effects,
        reason = "fixed two-prime and seven-table geometry; nonzero sub-30-bit primes bound the Shoup quotient"
    )]
    pub(super) fn new(metal: &AkitaMetal) -> Result<Self, AkitaMetalError> {
        let params = CrtNttParamSet::<i32, 2, D>::new(Q32_PRIMES);
        let mut tables = Vec::with_capacity(2 * 7 * D);
        for (p, tw) in params.primes.iter().zip(params.twiddles.iter()) {
            let t = tw.negacyclic_tables();
            for a in t {
                tables.extend(a.iter().map(|x| x.raw()));
            }
            tables.extend(
                t[2].iter()
                    .map(|&x| p.mul(x, MontCoeff::from_raw(p.montsq)).raw()),
            );
            let canonical: Vec<i32> = t[0]
                .iter()
                .map(|&x| p.mul(x, MontCoeff::from_raw(1)).raw().rem_euclid(p.p))
                .collect();
            tables.extend(&canonical);
            tables.extend(
                canonical
                    .iter()
                    .map(|&x| ((u64::from(x as u32) << 32) / (p.p as u64)) as u32 as i32),
            );
        }
        let device = metal.device();
        Ok(Self {
            inverse: params.garner.gamma()[1][0],
            tables: DeviceBuffer::from_slice(device, &tables)?,
            primes: DeviceBuffer::from_slice(
                device,
                &Q32_PRIMES.map(|p: NttPrime<i32>| [p.p, p.pinv, p.mont, p.montsq]),
            )?,
        })
    }
}

impl DenseKey {
    pub(super) fn new(metal: &AkitaMetal, matrix: &[F]) -> Result<Self, AkitaMetalError> {
        let PrimeTables {
            inverse,
            tables,
            primes,
        } = PrimeTables::new(metal)?;
        let device = metal.device();
        let key = Self {
            inverse,
            transformed: DeviceBuffer::zeroed(device, 2 * ROWS * LIMBS * WIDTH * D)?,
            tables,
            primes,
        };
        let fields = DeviceBuffer::from_slice(device, matrix)?;
        let mut error = DeviceBuffer::from_slice(device, &[0u32])?;
        let mut batch = Batch::new(device)?;
        // SAFETY: the caller checked the exact matrix extent. Every group owns
        // two complete rings of one key limb and prime; every output is written.
        unsafe {
            batch.dispatch_unchecked(
                metal.pipeline("akita_dense_key")?,
                &[
                    Binding::buffer(&fields),
                    Binding::buffer(&key.transformed),
                    Binding::buffer(&key.primes),
                    Binding::buffer(&key.tables),
                    Binding::buffer(&error),
                ],
                Grid::linear(1280 * 10 * 2 * 256, 256),
            )?;
        }
        batch.commit_and_wait()?;
        if error.read()?.iter().any(|&x| x != 0) {
            return Err(shape("dense public key decomposition overflow"));
        }
        Ok(key)
    }
}
