//! Natural-order radix-two tables for the opening fold's single-prime kernel.
#![expect(
    clippy::arithmetic_side_effects,
    clippy::indexing_slicing,
    reason = "fixed degree-512 arrays and sub-30-bit residues bound all arithmetic"
)]
use super::{D, P};
use crate::onehot_fold::OneHotFoldChallenge;

pub(super) fn power(mut x: u32, mut n: u32) -> u32 {
    let mut y = 1u64;
    while n != 0 {
        if n & 1 != 0 {
            y = y * u64::from(x) % u64::from(P);
        }
        x = (u64::from(x) * u64::from(x) % u64::from(P)) as u32;
        n >>= 1;
    }
    y as u32
}

pub(super) struct Tables {
    pub prime: [i32; 4],
    pub twist: [u32; D],
    pub roots: [u32; D],
    pub inverse_roots: [u32; D],
    pub untwist: [u32; D],
    psi: u32,
    omega: u32,
    mont: u32,
}
impl Tables {
    pub(super) fn new() -> Self {
        let mut pinv = 1u32;
        for _ in 0..5 {
            pinv = pinv.wrapping_mul(2u32.wrapping_sub(P.wrapping_mul(pinv)));
        }
        let mont = ((1u64 << 32) % u64::from(P)) as u32;
        let montsq = (u64::from(mont) * u64::from(mont) % u64::from(P)) as u32;
        // This primitive 1024th root is checked by the standalone reference test.
        let psi = 344_563_709;
        let omega = (u64::from(psi) * u64::from(psi) % u64::from(P)) as u32;
        let convert = |x: u32| (u64::from(x) * u64::from(mont) % u64::from(P)) as u32;
        let invpsi = power(psi, P - 2);
        let invomega = power(omega, P - 2);
        let invd = power(D as u32, P - 2);
        Self {
            prime: [P as i32, pinv as i32, mont as i32, montsq as i32],
            twist: std::array::from_fn(|i| convert(power(psi, i as u32))),
            roots: std::array::from_fn(|i| convert(power(omega, i as u32))),
            inverse_roots: std::array::from_fn(|i| convert(power(invomega, i as u32))),
            untwist: std::array::from_fn(|i| {
                convert(
                    (u64::from(power(invpsi, i as u32)) * u64::from(invd) % u64::from(P)) as u32,
                )
            }),
            psi,
            omega,
            mont,
        }
    }
    pub(super) fn challenge(&self, challenge: &OneHotFoldChallenge<'_>) -> [u32; D] {
        let mut a = [0u32; D];
        for (&pos, &coeff) in challenge.positions.iter().zip(challenge.coefficients) {
            let v = (u64::from(power(self.psi, pos)) * u64::from(coeff.unsigned_abs())
                % u64::from(P)) as u32;
            a[pos as usize] = if coeff < 0 && v != 0 { P - v } else { v };
        }
        for i in 0..D {
            let j = (i as u32).reverse_bits() >> 23;
            if i < j as usize {
                a.swap(i, j as usize);
            }
        }
        let mut len = 2;
        while len <= D {
            let step = power(self.omega, (D / len) as u32);
            for start in (0..D).step_by(len) {
                let mut w = 1u64;
                for j in 0..len / 2 {
                    let u = a[start + j];
                    let v = (u64::from(a[start + j + len / 2]) * w % u64::from(P)) as u32;
                    a[start + j] = (u + v) % P;
                    a[start + j + len / 2] = (u + P - v) % P;
                    w = w * u64::from(step) % u64::from(P);
                }
            }
            len *= 2;
        }
        a.map(|v| (u64::from(v) * u64::from(self.mont) % u64::from(P)) as u32)
    }
}
