//! An optional device kernel for the recursive witness's inner commitment.

use core::fmt::Debug;

use akita_error::AkitaError;
use akita_types::AkitaExpandedSetup;
use jolt_field::Field;

use super::CommitInnerPlan;

/// Signed digits of `bit_width` bits each, little-endian two's complement.
/// Digit `i` of the logical vector is field `first + i` of `storage`, or zero
/// from field `stored` on.
#[derive(Clone, Copy, Debug)]
pub struct PackedDigitSlice<'a> {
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

/// Arithmetic for the inner commitment rows `A·w` of a recursive witness held
/// as one packed digit per coefficient. The backend validates the plan against
/// the witness first and keeps its own path for every shape a kernel declines.
pub trait PackedDigitCommitKernel<F: Field>: Debug + Send + Sync {
    /// The `plan.n_a` rows of every live block, block-major then row then
    /// coefficient. Block `b` is rings `b · plan.num_positions_per_block ..`
    /// of `digits`; the matrix is the setup's shared-matrix prefix of
    /// `plan.n_a × plan.num_positions_per_block` rings, row-major. `None`
    /// declines the setup or geometry before any work.
    fn commit(
        &self,
        expanded: &AkitaExpandedSetup<F>,
        digits: PackedDigitSlice<'_>,
        plan: &CommitInnerPlan,
    ) -> Result<Option<Vec<F>>, AkitaError>;
}
