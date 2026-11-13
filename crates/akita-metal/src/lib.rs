//! Prover-only dense and compact one-hot kernels, using the shared `jolt-metal`
//! runtime and field arithmetic. Unsupported shapes fail before dispatch.

#![deny(
    clippy::arithmetic_side_effects,
    clippy::indexing_slicing,
    clippy::panic_in_result_fn,
    clippy::unreachable
)]

pub mod dense;
pub mod dense_fold;
mod error;
mod library;
pub mod onehot;
pub mod onehot_fold;
mod onehot_k256;
pub mod onehot_native;
pub mod onehot_ntt;
pub mod onehot_packing;
pub mod onehot_panel;

pub use error::AkitaMetalError;
pub use jolt_metal::{ErrorClass, MetalError};
pub use library::AkitaMetal;
