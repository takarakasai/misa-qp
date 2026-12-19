//! Dense QP solvers for robot control (whole-body control, MPC), in plain
//! Rust without dependencies. Matrices are passed as `f64` slices.
//!
//! - [`daqp`]: a port of the DAQP dual active-set solver (Arnström,
//!   Bemporad & Axehill 2022) for `min ½xᵀHx + fᵀx  s.t.  bl ≤ Ax ≤ bu`,
//!   with block exchanges, cached `M Mᵀ` columns, partial matrix updates
//!   and proximal iterations for a singular `H`.
//! - [`dense`]: [`DenseQp`], a hot-starting workspace for a sequence of QPs
//!   with separate equality / inequality matrices (column-major, nalgebra's
//!   layout): change detection, a fixed-matrices mode and the stage-shifted
//!   warm start of receding-horizon problems.
//! - [`elastiqp`]: [`ElastiQp`], a port of ElastiQP's dual active-set
//!   backend (Morton et al. 2026): hard equalities and ℓ1-elastic
//!   inequalities, so a solution always exists (the least-violating point
//!   when the inequalities cannot all hold).
//! - [`ocp`]: [`DaqpOcp`], the same solver on an optimal control problem
//!   (uncondensed MPC), turned into DAQP's least-distance problem by a
//!   Riccati recursion.
//!
//! The `daqp` module is a port of DAQP (MIT license, Copyright (c) 2022
//! Daniel Arnström; see `LICENSE-DAQP`). The `elastiqp` module is a port of
//! ElastiQP's `das.hpp` (Apache-2.0, Copyright 2026 Daniel Morton).

// The chunked loops of the bit tests and kernels are tuned for codegen;
// newer clippy suggests `as_chunks`, which is not available on every
// supported toolchain.
#![allow(unknown_lints, clippy::chunks_exact_to_as_chunks)]

pub mod daqp;
pub mod dense;
pub mod elastiqp;
pub mod ocp;

pub use daqp::{Daqp, Exit, Settings, Stats};
pub use dense::{DenseProblem, DenseQp, StageShift};
pub use elastiqp::ElastiQp;
pub use ocp::{DaqpOcp, ShiftMode, Stage};

// Run the README example as a doctest.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
pub struct ReadmeDoctests;
