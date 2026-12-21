# misa-qp

Dense QP solvers for robot control (whole-body control, MPC) in plain Rust,
with **no dependencies**: matrices are `f64` slices, so any linear-algebra
crate (or none) can sit on top.

Split out of [misa-wbc](https://github.com/takarakasai/misa-wbc), which uses
it for its `QpSolver::DaqpRs` / `QpSolver::DaqpRsBlock` backends, so that
other crates (e.g. an MPC) can use the same solver.

## Modules

| Module | What | Problem |
|---|---|---|
| `daqp` | `Daqp`: Rust port of the dense core of [DAQP](https://github.com/darnstrom/daqp) v0.12.1 (dual active set, recursive LDLᵀ updates), plus block exchanges, cached `M Mᵀ` columns, reuse of unchanged rows on matrix updates, proximal iterations for a singular `H`, soft constraints (`set_soft`: a quadratic slack penalty without slack variables), `set_working_set` | `min ½xᵀHx + fᵀx  s.t.  bl ≤ Ax ≤ bu` (row-major) |
| `dense` | `DenseQp`: hot-starting workspace for a sequence of QPs. Bitwise change detection of the matrices, `set_matrices_fixed` (skip the comparison, precompute all of `M Mᵀ`), `set_stage_shift` (MPC warm start: move the working set one stage forward), merging of inequality rows that are negations of each other (a box written as two one-sided rows) into one two-sided solver row (`set_pair_rows`, on by default) | `min ½xᵀHx + cᵀx  s.t.  Ae x = be, Ai x ≤ bi` (column-major, nalgebra's layout) |
| `elastiqp` | `ElastiQp`: Rust port of the dual active-set backend of [ElastiQP](https://github.com/StanfordASL/elastiqp) v0.2.1 (Morton et al. 2026; built on DAQP): hard equalities, ℓ1-elastic inequalities (a solution always exists: the least-violating point when the inequalities conflict), Ruiz scaling, kept factorization with partial row updates, proximal iterations for a singular `H`, warm starts; a box given as two negated rows shares one row of `M` (computed once, negated for the other). Same iterations as the C++ original | `min ½xᵀHx + cᵀx + wᵀt  s.t.  Ae x = be, Ai x − t ≤ bi, t ≥ 0` (column-major; `w = ∞`: hard row) |
| `ocp` | `DaqpOcp`: the same solver on an optimal control problem (uncondensed MPC), turned into DAQP's least-distance problem by a Riccati recursion; `M` kept while the matrices stay, auto stage shift; for long horizons the LDP solver uses the stage structure (moved working sets factorised by a Kalman recursion, `M u` by recursions) | stages `x_{k+1} = A x_k + B u_k + b`, quadratic cost, `lower ≤ C x + D u ≤ upper` |

## Example

```rust
use misa_qp::{DenseProblem, DenseQp, Exit};

// min ½(x0² + x1²) − x0 − x1  s.t.  x0 + x1 ≤ 1   (column-major)
let mut qp = DenseQp::default();
let exit = qp.solve(&DenseProblem {
    n: 2,
    h: &[1.0, 0.0, 0.0, 1.0],
    c: &[-1.0, -1.0],
    ae: &[],
    be: &[],
    ai: &[1.0, 1.0],
    bi: &[1.0],
});
assert_eq!(exit, Exit::Optimal);
assert!((qp.x()[0] - 0.5).abs() < 1e-9);
// Call `solve` again with the next problem of the control loop: it is
// hot-started from this one.
```

A QP with explicit slacks `bl - s ≤ a x ≤ bu + s`, `s ≥ 0`, cost `½W‖s‖²` is
the same problem as soft constraints with `ρ = 1/W` (`Daqp::set_soft`), which
keeps `n` and `m` small and needs no proximal iterations for the slacks: on a
7-DoF arm (misa-wbc `examples/slack_qp_bench.rs`) ~1.3 µs instead of 4–66 µs
with explicit slacks (the larger `W`, the slower the proximal method).
Exact (L1) penalties `w·s` are soft constraints with a linear weight
(`Daqp::set_soft_weights(&rho, &w)`): on a 7-DoF arm QP with two L1 slacks
per row (weight 1e7) 1.35 µs instead of 5.1 µs with the slacks as variables,
same solution. With the slacks eliminated and `H` and `A` new every tick,
the warm tick (`update_matrices` + `update_vectors` + `solve`, n = 7, 7 L1
soft rows) takes 0.61 µs against 0.59 µs for C DAQP (p99 0.70 / 0.65 µs).

Settings (`misa_qp::Settings`) are DAQP's defaults; `block_patience > 0`
turns on block exchanges (2 is what misa-wbc uses for `DaqpRsBlock`).

## Python

[`python/`](python/) has PyO3 bindings of the DAQP solver (`misa_qp.Daqp`, hot-started
across calls, soft constraints) for control loops written in Python; see its README.

## Performance

Benchmarks (robot-shaped WBC / condensed and uncondensed MPC sequences,
against qpOASES, DAQP (C), ProxQP, OSQP, HPIPM, PIQP, ...) live in
misa-wbc's `examples/solver_bench.rs`. In short (warm medians): Go2-scale
WBC with fixed matrices ~3 µs vs ~16 µs for C DAQP; condensed LIP-ZMP MPC
N=64 ~110 µs vs ~760 µs; uncondensed MPC (`ocp`) 2–4.5× faster than DAQP's C
multistage solver (N=64: ~110 µs vs ~500 µs), and 1.5–2.4× faster when `A`,
`B` change every call (N=64: ~275 µs vs ~665 µs). `ElastiQp` matches or beats the C++ ElastiQP: WBC with
fixed matrices 7.5 µs vs 14.5 µs warm, cold solves within ~10%; condensed
MPC N=64 501 µs vs 708 µs warm.

Cold solves (a new `DenseQp` per problem) on random dense QPs: n=10 3.3 µs
vs 3.7 µs for C DAQP, n=40 56 µs vs 64 µs, n=160 2.0 ms (block exchanges)
vs 2.6 ms for the C++ ElastiQP. A dropped `DenseQp` leaves its allocations
to the next one created on the same thread (up to 4 MB of matrix data), so a
workspace per solve does not pay for allocating its buffers.

## License

Apache-2.0 (see `LICENSE`). The `daqp` module is a port of DAQP, MIT license,
Copyright (c) 2022 Daniel Arnström (see `LICENSE-DAQP`). The `elastiqp`
module is a port (modified, translated to Rust) of ElastiQP's `das.hpp`,
Apache-2.0, Copyright 2026 Daniel Morton
(<https://github.com/StanfordASL/elastiqp>).
