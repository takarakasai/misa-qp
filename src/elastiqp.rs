//! Elastic dual active-set QP solver: a Rust port of the `das` backend of
//! ElastiQP (Morton et al., arXiv:2609.19080;
//! <https://github.com/StanfordASL/elastiqp>, Apache-2.0, Copyright 2026
//! Daniel Morton; ported from v0.2.1 and modified), itself built on DAQP's
//! dual active-set method.
//!
//! Problem:
//!
//! ```text
//!   min  ½ xᵀ H x + cᵀ x + wᵀ t     s.t.  Ae x = be,   Ai x − t ≤ bi,   t ≥ 0
//! ```
//!
//! i.e. hard equalities and *elastic* inequalities with an ℓ1 penalty `w > 0`
//! per row (`w = ∞` makes a row hard). The slacks `t` are eliminated
//! analytically: in the dual an elastic row's multiplier is boxed to
//! `[0, w]`, and a multiplier at its cap ("saturated") is fixed there. So the
//! problem stays `n × n` whatever the number of inequalities, and it always
//! has a solution when the equalities are consistent: a QP whose hard
//! version is feasible is solved exactly once `w` exceeds every multiplier,
//! otherwise the least-violating point (in the ℓ1 sense) is returned.
//!
//! Matrices are given column-major (nalgebra's layout), as in
//! [`crate::dense::DenseProblem`]. Like the original, the solver Ruiz-scales
//! the problem, factors `H` once (`H = R Rᵀ`, with a proximal shift when `H`
//! is singular) and keeps the factorization, the scaling and the working set
//! between solves: changed constraint rows only re-solve their own rows of
//! `M = A R⁻ᵀ`.
//!
//! Ported: `Solver::setup/set_*/solve` with Ruiz equilibration and drift
//! refresh, proximal outer loop with escalation and over-relaxation, partial
//! row updates, dependent-equality dropping and the consistency check,
//! saturated rows, the singular-direction step, the cycle guard with one
//! repair, refinement of the working-set multipliers, explicit warm starts.
//! Not ported: `relax()` and the KKT vector-Jacobian products (used for
//! differentiation), and the PDAL / IPM backends.

// Index loops mirror the C++ original.
#![allow(
    clippy::needless_range_loop,
    clippy::too_many_arguments,
    clippy::neg_cmp_op_on_partial_ord
)]

use crate::daqp::{axmy, dot, mat_vec, same_bits};
use crate::dense::{DenseProblem, find_pairs_by};

const INF: f64 = f64::INFINITY;
const NONE: usize = usize::MAX;

/// Solver settings (the defaults of ElastiQP v0.2.1).
#[derive(Clone, Debug)]
pub struct Settings {
    pub eps_abs: f64,
    pub eps_rel: f64,
    /// Working-set LDLᵀ pivot below this = dependent row.
    pub sing_tol: f64,
    /// Min/max eigenvalue ratio accepted for the scaled `H` before a
    /// proximal shift is added, judged from the Cholesky pivots.
    pub zero_tol: f64,
    /// Inverse-iteration steps confirming the smallest eigenvalue when the
    /// pivot ratio is below `√zero_tol`; 0 = pivots only.
    pub cond_iters: usize,
    /// Initial proximal shift (× max |diag H|) when `H` is not positive
    /// definite; 0 disables.
    pub eps_prox: f64,
    /// Outer-loop tolerance on `eps·‖x − xc‖∞`; 0 → `eps_abs`.
    pub eta_prox: f64,
    /// Over-relaxation of the prox center once the working set stopped
    /// changing; ≤ 1 disables.
    pub prox_relaxation: f64,
    /// Max 100× prox-shift increases after an inner numerical failure.
    pub prox_escalations: usize,
    /// Inner active-set iterations per outer iteration.
    pub max_iter: usize,
    pub max_outer: usize,
    pub warm_start: bool,
    /// Keep the Cholesky factor across solves when only rows / vectors
    /// changed.
    pub reuse_factorization: bool,
    pub ruiz: bool,
    pub ruiz_max_iter: usize,
    pub ruiz_tol: f64,
    /// Re-equilibrate when the scaling drift exceeds this; 0 = never.
    pub ruiz_refresh_ratio: f64,
    /// Return [`Status::Infeasible`] early on inconsistent equalities.
    pub check_eq_consistency: bool,
    /// Dual-objective increase counted as progress by the cycle guard.
    pub progress_tol: f64,
    /// Stalled iterations after a removal before repair / numerics.
    pub cycle_tol: usize,
    /// At optimality, refactor the working set once if the smallest pivot
    /// is below this.
    pub refactor_tol: f64,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            eps_abs: 1e-6,
            eps_rel: 0.0,
            sing_tol: 3.7e-11,
            zero_tol: 1e-11,
            cond_iters: 3,
            eps_prox: 1e-6,
            eta_prox: 0.0,
            prox_relaxation: 1.5,
            prox_escalations: 3,
            max_iter: 10000,
            max_outer: 1000,
            warm_start: true,
            reuse_factorization: true,
            ruiz: true,
            ruiz_max_iter: 10,
            ruiz_tol: 1e-3,
            ruiz_refresh_ratio: 4.0,
            check_eq_consistency: true,
            progress_tol: 1e-14,
            cycle_tol: 10,
            refactor_tol: 1e-9,
        }
    }
}

impl Settings {
    fn prox_tol(&self) -> f64 {
        if self.eta_prox > 0.0 {
            self.eta_prox
        } else {
            self.eps_abs
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Status {
    #[default]
    Unsolved,
    Solved,
    MaxIter,
    Numerics,
    /// Inconsistent equalities, or conflicting hard rows.
    Infeasible,
}

/// State of a constraint row.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RowState {
    Inactive,
    Active,
    /// Multiplier fixed at its penalty cap (the row is violated, `t > 0`).
    Saturated,
    Equality,
    /// Dependent equality left out of the working set.
    Dropped,
}

/// Result of [`ElastiQp::solve`], in the user's frame.
#[derive(Clone, Debug, Default)]
pub struct Solution {
    pub x: Vec<f64>,
    /// Elastic slacks `max(Ai x − bi, 0)`.
    pub t: Vec<f64>,
    /// Equality multipliers.
    pub y: Vec<f64>,
    /// Inequality multipliers, in `[0, w]`.
    pub z: Vec<f64>,
    /// Multipliers of `t ≥ 0` (`w − z`).
    pub z_t: Vec<f64>,
    pub status: Status,
    /// Inner active-set iterations.
    pub iters: usize,
    /// Proximal rounds.
    pub outer_iters: usize,
    pub n_active: usize,
    pub n_saturated: usize,
    pub primal_obj: f64,
    pub primal_res: f64,
    pub dual_res: f64,
    pub duality_gap: f64,
}

/// `x ← L⁻¹ x` for the row-major lower triangular `L` (`n × n`).
#[inline]
fn chol_solve_l(l: &[f64], n: usize, x: &mut [f64]) {
    for i in 0..n {
        let s = dot(&l[i * n..i * n + i], &x[..i]);
        x[i] = (x[i] - s) / l[i * n + i];
    }
}

/// `x ← L⁻ᵀ x` for the row-major lower triangular `L` (`n × n`).
#[inline]
fn chol_solve_lt(l: &[f64], n: usize, x: &mut [f64]) {
    for i in (0..n).rev() {
        let xi = x[i] / l[i * n + i];
        x[i] = xi;
        axmy(&mut x[..i], xi, &l[i * n..i * n + i]);
    }
}

/// `x ← L⁻¹ x` for the unit lower triangular top-left `k × k` block of the
/// row-major `L` with row stride `s`.
#[inline]
fn unit_solve_l(l: &[f64], s: usize, k: usize, x: &mut [f64]) {
    for i in 1..k {
        x[i] -= dot(&l[i * s..i * s + i], &x[..i]);
    }
}

/// `x ← L⁻ᵀ x`, as [`unit_solve_l`].
#[inline]
fn unit_solve_lt(l: &[f64], s: usize, k: usize, x: &mut [f64]) {
    for i in (1..k).rev() {
        let xi = x[i];
        axmy(&mut x[..i], xi, &l[i * s..i * s + i]);
    }
}

fn ruiz_limit_scaling(nrm: f64) -> f64 {
    if nrm < 1e-4 { 1.0 } else { nrm.min(1e4) }
}

fn ruiz_factors(f: &mut [f64]) -> f64 {
    let mut dev: f64 = 0.0;
    for v in f.iter_mut() {
        *v = 1.0 / ruiz_limit_scaling(*v).sqrt();
        dev = dev.max((1.0 - *v).abs());
    }
    dev
}

/// `max |v_i|` (0 for an empty slice), four lanes at a time.
fn max_abs(v: &[f64]) -> f64 {
    let mut m = [0.0f64; 4];
    let mut c = v.chunks_exact(4);
    for x in &mut c {
        for l in 0..4 {
            let a = x[l].abs();
            if a > m[l] {
                m[l] = a;
            }
        }
    }
    for x in c.remainder() {
        let a = x.abs();
        if a > m[0] {
            m[0] = a;
        }
    }
    m[0].max(m[1]).max(m[2].max(m[3]))
}

/// `f_k ← max(f_k, |col_k|)`.
#[inline]
fn fold_max_abs(f: &mut [f64], col: &[f64]) {
    for (f, a) in f.iter_mut().zip(col) {
        let a = a.abs();
        if a > *f {
            *f = a;
        }
    }
}

/// `out ← M x` for the row-major `M` (rows of length `n`) whose row `j`
/// with `mirror[j] = i` is the exact negation of row `i < j`: only the rows
/// in `prim` are multiplied (four at a time), the mirrored ones negated.
fn mat_vec_mirrored(
    mm: &[f64],
    n: usize,
    x: &[f64],
    out: &mut [f64],
    prim: &[usize],
    mirror: &[usize],
) {
    let x = &x[..n];
    let mut blocks = prim.chunks_exact(4);
    for b in &mut blocks {
        let m0 = &mm[b[0] * n..][..n];
        let m1 = &mm[b[1] * n..][..n];
        let m2 = &mm[b[2] * n..][..n];
        let m3 = &mm[b[3] * n..][..n];
        let (mut s0, mut s1, mut s2, mut s3) = (0.0, 0.0, 0.0, 0.0);
        for ((((&xk, a0), a1), a2), a3) in x.iter().zip(m0).zip(m1).zip(m2).zip(m3) {
            s0 += a0 * xk;
            s1 += a1 * xk;
            s2 += a2 * xk;
            s3 += a3 * xk;
        }
        out[b[0]] = s0;
        out[b[1]] = s1;
        out[b[2]] = s2;
        out[b[3]] = s3;
    }
    for &i in blocks.remainder() {
        out[i] = dot(&mm[i * n..(i + 1) * n], x);
    }
    for (j, &i) in mirror.iter().enumerate() {
        if i != NONE {
            out[j] = -out[i];
        }
    }
}

/// Columns `cols` of the `n × ·` column-major `dst` ← `L⁻¹ ·` the same
/// columns of `src`, for the row-major lower triangular `L`: the columns
/// are gathered into the rows of `buf` so that the substitution runs along
/// contiguous rows (vectorised), then scattered back.
fn chol_solve_l_cols(
    l: &[f64],
    n: usize,
    src: &[f64],
    dst: &mut [f64],
    cols: &[usize],
    buf: &mut Vec<f64>,
) {
    // Blocks of columns small enough for the working rows to stay in cache.
    const BLOCK: usize = 32;
    for cols in cols.chunks(BLOCK) {
        let w = cols.len();
        if w < 4 {
            for &j in cols {
                dst[j * n..(j + 1) * n].copy_from_slice(&src[j * n..(j + 1) * n]);
                chol_solve_l(l, n, &mut dst[j * n..(j + 1) * n]);
            }
            continue;
        }
        buf.resize(n * w, 0.0);
        for (c, &j) in cols.iter().enumerate() {
            for (k, v) in src[j * n..(j + 1) * n].iter().enumerate() {
                buf[k * w + c] = *v;
            }
        }
        for i in 0..n {
            let (done, rest) = buf.split_at_mut(i * w);
            let row = &mut rest[..w];
            for j in 0..i {
                axmy(row, l[i * n + j], &done[j * w..(j + 1) * w]);
            }
            let d = l[i * n + i];
            for v in row.iter_mut() {
                *v /= d;
            }
        }
        for (c, &j) in cols.iter().enumerate() {
            for (k, v) in dst[j * n..(j + 1) * n].iter_mut().enumerate() {
                *v = buf[k * w + c];
            }
        }
    }
}

/// `v ← src`, reusing the allocation.
fn copy_into(v: &mut Vec<f64>, src: &[f64]) {
    v.clear();
    v.extend_from_slice(src);
}

/// `v ← [x; len]`, reusing the allocation.
fn refill<T: Clone>(v: &mut Vec<T>, len: usize, x: T) {
    v.clear();
    v.resize(len, x);
}

/// ElastiQP's dual active-set solver, with the data of the latest problem
/// kept for warm starts.
#[derive(Clone, Debug, Default)]
pub struct ElastiQp {
    pub settings: Settings,
    n: usize,
    m: usize,
    p: usize,
    mp: usize,
    // User-frame data. `ct` is n × mp column-major: column j = constraint
    // row j (equalities first).
    hm: Vec<f64>,
    // The matrices as last given (for change detection).
    h_raw: Vec<f64>,
    ae_raw: Vec<f64>,
    ai_raw: Vec<f64>,
    c: Vec<f64>,
    ct: Vec<f64>,
    rhs: Vec<f64>,
    penalty: Vec<f64>,
    // Scaled data: x = dx .* x_s, rows scaled by dr, cost by cs.
    hs: Vec<f64>,
    cts: Vec<f64>,
    cs: Vec<f64>,
    rhss: Vec<f64>,
    ws: Vec<f64>,
    dx: Vec<f64>,
    dr: Vec<f64>,
    cscale: f64,
    drift: f64,
    eq_infeas: f64,
    scaled_valid: bool,
    n_eq: usize,
    n_dropped: usize,
    // Cholesky factor (row-major lower) of the scaled H (+ eps I).
    chol: Vec<f64>,
    eps: f64,
    // Rows of M = L⁻¹ Cᵀ (normalised), n × mp column-major.
    mt: Vec<f64>,
    scale: Vec<f64>,
    hi: Vec<f64>,
    d: Vec<f64>,
    v: Vec<f64>,
    u: Vec<f64>,
    u_s: Vec<f64>,
    mu: Vec<f64>,
    x: Vec<f64>,
    xc: Vec<f64>,
    lam_full: Vec<f64>,
    fx: Vec<f64>,
    fr: Vec<f64>,
    xu: Vec<f64>,
    eig_work: Vec<f64>,
    tbuf: Vec<f64>,
    changed: Vec<usize>,
    rows: Vec<usize>,
    state: Vec<RowState>,
    // Working set and LDLᵀ of its Gram matrix (row-major, kmax × kmax).
    w: Vec<usize>,
    kmax: usize,
    l: Vec<f64>,
    gram: Vec<f64>,
    dd: Vec<f64>,
    lam: Vec<f64>,
    lam_star: Vec<f64>,
    dir: Vec<f64>,
    work: Vec<f64>,
    h_dirty: bool,
    penalty_dirty: bool,
    rhs_dirty: bool,
    have_solution: bool,
    removed: bool,
    prox_escalated: bool,
    explicit_warm: bool,
    warm_x: Vec<f64>,
    warm_y: Vec<f64>,
    warm_z: Vec<f64>,
    col_dirty: Vec<bool>,
    tol: Vec<f64>,
    rows_updated: usize,
    refactors: usize,
    refactored: bool,
    rescaled: bool,
    res: Vec<f64>,
    w_hx: Vec<f64>,
    // Inequality rows that are exact negations of each other (a box
    // `l ≤ a x ≤ u` given as two rows): `partner[i] = j`, `partner[j] = i`.
    // `mirror[j] = i` (i < j) while their scaled rows also agree, so that
    // `M_j = −M_i` is copied instead of solved and products with `M` (and
    // `Cᵀ`) are formed for the rows in `prim` only.
    partner: Vec<usize>,
    mirror: Vec<usize>,
    prim: Vec<usize>,
    rnrm: Vec<f64>,
    sol: Solution,
}

impl ElastiQp {
    pub fn new(settings: Settings) -> Self {
        Self {
            settings,
            ..Default::default()
        }
    }

    /// Sets up a new problem (all data, all state). `penalty` has one weight
    /// per inequality row (`f64::INFINITY`: hard row).
    pub fn setup(&mut self, p: &DenseProblem, penalty: &[f64]) {
        let n = p.n;
        let m = p.be.len();
        let pi = p.bi.len();
        assert_eq!(p.h.len(), n * n, "h: n × n");
        assert_eq!(p.c.len(), n, "c: n");
        assert_eq!(p.ae.len(), m * n, "ae: be.len() × n");
        assert_eq!(p.ai.len(), pi * n, "ai: bi.len() × n");
        assert_eq!(penalty.len(), pi, "penalty: one per inequality");
        let mp = m + pi;
        self.n = n;
        self.m = m;
        self.p = pi;
        self.mp = mp;
        refill(&mut self.hm, n * n, 0.0);
        self.store_h(p.h);
        copy_into(&mut self.h_raw, p.h);
        copy_into(&mut self.ae_raw, p.ae);
        copy_into(&mut self.ai_raw, p.ai);
        copy_into(&mut self.c, p.c);
        refill(&mut self.ct, n * mp, 0.0);
        for j in 0..m {
            for k in 0..n {
                self.ct[j * n + k] = p.ae[j + k * m];
            }
        }
        for j in 0..pi {
            for k in 0..n {
                self.ct[(m + j) * n + k] = p.ai[j + k * pi];
            }
        }
        copy_into(&mut self.rhs, p.be);
        self.rhs.extend_from_slice(p.bi);
        copy_into(&mut self.penalty, penalty);
        refill(&mut self.dx, n, 1.0);
        refill(&mut self.dr, mp, 1.0);
        refill(&mut self.rnrm, mp, 1.0);
        self.find_pairs();
        self.cscale = 1.0;
        self.scaled_valid = false;
        self.eq_infeas = 0.0;

        refill(&mut self.hs, n * n, 0.0);
        refill(&mut self.cts, n * mp, 0.0);
        refill(&mut self.chol, n * n, 0.0);
        refill(&mut self.cs, n, 0.0);
        refill(&mut self.rhss, mp, 0.0);
        refill(&mut self.ws, pi, 0.0);
        refill(&mut self.fx, n, 0.0);
        refill(&mut self.fr, mp, 0.0);
        refill(&mut self.xu, n, 0.0);
        refill(&mut self.eig_work, n, 0.0);
        self.changed.clear();
        self.changed.reserve(mp);
        refill(&mut self.warm_x, n, 0.0);
        refill(&mut self.warm_y, m, 0.0);
        refill(&mut self.warm_z, pi, 0.0);
        refill(&mut self.mt, n * mp, 0.0);
        refill(&mut self.scale, mp, 1.0);
        refill(&mut self.hi, mp, INF);
        refill(&mut self.d, mp, 0.0);
        refill(&mut self.v, n, 0.0);
        refill(&mut self.u, n, 0.0);
        refill(&mut self.u_s, n, 0.0);
        refill(&mut self.mu, mp, 0.0);
        refill(&mut self.x, n, 0.0);
        refill(&mut self.xc, n, 0.0);
        refill(&mut self.state, mp, RowState::Inactive);
        for s in &mut self.state[..m] {
            *s = RowState::Equality;
        }
        refill(&mut self.lam_full, mp, 0.0);

        let kmax = n + 1;
        self.kmax = kmax;
        self.w.clear();
        self.w.reserve(kmax + 1);
        self.rows.clear();
        self.rows.reserve(kmax + 1);
        refill(&mut self.l, kmax * kmax, 0.0);
        refill(&mut self.gram, kmax * kmax, 0.0);
        refill(&mut self.dd, kmax, 0.0);
        refill(&mut self.lam, kmax, 0.0);
        refill(&mut self.lam_star, kmax, 0.0);
        refill(&mut self.dir, kmax, 0.0);
        refill(&mut self.work, kmax.max(n), 0.0);

        self.h_dirty = true;
        self.penalty_dirty = false;
        refill(&mut self.col_dirty, mp, true);
        self.rhs_dirty = true;
        self.have_solution = false;
        self.explicit_warm = false;
        self.eps = 0.0;
        refill(&mut self.tol, mp, 0.0);
        refill(&mut self.res, mp, 0.0);
        refill(&mut self.w_hx, n, 0.0);
        refill(&mut self.sol.x, n, 0.0);
        refill(&mut self.sol.y, m, 0.0);
        refill(&mut self.sol.z, pi, 0.0);
        refill(&mut self.sol.t, pi, 0.0);
        refill(&mut self.sol.z_t, pi, 0.0);
        self.sol.status = Status::Unsolved;
    }

    /// Whether `p` has the dimensions of the problem set up last.
    pub fn same_shape(&self, p: &DenseProblem) -> bool {
        self.hm.len() == p.n * p.n
            && self.n == p.n
            && self.m == p.be.len()
            && self.p == p.bi.len()
            && !self.hm.is_empty()
    }

    /// Solves `p`, warm-started from the previous problem when the
    /// dimensions agree (changed data is detected and passed on through the
    /// `set_*` methods), otherwise set up from scratch.
    pub fn solve_problem(&mut self, p: &DenseProblem, penalty: &[f64]) -> &Solution {
        if self.same_shape(p) {
            self.set_h(p.h);
            self.set_c(p.c);
            self.set_ae(p.ae);
            self.set_be(p.be);
            self.set_ai(p.ai);
            self.set_bi(p.bi);
            if !same_bits(&self.penalty, penalty) {
                self.set_penalty(penalty);
            }
        } else {
            self.setup(p, penalty);
        }
        self.solve()
    }

    fn store_h(&mut self, h: &[f64]) {
        let n = self.n;
        for i in 0..n {
            for j in 0..n {
                self.hm[i * n + j] = 0.5 * (h[i * n + j] + h[j * n + i]);
            }
        }
    }

    pub fn n(&self) -> usize {
        self.n
    }
    pub fn m(&self) -> usize {
        self.m
    }
    pub fn p(&self) -> usize {
        self.p
    }

    /// Hessian (`n × n`); unchanged bits are ignored.
    pub fn set_h(&mut self, h: &[f64]) {
        assert_eq!(h.len(), self.n * self.n);
        if !same_bits(&self.h_raw, h) {
            self.h_raw.copy_from_slice(h);
            self.store_h(h);
            self.h_dirty = true;
        }
    }
    pub fn set_c(&mut self, c: &[f64]) {
        assert_eq!(c.len(), self.n);
        if !same_bits(&self.c, c) {
            self.c.copy_from_slice(c);
            self.rhs_dirty = true;
        }
    }
    /// Equality matrix, column-major `m × n`; only changed rows are updated.
    pub fn set_ae(&mut self, ae: &[f64]) {
        if !same_bits(&self.ae_raw, ae) {
            self.ae_raw.copy_from_slice(ae);
            self.set_rows(ae, self.m, 0);
        }
    }
    pub fn set_be(&mut self, be: &[f64]) {
        let m = self.m;
        if !same_bits(&self.rhs[..m], be) {
            self.rhs[..m].copy_from_slice(be);
            self.rhs_dirty = true;
        }
    }
    /// Inequality matrix, column-major `p × n`; only changed rows are
    /// updated.
    pub fn set_ai(&mut self, ai: &[f64]) {
        if !same_bits(&self.ai_raw, ai) {
            self.ai_raw.copy_from_slice(ai);
            self.set_rows(ai, self.p, self.m);
        }
    }
    pub fn set_bi(&mut self, bi: &[f64]) {
        let m = self.m;
        if !same_bits(&self.rhs[m..], bi) {
            self.rhs[m..].copy_from_slice(bi);
            self.rhs_dirty = true;
        }
    }
    pub fn set_penalty(&mut self, penalty: &[f64]) {
        self.penalty.copy_from_slice(penalty);
        self.penalty_dirty = true;
    }

    /// Seeds row states and multipliers from `(x, y, z)` on the next solve,
    /// replacing the internal warm start.
    pub fn set_warm_start(&mut self, x: &[f64], y: &[f64], z: &[f64]) {
        self.warm_x.copy_from_slice(x);
        self.warm_y.copy_from_slice(y);
        self.warm_z.copy_from_slice(z);
        self.explicit_warm = true;
    }

    /// Drops the warm start: the next solve starts from an empty working set.
    pub fn reset_warm_start(&mut self) {
        self.have_solution = false;
    }

    pub fn solution(&self) -> &Solution {
        &self.sol
    }
    pub fn row_state(&self, i: usize) -> RowState {
        self.state[self.m + i]
    }
    pub fn proximal(&self) -> bool {
        self.eps > 0.0
    }
    pub fn prox_eps(&self) -> f64 {
        self.eps
    }
    pub fn prox_escalated(&self) -> bool {
        self.prox_escalated
    }
    /// Worst dropped-equality residual when the last solve returned
    /// [`Status::Infeasible`].
    pub fn eq_infeasibility(&self) -> f64 {
        self.eq_infeas
    }
    pub fn scaling_drift(&self) -> f64 {
        self.drift
    }
    pub fn rescaled(&self) -> bool {
        self.rescaled
    }
    pub fn rows_updated(&self) -> usize {
        self.rows_updated
    }
    pub fn refactored(&self) -> bool {
        self.refactored
    }
    pub fn refactors(&self) -> usize {
        self.refactors
    }

    fn update_tol(&mut self) {
        for i in 0..self.mp {
            self.tol[i] = (self.settings.eps_abs + self.settings.eps_rel * self.rhs[i].abs())
                * self.scale[i]
                * self.dr[i];
        }
    }

    /// `out ← L⁻ᵀ (u − v)`: x in the scaled frame.
    fn primal_from_u(&mut self, to_xc: bool) {
        let n = self.n;
        let out = if to_xc { &mut self.xc } else { &mut self.x };
        for k in 0..n {
            out[k] = self.u[k] - self.v[k];
        }
        chol_solve_lt(&self.chol, n, out);
    }

    pub fn solve(&mut self) -> &Solution {
        self.sol.iters = 0;
        self.sol.outer_iters = 0;
        self.refactors = 0;
        self.eq_infeas = 0.0;
        self.rows_updated = 0;
        self.refactored = false;
        self.rescaled = false;
        let mut rebuild = !self.settings.warm_start || !self.have_solution;
        let any_col = self.col_dirty.iter().any(|&c| c);
        let refresh = self.h_dirty || !self.scaled_valid || !self.settings.reuse_factorization;
        // Changed rows only re-solve their rows of M, unless the Ruiz drift
        // asks for a full rescale.
        if refresh || (any_col && !self.update_rows(&mut rebuild)) {
            self.rescale_matrices();
            if !self.factor(0.0) {
                return self.finish(Status::Numerics);
            }
            rebuild = true;
        }
        self.h_dirty = false;
        self.col_dirty.fill(false);
        let (m, mp) = (self.m, self.mp);
        if self.penalty_dirty {
            for i in 0..self.p {
                self.ws[i] = self.cscale * self.penalty[i] / self.dr[m + i];
                self.hi[m + i] = if self.ws[i].is_finite() {
                    self.ws[i] / self.scale[m + i]
                } else {
                    INF
                };
                // A saturated row turned hard has no cap left: active at its
                // old one.
                if self.state[m + i] == RowState::Saturated && !self.ws[i].is_finite() {
                    self.state[m + i] = RowState::Active;
                }
            }
            self.penalty_dirty = false;
            rebuild = true;
        }
        if self.rhs_dirty {
            self.rescale_vectors();
        }
        self.update_tol();
        if self.explicit_warm {
            self.explicit_warm = false;
            self.seed_working_set();
            rebuild = true;
        } else if !self.settings.warm_start || !self.have_solution {
            for s in &mut self.state[m..mp] {
                *s = RowState::Inactive;
            }
            self.lam_full.fill(0.0);
            self.xc.fill(0.0);
        } else {
            self.xc.copy_from_slice(&self.x);
        }

        let mut st = Status::Solved;
        let mut center_relaxed = false;
        let mut escalations = 0;
        self.prox_escalated = false;
        if rebuild {
            self.rebuild_working_set();
        }
        let rhs_changed = self.rhs_dirty;
        let mut outer = 0;
        while outer < self.settings.max_outer {
            self.sol.outer_iters += 1;
            self.form_rhs();
            if outer == 0
                && self.n_dropped > 0
                && (rebuild || rhs_changed)
                && self.settings.check_eq_consistency
                && !self.equalities_consistent()
            {
                return self.finish(Status::Infeasible);
            }
            let mut inner = 0;
            st = self.ldp(&mut inner);
            self.sol.iters += inner;
            if st == Status::Numerics
                && self.settings.eps_prox > 0.0
                && escalations < self.settings.prox_escalations
            {
                // Inner loop broke down: recenter at the current x, grow the
                // prox shift 100x (or turn it on), restart.
                escalations += 1;
                self.prox_escalated = true;
                for i in 0..self.w.len() {
                    self.lam_full[self.w[i]] = self.lam[i];
                }
                let mut eps_next = 100.0 * self.eps;
                if self.eps > 0.0 {
                    self.primal_from_u(true);
                } else {
                    self.xc.copy_from_slice(&self.x);
                    let n = self.n;
                    let dmax = (0..n).fold(0.0f64, |a, i| a.max(self.hs[i * n + i].abs()));
                    eps_next = self.settings.eps_prox * dmax.max(1.0);
                }
                if !self.factor(eps_next) {
                    return self.finish(Status::Numerics);
                }
                self.update_tol();
                self.rebuild_working_set();
                center_relaxed = false;
                outer += 1;
                continue;
            }
            if st != Status::Solved {
                return self.finish(st);
            }
            self.primal_from_u(false);
            if self.eps <= 0.0 {
                break;
            }
            // Outer loop converges when the prox center stops moving (user
            // frame).
            let mut diff: f64 = 0.0;
            for k in 0..self.n {
                diff = diff.max(((self.x[k] - self.xc[k]) / self.dx[k]).abs());
            }
            diff /= self.cscale;
            if self.eps * diff <= self.settings.prox_tol() {
                if center_relaxed {
                    center_relaxed = false;
                    self.xc.copy_from_slice(&self.x);
                    outer += 1;
                    continue;
                }
                break;
            }
            // Working set unchanged: over-relax the center, then confirm
            // with one exact step.
            if inner == 1 && self.settings.prox_relaxation > 1.0 {
                let r = self.settings.prox_relaxation;
                for k in 0..self.n {
                    self.xc[k] += r * (self.x[k] - self.xc[k]);
                }
                center_relaxed = true;
            } else {
                self.xc.copy_from_slice(&self.x);
                center_relaxed = false;
            }
            if outer + 1 == self.settings.max_outer {
                st = Status::MaxIter;
            }
            outer += 1;
        }
        self.finish(st)
    }

    /// Cholesky factor of `Hs + eps I` into `self.chol`; false if not PD.
    fn cholesky(&mut self, eps: f64) -> bool {
        let n = self.n;
        let (hs, l) = (&self.hs, &mut self.chol);
        for i in 0..n {
            for j in 0..=i {
                let mut s = hs[i * n + j];
                if i == j {
                    s += eps;
                }
                s -= dot(&l[i * n..i * n + j], &l[j * n..j * n + j]);
                if i == j {
                    if !(s > 0.0) {
                        return false;
                    }
                    l[i * n + i] = s.sqrt();
                } else {
                    l[i * n + j] = s / l[j * n + j];
                }
            }
        }
        true
    }

    /// Cholesky of the scaled H, doubling the prox shift until the pivots
    /// are acceptable; then `M = L⁻¹ Cᵀ`.
    fn factor(&mut self, eps_start: f64) -> bool {
        let n = self.n;
        let scale = (0..n).fold(0.0f64, |a, i| a.max(self.hs[i * n + i].abs()));
        self.eps = eps_start;
        for tries in 0..18 {
            let mut ok = self.cholesky(self.eps);
            if ok {
                let (mut pmin, mut pmax) = (INF, 0.0f64);
                for i in 0..n {
                    let piv = self.chol[i * n + i];
                    pmin = pmin.min(piv * piv);
                    pmax = pmax.max(piv * piv);
                }
                ok = pmin > self.settings.zero_tol * pmax && pmin > 0.0;
                if ok && self.settings.cond_iters > 0 && pmin < self.settings.zero_tol.sqrt() * pmax
                {
                    ok = self.min_eig_estimate() > self.settings.zero_tol * (scale + self.eps);
                }
            }
            if ok {
                break;
            }
            if self.settings.eps_prox <= 0.0 {
                return false;
            }
            self.eps = if self.eps > 0.0 {
                2.0 * self.eps
            } else {
                self.settings.eps_prox * scale.max(1.0)
            };
            if tries == 17 {
                return false;
            }
        }
        self.changed.clear();
        self.changed.extend_from_slice(&self.prim);
        self.solve_m_rows();
        for i in 0..self.mp {
            self.normalize_row(i);
        }
        self.rows_updated = self.mp;
        self.refactored = true;
        self.rhs_dirty = true;
        true
    }

    /// Rows `changed` of `M` (unnormalised) from the scaled constraints.
    fn solve_m_rows(&mut self) {
        let n = self.n;
        chol_solve_l_cols(
            &self.chol,
            n,
            &self.cts,
            &mut self.mt,
            &self.changed,
            &mut self.tbuf,
        );
    }

    /// Upper estimate of the smallest eigenvalue of the factored matrix.
    fn min_eig_estimate(&mut self) -> f64 {
        let n = self.n;
        for i in 0..n {
            self.eig_work[i] = 1.0 + i as f64 / n as f64;
        }
        let mut est = INF;
        for _ in 0..self.settings.cond_iters {
            let nrm = dot(&self.eig_work, &self.eig_work).sqrt();
            for v in &mut self.eig_work {
                *v /= nrm;
            }
            chol_solve_l(&self.chol, n, &mut self.eig_work);
            chol_solve_lt(&self.chol, n, &mut self.eig_work);
            est = 1.0 / dot(&self.eig_work, &self.eig_work).sqrt();
        }
        est
    }

    /// Normalises row `i` of `M` (a mirrored row: copies its partner's,
    /// which must be done already).
    fn normalize_row(&mut self, i: usize) {
        let n = self.n;
        let src = self.mirror[i];
        if src != NONE {
            let (head, tail) = self.mt.split_at_mut(i * n);
            for (d, s) in tail[..n].iter_mut().zip(&head[src * n..(src + 1) * n]) {
                *d = -*s;
            }
            self.scale[i] = self.scale[src];
            let nrm = self.rnrm[src];
            self.rnrm[i] = nrm;
            let w = self.ws[i - self.m];
            self.hi[i] = if w.is_finite() { w * nrm } else { INF };
            return;
        }
        let col = &mut self.mt[i * n..(i + 1) * n];
        let nrm = dot(col, col).sqrt();
        self.rnrm[i] = nrm;
        self.scale[i] = if nrm > 1e-300 { 1.0 / nrm } else { 1.0 };
        let s = self.scale[i];
        for v in col.iter_mut() {
            *v *= s;
        }
        self.hi[i] = if i < self.m {
            INF
        } else {
            let w = self.ws[i - self.m];
            if w.is_finite() { w * nrm } else { INF }
        };
    }

    /// Marks only rows that actually changed (`r` column-major, `rows × n`).
    fn set_rows(&mut self, r: &[f64], rows: usize, offset: usize) {
        let n = self.n;
        assert_eq!(r.len(), rows * n);
        // Column by column (contiguous in `r`): copy every entry, flag the
        // rows where one differed.
        let dirty = &mut self.col_dirty[offset..offset + rows];
        for (k, rk) in r.chunks_exact(rows.max(1)).enumerate().take(n) {
            for (i, (&v, d)) in rk.iter().zip(dirty.iter_mut()).enumerate() {
                let c = &mut self.ct[(offset + i) * n + k];
                *d |= *c != v;
                *c = v;
            }
        }
        // A changed row may have broken its pair: search again then.
        let (m, mp) = (self.m, self.mp);
        let broken = (m..mp).any(|j| {
            let i = self.partner[j];
            i != NONE
                && self.col_dirty[j]
                && (0..n).any(|k| self.ct[i * n + k] != -self.ct[j * n + k])
        });
        if broken {
            self.find_pairs();
        }
    }

    /// Pairs of negated inequality rows of `ct`, then [`Self::refresh_mirrors`].
    fn find_pairs(&mut self) {
        let (n, m, mp) = (self.n, self.m, self.mp);
        let mut pairs = Vec::new();
        let ct = &self.ct;
        find_pairs_by(
            mp - m,
            n,
            |i, c| ct[(m + i) * n + c],
            &mut pairs,
            &mut Vec::new(),
        );
        refill(&mut self.partner, mp, NONE);
        for (i, &j) in pairs.iter().enumerate() {
            if j != NONE {
                self.partner[m + i] = m + j;
            }
        }
        self.refresh_mirrors();
    }

    /// `mirror` / `prim` from the pairs whose row scalings agree (then the
    /// scaled rows, and their rows of `M`, are exact negations).
    fn refresh_mirrors(&mut self) {
        let mp = self.mp;
        refill(&mut self.mirror, mp, NONE);
        self.prim.clear();
        for j in 0..mp {
            let i = self.partner.get(j).copied().unwrap_or(NONE);
            if i != NONE && i < j && self.dr[i].to_bits() == self.dr[j].to_bits() {
                self.mirror[j] = i;
            } else {
                self.prim.push(j);
            }
        }
    }

    /// Refreshes the rows of `M` of changed constraints without refactoring
    /// H; false if Ruiz drift demands a full rescale.
    fn update_rows(&mut self, rebuild: &mut bool) -> bool {
        let n = self.n;
        for i in 0..self.mp {
            if !self.col_dirty[i] {
                continue;
            }
            for k in 0..n {
                self.cts[i * n + k] = self.dr[i] * self.dx[k] * self.ct[i * n + k];
            }
        }
        if self.settings.ruiz && self.settings.ruiz_refresh_ratio > 0.0 {
            self.drift = self.drift_pass();
            if self.drift > self.settings.ruiz_refresh_ratio {
                return false;
            }
        }
        self.changed.clear();
        for i in 0..self.mp {
            if self.col_dirty[i] && self.mirror[i] == NONE {
                self.changed.push(i);
            }
        }
        let mut sat_changed = false;
        self.solve_m_rows();
        // Mirrored rows last (their partner, a smaller row, is done).
        for i in 0..self.mp {
            if self.col_dirty[i] && self.mirror[i] != NONE {
                self.changed.push(i);
            }
        }
        for j in 0..self.changed.len() {
            let i = self.changed[j];
            self.normalize_row(i);
            self.rows_updated += 1;
            match self.state[i] {
                RowState::Active | RowState::Equality | RowState::Dropped => *rebuild = true,
                RowState::Saturated => sat_changed = true,
                RowState::Inactive => {}
            }
        }
        if sat_changed && !*rebuild {
            self.u_s.fill(0.0);
            for i in self.m..self.mp {
                if self.state[i] == RowState::Saturated {
                    axmy(&mut self.u_s, self.hi[i], &self.mt[i * n..(i + 1) * n]);
                }
            }
        }
        true
    }

    /// Recomputes v and d after c, rhs or the prox center change.
    fn form_rhs(&mut self) {
        let n = self.n;
        self.v.copy_from_slice(&self.cs);
        if self.eps > 0.0 {
            axmy(&mut self.v, self.eps, &self.xc);
        }
        chol_solve_l(&self.chol, n, &mut self.v);
        mat_vec_mirrored(&self.mt, n, &self.v, &mut self.d, &self.prim, &self.mirror);
        for i in 0..self.mp {
            self.d[i] += self.scale[i] * self.rhss[i];
        }
        self.rhs_dirty = false;
    }

    /// One Ruiz pass over the scaled matrices into `fx`, `fr`; returns how
    /// far they are from equilibrated.
    fn scaling_pass(&mut self) -> f64 {
        let n = self.n;
        // Hs is symmetric: column maxima = row maxima.
        for k in 0..n {
            self.fx[k] = max_abs(&self.hs[k * n..(k + 1) * n]);
        }
        // A mirrored row has its partner's magnitudes.
        for j in 0..self.mp {
            let src = self.mirror[j];
            if src != NONE {
                self.fr[j] = self.fr[src];
                continue;
            }
            let col = &self.cts[j * n..(j + 1) * n];
            fold_max_abs(&mut self.fx, col);
            self.fr[j] = max_abs(col);
        }
        ruiz_factors(&mut self.fx).max(ruiz_factors(&mut self.fr))
    }

    /// How far the scaled matrices are from equilibrated: the largest
    /// `max(r, 1/r)` over the squared Ruiz factors `r` a [`Self::scaling_pass`]
    /// would produce, without forming them (`r = 1 / limit(max |·|)`).
    fn drift_pass(&mut self) -> f64 {
        let n = self.n;
        for k in 0..n {
            self.fx[k] = max_abs(&self.hs[k * n..(k + 1) * n]);
        }
        let (mut lo, mut hi) = (1.0f64, 1.0f64);
        for j in 0..self.mp {
            if self.mirror[j] != NONE {
                continue;
            }
            let col = &self.cts[j * n..(j + 1) * n];
            fold_max_abs(&mut self.fx, col);
            let l = ruiz_limit_scaling(max_abs(col));
            lo = lo.min(l);
            hi = hi.max(l);
        }
        for &v in &self.fx {
            let l = ruiz_limit_scaling(v);
            lo = lo.min(l);
            hi = hi.max(l);
        }
        hi.max(1.0 / lo)
    }

    /// Applies the current scaling; re-equilibrates from the user frame
    /// (preserving x) when invalid or drifted.
    fn rescale_matrices(&mut self) {
        self.apply_matrix_scaling();
        if !self.settings.ruiz {
            return;
        }
        let mut refresh = !self.scaled_valid;
        if !refresh && self.settings.ruiz_refresh_ratio > 0.0 {
            self.drift = self.drift_pass();
            refresh = self.drift > self.settings.ruiz_refresh_ratio;
        }
        if refresh {
            let n = self.n;
            for k in 0..n {
                self.xu[k] = self.dx[k] * self.x[k];
            }
            self.dx.fill(1.0);
            self.dr.fill(1.0);
            self.cscale = 1.0;
            self.refresh_mirrors();
            self.apply_matrix_scaling();
            for _ in 0..self.settings.ruiz_max_iter {
                if self.scaling_pass() <= self.settings.ruiz_tol {
                    break;
                }
                for (i, row) in self.hs.chunks_exact_mut(n).enumerate() {
                    let fi = self.fx[i];
                    for (h, fj) in row.iter_mut().zip(&self.fx) {
                        *h = fi * *h * fj;
                    }
                }
                for (j, col) in self.cts.chunks_exact_mut(n).enumerate() {
                    let fr = self.fr[j];
                    for (c, fk) in col.iter_mut().zip(&self.fx) {
                        *c = fk * *c * fr;
                    }
                }
                for k in 0..n {
                    self.dx[k] *= self.fx[k];
                }
                for j in 0..self.mp {
                    self.dr[j] *= self.fr[j];
                }
                // Cost scaling: 1 / max(1, mean column max).
                let mut mean = 0.0;
                for k in 0..n {
                    mean += max_abs(&self.hs[k * n..(k + 1) * n]);
                }
                mean /= (n as f64).max(1.0);
                let gamma = 1.0 / mean.max(1.0);
                for v in &mut self.hs {
                    *v *= gamma;
                }
                self.cscale *= gamma;
            }
            self.drift = 1.0;
            self.scaled_valid = true;
            self.rescaled = true;
            for k in 0..n {
                self.x[k] = self.xu[k] / self.dx[k];
            }
            for i in 0..self.p {
                self.ws[i] = self.cscale * self.penalty[i] / self.dr[self.m + i];
            }
        }
        self.rhs_dirty = true;
    }

    fn apply_matrix_scaling(&mut self) {
        let n = self.n;
        for (i, (hs, hm)) in self
            .hs
            .chunks_exact_mut(n)
            .zip(self.hm.chunks_exact(n))
            .enumerate()
        {
            let ci = self.cscale * self.dx[i];
            for ((h, m), dj) in hs.iter_mut().zip(hm).zip(&self.dx) {
                *h = ci * m * dj;
            }
        }
        for (j, (cts, ct)) in self
            .cts
            .chunks_exact_mut(n)
            .zip(self.ct.chunks_exact(n))
            .enumerate()
        {
            let dr = self.dr[j];
            for ((c, a), dk) in cts.iter_mut().zip(ct).zip(&self.dx) {
                *c = dk * a * dr;
            }
        }
        for i in 0..self.p {
            self.ws[i] = self.cscale * self.penalty[i] / self.dr[self.m + i];
        }
    }

    fn rescale_vectors(&mut self) {
        for k in 0..self.n {
            self.cs[k] = self.cscale * self.dx[k] * self.c[k];
        }
        for i in 0..self.mp {
            self.rhss[i] = self.dr[i] * self.rhs[i];
        }
    }

    /// Solves the kept equalities and checks the dropped ones agree.
    fn equalities_consistent(&mut self) -> bool {
        let n = self.n;
        let k = self.n_eq;
        for i in 0..k {
            self.work[i] = -self.d[self.w[i]];
        }
        ldl_solve(
            &self.l,
            self.kmax,
            &self.dd,
            k,
            &mut self.work,
            &mut self.dir,
        );
        self.xu.fill(0.0);
        for i in 0..k {
            let r = self.w[i];
            axmy(&mut self.xu, self.dir[i], &self.mt[r * n..(r + 1) * n]);
        }
        let (mut worst, mut worst_kept): (f64, f64) = (0.0, 0.0);
        for i in 0..self.m {
            let r = ((dot(&self.mt[i * n..(i + 1) * n], &self.xu) - self.d[i])
                / (self.scale[i] * self.dr[i]))
                .abs();
            if self.state[i] == RowState::Dropped {
                worst = worst.max(r);
            } else {
                worst_kept = worst_kept.max(r);
            }
        }
        let tol = self.settings.eps_abs + self.settings.eps_rel * max_abs(&self.rhs[..self.m]);
        if worst_kept > tol || worst <= tol + worst_kept {
            self.eq_infeas = 0.0;
            return true;
        }
        self.eq_infeas = worst;
        false
    }

    #[inline]
    fn lo(&self, row: usize) -> f64 {
        if row < self.m { -INF } else { 0.0 }
    }

    /// Appends a row and extends the LDLᵀ of the working-set Gram matrix;
    /// false if dependent.
    fn add_row(&mut self, row: usize, lam: f64) -> bool {
        let n = self.n;
        let k = self.w.len();
        let s = self.kmax;
        if k >= s {
            self.w.push(row);
            return false;
        }
        let mr = &self.mt[row * n..(row + 1) * n];
        for j in 0..k {
            let wj = self.w[j];
            let g = dot(&self.mt[wj * n..(wj + 1) * n], mr);
            self.gram[k * s + j] = g;
            self.gram[j * s + k] = g;
        }
        self.gram[k * s + k] = dot(mr, mr);
        self.w.push(row);
        self.lam[k] = lam;
        self.refactor_from(k)
    }

    /// Recomputes rows `r..` of `L D Lᵀ = Gram` from scratch.
    fn refactor_from(&mut self, r: usize) -> bool {
        let k = self.w.len();
        let s = self.kmax;
        let mut ok = true;
        for i in r..k {
            let mut d = self.gram[i * s + i];
            if i > 0 {
                self.work[..i].copy_from_slice(&self.gram[i * s..i * s + i]);
                unit_solve_l(&self.l, s, i, &mut self.work);
                let mut acc = 0.0;
                for j in 0..i {
                    let lij = self.work[j] / self.dd[j];
                    self.l[i * s + j] = lij;
                    acc += lij * self.work[j];
                }
                d -= acc;
            }
            self.dd[i] = d;
            if d <= self.settings.sing_tol {
                ok = false;
            }
        }
        ok
    }

    /// Deletes working-set row `r`; rank-one update of the trailing block,
    /// falling back to [`Self::refactor_from`].
    fn remove_row(&mut self, r: usize) {
        self.removed = true;
        let s = self.kmax;
        let k = self.w.len();
        let t = k - 1 - r;
        let mut alpha = self.dd[r];
        for i in 0..t {
            self.work[i] = self.l[(r + 1 + i) * s + r];
        }
        for i in r..k - 1 {
            self.w[i] = self.w[i + 1];
            self.lam[i] = self.lam[i + 1];
            self.dd[i] = self.dd[i + 1];
        }
        for i in r..k - 1 {
            for j in 0..r {
                self.l[i * s + j] = self.l[(i + 1) * s + j];
            }
            for j in r..i {
                self.l[i * s + j] = self.l[(i + 1) * s + j + 1];
            }
        }
        for i in r..k - 1 {
            for j in 0..k {
                self.gram[i * s + j] = self.gram[(i + 1) * s + j];
            }
        }
        for j in r..k - 1 {
            for i in 0..k - 1 {
                self.gram[i * s + j] = self.gram[i * s + j + 1];
            }
        }
        self.w.pop();
        let mut ok = alpha > 0.0;
        if ok {
            for j in 0..t {
                let jj = r + j;
                let p = self.work[j];
                let dnew = self.dd[jj] + alpha * p * p;
                if !(dnew > self.settings.sing_tol) {
                    ok = false;
                    break;
                }
                let beta = alpha * p / dnew;
                alpha *= self.dd[jj] / dnew;
                self.dd[jj] = dnew;
                for i in j + 1..t {
                    self.work[i] -= p * self.l[(r + i) * s + jj];
                    self.l[(r + i) * s + jj] += beta * self.work[i];
                }
            }
        }
        if !ok {
            self.refactor_from(r);
        }
    }

    /// Keeps `u_s` (the saturated rows' contribution to u) in sync.
    fn set_state(&mut self, row: usize, s: RowState) {
        let n = self.n;
        let cur = self.state[row];
        let mr = &self.mt[row * n..(row + 1) * n];
        if cur == RowState::Saturated && s != RowState::Saturated {
            axmy(&mut self.u_s, -self.hi[row], mr);
        }
        if s == RowState::Saturated && cur != RowState::Saturated {
            axmy(&mut self.u_s, self.hi[row], mr);
        }
        self.state[row] = s;
    }

    /// Classifies explicit warm-start duals into row states.
    fn seed_working_set(&mut self) {
        for k in 0..self.n {
            self.x[k] = self.warm_x[k] / self.dx[k];
        }
        self.xc.copy_from_slice(&self.x);
        let tol = self.settings.eps_abs;
        let m = self.m;
        for i in 0..self.mp {
            let to_lam = self.cscale / (self.scale[i] * self.dr[i]);
            if i < m {
                self.state[i] = RowState::Equality;
                self.lam_full[i] = self.warm_y[i] * to_lam;
                continue;
            }
            let z = self.warm_z[i - m];
            if self.hi[i].is_finite() && z >= self.penalty[i - m] - tol {
                self.state[i] = RowState::Saturated;
                self.lam_full[i] = self.hi[i];
            } else if z > tol {
                self.state[i] = RowState::Active;
                self.lam_full[i] = z * to_lam;
            } else {
                self.state[i] = RowState::Inactive;
                self.lam_full[i] = 0.0;
            }
        }
    }

    /// Rebuilds the working set from row states: equalities first
    /// (dependent ones dropped), then active rows (dependent or excess ones
    /// demoted).
    fn rebuild_working_set(&mut self) {
        let n = self.n;
        self.w.clear();
        self.u_s.fill(0.0);
        self.n_dropped = 0;
        for i in 0..self.m {
            if self.state[i] == RowState::Dropped {
                self.state[i] = RowState::Equality;
            }
            if !self.add_row(i, self.lam_full[i]) {
                self.w.pop();
                self.state[i] = RowState::Dropped;
                self.n_dropped += 1;
            }
        }
        self.n_eq = self.w.len();
        for i in self.m..self.mp {
            match self.state[i] {
                RowState::Saturated => {
                    axmy(&mut self.u_s, self.hi[i], &self.mt[i * n..(i + 1) * n]);
                }
                RowState::Active => {
                    let lam = self.lam_full[i].max(0.0).min(self.hi[i]);
                    if !self.add_row(i, lam) || self.w.len() > n {
                        self.w.pop();
                        self.state[i] = RowState::Inactive;
                        if self.hi[i].is_finite() && lam > 0.5 * self.hi[i] {
                            self.state[i] = RowState::Saturated;
                            axmy(&mut self.u_s, self.hi[i], &self.mt[i * n..(i + 1) * n]);
                        }
                    }
                }
                _ => {}
            }
        }
    }

    /// Repair: re-adds the current working set from scratch in row order.
    fn refactor_working_set(&mut self) {
        let n = self.n;
        self.refactors += 1;
        for i in 0..self.w.len() {
            self.lam_full[self.w[i]] = self.lam[i];
        }
        self.rows.clear();
        self.rows.extend_from_slice(&self.w);
        self.rows.sort_unstable();
        self.w.clear();
        self.n_eq = 0;
        for j in 0..self.rows.len() {
            let row = self.rows[j];
            let eq = row < self.m;
            if !self.add_row(row, self.lam_full[row]) {
                self.w.pop();
                if eq {
                    self.state[row] = RowState::Dropped;
                    self.n_dropped += 1;
                } else {
                    let sat = self.hi[row].is_finite() && self.lam_full[row] > 0.5 * self.hi[row];
                    self.state[row] = if sat {
                        RowState::Saturated
                    } else {
                        RowState::Inactive
                    };
                    self.lam_full[row] = if sat { self.hi[row] } else { 0.0 };
                }
            } else if eq {
                self.n_eq += 1;
            }
        }
        self.u_s.fill(0.0);
        for i in self.m..self.mp {
            if self.state[i] == RowState::Saturated {
                axmy(&mut self.u_s, self.hi[i], &self.mt[i * n..(i + 1) * n]);
            }
        }
    }

    /// Multipliers that make every working-set row tight.
    fn compute_csp(&mut self) {
        let n = self.n;
        let k = self.w.len();
        for i in 0..k {
            let row = self.w[i];
            self.work[i] = dot(&self.mt[row * n..(row + 1) * n], &self.u_s) - self.d[row];
        }
        ldl_solve(
            &self.l,
            self.kmax,
            &self.dd,
            k,
            &mut self.work,
            &mut self.lam_star,
        );
    }

    /// Steps lam toward lam_star until a multiplier hits a bound; removes
    /// that row. Returns whether a row was removed.
    fn blocking_step(&mut self) -> bool {
        let k = self.w.len();
        let mut alpha = 1.0;
        let mut block = usize::MAX;
        let mut block_hi = false;
        for i in 0..k {
            let row = self.w[i];
            let (li, ls) = (self.lam[i], self.lam_star[i]);
            let lo = self.lo(row);
            if ls < lo {
                let a = (li - lo) / (li - ls);
                if a < alpha {
                    alpha = a;
                    block = i;
                    block_hi = false;
                }
            } else if ls > self.hi[row] {
                let a = (self.hi[row] - li) / (ls - li);
                if a < alpha {
                    alpha = a;
                    block = i;
                    block_hi = true;
                }
            }
        }
        if block == usize::MAX {
            self.lam[..k].copy_from_slice(&self.lam_star[..k]);
            return false;
        }
        for i in 0..k {
            self.lam[i] += alpha * (self.lam_star[i] - self.lam[i]);
        }
        let row = self.w[block];
        self.set_state(
            row,
            if block_hi {
                RowState::Saturated
            } else {
                RowState::Inactive
            },
        );
        self.lam_full[row] = if block_hi { self.hi[row] } else { 0.0 };
        self.remove_row(block);
        true
    }

    /// Dependent working set: move multipliers along the null direction
    /// until one hits a bound. No blocker = infeasible.
    fn singular_step(&mut self, sign: f64) -> Status {
        let s = self.kmax;
        let k = self.w.len() - 1;
        for i in 0..k {
            self.dir[i] = -self.l[k * s + i];
        }
        unit_solve_lt(&self.l, s, k, &mut self.dir);
        self.dir[k] = 1.0;
        let mut alpha = INF;
        let mut block = usize::MAX;
        let mut block_hi = false;
        for i in 0..=k {
            let row = self.w[i];
            let pi = sign * self.dir[i];
            if pi > 0.0 && self.hi[row].is_finite() {
                let a = (self.hi[row] - self.lam[i]) / pi;
                if a < alpha {
                    alpha = a;
                    block = i;
                    block_hi = true;
                }
            } else if pi < 0.0 && self.lo(row).is_finite() {
                let a = (self.lam[i] - self.lo(row)) / -pi;
                if a < alpha {
                    alpha = a;
                    block = i;
                    block_hi = false;
                }
            }
        }
        if block == usize::MAX {
            return Status::Infeasible;
        }
        for i in 0..=k {
            self.lam[i] += alpha * sign * self.dir[i];
        }
        let row = self.w[block];
        self.set_state(
            row,
            if block_hi {
                RowState::Saturated
            } else {
                RowState::Inactive
            },
        );
        self.lam_full[row] = if block_hi { self.hi[row] } else { 0.0 };
        self.remove_row(block);
        Status::Solved
    }

    fn last_pivot_singular(&self) -> bool {
        let k = self.w.len();
        k > 0 && self.dd[k - 1] <= self.settings.sing_tol
    }

    /// `u ← u_s − Σ lam_i M_{W_i}`, `mu ← M u − d`.
    fn form_u_mu(&mut self) {
        let n = self.n;
        self.u.copy_from_slice(&self.u_s);
        for i in 0..self.w.len() {
            let r = self.w[i];
            axmy(&mut self.u, self.lam[i], &self.mt[r * n..(r + 1) * n]);
        }
        self.form_mu();
    }

    fn form_mu(&mut self) {
        mat_vec_mirrored(
            &self.mt,
            self.n,
            &self.u,
            &mut self.mu,
            &self.prim,
            &self.mirror,
        );
        for i in 0..self.mp {
            self.mu[i] -= self.d[i];
        }
    }

    fn ldp(&mut self, iters: &mut usize) -> Status {
        let n = self.n;
        // +1: new row came from inactive (lam rising from 0); -1: from
        // saturated (falling from hi).
        let mut singular_sign = if self.last_pivot_singular() { 1.0 } else { 0.0 };
        let mut best_dual = -INF;
        let mut stalled = 0;
        let mut tried_repair = false;
        self.removed = false;
        *iters = 1;
        while *iters < self.settings.max_iter {
            if singular_sign != 0.0 {
                let st = self.singular_step(singular_sign);
                if st != Status::Solved {
                    return st;
                }
                if !self.last_pivot_singular() {
                    singular_sign = 0.0;
                }
                *iters += 1;
                continue;
            }
            self.compute_csp();
            if self.blocking_step() {
                *iters += 1;
                continue;
            }
            self.form_u_mu();
            // Up to two refinement solves so working-set rows are tight to
            // 0.1 tol.
            for _ in 0..2 {
                let k = self.w.len();
                let mut worst_w: f64 = 0.0;
                for i in 0..k {
                    let row = self.w[i];
                    worst_w = worst_w.max(self.mu[row].abs() / self.tol[row]);
                }
                if worst_w <= 0.1 {
                    break;
                }
                for i in 0..k {
                    self.work[i] = self.mu[self.w[i]];
                }
                ldl_solve(
                    &self.l,
                    self.kmax,
                    &self.dd,
                    k,
                    &mut self.work,
                    &mut self.dir,
                );
                for i in 0..k {
                    self.lam[i] += self.dir[i];
                    let r = self.w[i];
                    axmy(&mut self.u, self.dir[i], &self.mt[r * n..(r + 1) * n]);
                }
                self.form_mu();
            }
            {
                let mut dual = -0.5 * dot(&self.u, &self.u);
                for i in 0..self.w.len() {
                    dual -= self.d[self.w[i]] * self.lam[i];
                }
                for i in self.m..self.mp {
                    if self.state[i] == RowState::Saturated {
                        dual -= self.d[i] * self.hi[i];
                    }
                }
                // Cycle guard: no dual progress since a removal → refactor
                // once, then give up.
                let progressed =
                    !best_dual.is_finite() || dual - best_dual > self.settings.progress_tol;
                let removed = self.removed;
                self.removed = false;
                if !progressed && removed {
                    stalled += 1;
                    if stalled > self.settings.cycle_tol {
                        if tried_repair {
                            return Status::Numerics;
                        }
                        tried_repair = true;
                        self.refactor_working_set();
                        stalled = 0;
                        best_dual = -INF;
                        singular_sign = if self.last_pivot_singular() { 1.0 } else { 0.0 };
                        *iters += 1;
                        continue;
                    }
                } else if progressed {
                    best_dual = dual;
                    stalled = 0;
                }
            }
            // Most violated inactive row, or saturated row whose constraint
            // has gone slack.
            let mut add = usize::MAX;
            let mut worst = 1.0;
            for i in self.m..self.mp {
                let v = match self.state[i] {
                    RowState::Inactive => self.mu[i] / self.tol[i],
                    RowState::Saturated => -self.mu[i] / self.tol[i],
                    _ => continue,
                };
                if v > worst {
                    worst = v;
                    add = i;
                }
            }
            if add == usize::MAX {
                // Optimal. Refactor once first if the factorization looks
                // degraded.
                let k = self.w.len();
                let min_d = self.dd[..k].iter().fold(INF, |a, &b| a.min(b));
                if k > 2 && !tried_repair && min_d < self.settings.refactor_tol {
                    tried_repair = true;
                    self.refactor_working_set();
                    singular_sign = if self.last_pivot_singular() { 1.0 } else { 0.0 };
                    *iters += 1;
                    continue;
                }
                for i in 0..k {
                    self.lam_full[self.w[i]] = self.lam[i];
                }
                return Status::Solved;
            }
            if self.w.len() > n {
                return Status::Numerics;
            }
            let from_sat = self.state[add] == RowState::Saturated;
            let lam0 = if from_sat { self.hi[add] } else { 0.0 };
            self.set_state(add, RowState::Active);
            if !self.add_row(add, lam0) {
                singular_sign = if from_sat { -1.0 } else { 1.0 };
            }
            *iters += 1;
        }
        Status::MaxIter
    }

    /// Unscales the solution and computes residuals and objectives in the
    /// user frame.
    fn finish(&mut self, st: Status) -> &Solution {
        let (n, m, p) = (self.n, self.m, self.p);
        let sol = &mut self.sol;
        sol.status = st;
        for k in 0..n {
            sol.x[k] = self.dx[k] * self.x[k];
        }
        sol.n_active = 0;
        sol.n_saturated = 0;
        for i in 0..self.mp {
            let lam = match self.state[i] {
                RowState::Active | RowState::Equality => {
                    self.lam_full[i] * self.scale[i] * self.dr[i] / self.cscale
                }
                RowState::Saturated => self.penalty[i - m],
                _ => 0.0,
            };
            if i < m {
                sol.y[i] = lam;
            } else {
                sol.z[i - m] = lam;
                match self.state[i] {
                    RowState::Active => sol.n_active += 1,
                    RowState::Saturated => sol.n_saturated += 1,
                    _ => {}
                }
            }
        }
        self.have_solution = st == Status::Solved;
        mat_vec_mirrored(&self.ct, n, &sol.x, &mut self.res, &self.prim, &self.mirror);
        for i in 0..self.mp {
            self.res[i] -= self.rhs[i];
        }
        let mut pen_t = 0.0;
        for i in 0..p {
            let hard = !self.penalty[i].is_finite();
            sol.t[i] = if hard { 0.0 } else { self.res[m + i].max(0.0) };
            sol.z_t[i] = if hard {
                INF
            } else {
                self.penalty[i] - sol.z[i]
            };
            if !hard {
                pen_t += self.penalty[i] * sol.t[i];
            }
        }
        mat_vec(&self.hm, n, &sol.x, &mut self.w_hx);
        let xhx = dot(&sol.x, &self.w_hx);
        for k in 0..n {
            self.w_hx[k] += self.c[k];
        }
        for i in 0..self.mp {
            let lam = if i < m { sol.y[i] } else { sol.z[i - m] };
            if lam != 0.0 {
                axmy(&mut self.w_hx, -lam, &self.ct[i * n..(i + 1) * n]);
            }
        }
        sol.dual_res = max_abs(&self.w_hx);
        sol.primal_res = max_abs(&self.res[..m]);
        sol.primal_obj = 0.5 * xhx + dot(&self.c, &sol.x) + pen_t;
        let dual_obj = -0.5 * xhx - dot(&self.rhs[..m], &sol.y) - dot(&self.rhs[m..], &sol.z);
        sol.duality_gap = (sol.primal_obj - dual_obj).abs();
        &self.sol
    }
}

/// `x ← (L D Lᵀ)⁻¹ rhs` for the leading `k × k` block (`rhs` is
/// overwritten).
fn ldl_solve(l: &[f64], s: usize, d: &[f64], k: usize, rhs: &mut [f64], x: &mut [f64]) {
    if k == 0 {
        return;
    }
    unit_solve_l(l, s, k, rhs);
    for i in 0..k {
        x[i] = rhs[i] / d[i];
    }
    unit_solve_lt(l, s, k, x);
}
