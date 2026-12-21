//! Dense dual active-set QP solver: a Rust port of the core of DAQP
//! (Arnström, Bemporad & Axehill, "A Dual Active-Set Solver for Embedded
//! Quadratic Programming Using Recursive LDLᵀ Updates", IEEE TAC 2022;
//! <https://github.com/darnstrom/daqp>, MIT license, ported from v0.12.1).
//!
//! Plain slices only, no linear-algebra crate. For a QP given as separate
//! equality / inequality matrices in column-major order (nalgebra's layout),
//! with change detection and stage-shifted warm starts, see
//! [`crate::dense::DenseQp`].
//!
//! Problem:
//!
//! ```text
//!   min  ½ xᵀ H x + fᵀ x     s.t.  bl ≤ A x ≤ bu
//! ```
//!
//! with `H` positive semidefinite (a singular `H` is handled by proximal
//! iterations, [`Settings::eps_prox`]). A row with `bl == bu` is an
//! equality. Matrices are row-major. The QP is turned into the least-distance problem
//! `min ½‖u‖²  s.t.  dl ≤ M u ≤ du` with `H = RᵀR`, `M = A R⁻¹` (rows
//! normalised), `u = R x + v`, `v = R⁻ᵀ f`, whose dual is solved by adding /
//! removing one constraint per iteration while an LDLᵀ factorisation of
//! `M_W M_Wᵀ` is updated recursively.
//!
//! Ported: the LDP transformation, the main loop (`daqp_ldp`), the recursive
//! LDLᵀ updates with pivoting and pivot refinement, the singular-direction
//! step, the cycle guard, iterative refinement, and hot start (working set
//! and factors kept between solves), soft constraints with linear (L1) and
//! quadratic weights ([`Daqp::set_soft_weights`], [`Daqp::set_soft`]). Not
//! ported: simple bounds as a separate class, branch and bound, hierarchical QPs, AVIs,
//! equality elimination, multistage
//! (for OCPs see [`crate::ocp`], which builds the least-distance
//! problem by a Riccati recursion and solves it with this solver).

// Index loops mirror the C original; rewriting them as iterator chains would
// obscure the correspondence.
#![allow(
    clippy::needless_range_loop,
    clippy::explicit_counter_loop,
    clippy::too_many_arguments
)]

const ACTIVE: u8 = 1;
const LOWER: u8 = 2;
const IMMUTABLE: u8 = 4;
/// Row of `M` that is (numerically) zero: never enters the working set.
const ZERO_ROW: u8 = 8;
/// Equality detected from `bl == bu`.
const AUTO_EQ: u8 = 16;
/// Dependent on the working set: not a blocking constraint (proximal step).
const SET_ASIDE: u8 = 32;
/// Soft constraint with a linear weight whose slack is zero (|λ| ≤ w).
const SLACK_FIXED: u8 = 64;
/// The slack state switched without a primal step (ping-pong guard).
const SLACK_SWITCHED: u8 = 128;
/// Free soft slacks only carry rounding along a singular direction below
/// this fraction of it (DAQP_SOFT_CURV_TOL).
const SOFT_CURV_TOL: f64 = 1.5e-8;

const NONE: usize = usize::MAX;
const INF: f64 = 1e30;
const REFINE_PIVOT: f64 = 1e-6;
const PIVOT_REFINE_GAIN: f64 = 1e2;
const PIVOT_REFINE_DECREASE: f64 = 0.1;
const ADD_NOISE_GAIN: f64 = 10.0;
const REFINE_COND: f64 = 1e6;
/// Up to this many variables the factor of `H` and `M` are formed with
/// dense loops on stack arrays (the sparse-extent bookkeeping costs more
/// than it saves on small problems).
const DENSE_N: usize = 16;
type Small = [[f64; DENSE_N]; DENSE_N];

/// The square factor of the small dense path (set while `rinv_small`).
#[inline(always)]
fn su(u: &Option<Box<Small>>) -> &Small {
    u.as_deref().expect("small dense factor")
}

/// Cholesky factor `R` of `sym(H) + eps I` (upper), then its inverse, in
/// `u` (rows `0..n`, columns `i..n`); `rn2[i]` is the squared norm of row
/// `i` of the inverse. Returns the smallest and largest pivot, or `None`
/// for a pivot below `zero_tol`.
fn chol_inv_small(
    h: &[f64],
    n: usize,
    eps: f64,
    zero_tol: f64,
    u: &mut Small,
    rn2: &mut [f64; DENSE_N],
) -> Option<(f64, f64)> {
    assert!(n <= DENSE_N && h.len() >= n * n);
    for i in 0..n {
        let hi = &h[i * n..(i + 1) * n];
        let ui = &mut u[i];
        ui[i] = hi[i] + eps;
        for j in i + 1..n {
            ui[j] = 0.5 * (hi[j] + h[j * n + i]);
        }
    }
    let (mut min_piv, mut max_piv) = (f64::INFINITY, 0.0f64);
    for i in 0..n {
        let piv = u[i][i];
        if piv.is_nan() || piv <= zero_tol {
            return None;
        }
        min_piv = min_piv.min(piv);
        max_piv = max_piv.max(piv);
        let p = piv.sqrt();
        let inv = 1.0 / p;
        u[i][i] = p;
        for j in i + 1..n {
            u[i][j] *= inv;
        }
        let (top, bot) = u.split_at_mut(i + 1);
        let ri = &top[i];
        for k in i + 1..n {
            let rik = ri[k];
            if rik != 0.0 {
                let rk = &mut bot[k - i - 1];
                for j in k..n {
                    rk[j] -= rik * ri[j];
                }
            }
        }
    }
    // Rinv[i][j] = -(sum_{k=i+1..=j} R[i][k] Rinv[k][j]) / R[i][i]
    for i in (0..n).rev() {
        let (top, bot) = u.split_at_mut(i + 1);
        let ri = &mut top[i];
        let inv = 1.0 / ri[i];
        let mut nrm = inv * inv;
        // Right to left: column j reads R[i][k] for k <= j only, which are
        // not replaced yet.
        for j in (i + 1..n).rev() {
            let mut s = ri[j] * bot[j - i - 1][j];
            for k in i + 1..j {
                s += ri[k] * bot[k - i - 1][j];
            }
            let v = -s * inv;
            ri[j] = v;
            nrm += v * v;
        }
        ri[i] = inv;
        rn2[i] = nrm;
    }
    Some((min_piv, max_piv))
}

/// Length of `row` up to its last nonzero.
#[inline(always)]
fn last_nonzero(row: &[f64]) -> usize {
    match row.last() {
        Some(&x) if x != 0.0 => row.len(),
        _ => row.iter().rposition(|&x| x != 0.0).map_or(0, |p| p + 1),
    }
}

/// Row `i` of the upper Cholesky factor in the packed `r` (rows `< i`
/// done, row `i` holding `H`): `r[i][j] -= Σ_{k<i} R[k][i] R[k][j]`, `j ≥ i`,
/// four columns at a time (ascending `k`, as the right-looking update).
fn chol_row_tile(r: &mut [f64], n: usize, i: usize) {
    let off = |k: usize| (2 * n - k - 1) * k / 2;
    let base = off(i);
    let mut j = i;
    // Eight columns per pass: two independent chains of four sums.
    while j + 8 <= n {
        let mut acc: [f64; 8] = r[base + j..base + j + 8].try_into().unwrap();
        let mut p = 0; // off(k)
        for k in 0..i {
            let x = r[p + i];
            let rk: &[f64; 8] = r[p + j..p + j + 8].try_into().unwrap();
            for c in 0..8 {
                acc[c] -= x * rk[c];
            }
            p += n - k - 1;
        }
        r[base + j..base + j + 8].copy_from_slice(&acc);
        j += 8;
    }
    while j < n {
        let w = (n - j).min(4);
        let mut acc = [0.0f64; 4];
        acc[..w].copy_from_slice(&r[base + j..base + j + w]);
        let mut p = 0;
        for k in 0..i {
            let x = r[p + i];
            for c in 0..w {
                acc[c] -= x * r[p + j + c];
            }
            p += n - k - 1;
        }
        r[base + j..base + j + w].copy_from_slice(&acc[..w]);
        j += w;
    }
}

/// Row `i` of the product `R[i][i+1..] · R⁻¹[i+1.., ..]` for the packed
/// upper triangular `r` that holds `R` in its rows `≤ i` and the inverse in
/// the rows below: `sc[j] = Σ_{k=i+1..=j} R[i][k] R⁻¹[k][j]`, `j > i`,
/// four columns at a time (ascending `k`, as the row-by-row update).
fn inv_row_tile(r: &[f64], n: usize, i: usize, sc: &mut [f64]) {
    let off = |k: usize| (2 * n - k - 1) * k / 2;
    let ri = &r[off(i) + i..off(i) + n];
    let mut j = i + 1;
    while j + 3 < n {
        let mut acc = [0.0f64; 4];
        // R⁻¹[k][j] is at off(k) + j; off(k + 1) = off(k) + n - k - 1
        let mut p = off(i + 1) + j;
        let mut step = n - i - 2;
        for &x in &ri[1..=j - i] {
            let rk: &[f64; 4] = r[p..p + 4].try_into().unwrap();
            for c in 0..4 {
                acc[c] += x * rk[c];
            }
            p += step;
            step -= 1;
        }
        // k = j+1..j+3 reach only the columns right of k
        for t in 1..4 {
            let x = ri[j + t - i];
            for c in t..4 {
                acc[c] += x * r[p + c];
            }
            p += step;
            step = step.saturating_sub(1);
        }
        sc[j..j + 4].copy_from_slice(&acc);
        j += 4;
    }
    for jj in j..n {
        let mut acc = 0.0;
        let mut p = off(i + 1) + jj;
        let mut step = n - i - 2;
        for &x in &ri[1..=jj - i] {
            acc += x * r[p];
            p += step;
            step = step.saturating_sub(1);
        }
        sc[jj] = acc;
    }
}

/// Rows `rows` (up to four; padded by repeating the last) of `M = A R⁻¹`
/// for the packed upper triangular inverse factor `r`, two columns at a
/// time (DAQP's `daqp_rinv_product_block`): four rows share each load of
/// `r`, and the sums stay in registers. The terms are added in the order
/// of the row-by-row update (ascending `k`), so the results are the same.
fn rinv_product_tile(r: &[f64], a: &[f64], mm: &mut [f64], n: usize, rows: &[usize]) {
    let off = |i: usize| (2 * n - i - 1) * i / 2;
    let pick = |q: usize| rows[q.min(rows.len() - 1)];
    let (r0, r1, r2, r3) = (pick(0), pick(1), pick(2), pick(3));
    let a0 = &a[r0 * n..(r0 + 1) * n];
    let a1 = &a[r1 * n..(r1 + 1) * n];
    let a2 = &a[r2 * n..(r2 + 1) * n];
    let a3 = &a[r3 * n..(r3 + 1) * n];
    let mut out = [[0.0f64; 2]; 4];
    let mut j = 0;
    while j + 1 < n {
        let mut acc = [[0.0f64; 2]; 4];
        // R[k][j] is at off(k) + j; off(k + 1) = off(k) + n - k - 1
        let mut p = j;
        let mut step = n - 1;
        let it = a0[..=j].iter().zip(&a1[..=j]).zip(&a2[..=j]).zip(&a3[..=j]);
        for (((&b0, &b1), &b2), &b3) in it {
            let rk: &[f64; 2] = r[p..p + 2].try_into().unwrap();
            p += step;
            step -= 1;
            let b = [b0, b1, b2, b3];
            for q in 0..4 {
                acc[q][0] += b[q] * rk[0];
                acc[q][1] += b[q] * rk[1];
            }
        }
        let d = r[off(j + 1) + j + 1];
        let last = [a0[j + 1], a1[j + 1], a2[j + 1], a3[j + 1]];
        for q in 0..4 {
            out[q] = [acc[q][0], acc[q][1] + last[q] * d];
        }
        for (q, &row) in rows.iter().enumerate() {
            mm[row * n + j] = out[q][0];
            mm[row * n + j + 1] = out[q][1];
        }
        j += 2;
    }
    if j < n {
        // The last column, odd n
        let (mut s0, mut s1, mut s2, mut s3) = (0.0, 0.0, 0.0, 0.0);
        let mut p = j;
        for k in 0..=j {
            let x = r[p];
            p += n - k - 1;
            s0 += a0[k] * x;
            s1 += a1[k] * x;
            s2 += a2[k] * x;
            s3 += a3[k] * x;
        }
        let sums = [s0, s1, s2, s3];
        for (q, &row) in rows.iter().enumerate() {
            mm[row * n + j] = sums[q];
        }
    }
}

/// Scale row `mr` of `M` (squared norm `nrm2`) to unit length, or mark it as
/// a zero row; keeps the working-set marks of `sense` (a row that was zero
/// starts afresh).
#[inline(always)]
fn normalize_m_row(mr: &mut [f64], sense: &mut u8, scaling: &mut f64, nrm2: f64, zero_tol: f64) {
    let old = *sense;
    let base = if old & ZERO_ROW != 0 { 0 } else { old };
    if nrm2 < zero_tol {
        *scaling = 1.0;
        *sense = ZERO_ROW | IMMUTABLE;
    } else {
        let s = 1.0 / nrm2.sqrt();
        *scaling = s;
        for x in mr.iter_mut() {
            *x *= s;
        }
        *sense = base;
    }
}

const REFINE_GAIN: f64 = 1e3;

#[inline(always)]
fn arsum(x: usize) -> usize {
    x * (x + 1) / 2
}

#[inline(always)]
pub(crate) fn dot(a: &[f64], b: &[f64]) -> f64 {
    let n = a.len().min(b.len());
    let (a, b) = (&a[..n], &b[..n]);
    let (mut s0, mut s1, mut s2, mut s3) = (0.0, 0.0, 0.0, 0.0);
    let mut ca = a.chunks_exact(4);
    let mut cb = b.chunks_exact(4);
    for (x, y) in (&mut ca).zip(&mut cb) {
        s0 += x[0] * y[0];
        s1 += x[1] * y[1];
        s2 += x[2] * y[2];
        s3 += x[3] * y[3];
    }
    for (x, y) in ca.remainder().iter().zip(cb.remainder()) {
        s0 += x * y;
    }
    (s0 + s1) + (s2 + s3)
}

/// `y ← y − a·x`
#[inline(always)]
pub(crate) fn axmy(y: &mut [f64], a: f64, x: &[f64]) {
    for (yi, xi) in y.iter_mut().zip(x) {
        *yi -= a * xi;
    }
}

/// `x ← L⁻ᵀ x` for the packed unit lower triangular `L` (leading `n` rows).
#[inline]
fn solve_lt(l: &[f64], x: &mut [f64], n: usize) {
    for i in (1..n).rev() {
        let xi = x[i];
        let li = &l[arsum(i)..arsum(i) + i];
        axmy(&mut x[..i], xi, li);
    }
}

/// `out ← M x` for the row-major `M` with rows of length `n` (four rows at
/// a time, to reuse `x`).
pub(crate) fn mat_vec(mm: &[f64], n: usize, x: &[f64], out: &mut [f64]) {
    if n == 0 {
        out.fill(0.0);
        return;
    }
    let x = &x[..n];
    let mut rows = mm.chunks_exact(4 * n);
    let mut o4 = out.chunks_exact_mut(4);
    for (blk, o) in (&mut rows).zip(&mut o4) {
        let (m0, rest) = blk.split_at(n);
        let (m1, rest) = rest.split_at(n);
        let (m2, m3) = rest.split_at(n);
        let (mut s0, mut s1, mut s2, mut s3) = (0.0, 0.0, 0.0, 0.0);
        for k in 0..n {
            let xk = x[k];
            s0 += m0[k] * xk;
            s1 += m1[k] * xk;
            s2 += m2[k] * xk;
            s3 += m3[k] * xk;
        }
        o[0] = s0;
        o[1] = s1;
        o[2] = s2;
        o[3] = s3;
    }
    for (row, o) in rows.remainder().chunks_exact(n).zip(o4.into_remainder()) {
        *o = dot(row, x);
    }
}

/// As [`mat_vec`], with row `i` nonzero in its first `ext[i]` entries only
/// (and `x` used up to its length): rows that end early (e.g. the staircase
/// `M` of an OCP) cost less.
fn mat_vec_ext(mm: &[f64], n: usize, ext: &[usize], x: &[f64], out: &mut [f64]) {
    let m = out.len();
    let xl = x.len().min(n);
    let mut i = 0;
    while i + 4 <= m {
        let e = ext[i..i + 4].iter().copied().max().unwrap_or(0).min(xl);
        let base = i * n;
        let m0 = &mm[base..base + e];
        let m1 = &mm[base + n..base + n + e];
        let m2 = &mm[base + 2 * n..base + 2 * n + e];
        let m3 = &mm[base + 3 * n..base + 3 * n + e];
        let x = &x[..e];
        let (mut s0, mut s1, mut s2, mut s3) = (0.0, 0.0, 0.0, 0.0);
        for k in 0..e {
            let xk = x[k];
            s0 += m0[k] * xk;
            s1 += m1[k] * xk;
            s2 += m2[k] * xk;
            s3 += m3[k] * xk;
        }
        out[i] = s0;
        out[i + 1] = s1;
        out[i + 2] = s2;
        out[i + 3] = s3;
        i += 4;
    }
    while i < m {
        let e = ext[i].min(xl);
        out[i] = dot(&mm[i * n..i * n + e], &x[..e]);
        i += 1;
    }
}

/// `du ← S bu + M v`, `dl ← S bl + M v` (as [`mat_vec_ext`], with the
/// scaled bounds added as each product is formed).
fn mat_vec_ext_d(
    mm: &[f64],
    n: usize,
    ext: &[usize],
    x: &[f64],
    (bu, bl, sc): (&[f64], &[f64], &[f64]),
    du: &mut [f64],
    dl: &mut [f64],
) {
    let m = du.len();
    let xl = x.len().min(n);
    let mut i = 0;
    while i + 4 <= m {
        let e = ext[i..i + 4].iter().copied().max().unwrap_or(0).min(xl);
        let base = i * n;
        let m0 = &mm[base..base + e];
        let m1 = &mm[base + n..base + n + e];
        let m2 = &mm[base + 2 * n..base + 2 * n + e];
        let m3 = &mm[base + 3 * n..base + 3 * n + e];
        let x = &x[..e];
        let (mut s0, mut s1, mut s2, mut s3) = (0.0, 0.0, 0.0, 0.0);
        for k in 0..e {
            let xk = x[k];
            s0 += m0[k] * xk;
            s1 += m1[k] * xk;
            s2 += m2[k] * xk;
            s3 += m3[k] * xk;
        }
        for (r, s) in [s0, s1, s2, s3].into_iter().enumerate() {
            du[i + r] = bu[i + r] * sc[i + r] + s;
            dl[i + r] = bl[i + r] * sc[i + r] + s;
        }
        i += 4;
    }
    while i < m {
        let e = ext[i].min(xl);
        let s = dot(&mm[i * n..i * n + e], &x[..e]);
        du[i] = bu[i] * sc[i] + s;
        dl[i] = bl[i] * sc[i] + s;
        i += 1;
    }
}

/// Whether two slices hold the same bit patterns (as a comparison of the
/// values, except that `0.0` and `-0.0` differ and equal NaNs are the
/// same). Much faster than `==` on long slices, which cannot be vectorised.
pub fn same_bits(a: &[f64], b: &[f64]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let (ca, cb) = (a.chunks_exact(8), b.chunks_exact(8));
    let (ra, rb) = (ca.remainder(), cb.remainder());
    for (x, y) in ca.zip(cb) {
        let mut acc = 0u64;
        for i in 0..8 {
            acc |= x[i].to_bits() ^ y[i].to_bits();
        }
        if acc != 0 {
            return false;
        }
    }
    ra.iter().zip(rb).all(|(p, q)| p.to_bits() == q.to_bits())
}

/// Whether the row-major `n×n` matrix `h` is exactly the identity.
fn is_identity(h: &[f64], n: usize) -> bool {
    if n == 0 || h.len() < n * n {
        return false;
    }
    let one = 1.0f64.to_bits();
    let mut acc = 0u64;
    for (i, row) in h[..n * n].chunks_exact(n).enumerate() {
        if row[i].to_bits() != one {
            return false;
        }
        for &v in row[..i].iter().chain(&row[i + 1..]) {
            acc |= v.to_bits();
        }
        if acc != 0 {
            return false;
        }
    }
    true
}

/// Whether every entry is finite (eight entries per branch).
pub fn all_finite(a: &[f64]) -> bool {
    const EXP: u64 = 0x7ff0_0000_0000_0000;
    let chunks = a.chunks_exact(8);
    let rest = chunks.remainder();
    for x in chunks {
        let mut bad = false;
        for v in x {
            bad |= v.to_bits() & EXP == EXP;
        }
        if bad {
            return false;
        }
    }
    rest.iter().all(|v| v.is_finite())
}

/// Solver settings (DAQP's defaults).
#[derive(Debug, Clone)]
pub struct Settings {
    pub primal_tol: f64,
    pub dual_tol: f64,
    pub zero_tol: f64,
    pub pivot_tol: f64,
    pub progress_tol: f64,
    pub cycle_tol: usize,
    pub iter_limit: usize,
    pub fval_bound: f64,
    pub sing_tol: f64,
    pub refactor_tol: f64,
    /// Block exchanges (see [`Daqp::solve`]): 0 disables them, otherwise
    /// the number of block iterations that may fail to reduce the
    /// violation before the plain one-at-a-time iterations take over.
    pub block_patience: usize,
    /// Upper limit on block iterations per solve.
    pub block_limit: usize,
    /// A block iteration adds only the violated constraints whose
    /// violation is at least this fraction of the largest one (0: all).
    /// Fewer additions per iteration make the block phase stall less often
    /// on problems where many constraints are violated at once.
    pub block_add_frac: f64,
    /// Proximal regularisation for a singular `H` (DAQP's `eps_prox`): the
    /// magnitude is used, and raised to `sqrt(zero_tol)·max|H_ii|` if it is
    /// smaller. A positive definite `H` is solved without it.
    pub eps_prox: f64,
    /// Bound on the stationarity residual `eps·‖x − x_prev‖∞` at which the
    /// proximal iterations stop; negative selects it automatically (1e-6,
    /// scaled up with a linear cost above 1e4).
    pub eta_prox: f64,
    /// Keep columns of `M Mᵀ` between solves while the matrices stay the
    /// same (from the second solve on): a constraint that enters the
    /// working set then needs no products with `M`, and the block phase
    /// scans the constraints in `m·|W|` instead of `m·n`.
    pub gram_cache: bool,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            primal_tol: 1e-6,
            dual_tol: 1e-12,
            zero_tol: 1e-11,
            pivot_tol: 1e-8,
            progress_tol: 1e-14,
            cycle_tol: 10,
            iter_limit: 10000,
            fval_bound: INF,
            sing_tol: 3.7e-11,
            refactor_tol: 1e-9,
            block_patience: 0,
            block_limit: 50,
            block_add_frac: 0.0,
            gram_cache: true,
            eps_prox: -1e-6,
            eta_prox: -1.0,
        }
    }
}

/// Outcome of a setup, update or solve.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Exit {
    Optimal,
    /// Optimal up to rounding: cycling forced constraints to be added only
    /// above the rounding level, and a hard constraint is violated by more
    /// than `primal_tol`.
    OptimalInexact,
    Infeasible,
    Cycle,
    IterLimit,
    /// `H` is not positive semidefinite (or not finite).
    NonConvex,
    /// The objective is unbounded below on the feasible set (only met with
    /// a singular `H`).
    Unbounded,
    /// The equality constraints are linearly dependent and inconsistent
    /// beyond what could be certified as infeasible.
    OverdeterminedInitial,
}

impl Exit {
    pub fn is_solved(self) -> bool {
        matches!(self, Exit::Optimal | Exit::OptimalInexact)
    }
}

/// Rows of the LDLᵀ factors of `M_W M_Wᵀ` from a caller that knows the
/// structure of `M` ([`Daqp::rebuild_working_set_with`]).
pub(crate) trait FactorRows {
    /// Row of `L` of constraint `id` (whose row of the normalised `M` is
    /// the caller's row times `scale`) against the rows accepted so far,
    /// into `l` (one entry per accepted row); returns its pivot.
    fn row(&mut self, id: usize, scale: f64, l: &mut [f64]) -> f64;
    /// The row last computed enters the working set.
    fn accept(&mut self);
}

/// Structure of `M` for products by recursions over stages (an OCP,
/// [`crate::ocp`]): row r (stage k) of the unnormalised `M` is
/// `g_rᵀ Δx_k + h_rᵀ x_k` with x = [x_0; …; x_{N−1}] the LDP variable in
/// blocks of `nu`, Δx_0 = 0 and Δx_{k+1} = A_k Δx_k + B_k x_k.
#[derive(Clone, Debug, Default)]
pub(crate) struct StageProducts {
    pub nx: usize,
    pub nu: usize,
    /// First row of each stage (N + 1 entries)
    pub goff: Vec<usize>,
    /// A_k (nx × nx, row-major) and B_kᵀ (nu × nx, row-major) per stage
    pub a: Vec<f64>,
    pub bt: Vec<f64>,
    /// g (m × nx) and h (m × nu) of every row
    pub g: Vec<f64>,
    pub h: Vec<f64>,
    dx: Vec<f64>,
    dx2: Vec<f64>,
    pi: Vec<f64>,
    pi2: Vec<f64>,
    gl: Vec<f64>,
}

impl StageProducts {
    /// `u = −M_Wᵀ λ` for the normalised `M` (row r times `scaling[r]`):
    /// π_N = 0, π_k = Aᵀ_k π_{k+1} + Σ_{r ∈ W, stage k} λ_r s_r g_r,
    /// u_k = −(Σ λ_r s_r h_r + B_kᵀ π_{k+1}).
    fn primal(&mut self, ws: &[usize], lam: &[f64], scaling: &[f64], u: &mut [f64]) {
        with_dims!(self.nx, self.nu, d => self.primal_d(d, ws, lam, scaling, u))
    }

    #[inline(always)]
    fn primal_d<D: Dims>(
        &mut self,
        d: D,
        ws: &[usize],
        lam: &[f64],
        scaling: &[f64],
        u: &mut [f64],
    ) {
        let (nx, nu) = (d.nx(), d.nu());
        let n_st = self.goff.len() - 1;
        u.fill(0.0);
        // Σ λ s g per stage
        self.gl.clear();
        self.gl.resize(n_st * nx, 0.0);
        let mut k_hint = 0;
        for (&id, &l) in ws.iter().zip(lam) {
            let k = self.stage_of(id, &mut k_hint);
            let c = l * scaling[id];
            let gl = &mut self.gl[k * nx..(k + 1) * nx];
            let g = &self.g[id * nx..(id + 1) * nx];
            for i in 0..nx {
                gl[i] += c * g[i];
            }
            let uk = &mut u[k * nu..(k + 1) * nu];
            let h = &self.h[id * nu..(id + 1) * nu];
            for i in 0..nu {
                uk[i] -= c * h[i];
            }
        }
        self.pi.clear();
        self.pi.resize(nx, 0.0);
        self.pi2.resize(nx, 0.0);
        let (pi, pi2) = (&mut self.pi[..nx], &mut self.pi2[..nx]);
        for k in (0..n_st).rev() {
            // u_k −= Bᵀ π_{k+1}
            let bt = &self.bt[k * nu * nx..(k + 1) * nu * nx];
            let uk = &mut u[k * nu..(k + 1) * nu];
            for j in 0..nu {
                let br = &bt[j * nx..(j + 1) * nx];
                let mut acc = 0.0;
                for i in 0..nx {
                    acc += br[i] * pi[i];
                }
                uk[j] -= acc;
            }
            // π_k = Aᵀ π_{k+1} + gl_k
            let a = &self.a[k * nx * nx..(k + 1) * nx * nx];
            pi2.copy_from_slice(&self.gl[k * nx..(k + 1) * nx]);
            for t in 0..nx {
                let ar = &a[t * nx..(t + 1) * nx];
                let p = pi[t];
                for i in 0..nx {
                    pi2[i] += ar[i] * p;
                }
            }
            pi.copy_from_slice(pi2);
        }
    }

    /// `mu = M u` for the normalised `M`, by a forward pass.
    fn mu(&mut self, u: &[f64], scaling: &[f64], mu: &mut [f64]) {
        with_dims!(self.nx, self.nu, d => self.mu_d(d, u, scaling, mu))
    }

    #[inline(always)]
    fn mu_d<D: Dims>(&mut self, d: D, u: &[f64], scaling: &[f64], mu: &mut [f64]) {
        let (nx, nu) = (d.nx(), d.nu());
        let n_st = self.goff.len() - 1;
        self.dx.clear();
        self.dx.resize(nx, 0.0);
        self.dx2.resize(nx, 0.0);
        let (dx, dx2) = (&mut self.dx[..nx], &mut self.dx2[..nx]);
        for k in 0..n_st {
            let uk = &u[k * nu..(k + 1) * nu];
            let (r0, r1) = (self.goff[k], self.goff[k + 1]);
            let g = &self.g[r0 * nx..r1 * nx];
            let h = &self.h[r0 * nu..r1 * nu];
            for ((o, (gr, hr)), &s) in mu[r0..r1]
                .iter_mut()
                .zip(g.chunks_exact(nx).zip(h.chunks_exact(nu)))
                .zip(&scaling[r0..r1])
            {
                let mut acc = 0.0;
                for i in 0..nx {
                    acc += gr[i] * dx[i];
                }
                for i in 0..nu {
                    acc += hr[i] * uk[i];
                }
                *o = s * acc;
            }
            if k + 1 < n_st {
                let a = &self.a[k * nx * nx..(k + 1) * nx * nx];
                let bt = &self.bt[k * nu * nx..(k + 1) * nu * nx];
                for i in 0..nx {
                    let ar = &a[i * nx..(i + 1) * nx];
                    let mut acc = 0.0;
                    for t in 0..nx {
                        acc += ar[t] * dx[t];
                    }
                    for j in 0..nu {
                        acc += bt[j * nx + i] * uk[j];
                    }
                    dx2[i] = acc;
                }
                dx.copy_from_slice(dx2);
            }
        }
    }

    /// Operations of one [`StageProducts::primal`] and one
    /// [`StageProducts::mu`] with `na` rows in the working set.
    fn cost(&self, na: usize) -> usize {
        let (nx, nz) = (self.nx, self.nx + self.nu);
        let n_st = self.goff.len() - 1;
        let m = self.goff[n_st];
        2 * n_st * nx * nz + (m + na) * nz
    }

    /// Stage of row `id` (`hint`: a stage at or before it, for rows that
    /// come in order; searched otherwise).
    #[inline]
    fn stage_of(&self, id: usize, hint: &mut usize) -> usize {
        let mut k = *hint;
        if self.goff[k] > id {
            k = self.goff.partition_point(|&o| o <= id) - 1;
        }
        while self.goff[k + 1] <= id {
            k += 1;
        }
        *hint = k;
        k
    }
}

/// Numbers of states and inputs, fixed at compile time for common sizes
/// (so that short loops over them unroll) or at run time.
pub(crate) trait Dims: Copy {
    fn nx(&self) -> usize;
    fn nu(&self) -> usize;
}

#[derive(Clone, Copy)]
pub(crate) struct Fixed<const NX: usize, const NU: usize>;

impl<const NX: usize, const NU: usize> Dims for Fixed<NX, NU> {
    #[inline(always)]
    fn nx(&self) -> usize {
        NX
    }
    #[inline(always)]
    fn nu(&self) -> usize {
        NU
    }
}

#[derive(Clone, Copy)]
pub(crate) struct Runtime(pub usize, pub usize);

impl Dims for Runtime {
    #[inline(always)]
    fn nx(&self) -> usize {
        self.0
    }
    #[inline(always)]
    fn nu(&self) -> usize {
        self.1
    }
}

/// `body` with `d` a [`Fixed`] for common numbers of states and inputs, a
/// [`Runtime`] otherwise.
macro_rules! with_dims {
    ($nx:expr, $nu:expr, $d:ident => $body:expr) => {
        match ($nx, $nu) {
            (2, 1) => {
                let $d = $crate::daqp::Fixed::<2, 1>;
                $body
            }
            (3, 1) => {
                let $d = $crate::daqp::Fixed::<3, 1>;
                $body
            }
            (4, 1) => {
                let $d = $crate::daqp::Fixed::<4, 1>;
                $body
            }
            (4, 2) => {
                let $d = $crate::daqp::Fixed::<4, 2>;
                $body
            }
            (6, 2) => {
                let $d = $crate::daqp::Fixed::<6, 2>;
                $body
            }
            (6, 3) => {
                let $d = $crate::daqp::Fixed::<6, 3>;
                $body
            }
            (8, 4) => {
                let $d = $crate::daqp::Fixed::<8, 4>;
                $body
            }
            (12, 4) => {
                let $d = $crate::daqp::Fixed::<12, 4>;
                $body
            }
            (nx_, nu_) => {
                let $d = $crate::daqp::Runtime(nx_, nu_);
                $body
            }
        }
    };
}
pub(crate) use with_dims;

/// Counters of the latest solve.
#[derive(Debug, Clone, Copy, Default)]
pub struct Stats {
    /// One-at-a-time iterations (DAQP's iteration count).
    pub iterations: usize,
    /// Block iterations (0 unless block exchanges are enabled).
    pub block_iterations: usize,
    /// Constraints added or removed by block iterations.
    pub block_changes: usize,
    /// Whether the block phase handed over to the plain iterations before
    /// reaching the optimum.
    pub block_fallback: bool,
    /// Scans of all constraints (`M u` products).
    pub scans: usize,
    /// Proximal (outer) iterations; 0 for a positive definite `H`.
    pub prox_iterations: usize,
    /// Scans done with cached columns of `M Mᵀ` instead.
    pub gram_scans: usize,
    /// Columns of `M Mᵀ` that had to be computed.
    pub gram_misses: usize,
}

/// Workspace of the solver. Keeps the LDP, the working set and its LDLᵀ
/// factors between solves.
#[derive(Debug, Clone, Default)]
pub struct Daqp {
    pub settings: Settings,
    n: usize,
    m: usize,
    // Problem data (copies; needed to refine and check the solution)
    a: Vec<f64>,
    bu: Vec<f64>,
    bl: Vec<f64>,
    // LDP
    rinv: Vec<f64>,   // packed upper triangular, row i holds columns i..n
    mm: Vec<f64>,     // M = A Rinv, rows normalised (m x n)
    mext: Vec<usize>, // row i of M is zero after its first mext[i] entries
    v_zero: bool,     // v == 0 (f == 0, e.g. a least-distance problem)
    scaling: Vec<f64>,
    v: Vec<f64>,
    dupper: Vec<f64>,
    dlower: Vec<f64>,
    sense: Vec<u8>,
    ill_conditioned: bool,
    pending_activate: bool,
    ready: bool,
    // Iterates
    x: Vec<f64>,
    u: Vec<f64>,
    lam: Vec<f64>,
    lam_star: Vec<f64>,
    mu: Vec<f64>,
    fval: f64,
    // LDL' of M_W M_W'
    l: Vec<f64>,
    d: Vec<f64>,
    xldl: Vec<f64>,
    zldl: Vec<f64>,
    scratch: Vec<f64>,
    scratch2: Vec<f64>,
    reuse_ind: usize,
    ws: Vec<usize>,
    n_active: usize,
    sing_ind: usize,
    noise_floor: bool,
    stats: Stats,
    block_rm: Vec<usize>,
    block_cand: Vec<(f64, usize, bool)>,
    // Scratch of rebuild_working_set / refactor_tail: the candidates
    rb_ids: Vec<usize>,
    rb_tail: Vec<(usize, bool)>,
    // Target marks for set_working_set (0 none, 1 upper, 2 lower)
    ws_mark: Vec<u8>,
    // Cached columns of M M' (slot -> column of length m)
    gram: Vec<f64>,
    gram_slot: Vec<usize>,
    gram_owner: Vec<usize>,
    gram_hand: usize,
    gram_full: bool,
    solves_since_matrices: usize,
    // Proximal method (singular H): shift, copies of H and f, previous x
    prox_eps: f64,
    // Reuse of the rows of M across update_matrices: previous inverse
    // factor, columns of the nonzeros of each row of A (bit sets, `mw`
    // words per row) and whether the previous M is valid.
    rinv_prev: Vec<f64>,
    /// Factor and inverse of the small dense path (kept to skip zeroing)
    /// Factor, then inverse factor, of the small dense path (upper
    /// triangle), allocated on first use.
    small_u: Option<Box<Small>>,
    /// The inverse factor is only in `small_u` (small dense path): the
    /// packed `rinv` is out of date.
    rinv_small: bool,
    /// Rows of the small dense path formed by `m_rows_small`
    gen_rows: Vec<usize>,
    a_nz: Vec<u64>,
    r_dirty: Vec<u64>,
    m_valid: bool,
    row_dirty: Vec<bool>,
    /// Matrix updates in a row that could reuse no row of M; change
    /// detection is skipped while this is large (and tried again now and
    /// then), since comparing costs more than it saves when every row
    /// changes every tick.
    reuse_miss: u32,
    /// `a_nz` is out of date for rows that were not compared.
    nz_stale: bool,
    /// Last nonzero column of each row of R (then of its inverse)
    rext: Vec<usize>,
    /// `H` was the identity at the latest matrix update (a least-distance
    /// problem): `R⁻¹ = I` and `M` is `A` with its rows normalised.
    h_ident: bool,
    last_iterations: usize,
    hh: Vec<f64>,
    hmax: f64,
    f: Vec<f64>,
    xold: Vec<f64>,
    pd: Vec<f64>,
    phd: Vec<f64>,
    /// Soft constraints: reciprocal quadratic weight of each row in the
    /// scale of the original problem (0: hard), and how many are soft.
    soft: Vec<f64>,
    /// Linear (L1) weight of each soft row, original scale (0: none).
    soft_w: Vec<f64>,
    n_soft: usize,
    n_soft_l1: usize,
    /// Structure of M for the products M u and M_Wᵀ λ (OCP), used while
    /// `products_on`
    products: Option<StageProducts>,
    products_on: bool,
}

impl Daqp {
    pub fn new(settings: Settings) -> Self {
        Self {
            settings,
            sing_ind: NONE,
            ..Default::default()
        }
    }

    /// Back to the state of `Daqp::new(settings)` in place, keeping the
    /// allocations: every buffer starts empty, as in a new solver. (The
    /// pattern names every field, so that a new one is not forgotten.)
    pub(crate) fn recycle(&mut self, settings: Settings) {
        let Daqp {
            settings: st,
            n,
            m,
            v_zero,
            ill_conditioned,
            pending_activate,
            ready,
            fval,
            reuse_ind,
            n_active,
            sing_ind,
            noise_floor,
            stats,
            gram_hand,
            gram_full,
            solves_since_matrices,
            prox_eps,
            small_u: _,
            rinv_small,
            m_valid,
            reuse_miss,
            nz_stale,
            h_ident,
            last_iterations,
            hmax,
            n_soft,
            n_soft_l1,
            products,
            products_on,
            a,
            bu,
            bl,
            rinv,
            mm,
            mext,
            scaling,
            v,
            dupper,
            dlower,
            sense,
            x,
            u,
            lam,
            lam_star,
            mu,
            l,
            d,
            xldl,
            zldl,
            scratch,
            scratch2,
            ws,
            block_rm,
            block_cand,
            rb_ids,
            rb_tail,
            ws_mark,
            gram,
            gram_slot,
            gram_owner,
            rinv_prev,
            gen_rows,
            a_nz,
            r_dirty,
            row_dirty,
            rext,
            hh,
            f,
            xold,
            pd,
            phd,
            soft,
            soft_w,
        } = self;
        *st = settings;
        (*n, *m, *reuse_ind, *n_active, *gram_hand) = (0, 0, 0, 0, 0);
        (
            *solves_since_matrices,
            *last_iterations,
            *n_soft,
            *n_soft_l1,
        ) = (0, 0, 0, 0);
        *sing_ind = NONE;
        *reuse_miss = 0;
        (*fval, *prox_eps, *hmax) = (0.0, 0.0, 0.0);
        *stats = Stats::default();
        *products = None;
        for b in [
            v_zero,
            ill_conditioned,
            pending_activate,
            ready,
            noise_floor,
            gram_full,
            rinv_small,
            m_valid,
            nz_stale,
            h_ident,
            products_on,
        ] {
            *b = false;
        }
        // Buffers (only their allocations are kept)
        a.clear();
        bu.clear();
        bl.clear();
        rinv.clear();
        mm.clear();
        mext.clear();
        scaling.clear();
        v.clear();
        dupper.clear();
        dlower.clear();
        sense.clear();
        x.clear();
        u.clear();
        lam.clear();
        lam_star.clear();
        mu.clear();
        l.clear();
        d.clear();
        xldl.clear();
        zldl.clear();
        scratch.clear();
        scratch2.clear();
        ws.clear();
        block_rm.clear();
        block_cand.clear();
        rb_ids.clear();
        rb_tail.clear();
        ws_mark.clear();
        gram.clear();
        gram_slot.clear();
        gram_owner.clear();
        rinv_prev.clear();
        gen_rows.clear();
        a_nz.clear();
        r_dirty.clear();
        row_dirty.clear();
        rext.clear();
        hh.clear();
        f.clear();
        xold.clear();
        pd.clear();
        phd.clear();
        soft.clear();
        soft_w.clear();
    }

    pub fn n(&self) -> usize {
        self.n
    }
    pub fn m(&self) -> usize {
        self.m
    }
    /// Whether a problem is set up (and the next solve can hot start).
    pub fn is_ready(&self) -> bool {
        self.ready
    }
    pub fn stats(&self) -> Stats {
        self.stats
    }
    /// Primal solution of the latest solve.
    pub fn x(&self) -> &[f64] {
        &self.x
    }
    /// Indices of the constraints in the working set.
    pub fn working_set(&self) -> &[usize] {
        &self.ws[..self.n_active]
    }
    /// Whether constraint `id` is (if active) at its lower bound.
    pub fn active_at_lower(&self, id: usize) -> bool {
        self.sense.get(id).is_some_and(|s| s & LOWER != 0)
    }
    /// Multipliers of the latest solve (length `m`): positive at an upper
    /// bound, negative at a lower bound.
    pub fn multipliers(&self, out: &mut [f64]) {
        out[..self.m].fill(0.0);
        for i in 0..self.n_active {
            let id = self.ws[i];
            let lam = self.lam_star[i];
            let s = self.sense[id];
            let wrong = if s & LOWER != 0 { lam > 0.0 } else { lam < 0.0 };
            out[id] = if s & IMMUTABLE == 0 && wrong {
                0.0
            } else {
                lam
            };
        }
    }

    /// Structure of `M` for products by recursion, to be filled by
    /// [`crate::ocp`] for its `M` and switched on with
    /// [`Daqp::use_products`] (off again after [`Daqp::setup`] and
    /// [`Daqp::update_matrices`]).
    pub(crate) fn products_mut(&mut self) -> &mut StageProducts {
        self.products.get_or_insert_with(StageProducts::default)
    }

    pub(crate) fn use_products(&mut self, on: bool) {
        self.products_on = on && self.products.is_some();
    }

    pub(crate) fn uses_products(&self) -> bool {
        self.products_on
    }

    /// Working set and its LDLᵀ factors (packed rows of L, D), for tests.
    #[cfg(test)]
    pub(crate) fn factors(&self) -> (&[usize], &[f64], &[f64]) {
        let na = self.n_active;
        (&self.ws[..na], &self.l[..arsum(na)], &self.d[..na])
    }

    /// `u = −M_Wᵀ λ` and `M u` by the recursions and densely, for tests.
    #[cfg(test)]
    pub(crate) fn products_check(
        &mut self,
        lam: &[f64],
    ) -> (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>) {
        let (n, m, na) = (self.n, self.m, self.n_active);
        let mut u1 = vec![0.0; n];
        let mut mu1 = vec![0.0; m];
        let sp = self.products.as_mut().unwrap();
        sp.primal(&self.ws[..na], &lam[..na], &self.scaling, &mut u1);
        sp.mu(&u1, &self.scaling, &mut mu1);
        let mut u2 = vec![0.0; n];
        let mut mu2 = vec![0.0; m];
        Self::sub_working_set_rows(&self.mm, n, &self.mext, &self.ws[..na], lam, &mut u2);
        mat_vec_ext(&self.mm, n, &self.mext, &u2, &mut mu2);
        (u1, u2, mu1, mu2)
    }

    /// Whether the recursions of the products are expected to be faster
    /// (half their operation count, for their shorter loops) than `dense`
    /// operations.
    fn products_pay(&self, dense: usize) -> bool {
        self.products_on
            && self
                .products
                .as_ref()
                .is_some_and(|sp| 2 * sp.cost(self.n_active) < dense)
    }

    /// Operations of `u = −M_Wᵀ λ` and `M u` with the dense `M`.
    fn dense_products_cost(&self) -> usize {
        (self.m + self.n_active) * self.n / 2
    }

    /// Forget the working set (the next solve starts cold); the LDP stays.
    pub fn deactivate(&mut self) {
        for i in 0..self.m {
            if self.sense[i] & IMMUTABLE == 0 {
                self.sense[i] &= !ACTIVE;
            }
        }
        self.reset_workspace();
        self.pending_activate = true;
    }

    /// Start the next solve from a given working set, e.g. one predicted
    /// for the new data (call after [`update_vectors`]). `ids` are
    /// constraint indices, `lower[k]` whether `ids[k]` is active at its
    /// lower bound. Equalities stay active whatever is passed. Only the
    /// difference to the current working set is applied: constraints not in
    /// `ids` leave, the missing ones enter (with the LDLᵀ factors updated
    /// for each), so a target close to the hot-start set costs little.
    /// Constraints that would make the working set singular, or exceed `n`
    /// active, are skipped. Returns the number of removals and additions.
    ///
    /// [`update_vectors`]: Daqp::update_vectors
    pub fn set_working_set(&mut self, ids: &[usize], lower: &[bool]) -> usize {
        if !self.ready {
            return 0;
        }
        let (n, m) = (self.n, self.m);
        for (k, &id) in ids.iter().enumerate() {
            if id < m {
                self.ws_mark[id] = if lower.get(k).copied().unwrap_or(false) {
                    2
                } else {
                    1
                };
            }
        }
        let mut changes = 0;
        // Remove from the back: dropping the last rows of L is free. A
        // pivot swap can move an unchecked constraint behind the cursor, so
        // repeat until a pass removes nothing.
        loop {
            let before = changes;
            let mut i = self.n_active;
            while i > 0 {
                i -= 1;
                let id = self.ws[i];
                let s = self.sense[id];
                if s & IMMUTABLE != 0 {
                    continue;
                }
                let want = self.ws_mark[id];
                let is_lower = s & LOWER != 0;
                if want == 0 || (want == 2) != is_lower {
                    self.remove_constraint(i);
                    changes += 1;
                    if self.sing_ind != NONE {
                        // Numerically singular after the removal: rebuild.
                        self.sing_ind = NONE;
                        for j in 0..m {
                            if self.sense[j] & IMMUTABLE == 0 {
                                self.sense[j] &= !ACTIVE;
                            }
                        }
                        self.reset_workspace();
                        let _ = self.activate_constraints();
                        i = self.n_active;
                    }
                }
            }
            if changes == before {
                break;
            }
        }
        for (k, &id) in ids.iter().enumerate() {
            if id >= m {
                continue;
            }
            let s = self.sense[id];
            if s & (ACTIVE | ZERO_ROW | IMMUTABLE) != 0 || self.ws_mark[id] == 0 {
                continue;
            }
            if self.n_active >= n {
                break;
            }
            let lo = lower.get(k).copied().unwrap_or(false);
            if lo {
                self.sense[id] |= LOWER;
            } else {
                self.sense[id] &= !LOWER;
            }
            self.add_constraint(id, if lo { -1.0 } else { 1.0 });
            changes += 1;
            if self.sing_ind != NONE {
                self.drop_singular_last();
            }
        }
        for &id in ids {
            if id < m {
                self.ws_mark[id] = 0;
            }
        }
        changes
    }

    /// As [`Daqp::set_working_set`], but factorises `M_W M_Wᵀ` of the new
    /// working set at once (a dense LDLᵀ from the cached `M Mᵀ`, constraints
    /// with a pivot below `pivot_tol` skipped) instead of updating the
    /// factors one constraint at a time: faster when most of the set
    /// changes, e.g. when it moves one stage in MPC. Needs all of `M Mᵀ`
    /// ([`Daqp::precompute_gram`]); otherwise, or with equalities in the
    /// working set, it falls back on [`Daqp::set_working_set`]. Returns the
    /// size of the new working set.
    pub fn rebuild_working_set(&mut self, ids: &[usize], lower: &[bool]) -> usize {
        if !self.ready || !self.gram_full || self.sing_ind != NONE {
            return self.set_working_set(ids, lower);
        }
        if self.ws[..self.n_active]
            .iter()
            .any(|&id| self.sense[id] & IMMUTABLE != 0)
        {
            return self.set_working_set(ids, lower);
        }
        let mut tail = std::mem::take(&mut self.rb_tail);
        tail.clear();
        tail.extend(
            ids.iter()
                .enumerate()
                .map(|(k, &id)| (id, lower.get(k).copied().unwrap_or(false))),
        );
        self.refactor_tail(0, &tail);
        self.rb_tail = tail;
        self.n_active
    }

    /// As [`Daqp::rebuild_working_set`], with the rows of the LDLᵀ factors
    /// of `M_W M_Wᵀ` computed by `rows`, which knows the structure of `M`
    /// (e.g. a Riccati recursion for an OCP), instead of a dense
    /// factorisation from `M Mᵀ`. The candidates are taken in the order
    /// given and skipped by the same rules. Returns `None`, with nothing
    /// changed, if the working set holds equalities or is singular.
    pub(crate) fn rebuild_working_set_with(
        &mut self,
        ids: &[usize],
        lower: &[bool],
        rows: &mut impl FactorRows,
    ) -> Option<usize> {
        if !self.ready || self.sing_ind != NONE {
            return None;
        }
        if self.ws[..self.n_active]
            .iter()
            .any(|&id| self.sense[id] & IMMUTABLE != 0)
        {
            return None;
        }
        let (n, m) = (self.n, self.m);
        for i in 0..self.n_active {
            let id = self.ws[i];
            self.sense[id] &= !ACTIVE;
        }
        self.n_active = 0;
        self.reuse_ind = 0;
        let mut cand = std::mem::take(&mut self.rb_ids);
        cand.clear();
        for (k, &id) in ids.iter().enumerate() {
            if id >= m || self.sense[id] & (ACTIVE | ZERO_ROW | IMMUTABLE) != 0 {
                continue;
            }
            self.sense[id] |= ACTIVE;
            if lower.get(k).copied().unwrap_or(false) {
                self.sense[id] |= LOWER;
            } else {
                self.sense[id] &= !LOWER;
            }
            cand.push(id);
        }
        let tol = self.settings.pivot_tol;
        let mut r = 0;
        for &id in &cand {
            if r >= n {
                self.sense[id] &= !ACTIVE;
                continue;
            }
            let base = arsum(r);
            let dr = rows.row(id, self.scaling[id], &mut self.l[base..base + r]);
            if dr.is_nan() || dr < tol {
                self.sense[id] &= !ACTIVE;
                continue;
            }
            rows.accept();
            self.ws[r] = id;
            self.d[r] = dr;
            self.lam[r] = if self.sense[id] & LOWER != 0 {
                -1.0
            } else {
                1.0
            };
            r += 1;
        }
        self.n_active = r;
        self.rb_ids = cand;
        Some(r)
    }

    /// Keep the first `p` constraints of the working set (and their rows of
    /// the factors), replace the rest by `tail` (id, at lower) and factorise
    /// the new rows at once from the cached `M Mᵀ` (needs `gram_full` and
    /// no equality after position `p`): the new rows against the kept ones
    /// by forward substitution, then a dense LDLᵀ of the Schur complement,
    /// skipping a constraint whose pivot is below `pivot_tol` and keeping at
    /// most `n` in all. Multipliers of the new rows are set to ±1 (their
    /// side), as for a warm start.
    fn refactor_tail(&mut self, p: usize, tail: &[(usize, bool)]) {
        let (n, m) = (self.n, self.m);
        debug_assert!(self.gram_full && p <= self.n_active);
        for i in p..self.n_active {
            let id = self.ws[i];
            self.sense[id] &= !ACTIVE;
        }
        self.n_active = p;
        self.sing_ind = NONE;
        self.reuse_ind = self.reuse_ind.min(p);
        // Candidates (no duplicates, no zero rows or equalities)
        let mut cand = std::mem::take(&mut self.rb_ids);
        cand.clear();
        for &(id, lo) in tail {
            if id >= m || self.sense[id] & (ACTIVE | ZERO_ROW | IMMUTABLE) != 0 {
                continue;
            }
            self.sense[id] |= ACTIVE;
            if lo {
                self.sense[id] |= LOWER;
            } else {
                self.sense[id] &= !LOWER;
            }
            cand.push(id);
        }
        // Append the candidates one by one, each row of L by forward
        // substitution against the rows before it (row-wise Crout, the same
        // arithmetic as update_ldl_add, without its pivoting and refinement).
        let tol = self.settings.pivot_tol;
        let mut r = p;
        for &id in &cand {
            if r >= n {
                self.sense[id] &= !ACTIVE;
                continue;
            }
            let col = &self.gram[id * m..(id + 1) * m]; // gram_full: slot == id
            let base = arsum(r);
            let (prev, new) = self.l.split_at_mut(base);
            let z = &mut new[..r];
            let mut disp = 0;
            for q in 0..r {
                let v = col[self.ws[q]] - dot(&prev[disp..disp + q], &z[..q]);
                z[q] = v;
                disp += q + 1;
            }
            let mut dr = col[id];
            for q in 0..r {
                let zq = z[q];
                let lq = zq / self.d[q];
                z[q] = lq;
                dr -= zq * lq;
            }
            if dr.is_nan() || dr < tol {
                self.sense[id] &= !ACTIVE;
                continue;
            }
            self.ws[r] = id;
            self.d[r] = dr;
            self.lam[r] = if self.sense[id] & LOWER != 0 {
                -1.0
            } else {
                1.0
            };
            r += 1;
        }
        self.n_active = r;
        self.rb_ids = cand;
    }

    /// Set up a new problem (cold). `h` is `n x n`, `a` is `m x n`, both
    /// row-major.
    pub fn setup(
        &mut self,
        n: usize,
        m: usize,
        h: &[f64],
        f: &[f64],
        a: &[f64],
        bu: &[f64],
        bl: &[f64],
    ) -> Result<(), Exit> {
        self.ready = false;
        self.n = n;
        self.m = m;
        self.soft.clear();
        self.soft.resize(m, 0.0);
        self.soft_w.clear();
        self.soft_w.resize(m, 0.0);
        self.n_soft = 0;
        self.n_soft_l1 = 0;
        self.a.resize(m * n, 0.0);
        self.bu.resize(m, 0.0);
        self.bl.resize(m, 0.0);
        self.rinv.resize(arsum(n), 0.0);
        self.rinv_small = false;
        self.rinv_prev.reserve(arsum(n));
        self.gen_rows.reserve(m);
        self.h_ident = false;
        self.m_valid = false;
        self.reuse_miss = 0;
        self.nz_stale = true;
        self.rext.clear();
        self.rext.resize(n, 0);
        self.mm.resize(m * n, 0.0);
        self.mext.clear();
        self.mext.resize(m, n);
        self.scaling.resize(m, 1.0);
        self.v.resize(n, 0.0);
        self.dupper.resize(m, 0.0);
        self.dlower.resize(m, 0.0);
        self.sense.clear();
        self.sense.resize(m, 0);
        self.x.resize(n, 0.0);
        self.u.resize(n, 0.0);
        self.mu.resize(m, 0.0);
        self.resize_working_set(n + 2);
        self.ws_mark.clear();
        self.ws_mark.resize(m, 0);
        self.gram_slot.clear();
        self.gram_slot.resize(m, NONE);
        self.gram_owner.clear();
        self.reset_workspace();
        self.update_matrices(h, a)?;
        self.update_vectors(f, bu, bl)?;
        self.ready = true;
        Ok(())
    }

    fn resize_working_set(&mut self, cap: usize) {
        let n = self.n;
        self.lam.resize(cap, 0.0);
        self.lam_star.resize(cap, 0.0);
        self.l.resize(arsum(cap) + 2 * cap, 0.0);
        self.d.resize(cap, 0.0);
        self.xldl.resize(cap.max(n), 0.0);
        self.zldl.resize(cap.max(n), 0.0);
        self.scratch.resize(cap.max(n), 0.0);
        self.scratch2.resize(cap.max(n), 0.0);
        self.ws.resize(cap, 0);
    }

    /// Make constraints soft (DAQP's soft constraints with a purely
    /// quadratic penalty): row `i` with `rho[i] > 0` may be violated by a
    /// slack `s ≥ 0` at the cost `s² / (2 rho[i])`, i.e. the problem becomes
    ///
    /// ```text
    /// min ½xᵀHx + fᵀx + Σ s_i²/(2ρ_i)   s.t.  bl - s ≤ A x ≤ bu + s,
    /// ```
    ///
    /// which is the QP with one explicit slack per soft row (`H` block
    /// `1/ρ_i`, `s ≥ 0`) with the slacks eliminated: in the dual, a soft row
    /// only adds `ρ_i` (normalised) to its diagonal of `M Mᵀ`. `rho` is in
    /// the scale of the original problem, one entry per constraint (0:
    /// hard). Call after [`setup`] and before the first solve; the weights
    /// stay until the next `setup` (the working set is restarted).
    ///
    /// [`setup`]: Daqp::setup
    pub fn set_soft(&mut self, rho: &[f64]) {
        let w = vec![0.0; rho.len()];
        self.set_soft_weights(rho, &w);
    }

    /// Soft constraints with a linear (L1) and a quadratic weight (DAQP's
    /// soft constraints, `daqp_set_soft_weights` with the same weights on
    /// both sides): row `i` with `rho[i] > 0` may be violated by a slack
    /// `s ≥ 0` at the cost `w[i]·s + s²/(2 rho[i])`:
    ///
    /// ```text
    /// min ½xᵀHx + fᵀx + Σ (w_i s_i + s_i²/(2ρ_i))   s.t.  bl - s ≤ A x ≤ bu + s.
    /// ```
    ///
    /// The slack stays zero while the multiplier is at most `w[i]`, so a
    /// large `w` makes the penalty exact (the constraint holds whenever it
    /// can); a large `rho` makes the penalty almost purely linear. This is
    /// the QP with explicit slacks (`H` block `1/ρ`, linear cost `w`, one
    /// slack per side, `s ≥ 0`) with the slacks eliminated. Both weights
    /// are in the scale of the original problem; `w[i] > 0` needs
    /// `rho[i] > 0`. Call after [`setup`] and before the first solve; the
    /// weights stay until the next `setup` (the working set is restarted).
    /// Block exchanges are not used while soft constraints are set.
    ///
    /// [`setup`]: Daqp::setup
    pub fn set_soft_weights(&mut self, rho: &[f64], w: &[f64]) {
        assert_eq!(
            rho.len(),
            self.m,
            "set_soft_weights: one rho per constraint"
        );
        assert_eq!(w.len(), self.m, "set_soft_weights: one w per constraint");
        for i in 0..self.m {
            assert!(
                rho[i] >= 0.0 && w[i] >= 0.0 && (w[i] == 0.0 || rho[i] > 0.0),
                "set_soft_weights: row {i} needs rho > 0 for w > 0 (and both >= 0)"
            );
        }
        self.soft.copy_from_slice(rho);
        self.soft_w.copy_from_slice(w);
        self.n_soft = rho.iter().filter(|&&r| r > 0.0).count();
        self.n_soft_l1 = (0..self.m).filter(|&i| rho[i] > 0.0 && w[i] > 0.0).count();
        self.resize_working_set(self.n + self.n_soft + 2);
        for i in 0..self.m {
            self.sense[i] &= !(SLACK_FIXED | SLACK_SWITCHED);
            if self.soft[i] > 0.0 {
                self.sense[i] &= !IMMUTABLE;
            }
        }
        self.deactivate();
    }

    #[inline(always)]
    fn is_soft(&self, id: usize) -> bool {
        self.n_soft > 0 && self.soft[id] > 0.0
    }

    /// Soft row whose slack may be nonzero (adds ρ to its pivot).
    #[inline(always)]
    fn is_free_soft(&self, id: usize) -> bool {
        self.is_soft(id) && self.sense[id] & SLACK_FIXED == 0
    }

    /// Normalised linear weight of constraint `id` (0 if none).
    #[inline(always)]
    fn soft_w_n(&self, id: usize) -> f64 {
        if self.n_soft_l1 == 0 {
            return 0.0;
        }
        self.soft_w[id] / self.scaling[id]
    }

    /// Signed violation of a free soft constraint for multiplier `lam`
    /// (normalised); at `lam = 0` its negative shifts the dual linear term.
    fn soft_residual(&self, id: usize, lam: f64) -> f64 {
        let w = self.soft_w_n(id);
        if w == 0.0 {
            return if lam == 0.0 { 0.0 } else { self.rho(id) * lam };
        }
        self.rho(id) * (lam + if self.sense[id] & LOWER != 0 { w } else { -w })
    }

    /// Contribution of the slack of soft constraint `id` to `fval`.
    fn soft_penalty_of(&self, id: usize, lam: f64) -> f64 {
        let w = self.soft_w_n(id);
        if w == 0.0 {
            return self.rho(id) * lam * lam;
        }
        if self.sense[id] & SLACK_FIXED != 0 {
            return 0.0;
        }
        self.rho(id) * (lam * lam - w * w)
    }

    /// Free soft constraints in the working set.
    fn free_soft_active(&self) -> usize {
        if self.n_soft == 0 {
            return 0;
        }
        self.ws[..self.n_active]
            .iter()
            .filter(|&&id| self.is_free_soft(id))
            .count()
    }

    /// Normalised reciprocal weight of constraint `id` (0 if hard).
    #[inline(always)]
    fn rho(&self, id: usize) -> f64 {
        if self.n_soft == 0 {
            return 0.0;
        }
        let s = self.scaling[id];
        self.soft[id] * s * s
    }

    /// Largest violation of a soft constraint by the current solution, in
    /// the scale of the original problem.
    pub fn soft_slack(&self) -> f64 {
        let n = self.n;
        let mut w: f64 = 0.0;
        for i in 0..self.m {
            if self.soft[i] > 0.0 {
                let v = dot(&self.a[i * n..(i + 1) * n], &self.x);
                w = w.max(v - self.bu[i]).max(self.bl[i] - v);
            }
        }
        w
    }

    /// New `H` and `A` (same dimensions). The constraints of the previous
    /// working set are activated again once [`update_vectors`], which has
    /// to follow, is called.
    ///
    /// [`update_vectors`]: Daqp::update_vectors
    pub fn update_matrices(&mut self, h: &[f64], a: &[f64]) -> Result<(), Exit> {
        let (n, m) = (self.n, self.m);
        self.ready = false;
        self.products_on = false;
        self.solves_since_matrices = 0;
        self.gram_full = false;
        if !self.gram_owner.is_empty() {
            self.gram_slot.fill(NONE);
            self.gram_owner.clear();
        }
        // Rows of A that changed (all of them after a setup), and the columns
        // of their nonzeros
        let mw = n.div_ceil(64).max(1);
        let ident = is_identity(h, n);
        let reuse = std::mem::replace(&mut self.m_valid, false);
        let detect = reuse && (self.reuse_miss < 2 || self.reuse_miss.is_multiple_of(16));
        if ident {
            self.load_a(a, detect, true);
            // The nonzero patterns were not updated
            self.nz_stale = true;
            self.update_m_identity(detect);
            return Ok(());
        }
        self.h_ident = false;
        // R (upper Cholesky factor of H), in place in the packed rinv. A
        // singular H is shifted by eps I (and solved by proximal iterations).
        let off = |i: usize| (2 * n - i - 1) * i / 2; // rinv[off(i) + j] = R[i][j], j >= i
        let zero_tol = self.settings.zero_tol;
        let hmax = (0..n).map(|i| h[i * n + i].abs()).fold(0.0, f64::max);
        if !all_finite(&h[..n * n]) {
            return Err(Exit::NonConvex);
        }
        let mut eps = 0.0;
        let mut tries = 0;
        let small = n <= DENSE_N;
        let mut rn2 = [0.0; DENSE_N];
        loop {
            if small {
                let rel = if eps > 0.0 { zero_tol.sqrt() } else { zero_tol };
                match chol_inv_small(
                    h,
                    n,
                    eps,
                    zero_tol,
                    self.small_u
                        .get_or_insert_with(|| Box::new([[0.0; DENSE_N]; DENSE_N])),
                    &mut rn2,
                ) {
                    Some((lo, hi)) if lo > rel * hi => break,
                    _ => {}
                }
            } else {
                let r = &mut self.rinv;
                for i in 0..n {
                    r[off(i) + i] = h[i * n + i] + eps;
                    for j in i + 1..n {
                        r[off(i) + j] = 0.5 * (h[i * n + j] + h[j * n + i]);
                    }
                }
                let (mut min_piv, mut max_piv) = (f64::INFINITY, 0.0f64);
                let mut ok = true;
                // A dense H: left-looking rows in register tiles
                // ([`chol_row_tile`]), the same sums in the same order.
                let dense = n >= 8 && {
                    let nz: usize = (0..n)
                        .map(|i| {
                            h[i * n + i..(i + 1) * n]
                                .iter()
                                .filter(|&&x| x != 0.0)
                                .count()
                        })
                        .sum();
                    4 * nz >= 3 * arsum(n)
                };
                for i in 0..n {
                    if dense {
                        chol_row_tile(r, n, i);
                        let tail = &mut r[off(i) + i..off(i) + n];
                        let piv = tail[0];
                        if piv.is_nan() || piv <= zero_tol {
                            ok = false;
                            break;
                        }
                        min_piv = min_piv.min(piv);
                        max_piv = max_piv.max(piv);
                        let piv = piv.sqrt();
                        tail[0] = piv;
                        let inv = 1.0 / piv;
                        for x in tail[1..].iter_mut() {
                            *x *= inv;
                        }
                        self.rext[i] = n - 1;
                        continue;
                    }
                    let tail = &mut r[off(i) + i..];
                    let piv = tail[0];
                    if piv.is_nan() || piv <= zero_tol {
                        ok = false;
                        break;
                    }
                    min_piv = min_piv.min(piv);
                    max_piv = max_piv.max(piv);
                    let piv = piv.sqrt();
                    tail[0] = piv;
                    let inv = 1.0 / piv;
                    for x in tail[1..n - i].iter_mut() {
                        *x *= inv;
                    }
                    // Trailing update: R[k][k..n] -= R[i][k] * R[i][k..n], k > i,
                    // over the nonzero extent of row i only (a block diagonal or
                    // banded H keeps its structure).
                    let (ri, rest) = tail.split_at_mut(n - i);
                    let ext = ri.iter().rposition(|&x| x != 0.0).unwrap_or(0) + i;
                    self.rext[i] = ext;
                    let mut start = 0;
                    for k in i + 1..=ext {
                        let rik = ri[k - i];
                        let len = n - k;
                        if rik != 0.0 {
                            axmy(
                                &mut rest[start..start + ext + 1 - k],
                                rik,
                                &ri[k - i..=ext - i],
                            );
                        }
                        start += len;
                    }
                }
                let rel = if eps > 0.0 { zero_tol.sqrt() } else { zero_tol };
                if ok && min_piv > rel * max_piv {
                    break;
                }
            }
            if eps == 0.0 {
                eps = self.settings.eps_prox.abs().max(zero_tol.sqrt() * hmax);
                if eps <= 0.0 {
                    return Err(Exit::NonConvex);
                }
            } else {
                tries += 1;
                if tries > 16 {
                    return Err(Exit::NonConvex);
                }
                eps *= 2.0;
            }
        }
        self.prox_eps = eps;
        self.hmax = hmax;
        if eps > 0.0 {
            self.hh.clear();
            self.hh.extend_from_slice(&h[..n * n]);
            self.xold.resize(n, 0.0);
            self.pd.resize(n, 0.0);
            self.phd.resize(n, 0.0);
        }
        let r = &mut self.rinv;
        self.rinv_small = small;
        if small {
            // The inverse stays in small_u (rows i..n of row i)
            for i in 0..n {
                self.rext[i] = n - 1;
            }
        } else {
            // Invert R in place (upper triangular, row by row from the bottom):
            // Rinv[i][i] = 1/R[i][i]; Rinv[i][j] = -(sum_{k=i+1..=j} R[i][k] Rinv[k][j]) / R[i][i]
            // A dense R: register tiles ([`inv_row_tile`]).
            let dense = n >= 8 && {
                let fill: usize = (0..n).map(|k| self.rext[k] + 1 - k).sum();
                4 * fill >= 3 * arsum(n)
            };
            for i in (0..n).rev() {
                if dense {
                    let sc = &mut self.scratch[..n];
                    inv_row_tile(r, n, i, sc);
                    let ri = &mut r[off(i) + i..off(i) + n];
                    let inv = 1.0 / ri[0];
                    ri[0] = inv;
                    for j in i + 1..n {
                        ri[j - i] = -sc[j] * inv;
                    }
                    self.rext[i] = n - 1;
                    continue;
                }
                let (cur, below) = r.split_at_mut(off(i) + n);
                let ri = &mut cur[off(i) + i..]; // R[i][i..n]
                let inv = 1.0 / ri[0];
                let sc = &mut self.scratch[..n];
                // sc[j] = sum_k R[i][k] Rinv[k][j], over the nonzeros of row i of
                // R; rext[k] is the last nonzero of row k of the inverse, k > i.
                let ext_r = self.rext[i];
                let mut ext = i;
                for k in i + 1..=ext_r {
                    if ri[k - i] != 0.0 {
                        ext = ext.max(self.rext[k]);
                    }
                }
                sc[i..=ext].fill(0.0);
                let mut start = 0;
                for k in i + 1..=ext_r {
                    let rik = ri[k - i];
                    if rik != 0.0 {
                        let e = self.rext[k];
                        axmy(&mut sc[k..=e], -rik, &below[start..start + e + 1 - k]);
                    }
                    start += n - k;
                }
                ri[0] = inv;
                for j in i + 1..=ext {
                    ri[j - i] = -sc[j] * inv;
                }
                ri[ext + 1 - i..n - i].fill(0.0);
                self.rext[i] = ext;
            }
        }
        // Conditioning estimate: cond(H) >= max (H^-1)_ii * max H_ii
        let (mut hinv_max, mut hmax) = (0.0f64, 0.0f64);
        for i in 0..n {
            let nrm = if small {
                rn2[i]
            } else {
                let row = &r[off(i) + i..off(i) + n];
                dot(row, row)
            };
            hinv_max = hinv_max.max(nrm);
            hmax = hmax.max(h[i * n + i] + eps);
        }
        self.ill_conditioned = hinv_max * hmax > REFINE_COND;

        // Rows of the inverse factor that changed
        self.r_dirty.clear();
        self.r_dirty.resize(mw, 0);
        // Rows of M can only be kept if some row of the inverse factor is
        // unchanged: otherwise A is not even compared (a changing H, e.g.
        // a whole-body QP, would pay for the comparison on every retry).
        let mut detect_a = false;
        if detect && self.rinv_prev.len() == arsum(n) {
            for k in 0..n {
                let rng = off(k) + k..off(k) + n;
                let row = if small {
                    &su(&self.small_u)[k][k..n]
                } else {
                    &self.rinv[rng.clone()]
                };
                if !same_bits(row, &self.rinv_prev[rng]) {
                    self.r_dirty[k / 64] |= 1 << (k % 64);
                } else {
                    detect_a = true;
                }
            }
        }
        self.load_a(a, detect_a, false);
        let r = &self.rinv;

        // M = A Rinv, normalised; a row is kept if neither its row of A nor
        // a row of the inverse factor that it uses has changed.
        let mut kept = 0usize;
        self.gen_rows.clear();
        // A dense inverse factor: the rows of A with many nonzeros are
        // formed four at a time ([`rinv_product_tile`]) after the loop.
        let tile = !small && n >= 8 && {
            let fill: usize = (0..n).map(|k| self.rext[k] + 1 - k).sum();
            4 * fill >= 3 * arsum(n)
        };
        for row in 0..m {
            if detect_a
                && !self.row_dirty[row]
                && self.a_nz[row * mw..(row + 1) * mw]
                    .iter()
                    .zip(&self.r_dirty)
                    .all(|(a, d)| a & d == 0)
            {
                kept += 1;
                continue;
            }
            let ar = &self.a[row * n..(row + 1) * n];
            let mr = &mut self.mm[row * n..(row + 1) * n];
            let nrm2 = if small {
                let first = ar.iter().position(|&x| x != 0.0).unwrap_or(n);
                let single = first + 1 >= n || ar[first + 1..].iter().all(|&x| x == 0.0);
                if first == n {
                    mr.fill(0.0);
                    0.0
                } else if single {
                    // A bound-like row: a scaled row of the inverse factor,
                    // normalised in the same pass (its norm is known)
                    let ak = ar[first];
                    let nrm2 = ak * ak * rn2[first];
                    let old = self.sense[row];
                    if nrm2 < zero_tol {
                        mr.fill(0.0);
                        self.scaling[row] = 1.0;
                        self.sense[row] = ZERO_ROW | IMMUTABLE;
                    } else {
                        let sc = 1.0 / nrm2.sqrt();
                        for x in mr[..first].iter_mut() {
                            *x = 0.0;
                        }
                        for (x, &v) in mr[first..]
                            .iter_mut()
                            .zip(&su(&self.small_u)[first][first..n])
                        {
                            *x = ak * v * sc;
                        }
                        self.scaling[row] = sc;
                        self.sense[row] = if old & ZERO_ROW != 0 { 0 } else { old };
                    }
                    self.mext[row] = last_nonzero(mr);
                    continue;
                } else {
                    // A general row: normalised after the loop, when the
                    // stores of its entries have retired (reading them back
                    // at once stalls store forwarding)
                    let u = su(&self.small_u);
                    let mut nrm = 0.0;
                    for (j, x) in mr.iter_mut().enumerate() {
                        let mut s = 0.0;
                        for (k, &ak) in ar[..=j].iter().enumerate() {
                            s += ak * u[k][j];
                        }
                        *x = s;
                        nrm += s * s;
                    }
                    self.gen_rows.push(row);
                    self.scaling[row] = nrm;
                    continue;
                }
            } else {
                if tile && 2 * ar.iter().filter(|&&x| x != 0.0).count() > n {
                    self.gen_rows.push(row);
                    continue;
                }
                mr.fill(0.0);
                for k in 0..n {
                    let ak = ar[k];
                    if ak != 0.0 {
                        let e = self.rext[k];
                        axmy(&mut mr[k..=e], -ak, &r[off(k) + k..=off(k) + e]);
                    }
                }
                dot(mr, mr)
            };
            normalize_m_row(
                mr,
                &mut self.sense[row],
                &mut self.scaling[row],
                nrm2,
                zero_tol,
            );
            self.mext[row] = last_nonzero(mr);
        }
        if tile {
            for rows in self.gen_rows.chunks(4) {
                rinv_product_tile(r, &self.a, &mut self.mm, n, rows);
            }
            for &row in &self.gen_rows {
                let mr = &self.mm[row * n..(row + 1) * n];
                self.scaling[row] = dot(mr, mr);
            }
        }
        for &row in &self.gen_rows {
            let mr = &mut self.mm[row * n..(row + 1) * n];
            let nrm2 = self.scaling[row];
            normalize_m_row(
                mr,
                &mut self.sense[row],
                &mut self.scaling[row],
                nrm2,
                zero_tol,
            );
            self.mext[row] = last_nonzero(mr);
        }
        self.reuse_miss = if kept > 0 {
            0
        } else {
            self.reuse_miss.saturating_add(1)
        };
        // The next update compares the inverse factor only if it detects
        // changes; otherwise an empty copy marks every row as changed.
        self.rinv_prev.clear();
        if self.reuse_miss < 2 || self.reuse_miss.is_multiple_of(16) {
            if self.rinv_small {
                for i in 0..n {
                    self.rinv_prev
                        .extend_from_slice(&su(&self.small_u)[i][i..n]);
                }
            } else {
                self.rinv_prev.extend_from_slice(&self.rinv);
            }
        }
        self.m_valid = true;
        self.reset_workspace();
        self.pending_activate = true;
        Ok(())
    }

    /// Copy `a` into the workspace; with `detect`, compare it row by row
    /// with the previous matrix (`row_dirty`) and update the nonzero
    /// patterns of the rows that changed (`a_nz`, unless `ident`).
    fn load_a(&mut self, a: &[f64], detect: bool, ident: bool) {
        let (n, m) = (self.n, self.m);
        let mw = n.div_ceil(64).max(1);
        self.row_dirty.clear();
        self.row_dirty.resize(m, true);
        if detect {
            self.a_nz.resize(m * mw, 0);
            let stale = std::mem::replace(&mut self.nz_stale, false);
            for row in 0..m {
                let (new, old) = (
                    &a[row * n..(row + 1) * n],
                    &mut self.a[row * n..(row + 1) * n],
                );
                if same_bits(new, old) {
                    self.row_dirty[row] = false;
                    if !stale || ident {
                        continue;
                    }
                } else {
                    old.copy_from_slice(new);
                    if ident {
                        continue;
                    }
                }
                let nz = &mut self.a_nz[row * mw..(row + 1) * mw];
                nz.fill(0);
                for (k, &v) in new.iter().enumerate() {
                    nz[k / 64] |= u64::from(v != 0.0) << (k % 64);
                }
            }
        } else {
            self.a[..m * n].copy_from_slice(&a[..m * n]);
            self.nz_stale = true;
        }
    }

    /// The rest of [`Daqp::update_matrices`] for `H = I`: no factorisation,
    /// `M` is `A` with normalised rows (the same numbers the general path
    /// gives for the identity). `detect`: `a` was compared with the
    /// previous matrix (`row_dirty` valid).
    fn update_m_identity(&mut self, detect: bool) {
        let (n, m) = (self.n, self.m);
        let off = |i: usize| (2 * n - i - 1) * i / 2;
        let was_ident = std::mem::replace(&mut self.h_ident, true);
        self.rinv_small = false;
        if !was_ident || self.rinv.len() != arsum(n) {
            self.rinv.clear();
            self.rinv.resize(arsum(n), 0.0);
            for i in 0..n {
                self.rinv[off(i) + i] = 1.0;
            }
            self.rinv_prev.clear();
            self.rinv_prev.extend_from_slice(&self.rinv);
        }
        for (i, e) in self.rext[..n].iter_mut().enumerate() {
            *e = i;
        }
        self.prox_eps = 0.0;
        self.hmax = 1.0;
        self.ill_conditioned = false;
        let keep_rows = detect && was_ident;
        let zero_tol = self.settings.zero_tol;
        let mut kept = 0usize;
        for row in 0..m {
            if keep_rows && !self.row_dirty[row] {
                kept += 1;
                continue;
            }
            let ar = &self.a[row * n..(row + 1) * n];
            let mr = &mut self.mm[row * n..(row + 1) * n];
            mr.copy_from_slice(ar);
            let nrm2 = if n <= DENSE_N {
                // As the small dense path sums
                let mut s = 0.0;
                for &x in ar.iter() {
                    s += x * x;
                }
                s
            } else {
                dot(ar, ar)
            };
            let old = self.sense[row];
            let base = if old & ZERO_ROW != 0 { 0 } else { old };
            if nrm2 < zero_tol {
                self.scaling[row] = 1.0;
                self.sense[row] = ZERO_ROW | IMMUTABLE;
            } else {
                let s = 1.0 / nrm2.sqrt();
                self.scaling[row] = s;
                for x in mr.iter_mut() {
                    *x *= s;
                }
                self.sense[row] = base;
            }
            self.mext[row] = mr.iter().rposition(|&x| x != 0.0).map_or(0, |p| p + 1);
        }
        self.reuse_miss = if kept > 0 {
            0
        } else {
            self.reuse_miss.saturating_add(1)
        };
        self.m_valid = true;
        self.reset_workspace();
        self.pending_activate = true;
    }

    /// New `f`, `bu`, `bl`. With unchanged matrices the working set and its
    /// factors are kept.
    pub fn update_vectors(&mut self, f: &[f64], bu: &[f64], bl: &[f64]) -> Result<(), Exit> {
        let (n, m) = (self.n, self.m);
        self.ready = false;
        self.bu.copy_from_slice(&bu[..m]);
        self.bl.copy_from_slice(&bl[..m]);
        self.f.clear();
        self.f.extend_from_slice(&f[..n]);
        // Bounds: trivially infeasible, zero rows, equalities
        let (ptol, ztol) = (self.settings.primal_tol, self.settings.zero_tol);
        for i in 0..m {
            let s = self.sense[i];
            if s & ZERO_ROW != 0 {
                if bl[i] > ptol || bu[i] < -ptol {
                    return Err(Exit::Infeasible);
                }
                continue;
            }
            let diff = bu[i] - bl[i];
            if diff < -ptol {
                return Err(Exit::Infeasible);
            } else if diff < ztol {
                if s & AUTO_EQ == 0 || s & ACTIVE == 0 {
                    self.pending_activate = true;
                }
                self.sense[i] |= ACTIVE | IMMUTABLE | AUTO_EQ;
            } else if s & AUTO_EQ != 0 {
                self.sense[i] &= !(ACTIVE | IMMUTABLE | AUTO_EQ);
                self.pending_activate = true;
            }
        }
        // v = R'^-1 f = Rinv' f
        let off = |i: usize| (2 * n - i - 1) * i / 2;
        if self.rinv_small {
            // Column sums over the square copy of the inverse factor of the
            // small dense path (scalar reductions; the axpy form below is
            // vectorised into loads that wait on the previous stores)
            let u = su(&self.small_u);
            for j in 0..n {
                let mut s = 0.0;
                for (i, &fi) in f[..=j].iter().enumerate() {
                    s += fi * u[i][j];
                }
                self.v[j] = s;
            }
        } else {
            self.v.fill(0.0);
            for j in 0..n {
                let fj = f[j];
                if fj != 0.0 {
                    axmy(&mut self.v[j..], -fj, &self.rinv[off(j) + j..off(j) + n]);
                }
            }
        }
        // d = S b + M v
        self.reuse_ind = 0;
        self.v_zero = self.v.iter().all(|&x| x == 0.0);
        if self.rinv_small && !self.v_zero {
            // Short rows: the bounds are added as each product is formed
            // (a separate pass would read back the fresh products)
            mat_vec_ext_d(
                &self.mm,
                n,
                &self.mext,
                &self.v,
                (&bu[..m], &bl[..m], &self.scaling[..m]),
                &mut self.dupper[..m],
                &mut self.dlower[..m],
            );
        } else {
            if self.v_zero {
                self.dlower[..m].fill(0.0);
            } else {
                mat_vec_ext(&self.mm, n, &self.mext, &self.v, &mut self.dlower[..m]);
            }
            for i in 0..m {
                let mv = self.dlower[i];
                self.dupper[i] = bu[i] * self.scaling[i] + mv;
                self.dlower[i] = bl[i] * self.scaling[i] + mv;
            }
        }
        if self.pending_activate || self.n_active == 0 {
            self.reset_workspace();
            self.activate_constraints()?;
            self.pending_activate = false;
        }
        self.ready = true;
        Ok(())
    }

    /// Solve the problem that is set up, starting from the current working
    /// set. With `settings.block_patience > 0` the solve first tries block
    /// exchanges (all multipliers of the wrong sign leave, all violated
    /// constraints enter, per iteration) and falls back on the plain
    /// iterations, from the working set that was reached, when the
    /// violation stops decreasing.
    pub fn solve(&mut self) -> Exit {
        self.stats = Stats::default();
        if !self.ready {
            return Exit::Infeasible;
        }
        self.noise_floor = false;
        // A working set dropped after the last update (`deactivate`, or soft
        // weights set after `setup`) is rebuilt here, so that the
        // equalities enter it again
        if self.pending_activate {
            self.reset_workspace();
            if let Err(e) = self.activate_constraints() {
                return e;
            }
            self.pending_activate = false;
        }
        let mut exit = if self.prox_eps > 0.0 {
            self.prox()
        } else {
            let e = self.inner_solve();
            if e.is_solved() {
                self.ldp2qp_solution();
            }
            e
        };
        if exit.is_solved() {
            self.refine_primal();
            if self.noise_floor && self.violates_hard() {
                exit = Exit::OptimalInexact;
            }
        }
        self.solves_since_matrices += 1;
        exit
    }

    fn inner_solve(&mut self) -> Exit {
        if self.settings.block_patience > 0 && self.n_soft == 0 && self.block_phase() {
            Exit::Optimal
        } else {
            self.ldp()
        }
    }

    /// The shift of `H` in use: 0 for a positive definite `H`, otherwise
    /// the problem is solved by proximal iterations on `H + eps I`.
    pub fn prox_eps(&self) -> f64 {
        self.prox_eps
    }

    // ─── Proximal iterations for a singular H (daqp_prox) ───────────────
    //
    // x_{k+1} = argmin ½x'Hx + f'x + eps/2 ‖x − x_k‖² over the constraints,
    // each an LDP with the factors of H + eps I and v = R'⁻¹(f − eps x_k).
    // The fixed point solves the original problem; the latest x (kept
    // between solves) is the first centre. When the working set did not
    // change, x is moved along the step x_{k+1} − x_k to the minimiser of
    // the original objective or to the first blocking constraint.
    // Not ported: the semi-proximal variant for diagonal H, the adaptive
    // eps and the projected (face) steps.

    fn prox(&mut self) -> Exit {
        let (n, m) = (self.n, self.m);
        let eps = self.prox_eps;
        if !self.x.iter().all(|v| v.is_finite()) {
            self.x.fill(0.0);
        }
        let eta = if self.settings.eta_prox < 0.0 {
            let fmax = self.f.iter().fold(1e4f64, |a, v| a.max(v.abs()));
            1e-6 * fmax / 1e4
        } else {
            self.settings.eta_prox
        };
        let tol_stat = eta / eps;
        let limit = self.settings.iter_limit;
        let mut s_prev = -1.0;
        let mut center_relaxed = false;
        let off = |i: usize| (2 * n - i - 1) * i / 2;
        while self.stats.iterations < limit && self.stats.prox_iterations < limit {
            // v = R'^-1 (f - eps x), d = S b + M v
            self.v.fill(0.0);
            for j in 0..n {
                let g = self.f[j] - eps * self.x[j];
                if g != 0.0 {
                    let row = if self.rinv_small {
                        &su(&self.small_u)[j][j..n]
                    } else {
                        &self.rinv[off(j) + j..off(j) + n]
                    };
                    axmy(&mut self.v[j..], -g, row);
                }
            }
            self.reuse_ind = 0;
            for i in 0..m {
                let mv = dot(&self.mm[i * n..(i + 1) * n], &self.v);
                self.dupper[i] = self.bu[i] * self.scaling[i] + mv;
                self.dlower[i] = self.bl[i] * self.scaling[i] + mv;
            }
            self.xold.copy_from_slice(&self.x);
            self.stats.prox_iterations += 1;
            let ch0 = self.stats.block_changes;
            self.last_iterations = 0;
            let exit = self.inner_solve();
            if !exit.is_solved() {
                return exit;
            }
            self.ldp2qp_solution();
            let unchanged = self.stats.block_changes == ch0 && self.last_iterations <= 1;
            let converged = self
                .x
                .iter()
                .zip(&self.xold)
                .all(|(a, b)| (a - b).abs() <= tol_stat);
            if converged {
                if center_relaxed {
                    // Confirm from the iterate of an inner solve
                    center_relaxed = false;
                    continue;
                }
                return exit;
            }
            center_relaxed = false;
            if !unchanged {
                s_prev = -1.0;
            } else if self.n_active < n {
                match self.prox_step(&mut s_prev) {
                    Some(moved) => center_relaxed = moved,
                    None => return Exit::Unbounded,
                }
            }
        }
        Exit::IterLimit
    }

    /// Move `x` along `d = x − xold`: to the minimiser of the objective
    /// along `d`, or to the first blocking constraint, which joins the
    /// working set. `None` for a descent direction without curvature that
    /// nothing blocks.
    fn prox_step(&mut self, s_prev: &mut f64) -> Option<bool> {
        let (n, m) = (self.n, self.m);
        let (mut moved, mut skipped, mut first) = (false, false, true);
        loop {
            // Step length -g'd / d'Hd
            for i in 0..n {
                self.pd[i] = self.x[i] - self.xold[i];
            }
            mat_vec(&self.hh, n, &self.pd, &mut self.phd);
            let mut gd = dot(&self.f, &self.pd) + dot(&self.x, &self.phd);
            let dhd = dot(&self.pd, &self.phd);
            let dd = dot(&self.pd, &self.pd);
            if gd.is_nan() {
                gd = 0.0;
            }
            if gd >= 0.0 {
                break;
            }
            let mut s = if dhd > self.settings.zero_tol * self.hmax * dd {
                -gd / dhd
            } else {
                INF
            };
            if first {
                // Lagged (Barzilai-Borwein) step length
                let exact = s;
                if exact < INF && *s_prev >= 0.0 {
                    s = s_prev.min(2.0 * exact);
                }
                *s_prev = if exact < INF { exact } else { -1.0 };
                first = false;
            }
            // First inactive constraint that blocks x + s d
            let (mut ind, mut lower) = (NONE, false);
            for i in 0..m {
                if self.sense[i] & (ACTIVE | IMMUTABLE | SET_ASIDE) != 0 {
                    continue;
                }
                let a = &self.a[i * n..(i + 1) * n];
                let ad = dot(a, &self.pd);
                let sb = if ad > 0.0 && self.bu[i] < INF {
                    (self.bu[i] - dot(a, &self.x)) / ad
                } else if ad < 0.0 && self.bl[i] > -INF {
                    (self.bl[i] - dot(a, &self.x)) / ad
                } else {
                    continue;
                };
                if sb < s {
                    s = sb;
                    lower = ad < 0.0;
                    ind = i;
                }
            }
            if ind == NONE {
                if s < INF {
                    axmy(&mut self.x, -s, &self.pd);
                    moved = true;
                } else {
                    return None;
                }
                break;
            }
            *s_prev = -1.0;
            if s >= 0.0 {
                axmy(&mut self.x, -s, &self.pd);
            }
            moved = true;
            if lower {
                self.sense[ind] |= LOWER;
            } else {
                self.sense[ind] &= !LOWER;
            }
            self.add_constraint(ind, if lower { -1.0 } else { 1.0 });
            if self.sing_ind == NONE {
                break;
            }
            // Linearly dependent on the working set: set it aside
            let id = self.drop_singular_last();
            self.sense[id] |= SET_ASIDE;
            skipped = true;
        }
        if skipped {
            for s in self.sense.iter_mut() {
                *s &= !SET_ASIDE;
            }
        }
        Some(moved)
    }

    // ─── Main loop (daqp_ldp) ────────────────────────────────────────────

    fn ldp(&mut self) -> Exit {
        let mut exit = Exit::IterLimit;
        let mut tried_repair = false;
        let mut cycle_counter = 0usize;
        let mut refine_adds = 0;
        let mut dir_ready = false;
        let mut best_fval = -1.0;
        let fval_bound = 2.0 * self.settings.fval_bound;
        self.noise_floor = false;

        // Clean up a singular working set on entry
        if self.sing_ind != NONE
            && self.sing_ind + 1 == self.n_active
            && self.sense[self.ws[self.sing_ind]] & IMMUTABLE == 0
        {
            self.n_active -= 1;
            let id = self.ws[self.n_active];
            self.sense[id] &= !ACTIVE;
            self.sing_ind = NONE;
            if self.reuse_ind > self.n_active {
                self.reuse_ind = self.n_active;
            }
        }

        let mut iter = 1;
        while iter < self.settings.iter_limit {
            if self.sing_ind == NONE {
                dir_ready = false;
                self.compute_csp();
                if !self.remove_blocking() {
                    // lam_star >= 0: dual feasible
                    self.compute_primal_and_fval();
                    if self.fval > fval_bound {
                        exit = Exit::Infeasible;
                        break;
                    }
                    let mut added = self.add_infeasible();
                    // A constraint that the working set implies is only added
                    // for rounding errors in u: drop it and refine u
                    if added && self.sing_ind != NONE {
                        if self.implied_last() {
                            self.drop_singular_last();
                            let na = self.n_active;
                            self.lam_star[..na].copy_from_slice(&self.lam[..na]);
                            self.refine_active();
                            added = self.add_infeasible();
                        } else {
                            dir_ready = true;
                        }
                    }
                    if !added {
                        // Primal feasible: all KKT conditions hold
                        let na = self.n_active;
                        let min_d = self.d[..na].iter().copied().fold(f64::INFINITY, f64::min);
                        // Truly ill-conditioned LDL': refactor for a better pivot order
                        if na > 2 && !tried_repair && min_d < self.settings.refactor_tol {
                            tried_repair = true;
                            for i in 0..na {
                                let id = self.ws[i];
                                if self.dupper[id] - self.dlower[id] > self.settings.zero_tol {
                                    continue;
                                }
                                if self.lam[i] >= 0.0 {
                                    self.sense[id] &= !LOWER;
                                } else {
                                    self.sense[id] |= LOWER;
                                }
                            }
                            self.reset_workspace();
                            let _ = self.activate_constraints();
                            iter += 1;
                            continue;
                        }
                        // Near-singular LDL': one step of iterative refinement
                        if na > 0 && min_d < REFINE_PIVOT && refine_adds < 2 {
                            self.refine_active();
                            added = self.add_infeasible();
                            if added {
                                refine_adds += 1;
                            }
                        }
                        if !added {
                            if self.inconsistent_dual() {
                                exit = Exit::Infeasible;
                                break;
                            }
                            exit = Exit::Optimal;
                            break;
                        }
                    }
                    // Cycle guard
                    if self.fval - best_fval < self.settings.progress_tol {
                        let c = cycle_counter;
                        cycle_counter += 1;
                        if c > self.settings.cycle_tol {
                            if tried_repair {
                                if self.noise_floor {
                                    exit = Exit::Cycle;
                                    break;
                                }
                                self.noise_floor = true;
                            } else {
                                tried_repair = true;
                                self.reset_workspace();
                                let _ = self.activate_constraints();
                            }
                            cycle_counter = 0;
                            best_fval = -1.0;
                        }
                    } else {
                        best_fval = self.fval;
                        cycle_counter = 0;
                        refine_adds = 0;
                    }
                }
            } else {
                // Singular case
                if !dir_ready {
                    self.compute_singular_direction();
                }
                dir_ready = false;
                if !self.remove_blocking() {
                    exit = Exit::Infeasible;
                    break;
                }
            }
            iter += 1;
        }
        self.last_iterations = iter;
        self.stats.iterations += iter;
        exit
    }

    fn reset_workspace(&mut self) {
        self.sing_ind = NONE;
        self.n_active = 0;
        self.reuse_ind = 0;
    }

    #[inline(always)]
    fn row(&self, id: usize) -> &[f64] {
        &self.mm[id * self.n..id * self.n + self.mext[id]]
    }

    #[inline(always)]
    fn bound(&self, id: usize) -> f64 {
        if self.sense[id] & LOWER != 0 {
            self.dlower[id]
        } else {
            self.dupper[id]
        }
    }

    /// x = Rinv (u - v); multipliers in the scale of the original problem.
    fn ldp2qp_solution(&mut self) {
        let n = self.n;
        for i in 0..n {
            self.x[i] = self.u[i] - self.v[i];
        }
        if self.h_ident {
        } else if self.rinv_small {
            // Square copy of the small dense path
            Self::apply_rinv_small(su(&self.small_u), n, &mut self.x);
        } else {
            Self::apply_rinv(&self.rinv, n, &mut self.x);
        }
        for i in 0..self.n_active {
            self.lam_star[i] *= self.scaling[self.ws[i]];
        }
    }

    /// `y ← Rinv y` with the inverse factor in `small_u` (plain sequential
    /// sums: short rows).
    fn apply_rinv_small(u: &Small, n: usize, y: &mut [f64]) {
        for i in 0..n {
            let mut s = 0.0;
            for (&r, &yj) in u[i][i..n].iter().zip(&y[i..n]) {
                s += r * yj;
            }
            y[i] = s;
        }
    }

    fn apply_rinv(rinv: &[f64], n: usize, y: &mut [f64]) {
        let mut disp = 0;
        for i in 0..n {
            let len = n - i;
            y[i] = dot(&rinv[disp..disp + len], &y[i..n]);
            disp += len;
        }
    }

    // ─── Working-set changes ─────────────────────────────────────────────

    fn remove_constraint(&mut self, rm_ind: usize) {
        let id = self.ws[rm_ind];
        self.sense[id] &= !ACTIVE;
        self.update_ldl_remove(rm_ind);
        self.n_active -= 1;
        let na = self.n_active;
        self.ws.copy_within(rm_ind + 1..na + 1, rm_ind);
        self.lam.copy_within(rm_ind + 1..na + 1, rm_ind);
        if rm_ind < self.reuse_ind {
            self.reuse_ind = rm_ind;
        }
        // The removal can lead to singularity (numerics)
        if na > 0 && self.d[na - 1] < self.settings.sing_tol {
            self.sing_ind = na - 1;
        } else {
            self.pivot_last();
        }
    }

    /// Add a constraint; a soft one with a linear weight gets the slack
    /// state that `lam` implies (zero while |λ| < w).
    fn add_constraint(&mut self, add_ind: usize, mut lam: f64) {
        if self.is_soft(add_ind) {
            self.sense[add_ind] &= !SLACK_SWITCHED;
            let w = self.soft_w_n(add_ind);
            let lower = self.sense[add_ind] & LOWER != 0;
            if w > 0.0 {
                self.sense[add_ind] &= !IMMUTABLE;
                let mag = if (if lower { -lam } else { lam }) >= w {
                    w
                } else {
                    0.0
                };
                lam = if lower { -mag } else { mag };
            }
            if w > 0.0 && (if lower { -lam } else { lam }) < w {
                self.sense[add_ind] |= SLACK_FIXED;
            } else {
                self.sense[add_ind] &= !SLACK_FIXED;
            }
        }
        self.add_constraint_keep_slack(add_ind, lam);
    }

    /// Add a constraint keeping the slack state marked in `sense`.
    fn add_constraint_keep_slack(&mut self, add_ind: usize, lam: f64) {
        self.sense[add_ind] |= ACTIVE;
        let rho = if self.is_free_soft(add_ind) {
            self.rho(add_ind)
        } else {
            0.0
        };
        self.update_ldl_add(add_ind, rho);
        self.ws[self.n_active] = add_ind;
        self.lam[self.n_active] = lam;
        self.n_active += 1;
        self.pivot_last();
    }

    /// Add a violated soft constraint with a linear weight (violation
    /// `v > 0`) in the slack state of the multiplier it would take alone
    /// along its new pivot: free if `v > w·d`, else zero (daqp_add_soft).
    fn add_soft(&mut self, id: usize, v: f64) {
        let k = self.n_active;
        let w = self.soft_w_n(id);
        let mut mag = 0.0;
        self.sense[id] &= !(SLACK_SWITCHED | IMMUTABLE);
        self.sense[id] |= SLACK_FIXED | ACTIVE;
        self.update_ldl_add(id, 0.0);
        if v > w * self.d[k] {
            self.sense[id] &= !SLACK_FIXED;
            self.d[k] += self.rho(id);
            mag = w;
            if self.sing_ind == k {
                let ns_active = 1 + self.free_soft_active();
                if self.d[k] >= self.settings.sing_tol && k < self.n + ns_active {
                    self.sing_ind = NONE;
                }
            }
        }
        self.ws[k] = id;
        self.lam[k] = if self.sense[id] & LOWER != 0 {
            -mag
        } else {
            mag
        };
        self.n_active += 1;
        self.pivot_last();
    }

    /// Swap the last two constraints if that gives a better pivot.
    fn pivot_last(&mut self) {
        if self.n_active < 2 || self.sing_ind != NONE {
            return;
        }
        let na = self.n_active;
        let rm_ind = na - 2;
        if self.d[rm_ind] < self.settings.pivot_tol && self.d[rm_ind] < self.d[na - 1] {
            let ind_old = self.ws[rm_ind];
            // Do not swap if it would make the working set singular
            let l = self.l[arsum(na - 1) + rm_ind];
            let d_last = self.d[na - 1];
            if self.d[rm_ind] * d_last < self.settings.sing_tol * (d_last + l * l * self.d[rm_ind])
            {
                return;
            }
            let lam_old = self.lam[rm_ind];
            self.remove_constraint(rm_ind);
            if self.sing_ind != NONE {
                return;
            }
            // Reordering only: the slack state is unchanged
            self.add_constraint_keep_slack(ind_old, lam_old);
        }
    }

    fn drop_singular_last(&mut self) -> usize {
        self.n_active -= 1;
        let id = self.ws[self.n_active];
        self.sense[id] &= !(ACTIVE | IMMUTABLE);
        self.sing_ind = NONE;
        if self.reuse_ind > self.n_active {
            self.reuse_ind = self.n_active;
        }
        id
    }

    // ─── LDL' updates ────────────────────────────────────────────────────

    /// `rho`: the (normalised) reciprocal weight of a free soft slack,
    /// added to the new pivot; 0 otherwise.
    fn update_ldl_add(&mut self, add_ind: usize, rho: f64) {
        self.sing_ind = NONE;
        let n = self.n;
        let k = self.n_active;
        let ns = arsum(k);
        let mut sum;
        if self.gram_on() {
            // l <- M_W m from the cached column of M M'
            let m = self.m;
            let slot = self.gram_col(add_ind);
            let col = &self.gram[slot * m..(slot + 1) * m];
            sum = col[add_ind] + rho;
            for i in 0..k {
                self.l[ns + i] = col[self.ws[i]];
            }
        } else {
            // Rows of M are zero after mext: dot over the common nonzero
            // extent only, rounded up to whole chunks of four so that the
            // sums are the same numbers as over the whole rows.
            let ext4 = |e: usize| (e.div_ceil(4) * 4).min(n);
            let ei = self.mext[add_ind];
            let mi = &self.mm[add_ind * n..(add_ind + 1) * n];
            let e = ext4(ei);
            sum = dot(&mi[..e], &mi[..e]) + rho;
            for i in 0..k {
                let id = self.ws[i];
                let e = ext4(self.mext[id].min(ei));
                self.l[ns + i] = dot(&self.mm[id * n..id * n + e], &mi[..e]);
            }
        }
        self.d[k] = sum;
        if k == 0 {
            if sum < self.settings.sing_tol {
                self.sing_ind = 0;
            }
            return;
        }
        // Forward substitution: l <- L \ l
        {
            let (prev, new) = self.l.split_at_mut(ns);
            let mut disp = 0;
            for i in 0..k {
                let s = new[i] - dot(&prev[disp..disp + i], &new[..i]);
                new[i] = s;
                disp += i + 1;
            }
            // l_i <- l_i / d_i,  d_new -= l' D l
            for i in 0..k {
                let tmp = new[i];
                new[i] /= self.d[i];
                sum -= tmp * new[i];
            }
        }
        self.d[k] = sum;
        // Refine the pivot if it might be dominated by rounding errors
        if sum >= self.settings.sing_tol && self.n_soft == 0 {
            let min_d = self.d[..k].iter().copied().fold(1.0, f64::min);
            if k >= n || sum * min_d < PIVOT_REFINE_GAIN * f64::EPSILON {
                self.refine_pivot(add_ind, ns);
            }
        }
        // A free soft slack adds rho to its pivot and so relaxes the rank
        // condition (more than n rows may be active)
        let ns_active = if self.n_soft > 0 {
            self.free_soft_active() + usize::from(rho > 0.0)
        } else {
            0
        };
        if self.d[k] < self.settings.sing_tol || k >= n + ns_active {
            self.sing_ind = k;
        }
    }

    fn update_ldl_remove(&mut self, rm_ind: usize) {
        let na = self.n_active;
        if na == rm_ind + 1 {
            return;
        }
        let n_update = na - rm_ind - 1;
        let l = &mut self.l;
        let w = &mut self.zldl[rm_ind..];
        // Remove column rm_ind and move the rows below up: new row i − 1 is
        // old row i without its entry rm_ind (which goes to w). Packed rows
        // only move to lower addresses, so the copies may overlap.
        for (w_count, i) in (rm_ind + 1..na).enumerate() {
            let old = arsum(i);
            let new = arsum(i - 1);
            w[w_count] = l[old + rm_ind];
            l.copy_within(old..old + rm_ind, new);
            l.copy_within(old + rm_ind + 1..old + i, new + rm_ind);
        }
        // Algorithm C1 in Gill et al. 1974 for the rank-one update, four
        // steps (columns) at a time: the parameters of a block come from its
        // first rows, then each row below takes all of its steps in one
        // pass (adjacent entries of L, w loaded once). Every entry sees the
        // same operations in the same order as one step at a time.
        let mut alpha = self.d[rm_ind];
        let mut j0 = 0;
        while j0 < n_update {
            let nb = (n_update - j0).min(4);
            let mut pb = [0.0; 4];
            let mut bb = [0.0; 4];
            for b in 0..nb {
                let j = j0 + b;
                let i = rm_ind + 1 + j;
                let p = w[j];
                let dbar = self.d[i] + alpha * p * p;
                self.d[i - 1] = dbar;
                let beta = p * alpha / dbar;
                alpha = self.d[i] * alpha / dbar;
                pb[b] = p;
                bb[b] = beta;
                // Rows of the block below step j
                for r in j + 1..j0 + nb {
                    let nd = arsum(rm_ind + r) + rm_ind + j;
                    w[r] -= p * l[nd];
                    l[nd] += beta * w[r];
                }
            }
            let mut base = arsum(rm_ind + j0 + nb) + rm_ind + j0;
            if nb == 4 {
                for r in j0 + 4..n_update {
                    let mut wr = w[r];
                    let lr: &mut [f64; 4] = (&mut l[base..base + 4]).try_into().unwrap();
                    for b in 0..4 {
                        wr -= pb[b] * lr[b];
                        lr[b] += bb[b] * wr;
                    }
                    w[r] = wr;
                    base += rm_ind + r + 1;
                }
            } else {
                for r in j0 + nb..n_update {
                    let mut wr = w[r];
                    let lr = &mut l[base..base + nb];
                    for b in 0..nb {
                        wr -= pb[b] * lr[b];
                        lr[b] += bb[b] * wr;
                    }
                    w[r] = wr;
                    base += rm_ind + r + 1;
                }
            }
            j0 += nb;
        }
    }

    /// x <- (L D L')^-1 x for the working set (in xldl).
    fn solve_working_set(&mut self) {
        let na = self.n_active;
        let mut disp = 0;
        for i in 0..na {
            let s = self.xldl[i] - dot(&self.l[disp..disp + i], &self.xldl[..i]);
            self.xldl[i] = s;
            disp += i + 1;
        }
        for i in 0..na {
            self.xldl[i] /= self.d[i];
        }
        solve_lt(&self.l, &mut self.xldl, na);
    }

    /// y -= M_W' dlam
    fn sub_working_set_rows(
        mm: &[f64],
        n: usize,
        ext: &[usize],
        ws: &[usize],
        dlam: &[f64],
        y: &mut [f64],
    ) {
        for (i, &id) in ws.iter().enumerate() {
            let e = ext[id];
            axmy(&mut y[..e], dlam[i], &mm[id * n..id * n + e]);
        }
    }

    /// Recompute the new row of L (and its pivot) from an explicit residual.
    fn refine_pivot(&mut self, add_ind: usize, l_start: usize) {
        let (k, n) = (self.n_active, self.n);
        self.reuse_ind = 0; // xldl and zldl are scratch
        // c = L' \ l
        self.scratch[..k].copy_from_slice(&self.l[l_start..l_start + k]);
        self.scratch2[..k].copy_from_slice(&self.l[l_start..l_start + k]);
        solve_lt(&self.l, &mut self.scratch, k);
        let mut rr = [0.0; 2];
        for it in 0..2 {
            // r = m - M_W' c
            self.zldl[..n].copy_from_slice(&self.mm[add_ind * n..(add_ind + 1) * n]);
            Self::sub_working_set_rows(
                &self.mm,
                n,
                &self.mext,
                &self.ws[..k],
                &self.scratch,
                &mut self.zldl,
            );
            rr[it] = dot(&self.zldl[..n], &self.zldl[..n]);
            if it == 1 {
                break;
            }
            for i in 0..k {
                let id = self.ws[i];
                self.xldl[i] = -dot(&self.mm[id * n..(id + 1) * n], &self.zldl[..n]);
            }
            self.solve_working_set();
            for i in 0..k {
                self.scratch[i] -= self.xldl[i];
            }
        }
        if k < n && rr[1] >= PIVOT_REFINE_DECREASE * rr[0] {
            return; // Nonsingular: keep the original row (untouched in l)
        }
        self.d[k] = 0.0;
        // New row of L: l = L' c
        for j in 0..k {
            let mut s = self.scratch[j];
            for i in j + 1..k {
                s += self.l[arsum(i) + j] * self.scratch[i];
            }
            self.scratch[j] = s;
        }
        self.l[l_start..l_start + k].copy_from_slice(&self.scratch[..k]);
    }

    // ─── Iteration steps ─────────────────────────────────────────────────

    /// Constrained stationary point: (M_W M_W') lam_star = -d_W.
    fn compute_csp(&mut self) {
        let na = self.n_active;
        let mut disp = arsum(self.reuse_ind);
        for i in self.reuse_ind..na {
            let id = self.ws[i];
            let mut s = -self.bound(id) - dot(&self.l[disp..disp + i], &self.xldl[..i]);
            // Linear weight of a nonzero slack
            if self.n_soft_l1 > 0 && self.is_free_soft(id) {
                s -= self.soft_residual(id, 0.0);
            }
            self.xldl[i] = s;
            disp += i + 1;
        }
        for i in self.reuse_ind..na {
            self.zldl[i] = self.xldl[i] / self.d[i];
        }
        self.lam_star[..na].copy_from_slice(&self.zldl[..na]);
        solve_lt(&self.l, &mut self.lam_star, na);
        self.reuse_ind = na;
    }

    /// u = -M_W' lam_star, fval = ||u||^2.
    fn compute_primal_and_fval(&mut self) {
        let n = self.n;
        if self.products_pay(self.dense_products_cost()) {
            let sp = self.products.as_mut().unwrap();
            let na = self.n_active;
            sp.primal(
                &self.ws[..na],
                &self.lam_star[..na],
                &self.scaling,
                &mut self.u,
            );
            self.fval = dot(&self.u, &self.u) + self.soft_penalty();
            return;
        }
        self.u.fill(0.0);
        Self::sub_working_set_rows(
            &self.mm,
            n,
            &self.mext,
            &self.ws[..self.n_active],
            &self.lam_star,
            &mut self.u,
        );
        self.fval = dot(&self.u, &self.u) + self.soft_penalty();
    }

    /// Slack penalties of the active soft constraints in `fval` (0 without
    /// any); clears the slack-switch marks (a primal step was made).
    fn soft_penalty(&mut self) -> f64 {
        if self.n_soft == 0 {
            return 0.0;
        }
        let mut s = 0.0;
        for i in 0..self.n_active {
            let id = self.ws[i];
            if self.is_soft(id) {
                s += self.soft_penalty_of(id, self.lam_star[i]);
                self.sense[id] &= !SLACK_SWITCHED;
            }
        }
        s
    }

    /// mu = M u for all constraints.
    fn compute_mu(&mut self) {
        self.stats.scans += 1;
        if self.products_pay(self.dense_products_cost()) {
            let sp = self.products.as_mut().unwrap();
            sp.mu(&self.u, &self.scaling, &mut self.mu);
            return;
        }
        mat_vec_ext(&self.mm, self.n, &self.mext, &self.u, &mut self.mu);
    }

    // ─── Cached columns of M M' ──────────────────────────────────────────

    #[inline]
    fn gram_on(&self) -> bool {
        self.settings.gram_cache && (self.gram_full || self.solves_since_matrices >= 1)
    }

    /// Compute all of `M Mᵀ` now (`m²` numbers, `m²·n` operations), for
    /// matrices that will stay: no solve then pays for a column, from the
    /// first one on. Dropped by [`Daqp::update_matrices`].
    pub fn precompute_gram(&mut self) {
        let (n, m) = (self.n, self.m);
        if !self.ready || self.gram_full {
            return;
        }
        self.gram.clear();
        self.gram.resize(m * m, 0.0);
        self.gram_owner.clear();
        self.gram_owner.extend(0..m);
        // Lower triangle by rows (row i against rows 0..=i, each up to the
        // shorter extent), then mirrored.
        for i in 0..m {
            self.gram_slot[i] = i;
            let ei = self.mext[i];
            let ri = &self.mm[i * n..i * n + ei];
            for j in 0..=i {
                let e = ei.min(self.mext[j]);
                self.gram[i * m + j] = dot(&ri[..e], &self.mm[j * n..j * n + e]);
            }
        }
        for i in 0..m {
            for j in 0..i {
                self.gram[j * m + i] = self.gram[i * m + j];
            }
        }
        self.gram_full = true;
    }

    /// Whether all of `M Mᵀ` is held (see [`Daqp::precompute_gram`]).
    pub fn gram_is_full(&self) -> bool {
        self.gram_full
    }

    /// Slot of column `id` of M M', computed if it is not cached. A column
    /// of a constraint outside the working set may be evicted for it.
    fn gram_col(&mut self, id: usize) -> usize {
        let slot = self.gram_slot[id];
        if slot != NONE {
            return slot;
        }
        let (n, m) = (self.n, self.m);
        let cap = m.min(2 * (n + 2));
        debug_assert!(!self.gram_full);
        if self.gram.len() < cap * m {
            self.gram.resize(cap * m, 0.0);
        }
        let slot = if self.gram_owner.len() < cap {
            self.gram_owner.push(id);
            self.gram_owner.len() - 1
        } else {
            loop {
                self.gram_hand = (self.gram_hand + 1) % cap;
                let owner = self.gram_owner[self.gram_hand];
                if self.sense[owner] & ACTIVE == 0 {
                    self.gram_slot[owner] = NONE;
                    self.gram_owner[self.gram_hand] = id;
                    break self.gram_hand;
                }
            }
        };
        self.gram_slot[id] = slot;
        self.stats.gram_misses += 1;
        mat_vec_ext(
            &self.mm,
            n,
            &self.mext,
            &self.mm[id * n..id * n + self.mext[id]],
            &mut self.gram[slot * m..(slot + 1) * m],
        );
        slot
    }

    fn noise(&self) -> f64 {
        if !self.noise_floor {
            return 0.0;
        }
        let s: f64 = self.lam_star[..self.n_active].iter().map(|l| l.abs()).sum();
        -ADD_NOISE_GAIN * f64::EPSILON * s
    }

    /// Add the most violated constraint. Returns whether one was added.
    fn add_infeasible(&mut self) -> bool {
        let ep = -self.settings.primal_tol;
        let noise = self.noise();
        self.compute_mu();
        let mut min_val = 0.0;
        let mut add_ind = NONE;
        let mut is_upper = false;
        for j in 0..self.m {
            if self.sense[j] & (ACTIVE | IMMUTABLE) != 0 {
                continue;
            }
            let mu = self.mu[j];
            let cand = self.dupper[j] - mu;
            // Most rows are ruled out by their violation alone
            if cand >= min_val && mu - self.dlower[j] >= min_val {
                continue;
            }
            let bound = (ep * self.scaling[j]).min(noise);
            if cand < min_val && cand < bound {
                add_ind = j;
                is_upper = true;
                min_val = cand;
            } else {
                let cand = mu - self.dlower[j];
                if cand < min_val && cand < bound {
                    add_ind = j;
                    is_upper = false;
                    min_val = cand;
                }
            }
        }
        if add_ind == NONE {
            return false;
        }
        if is_upper {
            self.sense[add_ind] &= !LOWER;
        } else {
            self.sense[add_ind] |= LOWER;
        }
        std::mem::swap(&mut self.lam, &mut self.lam_star);
        if self.n_soft_l1 > 0 && self.is_soft(add_ind) && self.soft_w_n(add_ind) > 0.0 {
            self.add_soft(add_ind, -min_val);
        } else {
            self.add_constraint(add_ind, if is_upper { -min_val } else { min_val });
        }
        true
    }

    /// Lower bound Σ ρ_i p_i² (free soft slacks) on the dual curvature
    /// along the singular direction p = lam_star; zero if the slacks only
    /// carry rounding (daqp_soft_curvature).
    fn soft_curvature(&self) -> f64 {
        let (mut c, mut ps, mut pp) = (0.0, 0.0, 0.0);
        for i in 0..=self.sing_ind {
            let id = self.ws[i];
            let p2 = self.lam_star[i] * self.lam_star[i];
            pp += p2;
            if self.is_free_soft(id) {
                c += self.rho(id) * p2;
                ps += p2;
            }
        }
        if ps > SOFT_CURV_TOL * pp { c } else { 0.0 }
    }

    /// Step lam toward lam_star (along lam_star if singular) until a
    /// multiplier reaches zero (removal) or, for a soft constraint with a
    /// linear weight, passes `w` (its slack switches). A singular direction
    /// through free slacks is blocked by them. Returns false if the full
    /// step is taken (singular: infeasible), true if the working set changed.
    fn remove_blocking(&mut self) -> bool {
        let singular = self.sing_ind != NONE;
        let has_l1 = self.n_soft_l1 > 0;
        let tol = if singular {
            self.settings.zero_tol
        } else {
            self.settings.dual_tol
        };
        let soft_curv = if singular && self.n_soft > 0 {
            self.soft_curvature()
        } else {
            0.0
        };
        if singular && self.n_soft > 0 && soft_curv == 0.0 {
            for i in 0..=self.sing_ind {
                if self.is_free_soft(self.ws[i]) {
                    self.lam_star[i] = 0.0;
                }
            }
        }
        let na = self.n_active;
        let mut alpha = INF;
        let mut rm_ind = NONE;
        let mut rm_target = 0.0;
        for i in 0..na {
            let id = self.ws[i];
            let s = self.sense[id];
            if s & IMMUTABLE != 0 {
                continue;
            }
            let lower = s & LOWER != 0;
            let ystar = if lower {
                -self.lam_star[i]
            } else {
                self.lam_star[i]
            };
            let mut target;
            if !has_l1 || !self.is_soft(id) {
                if ystar >= -tol {
                    continue;
                }
                target = 0.0;
            } else {
                // The multiplier is confined to [0, w] while the slack is zero
                // and to [w, inf) otherwise; the state switches when it leaves
                let w = self.soft_w_n(id);
                let fixed = s & SLACK_FIXED != 0;
                target = if fixed { 0.0 } else { w };
                if ystar >= (if singular { 0.0 } else { target }) - tol {
                    if !fixed || w == 0.0 || ystar <= (if singular { 0.0 } else { w }) + tol {
                        continue;
                    }
                    target = w; // A zero slack is released
                }
                // Switching back at w without a primal step is rounding
                let y = if lower { -self.lam[i] } else { self.lam[i] };
                if !singular
                    && w > 0.0
                    && target == w
                    && s & SLACK_SWITCHED != 0
                    && y == w
                    && w - ystar <= 1e-6 * (1.0 + w)
                {
                    continue;
                }
            }
            let y = if lower { -self.lam[i] } else { self.lam[i] };
            let p = if singular { ystar } else { ystar - y };
            let mut cand = (target - y) / p;
            if target != 0.0 && cand < 0.0 {
                cand = 0.0;
            }
            if cand < alpha {
                alpha = cand;
                rm_ind = i;
                rm_target = target;
            }
        }
        if rm_ind == NONE {
            if soft_curv > 0.0 {
                // Blocked by the slacks (only when singular)
                let si = self.sing_ind;
                if self.d[si] < soft_curv {
                    self.d[si] = soft_curv;
                }
                if self.reuse_ind > si {
                    self.reuse_ind = si;
                }
                self.sing_ind = NONE;
                return true;
            }
            return false;
        }
        // A zero-length switch cannot make progress when the CSP is singular
        if singular && alpha <= 0.0 {
            rm_target = 0.0;
        }
        if singular {
            for i in 0..na {
                self.lam[i] += alpha * self.lam_star[i];
            }
        } else {
            for i in 0..na {
                self.lam[i] += alpha * (self.lam_star[i] - self.lam[i]);
            }
        }
        self.sing_ind = NONE;
        let id = self.ws[rm_ind];
        if rm_target == 0.0 {
            self.remove_constraint(rm_ind);
            if has_l1 {
                for i in 0..self.n_active {
                    self.sense[self.ws[i]] &= !SLACK_SWITCHED;
                }
            }
            return true;
        }
        // The slack switches state: only rho on the diagonal changes
        let lam = if self.sense[id] & LOWER != 0 {
            -rm_target
        } else {
            rm_target
        };
        let release = self.sense[id] & SLACK_FIXED != 0;
        if release {
            self.sense[id] &= !SLACK_FIXED;
        } else {
            self.sense[id] |= SLACK_FIXED;
        }
        self.sense[id] |= SLACK_SWITCHED;
        if rm_ind == self.n_active - 1 && !singular {
            // The last pivot: nothing else depends on it
            let rho = self.rho(id);
            self.d[rm_ind] += if release { rho } else { -rho };
            self.lam[rm_ind] = lam;
            if self.reuse_ind > rm_ind {
                self.reuse_ind = rm_ind;
            }
            let ns_active = self.free_soft_active();
            if self.d[rm_ind] < self.settings.sing_tol || rm_ind >= self.n + ns_active {
                self.sing_ind = rm_ind;
            } else {
                self.pivot_last();
            }
        } else {
            self.remove_constraint(rm_ind);
            if self.sing_ind == NONE {
                self.add_constraint_keep_slack(id, lam);
            }
        }
        true
    }

    fn compute_singular_direction(&mut self) {
        let s = self.sing_ind;
        let off = arsum(s);
        for i in 0..s {
            self.lam_star[i] = -self.l[off + i];
        }
        solve_lt(&self.l, &mut self.lam_star, s);
        self.lam_star[s] = 1.0;
        // Orient as a descent direction (a zero slack at w points the other way)
        let id = self.ws[s];
        let lower = self.sense[id] & LOWER != 0;
        let mut flip = lower;
        if self.is_soft(id) && self.sense[id] & SLACK_FIXED != 0 {
            let w = self.soft_w_n(id);
            let y = if lower { -self.lam[s] } else { self.lam[s] };
            if w > 0.0 && y >= w - self.settings.dual_tol {
                flip = !lower;
            }
        }
        if flip {
            for x in self.lam_star[..=s].iter_mut() {
                *x = -*x;
            }
        }
    }

    /// Whether the last (singular) constraint is implied by the others.
    fn implied_last(&mut self) -> bool {
        self.compute_singular_direction();
        let s = self.sing_ind;
        let (mut residual, mut scale) = (0.0, 1.0);
        for i in 0..=s {
            let id = self.ws[i];
            let term = self.lam_star[i] * self.bound(id);
            residual += term;
            scale += term.abs();
            let sn = self.sense[id];
            if i < s && sn & IMMUTABLE == 0 {
                let y = if sn & LOWER != 0 {
                    -self.lam_star[i]
                } else {
                    self.lam_star[i]
                };
                if y < -self.settings.zero_tol {
                    return false; // Can leave
                }
            }
        }
        residual.abs() <= self.settings.primal_tol * scale
    }

    /// Whether the singular direction certifies inconsistent equalities.
    fn certified_dependency(&mut self) -> bool {
        let (na, n) = (self.n_active, self.n);
        for i in 0..na {
            if self.sense[self.ws[i]] & IMMUTABLE == 0 && self.lam_star[i] != 0.0 {
                return false;
            }
        }
        self.reuse_ind = 0;
        self.zldl[..n].fill(0.0);
        Self::sub_working_set_rows(
            &self.mm,
            n,
            &self.mext,
            &self.ws[..na],
            &self.lam_star,
            &mut self.zldl,
        );
        let rmax = self.zldl[..n].iter().fold(0.0f64, |a, r| a.max(r.abs()));
        let p1: f64 = self.lam_star[..na].iter().map(|l| l.abs()).sum();
        rmax <= self.settings.zero_tol * p1
    }

    /// Whether -d_W' lam exceeds fval by more than rounding allows.
    fn inconsistent_dual(&self) -> bool {
        let (mut dl, mut tol) = (0.0, 0.0);
        for i in 0..self.n_active {
            let id = self.ws[i];
            if self.is_soft(id) {
                return false;
            }
            let l = self.lam_star[i];
            dl += l * self.bound(id);
            tol += l.abs() * self.scaling[id];
        }
        -dl > 2.0 * self.fval + self.settings.primal_tol * tol
    }

    /// Multiplier that re-adds constraint `id` with the slack state marked
    /// in `sense` (daqp_activate_constraint).
    fn activation_lam(&self, id: usize) -> f64 {
        let w = if self.is_soft(id) {
            self.soft_w_n(id)
        } else {
            0.0
        };
        let lam = if w > 0.0 {
            if self.sense[id] & SLACK_FIXED == 0 {
                w + 1.0
            } else {
                0.9 * w
            }
        } else {
            1.0
        };
        if self.sense[id] & LOWER != 0 {
            -lam
        } else {
            lam
        }
    }

    /// Activate the constraints that are marked active (equalities first).
    fn activate_constraints(&mut self) -> Result<(), Exit> {
        let m = self.m;
        let mut first_mutable = m;
        let mut flag = Ok(());
        for i in 0..m {
            let s = self.sense[i];
            if s & ACTIVE == 0 || s & ZERO_ROW != 0 {
                continue;
            }
            if s & IMMUTABLE == 0 {
                if i < first_mutable {
                    first_mutable = i;
                }
                continue;
            }
            self.add_constraint(i, if s & LOWER != 0 { -1.0 } else { 1.0 });
            if self.sing_ind != NONE {
                let implied = self.implied_last();
                let infeasible = !implied && self.certified_dependency();
                self.drop_singular_last();
                if infeasible {
                    flag = Err(Exit::Infeasible);
                } else if !implied && flag.is_ok() {
                    flag = Err(Exit::OverdeterminedInitial);
                }
            }
        }
        for i in first_mutable..m {
            let s = self.sense[i];
            if s & ACTIVE == 0 || s & IMMUTABLE != 0 {
                continue;
            }
            let lam = self.activation_lam(i);
            self.add_constraint(i, lam);
            if self.sing_ind != NONE {
                self.drop_singular_last();
                for j in i + 1..m {
                    if self.sense[j] & IMMUTABLE == 0 {
                        self.sense[j] &= !ACTIVE;
                    }
                }
                return flag;
            }
        }
        flag
    }

    /// One step of iterative refinement of lam_star and u on the working set.
    fn refine_active(&mut self) {
        let (na, n) = (self.n_active, self.n);
        self.reuse_ind = 0;
        for i in 0..na {
            let id = self.ws[i];
            let mut r = dot(self.row(id), &self.u) - self.bound(id);
            if self.is_free_soft(id) {
                r -= self.soft_residual(id, self.lam_star[i]);
            }
            self.xldl[i] = r;
        }
        self.solve_working_set();
        for i in 0..na {
            self.lam_star[i] += self.xldl[i];
        }
        Self::sub_working_set_rows(
            &self.mm,
            n,
            &self.mext,
            &self.ws[..na],
            &self.xldl,
            &mut self.u,
        );
        self.fval = dot(&self.u, &self.u) + self.soft_penalty();
    }

    /// Refine x with the residuals of the active constraints in the
    /// original problem (only when rounding might exceed primal_tol).
    fn refine_primal(&mut self) {
        let (na, n) = (self.n_active, self.n);
        if na == 0 || self.sing_ind != NONE || self.n_soft > 0 {
            return;
        }
        if !self.ill_conditioned {
            let mut scale2 = self.fval;
            for v in &self.v {
                scale2 = scale2.max(v * v);
            }
            let min_d = self.d[..na].iter().copied().fold(1.0, f64::min);
            let err = REFINE_GAIN * f64::EPSILON;
            let pt = self.settings.primal_tol;
            if err * err * scale2 <= pt * pt * min_d * min_d {
                return;
            }
        }
        self.reuse_ind = 0;
        let mut dfval = 0.0;
        for i in 0..na {
            let id = self.ws[i];
            let b = if self.sense[id] & LOWER != 0 {
                self.bl[id]
            } else {
                self.bu[id]
            };
            let val = dot(&self.a[id * n..(id + 1) * n], &self.x) - b;
            dfval += self.lam_star[i] * val;
            self.xldl[i] = val * self.scaling[id];
        }
        self.solve_working_set();
        self.zldl[..n].fill(0.0);
        Self::sub_working_set_rows(
            &self.mm,
            n,
            &self.mext,
            &self.ws[..na],
            &self.xldl,
            &mut self.zldl,
        );
        dfval += 0.5 * dot(&self.zldl[..n], &self.zldl[..n]);
        if self.rinv_small {
            Self::apply_rinv_small(su(&self.small_u), n, &mut self.zldl);
        } else {
            Self::apply_rinv(&self.rinv, n, &mut self.zldl);
        }
        for i in 0..n {
            self.x[i] += self.zldl[i];
        }
        for i in 0..na {
            self.lam_star[i] += self.xldl[i] * self.scaling[self.ws[i]];
        }
        self.fval += 2.0 * dfval;
    }

    fn violates_hard(&self) -> bool {
        let n = self.n;
        let tol = self.settings.primal_tol;
        for i in 0..self.m {
            let s = self.sense[i];
            if (s & IMMUTABLE != 0 && s & ACTIVE == 0) || self.soft[i] > 0.0 {
                continue;
            }
            let val = dot(&self.a[i * n..(i + 1) * n], &self.x);
            if val > self.bu[i] + tol || val < self.bl[i] - tol {
                return true;
            }
        }
        false
    }

    // ─── Block exchanges ─────────────────────────────────────────────────

    /// Block exchanges (primal-dual active set / block principal pivoting on
    /// the dual): per iteration, every working-set constraint whose
    /// multiplier has the wrong sign leaves and every violated constraint
    /// enters (most violated first; one that would make the working set
    /// singular is left out). The total violation (primal + dual) has to
    /// decrease; after `block_patience` iterations without a new best the
    /// phase stops and the plain iterations continue from the working set
    /// reached. Returns true if the optimum was reached and verified here.
    fn block_phase(&mut self) -> bool {
        if self.sing_ind != NONE {
            return false;
        }
        let (n, m) = (self.n, self.m);
        let ep = -self.settings.primal_tol;
        let dtol = self.settings.dual_tol;
        let mut best = f64::INFINITY;
        let mut stall = 0;
        let mut optimal = false;
        // With the structure of M, M u by recursion is cheaper than from
        // the columns of M Mᵀ
        let gram = self.gram_on() && !self.products_pay(self.m * self.n_active);
        let mut rm = std::mem::take(&mut self.block_rm);
        let mut cand = std::mem::take(&mut self.block_cand);
        for _ in 0..self.settings.block_limit {
            self.compute_csp();
            let na = self.n_active;
            if gram {
                // mu = M u = -(M M')_W lam_star from the cached columns
                self.stats.gram_scans += 1;
                self.mu.fill(0.0);
                let mut i = 0;
                // Four columns per pass over mu
                while i + 4 <= na {
                    let c: [usize; 4] = std::array::from_fn(|q| self.gram_col(self.ws[i + q]) * m);
                    let l = &self.lam_star[i..i + 4];
                    let g = &self.gram;
                    let (g0, g1) = (&g[c[0]..c[0] + m], &g[c[1]..c[1] + m]);
                    let (g2, g3) = (&g[c[2]..c[2] + m], &g[c[3]..c[3] + m]);
                    for (j, mu) in self.mu.iter_mut().enumerate() {
                        *mu -= (l[0] * g0[j] + l[1] * g1[j]) + (l[2] * g2[j] + l[3] * g3[j]);
                    }
                    i += 4;
                }
                while i < na {
                    let slot = self.gram_col(self.ws[i]);
                    axmy(
                        &mut self.mu,
                        self.lam_star[i],
                        &self.gram[slot * m..(slot + 1) * m],
                    );
                    i += 1;
                }
            } else {
                self.compute_primal_and_fval();
                self.compute_mu();
            }
            let mut merit = 0.0;
            rm.clear();
            for i in 0..na {
                let s = self.sense[self.ws[i]];
                if s & IMMUTABLE != 0 {
                    continue;
                }
                let y = if s & LOWER != 0 {
                    -self.lam_star[i]
                } else {
                    self.lam_star[i]
                };
                if y < -dtol {
                    merit -= y;
                    rm.push(self.ws[i]);
                }
            }
            cand.clear();
            for j in 0..m {
                if self.sense[j] & (ACTIVE | IMMUTABLE) != 0 {
                    continue;
                }
                let mu = self.mu[j];
                let bound = ep * self.scaling[j];
                let cu = self.dupper[j] - mu;
                if cu < bound {
                    merit -= cu;
                    cand.push((cu, j, true));
                } else {
                    let cl = mu - self.dlower[j];
                    if cl < bound {
                        merit -= cl;
                        cand.push((cl, j, false));
                    }
                }
            }
            if rm.is_empty() && cand.is_empty() {
                optimal = true;
                break;
            }
            if merit < best {
                best = merit;
                stall = 0;
            } else {
                stall += 1;
                if stall >= self.settings.block_patience {
                    break;
                }
            }
            self.stats.block_iterations += 1;
            cand.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
            // Only the constraints violated by at least block_add_frac of
            // the largest violation enter (all of them with 0)
            if let Some(&(worst, _, _)) = cand.first() {
                let frac = self.settings.block_add_frac;
                cand.retain(|c| c.0 <= frac * worst);
            }
            // Apply the changes one by one (updates of the factors) or by
            // refactorising from the first removed constraint on, whichever
            // costs less.
            let na = self.n_active;
            let first = rm
                .iter()
                .filter_map(|id| self.ws[..na].iter().position(|w| w == id))
                .min()
                .unwrap_or(na);
            let seq_cost: f64 = rm
                .iter()
                .filter_map(|id| self.ws[..na].iter().position(|w| w == id))
                .map(|pos| ((na - pos) * na) as f64)
                .sum::<f64>()
                + cand.len() as f64 * (na * na) as f64 * 0.5;
            let t = (na - first + cand.len()) as f64;
            let pf = first as f64;
            let tail_cost = t * pf * pf * 0.5 + t * t * pf * 0.5 + t * t * t / 6.0;
            let has_eq = self.ws[first..na]
                .iter()
                .any(|&id| self.sense[id] & IMMUTABLE != 0);
            if self.gram_full && !has_eq && tail_cost < seq_cost {
                let mut tail = std::mem::take(&mut self.rb_tail);
                tail.clear();
                for &id in &self.ws[first..na] {
                    if !rm.contains(&id) {
                        tail.push((id, self.sense[id] & LOWER != 0));
                    }
                }
                for &(_, j, upper) in &cand {
                    tail.push((j, !upper));
                }
                let before = self.n_active;
                self.refactor_tail(first, &tail);
                self.stats.block_changes +=
                    rm.len() + (self.n_active + rm.len()).saturating_sub(before);
                self.rb_tail = tail;
                continue;
            }
            let mut broken = false;
            for &id in &rm {
                let Some(pos) = self.ws[..self.n_active].iter().position(|&w| w == id) else {
                    continue;
                };
                self.remove_constraint(pos);
                self.stats.block_changes += 1;
                if self.sing_ind != NONE {
                    broken = true;
                    break;
                }
            }
            if broken {
                break;
            }
            for &(_, j, upper) in &cand {
                if self.n_active >= n {
                    break;
                }
                if upper {
                    self.sense[j] &= !LOWER;
                } else {
                    self.sense[j] |= LOWER;
                }
                self.add_constraint(j, 0.0);
                if self.sing_ind != NONE {
                    self.drop_singular_last();
                } else {
                    self.stats.block_changes += 1;
                }
            }
        }
        self.block_rm = rm;
        self.block_cand = cand;
        let na = self.n_active;
        if optimal {
            if gram {
                self.compute_primal_and_fval();
            }
            let min_d = self.d[..na].iter().copied().fold(f64::INFINITY, f64::min);
            if min_d >= REFINE_PIVOT && !self.inconsistent_dual() {
                self.lam[..na].copy_from_slice(&self.lam_star[..na]);
                return true;
            }
        }
        // Hand over to the plain iterations with a dual feasible iterate
        self.stats.block_fallback = true;
        for i in 0..na {
            self.lam[i] = if self.sense[self.ws[i]] & LOWER != 0 {
                -1.0
            } else {
                1.0
            };
        }
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rnd(seed: &mut u64) -> f64 {
        *seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((*seed >> 11) as f64 / (1u64 << 53) as f64) - 0.5
    }

    /// An identity H takes the shortcut; switching between it and other
    /// Hessians in updates gives the solutions of fresh setups.
    /// A recycled solver (used, with soft rows and a cached M Mᵀ) is the
    /// same as a new one, but for its allocations.
    #[test]
    fn recycled_solver_is_a_new_one() {
        let mut seed = 5;
        for n in [6, 24] {
            let m = 2 * n;
            let mut h = vec![0.0; n * n];
            for i in 0..n {
                h[i * n + i] = 2.0 + rnd(&mut seed);
            }
            let a: Vec<f64> = (0..m * n).map(|_| rnd(&mut seed)).collect();
            let f: Vec<f64> = (0..n).map(|_| rnd(&mut seed)).collect();
            let bu = vec![0.2; m];
            let bl = vec![-0.2; m];
            let mut d = Daqp::new(Settings::default());
            d.setup(n, m, &h, &f, &a, &bu, &bl).unwrap();
            d.set_soft(&vec![0.5; m]);
            assert!(d.solve().is_solved());
            d.precompute_gram();
            let settings = Settings {
                primal_tol: 1e-7,
                ..Settings::default()
            };
            d.recycle(settings.clone());
            d.small_u = None; // the one buffer that is kept as it is
            assert_eq!(format!("{d:?}"), format!("{:?}", Daqp::new(settings)));
        }
    }

    /// Change detection across regimes: H changes every step for a while
    /// (detection backs off, then retries every 16 updates), then stays
    /// constant with only some rows of A changing (rows of M are kept),
    /// on the small dense path and the general one.
    #[test]
    fn changing_then_fixed_hessian_updates_match_setup() {
        let mut seed = 11;
        for n in [6, 20] {
            let m = 2 * n;
            let mut warm = Daqp::new(Settings::default());
            let mut h = vec![0.0; n * n];
            let mut a: Vec<f64> = (0..m * n).map(|_| rnd(&mut seed)).collect();
            for step in 0..60 {
                if step < 35 || step % 9 == 0 {
                    // H = G Gᵀ + I, new
                    let g: Vec<f64> = (0..n * n).map(|_| rnd(&mut seed)).collect();
                    for i in 0..n {
                        for j in 0..n {
                            h[i * n + j] = (0..n).map(|k| g[i * n + k] * g[j * n + k]).sum::<f64>()
                                + if i == j { 1.0 } else { 0.0 };
                        }
                    }
                }
                let r = step % m;
                for j in 0..n {
                    a[r * n + j] = rnd(&mut seed);
                }
                let f: Vec<f64> = (0..n).map(|_| rnd(&mut seed)).collect();
                let bu: Vec<f64> = (0..m).map(|_| 0.3 + 0.1 * rnd(&mut seed)).collect();
                let bl: Vec<f64> = bu.iter().map(|b| -b).collect();
                let mut fresh = Daqp::new(Settings::default());
                fresh.setup(n, m, &h, &f, &a, &bu, &bl).unwrap();
                assert!(fresh.solve().is_solved());
                if step == 0 {
                    warm.setup(n, m, &h, &f, &a, &bu, &bl).unwrap();
                } else {
                    warm.update_matrices(&h, &a).unwrap();
                    warm.update_vectors(&f, &bu, &bl).unwrap();
                }
                assert!(warm.solve().is_solved());
                for (x, y) in warm.x().iter().zip(fresh.x()) {
                    assert!((x - y).abs() < 1e-9, "n {n} step {step}: {x} vs {y}");
                }
            }
        }
    }

    #[test]
    fn identity_hessian_updates_match_setup() {
        let mut seed = 3;
        for n in [5, 24] {
            let m = 2 * n;
            let eye: Vec<f64> = (0..n * n)
                .map(|i| if i % (n + 1) == 0 { 1.0 } else { 0.0 })
                .collect();
            let mut h2 = eye.clone();
            for i in 0..n {
                h2[i * n + i] = 2.0;
                if i + 1 < n {
                    h2[i * n + i + 1] = 0.3;
                    h2[(i + 1) * n + i] = 0.3;
                }
            }
            let mut warm = Daqp::new(Settings::default());
            let mut a = vec![0.0; m * n];
            let seq = [&eye, &eye, &eye, &h2, &eye, &h2, &h2, &eye, &eye];
            for (step, h) in seq.iter().enumerate() {
                // Lower triangular A (zero tails), new on every other step
                // and partly changed otherwise (rows kept)
                if step % 2 == 0 {
                    for r in 0..m {
                        for j in 0..=(r % n) {
                            a[r * n + j] = rnd(&mut seed);
                        }
                    }
                } else {
                    a[3 * n] += 0.1;
                }
                let f: Vec<f64> = (0..n).map(|_| rnd(&mut seed)).collect();
                let bu: Vec<f64> = (0..m).map(|_| 0.2 + 0.1 * rnd(&mut seed)).collect();
                let bl: Vec<f64> = bu.iter().map(|b| -b).collect();
                let mut fresh = Daqp::new(Settings::default());
                fresh.setup(n, m, h, &f, &a, &bu, &bl).unwrap();
                assert!(fresh.solve().is_solved());
                if step == 0 {
                    warm.setup(n, m, h, &f, &a, &bu, &bl).unwrap();
                } else {
                    warm.update_matrices(h, &a).unwrap();
                    warm.update_vectors(&f, &bu, &bl).unwrap();
                }
                assert!(warm.solve().is_solved());
                for (x, y) in warm.x().iter().zip(fresh.x()) {
                    assert!((x - y).abs() < 1e-9, "n {n} step {step}: {x} vs {y}");
                }
            }
        }
    }
}
