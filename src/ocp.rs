//! Structure-exploiting dual active-set solver for optimal control problems
//! (uncondensed MPC), on top of the DAQP port [`crate::daqp`].
//!
//! Like DAQP's multistage solver (after DAOCP, Zaupa et al. 2026), the OCP
//! is turned into DAQP's least-distance problem by a Riccati recursion: with
//! `Ruu_k = L_k L_kᵀ` the cost-to-go Hessian of the inputs of stage `k`, the
//! inputs are written as
//!
//! ```text
//!   u_k = K_k x_k + k_k + L_k⁻ᵀ v_k,     x_{k+1} = A_k x_k + B_k u_k + b_k,
//! ```
//!
//! which turns the cost into `J* + ½‖v‖²` (`J*` the unconstrained optimum)
//! and every constraint `lower ≤ C_k x_k + D_k u_k ≤ upper` into
//! `dl ≤ M v ≤ du`. A row of `M` of stage `k` touches `v_0 … v_k` only.
//!
//! Unlike DAQP's multistage solver, `M` is formed explicitly (one backward
//! pass per constraint, `O(N²)` numbers) and kept while the matrices of the
//! OCP stay the same. Each call then costs a Riccati pass over the vectors
//! (`O(N)`), and the dual active-set iterations run on the dense LDP with
//! everything [`crate::daqp`] has: block exchanges, the cached `M Mᵀ`
//! (computed once for time-invariant matrices) and hot starts. The working
//! set can be moved one stage forward between calls, as the horizon moves
//! in MPC ([`ShiftMode`]).
//!
//! Self-contained like [`crate::daqp`]: plain slices, matrices in
//! column-major order (nalgebra's layout).
//!
//! Limits: `x_0` is given; no terminal cost (fold it into the last stage);
//! `R_k + B_kᵀ P_{k+1} B_k` must be positive definite (no proximal
//! iterations here); the memory of `M` grows with `N²`.

#![allow(clippy::needless_range_loop, clippy::too_many_arguments)]

use crate::daqp::{Daqp, Exit, Settings, Stats, same_bits};

const BIG: f64 = 1e30;
/// `gnz`: no single nonzero / all zero.
const NONE: usize = usize::MAX;
const ZERO_G: usize = usize::MAX - 1;

/// A constraint row `c x + d u`: a bound on one state (`c` has one
/// nonzero, `d` none), on one input, or general.
#[derive(Clone, Copy, Debug, PartialEq)]
enum RowKind {
    State(usize, f64),
    Input(usize, f64),
    General,
}

impl RowKind {
    fn of(c: &[f64], d: &[f64]) -> Self {
        let single = |v: &[f64]| {
            let mut nz = v.iter().enumerate().filter(|(_, x)| **x != 0.0);
            match (nz.next(), nz.next()) {
                (Some((j, &x)), None) => Some((j, x)),
                _ => None,
            }
        };
        let none = |v: &[f64]| v.iter().all(|x| *x == 0.0);
        match (single(c), single(d)) {
            (Some((j, x)), None) if none(d) => RowKind::State(j, x),
            (None, Some((j, x))) if none(c) => RowKind::Input(j, x),
            _ => RowKind::General,
        }
    }
}

/// `init + a·b` for short vectors (one accumulator, in order).
#[inline(always)]
fn sdot_acc(init: f64, a: &[f64], b: &[f64]) -> f64 {
    let mut s = init;
    for (x, y) in a.iter().zip(b) {
        s += x * y;
    }
    s
}

/// One stage of the OCP: dynamics `x_{k+1} = A x_k + B u_k + bias`, cost
/// `½xᵀQx + ½uᵀRu + uᵀSx + qᵀx + rᵀu`, constraints
/// `lower ≤ C x_k + D u_k ≤ upper` (infinite bounds allowed). Matrices are
/// column-major: `a` nx×nx, `b` nx×nu, `q_mat` nx×nx, `r_mat` nu×nu,
/// `s_mat` nu×nx, `c` ng×nx, `d` ng×nu.
#[derive(Clone, Copy, Debug)]
pub struct Stage<'a> {
    pub a: &'a [f64],
    pub b: &'a [f64],
    pub bias: &'a [f64],
    pub q_mat: &'a [f64],
    pub r_mat: &'a [f64],
    pub s_mat: &'a [f64],
    pub q: &'a [f64],
    pub r: &'a [f64],
    pub c: &'a [f64],
    pub d: &'a [f64],
    pub lower: &'a [f64],
    pub upper: &'a [f64],
}

/// How the working set of the previous solve starts the next one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ShiftMode {
    /// As it is (hot start).
    Off,
    /// Moved one stage forward (stage `k` → `k − 1`, the last stage kept),
    /// for a horizon that moves by one stage per call.
    Always,
    /// Moved if, at the latest solve, the moved set was closer to the
    /// solution's working set than the unmoved one (as DAQP's multistage
    /// `DAQP_MULTISTAGE_UPDATE_SHIFT`).
    Auto,
}

/// Timings of the latest [`DaqpOcp::update`] (ns).
#[derive(Clone, Copy, Debug, Default)]
pub struct Timing {
    /// Riccati factorisation and `M` (only when the matrices changed).
    pub matrices_ns: u64,
    /// Riccati pass over the vectors and the bounds of the LDP.
    pub vectors_ns: u64,
    /// Hand-over to the LDP solver (incl. `M Mᵀ`).
    pub ldp_ns: u64,
    /// Moving the working set (warm start).
    pub shift_ns: u64,
}

/// Solver workspace; keeps the factorisation, `M` and the working set
/// between calls.
#[derive(Clone, Debug)]
pub struct DaqpOcp {
    pub shift: ShiftMode,
    /// Compute all of `M Mᵀ` once the matrices have stayed the same for one
    /// call (`m²` numbers); otherwise its columns are cached lazily.
    pub full_gram: bool,
    pub ldp: Daqp,
    n_st: usize,
    nx: usize,
    nu: usize,
    ng: Vec<usize>,
    goff: Vec<usize>,
    m: usize,
    nv: usize,
    ready: bool,
    same_matrices: usize,
    // Copies of the matrices (change detection), column-major, per stage
    mats: Vec<f64>,
    // Row-major copies: a (nx·nx), b (nx·nu), c (ng·nx), d (ng·nu)
    a: Vec<f64>,
    b: Vec<f64>,
    c: Vec<f64>,
    d: Vec<f64>,
    // Riccati factors per stage: K (nu·nx), L (nu·nu, lower), L⁻ᵀ (nu·nu),
    // P_{k+1} (nx·nx)
    k: Vec<f64>,
    l: Vec<f64>,
    lti: Vec<f64>,
    p: Vec<f64>,
    // M (m·nv) and the identity Hessian of the LDP
    mm: Vec<f64>,
    eye: Vec<f64>,
    // Scratch of build_m: closed loop A + B K, (B L⁻ᵀ)ᵀ, g of each row and
    // its single nonzero, the moved block Ψ
    acl: Vec<f64>,
    blt: Vec<f64>,
    gm: Vec<f64>,
    gnz: Vec<usize>,
    psi: Vec<f64>,
    psi2: Vec<f64>,
    // Kind of each constraint row (bound on one state or input?)
    row_kind: Vec<RowKind>,
    tmp_h: Vec<f64>,
    tmp_ru: Vec<f64>,
    tmp_ws: Vec<(usize, bool)>,
    tmp_moved: Vec<(usize, bool)>,
    tmp_dx: Vec<f64>,
    // Vectors: feed-forward, LQR trajectory, LDP bounds
    kff: Vec<f64>,
    pv: Vec<f64>,
    du: Vec<f64>,
    dl: Vec<f64>,
    zero: Vec<f64>,
    // Results
    xs: Vec<f64>,
    us: Vec<f64>,
    xl: Vec<f64>,
    ul: Vec<f64>,
    // Working sets for the shift (ids, at lower)
    prev_ws: Vec<(usize, bool)>,
    use_shift: bool,
    tmp_ids: Vec<usize>,
    tmp_lower: Vec<bool>,
    timing: Timing,
}

impl Default for DaqpOcp {
    fn default() -> Self {
        Self::new(Settings::default())
    }
}

/// Column-major element (i, j) of a matrix with `rows` rows.
#[inline(always)]
fn cm(m: &[f64], rows: usize, i: usize, j: usize) -> f64 {
    m[j * rows + i]
}

impl DaqpOcp {
    pub fn new(settings: Settings) -> Self {
        Self {
            shift: ShiftMode::Auto,
            full_gram: true,
            ldp: Daqp::new(settings),
            n_st: 0,
            nx: 0,
            nu: 0,
            ng: Vec::new(),
            goff: Vec::new(),
            m: 0,
            nv: 0,
            ready: false,
            same_matrices: 0,
            mats: Vec::new(),
            a: Vec::new(),
            b: Vec::new(),
            c: Vec::new(),
            d: Vec::new(),
            k: Vec::new(),
            l: Vec::new(),
            lti: Vec::new(),
            p: Vec::new(),
            mm: Vec::new(),
            eye: Vec::new(),
            acl: Vec::new(),
            blt: Vec::new(),
            gm: Vec::new(),
            gnz: Vec::new(),
            psi: Vec::new(),
            psi2: Vec::new(),
            row_kind: Vec::new(),
            tmp_h: Vec::new(),
            tmp_ru: Vec::new(),
            tmp_ws: Vec::new(),
            tmp_moved: Vec::new(),
            tmp_dx: Vec::new(),
            kff: Vec::new(),
            pv: Vec::new(),
            du: Vec::new(),
            dl: Vec::new(),
            zero: Vec::new(),
            xs: Vec::new(),
            us: Vec::new(),
            xl: Vec::new(),
            ul: Vec::new(),
            prev_ws: Vec::new(),
            use_shift: true,
            tmp_ids: Vec::new(),
            tmp_lower: Vec::new(),
            timing: Timing::default(),
        }
    }

    /// Number of constraints (stage by stage).
    pub fn m(&self) -> usize {
        self.m
    }
    /// Counters of the latest solve.
    pub fn stats(&self) -> Stats {
        self.ldp.stats()
    }
    pub fn timing(&self) -> Timing {
        self.timing
    }
    /// Whether the next solve was started from the moved working set.
    pub fn shifted(&self) -> bool {
        self.use_shift
    }
    /// Forget everything (the next update sets up anew).
    pub fn clear(&mut self) {
        self.ready = false;
        self.prev_ws.clear();
        self.use_shift = true;
        self.ldp = Daqp::new(self.ldp.settings.clone());
    }

    /// Load the problem with initial state `x0`. Matrices are compared with
    /// those of the previous call; only if they changed is the Riccati
    /// factorisation (and `M`) redone. The working set of the previous solve
    /// is kept (moved per [`ShiftMode`]).
    pub fn update(&mut self, x0: &[f64], stages: &[Stage]) -> Result<(), Exit> {
        let t0 = std::time::Instant::now();
        let n_st = stages.len();
        let nx = x0.len();
        let nu = stages.first().map_or(0, |s| s.r.len());
        if n_st == 0 || nx == 0 || nu == 0 {
            self.ready = false;
            return Err(Exit::NonConvex);
        }
        let dims_same = self.ready
            && self.n_st == n_st
            && self.nx == nx
            && self.nu == nu
            && stages
                .iter()
                .zip(&self.ng)
                .all(|(s, &g)| s.lower.len() == g);
        if !dims_same {
            self.resize(n_st, nx, nu, stages);
        }
        // Matrices changed?
        let mut changed = !dims_same;
        let mut off = 0;
        for s in stages {
            for part in [s.a, s.b, s.q_mat, s.r_mat, s.s_mat, s.c, s.d] {
                let dst = &mut self.mats[off..off + part.len()];
                if changed || !same_bits(dst, part) {
                    changed = true;
                    dst.copy_from_slice(part);
                }
                off += part.len();
            }
        }
        if changed {
            if !self.mats.iter().all(|v| v.is_finite()) {
                self.ready = false;
                return Err(Exit::NonConvex);
            }
            self.same_matrices = 0;
            if let Err(e) = self.factor(stages) {
                self.ready = false;
                return Err(e);
            }
            self.build_m();
        } else {
            self.same_matrices += 1;
        }
        let t1 = std::time::Instant::now();
        if let Err(e) = self.vectors(x0, stages) {
            self.ready = false;
            return Err(e);
        }
        let t2 = std::time::Instant::now();
        let res = if !dims_same || !self.ldp.is_ready() {
            self.ldp.setup(
                self.nv, self.m, &self.eye, &self.zero, &self.mm, &self.du, &self.dl,
            )
        } else if changed {
            // When the working set will be moved anyway, do not rebuild the
            // old one for the new matrices first.
            let will_shift = !self.prev_ws.is_empty()
                && self.shift != ShiftMode::Off
                && (self.shift == ShiftMode::Always || self.use_shift);
            self.ldp.update_matrices(&self.eye, &self.mm).and_then(|_| {
                if will_shift {
                    self.ldp.deactivate();
                }
                self.ldp.update_vectors(&self.zero, &self.du, &self.dl)
            })
        } else {
            self.ldp.update_vectors(&self.zero, &self.du, &self.dl)
        };
        if let Err(e) = res {
            self.ready = false;
            self.prev_ws.clear();
            return Err(e);
        }
        if self.full_gram && self.same_matrices >= 1 {
            self.ldp.precompute_gram();
        }
        let t25 = std::time::Instant::now();
        let warm = dims_same && !self.prev_ws.is_empty();
        if warm
            && self.shift != ShiftMode::Off
            && (self.shift == ShiftMode::Always || self.use_shift)
        {
            let mut ids = std::mem::take(&mut self.tmp_ids);
            let mut lower = std::mem::take(&mut self.tmp_lower);
            ids.clear();
            lower.clear();
            for &(id, lo) in &self.prev_ws {
                let (mv, kept) = self.shift_map(id);
                for r in [mv, kept].into_iter().flatten() {
                    ids.push(r);
                    lower.push(lo);
                }
            }
            self.ldp.rebuild_working_set(&ids, &lower);
            self.tmp_ids = ids;
            self.tmp_lower = lower;
        }
        self.ready = true;
        let t3 = std::time::Instant::now();
        self.timing = Timing {
            matrices_ns: if changed {
                (t1 - t0).as_nanos() as u64
            } else {
                0
            },
            vectors_ns: (t2 - t1).as_nanos() as u64,
            ldp_ns: (t25 - t2).as_nanos() as u64,
            shift_ns: (t3 - t25).as_nanos() as u64,
        };
        Ok(())
    }

    /// Solve the loaded problem. On success, [`DaqpOcp::controls`] and
    /// [`DaqpOcp::states`] hold the solution.
    pub fn solve(&mut self) -> Exit {
        if !self.ready {
            return Exit::Infeasible;
        }
        let exit = self.ldp.solve();
        if !exit.is_solved() {
            self.prev_ws.clear();
            self.ldp = Daqp::new(self.ldp.settings.clone());
            self.ready = false;
            return exit;
        }
        self.rollout();
        // Working set of the solution, and which warm start would have been
        // closer to it.
        let mut cur = std::mem::take(&mut self.tmp_ws);
        cur.clear();
        cur.extend(
            self.ldp
                .working_set()
                .iter()
                .map(|&id| (id, self.ldp.active_at_lower(id))),
        );
        cur.sort_unstable();
        if self.shift == ShiftMode::Auto && !self.prev_ws.is_empty() {
            let mut moved = std::mem::take(&mut self.tmp_moved);
            moved.clear();
            for &(id, lo) in &self.prev_ws {
                let (mv, kept) = self.shift_map(id);
                for r in [mv, kept].into_iter().flatten() {
                    moved.push((r, lo));
                }
            }
            moved.sort_unstable();
            let d_shift = sym_diff(&cur, &moved);
            let d_same = sym_diff(&cur, &self.prev_ws);
            if d_shift != d_same {
                self.use_shift = d_shift < d_same;
            }
            self.tmp_moved = moved;
        }
        self.tmp_ws = std::mem::replace(&mut self.prev_ws, cur);
        exit
    }

    /// Inputs `[u_0; …; u_{N−1}]` of the latest solution.
    pub fn controls(&self) -> &[f64] {
        &self.us
    }
    /// States `[x_0; …; x_N]` of the latest solution.
    pub fn states(&self) -> &[f64] {
        &self.xs
    }
    /// Multipliers per constraint (stage by stage, `m` of them): positive
    /// at the upper bound, negative at the lower bound.
    pub fn multipliers(&self, out: &mut [f64]) {
        self.ldp.multipliers(out);
    }

    // ─── Internals ───────────────────────────────────────────────────────

    fn resize(&mut self, n_st: usize, nx: usize, nu: usize, stages: &[Stage]) {
        self.n_st = n_st;
        self.nx = nx;
        self.nu = nu;
        self.ng = stages.iter().map(|s| s.lower.len()).collect();
        self.goff.clear();
        let mut acc = 0;
        for &g in &self.ng {
            self.goff.push(acc);
            acc += g;
        }
        self.goff.push(acc);
        self.m = acc;
        self.nv = n_st * nu;
        let nmat: usize = stages
            .iter()
            .map(|s| 2 * nx * nx + nx * nu + nu * nu + nu * nx + s.lower.len() * (nx + nu))
            .sum();
        self.mats.clear();
        self.mats.resize(nmat, 0.0);
        self.a.resize(n_st * nx * nx, 0.0);
        self.b.resize(n_st * nx * nu, 0.0);
        self.c.resize(acc * nx, 0.0);
        self.d.resize(acc * nu, 0.0);
        self.row_kind.clear();
        self.row_kind.resize(acc, RowKind::General);
        self.k.resize(n_st * nu * nx, 0.0);
        self.l.resize(n_st * nu * nu, 0.0);
        self.lti.resize(n_st * nu * nu, 0.0);
        self.p.resize((n_st + 1) * nx * nx, 0.0);
        self.mm.clear();
        self.mm.resize(acc * self.nv, 0.0);
        self.eye.clear();
        self.eye.resize(self.nv * self.nv, 0.0);
        for i in 0..self.nv {
            self.eye[i * self.nv + i] = 1.0;
        }
        self.kff.resize(n_st * nu, 0.0);
        self.pv.resize((n_st + 1) * nx, 0.0);
        self.du.resize(acc, 0.0);
        self.dl.resize(acc, 0.0);
        self.zero.clear();
        self.zero.resize(self.nv, 0.0);
        self.xs.resize((n_st + 1) * nx, 0.0);
        self.us.resize(n_st * nu, 0.0);
        self.xl.resize((n_st + 1) * nx, 0.0);
        self.ul.resize(n_st * nu, 0.0);
        self.prev_ws.clear();
        self.use_shift = true;
        self.ldp = Daqp::new(self.ldp.settings.clone());
    }

    /// Where constraint `id` goes when the horizon moves one stage: stage
    /// `k` → `k − 1` (stage 0 leaves), the last stage also kept in place.
    fn shift_map(&self, id: usize) -> (Option<usize>, Option<usize>) {
        let k = match self.goff.binary_search(&id) {
            Ok(k) => {
                // id is the first of stage k (skip empty stages)
                let mut k = k;
                while k + 1 < self.goff.len() && self.goff[k + 1] == id {
                    k += 1;
                }
                k
            }
            Err(k) => k - 1,
        };
        let j = id - self.goff[k];
        let moved = (k > 0 && j < self.ng[k - 1]).then(|| self.goff[k - 1] + j);
        let kept = (k + 1 == self.n_st).then_some(id);
        (moved, kept)
    }

    /// Riccati recursion over the matrices: K_k, L_k, L_k⁻ᵀ, P_k.
    #[inline(never)]
    fn factor(&mut self, stages: &[Stage]) -> Result<(), Exit> {
        let (n_st, nx, nu) = (self.n_st, self.nx, self.nu);
        // Row-major copies of A, B, C, D
        for (k, s) in stages.iter().enumerate() {
            let a = &mut self.a[k * nx * nx..(k + 1) * nx * nx];
            for i in 0..nx {
                for j in 0..nx {
                    a[i * nx + j] = cm(s.a, nx, i, j);
                }
            }
            let b = &mut self.b[k * nx * nu..(k + 1) * nx * nu];
            for i in 0..nx {
                for j in 0..nu {
                    b[i * nu + j] = cm(s.b, nx, i, j);
                }
            }
            let g = self.ng[k];
            let o = self.goff[k];
            for i in 0..g {
                for j in 0..nx {
                    self.c[(o + i) * nx + j] = cm(s.c, g, i, j);
                }
                for j in 0..nu {
                    self.d[(o + i) * nu + j] = cm(s.d, g, i, j);
                }
                let cr = &self.c[(o + i) * nx..(o + i + 1) * nx];
                let dr = &self.d[(o + i) * nu..(o + i + 1) * nu];
                self.row_kind[o + i] = RowKind::of(cr, dr);
            }
        }
        // Pᵀ-products stored transposed (column j contiguous) so that every
        // sum below is a dot product of contiguous slices: the input
        // matrices are column-major already.
        let mut pat = vec![0.0; nx * nx];
        let mut pbt = vec![0.0; nx * nu];
        let mut ruu = vec![0.0; nu * nu];
        let mut rux = vec![0.0; nu * nx];
        let mut y = vec![0.0; nu];
        let pn = n_st * nx * nx;
        self.p[pn..].fill(0.0);
        for k in (0..n_st).rev() {
            let s = &stages[k];
            let (sa, sb) = (&s.a[..nx * nx], &s.b[..nx * nu]);
            let (pk, pnext) = self.p.split_at_mut((k + 1) * nx * nx);
            let pnext = &pnext[..nx * nx];
            let pk = &mut pk[k * nx * nx..];
            // (P A)ᵀ, (P B)ᵀ
            for (i, pr) in pnext.chunks_exact(nx).enumerate() {
                for (j, ac) in sa.chunks_exact(nx).enumerate() {
                    pat[j * nx + i] = sdot_acc(0.0, pr, ac);
                }
                for (j, bc) in sb.chunks_exact(nx).enumerate() {
                    pbt[j * nx + i] = sdot_acc(0.0, pr, bc);
                }
            }
            // Ruu = R + Bᵀ P B (symmetrised), Rux = S + Bᵀ P A
            for (i, bc) in sb.chunks_exact(nx).enumerate() {
                for j in 0..nu {
                    let r0 = 0.5 * (cm(s.r_mat, nu, i, j) + cm(s.r_mat, nu, j, i));
                    ruu[i * nu + j] = sdot_acc(r0, bc, &pbt[j * nx..(j + 1) * nx]);
                }
                for j in 0..nx {
                    let s0 = cm(s.s_mat, nu, i, j);
                    rux[i * nx + j] = sdot_acc(s0, bc, &pat[j * nx..(j + 1) * nx]);
                }
            }
            // Cholesky Ruu = L Lᵀ
            let l = &mut self.l[k * nu * nu..(k + 1) * nu * nu];
            l.fill(0.0);
            let scale = (0..nu).map(|i| ruu[i * nu + i].abs()).fold(0.0, f64::max);
            for j in 0..nu {
                let mut dj = 0.5 * (ruu[j * nu + j] + ruu[j * nu + j]);
                for t in 0..j {
                    dj -= l[j * nu + t] * l[j * nu + t];
                }
                if dj.is_nan() || dj <= 1e-12 * scale.max(1e-300) {
                    return Err(Exit::NonConvex);
                }
                let dj = dj.sqrt();
                l[j * nu + j] = dj;
                for i in j + 1..nu {
                    let mut acc = 0.5 * (ruu[i * nu + j] + ruu[j * nu + i]);
                    for t in 0..j {
                        acc -= l[i * nu + t] * l[j * nu + t];
                    }
                    l[i * nu + j] = acc / dj;
                }
            }
            // L⁻¹ (lower), stored transposed: lti = L⁻ᵀ (upper)
            let lti = &mut self.lti[k * nu * nu..(k + 1) * nu * nu];
            lti.fill(0.0);
            for j in 0..nu {
                // column j of L⁻¹: solve L y = e_j
                for i in j..nu {
                    let mut acc = if i == j { 1.0 } else { 0.0 };
                    for t in j..i {
                        acc -= l[i * nu + t] * lti[j * nu + t];
                    }
                    lti[j * nu + i] = acc / l[i * nu + i];
                }
            }
            // K = −Ruu⁻¹ Rux, column by column
            let kk = &mut self.k[k * nu * nx..(k + 1) * nu * nx];
            for j in 0..nx {
                for i in 0..nu {
                    y[i] = rux[i * nx + j];
                }
                chol_solve(l, nu, &mut y);
                for i in 0..nu {
                    kk[i * nx + j] = -y[i];
                }
            }
            // P_k = Q + Aᵀ P A + Ruxᵀ K
            for i in 0..nx {
                let ac = &sa[i * nx..(i + 1) * nx];
                for j in i..nx {
                    let q0 = 0.5 * (cm(s.q_mat, nx, i, j) + cm(s.q_mat, nx, j, i));
                    let mut acc = sdot_acc(q0, ac, &pat[j * nx..(j + 1) * nx]);
                    for t in 0..nu {
                        acc += rux[t * nx + i] * kk[t * nx + j];
                    }
                    pk[i * nx + j] = acc;
                }
            }
            for i in 0..nx {
                for j in 0..i {
                    pk[i * nx + j] = pk[j * nx + i];
                }
            }
        }
        Ok(())
    }

    /// M: the row of constraint i of stage k is (d L_k⁻ᵀ) at v_k and
    /// gᵀ Φ(k, j+1) B_j L_j⁻ᵀ at v_j, j < k, with g = cᵀ + Kᵀ d and Φ the
    /// closed-loop transition (products of A_s + B_s K_s). Formed stage by
    /// stage with all of `Φ(k, j+1) B_j L_j⁻ᵀ`, j < k, side by side, moved
    /// forward through the closed loop; each stage's rows take g times it
    /// (a row with a single nonzero in g, such as a bound on one state,
    /// takes a scaled row). Entries above the block diagonal stay zero from
    /// the resize.
    #[inline(never)]
    fn build_m(&mut self) {
        let (n_st, nx, nu, nv) = (self.n_st, self.nx, self.nu, self.nv);
        // Closed-loop A + B K (row-major) and (B L⁻ᵀ)ᵀ (nu × nx) per stage
        self.acl.resize(n_st * nx * nx, 0.0);
        self.blt.resize(n_st * nu * nx, 0.0);
        for k in 0..n_st {
            let a = &self.a[k * nx * nx..(k + 1) * nx * nx];
            let b = &self.b[k * nx * nu..(k + 1) * nx * nu];
            let kk = &self.k[k * nu * nx..(k + 1) * nu * nx];
            let lti = &self.lti[k * nu * nu..(k + 1) * nu * nu];
            let acl = &mut self.acl[k * nx * nx..(k + 1) * nx * nx];
            let blt = &mut self.blt[k * nu * nx..(k + 1) * nu * nx];
            for i in 0..nx {
                let bi = &b[i * nu..(i + 1) * nu];
                for j in 0..nx {
                    let mut acc = a[i * nx + j];
                    for t in 0..nu {
                        acc += bi[t] * kk[t * nx + j];
                    }
                    acl[i * nx + j] = acc;
                }
                for j in 0..nu {
                    let mut acc = 0.0;
                    for t in 0..=j {
                        acc += bi[t] * lti[t * nu + j];
                    }
                    blt[j * nx + i] = acc;
                }
            }
        }
        // g of every row (m × nx), its single nonzero if it has one, and
        // the block on the diagonal (d L_k⁻ᵀ)
        let m = self.m;
        self.gm.resize(m * nx, 0.0);
        self.gnz.resize(m, NONE);
        for k in 0..n_st {
            let kk = &self.k[k * nu * nx..(k + 1) * nu * nx];
            let lti = &self.lti[k * nu * nu..(k + 1) * nu * nu];
            for r in self.goff[k]..self.goff[k + 1] {
                let dr = &self.d[r * nu..(r + 1) * nu];
                let cr = &self.c[r * nx..(r + 1) * nx];
                let row = &mut self.mm[r * nv + k * nu..r * nv + (k + 1) * nu];
                for j in 0..nu {
                    let mut acc = 0.0;
                    for t in 0..=j {
                        acc += dr[t] * lti[t * nu + j];
                    }
                    row[j] = acc;
                }
                let g = &mut self.gm[r * nx..(r + 1) * nx];
                g.copy_from_slice(cr);
                for (t, &dt) in dr.iter().enumerate() {
                    if dt != 0.0 {
                        for (gj, &kv) in g.iter_mut().zip(&kk[t * nx..(t + 1) * nx]) {
                            *gj += dt * kv;
                        }
                    }
                }
                let mut nz = g.iter().enumerate().filter(|(_, v)| **v != 0.0);
                self.gnz[r] = match (nz.next(), nz.next()) {
                    (Some((j, _)), None) => j,
                    (None, _) => ZERO_G,
                    _ => NONE,
                };
            }
        }
        // Blocks below the diagonal, stage by stage: Ψ (nx × k·nu,
        // row-major with row stride nv) holds Φ(k, j+1) B_j L_j⁻ᵀ in column
        // block j < k; the rows of stage k take g Ψ, and Ψ moves on as
        // [(A_k + B_k K_k) Ψ, B_k L_k⁻ᵀ]. Long rows keep the inner loops
        // long even for a few states and inputs.
        let mut psi = std::mem::take(&mut self.psi);
        let mut psi2 = std::mem::take(&mut self.psi2);
        psi.resize(nx * nv, 0.0);
        psi2.resize(nx * nv, 0.0);
        for k in 1..n_st {
            let w = k * nu; // columns in use
            // Ψ ← [(A + B K)_{k−1} Ψ, B_{k−1} L_{k−1}⁻ᵀ]
            let acl = &self.acl[(k - 1) * nx * nx..k * nx * nx];
            let blt = &self.blt[(k - 1) * nu * nx..k * nu * nx];
            for i in 0..nx {
                let out = &mut psi2[i * nv..i * nv + w];
                let ar = &acl[i * nx..(i + 1) * nx];
                let wp = w - nu;
                if wp > 0 {
                    let (o, rest) = out.split_at_mut(wp);
                    o.copy_from_slice(&psi[..wp]);
                    for x in o.iter_mut() {
                        *x *= ar[0];
                    }
                    for t in 1..nx {
                        let at = ar[t];
                        for (x, &p) in o.iter_mut().zip(&psi[t * nv..t * nv + wp]) {
                            *x += at * p;
                        }
                    }
                    for (j, x) in rest.iter_mut().enumerate() {
                        *x = blt[j * nx + i];
                    }
                } else {
                    for (j, x) in out.iter_mut().enumerate() {
                        *x = blt[j * nx + i];
                    }
                }
            }
            std::mem::swap(&mut psi, &mut psi2);
            for r in self.goff[k]..self.goff[k + 1] {
                let out = &mut self.mm[r * nv..r * nv + w];
                match self.gnz[r] {
                    NONE => {
                        let g = &self.gm[r * nx..(r + 1) * nx];
                        for (x, &p) in out.iter_mut().zip(&psi[..w]) {
                            *x = g[0] * p;
                        }
                        for t in 1..nx {
                            let gt = g[t];
                            for (x, &p) in out.iter_mut().zip(&psi[t * nv..t * nv + w]) {
                                *x += gt * p;
                            }
                        }
                    }
                    ZERO_G => out.fill(0.0),
                    t => {
                        let gt = self.gm[r * nx + t];
                        for (x, &p) in out.iter_mut().zip(&psi[t * nv..t * nv + w]) {
                            *x = gt * p;
                        }
                    }
                }
            }
        }
        self.psi = psi;
        self.psi2 = psi2;
    }

    /// Riccati pass over the vectors (feed-forward k_k), the LQR rollout
    /// from x0 and the LDP bounds.
    #[inline(never)]
    fn vectors(&mut self, x0: &[f64], stages: &[Stage]) -> Result<(), Exit> {
        let (n_st, nx, nu) = (self.n_st, self.nx, self.nu);
        for s in stages {
            if s.bias.len() != nx || s.q.len() != nx || s.r.len() != nu {
                return Err(Exit::NonConvex);
            }
            if !(s.bias.iter().chain(s.q).chain(s.r).all(|v| v.is_finite())
                && s.lower.iter().chain(s.upper).all(|v| !v.is_nan()))
            {
                return Err(Exit::NonConvex);
            }
        }
        if !x0.iter().all(|v| v.is_finite()) {
            return Err(Exit::NonConvex);
        }
        let pn = n_st * nx;
        self.pv[pn..].fill(0.0);
        let mut h = std::mem::take(&mut self.tmp_h);
        let mut ru = std::mem::take(&mut self.tmp_ru);
        h.resize(nx, 0.0);
        ru.resize(nu, 0.0);
        for k in (0..n_st).rev() {
            let s = &stages[k];
            // Column-major A and B: column i is contiguous
            let (sa, sb) = (&s.a[..nx * nx], &s.b[..nx * nu]);
            let kk = &self.k[k * nu * nx..(k + 1) * nu * nx];
            let pnext = &self.p[(k + 1) * nx * nx..(k + 2) * nx * nx];
            let (pk, pvn) = self.pv.split_at_mut((k + 1) * nx);
            let pk = &mut pk[k * nx..];
            // h = P_{k+1} b + p_{k+1}
            for ((hi, pr), &pi) in h.iter_mut().zip(pnext.chunks_exact(nx)).zip(&pvn[..nx]) {
                *hi = sdot_acc(pi, pr, s.bias);
            }
            // ru = r + Bᵀ h; k = −Ruu⁻¹ ru
            for ((ri, bc), &r0) in ru.iter_mut().zip(sb.chunks_exact(nx)).zip(s.r) {
                *ri = sdot_acc(r0, bc, &h);
            }
            let kf = &mut self.kff[k * nu..(k + 1) * nu];
            kf.copy_from_slice(&ru);
            chol_solve(&self.l[k * nu * nu..(k + 1) * nu * nu], nu, kf);
            for v in kf.iter_mut() {
                *v = -*v;
            }
            // p_k = q + Aᵀ h + Kᵀ ru
            for (i, ac) in sa.chunks_exact(nx).enumerate() {
                let mut acc = sdot_acc(s.q[i], ac, &h);
                for t in 0..nu {
                    acc += kk[t * nx + i] * ru[t];
                }
                pk[i] = acc;
            }
        }
        self.tmp_h = h;
        self.tmp_ru = ru;
        // LQR rollout and the bounds
        self.xs[..nx].copy_from_slice(x0);
        for k in 0..n_st {
            let s = &stages[k];
            self.input(k, None);
            let (xk, xn) = self.xs.split_at_mut((k + 1) * nx);
            let xk = &xk[k * nx..];
            let u = &self.us[k * nu..(k + 1) * nu];
            let o = self.goff[k];
            for r in o..self.goff[k + 1] {
                let j = r - o;
                // c x + d u; a bound on one state or input (one nonzero
                // in c and d) reads it directly, the same number
                let g = match self.row_kind[r] {
                    RowKind::State(t, c) => c * xk[t],
                    RowKind::Input(t, d) => d * u[t],
                    RowKind::General => {
                        let g = sdot_acc(0.0, &self.c[r * nx..(r + 1) * nx], xk);
                        sdot_acc(g, &self.d[r * nu..(r + 1) * nu], u)
                    }
                };
                self.du[r] = if s.upper[j] >= BIG {
                    BIG
                } else {
                    s.upper[j] - g
                };
                self.dl[r] = if s.lower[j] <= -BIG {
                    -BIG
                } else {
                    s.lower[j] - g
                };
            }
            step(
                &self.a[k * nx * nx..],
                &self.b[k * nx * nu..],
                s.bias,
                xk,
                u,
                &mut xn[..nx],
            );
        }
        self.xl.copy_from_slice(&self.xs);
        self.ul.copy_from_slice(&self.us);
        Ok(())
    }

    /// u_k = K_k x_k + k_k (+ L_k⁻ᵀ v_k) into `us`.
    fn input(&mut self, k: usize, v: Option<&[f64]>) {
        let (nx, nu) = (self.nx, self.nu);
        let kk = &self.k[k * nu * nx..];
        let xk = &self.xs[k * nx..(k + 1) * nx];
        let lti = &self.lti[k * nu * nu..];
        for i in 0..nu {
            let mut acc = self.kff[k * nu + i];
            for t in 0..nx {
                acc += kk[i * nx + t] * xk[t];
            }
            if let Some(v) = v {
                for t in i..nu {
                    acc += lti[i * nu + t] * v[k * nu + t];
                }
            }
            self.us[k * nu + i] = acc;
        }
    }

    /// The trajectory of the LDP solution v.
    fn rollout(&mut self) {
        let (n_st, nx, nu) = (self.n_st, self.nx, self.nu);
        // LQR trajectory plus the deviation of v, which follows the
        // homogeneous dynamics from Δx_0 = 0.
        let v = self.ldp.x();
        self.xs.copy_from_slice(&self.xl);
        self.us.copy_from_slice(&self.ul);
        let mut buf = std::mem::take(&mut self.tmp_dx);
        buf.clear();
        buf.resize(2 * nx + nu, 0.0);
        let (dx, rest) = buf.split_at_mut(nx);
        let (dxn, du) = rest.split_at_mut(nx);
        let (mut dx, mut dxn) = (dx, dxn);
        for k in 0..n_st {
            let kk = &self.k[k * nu * nx..];
            let lti = &self.lti[k * nu * nu..];
            for i in 0..nu {
                let mut acc = 0.0;
                for t in 0..nx {
                    acc += kk[i * nx + t] * dx[t];
                }
                for t in i..nu {
                    acc += lti[i * nu + t] * v[k * nu + t];
                }
                du[i] = acc;
                self.us[k * nu + i] += acc;
            }
            let a = &self.a[k * nx * nx..];
            let b = &self.b[k * nx * nu..];
            for i in 0..nx {
                let mut acc = 0.0;
                for t in 0..nx {
                    acc += a[i * nx + t] * dx[t];
                }
                for t in 0..nu {
                    acc += b[i * nu + t] * du[t];
                }
                dxn[i] = acc;
                self.xs[(k + 1) * nx + i] += acc;
            }
            std::mem::swap(&mut dx, &mut dxn);
        }
        self.tmp_dx = buf;
    }
}

/// x_{k+1} = A x + B u + bias (row-major A, B).
fn step(a: &[f64], b: &[f64], bias: &[f64], x: &[f64], u: &[f64], out: &mut [f64]) {
    let (nx, nu) = (x.len(), u.len());
    for i in 0..nx {
        let mut acc = bias[i];
        for t in 0..nx {
            acc += a[i * nx + t] * x[t];
        }
        for t in 0..nu {
            acc += b[i * nu + t] * u[t];
        }
        out[i] = acc;
    }
}

/// y ← (L Lᵀ)⁻¹ y for the row-major lower `L` (n×n).
fn chol_solve(l: &[f64], n: usize, y: &mut [f64]) {
    for i in 0..n {
        let mut acc = y[i];
        for t in 0..i {
            acc -= l[i * n + t] * y[t];
        }
        y[i] = acc / l[i * n + i];
    }
    for i in (0..n).rev() {
        let mut acc = y[i];
        for t in i + 1..n {
            acc -= l[t * n + i] * y[t];
        }
        y[i] = acc / l[i * n + i];
    }
}

/// Size of the symmetric difference of two sorted lists.
fn sym_diff(a: &[(usize, bool)], b: &[(usize, bool)]) -> usize {
    let (mut i, mut j, mut n) = (0, 0, 0);
    while i < a.len() && j < b.len() {
        match a[i].cmp(&b[j]) {
            std::cmp::Ordering::Equal => {
                i += 1;
                j += 1;
            }
            std::cmp::Ordering::Less => {
                n += 1;
                i += 1;
            }
            std::cmp::Ordering::Greater => {
                n += 1;
                j += 1;
            }
        }
    }
    n + (a.len() - i) + (b.len() - j)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn m_matches_rollout() {
        let (nx, nu, n) = (2, 1, 5);
        let a = [1.0, 0.0, 0.1, 1.0];
        let b = [0.005, 0.1];
        let bias = [0.01, -0.02];
        let qm = [10.0, 0.0, 0.0, 0.1];
        let rm = [0.01];
        let sm = [0.0, 0.0];
        let q = [-10.0, 0.0];
        let r = [0.0];
        let c = [0.0, 0.0, 0.0, 1.0, 0.0, 0.5];
        let d = [1.0, 0.0, 2.0];
        let lo = [-1.0, -1.0, -1.0];
        let up = [1.0, 0.9, 1.0];
        let st = Stage {
            a: &a,
            b: &b,
            bias: &bias,
            q_mat: &qm,
            r_mat: &rm,
            s_mat: &sm,
            q: &q,
            r: &r,
            c: &c,
            d: &d,
            lower: &lo,
            upper: &up,
        };
        let stages = vec![st; n];
        let mut s = DaqpOcp::default();
        s.update(&[0.3, -0.1], &stages).unwrap();
        let x0 = s.xs.clone();
        let u0 = s.us.clone();
        let g = |xs: &[f64], us: &[f64]| -> Vec<f64> {
            let mut out = vec![];
            for k in 0..n {
                for i in 0..3 {
                    let mut v = 0.0;
                    for t in 0..nx {
                        v += c[t * 3 + i] * xs[k * nx + t];
                    }
                    v += d[i] * us[k];
                    out.push(v);
                }
            }
            out
        };
        let g0 = g(&x0, &u0);
        let v: Vec<f64> = (0..n * nu).map(|i| (i as f64 * 0.7).sin()).collect();
        // rollout with v
        let mut xs = x0.clone();
        let mut us = u0.clone();
        for k in 0..n {
            let mut u = s.kff[k];
            for t in 0..nx {
                u += s.k[k * nx + t] * xs[k * nx + t];
            }
            u += s.lti[k] * v[k];
            us[k] = u;
            for i in 0..nx {
                let mut acc = bias[i];
                for t in 0..nx {
                    acc += s.a[k * nx * nx + i * nx + t] * xs[k * nx + t];
                }
                acc += s.b[k * nx + i] * u;
                xs[(k + 1) * nx + i] = acc;
            }
        }
        let g1 = g(&xs, &us);
        let cost = |xs: &[f64], us: &[f64]| -> f64 {
            let mut j = 0.0;
            for k in 0..n {
                let x = &xs[k * nx..(k + 1) * nx];
                for i in 0..nx {
                    for t in 0..nx {
                        j += 0.5 * x[i] * qm[t * nx + i] * x[t];
                    }
                    j += q[i] * x[i];
                }
                j += 0.5 * rm[0] * us[k] * us[k] + r[0] * us[k];
            }
            j
        };
        let dj = cost(&xs, &us) - cost(&x0, &u0);
        let vv: f64 = v.iter().map(|x| 0.5 * x * x).sum();
        assert!((dj - vv).abs() < 1e-9, "{dj} vs {vv}");
        for r in 0..3 * n {
            let mv: f64 = (0..n * nu).map(|j| s.mm[r * n * nu + j] * v[j]).sum();
            assert!(
                (mv - (g1[r] - g0[r])).abs() < 1e-12,
                "row {r}: {mv} vs {}",
                g1[r] - g0[r]
            );
        }
    }
}

#[cfg(test)]
mod tests_structure {
    use super::*;

    /// Owned stage data (column-major).
    struct Owned {
        a: Vec<f64>,
        b: Vec<f64>,
        bias: Vec<f64>,
        qm: Vec<f64>,
        rm: Vec<f64>,
        sm: Vec<f64>,
        q: Vec<f64>,
        r: Vec<f64>,
        c: Vec<f64>,
        d: Vec<f64>,
        lo: Vec<f64>,
        up: Vec<f64>,
    }

    fn rnd(seed: &mut u64) -> f64 {
        *seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((*seed >> 11) as f64 / (1u64 << 53) as f64) - 0.5
    }

    /// Stages with different A, B per stage and rows of every kind: a
    /// bound on one state, on one input, general, and all zero.
    fn stages(n: usize, nx: usize, nu: usize, seed: &mut u64) -> Vec<Owned> {
        let ng = 5;
        (0..n)
            .map(|k| {
                let mut a = vec![0.0; nx * nx];
                for i in 0..nx {
                    for j in 0..nx {
                        a[j * nx + i] = if i == j { 1.0 } else { 0.0 } + 0.2 * rnd(seed);
                    }
                }
                let b: Vec<f64> = (0..nx * nu).map(|_| rnd(seed)).collect();
                let mut qm = vec![0.0; nx * nx];
                let mut rm = vec![0.0; nu * nu];
                for i in 0..nx {
                    qm[i * nx + i] = 1.0 + rnd(seed).abs();
                }
                for i in 0..nu {
                    rm[i * nu + i] = 0.1 + rnd(seed).abs();
                }
                let mut c = vec![0.0; ng * nx];
                let mut d = vec![0.0; ng * nu];
                // row 0: state bound (scaled), row 1: input bound, row 2:
                // general, row 3: zero, row 4: general without d
                c[(k % nx) * ng] = 2.0;
                d[((k + 1) % nu) * ng + 1] = -1.5;
                for j in 0..nx {
                    c[j * ng + 2] = rnd(seed);
                    c[j * ng + 4] = rnd(seed);
                }
                for j in 0..nu {
                    d[j * ng + 2] = rnd(seed);
                }
                Owned {
                    a,
                    b,
                    bias: (0..nx).map(|_| 0.1 * rnd(seed)).collect(),
                    qm,
                    rm,
                    sm: vec![0.0; nu * nx],
                    q: (0..nx).map(|_| rnd(seed)).collect(),
                    r: (0..nu).map(|_| rnd(seed)).collect(),
                    c,
                    d,
                    lo: vec![-1.0, -1.0, -1.0, -1.0, f64::NEG_INFINITY],
                    up: vec![1.0, 1.0, 1.0, 1.0, 0.3],
                }
            })
            .collect()
    }

    fn view(o: &Owned) -> Stage<'_> {
        Stage {
            a: &o.a,
            b: &o.b,
            bias: &o.bias,
            q_mat: &o.qm,
            r_mat: &o.rm,
            s_mat: &o.sm,
            q: &o.q,
            r: &o.r,
            c: &o.c,
            d: &o.d,
            lower: &o.lo,
            upper: &o.up,
        }
    }

    /// Constraint values c x + d u along a trajectory.
    fn g(st: &[Owned], nx: usize, nu: usize, xs: &[f64], us: &[f64]) -> Vec<f64> {
        let mut out = vec![];
        for (k, s) in st.iter().enumerate() {
            let ng = s.lo.len();
            for i in 0..ng {
                let mut v = 0.0;
                for t in 0..nx {
                    v += s.c[t * ng + i] * xs[k * nx + t];
                }
                for t in 0..nu {
                    v += s.d[t * ng + i] * us[k * nu + t];
                }
                out.push(v);
            }
        }
        out
    }

    #[test]
    fn m_and_bounds_match_rollout_time_varying() {
        let mut seed = 7;
        for (nx, nu, n) in [(3, 2, 6), (4, 1, 5), (2, 3, 4)] {
            let st = stages(n, nx, nu, &mut seed);
            let views: Vec<Stage> = st.iter().map(view).collect();
            let x0: Vec<f64> = (0..nx).map(|_| rnd(&mut seed)).collect();
            let mut s = DaqpOcp::default();
            s.update(&x0, &views).unwrap();
            let kinds: Vec<RowKind> = s.row_kind.clone();
            assert!(matches!(kinds[0], RowKind::State(_, _)));
            assert!(matches!(kinds[1], RowKind::Input(_, _)));
            assert_eq!(kinds[2], RowKind::General);
            let (xs0, us0) = (s.xs.clone(), s.us.clone());
            let g0 = g(&st, nx, nu, &xs0, &us0);
            // Bounds of the LDP
            let m = s.m();
            for r in 0..m {
                let (k, j) = (r / 5, r % 5);
                let up = st[k].up[j];
                let lo = st[k].lo[j];
                assert!((s.du[r] - (up - g0[r])).abs() < 1e-12, "du {r}");
                if lo.is_finite() {
                    assert!((s.dl[r] - (lo - g0[r])).abs() < 1e-12, "dl {r}");
                }
            }
            // Rollout with a deviation v
            let v: Vec<f64> = (0..n * nu).map(|i| (i as f64 * 0.7).sin()).collect();
            let mut xs = xs0.clone();
            let mut us = us0.clone();
            for k in 0..n {
                for i in 0..nu {
                    let mut u = s.kff[k * nu + i];
                    for t in 0..nx {
                        u += s.k[k * nu * nx + i * nx + t] * xs[k * nx + t];
                    }
                    for t in i..nu {
                        u += s.lti[k * nu * nu + i * nu + t] * v[k * nu + t];
                    }
                    us[k * nu + i] = u;
                }
                for i in 0..nx {
                    let mut acc = st[k].bias[i];
                    for t in 0..nx {
                        acc += st[k].a[t * nx + i] * xs[k * nx + t];
                    }
                    for t in 0..nu {
                        acc += st[k].b[t * nx + i] * us[k * nu + t];
                    }
                    xs[(k + 1) * nx + i] = acc;
                }
            }
            let g1 = g(&st, nx, nu, &xs, &us);
            let nv = n * nu;
            for r in 0..m {
                let mv: f64 = (0..nv).map(|j| s.mm[r * nv + j] * v[j]).sum();
                assert!(
                    (mv - (g1[r] - g0[r])).abs() < 1e-10,
                    "nx {nx} nu {nu} row {r}: {mv} vs {}",
                    g1[r] - g0[r]
                );
            }
            // A second update with other matrices reuses the buffers
            let st2 = stages(n, nx, nu, &mut seed);
            let views2: Vec<Stage> = st2.iter().map(view).collect();
            s.update(&x0, &views2).unwrap();
            let mut fresh = DaqpOcp::default();
            fresh.update(&x0, &views2).unwrap();
            assert_eq!(s.mm, fresh.mm);
            assert_eq!(s.du, fresh.du);
        }
    }

    /// Matrices that change every call (warm, moved working set) give the
    /// solutions of cold solves.
    #[test]
    fn time_varying_warm_matches_cold() {
        let mut seed = 11;
        let (nx, nu, n) = (3, 2, 8);
        let mut warm = DaqpOcp::default();
        let mut solved = 0;
        for shift in [ShiftMode::Auto, ShiftMode::Always, ShiftMode::Off] {
            warm.shift = shift;
            for tick in 0..12 {
                let st = stages(n, nx, nu, &mut seed);
                let views: Vec<Stage> = st.iter().map(view).collect();
                let x0: Vec<f64> = (0..nx).map(|_| 0.5 * rnd(&mut seed)).collect();
                let mut cold = DaqpOcp::default();
                cold.update(&x0, &views).unwrap();
                let ec = cold.solve();
                warm.update(&x0, &views).unwrap();
                let ew = warm.solve();
                assert_eq!(ec.is_solved(), ew.is_solved(), "tick {tick}");
                if ec.is_solved() {
                    solved += 1;
                    for (a, b) in warm.controls().iter().zip(cold.controls()) {
                        assert!((a - b).abs() < 1e-8, "tick {tick}: {a} vs {b}");
                    }
                }
            }
        }
        assert!(solved >= 30, "{solved}");
    }
}
