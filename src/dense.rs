//! A dense QP given with separate equality and inequality constraints,
//!
//! ```text
//!   min  ½ xᵀ H x + cᵀ x     s.t.  Ae x = be,   Ai x ≤ bi,
//! ```
//!
//! matrices in column-major order (nalgebra's layout), solved by the DAQP
//! port [`crate::daqp`] and kept for hot starts across a sequence of
//! problems (a control loop): [`DenseQp`].
//!
//! Between calls the matrices are compared bit for bit with the previous
//! ones, and only changed ones are converted and passed to the solver
//! (which in turn reuses the unchanged rows of `M`). A caller that knows the
//! matrices are fixed can skip the comparison and have all of `M Mᵀ`
//! computed once ([`DenseQp::set_matrices_fixed`]). For receding-horizon
//! problems the working set can be moved one stage forward before each
//! solve ([`DenseQp::set_stage_shift`], [`StageShift`]).

use std::time::Instant;

use crate::daqp::{Daqp, Exit, Settings, Stats, all_finite, same_bits};

/// Lower bound used for one-sided inequality rows.
const MINUS_INF: f64 = -1e30;
const NONE: usize = usize::MAX;

/// Whether row `i` of the column-major `ai` (`mi` rows, `n` columns) is the
/// exact negation of row `j`.
fn rows_negated(ai: &[f64], mi: usize, n: usize, i: usize, j: usize) -> bool {
    (0..n).all(|c| ai[c * mi + i] == -ai[c * mi + j])
}

/// Pairs of inequality rows that are negations of each other (`a x ≤ u`,
/// `−a x ≤ l'`): `partner[i] = j` and `partner[j] = i`, `NONE` if unpaired.
/// Zero rows stay unpaired.
fn find_pairs(
    ai: &[f64],
    mi: usize,
    n: usize,
    partner: &mut Vec<usize>,
    keys: &mut Vec<(u64, bool, usize)>,
) {
    find_pairs_by(mi, n, |i, c| ai[c * mi + i], partner, keys);
}

/// [`find_pairs`] for rows given by `get(row, column)`.
pub(crate) fn find_pairs_by(
    mi: usize,
    n: usize,
    get: impl Fn(usize, usize) -> f64,
    partner: &mut Vec<usize>,
    keys: &mut Vec<(u64, bool, usize)>,
) {
    partner.clear();
    partner.resize(mi, NONE);
    // A cheap sign-normalised key from the first and last nonzero of each
    // row (a row and its negation share it): (key, leading entry positive,
    // row). Rows whose keys collide are told apart by a hash of the whole
    // row when there are more than a few of them, then compared exactly.
    let abs_bits = |v: f64| v.to_bits() & !(1u64 << 63);
    let mix = |h: u64, x: u64| (h ^ x).wrapping_mul(0x0100_0000_01b3);
    keys.clear();
    for i in 0..mi {
        let Some(c0) = (0..n).find(|&c| get(i, c) != 0.0) else {
            continue; // zero rows stay unpaired
        };
        let c1 = (c0..n).rev().find(|&c| get(i, c) != 0.0).unwrap_or(c0);
        let v0 = get(i, c0);
        let mut h = mix(0xcbf2_9ce4_8422_2325, c0 as u64);
        h = mix(h, abs_bits(v0));
        h = mix(h, c1 as u64);
        h = mix(h, abs_bits(get(i, c1)));
        keys.push((h, v0 > 0.0, i));
    }
    if keys.len() <= 32 {
        // Few rows: all pairs of keys (no sort), in the order of the runs
        // below (negative rows by index, each with the first free positive
        // row by index).
        for a in 0..keys.len() {
            let (h, pos, i) = keys[a];
            if pos {
                continue;
            }
            for &(hj, posj, j) in keys.iter() {
                if hj == h && posj && partner[j] == NONE && (0..n).all(|c| get(i, c) == -get(j, c))
                {
                    partner[i] = j;
                    partner[j] = i;
                    break;
                }
            }
        }
        return;
    }
    keys.sort_unstable();
    // Pairs a row with a negative leading entry with one with a positive
    // one, among rows of equal keys (negative ones first in the slice).
    let pair_run = |run: &[(u64, bool, usize)], partner: &mut Vec<usize>| {
        let split = run.iter().position(|k| k.1).unwrap_or(run.len());
        let (neg, pos) = run.split_at(split);
        for &(_, _, i) in neg {
            for &(_, _, j) in pos {
                if partner[j] == NONE && (0..n).all(|c| get(i, c) == -get(j, c)) {
                    partner[i] = j;
                    partner[j] = i;
                    break;
                }
            }
        }
    };
    let mut s = 0;
    while s < keys.len() {
        let mut e = s + 1;
        while e < keys.len() && keys[e].0 == keys[s].0 {
            e += 1;
        }
        if e - s <= 4 {
            pair_run(&keys[s..e], partner);
        } else {
            // Many equal keys: the whole sign-normalised row decides.
            for k in &mut keys[s..e] {
                let (i, pos) = (k.2, k.1);
                let mut h = 0xcbf2_9ce4_8422_2325u64;
                for c in 0..n {
                    let v = get(i, c);
                    let v = if v == 0.0 {
                        0.0
                    } else if pos {
                        v
                    } else {
                        -v
                    };
                    h = mix(h, v.to_bits());
                }
                k.0 = h;
            }
            keys[s..e].sort_unstable();
            let mut a = s;
            while a < e {
                let mut b = a + 1;
                while b < e && keys[b].0 == keys[a].0 {
                    b += 1;
                }
                pair_run(&keys[a..b], partner);
                a = b;
            }
        }
        s = e;
    }
}

/// Stage structure of the inequality rows of a receding-horizon QP (e.g. a
/// condensed MPC), for the shifted warm start ([`DenseQp::set_stage_shift`]).
///
/// Inequality row `first_row + b·stages·rows_per_stage + k·rows_per_stage + j`
/// (block `b < blocks`, stage `k < stages`, row `j < rows_per_stage`; rows
/// are counted in `Ai`) is the `j`-th constraint of stage `k` in block
/// `b`. Blocks are e.g. the axes of a decoupled problem. Rows outside the
/// staged range are left alone by the shift.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StageShift {
    pub first_row: usize,
    pub blocks: usize,
    pub stages: usize,
    pub rows_per_stage: usize,
}

impl StageShift {
    /// Number of inequality rows the layout covers.
    pub fn rows(&self) -> usize {
        self.blocks * self.stages * self.rows_per_stage
    }

    /// Where the active inequality row `row` goes when the horizon moves
    /// one step: stage `k` → `k − 1`; stage 0 leaves (`None` for the first
    /// value); the last stage is also kept in place (second value).
    pub fn map(&self, row: usize) -> (Option<usize>, Option<usize>) {
        if row < self.first_row || row >= self.first_row + self.rows() || self.stages == 0 {
            return (Some(row), None);
        }
        let r = row - self.first_row;
        let per_block = self.stages * self.rows_per_stage;
        let (b, k, j) = (
            r / per_block,
            (r % per_block) / self.rows_per_stage,
            r % self.rows_per_stage,
        );
        let moved =
            (k > 0).then(|| self.first_row + b * per_block + (k - 1) * self.rows_per_stage + j);
        let kept = (k + 1 == self.stages).then_some(row);
        (moved, kept)
    }
}

/// One problem of the sequence. All matrices are column-major; `h` is
/// `n × n` (symmetric), `ae` is `be.len() × n`, `ai` is `bi.len() × n`.
/// Empty slices stand for "no such constraints".
#[derive(Clone, Copy, Debug)]
pub struct DenseProblem<'a> {
    pub n: usize,
    pub h: &'a [f64],
    pub c: &'a [f64],
    pub ae: &'a [f64],
    pub be: &'a [f64],
    pub ai: &'a [f64],
    pub bi: &'a [f64],
}

/// Wall-clock split of the latest [`DenseQp::solve`].
#[derive(Clone, Copy, Debug, Default)]
pub struct Timing {
    /// Comparing and converting the problem data.
    pub conversion_ns: u64,
    /// Solver setup (cold) or update (hot), incl. the stage shift.
    pub update_ns: u64,
    /// The active-set iterations.
    pub solve_ns: u64,
}

/// DAQP-port solver and the data of its latest problem, for hot starts.
///
/// After a solve that did not end [`Exit::Optimal`], the next call starts
/// cold. Use one workspace per problem sequence; call [`DenseQp::clear`]
/// when the meaning of the rows changes while the dimensions stay.
///
/// A dropped workspace leaves its allocations to the next one created on
/// the same thread, so that a new workspace per solve (a cold solve) does
/// not pay for allocating its buffers.
#[derive(Clone, Debug)]
pub struct DenseQp {
    /// Always set, except while the workspace is dropped (boxed: a
    /// workspace is moved around in one piece by `new` and `drop`).
    solver: Option<Box<Daqp>>,
    h: Vec<f64>,
    a: Vec<f64>,
    ae_cm: Vec<f64>,
    ai_cm: Vec<f64>,
    f: Vec<f64>,
    bu: Vec<f64>,
    bl: Vec<f64>,
    lam: Vec<f64>,
    shift_ids: Vec<usize>,
    shift_lower: Vec<bool>,
    /// Solver inequality row `r` is `Ai` row `upper[r]` (its `bi` is the
    /// upper bound) and, when `lower[r] != NONE`, also the negation of `Ai`
    /// row `lower[r]` (whose `bi`, negated, is the lower bound).
    upper: Vec<usize>,
    lower: Vec<usize>,
    /// Multipliers in the caller's rows (`me + mi`).
    lam_out: Vec<f64>,
    partner: Vec<usize>,
    pair_keys: Vec<(u64, bool, usize)>,
    no_pairing: bool,
    /// Whether `upper` / `lower` were built with pairing on.
    paired_mode: bool,
    me: usize,
    mi: usize,
    matrices_fixed: bool,
    stage_shift: Option<StageShift>,
    timing: Timing,
    warm: bool,
    failed: bool,
}

thread_local! {
    /// The allocations of the latest dropped workspace of this thread.
    static SPARE: std::cell::Cell<Option<DenseQp>> = const { std::cell::Cell::new(None) };
}

/// Workspaces holding more than this (bytes of matrix data) are not kept.
const SPARE_MAX_BYTES: usize = 1 << 22;

impl Default for DenseQp {
    fn default() -> Self {
        Self::new(Settings::default())
    }
}

impl Drop for DenseQp {
    fn drop(&mut self) {
        let bytes = 8 * (self.a.capacity() + self.h.capacity() + self.ai_cm.capacity());
        if bytes == 0 || bytes > SPARE_MAX_BYTES {
            return;
        }
        // (No thread-local storage while the thread exits: nothing kept.)
        let _ = SPARE.try_with(|spare| {
            let cur = spare.take();
            if cur.is_some() {
                spare.set(cur);
                return;
            }
            let this = std::mem::replace(self, Self::empty(None));
            spare.set(Some(this));
        });
    }
}

impl DenseQp {
    pub fn new(settings: Settings) -> Self {
        let spare = SPARE.try_with(|spare| spare.take()).ok().flatten();
        match spare {
            Some(mut ws) => {
                ws.reset(settings);
                ws.no_pairing = false;
                ws.matrices_fixed = false;
                ws.stage_shift = None;
                ws
            }
            None => Self::empty(Some(Box::new(Daqp::new(settings)))),
        }
    }

    fn sv(&self) -> &Daqp {
        self.solver.as_ref().expect("solver")
    }

    fn sv_mut(&mut self) -> &mut Daqp {
        self.solver.as_mut().expect("solver")
    }

    fn empty(solver: Option<Box<Daqp>>) -> Self {
        Self {
            solver,
            h: Vec::new(),
            a: Vec::new(),
            ae_cm: Vec::new(),
            ai_cm: Vec::new(),
            f: Vec::new(),
            bu: Vec::new(),
            bl: Vec::new(),
            lam: Vec::new(),
            shift_ids: Vec::new(),
            shift_lower: Vec::new(),
            upper: Vec::new(),
            lower: Vec::new(),
            lam_out: Vec::new(),
            partner: Vec::new(),
            pair_keys: Vec::new(),
            no_pairing: false,
            paired_mode: false,
            me: 0,
            mi: 0,
            matrices_fixed: false,
            stage_shift: None,
            timing: Timing::default(),
            warm: false,
            failed: false,
        }
    }

    /// Settings of the solver, applied from the next solve on.
    pub fn settings(&self) -> &Settings {
        &self.sv().settings
    }
    pub fn settings_mut(&mut self) -> &mut Settings {
        &mut self.sv_mut().settings
    }

    /// Promise that `H` and the constraint matrices are the same on every
    /// call from now on (only the vectors change), until this is set to
    /// false again. The matrices are then not compared with the previous
    /// ones, which for a large constraint matrix costs as much as the
    /// solve, and all of `M Mᵀ` is computed once, on the first call (`m²`
    /// numbers, `m²·n` operations: that call is slower; only with
    /// [`Settings::gram_cache`]). Calling with changed matrices while this
    /// is set solves the old problem with the new vectors.
    pub fn set_matrices_fixed(&mut self, fixed: bool) {
        self.matrices_fixed = fixed;
    }
    pub fn matrices_fixed(&self) -> bool {
        self.matrices_fixed
    }

    /// Declare the stage structure of the inequality rows (`None` to stop).
    /// Before each hot-started solve the previous working set is then moved
    /// one stage forward (stage `k` → `k − 1`, the last stage kept), the
    /// classic MPC warm start, instead of starting from the previous set as
    /// it is. Call once per tick of a horizon that moved by one stage.
    pub fn set_stage_shift(&mut self, layout: Option<StageShift>) {
        self.stage_shift = layout;
    }
    pub fn stage_shift(&self) -> Option<StageShift> {
        self.stage_shift
    }

    /// Merge inequality rows that are exact negations of each other
    /// (`a x ≤ u` and `−a x ≤ −l`, e.g. a box written as two one-sided
    /// rows) into one two-sided row `l ≤ a x ≤ u` of the solver: fewer rows
    /// to factor, normalise and scan. On by default; not applied while a
    /// stage shift is set. Takes effect when the matrices next change.
    /// Pairs are searched on the first problem (and after a dimension
    /// change) and checked whenever `Ai` changes; when one no longer holds,
    /// all pairs are searched again and the solver restarts cold. Rows that
    /// become negations of each other later are not merged.
    pub fn set_pair_rows(&mut self, on: bool) {
        self.no_pairing = !on;
    }
    pub fn pair_rows(&self) -> bool {
        !self.no_pairing
    }

    /// Forget the problem (the next solve starts cold). Settings, the fixed
    /// matrices promise and the stage layout are kept.
    pub fn clear(&mut self) {
        let settings = self.sv().settings.clone();
        self.reset(settings);
    }

    /// Back to the state of a new workspace with `settings`, keeping the
    /// promises and the stage layout and the allocations.
    fn reset(&mut self, settings: Settings) {
        self.sv_mut().recycle(settings);
        for v in [
            &mut self.h,
            &mut self.a,
            &mut self.ae_cm,
            &mut self.ai_cm,
            &mut self.f,
            &mut self.bu,
            &mut self.bl,
            &mut self.lam,
            &mut self.lam_out,
        ] {
            v.clear();
        }
        for v in [
            &mut self.shift_ids,
            &mut self.upper,
            &mut self.lower,
            &mut self.partner,
        ] {
            v.clear();
        }
        self.shift_lower.clear();
        self.pair_keys.clear();
        self.paired_mode = false;
        self.me = 0;
        self.mi = 0;
        self.timing = Timing::default();
        self.warm = false;
        self.failed = false;
    }

    /// Solve the next problem of the sequence, hot-started from the
    /// previous one when the dimensions match.
    ///
    /// # Panics
    /// If the slice lengths do not match `n` and each other.
    pub fn solve(&mut self, p: &DenseProblem) -> Exit {
        let n = p.n;
        let me = p.be.len();
        let mi = p.bi.len();
        assert_eq!(p.h.len(), n * n, "h: must be n x n");
        assert_eq!(p.c.len(), n, "c: length must be n");
        assert_eq!(p.ae.len(), me * n, "ae/be: row counts must match");
        assert_eq!(p.ai.len(), mi * n, "ai/bi: row counts must match");
        if self.failed {
            self.clear();
        }
        let t0 = Instant::now();
        let fixed = self.matrices_fixed;
        let dims_same = self.sv().is_ready()
            && self.sv().n() == n
            && self.me == me
            && self.mi == mi
            && self.upper.len() + me == self.sv().m();
        // The matrices are compared in the caller's (column-major) layout;
        // only a changed one is copied into the row-major A = [Ae; Ai].
        // With the promise that they are fixed, they are not looked at again.
        let skip_compare = fixed && dims_same;
        let ae_changed = !dims_same || (!skip_compare && !same_bits(&self.ae_cm, p.ae));
        let ai_changed = !dims_same || (!skip_compare && !same_bits(&self.ai_cm, p.ai));
        if ae_changed {
            self.ae_cm.clear();
            self.ae_cm.extend_from_slice(p.ae);
        }
        // Inequality rows that are negations of each other become one
        // two-sided row of the solver (fewer rows to factor and scan). The
        // pairing is checked when Ai changes and searched again only when a
        // pair broke; a new pairing restarts the solver cold.
        let pairing = !self.no_pairing && self.stage_shift.is_none();
        let mut structure_changed = !dims_same;
        if ai_changed {
            self.ai_cm.clear();
            self.ai_cm.extend_from_slice(p.ai);
            let still_valid = dims_same
                && pairing == self.paired_mode
                && self
                    .upper
                    .iter()
                    .zip(&self.lower)
                    .all(|(&u, &l)| l == NONE || rows_negated(p.ai, mi, n, u, l));
            if !still_valid {
                let mut partner = std::mem::take(&mut self.partner);
                if pairing {
                    find_pairs(p.ai, mi, n, &mut partner, &mut self.pair_keys);
                } else {
                    partner.clear();
                    partner.resize(mi, NONE);
                }
                // Rebuilt in place, compared with the old rows on the way
                let mut r = 0;
                let mut changed = false;
                for (k, &j) in partner.iter().enumerate() {
                    if j == NONE || k < j {
                        if r < self.upper.len() {
                            changed |= self.upper[r] != k || self.lower[r] != j;
                            self.upper[r] = k;
                            self.lower[r] = j;
                        } else {
                            changed = true;
                            self.upper.push(k);
                            self.lower.push(j);
                        }
                        r += 1;
                    }
                }
                changed |= r != self.upper.len();
                self.upper.truncate(r);
                self.lower.truncate(r);
                structure_changed |= changed;
                self.paired_mode = pairing;
                self.partner = partner;
            }
        }
        let m = me + self.upper.len();
        let reused = dims_same && !structure_changed;
        if !reused {
            self.me = me;
            self.mi = mi;
            self.a.clear();
            self.a.resize(m * n, 0.0);
            self.bu.resize(m, 0.0);
            self.bl.resize(m, 0.0);
            self.lam.resize(m, 0.0);
            self.lam_out.resize(me + mi, 0.0);
            self.f.resize(n, 0.0);
        }
        let a_changed = !reused || ae_changed || ai_changed;
        if !reused || ae_changed {
            for j in 0..n {
                let col = &self.ae_cm[j * me..(j + 1) * me];
                for (i, v) in col.iter().enumerate() {
                    self.a[i * n + j] = *v;
                }
            }
        }
        if !reused || ai_changed {
            for (r, &src) in self.upper.iter().enumerate() {
                let row = &mut self.a[(me + r) * n..(me + r + 1) * n];
                for (j, x) in row.iter_mut().enumerate() {
                    *x = self.ai_cm[j * mi + src];
                }
            }
        }
        self.bu[..me].copy_from_slice(p.be);
        self.bl[..me].copy_from_slice(p.be);
        for (r, (&u, &l)) in self.upper.iter().zip(&self.lower).enumerate() {
            self.bu[me + r] = p.bi[u];
            self.bl[me + r] = if l == NONE { MINUS_INF } else { -p.bi[l] };
        }
        let h_changed = !skip_compare && (!reused || !same_bits(&self.h, p.h));
        if h_changed {
            self.h.clear();
            self.h.extend_from_slice(p.h);
        }
        self.f.copy_from_slice(p.c);
        let t1 = Instant::now();
        let conversion_ns = t1.duration_since(t0).as_nanos() as u64;
        let st: &mut Daqp = self.solver.as_mut().expect("solver");
        let res = if a_changed && !all_finite(&self.a) {
            Err(Exit::NonConvex)
        } else if !reused {
            st.setup(n, m, &self.h, &self.f, &self.a, &self.bu, &self.bl)
        } else if h_changed || a_changed {
            st.update_matrices(&self.h, &self.a)
                .and_then(|_| st.update_vectors(&self.f, &self.bu, &self.bl))
        } else {
            st.update_vectors(&self.f, &self.bu, &self.bl)
        };
        // Matrices promised to stay: all of M M' is worth computing once.
        if fixed && st.settings.gram_cache && res.is_ok() {
            st.precompute_gram();
        }
        // Shifted warm start: move the hot-start working set one stage forward.
        if let (Some(layout), Ok(()), true) = (self.stage_shift, &res, reused) {
            let ids = &mut self.shift_ids;
            let lower = &mut self.shift_lower;
            ids.clear();
            lower.clear();
            for &id in st.working_set() {
                if id < me {
                    continue; // equalities stay active anyway
                }
                let lo = st.active_at_lower(id);
                let (moved, kept) = layout.map(id - me);
                for r in [moved, kept].into_iter().flatten() {
                    if r < mi {
                        ids.push(me + r);
                        lower.push(lo);
                    }
                }
            }
            st.set_working_set(ids, lower);
        }
        let t2 = Instant::now();
        let update_ns = t2.duration_since(t1).as_nanos() as u64;
        let exit = match res {
            Ok(()) => st.solve(),
            Err(e) => e,
        };
        let solve_ns = t2.elapsed().as_nanos() as u64;
        if exit.is_solved() {
            st.multipliers(&mut self.lam);
            // Back to the caller's rows: a two-sided row's negative
            // multiplier belongs to its negated (lower) row.
            self.lam_out[..me].copy_from_slice(&self.lam[..me]);
            self.lam_out[me..].fill(0.0);
            for (r, (&u, &l)) in self.upper.iter().zip(&self.lower).enumerate() {
                let v = self.lam[me + r];
                if v < 0.0 && l != NONE {
                    self.lam_out[me + l] = -v;
                } else {
                    self.lam_out[me + u] = v;
                }
            }
        }
        self.timing = Timing {
            conversion_ns,
            update_ns,
            solve_ns,
        };
        self.warm = reused;
        self.failed = exit != Exit::Optimal;
        exit
    }

    /// Primal solution of the latest solve (valid if it was solved).
    pub fn x(&self) -> &[f64] {
        self.sv().x()
    }
    /// Multipliers of the equality rows of the latest solved problem.
    pub fn lambda_eq(&self) -> &[f64] {
        &self.lam_out[..self.me]
    }
    /// Multipliers (≥ 0) of the inequality rows of the latest solved problem.
    pub fn lambda_iq(&self) -> &[f64] {
        &self.lam_out[self.me..self.me + self.mi]
    }
    pub fn stats(&self) -> Stats {
        self.sv().stats()
    }
    pub fn timing(&self) -> Timing {
        self.timing
    }
    /// Whether the latest solve was hot-started from the previous problem.
    pub fn warm_started(&self) -> bool {
        self.warm
    }
    /// The underlying solver (working set, settings, ...).
    pub fn solver(&self) -> &Daqp {
        self.sv()
    }
}
