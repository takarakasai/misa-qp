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
#[derive(Clone, Debug, Default)]
pub struct DenseQp {
    solver: Daqp,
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
    me: usize,
    mi: usize,
    matrices_fixed: bool,
    stage_shift: Option<StageShift>,
    timing: Timing,
    warm: bool,
    failed: bool,
}

impl DenseQp {
    pub fn new(settings: Settings) -> Self {
        Self {
            solver: Daqp::new(settings),
            ..Default::default()
        }
    }

    /// Settings of the solver, applied from the next solve on.
    pub fn settings(&self) -> &Settings {
        &self.solver.settings
    }
    pub fn settings_mut(&mut self) -> &mut Settings {
        &mut self.solver.settings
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

    /// Forget the problem (the next solve starts cold). Settings, the fixed
    /// matrices promise and the stage layout are kept.
    pub fn clear(&mut self) {
        let settings = self.solver.settings.clone();
        *self = Self {
            solver: Daqp::new(settings),
            matrices_fixed: self.matrices_fixed,
            stage_shift: self.stage_shift,
            ..Default::default()
        };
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
        let m = me + mi;
        assert_eq!(p.h.len(), n * n, "h: must be n x n");
        assert_eq!(p.c.len(), n, "c: length must be n");
        assert_eq!(p.ae.len(), me * n, "ae/be: row counts must match");
        assert_eq!(p.ai.len(), mi * n, "ai/bi: row counts must match");
        if self.failed {
            self.clear();
        }
        let t0 = Instant::now();
        let fixed = self.matrices_fixed;
        let reused = self.solver.is_ready()
            && self.solver.n() == n
            && self.solver.m() == m
            && self.me == me
            && self.mi == mi;
        if !reused {
            self.me = me;
            self.mi = mi;
            self.a.clear();
            self.a.resize(m * n, 0.0);
            self.bu.resize(m, 0.0);
            self.bl.clear();
            self.bl.resize(m, MINUS_INF);
            self.lam.resize(m, 0.0);
            self.f.resize(n, 0.0);
        }
        // The matrices are compared in the caller's (column-major) layout;
        // only a changed one is copied into the row-major A = [Ae; Ai].
        // With the promise that they are fixed, they are not looked at again.
        let skip_compare = fixed && reused;
        let mut a_changed = !reused;
        if !skip_compare {
            for (src, cm, row0) in [(p.ae, &mut self.ae_cm, 0), (p.ai, &mut self.ai_cm, me)] {
                if reused && same_bits(cm, src) {
                    continue;
                }
                a_changed = true;
                cm.clear();
                cm.extend_from_slice(src);
                let rows = src.len() / n.max(1);
                for j in 0..n {
                    let col = &cm[j * rows..(j + 1) * rows];
                    for (i, v) in col.iter().enumerate() {
                        self.a[(row0 + i) * n + j] = *v;
                    }
                }
            }
        }
        self.bu[..me].copy_from_slice(p.be);
        self.bl[..me].copy_from_slice(p.be);
        self.bu[me..].copy_from_slice(p.bi);
        let h_changed = !skip_compare && (!reused || !same_bits(&self.h, p.h));
        if h_changed {
            self.h.clear();
            self.h.extend_from_slice(p.h);
        }
        self.f.copy_from_slice(p.c);
        let conversion_ns = t0.elapsed().as_nanos() as u64;
        let t1 = Instant::now();
        let st = &mut self.solver;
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
        let update_ns = t1.elapsed().as_nanos() as u64;
        let t2 = Instant::now();
        let exit = match res {
            Ok(()) => st.solve(),
            Err(e) => e,
        };
        let solve_ns = t2.elapsed().as_nanos() as u64;
        if exit.is_solved() {
            st.multipliers(&mut self.lam);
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
        self.solver.x()
    }
    /// Multipliers of the equality rows of the latest solved problem.
    pub fn lambda_eq(&self) -> &[f64] {
        &self.lam[..self.me]
    }
    /// Multipliers (≥ 0) of the inequality rows of the latest solved problem.
    pub fn lambda_iq(&self) -> &[f64] {
        &self.lam[self.me..self.me + self.mi]
    }
    pub fn stats(&self) -> Stats {
        self.solver.stats()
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
        &self.solver
    }
}
