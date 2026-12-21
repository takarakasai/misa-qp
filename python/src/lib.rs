//! Python bindings of misa-qp's DAQP port, for control loops written in
//! Python (one QP per tick, hot-started from the previous tick).

use std::time::Instant;

use misa_qp::daqp::{Daqp as RsDaqp, Exit, Settings, same_bits};
use numpy::{PyArray1, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

fn exit_name(e: Exit) -> &'static str {
    match e {
        Exit::Optimal => "optimal",
        Exit::OptimalInexact => "optimal_inexact",
        Exit::Infeasible => "infeasible",
        Exit::Cycle => "cycle",
        Exit::IterLimit => "iter_limit",
        Exit::NonConvex => "nonconvex",
        Exit::Unbounded => "unbounded",
        Exit::OverdeterminedInitial => "overdetermined_initial",
    }
}

/// Copy a 2-D array into `out` in row-major order (no copy of the input
/// when it is already C-contiguous).
fn copy_2d(a: &PyReadonlyArray2<f64>, out: &mut Vec<f64>) {
    out.clear();
    match a.as_slice() {
        Ok(s) => out.extend_from_slice(s),
        Err(_) => out.extend(a.as_array().iter().copied()),
    }
}

fn copy_1d(a: &PyReadonlyArray1<f64>, out: &mut Vec<f64>) {
    out.clear();
    match a.as_slice() {
        Ok(s) => out.extend_from_slice(s),
        Err(_) => out.extend(a.as_array().iter().copied()),
    }
}

/// DAQP solver for ``min 1/2 x'Hx + f'x  s.t.  bl <= A x <= bu``.
///
/// Rows with ``bl == bu`` are equalities. Keep one object per problem
/// sequence: each :meth:`solve` starts from the previous working set when
/// the dimensions and soft weights are unchanged (a hot start), and from
/// scratch otherwise or after a failed solve.
#[pyclass(unsendable, module = "misa_qp")]
struct Daqp {
    solver: RsDaqp,
    h: Vec<f64>,
    a: Vec<f64>,
    f: Vec<f64>,
    bu: Vec<f64>,
    bl: Vec<f64>,
    rho: Vec<f64>,
    w: Vec<f64>,
    h_new: Vec<f64>,
    a_new: Vec<f64>,
    rho_new: Vec<f64>,
    w_new: Vec<f64>,
    exit: Option<Exit>,
    hot: bool,
    failed: bool,
    solve_ns: u64,
    total_ns: u64,
}

#[pymethods]
impl Daqp {
    /// Create a solver. Keyword arguments override DAQP's default settings.
    #[new]
    #[pyo3(signature = (*, primal_tol=None, dual_tol=None, iter_limit=None, eps_prox=None, block_patience=None, gram_cache=None))]
    fn new(
        primal_tol: Option<f64>,
        dual_tol: Option<f64>,
        iter_limit: Option<usize>,
        eps_prox: Option<f64>,
        block_patience: Option<usize>,
        gram_cache: Option<bool>,
    ) -> Self {
        let mut s = Settings::default();
        if let Some(v) = primal_tol {
            s.primal_tol = v;
        }
        if let Some(v) = dual_tol {
            s.dual_tol = v;
        }
        if let Some(v) = iter_limit {
            s.iter_limit = v;
        }
        if let Some(v) = eps_prox {
            s.eps_prox = v;
        }
        if let Some(v) = block_patience {
            s.block_patience = v;
        }
        if let Some(v) = gram_cache {
            s.gram_cache = v;
        }
        Self {
            solver: RsDaqp::new(s),
            h: Vec::new(),
            a: Vec::new(),
            f: Vec::new(),
            bu: Vec::new(),
            bl: Vec::new(),
            rho: Vec::new(),
            w: Vec::new(),
            h_new: Vec::new(),
            a_new: Vec::new(),
            rho_new: Vec::new(),
            w_new: Vec::new(),
            exit: None,
            hot: false,
            failed: false,
            solve_ns: 0,
            total_ns: 0,
        }
    }

    /// Solve the next problem and return the exit status as a string
    /// (``"optimal"``, ``"optimal_inexact"``, ``"infeasible"``, ...).
    ///
    /// ``H`` is ``n x n``, ``A`` is ``m x n``; ``f``, ``bu``, ``bl`` are
    /// vectors. ``soft_rho`` / ``soft_w`` (length ``m``, 0 = hard row) make
    /// rows soft: row ``i`` may be violated by ``s >= 0`` at the cost
    /// ``soft_w[i]*s + s**2/(2*soft_rho[i])``.
    #[pyo3(signature = (h, f, a, bu, bl, soft_rho=None, soft_w=None))]
    #[allow(clippy::too_many_arguments)]
    fn solve(
        &mut self,
        h: PyReadonlyArray2<f64>,
        f: PyReadonlyArray1<f64>,
        a: PyReadonlyArray2<f64>,
        bu: PyReadonlyArray1<f64>,
        bl: PyReadonlyArray1<f64>,
        soft_rho: Option<PyReadonlyArray1<f64>>,
        soft_w: Option<PyReadonlyArray1<f64>>,
    ) -> PyResult<&'static str> {
        let t0 = Instant::now();
        let n = f.len()?;
        let m = bu.len()?;
        if h.as_array().shape() != [n, n] {
            return Err(PyValueError::new_err("H must be n x n with n = len(f)"));
        }
        if a.as_array().shape() != [m, n] {
            return Err(PyValueError::new_err("A must be m x n with m = len(bu)"));
        }
        if bl.len()? != m {
            return Err(PyValueError::new_err("bl must have length m"));
        }
        copy_2d(&h, &mut self.h_new);
        copy_2d(&a, &mut self.a_new);
        copy_1d(&f, &mut self.f);
        copy_1d(&bu, &mut self.bu);
        copy_1d(&bl, &mut self.bl);
        self.rho_new.clear();
        self.w_new.clear();
        if let Some(r) = &soft_rho {
            copy_1d(r, &mut self.rho_new);
            if self.rho_new.len() != m {
                return Err(PyValueError::new_err("soft_rho must have length m"));
            }
        }
        if let Some(w) = &soft_w {
            if soft_rho.is_none() {
                return Err(PyValueError::new_err("soft_w needs soft_rho"));
            }
            copy_1d(w, &mut self.w_new);
            if self.w_new.len() != m {
                return Err(PyValueError::new_err("soft_w must have length m"));
            }
        } else if !self.rho_new.is_empty() {
            self.w_new.resize(m, 0.0);
        }
        if self
            .rho_new
            .iter()
            .zip(&self.w_new)
            .any(|(&r, &w)| r < 0.0 || w < 0.0 || (w > 0.0 && r == 0.0))
        {
            return Err(PyValueError::new_err(
                "soft weights must be >= 0, and soft_w > 0 needs soft_rho > 0",
            ));
        }

        let hot = !self.failed
            && self.solver.is_ready()
            && self.solver.n() == n
            && self.solver.m() == m
            && same_bits(&self.rho, &self.rho_new)
            && same_bits(&self.w, &self.w_new);
        let prep = if hot {
            let r = if same_bits(&self.h, &self.h_new) && same_bits(&self.a, &self.a_new) {
                Ok(())
            } else {
                self.solver.update_matrices(&self.h_new, &self.a_new)
            };
            r.and_then(|_| self.solver.update_vectors(&self.f, &self.bu, &self.bl))
        } else {
            self.solver
                .setup(n, m, &self.h_new, &self.f, &self.a_new, &self.bu, &self.bl)
                .map(|_| {
                    if !self.rho_new.is_empty() {
                        self.solver.set_soft_weights(&self.rho_new, &self.w_new);
                    }
                })
        };
        std::mem::swap(&mut self.h, &mut self.h_new);
        std::mem::swap(&mut self.a, &mut self.a_new);
        std::mem::swap(&mut self.rho, &mut self.rho_new);
        std::mem::swap(&mut self.w, &mut self.w_new);
        self.hot = hot;
        let t1 = Instant::now();
        let exit = match prep {
            Ok(()) => self.solver.solve(),
            Err(e) => e,
        };
        let t2 = Instant::now();
        self.failed = !exit.is_solved();
        self.exit = Some(exit);
        self.solve_ns = (t2 - t1).as_nanos() as u64;
        self.total_ns = (t2 - t0).as_nanos() as u64;
        Ok(exit_name(exit))
    }

    /// Forget the working set: the next solve starts cold.
    fn reset(&mut self) {
        self.failed = true;
    }

    /// Solution of the latest solve (length ``n``).
    #[getter]
    fn x<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, self.solver.x())
    }

    /// Multipliers of the latest solve (length ``m``; > 0 at the upper
    /// bound, < 0 at the lower bound).
    #[getter]
    fn multipliers<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        let mut out = vec![0.0; self.solver.m()];
        if self.solver.is_ready() {
            self.solver.multipliers(&mut out);
        }
        PyArray1::from_vec(py, out)
    }

    /// Exit status of the latest solve, or ``None`` before the first one.
    #[getter]
    fn exit(&self) -> Option<&'static str> {
        self.exit.map(exit_name)
    }

    /// Whether the latest solve was hot-started from the previous one.
    #[getter]
    fn hot(&self) -> bool {
        self.hot
    }

    /// Active-set iterations of the latest solve.
    #[getter]
    fn iterations(&self) -> usize {
        self.solver.stats().iterations
    }

    /// Indices of the constraints in the final working set.
    #[getter]
    fn working_set(&self) -> Vec<usize> {
        self.solver.working_set().to_vec()
    }

    /// Largest violation of a soft constraint in the latest solution.
    #[getter]
    fn soft_slack(&self) -> f64 {
        self.solver.soft_slack()
    }

    /// Nanoseconds spent in the active-set iterations of the latest solve.
    #[getter]
    fn solve_ns(&self) -> u64 {
        self.solve_ns
    }

    /// Nanoseconds spent in the latest call to :meth:`solve`, including the
    /// copies of the arrays and the setup or update.
    #[getter]
    fn total_ns(&self) -> u64 {
        self.total_ns
    }
}

#[pymodule]
fn _misa_qp(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Daqp>()?;
    Ok(())
}
