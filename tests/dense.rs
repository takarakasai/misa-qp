//! `DenseQp` and the slice API of the DAQP port, without any linear-algebra
//! crate: KKT conditions on random problems, hot starts, the fixed-matrices
//! promise, the stage shift and recovery after a failure.

use misa_qp::{Daqp, DenseProblem, DenseQp, Exit, Settings, StageShift};

struct Lcg(u64);
impl Lcg {
    fn next(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.0 >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
    }
}

/// Column-major dense QP data.
#[derive(Clone)]
struct Qp {
    n: usize,
    h: Vec<f64>,
    c: Vec<f64>,
    ae: Vec<f64>,
    be: Vec<f64>,
    ai: Vec<f64>,
    bi: Vec<f64>,
}

impl Qp {
    fn view(&self) -> DenseProblem<'_> {
        DenseProblem {
            n: self.n,
            h: &self.h,
            c: &self.c,
            ae: &self.ae,
            be: &self.be,
            ai: &self.ai,
            bi: &self.bi,
        }
    }
}

/// `y = A x` for a column-major `rows × n` matrix.
fn matvec(a: &[f64], rows: usize, x: &[f64]) -> Vec<f64> {
    let mut y = vec![0.0; rows];
    for (j, xj) in x.iter().enumerate() {
        for i in 0..rows {
            y[i] += a[j * rows + i] * xj;
        }
    }
    y
}

/// `y = Aᵀ l` for a column-major `rows × n` matrix.
fn matvec_t(a: &[f64], rows: usize, n: usize, l: &[f64]) -> Vec<f64> {
    (0..n)
        .map(|j| (0..rows).map(|i| a[j * rows + i] * l[i]).sum())
        .collect()
}

/// Strictly convex random QP, feasible by construction (x = 0 satisfies
/// the inequalities, the equalities pass through a random point).
fn random_qp(rng: &mut Lcg, n: usize, me: usize, mi: usize) -> Qp {
    let g: Vec<f64> = (0..n * n).map(|_| rng.next()).collect();
    let mut h = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..n {
            h[j * n + i] = (0..n).map(|k| g[k * n + i] * g[k * n + j]).sum::<f64>()
                + if i == j { 0.5 } else { 0.0 };
        }
    }
    let c = (0..n).map(|_| rng.next()).collect();
    let ae: Vec<f64> = (0..me * n).map(|_| rng.next()).collect();
    let xp: Vec<f64> = (0..n).map(|_| 0.1 * rng.next()).collect();
    let be = matvec(&ae, me, &xp);
    let ai = (0..mi * n).map(|_| rng.next()).collect();
    let bi = (0..mi).map(|_| 0.5 + rng.next().abs()).collect();
    Qp {
        n,
        h,
        c,
        ae,
        be,
        ai,
        bi,
    }
}

fn assert_kkt(p: &Qp, qp: &DenseQp, what: &str) {
    let (n, me, mi) = (p.n, p.be.len(), p.bi.len());
    let x = qp.x();
    let (le, li) = (qp.lambda_eq(), qp.lambda_iq());
    let tol = 1e-6;
    // Stationarity: H x + c + Aeᵀ λe + Aiᵀ λi = 0 (DAQP's sign convention)
    let hx = matvec(&p.h, n, x);
    let ge = matvec_t(&p.ae, me, n, le);
    let gi = matvec_t(&p.ai, mi, n, li);
    for j in 0..n {
        let r = hx[j] + p.c[j] + ge[j] + gi[j];
        assert!(r.abs() < tol, "{what}: stationarity {r}");
    }
    for (r, b) in matvec(&p.ae, me, x).iter().zip(&p.be) {
        assert!((r - b).abs() < tol, "{what}: equality");
    }
    for ((r, b), l) in matvec(&p.ai, mi, x).iter().zip(&p.bi).zip(li) {
        assert!(*r <= b + tol, "{what}: inequality");
        assert!(*l >= -tol, "{what}: dual sign");
        assert!((l * (r - b)).abs() < tol, "{what}: complementarity");
    }
}

#[test]
fn random_problems_satisfy_kkt_cold_and_warm() {
    let mut rng = Lcg(7);
    for &(n, me, mi) in &[
        (3, 0, 4),
        (8, 2, 12),
        (20, 5, 40),
        (12, 0, 0),
        (33, 6, 40),
        (40, 8, 44),
    ] {
        for patience in [0, 2] {
            let mut warm = DenseQp::new(Settings {
                block_patience: patience,
                ..Default::default()
            });
            for k in 0..5 {
                let p = random_qp(&mut rng, n, me, mi);
                let mut cold = DenseQp::default();
                cold.settings_mut().block_patience = patience;
                assert_eq!(cold.solve(&p.view()), Exit::Optimal);
                assert_kkt(&p, &cold, "cold");
                assert_eq!(warm.solve(&p.view()), Exit::Optimal);
                assert_kkt(&p, &warm, "warm");
                assert_eq!(warm.warm_started(), k > 0);
                for (a, b) in cold.x().iter().zip(warm.x()) {
                    assert!((a - b).abs() < 1e-7);
                }
            }
        }
    }
}

/// A new workspace takes the allocations of the last dropped one (of the
/// thread): it solves exactly as a workspace with new allocations, also
/// after problems of other sizes.
#[test]
fn reused_allocations_give_the_same_solutions() {
    let mut rng = Lcg(23);
    let big = random_qp(&mut rng, 30, 4, 50);
    {
        let mut ws = DenseQp::default();
        ws.set_matrices_fixed(true);
        assert_eq!(ws.solve(&big.view()), Exit::Optimal);
    } // dropped: its allocations are kept for the next workspace
    let mut reused = DenseQp::default(); // takes them
    let mut fresh = DenseQp::default(); // nothing left to take
    assert!(!reused.matrices_fixed());
    for &(n, me, mi) in &[(5, 1, 8), (30, 4, 50), (12, 0, 20), (20, 5, 40), (3, 0, 0)] {
        let p = random_qp(&mut rng, n, me, mi);
        assert_eq!(reused.solve(&p.view()), fresh.solve(&p.view()));
        assert_eq!(reused.x(), fresh.x());
        assert_eq!(reused.lambda_iq(), fresh.lambda_iq());
        reused.clear();
        fresh = DenseQp::default();
    }
}

/// Drifting vectors with fixed matrices: the promise only skips the
/// comparison, the solutions stay the same.
#[test]
fn fixed_matrices_give_the_same_solutions() {
    let mut rng = Lcg(11);
    let base = random_qp(&mut rng, 15, 3, 30);
    let mut plain = DenseQp::default();
    let mut fixed = DenseQp::default();
    fixed.set_matrices_fixed(true);
    for _ in 0..20 {
        let mut p = base.clone();
        p.c.iter_mut().for_each(|c| *c += 0.3 * rng.next());
        p.bi.iter_mut().for_each(|b| *b += 0.1 * rng.next().abs());
        assert_eq!(plain.solve(&p.view()), Exit::Optimal);
        assert_eq!(fixed.solve(&p.view()), Exit::Optimal);
        assert_kkt(&p, &fixed, "fixed");
        for (a, b) in plain.x().iter().zip(fixed.x()) {
            assert!((a - b).abs() < 1e-8);
        }
    }
    assert!(fixed.solver().gram_is_full());
}

/// Changing a matrix with the same dimensions is detected and solved hot.
#[test]
fn changed_matrices_are_detected() {
    let mut rng = Lcg(3);
    let mut qp = DenseQp::default();
    for _ in 0..6 {
        let p = random_qp(&mut rng, 10, 2, 15);
        assert_eq!(qp.solve(&p.view()), Exit::Optimal);
        assert_kkt(&p, &qp, "changed");
    }
}

/// Single-integrator MPC `p_{k+1} = p_k + u_k`, `|u_k| ≤ 1`, condensed;
/// the target is far away, so the input limits are active at the start of
/// the horizon. Rows: `u_k ≤ 1` then `−u_k ≤ 1`, stage-ordered within each
/// block (`blocks = 2`).
fn integrator_mpc(nh: usize, p0: f64, target: f64) -> Qp {
    let n = nh;
    let mut h = vec![0.0; n * n];
    let mut c = vec![0.0; n];
    // cost Σ_k (p_k − target)² + 0.1 u_k², p_k = p0 + Σ_{j<k} u_j
    for k in 1..=nh {
        for i in 0..k {
            for j in 0..k {
                h[j * n + i] += 2.0;
            }
            c[i] += 2.0 * (p0 - target);
        }
    }
    for i in 0..n {
        h[i * n + i] += 0.2;
    }
    let mi = 2 * nh;
    let mut ai = vec![0.0; mi * n];
    for k in 0..nh {
        ai[k * mi + k] = 1.0;
        ai[k * mi + nh + k] = -1.0;
    }
    Qp {
        n,
        h,
        c,
        ae: vec![],
        be: vec![],
        ai,
        bi: vec![1.0; mi],
    }
}

#[test]
fn stage_shift_keeps_solutions_and_saves_iterations() {
    let nh = 30;
    let mut plain = DenseQp::default();
    let mut shifted = DenseQp::default();
    shifted.set_stage_shift(Some(StageShift {
        first_row: 0,
        blocks: 2,
        stages: nh,
        rows_per_stage: 1,
    }));
    let (mut it_plain, mut it_shift) = (0, 0);
    let mut p0 = 0.0;
    for _ in 0..15 {
        let p = integrator_mpc(nh, p0, 25.0);
        assert_eq!(plain.solve(&p.view()), Exit::Optimal);
        assert_eq!(shifted.solve(&p.view()), Exit::Optimal);
        assert_kkt(&p, &shifted, "shifted");
        for (a, b) in plain.x().iter().zip(shifted.x()) {
            assert!((a - b).abs() < 1e-8);
        }
        it_plain += plain.stats().iterations;
        it_shift += shifted.stats().iterations;
        p0 += shifted.x()[0];
    }
    assert!(it_shift < it_plain, "{it_shift} vs {it_plain}");
}

#[test]
fn stage_shift_map() {
    let s = StageShift {
        first_row: 2,
        blocks: 2,
        stages: 3,
        rows_per_stage: 2,
    };
    assert_eq!(s.rows(), 12);
    assert_eq!(s.map(0), (Some(0), None)); // outside: unchanged
    assert_eq!(s.map(2), (None, None)); // stage 0 leaves
    assert_eq!(s.map(5), (Some(3), None)); // stage 1, row 1 -> stage 0
    assert_eq!(s.map(7), (Some(5), Some(7))); // last stage: moved and kept
    assert_eq!(s.map(8), (None, None)); // block 1, stage 0
    assert_eq!(s.map(14), (Some(14), None)); // past the range
}

#[test]
fn infeasible_problem_then_recovery() {
    // x ≤ −1 and −x ≤ −1 (x ≥ 1): infeasible
    let bad = Qp {
        n: 1,
        h: vec![1.0],
        c: vec![0.0],
        ae: vec![],
        be: vec![],
        ai: vec![1.0, -1.0],
        bi: vec![-1.0, -1.0],
    };
    let mut qp = DenseQp::default();
    assert_eq!(qp.solve(&bad.view()), Exit::Infeasible);
    let good = Qp {
        bi: vec![1.0, 1.0],
        c: vec![-5.0],
        ..bad
    };
    assert_eq!(qp.solve(&good.view()), Exit::Optimal);
    assert!(!qp.warm_started(), "a failed solve is not hot-started from");
    assert!((qp.x()[0] - 1.0).abs() < 1e-9);
    assert!((qp.lambda_iq()[0] - 4.0).abs() < 1e-9);
}

#[test]
fn nonfinite_matrix_is_rejected() {
    let p = Qp {
        n: 2,
        h: vec![1.0, 0.0, 0.0, 1.0],
        c: vec![0.0; 2],
        ae: vec![],
        be: vec![],
        ai: vec![1.0, f64::NAN],
        bi: vec![1.0],
    };
    assert_eq!(DenseQp::default().solve(&p.view()), Exit::NonConvex);
}

/// Two-sided rows through the row-major slice API of `Daqp`.
#[test]
fn two_sided_constraints_through_the_slice_api() {
    for patience in [0, 2] {
        let mut s = Daqp::new(Settings {
            block_patience: patience,
            ..Default::default()
        });
        let h = [2., 0., 0., 2.];
        let a = [1., 0., 0., 1.];
        s.setup(2, 2, &h, &[-6., 6.], &a, &[1., 1.], &[-1., -1.])
            .unwrap();
        assert_eq!(s.solve(), Exit::Optimal);
        assert!((s.x()[0] - 1.).abs() < 1e-9 && (s.x()[1] + 1.).abs() < 1e-9);
        let mut lam = [0.; 2];
        s.multipliers(&mut lam);
        assert!(lam[0] > 0. && lam[1] < 0.);
        s.update_vectors(&[-1., 0.5], &[1., 1.], &[-1., -1.])
            .unwrap();
        assert_eq!(s.solve(), Exit::Optimal);
        assert!((s.x()[0] - 0.5).abs() < 1e-9 && (s.x()[1] + 0.25).abs() < 1e-9);
        assert!(s.working_set().is_empty());
    }
}

/// A singular `H` (a free direction bounded by a constraint) is solved by
/// proximal iterations.
#[test]
fn singular_hessian() {
    // min ½x0² − x1  s.t.  x1 ≤ 2
    let p = Qp {
        n: 2,
        h: vec![1.0, 0.0, 0.0, 0.0],
        c: vec![0.0, -1.0],
        ae: vec![],
        be: vec![],
        ai: vec![0.0, 1.0],
        bi: vec![2.0],
    };
    let mut qp = DenseQp::default();
    assert_eq!(qp.solve(&p.view()), Exit::Optimal);
    assert!(qp.x()[0].abs() < 1e-6 && (qp.x()[1] - 2.0).abs() < 1e-6);
    assert!(qp.stats().prox_iterations > 0);
    // Without the bound the objective is unbounded below.
    let free = Qp {
        ai: vec![],
        bi: vec![],
        ..p
    };
    assert_eq!(DenseQp::default().solve(&free.view()), Exit::Unbounded);
}

/// Up to 16 variables the factors are formed by a dense path, above by the
/// sparse-extent path. The same problem padded with free decoupled
/// variables (n = 12 → 20) must give the same solution through both,
/// over a sequence of matrix updates, with bound-like single-nonzero rows,
/// general rows and a singular H (proximal iterations).
#[test]
fn small_and_padded_problems_agree() {
    let mut rng = Lcg(23);
    let (n, np, mg) = (12, 20, 10);
    let m = n + mg;
    for singular in [false, true] {
        let mut small = Daqp::new(Settings::default());
        let mut big = Daqp::new(Settings::default());
        for tick in 0..8 {
            let g: Vec<f64> = (0..n * n).map(|_| rng.next()).collect();
            let rank = if singular { n - 3 } else { n };
            let mut h = vec![0.0; n * n];
            for i in 0..n {
                for j in 0..n {
                    h[i * n + j] = (0..rank).map(|k| g[k * n + i] * g[k * n + j]).sum::<f64>()
                        + if i == j && !singular { 0.3 } else { 0.0 };
                }
            }
            let f: Vec<f64> = (0..n).map(|_| rng.next()).collect();
            // rows 0..n: bounds (scaled), then general rows
            let mut a = vec![0.0; m * n];
            for i in 0..n {
                a[i * n + i] = 1.0 + rng.next().abs();
            }
            for v in a[n * n..].iter_mut() {
                *v = rng.next();
            }
            let bu: Vec<f64> = (0..m).map(|_| 0.2 + rng.next().abs()).collect();
            let bl: Vec<f64> = bu.iter().map(|b| -b).collect();
            // Padded: extra variables with H = I, f = 0, no constraints
            let mut hp = vec![0.0; np * np];
            for i in 0..np {
                for j in 0..np {
                    hp[i * np + j] = if i < n && j < n {
                        h[i * n + j]
                    } else if i == j {
                        1.0
                    } else {
                        0.0
                    };
                }
            }
            let mut fp = f.clone();
            fp.resize(np, 0.0);
            let mut ap = vec![0.0; m * np];
            for r in 0..m {
                ap[r * np..r * np + n].copy_from_slice(&a[r * n..(r + 1) * n]);
            }
            if tick == 0 {
                small.setup(n, m, &h, &f, &a, &bu, &bl).unwrap();
                big.setup(np, m, &hp, &fp, &ap, &bu, &bl).unwrap();
            } else {
                small.update_matrices(&h, &a).unwrap();
                small.update_vectors(&f, &bu, &bl).unwrap();
                big.update_matrices(&hp, &ap).unwrap();
                big.update_vectors(&fp, &bu, &bl).unwrap();
            }
            assert!(small.solve().is_solved());
            assert!(big.solve().is_solved());
            assert_eq!(small.prox_eps() > 0.0, singular);
            for (x, y) in small.x().iter().zip(big.x()) {
                assert!((x - y).abs() < 1e-6, "tick {tick}: {x} vs {y}");
            }
            assert!(big.x()[n..].iter().all(|x| x.abs() < 1e-9));
        }
    }
}

/// Box-shaped inequalities written as two one-sided rows (`G x ≤ u`,
/// `−G x ≤ −l`) are merged into two-sided rows: same solutions and
/// multipliers (in the caller's rows) as without merging, hot starts kept
/// while the pairing holds, and a broken pair is handled.
#[test]
fn negated_row_pairs_are_merged() {
    let mut rng = Lcg(11);
    let (n, me, k) = (7, 2, 5);
    let mut paired = DenseQp::default();
    let mut plain = DenseQp::default();
    plain.set_pair_rows(false);
    assert!(paired.pair_rows() && !plain.pair_rows());
    for t in 0..12 {
        let mut p = random_qp(&mut rng, n, me, 0);
        // Ai = [G; R; -G] with tight boxes so both sides become active
        let mi = 3 * k;
        let g: Vec<f64> = (0..k * n).map(|_| rng.next()).collect();
        let r: Vec<f64> = (0..k * n).map(|_| rng.next()).collect();
        let mut ai = vec![0.0; mi * n];
        for j in 0..n {
            for i in 0..k {
                ai[j * mi + i] = g[j * k + i];
                ai[j * mi + k + i] = r[j * k + i];
                ai[j * mi + 2 * k + i] = -g[j * k + i];
            }
        }
        // Tick 8 breaks one pair (the row is no longer an exact negation).
        if t == 8 {
            ai[3 * mi + 2 * k + 1] += 0.25;
        }
        p.c.iter_mut().for_each(|c| *c *= 20.0);
        p.ai = ai;
        p.bi = (0..mi).map(|_| 0.05 + 0.1 * rng.next().abs()).collect();
        // A narrow two-sided row: l = 0.01 below u
        p.bi[2 * k] = -(p.bi[0] - 0.01);
        assert_eq!(paired.solve(&p.view()), Exit::Optimal, "tick {t}");
        assert_eq!(plain.solve(&p.view()), Exit::Optimal, "tick {t}");
        assert_kkt(&p, &paired, "paired");
        assert_kkt(&p, &plain, "plain");
        for (a, b) in paired.x().iter().zip(plain.x()) {
            assert!((a - b).abs() < 1e-7, "tick {t}: x");
        }
        for (a, b) in paired.lambda_iq().iter().zip(plain.lambda_iq()) {
            assert!((a - b).abs() < 1e-6, "tick {t}: multipliers {a} {b}");
        }
        // From tick 8 on the broken pair stays split (pairs are searched
        // again only when an existing pair breaks).
        assert_eq!(
            paired.solver().m(),
            me + if t >= 8 { 2 * k + 1 } else { 2 * k },
            "tick {t}"
        );
        // The pairing changes at tick 8 (cold start), else hot starts.
        assert_eq!(paired.warm_started(), t > 0 && t != 8, "tick {t}");
        // Some rows are active at their lower side
        if t == 0 {
            assert!(paired.lambda_iq()[2 * k..].iter().any(|&l| l > 1e-9));
        }
    }
}
