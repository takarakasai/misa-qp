#![allow(clippy::needless_range_loop)]

//! ElastiQP port: KKT conditions of the elastic problem
//! (`Hx + c + Aeᵀy + Aiᵀz = 0`, `Ae x = be`, `0 ≤ z ≤ w`, `z = 0` on slack
//! rows, `z = w` on violated rows), agreement with DAQP on feasible QPs,
//! warm starts, singular `H`, hard rows and dependent equalities.

use misa_qp::elastiqp::{ElastiQp, Settings, Status};
use misa_qp::{DenseProblem, DenseQp, Exit};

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
    fn problem(&self) -> DenseProblem<'_> {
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

/// Random QP; `rank < n` gives a singular `H`. `bi` offset `off` (negative:
/// likely infeasible inequalities).
fn random_qp(rng: &mut Lcg, n: usize, rank: usize, me: usize, mi: usize, off: f64) -> Qp {
    let g: Vec<f64> = (0..n * rank).map(|_| rng.next()).collect();
    let mut h = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..n {
            h[i * n + j] = (0..rank).map(|k| g[i * rank + k] * g[j * rank + k]).sum();
        }
        if rank == n {
            h[i * n + i] += 0.1;
        }
    }
    let c = (0..n).map(|_| rng.next()).collect();
    let ae = (0..me * n).map(|_| rng.next()).collect();
    let be = (0..me).map(|_| 0.3 * rng.next()).collect();
    let ai = (0..mi * n).map(|_| rng.next()).collect();
    let bi = (0..mi).map(|_| off + 0.5 * rng.next().abs()).collect();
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

/// Max violation of the elastic KKT conditions (relative to the data).
fn kkt_error(qp: &Qp, pen: &[f64], x: &[f64], y: &[f64], z: &[f64]) -> f64 {
    let n = qp.n;
    let (me, mi) = (qp.be.len(), qp.bi.len());
    let mut worst: f64 = 0.0;
    for k in 0..n {
        let mut r = qp.c[k];
        for j in 0..n {
            r += qp.h[k * n + j] * x[j];
        }
        for i in 0..me {
            r += qp.ae[i + k * me] * y[i];
        }
        for i in 0..mi {
            r += qp.ai[i + k * mi] * z[i];
        }
        worst = worst.max(r.abs());
    }
    for i in 0..me {
        let r: f64 = (0..n).map(|k| qp.ae[i + k * me] * x[k]).sum::<f64>() - qp.be[i];
        worst = worst.max(r.abs());
    }
    for i in 0..mi {
        let r: f64 = (0..n).map(|k| qp.ai[i + k * mi] * x[k]).sum::<f64>() - qp.bi[i];
        let w = pen[i];
        // Complementarity, in units of the penalty (for z) and of x (for r).
        let zs = z[i] / w.clamp(1.0, 1e3);
        worst = worst.max((-z[i]).max(0.0));
        if w.is_finite() {
            worst = worst.max((z[i] - w).max(0.0) / w);
            worst = worst.max(r.max(0.0).min((w - z[i]) / w));
        } else {
            worst = worst.max(r.max(0.0));
        }
        worst = worst.max((-r).max(0.0).min(zs));
    }
    worst
}

#[test]
fn feasible_qps_match_daqp() {
    let mut rng = Lcg(0xe1a5_71c0);
    for trial in 0..60 {
        let (n, me, mi) = (6 + trial % 5, trial % 3, 8 + trial % 13);
        let qp = random_qp(&mut rng, n, n, me, mi, 0.2);
        let pen = vec![1e6; mi];
        let mut el = ElastiQp::new(Settings::default());
        el.setup(&qp.problem(), &pen);
        let sol = el.solve().clone();
        assert_eq!(sol.status, Status::Solved, "trial {trial}");
        assert!(
            sol.t.iter().all(|&t| t < 1e-7),
            "trial {trial}: t {:?}",
            sol.t
        );
        let mut d = DenseQp::default();
        assert_eq!(d.solve(&qp.problem()), Exit::Optimal);
        for k in 0..n {
            assert!(
                (sol.x[k] - d.x()[k]).abs() < 1e-6,
                "trial {trial}: x {:?} vs {:?}",
                sol.x,
                d.x()
            );
        }
        let e = kkt_error(&qp, &pen, &sol.x, &sol.y, &sol.z);
        assert!(e < 1e-6, "trial {trial}: kkt {e}");
    }
}

#[test]
fn infeasible_inequalities_are_relaxed() {
    let mut rng = Lcg(0x1f3a_5101);
    let mut saturated = 0;
    for trial in 0..60 {
        let (n, me, mi) = (5 + trial % 4, trial % 2, 10 + trial % 7);
        let mut qp = random_qp(&mut rng, n, n, me, mi, -0.5);
        // Contradicting pairs: a x ≤ b and −a x ≤ −b − 0.3.
        for j in 0..3.min(mi / 2) {
            let (i0, i1) = (2 * j, 2 * j + 1);
            for k in 0..n {
                qp.ai[i1 + k * mi] = -qp.ai[i0 + k * mi];
            }
            qp.bi[i1] = -qp.bi[i0] - 0.3;
        }
        let pen: Vec<f64> = (0..mi).map(|_| 0.5 + 2.0 * rng.next().abs()).collect();
        let mut el = ElastiQp::new(Settings::default());
        el.setup(&qp.problem(), &pen);
        let sol = el.solve().clone();
        assert_eq!(sol.status, Status::Solved, "trial {trial}");
        saturated += sol.n_saturated;
        let e = kkt_error(&qp, &pen, &sol.x, &sol.y, &sol.z);
        assert!(e < 1e-6, "trial {trial}: kkt {e}");
    }
    assert!(saturated > 60, "saturated rows: {saturated}");
}

#[test]
fn warm_starts_follow_a_sequence() {
    let mut rng = Lcg(0x5eed_0001);
    let (n, me, mi) = (10, 3, 24);
    let mut qp = random_qp(&mut rng, n, n, me, mi, 0.0);
    let pen = vec![50.0; mi];
    let mut warm = ElastiQp::new(Settings::default());
    let mut total_warm = 0;
    let mut total_cold = 0;
    for step in 0..40 {
        // Drift the vectors every step, a few rows every 5th step, H every
        // 10th.
        for v in qp.c.iter_mut().chain(qp.bi.iter_mut()) {
            *v += 0.02 * rng.next();
        }
        if step % 5 == 4 {
            for k in 0..n {
                qp.ai[3 + k * mi] += 0.05 * rng.next();
            }
        }
        if step % 10 == 9 {
            for i in 0..n {
                qp.h[i * n + i] *= 1.1;
            }
        }
        let ws = warm.solve_problem(&qp.problem(), &pen).clone();
        let mut cold = ElastiQp::new(Settings::default());
        cold.setup(&qp.problem(), &pen);
        let cs = cold.solve().clone();
        assert_eq!(ws.status, Status::Solved);
        assert_eq!(cs.status, Status::Solved);
        total_warm += ws.iters;
        total_cold += cs.iters;
        for k in 0..n {
            assert!((ws.x[k] - cs.x[k]).abs() < 1e-6, "step {step}");
        }
        assert!(kkt_error(&qp, &pen, &ws.x, &ws.y, &ws.z) < 1e-6);
    }
    assert!(total_warm < total_cold, "{total_warm} vs {total_cold}");
}

#[test]
fn singular_hessian_uses_prox() {
    let mut rng = Lcg(0x0bad_cafe);
    let mut prox = 0;
    for trial in 0..30 {
        let n = 8;
        let qp = random_qp(&mut rng, n, 4, 2, 20, 0.1);
        let pen = vec![10.0; 20];
        let mut el = ElastiQp::new(Settings::default());
        el.setup(&qp.problem(), &pen);
        let sol = el.solve().clone();
        assert_eq!(sol.status, Status::Solved, "trial {trial}");
        prox += el.proximal() as usize;
        let e = kkt_error(&qp, &pen, &sol.x, &sol.y, &sol.z);
        assert!(e < 1e-5, "trial {trial}: kkt {e}");
    }
    assert!(prox > 0);
}

#[test]
fn hard_rows_and_dependent_equalities() {
    let mut rng = Lcg(0xdead_0042);
    let n = 6;
    let mut qp = random_qp(&mut rng, n, n, 2, 8, 0.1);
    // Third equality = sum of the first two (consistent).
    let me = 3;
    let mut ae = vec![0.0; me * n];
    for k in 0..n {
        ae[k * me] = qp.ae[k * 2];
        ae[1 + k * me] = qp.ae[1 + k * 2];
        ae[2 + k * me] = qp.ae[k * 2] + qp.ae[1 + k * 2];
    }
    qp.ae = ae;
    qp.be = vec![qp.be[0], qp.be[1], qp.be[0] + qp.be[1]];
    let mut pen = vec![5.0; 8];
    pen[0] = f64::INFINITY;
    pen[1] = f64::INFINITY;
    let mut el = ElastiQp::new(Settings::default());
    el.setup(&qp.problem(), &pen);
    let sol = el.solve().clone();
    assert_eq!(sol.status, Status::Solved);
    assert!(kkt_error(&qp, &pen, &sol.x, &sol.y, &sol.z) < 1e-6);
    assert_eq!(sol.t[0], 0.0);
    // Inconsistent: third right-hand side off by 1.
    qp.be[2] += 1.0;
    let st = el.solve_problem(&qp.problem(), &pen).status;
    assert_eq!(st, Status::Infeasible);
    assert!(el.eq_infeasibility() > 0.1);
}

/// Boxes given as negated row pairs (`a x ≤ u`, `−a x ≤ −l`) share their
/// rows of `M`; the result must not depend on it: a warm sequence where a
/// pair breaks (one row changes alone) and later forms again matches a
/// fresh solve with the rows shuffled apart, and the elastic KKT holds.
#[test]
fn negated_row_pairs_match_unpaired_solves() {
    let mut rng = Lcg(0xb0c5);
    for trial in 0..20 {
        let (n, me, nb) = (3 + trial % 6, trial % 2, 2 + trial % 5);
        let base = random_qp(&mut rng, n, n, me, nb, 0.0);
        let mi = 2 * nb + 1;
        let pen: Vec<f64> = (0..mi)
            .map(|i| if i % 4 == 3 { f64::INFINITY } else { 1e2 })
            .collect();
        let mut warm = ElastiQp::new(Settings::default());
        for tick in 0..12 {
            let s = 1.0 + 0.1 * tick as f64;
            let mut qp = Qp {
                n,
                h: base.h.clone(),
                c: base.c.iter().map(|c| c * s).collect(),
                ae: base.ae.clone(),
                be: base.be.clone(),
                ai: vec![0.0; mi * n],
                bi: vec![0.0; mi],
            };
            for k in 0..nb {
                for col in 0..n {
                    let v = base.ai[k + col * nb];
                    qp.ai[2 * k + col * mi] = v;
                    qp.ai[2 * k + 1 + col * mi] = -v;
                }
                // Infeasible boxes on some ticks (l > u): elastic rows.
                let width = if tick % 5 == 4 { -0.2 } else { 0.4 };
                qp.bi[2 * k] = 0.1 * rng.next() + width;
                qp.bi[2 * k + 1] = -(0.1 * rng.next() - width);
            }
            // Ticks 4..8: the first pair is broken (its lower row tilted).
            if (4..8).contains(&tick) {
                qp.ai[1] += 0.05;
            }
            // One general row.
            for col in 0..n {
                qp.ai[2 * nb + col * mi] = 0.5 * base.ai[col * nb];
            }
            qp.bi[2 * nb] = 1.0;
            let a = warm.solve_problem(&qp.problem(), &pen).clone();
            // Reference: rows reversed (the other row of each pair leads),
            // fresh setup.
            let perm: Vec<usize> = (0..mi).rev().collect();
            let mut rq = Qp {
                n,
                h: qp.h.clone(),
                c: qp.c.clone(),
                ae: qp.ae.clone(),
                be: qp.be.clone(),
                ai: vec![0.0; mi * n],
                bi: vec![0.0; mi],
            };
            for (r, &i) in perm.iter().enumerate() {
                rq.bi[r] = qp.bi[i];
                for col in 0..n {
                    rq.ai[r + col * mi] = qp.ai[i + col * mi];
                }
            }
            let rpen: Vec<f64> = perm.iter().map(|&i| pen[i]).collect();
            let mut fresh = ElastiQp::new(Settings::default());
            let b = fresh.solve_problem(&rq.problem(), &rpen).clone();
            assert_eq!(a.status, b.status, "trial {trial} tick {tick}");
            for k in 0..n {
                assert!(
                    (a.x[k] - b.x[k]).abs() < 1e-7 * (1.0 + a.x[k].abs()),
                    "trial {trial} tick {tick}: x {:?} vs {:?}",
                    a.x,
                    b.x
                );
            }
            let e = kkt_error(&qp, &pen, &a.x, &a.y, &a.z);
            assert!(e < 1e-6, "trial {trial} tick {tick}: kkt {e:e}");
            // Feasible ticks: DAQP with its own row pairing off.
            if a.t.iter().all(|&t| t < 1e-9) {
                let mut d = DenseQp::default();
                d.set_pair_rows(false);
                assert_eq!(d.solve(&qp.problem()), Exit::Optimal);
                for k in 0..n {
                    assert!(
                        (a.x[k] - d.x()[k]).abs() < 1e-6,
                        "trial {trial} tick {tick}: x {:?} vs DAQP {:?}",
                        a.x,
                        d.x()
                    );
                }
            }
        }
    }
}
