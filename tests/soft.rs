//! Soft constraints (`Daqp::set_soft`): the same objective as the QP with
//! one explicit slack per soft row (`H` block `1/ρ`, `bl - s ≤ a x ≤ bu + s`,
//! `s ≥ 0`), for positive definite and singular `H`, cold and hot-started.

use misa_qp::{Daqp, Settings};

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

const BIG: f64 = 1e30;

#[test]
fn soft_constraints_match_explicit_slacks() {
    check(0x5eed_50f7, |_| 0.0, 20);
}

/// Linear (L1) weights: small (slacks often nonzero), mixed, and large
/// (exact penalty: the hard solution whenever it is feasible).
#[test]
fn l1_soft_constraints_match_explicit_slacks() {
    check(0x11_50f7, |r| 0.05 + 0.5 * r.next().abs(), 10);
    check(
        0x22_50f7,
        |r| {
            if r.next() > 0.0 {
                3.0 * r.next().abs()
            } else {
                0.0
            }
        },
        10,
    );
    check(0x33_50f7, |_| 1e3, 0);
}

fn check(seed: u64, weight: impl FnMut(&mut Lcg) -> f64, min_violated: usize) {
    check_dims(seed, (6, 2, 5), weight, min_violated);
}

/// More soft rows than variables (the working set exceeds n).
#[test]
fn many_soft_rows() {
    check_dims(0x44_50f7, (4, 1, 9), |_| 0.0, 20);
    check_dims(0x55_50f7, (4, 1, 9), |r| 0.2 * r.next().abs(), 20);
    check_dims(0x66_50f7, (3, 0, 12), |r| 0.5 + 0.5 * r.next(), 20);
}

fn check_dims(
    seed: u64,
    dims: (usize, usize, usize),
    mut weight: impl FnMut(&mut Lcg) -> f64,
    min_violated: usize,
) {
    let mut rng = Lcg(seed);
    let (n, mh, ms) = dims;
    let m = mh + ms;
    let mut violated = 0;
    for trial in 0..40 {
        let singular = trial % 2 == 1;
        let rank = if singular { n - 2 } else { n };
        // H = G Gᵀ (+ 0.1 I), row-major
        let g: Vec<f64> = (0..n * rank).map(|_| rng.next()).collect();
        let mut h = vec![0.0; n * n];
        for i in 0..n {
            for j in 0..n {
                h[i * n + j] = (0..rank).map(|k| g[i * rank + k] * g[j * rank + k]).sum();
            }
            if !singular {
                h[i * n + i] += 0.1;
            }
        }
        let rho: Vec<f64> = (0..ms).map(|_| 0.05 + rng.next().abs()).collect();
        let lw: Vec<f64> = (0..ms).map(|_| weight(&mut rng)).collect();
        let mut d_soft = Daqp::new(Settings::default());
        let mut d_expl = Daqp::new(Settings::default());
        for step in 0..3 {
            let f: Vec<f64> = (0..n).map(|_| 3.0 * rng.next()).collect();
            let a: Vec<f64> = (0..m * n).map(|_| rng.next()).collect();
            let bu: Vec<f64> = (0..m).map(|_| 0.2 + rng.next().abs()).collect();
            let bl: Vec<f64> = bu.iter().map(|b| -b).collect();
            if step == 0 {
                d_soft.setup(n, m, &h, &f, &a, &bu, &bl).unwrap();
                let mut r = vec![0.0; mh];
                r.extend(&rho);
                let mut w = vec![0.0; mh];
                w.extend(&lw);
                d_soft.set_soft_weights(&r, &w);
            } else {
                d_soft.update_matrices(&h, &a).unwrap();
                d_soft.update_vectors(&f, &bu, &bl).unwrap();
            }
            // Explicit slacks: x = [x; s]; rows: hard, a x - s ≤ bu, a x + s ≥ bl, s ≥ 0.
            let ne = n + ms;
            let me = mh + 3 * ms;
            let mut he = vec![0.0; ne * ne];
            for i in 0..n {
                he[i * ne..i * ne + n].copy_from_slice(&h[i * n..(i + 1) * n]);
            }
            for i in 0..ms {
                he[(n + i) * ne + n + i] = 1.0 / rho[i];
            }
            let mut fe = vec![0.0; ne];
            fe[..n].copy_from_slice(&f);
            fe[n..].copy_from_slice(&lw);
            let mut ae = vec![0.0; me * ne];
            let (mut bue, mut ble) = (vec![BIG; me], vec![-BIG; me]);
            for r in 0..mh {
                ae[r * ne..r * ne + n].copy_from_slice(&a[r * n..(r + 1) * n]);
                bue[r] = bu[r];
                ble[r] = bl[r];
            }
            for i in 0..ms {
                let row = &a[(mh + i) * n..(mh + i + 1) * n];
                let (ru, rl, rs) = (mh + i, mh + ms + i, mh + 2 * ms + i);
                ae[ru * ne..ru * ne + n].copy_from_slice(row);
                ae[ru * ne + n + i] = -1.0;
                bue[ru] = bu[mh + i];
                ae[rl * ne..rl * ne + n].copy_from_slice(row);
                ae[rl * ne + n + i] = 1.0;
                ble[rl] = bl[mh + i];
                ae[rs * ne + n + i] = 1.0;
                ble[rs] = 0.0;
            }
            if step == 0 {
                d_expl.setup(ne, me, &he, &fe, &ae, &bue, &ble).unwrap();
            } else {
                d_expl.update_matrices(&he, &ae).unwrap();
                d_expl.update_vectors(&fe, &bue, &ble).unwrap();
            }
            let (es, ee) = (d_soft.solve(), d_expl.solve());
            assert!(
                es.is_solved() && ee.is_solved(),
                "trial {trial} step {step}: {es:?} {ee:?}"
            );
            let obj = |x: &[f64]| {
                let mut o = 0.0;
                for i in 0..n {
                    o += f[i] * x[i];
                    for j in 0..n {
                        o += 0.5 * x[i] * h[i * n + j] * x[j];
                    }
                }
                for i in 0..ms {
                    let ax: f64 = (0..n).map(|k| a[(mh + i) * n + k] * x[k]).sum();
                    let v = (ax - bu[mh + i]).max(bl[mh + i] - ax).max(0.0);
                    o += lw[i] * v + 0.5 * v * v / rho[i];
                }
                o
            };
            let (os, oe) = (obj(d_soft.x()), obj(&d_expl.x()[..n]));
            assert!(
                (os - oe).abs() <= 1e-6 * (1.0 + oe.abs()),
                "trial {trial} step {step}: soft {os} explicit {oe}"
            );
            // Hard rows hold.
            for r in 0..mh {
                let ax: f64 = (0..n).map(|k| a[r * n + k] * d_soft.x()[k]).sum();
                assert!(
                    ax <= bu[r] + 1e-6 && ax >= bl[r] - 1e-6,
                    "trial {trial} step {step}: hard row {r}"
                );
            }
            if d_soft.soft_slack() > 1e-6 {
                violated += 1;
            }
            if !singular {
                for k in 0..n {
                    assert!(
                        (d_soft.x()[k] - d_expl.x()[k]).abs() < 1e-6,
                        "trial {trial} step {step} x[{k}]"
                    );
                }
            }
        }
    }
    assert!(
        violated >= min_violated,
        "the soft rows should be violated in many cases ({violated})"
    );
}

/// Equalities stay in the working set when soft weights are set right after
/// `setup` (the first solve used to start without them), and after
/// `deactivate`.
#[test]
fn equalities_hold_after_set_soft_and_deactivate() {
    // min ½|x|²  s.t.  x0 + x1 = 1 (hard),  x0 ≤ 0.2 (soft, exact L1)
    let h = [1.0, 0.0, 0.0, 1.0];
    let f = [0.0, 0.0];
    let a = [1.0, 1.0, 1.0, 0.0];
    let bu = [1.0, 0.2];
    let bl = [1.0, -BIG];
    let mut d = Daqp::new(Settings::default());
    d.setup(2, 2, &h, &f, &a, &bu, &bl).unwrap();
    d.set_soft_weights(&[0.0, 1e-3], &[0.0, 1e3]);
    assert!(d.solve().is_solved());
    let x = d.x().to_vec();
    assert!((x[0] + x[1] - 1.0).abs() < 1e-9, "equality lost: {x:?}");
    assert!((x[0] - 0.2).abs() < 1e-9, "{x:?}");
    d.deactivate();
    assert!(d.solve().is_solved());
    let x = d.x().to_vec();
    assert!(
        (x[0] + x[1] - 1.0).abs() < 1e-9,
        "equality lost after deactivate: {x:?}"
    );
}
