//! Benchmark of [`DaqpOcp`] on the uncondensed LIP-ZMP MPC of misa-wbc's
//! `solver_bench` (`ocp_N{n}`): nx = 4, nu = 2, 4 two-sided constraints per
//! stage (ZMP box on u, velocity box on x).
//!
//! ```text
//! cargo run --release --example ocp_bench -- 64 lti 7
//! ```
//!
//! Arguments: horizon (64), `lti` (matrices fixed) or `ltv` (the sampling
//! time of every stage changes each tick, so the Riccati factorisation and
//! `M` are redone every call), passes (7). A closed-loop sequence of 60
//! ticks is made first; each pass then solves it warm from a fresh
//! workspace. Reported: median / mean of the per-tick minimum over the
//! passes, the iteration counts and a hash of the solutions (bit-exact
//! comparison between builds). With `MISA_BENCH_CG=1` a single pass runs
//! (for `valgrind --tool=callgrind --toggle-collect=*warm_pass*`, or
//! `*steady_tick*` for the ticks from 2 on, without the cold start);
//! `MISA_BENCH_WS=1` prints the size of every working set to stderr.

use misa_qp::{DaqpOcp, Settings, Stage};
use std::time::Instant;

const DT: f64 = 0.05;
const ZMP_HALF: f64 = 0.05;
const VEL_MAX: f64 = 0.8;

fn lip(dt: f64) -> ([[f64; 2]; 2], [f64; 2]) {
    let w = (9.81_f64 / 0.8).sqrt();
    let (ch, sh) = ((w * dt).cosh(), (w * dt).sinh());
    ([[ch, sh / w], [w * sh, ch]], [1.0 - ch, -w * sh])
}

fn zmp_ref(t: f64) -> [f64; 2] {
    let step = 0.4;
    let k = (t / step).floor();
    if k < 2.0 {
        return [0.0, 0.0];
    }
    let side = if (k as i64) % 2 == 0 { 0.1 } else { -0.1 };
    [0.1 * (k - 1.0), side]
}

/// Data of one stage (column-major), owned.
#[derive(Clone)]
struct StageData {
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

impl StageData {
    fn view(&self) -> Stage<'_> {
        Stage {
            a: &self.a,
            b: &self.b,
            bias: &self.bias,
            q_mat: &self.qm,
            r_mat: &self.rm,
            s_mat: &self.sm,
            q: &self.q,
            r: &self.r,
            c: &self.c,
            d: &self.d,
            lower: &self.lo,
            upper: &self.up,
        }
    }
}

fn problem(n_h: usize, tick: usize, ltv: bool) -> Vec<StageData> {
    let t = tick as f64 * DT;
    let (q, r) = (1.0, 1e-2);
    (0..n_h)
        .map(|k| {
            let dt = if ltv {
                DT * (1.0 + 0.02 * ((tick * 7 + k * 3) as f64 * 0.37).sin())
            } else {
                DT
            };
            let (la, lb) = lip(dt);
            let (nx, nu) = (4, 2);
            let mut a = vec![0.0; nx * nx];
            let mut b = vec![0.0; nx * nu];
            for axis in 0..2 {
                let o = 2 * axis;
                for i in 0..2 {
                    for j in 0..2 {
                        a[(o + j) * nx + o + i] = la[i][j];
                    }
                    b[axis * nx + o + i] = lb[i];
                }
            }
            let mut qm = vec![0.0; 16];
            qm[0] = q;
            qm[10] = q;
            let mut c = vec![0.0; 16];
            c[4 + 2] = 1.0; // (2, 1)
            c[12 + 3] = 1.0; // (3, 3)
            let mut d = vec![0.0; 8];
            d[0] = 1.0; // (0, 0)
            d[4 + 1] = 1.0; // (1, 1)
            let pref = zmp_ref(t + k as f64 * DT);
            StageData {
                a,
                b,
                bias: vec![0.0; 4],
                qm,
                rm: vec![r, 0.0, 0.0, r],
                sm: vec![0.0; 8],
                q: vec![-q * pref[0], 0., -q * pref[1], 0.],
                r: vec![-r * pref[0], -r * pref[1]],
                c,
                d,
                lo: vec![pref[0] - ZMP_HALF, pref[1] - ZMP_HALF, -VEL_MAX, -VEL_MAX],
                up: vec![pref[0] + ZMP_HALF, pref[1] + ZMP_HALF, VEL_MAX, VEL_MAX],
            }
        })
        .collect()
}

fn solver() -> DaqpOcp {
    // As misa-wbc's QpSolver::DaqpRsBlock in a persistent workspace
    let mut s = DaqpOcp::new(Settings {
        primal_tol: 1e-7,
        block_patience: 2,
        block_add_frac: 0.3,
        ..Settings::default()
    });
    s.full_gram = true;
    s
}

struct Seq {
    x0: Vec<Vec<f64>>,
    stages: Vec<Vec<StageData>>,
}

/// One solve of the steady part (ticks from 2 on), separate for
/// `valgrind --toggle-collect=*steady_tick*`.
#[inline(never)]
fn steady_tick(s: &mut DaqpOcp, x0: &[f64], views: &[Stage]) -> misa_qp::Exit {
    s.update(x0, views).expect("update");
    s.solve()
}

#[inline(never)]
fn warm_pass(
    seq: &Seq,
    times: &mut [f64],
    iters: &mut [usize],
    hash: &mut u64,
    sol: &mut Vec<f64>,
) {
    sol.clear();
    let mut s = solver();
    for (i, (x0, st)) in seq.x0.iter().zip(&seq.stages).enumerate() {
        let views: Vec<Stage> = st.iter().map(|s| s.view()).collect();
        let t0 = Instant::now();
        let e = if i >= 2 {
            steady_tick(&mut s, x0, &views)
        } else {
            s.update(x0, &views).expect("update");
            s.solve()
        };
        let dt = t0.elapsed().as_secs_f64() * 1e6;
        assert!(e.is_solved(), "tick {i}: {e:?}");
        times[i] = times[i].min(dt);
        let st = s.stats();
        iters[i] = st.iterations + st.block_iterations;
        if std::env::var("MISA_BENCH_WS").is_ok() {
            eprint!("{} ", s.ldp.working_set().len());
        }
        for v in s.controls().iter().chain(s.states()) {
            *hash = (*hash ^ v.to_bits()).wrapping_mul(0x100000001b3);
            sol.push(*v);
        }
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let n_h: usize = args.get(1).and_then(|v| v.parse().ok()).unwrap_or(64);
    let ltv = args.get(2).map(String::as_str) == Some("ltv");
    let cg = std::env::var("MISA_BENCH_CG").is_ok();
    let passes: usize = if cg {
        1
    } else {
        args.get(3).and_then(|v| v.parse().ok()).unwrap_or(7)
    };
    // Closed-loop sequence: u_0 of a cold solve applied to the LIP
    let mut x = vec![0.0; 4];
    let mut seq = Seq {
        x0: Vec::new(),
        stages: Vec::new(),
    };
    for tick in 0..60 {
        let st = problem(n_h, tick, ltv);
        let views: Vec<Stage> = st.iter().map(|s| s.view()).collect();
        let mut s = solver();
        s.update(&x, &views).expect("update");
        assert!(s.solve().is_solved());
        let u = &s.controls()[..2];
        let (a, b) = (&st[0].a, &st[0].b);
        let mut xn = vec![0.0; 4];
        for i in 0..4 {
            xn[i] = (0..4).map(|j| a[j * 4 + i] * x[j]).sum::<f64>()
                + (0..2).map(|j| b[j * 4 + i] * u[j]).sum::<f64>();
        }
        seq.x0.push(std::mem::replace(&mut x, xn));
        seq.stages.push(st);
    }
    let mut best = vec![f64::INFINITY; 60];
    let mut iters = vec![0; 60];
    let mut hash = 0xcbf29ce484222325u64;
    let mut sol = Vec::new();
    for _ in 0..passes {
        hash = 0xcbf29ce484222325u64;
        warm_pass(&seq, &mut best, &mut iters, &mut hash, &mut sol);
    }
    if let Ok(path) = std::env::var("MISA_BENCH_DUMP") {
        let txt: Vec<String> = sol.iter().map(|v| format!("{v:e}")).collect();
        std::fs::write(path, txt.join("\n")).expect("dump");
    }
    let steady = &best[2..];
    let mut ss = steady.to_vec();
    ss.sort_by(f64::total_cmp);
    println!(
        "N={n_h} {}: steady median {:.2} µs, mean {:.2}, p90 {:.2}, first {:.1}/{:.1}; iters sum {} {:?}; hash {hash:016x}",
        if ltv { "ltv" } else { "lti" },
        ss[ss.len() / 2],
        ss.iter().sum::<f64>() / ss.len() as f64,
        ss[ss.len() * 9 / 10],
        best[0],
        best[1],
        iters.iter().sum::<usize>(),
        iters
    );
}
