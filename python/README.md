# misa-qp for Python

Python bindings (PyO3) of misa-qp's DAQP port, for control loops written in
Python: one QP per tick, hot-started from the previous tick's working set.

```python
import numpy as np
from misa_qp import Daqp

qp = Daqp()                      # keep one object per problem sequence
exit = qp.solve(H, f, A, bu, bl) # min 1/2 x'Hx + f'x  s.t. bl <= A x <= bu
x = qp.x                         # rows with bl == bu are equalities
```

- `H` is `n x n`, `A` is `m x n` (any memory order; C order avoids a copy).
- `soft_rho=`, `soft_w=` (length `m`, 0 = hard) make rows soft: row `i` may be
  violated by `s >= 0` at the cost `soft_w[i]*s + s**2/(2*soft_rho[i])`. A large
  `soft_w` makes the penalty exact (the row holds whenever it can).
- After each solve: `exit`, `hot` (hot-started?), `iterations`,
  `working_set`, `multipliers`, `soft_slack`, `solve_ns`, `total_ns`.
- A change of dimensions or soft weights, or a failed solve, makes the next
  solve start cold; `reset()` forces it.

Settings: `Daqp(primal_tol=, dual_tol=, iter_limit=, eps_prox=, block_patience=, gram_cache=)`.

## Build

```sh
pip install maturin
cd python
maturin develop --release           # into the active virtualenv
maturin build --release -o dist     # a wheel (abi3: any CPython >= 3.9)
# Raspberry Pi (64-bit OS) from an x86 machine:
pip install ziglang
rustup target add aarch64-unknown-linux-gnu
maturin build --release --target aarch64-unknown-linux-gnu --zig -o dist
```

Tests: `python -m pytest python/tests`.
