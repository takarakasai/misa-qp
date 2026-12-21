"""Python bindings of misa-qp (a Rust port of the DAQP dual active-set QP solver).

    min 1/2 x'Hx + f'x   s.t.   bl <= A x <= bu

Rows with ``bl == bu`` are equalities. A :class:`Daqp` object keeps its
working set between calls, so a control loop that solves one problem per
tick hot-starts from the previous tick's active set.
"""

from ._misa_qp import Daqp

__all__ = ["Daqp"]
