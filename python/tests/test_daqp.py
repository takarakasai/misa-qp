import numpy as np
import pytest

from misa_qp import Daqp


def test_box_and_equality():
    # min 1/2|x|^2 - [1,1,1]x  s.t. x0 + x1 = 1, x <= 0.8
    H = np.eye(3)
    f = -np.ones(3)
    A = np.array([[1.0, 1.0, 0.0], [1, 0, 0], [0, 1, 0], [0, 0, 1]])
    bu = np.array([1.0, 0.8, 0.8, 0.8])
    bl = np.array([1.0, -1e30, -1e30, -1e30])
    s = Daqp()
    assert s.solve(H, f, A, bu, bl) == "optimal"
    np.testing.assert_allclose(s.x, [0.5, 0.5, 0.8], atol=1e-9)
    assert not s.hot
    # Same structure, new data: hot start.
    f2 = np.array([-2.0, 0.0, -0.5])
    assert s.solve(H, f2, A, bu, bl) == "optimal"
    assert s.hot
    np.testing.assert_allclose(s.x, [0.8, 0.2, 0.5], atol=1e-9)


def test_soft_rows_relax_conflict():
    # x0 >= 1 and x0 <= 0: infeasible when hard, solvable when soft.
    H = np.eye(1)
    f = np.zeros(1)
    A = np.array([[1.0], [1.0]])
    bu = np.array([1e30, 0.0])
    bl = np.array([1.0, -1e30])
    s = Daqp()
    assert s.solve(H, f, A, bu, bl) == "infeasible"
    rho = np.array([1.0, 0.0])
    assert s.solve(H, f, A, bu, bl, soft_rho=rho, soft_w=np.array([10.0, 0.0])) == "optimal"
    assert abs(s.x[0]) < 1e-9
    assert s.soft_slack == pytest.approx(1.0)


def test_non_contiguous_inputs():
    H = np.asfortranarray(np.array([[2.0, 0.5], [0.5, 1.0]]))
    A = np.asfortranarray(np.array([[1.0, 1.0]]))
    s = Daqp()
    assert s.solve(H, np.array([-1.0, -1.0]), A, np.array([0.5]), np.array([-1e30])) == "optimal"
    x = s.x
    assert x.sum() == pytest.approx(0.5)


def test_shape_errors():
    s = Daqp()
    with pytest.raises(ValueError):
        s.solve(np.eye(2), np.zeros(3), np.zeros((1, 3)), np.zeros(1), np.zeros(1))
