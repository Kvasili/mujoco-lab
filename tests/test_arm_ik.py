"""Regression checks for arm_ik.py. Run with: python -m pytest"""

import mujoco
import numpy as np
import pytest

import arm_ik
from arm_viewer import N_ARM_JOINTS, Stepper, reset_home

REACHABLE = [(0.50, 0.00, 0.40), (0.35, 0.40, 0.60), (0.30, -0.30, 0.30)]
UNREACHABLE = (1.20, 0.00, 0.50)
# Awkward targets that push joints toward their limits (behind, low, close to the base).
LIMIT_STRESS = [(-0.40, 0.00, 0.40), (0.30, 0.00, 0.05), (0.10, 0.10, 0.90), (0.00, -0.60, 0.20)]


@pytest.fixture(scope="module")
def model():
    return arm_ik.load_model()


@pytest.fixture
def data(model):
    d = mujoco.MjData(model)
    reset_home(model, d)
    return d


@pytest.fixture
def q_home(model, data):
    return data.qpos[:N_ARM_JOINTS].copy()


def fk(model, q_arm, qpos_template):
    d = mujoco.MjData(model)
    d.qpos[:] = qpos_template
    d.qpos[:N_ARM_JOINTS] = q_arm
    mujoco.mj_kinematics(model, d)
    return arm_ik.tcp_pos(model, d).copy()


@pytest.mark.parametrize("target", REACHABLE)
def test_reachable_targets_end_within_1mm(model, data, q_home, target):
    r = arm_ik.move_to(model, data, Stepper(model, data), *target, q_home=q_home)
    assert r["reachable"]
    assert r["ik_err"] < arm_ik.TOL
    assert r["sim_err"] < 1e-3, f"final error {r['sim_err'] * 1e3:.3f} mm"
    assert r["within_limits"]


def test_unreachable_target_reports_closest_approach(model, data, q_home, capsys):
    target = np.array(UNREACHABLE)
    start_dist = np.linalg.norm(target - arm_ik.tcp_pos(model, data))
    r = arm_ik.move_to(model, data, Stepper(model, data), *target, q_home=q_home)

    assert not r["reachable"]
    assert "closest approach" in capsys.readouterr().out
    assert r["within_limits"]
    # It made real progress toward the target, and the arm ends where IK said it would.
    assert r["ik_err"] < start_dist
    assert np.linalg.norm(fk(model, r["q_goal"], data.qpos) - r["achieved"]) < 1e-3
    assert abs(r["sim_err"] - r["ik_err"]) < 1e-3

    # "Closest" means a local optimum: small in-limit perturbations shouldn't do noticeably better.
    lo, hi = model.jnt_range[:N_ARM_JOINTS].T
    rng = np.random.default_rng(0)
    for _ in range(200):
        q = np.clip(r["q_goal"] + rng.normal(scale=0.02, size=N_ARM_JOINTS), lo, hi)
        assert np.linalg.norm(target - fk(model, q, data.qpos)) > r["ik_err"] - 1e-3


@pytest.mark.parametrize("target", REACHABLE + [UNREACHABLE] + LIMIT_STRESS)
def test_ik_solution_respects_joint_limits(model, data, q_home, target):
    q, _, _ = arm_ik.solve_ik(model, np.array(target), data.qpos.copy(), q_home)
    assert arm_ik.joints_within_limits(model, q)


def test_solve_ik_does_not_touch_live_data(model, data, q_home):
    qpos, ctrl = data.qpos.copy(), data.ctrl.copy()
    arm_ik.solve_ik(model, np.array(REACHABLE[0]), data.qpos.copy(), q_home)
    np.testing.assert_array_equal(data.qpos, qpos)
    np.testing.assert_array_equal(data.ctrl, ctrl)


def test_gravity_compensation_is_compiled_in(model):
    # Setting body_gravcomp after compile is silently ignored; guard the MjSpec route.
    assert model.ngravcomp > 0
