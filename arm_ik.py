"""
    @Date: 11/05/2026
    @Author: Created by Claude Code

    @Description: Damped-least-squares inverse kinematics for the Menagerie Franka Panda.
                  move_to(x, y, z) solves IK for the tool-centre point (TCP) on a scratch
                  MjData using MuJoCo's mj_jac, respects joint limits (clipping + active
                  set), adds a null-space pull toward the home posture, and reports the
                  closest approach when the target is out of reach. The arm then moves
                  smoothly (cosine-eased joint-space ramp of the position actuators) with
                  physics on. Three targets are demoed. Units: metres and radians.

    @Usage:  python arm_ik.py [--no-viewer]

    """

import argparse

import mujoco
import mujoco.viewer
import numpy as np

from arm_viewer import N_ARM_JOINTS, SCENE_PATH, TCP_OFFSET, Stepper, reset_home

# IK parameters
DAMPING = 0.05         # lambda in dq = J^T (J J^T + lambda^2 I)^-1 e
MAX_TASK_STEP = 0.05   # m, clamp on |e| per iteration (keeps the update in the linear regime)
NULLSPACE_GAIN = 0.1   # pull toward home posture in the Jacobian null space
LIMIT_MARGIN = 1e-3    # rad, stay this far inside joint limits
TOL = 1e-4             # m, convergence tolerance
MAX_ITERS = 500
STALL_ITERS = 50       # stop if the best error hasn't improved for this many iterations

# Motion parameters
SPEED = 0.5            # rad/s, peak-ish joint speed for the ramp
MIN_DURATION = 0.5     # s
SETTLE = 0.5           # s, hold after the ramp before measuring

TARGETS = [
    (0.50, 0.00, 0.40),  # reachable, in front
    (0.35, 0.40, 0.60),  # reachable, to the side and higher
    (1.20, 0.00, 0.50),  # unreachable (Panda reach is ~0.85 m)
]


def load_model() -> mujoco.MjModel:
    """Load the Panda scene with gravity compensation on the arm bodies.

    The real Panda compensates gravity in firmware; without it the PD servos sag ~6 mm.
    gravcomp must be set before compiling (MuJoCo skips it when the compiled model's
    ngravcomp is 0), so it's applied through MjSpec rather than on the MjModel.
    """
    spec = mujoco.MjSpec.from_file(str(SCENE_PATH))
    for name in [f"link{i}" for i in range(1, 8)] + ["hand", "left_finger", "right_finger"]:
        spec.body(name).gravcomp = 1.0
    return spec.compile()


def tcp_pos(model: mujoco.MjModel, data: mujoco.MjData) -> np.ndarray:
    """World position of the TCP: hand origin + TCP_OFFSET along the hand's local z axis."""
    hand = data.body("hand")
    return hand.xpos + hand.xmat.reshape(3, 3)[:, 2] * TCP_OFFSET


def solve_ik(model: mujoco.MjModel, target: np.ndarray, q_init: np.ndarray,
             q_home: np.ndarray) -> tuple[np.ndarray, float, bool]:
    """Damped-least-squares position IK for the 7 arm joints.

    q_init is a full qpos vector (gripper fingers are kept as given). Returns the arm
    configuration with the smallest TCP error found, that error (m), and whether it
    converged below TOL. A non-converged result is the closest approach.
    """
    d = mujoco.MjData(model)  # scratch data: never touch the live simulation
    d.qpos[:] = q_init
    hand_id = model.body("hand").id
    jnt_ids = [model.joint(f"joint{j}").id for j in range(1, N_ARM_JOINTS + 1)]
    qadr = model.jnt_qposadr[jnt_ids]
    dadr = model.jnt_dofadr[jnt_ids]
    lo = model.jnt_range[jnt_ids, 0] + LIMIT_MARGIN
    hi = model.jnt_range[jnt_ids, 1] - LIMIT_MARGIN

    jacp = np.zeros((3, model.nv))
    eye3, eye7 = np.eye(3), np.eye(N_ARM_JOINTS)
    q = np.clip(d.qpos[qadr].copy(), lo, hi)
    q_best, err_best, last_improve = q.copy(), np.inf, 0

    for it in range(MAX_ITERS):
        d.qpos[qadr] = q
        mujoco.mj_kinematics(model, d)
        mujoco.mj_comPos(model, d)  # fills cdof, needed by mj_jac
        p = tcp_pos(model, d)
        e = target - p
        err = float(np.linalg.norm(e))

        if err < err_best - 1e-7:
            q_best, err_best, last_improve = q.copy(), err, it
        if err < TOL or it - last_improve > STALL_ITERS:
            break

        e_step = e * min(1.0, MAX_TASK_STEP / err)
        mujoco.mj_jac(model, d, jacp, None, p, hand_id)
        J_full = jacp[:, dadr]

        # Active set: solve, then freeze joints sitting on a limit and pushing outward.
        active = np.ones(N_ARM_JOINTS, dtype=bool)
        for _ in range(2):
            J = J_full * active
            J_dls = J.T @ np.linalg.solve(J @ J.T + DAMPING**2 * eye3, eye3)
            # Exact projector (undamped pinv) so the posture term doesn't disturb the TCP.
            null = (eye7 - np.linalg.pinv(J) @ J) @ (NULLSPACE_GAIN * (q_home - q))
            dq = J_dls @ e_step + null * active
            blocked = ((q <= lo) & (dq < 0)) | ((q >= hi) & (dq > 0))
            if not (blocked & active).any():
                break
            active &= ~blocked
        q = np.clip(q + dq * active, lo, hi)

    return q_best, err_best, err_best < TOL


def set_marker(stepper: Stepper, target: np.ndarray) -> None:
    """Draw a translucent sphere at the target in the viewer (no-op when headless)."""
    viewer = stepper.viewer
    if viewer is None:
        return
    with viewer.lock():
        scn = viewer.user_scn
        mujoco.mjv_initGeom(scn.geoms[0], mujoco.mjtGeom.mjGEOM_SPHERE,
                            np.array([0.02, 0, 0]), target, np.eye(3).flatten(),
                            np.array([1.0, 0.2, 0.2, 0.5], dtype=np.float32))
        scn.ngeom = 1


def move_to(model: mujoco.MjModel, data: mujoco.MjData, stepper: Stepper,
            x: float, y: float, z: float, q_home: np.ndarray, speed: float = SPEED) -> dict | None:
    """Move the TCP to (x, y, z). Returns a result dict, or None if the viewer was closed."""
    target = np.array([x, y, z], dtype=float)
    set_marker(stepper, target)
    q_goal, ik_err, reachable = solve_ik(model, target, data.qpos.copy(), q_home)

    if not reachable:
        d = mujoco.MjData(model)
        d.qpos[:] = data.qpos
        d.qpos[:N_ARM_JOINTS] = q_goal
        mujoco.mj_kinematics(model, d)
        closest = tcp_pos(model, d)
        print(f"  Target unreachable: closest approach at "
              f"[{closest[0]:+.4f}, {closest[1]:+.4f}, {closest[2]:+.4f}] (miss {ik_err:.4f} m)")

    # Smooth joint-space ramp of the position-actuator setpoints (cosine easing).
    dt = model.opt.timestep
    aids = [model.actuator(f"actuator{j}").id for j in range(1, N_ARM_JOINTS + 1)]
    c0 = data.ctrl[aids].copy()
    duration = max(MIN_DURATION, float(np.max(np.abs(q_goal - c0))) / speed)
    n = int(np.ceil(duration / dt))
    for k in range(1, n + 1):
        if not stepper.running():
            return None
        s = (1 - np.cos(np.pi * k / n)) / 2
        data.ctrl[aids] = c0 + (q_goal - c0) * s
        stepper.step()
    for _ in range(int(SETTLE / dt)):
        if not stepper.running():
            return None
        stepper.step()

    mujoco.mj_forward(model, data)
    achieved = tcp_pos(model, data).copy()
    return {"target": target, "achieved": achieved, "reachable": reachable,
            "ik_err": ik_err, "sim_err": float(np.linalg.norm(target - achieved))}


def run_demo(model: mujoco.MjModel, data: mujoco.MjData, stepper: Stepper,
             q_home: np.ndarray) -> list[dict]:
    results = []
    for i, (x, y, z) in enumerate(TARGETS, 1):
        print(f"Target {i}: [{x:+.3f}, {y:+.3f}, {z:+.3f}]")
        r = move_to(model, data, stepper, x, y, z, q_home)
        if r is None:
            print("  Viewer closed, stopping demo.")
            break
        a = r["achieved"]
        print(f"  reached [{a[0]:+.4f}, {a[1]:+.4f}, {a[2]:+.4f}]   "
              f"IK error {r['ik_err'] * 1e3:.3f} mm   final position error {r['sim_err'] * 1e3:.3f} mm")
        results.append(r)
    return results


def print_summary(results: list[dict]) -> None:
    print(f"\n{'#':<3}{'target (m)':<26}{'reachable':<11}{'IK err (mm)':>12}{'final err (mm)':>16}")
    print("-" * 68)
    for i, r in enumerate(results, 1):
        t = r["target"]
        print(f"{i:<3}[{t[0]:+.2f}, {t[1]:+.2f}, {t[2]:+.2f}]{'':<6}{str(r['reachable']):<11}"
              f"{r['ik_err'] * 1e3:>12.3f}{r['sim_err'] * 1e3:>16.3f}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--no-viewer", action="store_true", help="run the demo headless, as fast as possible")
    args = parser.parse_args()

    model = load_model()
    data = mujoco.MjData(model)
    reset_home(model, data)
    q_home = data.qpos[:N_ARM_JOINTS].copy()

    if args.no_viewer:
        results = run_demo(model, data, Stepper(model, data), q_home)
    else:
        with mujoco.viewer.launch_passive(model, data) as viewer:
            stepper = Stepper(model, data, viewer)
            for _ in range(int(1.0 / model.opt.timestep)):  # 1 s to let the window come up
                if not stepper.running():
                    break
                stepper.step()
            results = run_demo(model, data, stepper, q_home)
            if viewer.is_running():
                print("Demo done. Close the viewer window to finish.")
                while viewer.is_running():
                    stepper.step()

    print_summary(results)


if __name__ == "__main__":
    main()
