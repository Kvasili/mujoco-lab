"""
    @Date: 11/05/2026
    @Author: Created by Claude Code

    @Description: Load the Menagerie Franka Panda, print its joints and limits, then sweep
                  each of the 7 arm joints through its range (one at a time) in the viewer.
                  Joints are driven by the model's own position actuators, so physics,
                  gravity and collisions stay on. Units: metres and radians.

    @Usage:  python arm_viewer.py [--no-viewer]

    """

import argparse
import time
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np

SCENE_PATH = Path(__file__).resolve().parent / "mujoco_menagerie" / "franka_emika_panda" / "scene.xml"

N_ARM_JOINTS = 7
SPEED = 0.4            # rad/s, peak-ish sweep speed (segment duration = |delta| / SPEED)
RANGE_FRACTION = 0.95  # sweep this fraction of each joint's range, centred on its midpoint
PAUSE = 0.5            # s, hold between joints so motion settles
TCP_OFFSET = 0.1034    # m, flange -> tool-centre point along the hand's local z axis


def print_joints(model: mujoco.MjModel) -> None:
    type_names = {mujoco.mjtJoint.mjJNT_HINGE: "hinge", mujoco.mjtJoint.mjJNT_SLIDE: "slide",
                  mujoco.mjtJoint.mjJNT_BALL: "ball", mujoco.mjtJoint.mjJNT_FREE: "free"}
    print(f"{'joint':<15}{'type':<7}{'lower':>10}{'upper':>10}  unit")
    print("-" * 48)
    for j in range(model.njnt):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, j)
        jtype = model.jnt_type[j]
        unit = "m" if jtype == mujoco.mjtJoint.mjJNT_SLIDE else "rad"
        if model.jnt_limited[j]:
            lo, hi = model.jnt_range[j]
            print(f"{name:<15}{type_names[jtype]:<7}{lo:>10.4f}{hi:>10.4f}  {unit}")
        else:
            print(f"{name:<15}{type_names[jtype]:<7}{'unlimited':>20}  {unit}")
    print()


def reset_home(model: mujoco.MjModel, data: mujoco.MjData) -> None:
    """Reset to the 'home' keyframe (sets both qpos and ctrl)."""
    mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)
    mujoco.mj_forward(model, data)


def make_waypoints(home: float, lo: float, hi: float) -> list[float]:
    """home -> lower' -> upper' -> home, with limits shrunk toward the mid-range."""
    mid, half = (lo + hi) / 2, (hi - lo) / 2 * RANGE_FRACTION
    return [home, float(np.clip(mid - half, lo, hi)), float(np.clip(mid + half, lo, hi)), home]


class Stepper:
    """Advance the simulation one step, optionally syncing a viewer in real time."""

    def __init__(self, model, data, viewer=None):
        self.model, self.data, self.viewer = model, data, viewer

    def running(self) -> bool:
        return self.viewer is None or self.viewer.is_running()

    def step(self) -> None:
        t0 = time.perf_counter()
        mujoco.mj_step(self.model, self.data)
        if self.viewer is not None:
            self.viewer.sync()
            remaining = self.model.opt.timestep - (time.perf_counter() - t0)
            if remaining > 0:
                time.sleep(remaining)


def sweep(model: mujoco.MjModel, data: mujoco.MjData, stepper: Stepper) -> None:
    dt = model.opt.timestep
    for j in range(1, N_ARM_JOINTS + 1):
        jid = model.joint(f"joint{j}").id
        aid = model.actuator(f"actuator{j}").id
        lo, hi = model.jnt_range[jid]
        home = float(data.ctrl[aid])
        waypoints = make_waypoints(home, lo, hi)
        print(f"Sweeping joint{j}  [{waypoints[1]:+.3f}, {waypoints[2]:+.3f}] rad")

        for a, b in zip(waypoints[:-1], waypoints[1:]):
            n = max(1, int(np.ceil(abs(b - a) / SPEED / dt)))
            for k in range(1, n + 1):
                if not stepper.running():
                    return
                s = k / n
                data.ctrl[aid] = a + (b - a) * (1 - np.cos(np.pi * s)) / 2
                stepper.step()

        for _ in range(int(PAUSE / dt)):
            if not stepper.running():
                return
            stepper.step()


def report(model: mujoco.MjModel, data: mujoco.MjData, home_qpos: np.ndarray) -> None:
    mujoco.mj_forward(model, data)
    hand = data.body("hand")
    flange = hand.xpos.copy()
    tcp = flange + hand.xmat.reshape(3, 3)[:, 2] * TCP_OFFSET
    print("\nEnd-effector position (world frame, m):")
    print(f"  flange (hand body): [{flange[0]:+.4f}, {flange[1]:+.4f}, {flange[2]:+.4f}]")
    print(f"  TCP (+{TCP_OFFSET} m z):   [{tcp[0]:+.4f}, {tcp[1]:+.4f}, {tcp[2]:+.4f}]")
    print("\nFinal arm joint angles (rad):")
    for j in range(1, N_ARM_JOINTS + 1):
        adr = model.jnt_qposadr[model.joint(f"joint{j}").id]
        q, q0 = data.qpos[adr], home_qpos[adr]
        print(f"  joint{j}: {q:+.4f}   (home {q0:+.4f}, error {q - q0:+.4f})")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--no-viewer", action="store_true", help="run the sweep headless, as fast as possible")
    args = parser.parse_args()

    model = mujoco.MjModel.from_xml_path(str(SCENE_PATH))
    data = mujoco.MjData(model)
    print(f"Loaded {SCENE_PATH.name}: {model.njnt} joints, {model.nu} actuators\n")
    print_joints(model)

    reset_home(model, data)
    home_qpos = data.qpos.copy()

    if args.no_viewer:
        sweep(model, data, Stepper(model, data))
    else:
        with mujoco.viewer.launch_passive(model, data) as viewer:
            stepper = Stepper(model, data, viewer)
            for _ in range(int(1.0 / model.opt.timestep)):  # 1 s to let the window come up
                if not stepper.running():
                    break
                stepper.step()
            sweep(model, data, stepper)
            if viewer.is_running():
                print("Sweep done. Close the viewer window to finish.")
                while viewer.is_running():
                    stepper.step()

    report(model, data, home_qpos)


if __name__ == "__main__":
    main()
