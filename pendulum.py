"""
    @Date: 11/05/2026
    @Author: Created by Claude Code 

    @Description: Simple pendulum in MuJoCo: simulate 10 s, plot the joint angle, then show it in the viewer.
    
    @Usage:  python pendulum.py []
    
    """

import argparse
import time

import matplotlib.pyplot as plt
import mujoco
import mujoco.viewer
import numpy as np

SIM_DURATION = 10.0        # seconds
INITIAL_ANGLE = np.pi / 3  # rad

PENDULUM_XML = f"""
<mujoco model="simple_pendulum">
  <option timestep="0.002" gravity="0 0 -9.81"/>

  <visual>
    <headlight ambient="0.4 0.4 0.4" diffuse="0.6 0.6 0.6"/>
  </visual>

  <asset>
    <texture name="grid" type="2d" builtin="checker" rgb1="0.2 0.3 0.4" rgb2="0.1 0.2 0.3"
             width="300" height="300"/>
    <material name="grid" texture="grid" texrepeat="5 5" reflectance="0.1"/>
  </asset>

  <worldbody>
    <light pos="0 0 3" dir="0 0 -1"/>
    <geom name="floor" type="plane" size="2 2 0.1" material="grid"/>
    <!-- fixed support (visual only: world geoms are not parent-filtered, so it would rub the rod) -->
    <geom name="support" type="box" pos="0 0 1.5" size="0.05 0.05 0.05" rgba="0.5 0.5 0.5 1"
          contype="0" conaffinity="0"/>

    <body name="pole" pos="0 0 1.5">
      <joint name="hinge" type="hinge" axis="0 1 0" damping="0.01"/>
      <geom name="rod" type="capsule" fromto="0 0 0 0 0 -1" size="0.02" mass="0.01"
            rgba="0.8 0.8 0.8 1"/>
      <geom name="bob" type="sphere" pos="0 0 -1" size="0.08" mass="1" rgba="0.85 0.3 0.2 1"/>
    </body>
  </worldbody>

  <!-- starting state: also available in the viewer via Simulation > "Load key" -->
  <keyframe>
    <key name="start" qpos="{INITIAL_ANGLE}"/>
  </keyframe>
</mujoco>
"""


def reset(model: mujoco.MjModel, data: mujoco.MjData) -> None:
    """Reset to the 'start' keyframe (pendulum at INITIAL_ANGLE, at rest, t=0)."""
    mujoco.mj_resetDataKeyframe(model, data, model.key("start").id)
    mujoco.mj_forward(model, data)


def simulate(model: mujoco.MjModel, data: mujoco.MjData):
    reset(model, data)
    n_steps = int(round(SIM_DURATION / model.opt.timestep))
    times = np.empty(n_steps + 1)
    angles = np.empty(n_steps + 1)
    times[0], angles[0] = data.time, data.qpos[0]
    for i in range(1, n_steps + 1):
        mujoco.mj_step(model, data)
        times[i], angles[i] = data.time, data.qpos[0]
    return times, angles


def plot(times: np.ndarray, angles: np.ndarray, path: str = "pendulum_angle.png") -> None:
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(times, angles, color="#2a6fdb", linewidth=2)
    ax.axhline(0, color="#999999", linewidth=0.8)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Joint angle (rad)")
    ax.set_title("Simple pendulum: hinge angle over time")
    ax.grid(True, color="#e0e0e0", linewidth=0.6)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    print(f"Saved plot to {path}")


def run_viewer(model: mujoco.MjModel, data: mujoco.MjData) -> None:
    reset(model, data)
    print("Viewer: press Backspace (or click Reset) to replay from the starting angle.")
    with mujoco.viewer.launch_passive(model, data) as viewer:
        last_time = data.time
        while viewer.is_running():
            step_start = time.perf_counter()
            if data.time < SIM_DURATION:
                mujoco.mj_step(model, data)
            viewer.sync()
            # The viewer's Reset (Backspace) zeroes qpos and time, which would leave the
            # pendulum hanging still. Detect the time jump back and restart from the keyframe.
            if data.time < last_time and data.qpos[0] == 0.0:
                reset(model, data)
                viewer.sync()
            last_time = data.time
            # keep it roughly real-time
            remaining = model.opt.timestep - (time.perf_counter() - step_start)
            if remaining > 0:
                time.sleep(remaining)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-viewer", action="store_true", help="skip the interactive viewer")
    args = parser.parse_args()

    model = mujoco.MjModel.from_xml_string(PENDULUM_XML)
    data = mujoco.MjData(model)

    times, angles = simulate(model, data)
    print(f"Simulated {times[-1]:.2f} s; angle range [{angles.min():.3f}, {angles.max():.3f}] rad")
    plot(times, angles)

    if args.no_viewer:
        plt.show()
    else:
        plt.show(block=False)
        plt.pause(0.1)
        run_viewer(model, data)
        plt.show()  # keep the plot window open after the viewer closes


if __name__ == "__main__":
    main()
