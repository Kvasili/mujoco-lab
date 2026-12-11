"""
    @Description: Replays a recorded real-robot run (states.csv) in the simulated lab scene,
                  kinematically: the recorded joint angles are written straight into qpos,
                  no physics. Use it to compare the sim with the videos and to sanity-check
                  the layout. Headless it reports, for the whole run, how close the arm
                  and the (standard, modelled) fingers come to the table.

                  While the gripper command is "grasp", the block is drawn at FINRAY_REACH
                  below the TCP along the gripper axis, an estimate of where the real soft
                  fin-ray fingers hold the cube.

    @Usage:  mjpython replay_states.py                 # viewer, real time
             python replay_states.py --no-viewer       # clearance report only
             python replay_states.py --csv path/to/states.csv --speed 0.5
"""

import argparse
import csv
import json
import time
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np

import scene

DEFAULT_CSV = Path(__file__).resolve().parent / "videos" / "OneDrive_1_12-9-2026" / "states.csv"
FINRAY_REACH = 0.085  # m [estimated] standard TCP -> where the fin-ray fingers hold the cube
RECORD_HZ = 15.0      # recording rate (matches the 15 fps videos)


def load_states(path):
    rows = list(csv.DictReader(open(path)))
    t = np.array([float(r["timestamp"]) for r in rows])
    t -= t[0]
    if len(np.unique(t)) < len(t) / 2:
        # Saving the CSV from a spreadsheet app rounds the epoch timestamps to whole seconds.
        print(f"Timestamps have lost their sub-second part; assuming {RECORD_HZ:g} Hz.")
        t = np.arange(len(rows)) / RECORD_HZ
    return {
        "t": t,
        "q": np.array([json.loads(r["joint_pos"]) for r in rows]),
        "width": np.array([float(r["gripper_width"]) for r in rows]),
        "T": np.array([json.loads(r["base_T_ee"]) for r in rows]),
        "grasp": np.array([int(float(r["cmd_grasp"])) for r in rows]),
    }


def set_frame(model, data, s, i, qadr, block_qadr):
    data.qpos[qadr] = s["q"][i]
    half = np.clip(s["width"][i], 0, 0.08) / 2
    data.joint("hand_finger_joint1").qpos = half
    data.joint("hand_finger_joint2").qpos = half
    if s["grasp"][i]:
        T = s["T"][i]
        data.qpos[block_qadr:block_qadr + 3] = T[:3, 3] + T[:3, 2] * FINRAY_REACH
        yaw = np.arctan2(T[1, 0], T[0, 0])
        data.qpos[block_qadr + 3:block_qadr + 7] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
    mujoco.mj_forward(model, data)


def clearance_report(model, data, s, qadr, block_qadr):
    table = model.geom("table").id
    robot_geoms = [g for g in range(model.ngeom)
                   if model.geom_contype[g] or model.geom_conaffinity[g]
                   if model.body(model.geom_bodyid[g]).name.startswith(("fr3_", "hand_"))]
    fromto = np.zeros(6)
    worst = (np.inf, None, None)
    tcp = model.site("tcp").id
    tcp_min = (np.inf, None)
    for i in range(len(s["t"])):
        set_frame(model, data, s, i, qadr, block_qadr)
        for g in robot_geoms:
            d = mujoco.mj_geomDistance(model, data, g, table, 0.5, fromto)
            if d < worst[0]:
                worst = (d, i, model.geom(g).name or model.body(model.geom_bodyid[g]).name)
        z = data.site_xpos[tcp][2] - scene.TABLE_TOP_Z
        if z < tcp_min[0]:
            tcp_min = (z, i)
    d, i, name = worst
    print(f"Closest robot geom to the table: {name}, {d * 1e3:.1f} mm at t = {s['t'][i]:.2f} s"
          f" ({'PENETRATES' if d < 0 else 'no contact'})")
    z, i = tcp_min
    print(f"Lowest TCP height above the table top: {z * 1e3:.1f} mm at t = {s['t'][i]:.2f} s")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", default=str(DEFAULT_CSV))
    ap.add_argument("--no-viewer", action="store_true")
    ap.add_argument("--speed", type=float, default=1.0, help="playback speed factor")
    args = ap.parse_args()

    s = load_states(args.csv)
    model = scene.build_model()
    data = mujoco.MjData(model)
    scene.reset(model, data)
    qadr = [model.jnt_qposadr[model.joint(j).id] for j in scene.ARM_JOINTS]
    block_qadr = model.jnt_qposadr[model.joint("block_joint").id]
    print(f"{len(s['t'])} frames, {s['t'][-1]:.1f} s")

    if args.no_viewer:
        clearance_report(model, data, s, qadr, block_qadr)
        return

    with mujoco.viewer.launch_passive(model, data) as v:
        while v.is_running():
            scene.reset(model, data)
            start = time.perf_counter()
            for i in range(len(s["t"])):
                while time.perf_counter() - start < s["t"][i] / args.speed:
                    time.sleep(0.002)
                if not v.is_running():
                    break
                set_frame(model, data, s, i, qadr, block_qadr)
                v.sync()
            time.sleep(1.0)  # pause, then loop the replay


if __name__ == "__main__":
    main()
