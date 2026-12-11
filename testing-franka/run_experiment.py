"""
    @Description: First FR3 sim-to-real experiment, simulation side.
                  Runs N pick-and-place trials of a 4 cm cube in MuJoCo and reports
                  success rate and placement error. The start and target come from a
                  scenario file in scenarios/ (table-frame cm, see scenario.py). With
                  --randomize the cube start position (+-2 cm) and yaw (+-30 deg) are
                  perturbed each trial, to check the policy tolerates the errors we
                  expect on the real robot.

    @Usage:  mjpython run_experiment.py                    # 1 trial of SCENARIO, viewer
             python run_experiment.py --scenario s2 --no-viewer --trials 20 --randomize
             python run_experiment.py --list-scenarios
"""

import argparse
import time

import mujoco
import mujoco.viewer
import numpy as np

import scenario
import scene
from policy import pick_and_place
from robot import MujocoRobot

SUCCESS_TOL = 0.02  # m, block centre within 2 cm of the target counts as success
SCENARIO = "s1_demo"  # default scenario: a name in scenarios/, a unique prefix ("s2"), or a .json path


class RealTimeViewer:
    """Wraps the passive viewer so sync() also throttles to wall-clock time."""

    def __init__(self, viewer, model):
        self.v, self.dt, self.t0 = viewer, model.opt.timestep, None

    def is_running(self):
        return self.v.is_running()

    def sync(self):
        now = time.perf_counter()
        if self.t0 is not None and now - self.t0 < self.dt:
            time.sleep(self.dt - (now - self.t0))
        self.t0 = time.perf_counter()
        self.v.sync()


def run_trial(model, data, viewer, rng, randomize: bool, sc: scenario.Scenario) -> dict:
    xy = sc.start_xy.copy()
    yaw = sc.start_yaw
    if randomize:
        xy += rng.uniform(-0.02, 0.02, 2)
        yaw += rng.uniform(-np.pi / 6, np.pi / 6)
    scene.reset(model, data, xy, yaw)
    robot = MujocoRobot(model, data, viewer)
    robot.step(int(0.3 / model.opt.timestep))  # let the block settle

    completed = pick_and_place(robot, "block", sc.target_xy, scene.BLOCK_HALF, scene.TABLE_TOP_Z)
    robot.step(int(0.5 / model.opt.timestep))
    final = data.body("block").xpos.copy()
    err = float(np.linalg.norm(final[:2] - sc.target_xy))
    on_table = abs(final[2] - (scene.TABLE_TOP_Z + scene.BLOCK_HALF)) < 0.005
    return {"start": xy, "yaw": yaw, "completed": completed, "final": final, "err": err,
            "success": completed and on_table and err < SUCCESS_TOL}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--trials", type=int, default=1)
    ap.add_argument("--randomize", action="store_true")
    ap.add_argument("--no-viewer", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--scenario", default=SCENARIO,
                    help=f"scenario name, unique prefix or .json path (default: {SCENARIO})")
    ap.add_argument("--list-scenarios", action="store_true", help="list scenarios and exit")
    args = ap.parse_args()

    if args.list_scenarios:
        for name in scenario.available():
            sc = scenario.load(name)
            print(f"{name:<22} start {sc.start_cm} cm, yaw {sc.start_yaw_deg:g} deg -> "
                  f"target {sc.target_cm} cm   {sc.description}")
        return

    sc = scenario.load(args.scenario)
    print(f"Scenario {sc.name}: {sc.description}")
    print(f"  start  {sc.start_cm} cm on the table = {np.round(sc.start_xy, 3)} m in the base frame,"
          f" yaw {sc.start_yaw_deg:g} deg")
    print(f"  target {sc.target_cm} cm on the table = {np.round(sc.target_xy, 3)} m in the base frame")

    model = scene.build_model(sc.target_xy)
    data = mujoco.MjData(model)
    rng = np.random.default_rng(args.seed)
    results = []

    def trials(viewer):
        for i in range(args.trials):
            if viewer is not None and not viewer.is_running():
                break
            print(f"Trial {i + 1}/{args.trials}")
            r = run_trial(model, data, viewer, rng, args.randomize, sc)
            print(f"  -> {'SUCCESS' if r['success'] else 'FAIL'}, placement error {r['err'] * 1e3:.1f} mm")
            results.append(r)

    if args.no_viewer:
        trials(None)
    else:
        scene.reset(model, data, sc.start_xy, sc.start_yaw)
        with mujoco.viewer.launch_passive(model, data) as v:
            trials(RealTimeViewer(v, model))
            print("Done. Close the viewer to exit.")
            while v.is_running():
                time.sleep(0.05)

    if results:
        ok = [r for r in results if r["success"]]
        errs = np.array([r["err"] for r in results]) * 1e3
        print(f"\n{'#':<4}{'start x,y (m)':<18}{'yaw (deg)':>10}{'error (mm)':>12}  result")
        for i, r in enumerate(results, 1):
            print(f"{i:<4}{r['start'][0]:+.3f}, {r['start'][1]:+.3f}{'':<4}{np.degrees(r['yaw']):>10.1f}"
                  f"{r['err'] * 1e3:>12.1f}  {'ok' if r['success'] else 'FAIL'}")
        print(f"\nSuccess rate: {len(ok)}/{len(results)}   "
              f"placement error mean {errs.mean():.1f} mm, max {errs.max():.1f} mm")


if __name__ == "__main__":
    main()
