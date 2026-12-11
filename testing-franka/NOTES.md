# testing-franka: technical notes

Detailed notes behind the simple [README](README.md): file overview, the recorded demo, sim-to-real gaps and open measurements. Single-arm pick-and-place of a 4 cm cube with a Franka Research 3, modelled on the lab setup seen on 2026-12-08.

| File | What it is |
|---|---|
| `scene.py` | Builds the MuJoCo scene: Menagerie `franka_fr3` arm + Panda `hand.xml` gripper, the platform under the arm, the case used as a table, cube, target pad. All lab values are at the top, each marked measured / estimated / verified. |
| `robot.py` | The `Robot` interface, the `MujocoRobot` backend (6-DoF IK, straight-line moves, gripper), and a `FrankaRobot` placeholder for the real arm. |
| `policy.py` | `pick_and_place()`: approach, descend, grasp, lift, carry, lower, release, retreat. Uses only the `Robot` interface. |
| `run_experiment.py` | Runs N trials of a scenario and reports success rate and placement error. |
| `scenario.py`, `scenarios/*.json` | Fixed start/target positions for the cube, in table coordinates (cm). |
| `make_table_map.py` | Draws `scenarios/table_map.png`: the case top with the table frame, the robot base, the unreachable corners and every scenario. Print it to mark the positions on the real case. |
| `replay_states.py` | Replays a recorded real run (`states.csv`) in the sim scene, and reports how close the arm comes to the table. |
| `videos/` | Lab material from 2026-12-08: a teleoperated demo (`OneDrive_1_12-9-2026/`: wrist camera `234322070341.mp4`, side camera `CL25854009Y.mp4`, robot log `states.csv`), two Scaniverse scans, and two measurement screenshots. |

## Run

```
mjpython run_experiment.py                                 # one trial of the default scenario, in the viewer
mjpython run_experiment.py --scenario s2                   # pick a scenario (name, unique prefix or .json path)
python run_experiment.py --scenario s4 --no-viewer --trials 20 --randomize
python run_experiment.py --list-scenarios
python make_table_map.py                                   # redraw scenarios/table_map.png
mjpython replay_states.py                                  # replay the recorded demo in the viewer
python replay_states.py --no-viewer                        # clearance report only
```

`--randomize` shifts the cube start by up to 2 cm and rotates it by up to 30 degrees. The default scenario is the `SCENARIO` variable at the top of `run_experiment.py`; `--scenario` overrides it.

## Scenarios and the table frame

Scenario positions are given on the case top, in centimetres, from its **near-right corner** (the corner closest to the robot, on the robot's right). Table x runs away from the robot (0–47 cm), table y runs to the robot's left (0–78 cm), parallel to the robot's own x and y. Converting to the robot base frame is a shift: `x_base = x_table/100 + 0.30`, `y_base = y_table/100 − 0.39` (m), case top at `z_base = +0.03` m (`scene.table_to_base()`).

| | Start (cm) | Target (cm) | What it tests |
|---|---|---|---|
| `s1_demo` | (43, 40) | (6, 38) | The recorded demo: far edge to near the robot. |
| `s2_lateral` | (20, 65) | (20, 13) | Sideways move across the robot's front. |
| `s3_near_to_far` | (8, 55) | (38, 55) | Opposite direction, off the centre line. |
| `s4_diagonal_rotated` | (36, 12), cube at 30° | (10, 66) | Long diagonal; the gripper must turn to grasp. |

All four succeed in sim, 20/20 with `--randomize`. To add one, copy a JSON file in `scenarios/` and change the numbers; positions must be at least 4 cm inside the case edges and outside the hatched far corners on the map.

![table map](scenarios/table_map.png)

On the real case: mark each position from the near-right corner with a tape measure. Before running a scenario on hardware, check the table → base shift as described in the README ("Checking the coordinate system"). The far corners can't be reached with a vertical gripper, so use the two near corners and the middle of the far edge.

## Coordinate frame

Everything (sim world, policy targets, the logged `base_T_ee`) is in the **FR3 base frame**, libfranka's "O" frame:

- **Origin (0, 0, 0):** centre of the bottom of the robot base (link 0), on the face that bolts onto the platform. Here that is 30 cm above the floor.
- **+z:** up, along the axis of joint 1.
- **+x:** forward, from the base toward the case.
- **+y:** to the robot's left (right-hand rule).

In this frame the case top is at z = +0.03 m, the floor at z = −0.30 m, and in the "ready" pose the TCP is at about (0.31, 0, 0.48).

## The recorded demo (`states.csv`)

One row per frame at 15 Hz, synchronised with the two 15 fps videos (row *i* = video frame *i*).

| Column | Meaning |
|---|---|
| `joint_pos`, `joint_vel` | 7 arm joint angles (rad) and velocities (rad/s). |
| `gripper_width` | Finger opening (m), 0.08 = fully open. |
| `base_T_ee` | 4 × 4 pose of the TCP in the base frame, row-major; translation is the last column. Matches the sim's forward kinematics of `joint_pos` to 0.0 mm. |
| `cmd_ee_pos`, `cmd_ee_orn` | Commanded TCP position and orientation (quaternion, x y z w order). |
| `cmd_grasp` | Gripper command: 1 = close, 0 = open. |
| `*_ts`, `*_host_ts` | Camera frame timestamps. |

The demo: start in the ready pose, pick the cube near the far edge at about (0.73, 0.01), place it near the robot at about (0.36, −0.01), with the gripper tilted 12–18° from vertical.

The copy in `videos/` was re-saved by a spreadsheet app on 2026-12-09, which rounded the timestamps to whole seconds (the other columns are fine). `replay_states.py` falls back to 15 Hz. Keep the original export from the lab, and don't open log files in Excel/Numbers and save them.

## Sim-to-real gaps found so far

1. **Fingers.** The real hand has soft fin-ray fingers, while the sim has the standard rigid ones. The fin-ray fingers wrap the cube, so `gripper_width` reads ~0 while the cube is held (a rigid finger would stop at 0.04). The fingers are also longer: during the demo the standard TCP stayed ≥ 10 cm above the case top. Consequences:
   - `MujocoRobot.close_gripper()` reports a grasp when the fingers stop before closing; on the real robot this test would say "missed". `FrankaRobot` needs another check (e.g. franky's `grasp()` result, or width < 0.08 after closing with force).
   - The policy's grasp height (TCP at the cube centre) would drive the real fingers into the case. It must use the real fingertip offset; ~0.085 m below the standard TCP is an estimate from the demo.
2. **Gripper orientation.** The demo grasps with the gripper tilted 12–18°; the policy keeps it vertical. Both reach the far-edge pick in sim.
3. **Platform.** It is a Clearpath mobile base. Its footprint in the sim is a placeholder, and if the base moves between sessions, the table position changes.

## Still to measure or confirm

- Case position relative to the robot base: distance from the base centre to the near edge (estimated 0.30 m), and how the 78 cm side is centred left/right (estimated centred on y = 0).
- That the arm's mounting face is the top of the 30 cm platform (so the case top really is +3 cm).
- Fin-ray finger length and width, ideally the CAD/STL files, so they can be modelled.
- Cube mass and material.

## Before going to hardware

1. Fill in the items above at the top of `scene.py`.
2. Implement `FrankaRobot` in `robot.py` (franky / libfranka), with a grasp check that works for the fin-ray fingers.
3. Run the same `pick_and_place()` on the robot, slowly, with someone at the stop button.
4. Log every change needed on the real robot: that is the experiment's result.
