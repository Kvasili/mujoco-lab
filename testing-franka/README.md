# testing-franka

A MuJoCo simulation of the lab's Franka Research 3 (FR3) arm picking up a 4 cm cube from the black case in front of it and placing it somewhere else. Start and end positions are defined as **scenarios**, in centimetres on the case top, so the same numbers can be marked on the real case and later run on the real arm.

For the technical details (recorded demo, sim-to-real gaps, open measurements) see [NOTES.md](NOTES.md).

## 1. Install

You need conda (Miniconda is enough) and the MuJoCo Menagerie robot models.

1. Create the Python environment, once. From the repository root (`mujoco-lab/`):
   ```
   conda create -n claude-work --override-channels -c conda-forge python=3.11 pip
   conda activate claude-work
   pip install -r requirements.txt
   ```
   This installs `mujoco` 3.17.0, `numpy`, `matplotlib` and the rest at the versions used for this project.

2. The robot models must be at `mujoco-lab/mujoco_menagerie/`. If that folder is missing:
   ```
   git clone https://github.com/google-deepmind/mujoco_menagerie.git
   ```

3. In every new terminal:
   ```
   conda activate claude-work
   cd mujoco-lab/testing-franka
   ```
   Run all commands from inside `testing-franka/`.

**macOS:** commands that open the 3D viewer must use `mjpython` instead of `python` (it's installed with `mujoco`). Commands with `--no-viewer` work with plain `python`.

## 2. Run the scenarios

Four scenarios are included. Positions are in table centimetres (see section 3):

| Scenario | Cube start | Cube target | What it tests |
|---|---|---|---|
| `s1_demo` | (43, 40) | (6, 38) | Same as the recorded lab demo: far edge to near the robot |
| `s2_lateral` | (20, 65) | (20, 13) | Sideways move across the robot's front |
| `s3_near_to_far` | (8, 55) | (38, 55) | Near the robot to the far side |
| `s4_diagonal_rotated` | (36, 12), cube turned 30° | (10, 66) | Long diagonal; the gripper must turn to grasp |

Commands:

```
python run_experiment.py --list-scenarios                  # show all scenarios
mjpython run_experiment.py --scenario s1                   # watch scenario 1 in the 3D viewer
mjpython run_experiment.py --scenario s4                   # a scenario can be named by its prefix (s1..s4)
python run_experiment.py --scenario s2 --no-viewer         # run without the viewer, results only
python run_experiment.py --scenario s3 --no-viewer --trials 20 --randomize   # robustness test
```

- `--trials N` repeats the scenario N times.
- `--randomize` moves the cube's start by up to ±2 cm and turns it by up to ±30° on each trial, to imitate placement errors on the real case.
- Without `--scenario`, the default is used: the `SCENARIO` variable near the top of `run_experiment.py` (currently `"s1_demo"`).
- At the end you get a table with the placement error of each trial and the success rate. A trial counts as a success if the cube ends up on the case within 2 cm of the target.

**Make your own scenario:** copy a file in `scenarios/`, for example `s1_demo.json` to `s5_mine.json`, and change the numbers:

```json
{
  "name": "s5_mine",
  "description": "What this scenario tests.",
  "frame": "table",
  "units": "cm",
  "start":  {"x": 30.0, "y": 20.0, "yaw_deg": 0.0},
  "target": {"x": 10.0, "y": 50.0}
}
```

Then run it with `--scenario s5`, and redraw the map with `python make_table_map.py`. Keep positions at least 4 cm inside the case edges and out of the hatched (unreachable) far corners. The script refuses positions too close to the edges.

## 3. Check the coordinate system against the map

### Reading the map

[`scenarios/table_map.png`](scenarios/table_map.png) shows the case top from above, with the robot at the bottom:

![table map](scenarios/table_map.png)

- **Table coordinates (red arrows, cm):** origin (0, 0) is the case's **near-right corner**, the corner closest to the robot on the robot's right. **x** runs away from the robot (0 to 47 cm), **y** runs to the robot's left (0 to 78 cm).
- **Robot coordinates (black arrows, m):** origin (0, 0, 0) is the centre of the bottom of the robot base, 30 cm above the floor. **x** points forward toward the case, **y** to the robot's left, **z** up. The robot reports and accepts all positions in this frame.
- The two are parallel, so converting is a shift. With the current layout values:
  - x_robot = x_table / 100 + 0.30 m
  - y_robot = y_table / 100 − 0.39 m
  - the case top is at z_robot = +0.03 m

  To convert any point: `python -c "import scene; print(scene.table_to_base(47, 39))"`.
- Squares are cube start positions (turned if the cube starts rotated), rings are targets, and hatching marks where the arm can't reach with the gripper pointing down.

### Check in the simulation

1. Run `python run_experiment.py --scenario s1 --no-viewer`. The first lines print each position in both systems, for example `start (43.0, 40.0) cm on the table = [0.73 0.01] m in the base frame`. They must match the map and the formula above.
2. Run `mjpython run_experiment.py --scenario s1`. In the viewer, the cube should start where the map's S1 square is (far side, on the robot's centre line), and the green pad should be where the S1 ring is (near the robot).

### Check on the real case

The layout values are estimates from the 2026-12-08 recording (about ±1.5 cm), so check them on the real setup before running anything on the arm:

1. Mark three reference points on the case top with a tape measure, from the near-right corner:

   | Point | Table (cm) | Robot should report x, y (m) |
   |---|---|---|
   | A: near-right corner | (0, 0) | (0.300, −0.390) |
   | B: near-left corner | (0, 78) | (0.300, +0.390) |
   | C: middle of the far edge | (47, 39) | (0.770, 0.000) |

   Don't use the far corners: the arm can't reach them with the gripper pointing down.
2. Move the arm to the ready pose (joints 0, −45, 0, −135, 0, 90, 45 degrees), with someone at the stop button.
3. Close the gripper, then switch to hand-guiding and bring the fingertips down onto point A, keeping the gripper pointing straight down.
4. Read the end-effector position the robot reports (shown in Desk, or `O_T_EE` from franky/libfranka) and write down x, y and z. Repeat for B and C.
5. Compare with the table:
   - **x and y within about 1 cm** of the expected values: the map is correct and the scenarios can be used as they are.
   - **Larger differences:** send the three readings to update the layout in `scene.py`. The case position and any rotation are computed from them; the map and all scenarios then update automatically, and the marks on the case stay the same.
   - **z** will read about 11–12 cm rather than 3 cm. That's expected: the robot reports the position of the standard fingertips, and the lab's soft fingers are longer. The difference (reading − 0.03 m) measures the extra finger length, which also goes into `scene.py`.

## Files

| File | What it does |
|---|---|
| `run_experiment.py` | Runs a scenario in the simulation and reports the results |
| `scenarios/*.json` | The scenarios: cube start and target in table centimetres |
| `scenarios/table_map.png` | The map, drawn by `make_table_map.py` |
| `scene.py` | The simulated lab: arm, gripper, platform, case, cube. Layout values are at the top |
| `scenario.py` | Loads and checks the scenario files |
| `policy.py` | The pick-and-place steps; the same code is meant to run on the real arm |
| `robot.py` | Robot interface: simulation backend now, real FR3 backend later |
| `replay_states.py` | Replays the recorded lab demo in the simulation (`mjpython replay_states.py`) |
| `NOTES.md` | Technical notes: recorded demo, sim-to-real gaps, open measurements |
