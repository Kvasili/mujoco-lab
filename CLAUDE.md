# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Overview
A MuJoCo workspace for physics simulation and robot experiments in Python. It started as a learning sandbox and now also holds real lab work (sim-to-real experiments). `mujoco_menagerie/` is a git-ignored clone of Google DeepMind's MuJoCo Menagerie (ready-made robot MJCF models). Treat it as read-only reference assets and don't edit it. Scripts locate it relative to their own file, so it must stay at the repo root.

| Path | What it is |
|---|---|
| `pendulum.py` | First learning script: a pendulum built from an inline MJCF string. |
| `arm_viewer.py` | Menagerie Franka Panda: prints joints and limits, sweeps each joint. Also exports shared helpers (`SCENE_PATH`, `TCP_OFFSET`, `Stepper`, `reset_home`). |
| `arm_ik.py` | Damped-least-squares IK for the Panda, including unreachable-target handling. Imports from `arm_viewer.py`. |
| `tests/` | pytest checks for `arm_ik.py`. |
| `testing-franka/` | **Active experiment.** First FR3 sim-to-real pick-and-place. Has its own `README.md`; see the section below. |
| `star_cell/` | Hamilton STAR + UR arm workcell model built with `MjSpec`. Has its own `README.md` listing known simplifications. |

## Environment
- **Main workstation: macOS on Apple Silicon** (zsh, miniconda at `~/miniconda3`). The project was moved here from a Windows machine; the docs have been converted to macOS paths. Use forward-slash paths and macOS commands in anything new.
- Conda env **`claude-work`** (Python 3.11). Packages are pinned in `requirements.txt` (frozen from the old workstation; key pins: `mujoco==3.17.0`, `numpy==2.4.6`, `matplotlib==3.11.2`).
- Create it with conda-forge, because the Anaconda `defaults` channel ToS isn't accepted on this machine and `conda env create -f environment.yml` is blocked by that check:
  ```
  conda create -n claude-work --override-channels -c conda-forge python=3.11 pip
  conda activate claude-work
  pip install -r requirements.txt
  ```
  `environment.yml` is the macOS spec (see its header). `environment-windows.yml` is the original Windows export, kept for reference only.
- Don't accept Anaconda's ToS or edit `~/.condarc` without asking the user.
- When running commands non-interactively, use the env's interpreter directly: `~/miniconda3/envs/claude-work/bin/python`.

## Commands
- **Viewer on macOS:** any script that opens the interactive viewer (`mujoco.viewer.launch_passive`) must be started with `mjpython` instead of `python` (it's in the env's `bin/`). Headless (`--no-viewer`) runs work with plain `python`.
- `python -m pytest` from the repo root: 14 checks, about 2 s (`pytest.ini` sets `pythonpath = .` and `testpaths = tests`).
- `python arm_ik.py --no-viewer`, `python arm_viewer.py --no-viewer`: headless demos.
- `python pendulum.py --no-viewer` still opens a blocking matplotlib window via `plt.show()`, so automated runs need `MPLBACKEND=Agg`.
- `python star_cell/build_scene.py --check` compiles the workcell and lists actuators; `--render <png>` renders offscreen.
- testing-franka must be run from inside its folder (its modules import each other as `import scene`):
  ```
  cd testing-franka
  python run_experiment.py --no-viewer --trials 20 --randomize
  mjpython run_experiment.py        # one trial in the viewer
  ```

## testing-franka structure
- `scene.py` builds the model with `MjSpec`: Menagerie `franka_fr3/fr3.xml` plus the Panda `hand.xml` attached to the flange at `HAND_YAW` (−45°), a `tcp` site at `TCP_OFFSET`, platform, table (a flight case), block and a visual-only target pad. The robot base frame (libfranka "O" frame, origin at the bottom of the base) is the world frame; the table top is at `TABLE_TOP_Z` (+0.03 m), not 0, so heights must be offset by it. All lab values are grouped at the top of the file, marked measured / estimated / verified; keep new ones there. `HOME_Q` is Franka's standard ready pose, which is where real recordings start and which defines yaw 0. The FR3 keyframes are deleted because the extra block freejoint changes `qpos` size. Arm and hand bodies have `gravcomp = 1` to mimic the FR3 firmware.
- `robot.py`: abstract `Robot` interface (`move_to`, `open_gripper`, `close_gripper`, `get_object_pose`, `tcp_position`). `MujocoRobot` implements it (6-DoF DLS IK on a scratch `MjData`, cosine-eased straight-line Cartesian moves). `FrankaRobot` is a placeholder for the real arm (planned: franky / libfranka).
- `policy.py`: `pick_and_place()` uses only the `Robot` interface, so the same code must run in sim and on hardware. Don't put MuJoCo calls in the policy.
- `replay_states.py`: kinematic replay of a real recording (`videos/OneDrive_1_12-9-2026/states.csv`) in the sim scene, plus a table-clearance report. The log's `base_T_ee` is the TCP in the base frame and matches the sim FK exactly.
- `videos/` holds raw lab data (~96 MB). The Scaniverse `.obj` headers contain GPS coordinates. Don't commit or publish it without asking.
- The real hand has soft fin-ray fingers (not modelled): `gripper_width` reads ~0 while holding the cube, and the fingertips reach ~8.5 cm (estimate) below the standard TCP. See `testing-franka/NOTES.md` "Sim-to-real gaps".
- Scenarios: `scenarios/*.json` hold cube start/target in the TABLE frame (cm from the case's near-right corner, axes parallel to the base frame); `scenario.py` loads and validates them, `scene.table_to_base()` converts. `run_experiment.py --scenario <name|prefix|path>` (default: its `SCENARIO` variable). `make_table_map.py` redraws `scenarios/table_map.png` from the same files and constants; rerun it after changing scenarios or the layout.
- `run_experiment.py`: N trials, success = block resting on the table within 2 cm of the target; `--randomize` perturbs the block start by ±2 cm and ±30° yaw.

## pendulum.py structure
- The model is defined inline as an MJCF string (`PENDULUM_XML`) built with an f-string. Literal `{`/`}` in the XML must be doubled.
- Initial state lives in a `<keyframe name="start">`. `reset()` loads it with `mj_resetDataKeyframe` + `mj_forward`. The offline simulation and the viewer both start from this keyframe.
- `run_viewer()` uses `mujoco.viewer.launch_passive` with a manual real-time step loop. The viewer's built-in Reset zeroes `qpos`, so the loop detects a backward jump in time and re-applies the keyframe instead.
- The world-attached `support` geom has collisions disabled (`contype/conaffinity=0`). World geoms aren't parent-filtered, so with collisions on it would hit the rod.
