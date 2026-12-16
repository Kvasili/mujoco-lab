# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Overview
A MuJoCo workspace for physics simulation and robot experiments in Python. It started as a learning sandbox; the real lab experiments (testing-ur3e, testing-franka) now live in their own sibling folders and repos. `mujoco_menagerie/` is a git-ignored clone of Google DeepMind's MuJoCo Menagerie (ready-made robot MJCF models). Treat it as read-only reference assets and don't edit it. Scripts locate it relative to their own file, so it must stay at the repo root. The sibling project `../testing-franka` also reads it from here (`../mujoco-lab/mujoco_menagerie`), so don't move or rename it.

| Path | What it is |
|---|---|
| `pendulum.py` | First learning script: a pendulum built from an inline MJCF string. |
| `arm_viewer.py` | Menagerie Franka Panda: prints joints and limits, sweeps each joint. Also exports shared helpers (`SCENE_PATH`, `TCP_OFFSET`, `Stepper`, `reset_home`). |
| `arm_ik.py` | Damped-least-squares IK for the Panda, including unreachable-target handling. Imports from `arm_viewer.py`. |
| `tests/` | pytest checks for `arm_ik.py`. |
| `../testing-franka/` | **Moved out on 2026-12-15** to `~/Documents/postdoc/Claude_tutorial/testing-franka` (own public repo github.com/Kvasili/testing-franka, with its own `CLAUDE.md` and `HANDOFF.md`). Work on it from that folder. It reads Menagerie from this repo's `mujoco_menagerie/`. |
| `../testing-ur3e/` | **Moved out on 2026-12-15** to `~/Documents/postdoc/Claude_tutorial/testing-ur3e` (its own public repo, with its own `CLAUDE.md` and `HANDOFF.md`). Work on it from that folder, not from here. |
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
- `python -m pytest` from the repo root: 14 checks, about 1 s (`pytest.ini` sets `pythonpath = .` and `testpaths = tests`).
- `python arm_ik.py --no-viewer`, `python arm_viewer.py --no-viewer`: headless demos.
- `python pendulum.py --no-viewer` still opens a blocking matplotlib window via `plt.show()`, so automated runs need `MPLBACKEND=Agg`.
- `python star_cell/build_scene.py --check` compiles the workcell and lists actuators; `--render <png>` renders offscreen.

## pendulum.py structure
- The model is defined inline as an MJCF string (`PENDULUM_XML`) built with an f-string. Literal `{`/`}` in the XML must be doubled.
- Initial state lives in a `<keyframe name="start">`. `reset()` loads it with `mj_resetDataKeyframe` + `mj_forward`. The offline simulation and the viewer both start from this keyframe.
- `run_viewer()` uses `mujoco.viewer.launch_passive` with a manual real-time step loop. The viewer's built-in Reset zeroes `qpos`, so the loop detects a backward jump in time and re-applies the keyframe instead.
- The world-attached `support` geom has collisions disabled (`contype/conaffinity=0`). World geoms aren't parent-filtered, so with collisions on it would hit the rod.
