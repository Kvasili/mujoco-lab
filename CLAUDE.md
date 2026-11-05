# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Overview
A MuJoCo sandbox for learning and experimenting with physics simulation in Python. Right now it has one script, `pendulum.py`. `mujoco_menagerie/` is a git-ignored clone of Google DeepMind's MuJoCo Menagerie (ready-made robot MJCF models). Treat it as read-only reference assets and don't edit it.

## Environment
- Windows. Python is managed with conda (see `.vscode/settings.json`).
- Dependencies: `mujoco`, `numpy`, `matplotlib`. There's no requirements file, tests, or linter config yet.

## Commands
- `python pendulum.py`: simulates the pendulum, saves `pendulum_angle.png`, then opens the interactive MuJoCo viewer.
- `python pendulum.py --no-viewer`: runs headless. It still opens a blocking matplotlib window via `plt.show()`, so automated runs need a non-interactive backend, e.g. `MPLBACKEND=Agg python pendulum.py --no-viewer`.

## pendulum.py structure
- The model is defined inline as an MJCF string (`PENDULUM_XML`) built with an f-string. Literal `{`/`}` in the XML must be doubled.
- Initial state lives in a `<keyframe name="start">`. `reset()` loads it with `mj_resetDataKeyframe` + `mj_forward`. The offline simulation and the viewer both start from this keyframe.
- `simulate()` steps for `SIM_DURATION` seconds and records time and `qpos[0]`. `plot()` saves the figure.
- `run_viewer()` uses `mujoco.viewer.launch_passive` with a manual real-time step loop. The viewer's built-in Reset zeroes `qpos`, which would leave the pendulum hanging still, so the loop detects a backward jump in time and re-applies the keyframe instead.
- The world-attached `support` geom has collisions disabled (`contype/conaffinity=0`). World geoms aren't parent-filtered, so with collisions on it would hit the rod.
