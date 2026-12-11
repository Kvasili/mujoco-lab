# mujoco-lab

A MuJoCo sandbox for learning physics simulation in Python, with a Franka Panda arm from MuJoCo Menagerie.

## Setup

Open Terminal, activate the environment, and go to the project folder:

```bash
conda activate claude-work
cd ~/Documents/postdoc/Claude_tutorial/mujoco-lab
```

To create the `claude-work` environment on a new machine, see the header of `environment.yml`.

Run every command below from this folder. On macOS, commands that open the interactive viewer use `mjpython` (installed with `mujoco`) instead of `python`; plain `python` gives an error when the viewer starts. Headless (`--no-viewer`) runs work with `python`. The scripts load the robot model from `mujoco_menagerie/franka_emika_panda/scene.xml`, so `mujoco_menagerie/` must stay inside it.

If you see `ModuleNotFoundError: No module named 'mujoco'`, the `claude-work` environment isn't active.

## Run the tests

There are 14 checks, and they take about 2 seconds:

```bash
python -m pytest
```

Use `-v` to list each check by name:

```bash
python -m pytest -v
```

The checks cover:

- Reachable targets end within 1 mm.
- Unreachable targets report a real closest approach.
- IK solutions stay inside joint limits.
- The solver doesn't modify the live simulation.
- Gravity compensation is active.

## Arm IK demo (`arm_ik.py`)

Moves the end effector to three Cartesian targets with damped-least-squares inverse kinematics. For each target it prints:

- the final position error
- the joint angles against their limits

It ends with a summary table. The third target is out of reach on purpose, so it reports the closest point the arm can reach.

With the viewer (a red sphere marks each target; close the window to finish):

```bash
mjpython arm_ik.py
```

Headless, prints results only:

```bash
python arm_ik.py --no-viewer
```

## Joint sweep (`arm_viewer.py`)

Prints the Panda's joints and their limits, then sweeps each arm joint through its range, one joint at a time:

```bash
mjpython arm_viewer.py
```

```bash
python arm_viewer.py --no-viewer
```

## Pendulum (`pendulum.py`)

Simulates a pendulum, saves `pendulum_angle.png`, then opens the viewer:

```bash
mjpython pendulum.py
```
