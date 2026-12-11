"""
    @Description: Builds the MuJoCo scene for the first FR3 transfer experiment:
                  a Franka Research 3 arm (Menagerie `franka_fr3`) with a Franka Hand
                  (Menagerie Panda `hand.xml`) attached to its flange, mounted on a
                  table, plus one block to pick and a target pad to place it on.

                  World frame = FR3 base frame ("O" frame in libfranka): origin at the
                  centre of the base's mounting face (where it bolts onto the platform),
                  z up along joint 1, x pointing forward, y to the robot's left. The
                  logged `base_T_ee` in videos/.../states.csv is the TCP in this frame.

                  Layout from the 2026-12-08 lab visit (measurements, Scaniverse scans,
                  wrist-camera video and the recorded TCP trajectory): the arm sits on a
                  30 cm platform (top = z 0, floor = z -0.30) facing a 47 x 78 cm case
                  that is 33 cm tall, so the case top is at z +0.03. The case's 47 cm side
                  runs along x (near edge ~0.30 m, far edge ~0.77 m), its 78 cm side along
                  y, roughly centred on y = 0. Every number that must match the real lab
                  is collected at the top of this file.
"""

from pathlib import Path

import mujoco
import numpy as np

MENAGERIE = Path(__file__).resolve().parent.parent / "mujoco_menagerie"
FR3_XML = MENAGERIE / "franka_fr3" / "fr3.xml"
HAND_XML = MENAGERIE / "franka_emika_panda" / "hand.xml"

# --- Lab layout (2026-12-08). [measured] = tape/scan, [estimated] = inferred, verify ---
PLATFORM_HEIGHT = 0.30           # m [measured] floor -> arm mounting face (Clearpath base)
PLATFORM_SIZE = (0.25, 0.25)     # m [estimated] half-extents of the platform footprint
PLATFORM_CENTER = (-0.05, 0.0)   # m [estimated]
TABLE_HEIGHT = 0.33              # m [measured] floor -> case top
TABLE_TOP_Z = TABLE_HEIGHT - PLATFORM_HEIGHT  # = +0.03 m in the base frame
TABLE_SIZE = (0.235, 0.39)       # m [measured] half-extents: 47 cm along x, 78 cm along y
TABLE_CENTER = (0.535, 0.0)      # m [estimated] from video + trajectory: x spans ~0.30-0.77
BLOCK_HALF = 0.02                # m [measured] 4 cm cube
BLOCK_MASS = 0.05                # kg [estimated] small plastic cube, weigh it
BLOCK_START = (0.73, 0.01)       # m [estimated] cube centre at the recorded grasp
PLACE_TARGET = (0.36, -0.01)     # m [estimated] cube centre at the recorded release
FRICTION = (1.0, 0.005, 0.0001)  # sliding, torsional, rolling
HAND_YAW = -np.pi / 4            # rad [verified] logged base_T_ee matches FK exactly
TCP_OFFSET = 0.1034              # m [verified] flange -> standard fingertip centre
# The real hand has soft fin-ray fingers, not the standard ones modelled here: they wrap
# around the cube (gripper width reads ~0 while holding it) and reach further below the
# TCP. See README "Sim-to-real gaps".
# -------------------------------------------------------------------------------------

# --- Table frame --------------------------------------------------------------------
# Scenarios give positions on the case top in centimetres, measured from its near-right
# corner (the corner closest to the robot, on the robot's right). The table axes are
# parallel to the base axes: table x runs away from the robot (0-47 cm), table y runs to
# the robot's left (0-78 cm). Converting is a pure shift by TABLE_ORIGIN. If the case is
# found to be rotated relative to the robot, add the rotation here and nowhere else.
TABLE_ORIGIN = (TABLE_CENTER[0] - TABLE_SIZE[0], TABLE_CENTER[1] - TABLE_SIZE[1])  # m, base frame


def table_to_base(x_cm: float, y_cm: float) -> np.ndarray:
    """Table-frame point (cm) -> base-frame x, y (m)."""
    return np.array([TABLE_ORIGIN[0] + x_cm / 100, TABLE_ORIGIN[1] + y_cm / 100])


def base_to_table(x: float, y: float) -> np.ndarray:
    """Base-frame x, y (m) -> table-frame point (cm)."""
    return np.array([(x - TABLE_ORIGIN[0]) * 100, (y - TABLE_ORIGIN[1]) * 100])


ARM_JOINTS = [f"fr3_joint{i}" for i in range(1, 8)]
ARM_ACTUATORS = [f"fr3_joint{i}" for i in range(1, 8)]
GRIPPER_ACTUATOR = "hand_actuator8"
# Franka's standard "ready" pose, which is also where the recorded demo starts. At this
# pose the TCP points straight down with the fingers opening along y, i.e. yaw 0.
HOME_Q = np.array([0.0, -np.pi / 4, 0.0, -3 * np.pi / 4, 0.0, np.pi / 2, np.pi / 4])


def build_spec(place_xy=PLACE_TARGET) -> mujoco.MjSpec:
    spec = mujoco.MjSpec.from_file(str(FR3_XML))
    for key in list(spec.keys):  # fr3.xml home key has the wrong qpos size once we add the block
        spec.delete(key)
    spec.option.timestep = 0.002
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    spec.option.impratio = 10  # stiffer friction, better grasps

    # Attach the hand to the flange, rotated -45 deg about the flange axis.
    hand_spec = mujoco.MjSpec.from_file(str(HAND_XML))
    hand_body = hand_spec.body("hand")
    hand_body.quat = [1, 0, 0, 0]
    site = spec.site("attachment_site")
    site.quat = [np.cos(HAND_YAW / 2), 0, 0, np.sin(HAND_YAW / 2)]
    site.attach_body(hand_body, "hand_", "")

    # TCP site between the fingertips: this is what IK and the policy control.
    spec.body("hand_hand").add_site(name="tcp", pos=[0, 0, TCP_OFFSET], size=[0.005] * 3,
                                    rgba=[1, 0, 0, 0.5], group=1)

    # The real FR3 compensates gravity in firmware.
    for body in spec.bodies:
        if body.name.startswith(("fr3_link", "hand_")):
            body.gravcomp = 1.0

    wb = spec.worldbody
    spec.add_texture(name="grid", type=mujoco.mjtTexture.mjTEXTURE_2D,
                     builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER, rgb1=[.2, .3, .4], rgb2=[.1, .2, .3],
                     width=300, height=300)
    spec.add_material(name="grid", textures=["", "grid"], texrepeat=[5, 5], texuniform=True)
    wb.add_light(pos=[0, 0, 2], dir=[0, 0, -1], type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL)
    wb.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0, 0, 0.05],
                pos=[0, 0, -PLATFORM_HEIGHT], material="grid")

    # Mobile-base platform under the arm (footprint is a placeholder).
    wb.add_geom(name="platform", type=mujoco.mjtGeom.mjGEOM_BOX,
                size=[PLATFORM_SIZE[0], PLATFORM_SIZE[1], PLATFORM_HEIGHT / 2],
                pos=[PLATFORM_CENTER[0], PLATFORM_CENTER[1], -PLATFORM_HEIGHT / 2],
                rgba=[0.15, 0.15, 0.15, 1])

    # The "table" is a closed flight case standing on the floor.
    wb.add_geom(name="table", type=mujoco.mjtGeom.mjGEOM_BOX,
                size=[TABLE_SIZE[0], TABLE_SIZE[1], TABLE_HEIGHT / 2],
                pos=[TABLE_CENTER[0], TABLE_CENTER[1], TABLE_TOP_Z - TABLE_HEIGHT / 2],
                rgba=[0.12, 0.12, 0.13, 1], friction=FRICTION)

    # Target pad: visual only, 1 mm tall, no collisions.
    wb.add_geom(name="place_pad", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.03, 0.03, 0.0005],
                pos=[place_xy[0], place_xy[1], TABLE_TOP_Z + 0.0005],
                rgba=[0.2, 0.8, 0.2, 0.6], contype=0, conaffinity=0)

    block = wb.add_body(name="block", pos=[BLOCK_START[0], BLOCK_START[1], TABLE_TOP_Z + BLOCK_HALF])
    block.add_freejoint(name="block_joint")
    block.add_geom(name="block_geom", type=mujoco.mjtGeom.mjGEOM_BOX, size=[BLOCK_HALF] * 3,
                   mass=BLOCK_MASS, rgba=[0.85, 0.2, 0.2, 1], friction=FRICTION)
    return spec


def build_model(place_xy=PLACE_TARGET) -> mujoco.MjModel:
    """place_xy: where to draw the green target pad (base frame, m)."""
    return build_spec(place_xy).compile()


def reset(model: mujoco.MjModel, data: mujoco.MjData, block_xy=BLOCK_START, block_yaw=0.0) -> None:
    """Arm at home, gripper open, block resting at block_xy with yaw block_yaw."""
    mujoco.mj_resetData(model, data)
    for name, q in zip(ARM_JOINTS, HOME_Q):
        data.joint(name).qpos = q
    data.ctrl[[model.actuator(a).id for a in ARM_ACTUATORS]] = HOME_Q
    data.ctrl[model.actuator(GRIPPER_ACTUATOR).id] = 255  # open
    for f in ("hand_finger_joint1", "hand_finger_joint2"):
        data.joint(f).qpos = 0.04
    data.joint("block_joint").qpos = [block_xy[0], block_xy[1], TABLE_TOP_Z + BLOCK_HALF,
                                      np.cos(block_yaw / 2), 0, 0, np.sin(block_yaw / 2)]
    mujoco.mj_forward(model, data)
