"""
    @Description: The robot interface the policy talks to, and its backends.

                  Robot          - the commands a policy may use (abstract).
                  MujocoRobot    - backend that executes them in simulation.
                  FrankaRobot    - placeholder for the real FR3 backend (to be written
                                   against franky / libfranka once we have lab access).

                  Swapping MujocoRobot for FrankaRobot is the only change needed to run
                  the same policy on hardware. Poses are TCP positions in the robot base
                  frame (m) plus a yaw angle about the vertical axis (rad); the gripper
                  always points straight down.
"""

from abc import ABC, abstractmethod

import mujoco
import numpy as np

import scene


class Robot(ABC):
    @abstractmethod
    def move_to(self, pos, yaw: float = 0.0, speed: float = 0.15) -> bool:
        """Move the TCP in a straight line to pos with gripper yaw. speed in m/s."""

    @abstractmethod
    def open_gripper(self) -> None: ...

    @abstractmethod
    def close_gripper(self) -> bool:
        """Close the gripper; return True if it stopped on an object (something grasped)."""

    @abstractmethod
    def get_object_pose(self, name: str) -> tuple[np.ndarray, float]:
        """Object position (m) and yaw (rad) in the robot base frame."""

    @abstractmethod
    def tcp_position(self) -> np.ndarray: ...


# ---------------------------------------------------------------------------------------
class MujocoRobot(Robot):
    IK_DAMPING = 0.02
    IK_TOL = 1e-4
    IK_ITERS = 200
    WAYPOINT_SPACING = 0.01  # m, Cartesian path resolution
    GRIPPER_TIME = 0.8       # s, time allowed for opening/closing

    def __init__(self, model, data, viewer=None):
        self.m, self.d, self.viewer = model, data, viewer
        self.arm_qadr = np.array([model.jnt_qposadr[model.joint(j).id] for j in scene.ARM_JOINTS])
        self.arm_dadr = np.array([model.jnt_dofadr[model.joint(j).id] for j in scene.ARM_JOINTS])
        self.arm_act = np.array([model.actuator(a).id for a in scene.ARM_ACTUATORS])
        self.grip_act = model.actuator(scene.GRIPPER_ACTUATOR).id
        jids = [model.joint(j).id for j in scene.ARM_JOINTS]
        self.lo = model.jnt_range[jids, 0] + 1e-3
        self.hi = model.jnt_range[jids, 1] - 1e-3
        self.tcp_id = model.site("tcp").id
        self.scratch = mujoco.MjData(model)
        # Gripper-down orientation = TCP orientation at the home pose (yaw 0).
        self.scratch.qpos[self.arm_qadr] = scene.HOME_Q
        mujoco.mj_kinematics(model, self.scratch)
        self.R_down = self.scratch.site_xmat[self.tcp_id].reshape(3, 3).copy()

    # --- simulation stepping ----------------------------------------------------------
    def running(self) -> bool:
        return self.viewer is None or self.viewer.is_running()

    def step(self, n: int = 1) -> None:
        for _ in range(n):
            mujoco.mj_step(self.m, self.d)
            if self.viewer is not None:
                self.viewer.sync()  # the runner throttles to real time

    # --- kinematics -------------------------------------------------------------------
    def _target_rot(self, yaw: float) -> np.ndarray:
        c, s = np.cos(yaw), np.sin(yaw)
        return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]) @ self.R_down

    def solve_ik(self, pos, yaw, q0) -> tuple[np.ndarray, float]:
        """6-DoF damped-least-squares IK for the TCP site. Returns (q, position error)."""
        d, R_t = self.scratch, self._target_rot(yaw)
        q = q0.copy()
        jacp, jacr = np.zeros((3, self.m.nv)), np.zeros((3, self.m.nv))
        for _ in range(self.IK_ITERS):
            d.qpos[self.arm_qadr] = q
            mujoco.mj_kinematics(self.m, d)
            mujoco.mj_comPos(self.m, d)
            p = d.site_xpos[self.tcp_id]
            R = d.site_xmat[self.tcp_id].reshape(3, 3)
            e_pos = pos - p
            e_rot = 0.5 * sum(np.cross(R[:, i], R_t[:, i]) for i in range(3))
            if np.linalg.norm(e_pos) < self.IK_TOL and np.linalg.norm(e_rot) < 1e-3:
                break
            mujoco.mj_jacSite(self.m, d, jacp, jacr, self.tcp_id)
            J = np.vstack([jacp[:, self.arm_dadr], jacr[:, self.arm_dadr]])
            e = np.concatenate([e_pos, e_rot])
            dq = J.T @ np.linalg.solve(J @ J.T + self.IK_DAMPING**2 * np.eye(6), e)
            # small pull toward home in the null space keeps the elbow sensible
            null = (np.eye(7) - np.linalg.pinv(J) @ J) @ (0.05 * (scene.HOME_Q - q))
            q = np.clip(q + dq + null, self.lo, self.hi)
        d.qpos[self.arm_qadr] = q
        mujoco.mj_kinematics(self.m, d)
        return q, float(np.linalg.norm(pos - d.site_xpos[self.tcp_id]))

    def tcp_position(self) -> np.ndarray:
        return self.d.site_xpos[self.tcp_id].copy()

    def _tcp_yaw(self) -> float:
        R = self.d.site_xmat[self.tcp_id].reshape(3, 3) @ self.R_down.T
        return float(np.arctan2(R[1, 0], R[0, 0]))

    # --- Robot interface --------------------------------------------------------------
    def move_to(self, pos, yaw: float = 0.0, speed: float = 0.15) -> bool:
        pos = np.asarray(pos, float)
        start, yaw0 = self.tcp_position(), self._tcp_yaw()
        dist = np.linalg.norm(pos - start)
        n_wp = max(2, int(np.ceil(dist / self.WAYPOINT_SPACING)) + 1)
        # Cosine-eased straight line in Cartesian space, IK at each waypoint.
        q = self.d.ctrl[self.arm_act].copy()
        path = [q]
        for k in range(1, n_wp):
            s = (1 - np.cos(np.pi * k / (n_wp - 1))) / 2
            q, err = self.solve_ik(start + s * (pos - start), yaw0 + s * (yaw - yaw0), q)
            path.append(q)
        if err > 2e-3:
            print(f"    IK could not reach {np.round(pos, 3)} (miss {err * 1e3:.1f} mm)")
            return False
        duration = max(0.5, dist / speed, abs(yaw - yaw0) / 1.0)
        n_steps = int(duration / self.m.opt.timestep)
        path = np.array(path)
        for i in range(1, n_steps + 1):
            if not self.running():
                return False
            u = i / n_steps * (len(path) - 1)
            k = min(int(u), len(path) - 2)
            self.d.ctrl[self.arm_act] = path[k] + (u - k) * (path[k + 1] - path[k])
            self.step()
        self.step(int(0.3 / self.m.opt.timestep))  # settle
        return True

    def _gripper(self, ctrl: float) -> None:
        self.d.ctrl[self.grip_act] = ctrl
        self.step(int(self.GRIPPER_TIME / self.m.opt.timestep))

    def open_gripper(self) -> None:
        self._gripper(255)

    def close_gripper(self) -> bool:
        self._gripper(0)
        width = self.d.joint("hand_finger_joint1").qpos[0] + self.d.joint("hand_finger_joint2").qpos[0]
        return width > 0.005  # fingers stopped before closing fully -> holding something

    def get_object_pose(self, name: str) -> tuple[np.ndarray, float]:
        # Sim: ground truth. Real robot: camera / marker detection or measured position.
        b = self.d.body(name)
        w, x, y, z = b.xquat
        yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
        return b.xpos.copy(), float(yaw)


# ---------------------------------------------------------------------------------------
class FrankaRobot(Robot):
    """Real FR3 backend. Not implemented yet: needs lab access and FCI enabled.

    Plan: franky (`pip install franky-control`) on the real-time PC.
      move_to       -> franky CartesianMotion(Affine(pos, quat)) with velocity scaling
      open/close    -> franky Gripper.move(0.08) / Gripper.grasp(0.0, speed, force)
      get_object_pose -> measured fixed positions first, then camera/AprilTag detection
    """

    def __init__(self, ip: str):
        raise NotImplementedError("Real FR3 backend comes after the first lab visit.")

    move_to = open_gripper = close_gripper = get_object_pose = tcp_position = None
