"""
Kinematic surrogate of SurgicAI's SRC subtask envs (no AMBF, no ROS, numpy only).

Why it exists. One AMBF simulator runs one episode at a time, and every experiment arm
needs thousands of episodes. But the part of the simulator the agent interacts with is
small: SurgicAI's ``step`` integrates the *commanded* gripper pose
(``psm_goal_list += action * step_size``), and the observation, the reward and the
success test are computed from that commanded pose and from the needle pose. As long
as the gripper does not push the needle, the mid-level transition is therefore

    offset' = goal(needle) - (pose + clip(action))

The surrogate reproduces exactly that, with the needle held still, and exposes
SurgicAI's env interface, so ``SRCSim`` / ``SRCEnv`` (prompts, parsing, rewards,
metrics) run on it unchanged: ``SRCSim(env=SurrogateApproachEnv())``.

What is modelled, in SurgicAI's order of random draws, so that a seed gives the *same
episode* here and in AMBF:

* needle noise (x, y, yaw) -> needle pose in the world (`needle_pose`); the resting
  pose (height, small tilt) comes from a calibration recorded in AMBF;
* goal set: the grasp frames on the needle arc, lifted and re-oriented for the active
  arm, in the arm's base frame, as roll/pitch/yaw with SurgicAI's roll bound;
* the goal switch SurgicAI makes at the first step: ``reset`` reports the 30 deg grasp
  point, every ``step`` the one at the episode's random ``grasp_angle`` (5-20 deg);
* success: any of the 25 goals between 5 and 20 deg within the thresholds, jaw closed.

What is NOT modelled: contact (a gripper that pushes the needle moves the goal in AMBF),
the needle settling after a reset, inverse-kinematics limits. `scripts/surrogate_fidelity.py`
measures what that costs against recorded AMBF episodes.

`SyntheticReachEnv` drops the needle altogether and draws start pose and goal from wide
boxes: the domain-randomised training distribution.
"""

from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

NEEDLE_RADIUS = 0.01018          # m (SurgicAI NeedleKinematics_v2.Radius / 10)
LIFT_HEIGHT = 0.007              # m, grasp frame -> gripper frame
#: gripper-in-lift rotation for PSM2 (SurgicAI needle_goal_evaluator)
GRIPPER_IN_LIFT_PSM2 = np.array([[0.0, -1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, -1.0]])
RESET_GRASP_DEG = 30.0           # get_bm_pose(): the goal shown at reset
MULTIGOAL = (5.0, 20.0, 25)      # start, end, points (Approach_env.reset)

DEFAULT_CALIBRATION = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "surrogate_approach.json")


def rot_z(a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def rpy_from_matrix(m: np.ndarray) -> np.ndarray:
    """KDL's Rotation.GetRPY (R = Rz(yaw) Ry(pitch) Rx(roll))."""
    pitch = np.arctan2(-m[2, 0], np.hypot(m[0, 0], m[1, 0]))
    return np.array([np.arctan2(m[2, 1], m[2, 2]), pitch, np.arctan2(m[1, 0], m[0, 0])])


def frame_to_vec(T: np.ndarray) -> np.ndarray:
    """SurgicAI's Frame2Vec(bound=True): roll is reported in (-2 pi, 0]."""
    roll, pitch, yaw = rpy_from_matrix(T[:3, :3])
    if roll > 0.0:
        roll -= 2.0 * np.pi
    return np.array([T[0, 3], T[1, 3], T[2, 3], roll, pitch, yaw], dtype=np.float64)


def load_calibration(path: str = "") -> Dict[str, Any]:
    with open(path or DEFAULT_CALIBRATION) as f:
        cal = json.load(f)
    return {k: (np.asarray(v, dtype=np.float64) if isinstance(v, list) else v) for k, v in cal.items()}


class SurrogateApproachEnv:
    """SurgicAI's SRC_approach without the simulator (see module docstring)."""

    psm_idx = 2

    def __init__(self, calibration: Optional[Dict[str, Any]] = None, step_size: Optional[Sequence[float]] = None,
                 threshold: Sequence[float] = (0.5, np.deg2rad(30.0))):
        self.cal = calibration or load_calibration()
        self.step_size = None if step_size is None else np.asarray(step_size, dtype=np.float32)
        self.threshold_trans, self.threshold_angle = float(threshold[0]), float(threshold[1])
        self.random_range = np.asarray(self.cal["random_range"], dtype=np.float32)
        self.init_psm2 = np.asarray(self.cal["init_psm"], dtype=np.float32)
        self.psm_goal_list = [np.zeros(7, dtype=np.float32), self.init_psm2.copy()]
        self.goal_obs: Optional[np.ndarray] = None
        self.multigoal_obs: List[np.ndarray] = []
        self.grasp_angle = 0.0
        self.timestep = 0

    # -- geometry ------------------------------------------------------------

    def needle_pose(self, x: float, y: float, rz: float) -> np.ndarray:
        """Needle frame in the world after SurgicAI's needle_randomization(x, y, rz)."""
        T = np.eye(4)
        T[:3, :3] = rot_z(float(self.cal.get("needle_yaw_gain", 1.0)) * rz) @ self.cal["needle_R0"]
        T[:3, 3] = self.cal["needle_p0"] + self.cal["needle_p_gain"] @ np.array([x, y])
        return T

    def goal(self, needle_T_w: np.ndarray, grasp_deg: float) -> np.ndarray:
        """Gripper goal (x, y, z, roll, pitch, yaw, jaw) in the arm's base frame."""
        a = np.deg2rad(grasp_deg)
        grasp = np.eye(4)
        grasp[:3, :3] = rot_z(-a)
        grasp[:3, 3] = [-NEEDLE_RADIUS * np.cos(a), NEEDLE_RADIUS * np.sin(a), 0.0]
        lift = np.eye(4)
        lift[2, 3] = LIFT_HEIGHT
        lift[:3, :3] = GRIPPER_IN_LIFT_PSM2          # lift translation, then the gripper rotation
        T = self.cal["T_w_b"] @ needle_T_w @ grasp @ lift
        return np.append(frame_to_vec(T), 0.0).astype(np.float32)

    # -- SurgicAI env interface ------------------------------------------------

    def reset(self, **kwargs):
        r = self.random_range
        x = np.random.uniform(-r[0], r[0])
        y = np.random.uniform(-r[1], r[1])
        rz = np.random.uniform(-r[2], r[2])
        self.grasp_angle = float(np.random.uniform(5, 20))
        self.needle_T_w = self.needle_pose(x, y, rz)
        self.psm_goal_list[1] = self.init_psm2.copy()
        self.goal_obs = self.goal(self.needle_T_w, RESET_GRASP_DEG)
        self._step_goal = self.goal(self.needle_T_w, self.grasp_angle)
        self.multigoal_obs = [self.goal(self.needle_T_w, a) for a in np.linspace(*MULTIGOAL)]
        self._multi = np.asarray(self.multigoal_obs, dtype=np.float64)
        self.timestep = 0
        self.info = {"is_success": False}
        return self._obs(), self.info

    def step(self, action):
        self.timestep += 1
        self.goal_obs = self._step_goal
        self.psm_goal_list[1] = self.psm_goal_list[1] + np.asarray(action, dtype=np.float32) * self.step_size
        ok = self.criteria()
        self.info = {"is_success": ok}
        return self._obs(), (0.0 if ok else -1.0), ok, False, self.info

    def criteria(self) -> bool:
        cur = np.asarray(self.psm_goal_list[1], dtype=np.float64)
        if cur[6] > 0.1:
            return False
        trans_cm = np.linalg.norm(self._multi[:, 0:3] - cur[0:3], axis=1) * 100.0
        angle = np.linalg.norm(self._multi[:, 3:6] - cur[3:6], axis=1)
        return bool(np.any((trans_cm <= self.threshold_trans) & (angle <= self.threshold_angle)))

    def _obs(self) -> Dict[str, np.ndarray]:
        scale = np.array([100, 100, 100, 1, 1, 1, 1], dtype=np.float32)
        cur, goal = self.psm_goal_list[1] * scale, self.goal_obs * scale
        return {"observation": np.r_[cur, goal, goal - cur], "achieved_goal": cur, "desired_goal": goal}


class SyntheticReachEnv(SurrogateApproachEnv):
    """Reach a goal drawn from a box around a start pose drawn from a box.

    The domain-randomised training distribution: no needle geometry, a single goal, and
    start poses / offsets far wider than the approach scene produces. Ranges are half
    widths: positions in mm, angles in deg.
    """

    def __init__(self, start_box_mm: float = 60.0, start_box_deg: float = 120.0,
                 offset_box_mm: float = 60.0, offset_box_deg: float = 120.0, **kw):
        super().__init__(**kw)
        self.start_box = (start_box_mm, start_box_deg)
        self.offset_box = (offset_box_mm, offset_box_deg)

    def reset(self, **kwargs):
        (sm, sd), (om, od) = self.start_box, self.offset_box
        start = self.init_psm2.astype(np.float64).copy()
        start[0:3] += np.random.uniform(-sm, sm, 3) / 1000.0
        start[3:6] += np.deg2rad(np.random.uniform(-sd, sd, 3))
        goal = start.copy()
        goal[0:3] += np.random.uniform(-om, om, 3) / 1000.0
        goal[3:6] += np.deg2rad(np.random.uniform(-od, od, 3))
        goal[6] = 0.0
        self.grasp_angle = 0.0
        self.psm_goal_list[1] = start.astype(np.float32)
        self.goal_obs = self._step_goal = goal.astype(np.float32)
        self.multigoal_obs = [self.goal_obs]
        self._multi = np.asarray(self.multigoal_obs, dtype=np.float64)
        self.timestep = 0
        self.info = {"is_success": False}
        return self._obs(), self.info


def make_surrogate_sim(kind: str = "approach", **sim_kwargs):
    """An `SRCSim` on the surrogate.

    kind: approach   the approach scene (same seeds as AMBF)
          synthetic  wide random reach problems (the domain-randomised training set)
          far        reach problems beyond the training boxes (held-out evaluation)
    """
    from .sim import SRCSim

    if kind == "approach":
        env = SurrogateApproachEnv()
    elif kind == "synthetic":
        env = SyntheticReachEnv()
    elif kind == "far":
        env = SyntheticReachEnv(start_box_mm=30.0, start_box_deg=60.0, offset_box_mm=110.0, offset_box_deg=170.0)
    else:
        raise ValueError(f"unknown surrogate kind {kind!r}")
    return SRCSim(task="approach", camera_topic=None, env=env, **sim_kwargs)
