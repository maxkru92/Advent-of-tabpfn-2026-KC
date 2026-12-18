#!/usr/bin/env python3
"""Door 17 — Give Tabby Limbs: quadruped simulation environment and expert logs.

Primary backend: Gymnasium ``Ant-v5`` (MuJoCo) with three workshop scenarios:

* ``dry_floor``            — friction 1.0, standard torso mass, no gusts
* ``icy_floor_parcel``     — friction 0.25, +25% torso mass (parcel load)
* ``icy_gust_perturbation``— friction 0.25, +25% torso mass, lateral gusts

A deterministic planar-quadruped fallback with the same API and the same 30
sensor channels is used automatically when MuJoCo / Ant-v5 is unavailable
(for example on a headless CI without MuJoCo OpenGL support).

Sensor channels (30 numeric columns):
  * 18 core state channels: torso height z, roll / pitch / yaw, linear and
    angular velocity, 8 joint angles (in actuator order tau_0..tau_7)
  * 8 joint velocities (same actuator order)
  * 4 foot-contact indicators [front_left, front_right, back_left, back_right]

The control loop runs at 20 Hz (``CONTROL_DT = 0.05`` s). The safety target
``fall_within_10_steps`` looks 0.5 s (10 steps) ahead.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

CONTROL_DT = 0.05
CONTROL_HZ = 20
FALL_HORIZON_STEPS = 10
DEFAULT_MAX_STEPS = 100

# ---------------------------------------------------------------------------
# Contract constants
# ---------------------------------------------------------------------------

FEATURE_NAMES: Tuple[str, ...] = (
    "torso_z",
    "roll",
    "pitch",
    "yaw",
    "vx",
    "vy",
    "vz",
    "wx",
    "wy",
    "wz",
    *(f"joint_angle_{i}" for i in range(8)),
    *(f"joint_vel_{i}" for i in range(8)),
    *(f"contact_{i}" for i in range(4)),
)
N_FEATURES = len(FEATURE_NAMES)  # 30
N_ACTIONS = 8
TAU_COLUMNS: Tuple[str, ...] = tuple(f"tau_{i}" for i in range(N_ACTIONS))
TARGET_COLUMN = "fall_within_10_steps"
LEAKY_FEATURE_NAME = "z_future_5"

META_COLUMNS: Tuple[str, ...] = (
    "episode_id",
    "step",
    "split",
    "scenario",
    "seed",
    "episode_role",
    "backend",
)

SCENARIOS: Dict[str, Dict[str, Any]] = {
    "dry_floor": {
        "friction": 1.0,
        "torso_mass_scale": 1.0,
        "gust": False,
        "gust_force_y": 0.0,
        "gust_torque_x": 0.0,
        "gust_every_steps": 25,
        "description": "Dry workshop floor: friction 1.0, standard torso mass, no gust.",
    },
    "icy_floor_parcel": {
        "friction": 0.25,
        "torso_mass_scale": 1.25,
        "gust": False,
        "gust_force_y": 0.0,
        "gust_torque_x": 0.0,
        "gust_every_steps": 25,
        "description": "Icy floor with +25% torso parcel load: friction 0.25, no gust.",
    },
    "icy_gust_perturbation": {
        "friction": 0.25,
        "torso_mass_scale": 1.25,
        "gust": True,
        "gust_force_y": 60.0,
        "gust_torque_x": 36.0,
        "gust_every_steps": 25,
        "description": "Icy floor + parcel load + lateral gust impulses every 25 steps.",
    },
}
ALL_SCENARIOS: Tuple[str, ...] = tuple(SCENARIOS)
ICE_SCENARIOS: Tuple[str, ...] = ("icy_floor_parcel", "icy_gust_perturbation")
TRAIN_DRY_SCENARIO = "dry_floor"

# Episode plan for data/quadruped_sensor_logs.parquet. Every episode_id is
# unique and belongs to exactly one split (strict episode-level separation).
EPISODE_PLAN: Tuple[Dict[str, Any], ...] = (
    {
        "prefix": "train_dry",
        "split": "train",
        "scenario": "dry_floor",
        "episode_role": "dry_train",
        "seeds": tuple(range(1000, 1012)),
    },
    {
        "prefix": "train_adapt_floor",
        "split": "train",
        "scenario": "icy_floor_parcel",
        "episode_role": "adaptation",
        "seeds": (1100, 1101),
    },
    {
        "prefix": "train_adapt_gust",
        "split": "train",
        "scenario": "icy_gust_perturbation",
        "episode_role": "adaptation",
        # Deterministic adaptation seeds; all three reach a fall so the
        # few-shot ice context carries both normal and pre-fall rows.
        "seeds": (1202, 1203, 1205),
    },
    {
        "prefix": "validation_floor",
        "split": "validation",
        "scenario": "icy_floor_parcel",
        "episode_role": "validation",
        "seeds": tuple(range(2000, 2004)),
    },
    {
        "prefix": "validation_gust",
        "split": "validation",
        "scenario": "icy_gust_perturbation",
        "episode_role": "validation",
        "seeds": tuple(range(2100, 2108)),
    },
    {
        "prefix": "test_floor",
        "split": "test",
        "scenario": "icy_floor_parcel",
        "episode_role": "test",
        "seeds": tuple(range(3000, 3004)),
    },
    {
        "prefix": "test_gust",
        "split": "test",
        "scenario": "icy_gust_perturbation",
        "episode_role": "test",
        "seeds": tuple(range(3100, 3112)),
    },
)

# ---------------------------------------------------------------------------
# Geometry / action mapping
# ---------------------------------------------------------------------------

# Ant-v5 actuator order is [hip_4, ankle_4, hip_1, ankle_1, hip_2, ankle_2,
# hip_3, ankle_3]. Observation qpos[5:13] is ordered [hip_1, ankle_1, hip_2,
# ankle_2, hip_3, ankle_3, hip_4, ankle_4]. ACT_TO_JOINT maps observation order
# to actuator order so feature joint_angle_i / joint_vel_i match tau_i.
ACT_TO_JOINT = np.argsort(np.array([2, 3, 4, 5, 6, 7, 0, 1], dtype=int))
# Trot phases in actuator order: BR(0,1) + FL(2,3) in phase; FR(4,5) + BL(6,7)
# opposite phase.
ACT_LEG_PHASE = np.array(
    [0.0, 0.0, 0.0, 0.0, np.pi, np.pi, np.pi, np.pi], dtype=float
)
FOOT_GEOM_NAMES: Tuple[str, ...] = (
    "left_ankle_geom",
    "right_ankle_geom",
    "third_ankle_geom",
    "fourth_ankle_geom",
)
FALL_Z_MIN = 0.30
FALL_Z_MAX = 1.00
FALL_TILT_MAX = 0.90

# ---------------------------------------------------------------------------
# Expert PD / gait controller (scripted, stable, scenario-adaptive)
# ---------------------------------------------------------------------------

DRY_PROFILE: Dict[str, float] = {
    "freq": 1.05,
    "hip_amp": 0.89,
    "ankle_amp": 0.69,
    "hip_bias": -0.25,
    "ankle_bias": 0.32,
    "gain": 0.57,
    "phase_off": 3.50,
    "ankle_phase": -1.57,
}
ICE_PROFILE: Dict[str, float] = {
    "freq": 1.43,
    "hip_amp": 0.35,
    "ankle_amp": 0.24,
    "hip_bias": 0.13,
    "ankle_bias": 0.15,
    "gain": 0.71,
    "phase_off": 4.88,
    "ankle_phase": 0.0,
}
EXPERT_PROFILES: Dict[str, Dict[str, float]] = {
    "dry": DRY_PROFILE,
    "ice": ICE_PROFILE,
}
TILT_REFLEX_LO = 0.20
TILT_REFLEX_HI = 0.45
RECOVERY_KP = 1.0
RECOVERY_KD = 0.25


def quat_to_rpy(w: float, x: float, y: float, z: float) -> Tuple[float, float, float]:
    """Convert quaternion (w, x, y, z) to roll, pitch, yaw in radians."""
    roll = float(np.arctan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y)))
    pitch = float(np.arcsin(np.clip(2.0 * (w * y - z * x), -1.0, 1.0)))
    yaw = float(np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z)))
    return roll, pitch, yaw


def gait_action(step: int, profile: Dict[str, float]) -> np.ndarray:
    """Time-driven PD/gait torque pattern in actuator order tau_0..tau_7."""
    t = float(step) * CONTROL_DT
    phase = 2.0 * np.pi * float(profile["freq"]) * t + float(profile["phase_off"])
    hip = float(profile["hip_bias"]) + float(profile["hip_amp"]) * np.sin(
        phase + ACT_LEG_PHASE[0::2]
    )
    ankle = float(profile["ankle_bias"]) + float(profile["ankle_amp"]) * np.sin(
        phase + ACT_LEG_PHASE[1::2] + float(profile["ankle_phase"])
    )
    action = np.zeros(N_ACTIONS, dtype=float)
    action[0::2] = hip
    action[1::2] = ankle
    return np.clip(action * float(profile.get("gain", 1.0)), -1.0, 1.0)


def recovery_crouch_action(features: Sequence[float]) -> np.ndarray:
    """Damped recovery crouch: PD hold toward a low, quiet stance."""
    feat = np.asarray(features, dtype=float)
    if feat.shape[-1] != N_FEATURES:
        raise ValueError("expected %d features, got %s" % (N_FEATURES, feat.shape))
    q = feat[..., 10:18]
    dq = feat[..., 18:26]
    action = RECOVERY_KP * (0.0 - q) - RECOVERY_KD * dq
    return np.clip(action, -1.0, 1.0)


def tilt_reflex_weight(features: Sequence[float]) -> np.ndarray:
    """Blend weight in [0, 1] for the expert's tilt-triggered crouch reflex."""
    feat = np.asarray(features, dtype=float)
    roll = feat[..., 1]
    pitch = feat[..., 2]
    tilt = np.maximum(np.abs(roll), np.abs(pitch))
    return np.clip((tilt - TILT_REFLEX_LO) / (TILT_REFLEX_HI - TILT_REFLEX_LO), 0.0, 1.0)


def expert_action(
    step: int,
    features: Sequence[float],
    profile: Dict[str, float],
    reflex: bool = True,
) -> np.ndarray:
    """Stable PD/gait expert action: gait pattern blended with crouch reflex."""
    gait = gait_action(step, profile)
    if not reflex:
        return gait
    weight = float(tilt_reflex_weight(features))
    if weight <= 0.0:
        return gait
    return (1.0 - weight) * gait + weight * recovery_crouch_action(features)


def expert_action_for_scenario(
    scenario: str, step: int, features: Sequence[float]
) -> np.ndarray:
    """Scenario-aware expert: dry gait on dry floor, crouch gait + reflex on ice."""
    if scenario not in SCENARIOS:
        raise ValueError("unknown scenario %r" % (scenario,))
    profile = DRY_PROFILE if scenario == TRAIN_DRY_SCENARIO else ICE_PROFILE
    return expert_action(step, features, profile, reflex=True)


def gust_for_step(scenario: str, step_idx: int, seed: int) -> Tuple[float, float]:
    """Deterministic lateral gust impulse (Fy, torque_x) for a scenario step."""
    params = SCENARIOS[scenario]
    if not params["gust"] or step_idx <= 0:
        return 0.0, 0.0
    every = int(params["gust_every_steps"])
    if step_idx % every != 0:
        return 0.0, 0.0
    sign = 1.0 if ((step_idx // every + int(seed)) % 2 == 0) else -1.0
    return sign * float(params["gust_force_y"]), sign * float(params["gust_torque_x"])


def is_fall(features: Sequence[float]) -> bool:
    """Fall/safety envelope: torso height or roll/pitch outside healthy range."""
    feat = np.asarray(features, dtype=float)
    if not np.all(np.isfinite(feat)):
        return True
    z = float(feat[0])
    roll = float(feat[1])
    pitch = float(feat[2])
    return bool(
        z < FALL_Z_MIN
        or z > FALL_Z_MAX
        or abs(roll) > FALL_TILT_MAX
        or abs(pitch) > FALL_TILT_MAX
    )


def fall_within_horizon_labels(
    n_rows: int, fell: bool, horizon: int = FALL_HORIZON_STEPS
) -> np.ndarray:
    """Binary labels: 1 if the episode falls within the next ``horizon`` steps.

    Row ``i`` is the state before action ``i``. If the episode falls on the
    action at row ``f = n_rows - 1``, rows ``f - horizon + 1 .. f`` are positive.
    """
    labels = np.zeros(int(n_rows), dtype=int)
    if fell and n_rows > 0:
        fall_index = int(n_rows) - 1
        start = max(0, fall_index - int(horizon) + 1)
        labels[start : fall_index + 1] = 1
    return labels


# ---------------------------------------------------------------------------
# Environment backends
# ---------------------------------------------------------------------------


class SimEnv:
    """Single-scenario quadruped environment with 30-dim sensor features.

    ``reset(seed)`` returns the initial feature vector. ``step(action)`` returns
    a dict with ``features`` (next state), ``reward``, ``fell``, ``done`` and
    ``step``. ``backend`` is ``"auto"``, ``"mujoco_ant"`` or ``"fallback"``.
    """

    def __init__(
        self,
        scenario: str,
        backend: str = "auto",
        max_steps: int = DEFAULT_MAX_STEPS,
    ) -> None:
        if scenario not in SCENARIOS:
            raise ValueError("unknown scenario %r" % (scenario,))
        if backend not in ("auto", "mujoco_ant", "fallback"):
            raise ValueError("backend must be auto|mujoco_ant|fallback")
        self.scenario = scenario
        self.max_steps = int(max_steps)
        self.backend_requested = backend
        self.backend = "uninitialized"
        self.backend_note = ""
        self._seed = 0
        self._step_idx = 0
        self._done = False
        self._features = np.zeros(N_FEATURES, dtype=float)
        self._renderer: Any = None
        self._render_size: Optional[Tuple[int, int]] = None
        if backend in ("auto", "mujoco_ant"):
            try:
                self._init_mujoco()
                self.backend = "mujoco_ant_v5"
            except Exception as exc:  # pragma: no cover - depends on MuJoCo install
                if backend == "mujoco_ant":
                    raise
                self.backend_note = "%s: %s" % (type(exc).__name__, exc)
                self._init_fallback()
                self.backend = "planar_quadruped_fallback"
        else:
            self._init_fallback()
            self.backend = "planar_quadruped_fallback"

    # -- MuJoCo Ant-v5 backend ------------------------------------------------
    def _init_mujoco(self) -> None:
        import gymnasium as gym
        import mujoco

        self._mujoco = mujoco
        self._env = gym.make("Ant-v5")
        self._u = self._env.unwrapped
        self._m = self._u.model
        self._orig_mass = np.array(self._m.body_mass, copy=True)
        self._torso_id = int(
            mujoco.mj_name2id(self._m, mujoco.mjtObj.mjOBJ_BODY, "torso")
        )
        self._floor_id = int(
            mujoco.mj_name2id(self._m, mujoco.mjtObj.mjOBJ_GEOM, "floor")
        )
        foot_ids: List[int] = []
        for name in FOOT_GEOM_NAMES:
            gid = int(mujoco.mj_name2id(self._m, mujoco.mjtObj.mjOBJ_GEOM, name))
            if gid < 0:
                raise RuntimeError("Ant-v5 foot geom %r not found" % name)
            foot_ids.append(gid)
        self._foot_ids = foot_ids
        self._apply_mujoco_scenario()

    def _apply_mujoco_scenario(self) -> None:
        params = SCENARIOS[self.scenario]
        self._m.geom_friction[:, 0] = float(params["friction"])
        self._m.body_mass[:] = self._orig_mass
        self._m.body_mass[self._torso_id] = float(
            self._orig_mass[self._torso_id] * float(params["torso_mass_scale"])
        )

    def _mujoco_contacts(self) -> List[float]:
        data = self._u.data
        flags = [0.0, 0.0, 0.0, 0.0]
        for i in range(int(data.ncon)):
            contact = data.contact[i]
            g1, g2 = int(contact.geom1), int(contact.geom2)
            if g1 == self._floor_id or g2 == self._floor_id:
                other = g2 if g1 == self._floor_id else g1
                if other in self._foot_ids:
                    flags[self._foot_ids.index(other)] = 1.0
        return flags

    def _mujoco_features(self, obs: np.ndarray) -> np.ndarray:
        w, x, y, z = (float(v) for v in obs[1:5])
        roll, pitch, yaw = quat_to_rpy(w, x, y, z)
        joints = np.asarray(obs[5:13], dtype=float)[ACT_TO_JOINT]
        jvel = np.asarray(obs[19:27], dtype=float)[ACT_TO_JOINT]
        base = [
            float(obs[0]),
            roll,
            pitch,
            yaw,
            float(obs[13]),
            float(obs[14]),
            float(obs[15]),
            float(obs[16]),
            float(obs[17]),
            float(obs[18]),
        ]
        return np.concatenate(
            [
                np.asarray(base, dtype=float),
                joints,
                jvel,
                np.asarray(self._mujoco_contacts(), dtype=float),
            ]
        ).astype(float)

    # -- Deterministic planar-quadruped fallback -----------------------------
    def _init_fallback(self) -> None:
        self._fb: Dict[str, Any] = {}
        self._fb_prev_z = 0.65

    def _fallback_reset(self, seed: int) -> np.ndarray:
        rng = np.random.default_rng(int(seed))
        self._fb = {
            "y": 0.0,
            "z": 0.65 + float(rng.normal(0.0, 0.008)),
            "roll": float(rng.normal(0.0, 0.008)),
            "pitch": float(rng.normal(0.0, 0.008)),
            "yaw": float(rng.normal(0.0, 0.008)),
            "vx": 0.0,
            "vy": 0.0,
            "vz": 0.0,
            "wx": float(rng.normal(0.0, 0.01)),
            "wy": float(rng.normal(0.0, 0.01)),
            "wz": 0.0,
            "q": rng.normal(0.0, 0.004, size=N_ACTIONS),
            "dq": np.zeros(N_ACTIONS, dtype=float),
            "contacts": np.ones(4, dtype=float),
        }
        self._fb_prev_z = float(self._fb["z"])
        return self._fallback_features()

    def _fallback_features(self) -> np.ndarray:
        fb = self._fb
        contacts = np.clip(fb["contacts"], 0.0, 1.0)
        base = np.array(
            [
                fb["z"],
                fb["roll"],
                fb["pitch"],
                fb["yaw"],
                fb["vx"],
                fb["vy"],
                fb["vz"],
                fb["wx"],
                fb["wy"],
                fb["wz"],
            ],
            dtype=float,
        )
        return np.concatenate(
            [base, np.asarray(fb["q"], dtype=float), np.asarray(fb["dq"], dtype=float), contacts]
        ).astype(float)

    def _fallback_step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool]:
        fb = self._fb
        params = SCENARIOS[self.scenario]
        friction = float(params["friction"])
        mass_scale = float(params["torso_mass_scale"])
        gust_fy, gust_tx = gust_for_step(self.scenario, self._step_idx, self._seed)

        # Joint servo dynamics (8 actuated joints, tau in [-1, 1]).
        q = np.asarray(fb["q"], dtype=float)
        dq = np.asarray(fb["dq"], dtype=float)
        ddq = 4.5 * action - 1.4 * dq - 5.0 * q
        dq = dq + ddq * CONTROL_DT
        q = q + dq * CONTROL_DT
        fb["q"], fb["dq"] = q, dq

        # Slip destabilisation: high torque drive on low friction tilts the torso.
        drive = float(np.mean(np.abs(action)))
        ice_gap = max(0.0, 1.2 - friction)
        drive_excess = max(0.0, drive - 0.24)
        growth = 80.0 * ice_gap * mass_scale * drive_excess
        roll, pitch = float(fb["roll"]), float(fb["pitch"])
        wx, wy = float(fb["wx"]), float(fb["wy"])
        if gust_tx or gust_fy:
            wx += gust_tx * 0.012 / mass_scale
            wy += gust_fy * 0.0004 / mass_scale
            fb["vy"] += gust_fy * 0.015 / mass_scale
        wx += (-3.2 * roll - 1.2 * wx + growth * roll) * CONTROL_DT
        wy += (-2.6 * pitch - 1.2 * wy + 0.6 * growth * pitch) * CONTROL_DT
        roll += wx * CONTROL_DT
        pitch += wy * CONTROL_DT
        yaw = float(fb["yaw"]) + 0.25 * wy * CONTROL_DT
        z = float(fb["z"]) - 0.03 * (roll * roll + pitch * pitch) * CONTROL_DT
        z = float(np.clip(z, 0.05, 1.2))
        fb["vz"] = (z - self._fb_prev_z) / CONTROL_DT
        self._fb_prev_z = z
        fb["roll"], fb["pitch"], fb["yaw"], fb["z"] = roll, pitch, yaw, z
        fb["wx"], fb["wy"] = wx, wy
        fb["wz"] = 0.0
        vx = float(fb["vx"]) + (
            1.2 * friction * float(np.mean(action[0::2])) - 1.5 * float(fb["vx"])
        ) * CONTROL_DT
        vy = float(fb["vy"]) + (-0.6 * friction * float(fb["vy"])) * CONTROL_DT
        fb["vx"], fb["vy"] = vx, vy
        fb["y"] = float(fb["y"]) + vy * CONTROL_DT
        contact_level = 1.0 if (z > 0.35 and abs(roll) < 0.7 and abs(pitch) < 0.7) else 0.0
        fb["contacts"] = np.full(4, contact_level, dtype=float)

        features = self._fallback_features()
        fell_now = bool(is_fall(features))
        healthy = 1.0 if not fell_now else 0.0
        reward = (
            healthy * 1.0
            + 1.5 * max(0.0, float(fb["vx"]))
            - 0.5 * float(np.sum(np.square(action)))
        )
        return features, float(reward), fell_now

    # -- Common API -----------------------------------------------------------
    def reset(self, seed: Optional[int] = None) -> np.ndarray:
        if seed is not None:
            self._seed = int(seed)
        self._step_idx = 0
        self._done = False
        if self.backend == "mujoco_ant_v5":
            self._apply_mujoco_scenario()
            obs, _ = self._env.reset(seed=self._seed)
            self._u.data.xfrc_applied[:] = 0.0
            self._features = self._mujoco_features(obs)
        else:
            self._features = self._fallback_reset(self._seed)
        return self._features.copy()

    def step(self, action: Sequence[float]) -> Dict[str, Any]:
        if self._done:
            raise RuntimeError("episode is done; call reset() first")
        arr = np.asarray(action, dtype=float)
        if arr.shape != (N_ACTIONS,):
            raise ValueError("action must have shape (8,), got %s" % (arr.shape,))
        if not np.all(np.isfinite(arr)):
            raise ValueError("action contains NaN or infinite values")
        arr = np.clip(arr, -1.0, 1.0)
        if self.backend == "mujoco_ant_v5":
            gust_fy, gust_tx = gust_for_step(self.scenario, self._step_idx, self._seed)
            self._u.data.xfrc_applied[:] = 0.0
            if gust_fy or gust_tx:
                self._u.data.xfrc_applied[self._torso_id, 1] = gust_fy
                self._u.data.xfrc_applied[self._torso_id, 3] = gust_tx
            obs, reward, terminated, truncated, _info = self._env.step(arr.astype(np.float32))
            self._features = self._mujoco_features(obs)
            fell = bool(terminated or is_fall(self._features))
        else:
            self._features, reward, fell = self._fallback_step(arr)
            terminated = bool(fell)
            truncated = False
        self._step_idx += 1
        truncated = bool(truncated or self._step_idx >= self.max_steps)
        done = bool(terminated or truncated or fell)
        self._done = done
        return {
            "features": self._features.copy(),
            "reward": float(reward),
            "terminated": bool(terminated),
            "truncated": bool(truncated),
            "fell": bool(fell),
            "done": done,
            "step": int(self._step_idx),
        }

    # -- Rendering (used by render_gif.py; optional) --------------------------
    def render_rgb(
        self, width: int = 420, height: int = 260, follow_torso: bool = True
    ) -> np.ndarray:
        """Return an RGB uint8 frame for the current simulator state."""
        if self.backend == "mujoco_ant_v5":
            import mujoco

            if self._renderer is None or self._render_size != (int(width), int(height)):
                if self._renderer is not None:
                    self._renderer.close()
                self._renderer = mujoco.Renderer(
                    self._m, height=int(height), width=int(width)
                )
                self._render_size = (int(width), int(height))
            data = self._u.data
            camera = mujoco.MjvCamera()
            camera.type = mujoco.mjtCamera.mjCAMERA_FREE
            camera.azimuth = 135.0
            camera.elevation = -18.0
            camera.distance = 4.0
            if follow_torso:
                camera.lookat[:] = [float(data.qpos[0]), float(data.qpos[1]), 0.45]
            else:
                camera.lookat[:] = [0.0, 0.0, 0.45]
            self._renderer.update_scene(data, camera=camera)
            return np.array(self._renderer.render(), dtype=np.uint8)
        return self._fallback_render_rgb(width, height)

    def _fallback_render_rgb(self, width: int, height: int) -> np.ndarray:
        from PIL import Image, ImageDraw

        img = Image.new("RGB", (int(width), int(height)), (8, 18, 26))
        draw = ImageDraw.Draw(img)
        # Ice / floor gradient band.
        floor_y = int(height * 0.80)
        floor_color = (20, 44, 58) if self.scenario == "dry_floor" else (30, 62, 82)
        draw.rectangle([0, floor_y, width, height], fill=floor_color)
        fb = self._fb if self._fb else {}
        roll = float(fb.get("roll", 0.0))
        z = float(fb.get("z", 0.65))
        cx = width * 0.5 + 20.0 * float(np.clip(fb.get("y", 0.0), -1.5, 1.5))
        body_y = floor_y - z * height * 0.55
        body_w = width * 0.24
        body_h = height * 0.11
        tilt_px = np.sin(roll) * 60.0
        draw.line(
            [(cx - body_w * 0.5, body_y - tilt_px), (cx + body_w * 0.5, body_y + tilt_px)],
            fill=(0, 229, 255),
            width=10,
        )
        q = np.asarray(fb.get("q", np.zeros(8)), dtype=float)
        for leg_index, (sign, hip_idx, ankle_idx) in enumerate(
            [(-1, 0, 1), (-1, 2, 3), (1, 4, 5), (1, 6, 7)]
        ):
            spread = 0.25 + 0.35 * leg_index
            hip_x = cx + sign * body_w * 0.32
            hip_y = body_y + tilt_px * sign * 0.3
            knee_x = hip_x + sign * width * 0.08 * (1.0 + 0.5 * q[hip_idx])
            knee_y = floor_y - (floor_y - hip_y) * 0.52
            foot_x = knee_x + sign * width * 0.06 * (1.0 + q[ankle_idx])
            color = (0, 255, 187) if leg_index in (0, 3) else (139, 92, 246)
            draw.line([(hip_x, hip_y), (knee_x, knee_y), (foot_x, floor_y)], fill=color, width=6)
            if spread:
                pass
        return np.asarray(img, dtype=np.uint8)

    def close(self) -> None:
        if self._renderer is not None:
            try:
                self._renderer.close()
            except Exception:
                pass
            self._renderer = None
        if self.backend == "mujoco_ant_v5" and hasattr(self, "_env"):
            try:
                self._env.close()
            except Exception:
                pass


# ---------------------------------------------------------------------------
# Rollout helpers
# ---------------------------------------------------------------------------


def rollout_expert_episode(
    scenario: str,
    seed: int,
    max_steps: int = DEFAULT_MAX_STEPS,
    backend: str = "auto",
) -> Dict[str, Any]:
    """Roll one episode with the scenario-aware expert PD/gait controller."""
    env = SimEnv(scenario, backend=backend, max_steps=max_steps)
    try:
        feat = env.reset(seed)
        rows: List[np.ndarray] = []
        actions: List[np.ndarray] = []
        rewards: List[float] = []
        z_trace: List[float] = []
        fell = False
        for t in range(int(max_steps)):
            action = expert_action_for_scenario(scenario, t, feat)
            out = env.step(action)
            rows.append(feat.copy())
            actions.append(action.copy())
            z_trace.append(float(feat[0]))
            rewards.append(float(out["reward"]))
            feat = out["features"]
            if out["done"]:
                fell = bool(out["fell"])
                break
        n = len(rows)
        return {
            "features": np.vstack(rows).astype(float),
            "actions": np.vstack(actions).astype(float),
            "labels": fall_within_horizon_labels(n, fell, FALL_HORIZON_STEPS),
            "reward": float(sum(rewards)),
            "steps": int(n),
            "fell": bool(fell),
            "z_trace": np.asarray(z_trace, dtype=float),
            "scenario": scenario,
            "seed": int(seed),
            "backend": env.backend,
        }
    finally:
        env.close()


if __name__ == "__main__":
    # Tiny self-check: print backend + expert rollout stats for each scenario.
    import json

    summary: Dict[str, Any] = {}
    for name in ALL_SCENARIOS:
        res = rollout_expert_episode(name, seed=1000 if name == "dry_floor" else 1202)
        summary[name] = {
            "backend": res["backend"],
            "steps": res["steps"],
            "fell": res["fell"],
            "reward": round(res["reward"], 2),
            "positive_labels": int(res["labels"].sum()),
        }
    print(json.dumps(summary, indent=2, sort_keys=True))
