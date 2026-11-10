"""Per-step motion-authority frames and the checks a hold/resume probe must pass."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import mjlab  # noqa: F401
import torch

from mc_mjlab.tasks.locomanip.mdp import accessors
from mc_mjlab.tasks.locomanip_motion.motion_action import (
  MOTION_COUNT_GETTER,
  MOTION_DELAY_GETTER,
  MOTION_FILTER_GETTER,
  MOTION_SCALE_GETTER,
  MOTION_SCALE_SETTER,
  MOTION_STATE_GETTER,
  MOTION_TARGET_GETTER,
)

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

  from mc_mjlab.tasks.locomanip_motion.motion_action import LocomanipMotionAction


def capture_frames(
  env: ManagerBasedRlEnv, term: LocomanipMotionAction, time: float
) -> list[dict]:
  """Capture controller and physical measurements before any row resets."""
  reference = term.datastore_vector_output(accessors.OBJECT_REFERENCE_POSITION)
  robot = env.scene[accessors.ROBOT_ENTITY]
  root = robot.data
  tilt = torch.acos((-root.projected_gravity_b[:, 2]).clamp(-1.0, 1.0))
  values = (
    torch.stack(
      (
        reference[:, 0],
        env.scene[accessors.OBJECT_ENTITY].data.root_link_pos_w[:, 0]
        - env.scene.env_origins[:, 0],
        root.root_link_pos_w[:, 0] - env.scene.env_origins[:, 0],
        root.root_link_pos_w[:, 2],
        tilt,
        term.motion_scale_dispatched,
        term.datastore_scalar_output(MOTION_SCALE_GETTER),
        term.datastore_scalar_output(MOTION_STATE_GETTER),
        term.datastore_scalar_output(accessors.COMPLETE),
        term.controller_failed.to(torch.float32),
        term.controller_worker_failed.to(torch.float32),
        env.termination_manager.get_term("fell_over").to(torch.float32),
        env.termination_manager.get_term("collapsed").to(torch.float32),
        accessors.holding(env),
        term.datastore_scalar_output(MOTION_COUNT_GETTER),
        term.datastore_scalar_output(MOTION_TARGET_GETTER),
        term.datastore_scalar_output(MOTION_FILTER_GETTER),
        term.datastore_scalar_output(MOTION_DELAY_GETTER),
        term.motion_braking_events,
      ),
      dim=1,
    )
    .cpu()
    .tolist()
  )
  keys = (
    "reference_x",
    "cart_x",
    "robot_x",
    "root_z",
    "tilt_rad",
    "dispatched_scale",
    "applied_scale",
    "motion_state",
    "complete",
    "controller_failed",
    "worker_failed",
    "fell_over",
    "collapsed",
    "holding",
    "braking_count",
    "target_scale",
    "filtered_scale",
    "request_delay_s",
    "braking_events",
  )
  column = term._datastore_scalar_input_columns[MOTION_SCALE_SETTER]
  assert term._in_np is not None
  native_inputs = term._in_np[:, column].tolist()
  foot_ids = [robot.site_names.index(name) for name in ("lf_force", "rf_force")]
  feet = (
    (root.site_pos_w[:, foot_ids] - env.scene.env_origins[:, None, :]).cpu().tolist()
  )
  return [
    {
      "time_s": time,
      "native_input_scale": native_inputs[index],
      "feet_position": feet[index],
      **dict(zip(keys, row, strict=True)),
    }
    for index, row in enumerate(values)
  ]


def motion_checks(
  samples: list[list[dict]], hold_seconds: float, resume_scale: float = 1.0
) -> dict[str, bool]:
  """Require observed reference hold, slow motion, preserved goal and completion."""
  finals = [arm[-1] for arm in samples]
  held = [frame for frame in samples[2] if frame["motion_state"] == 2.0]
  slow = [frame for frame in samples[1] if abs(frame["applied_scale"] - 0.5) < 1e-6]
  resumed = [
    frame
    for frame in samples[2]
    if held and frame["time_s"] > held[-1]["time_s"] and frame["motion_state"] == 0.0
  ]
  return {
    "all_completed": all(frame["complete"] for frame in finals),
    "actual_native_delivery": all(
      abs(frame["native_input_scale"] - frame["dispatched_scale"]) < 1e-6
      for arm in samples
      for frame in arm
    ),
    "all_safe": all(
      math.isfinite(frame["root_z"])
      and math.isfinite(frame["tilt_rad"])
      and not frame["controller_failed"]
      and not frame["worker_failed"]
      and not frame["fell_over"]
      and not frame["collapsed"]
      for arm in samples
      for frame in arm
    ),
    "half_speed_observed": bool(slow),
    "post_hold_requested_scale_observed": bool(resumed)
    and all(abs(frame["applied_scale"] - resume_scale) < 1e-6 for frame in resumed),
    "slow_completion_later": finals[1]["time_s"] > finals[0]["time_s"] + 5.0,
    "hold_duration_observed": bool(held)
    and held[-1]["time_s"] - held[0]["time_s"] >= hold_seconds - 0.05,
    "hold_applied_zero": bool(held)
    and all(abs(frame["applied_scale"]) < 1e-6 for frame in held),
    "reference_stationary_during_hold": bool(held)
    and max(f["reference_x"] for f in held) - min(f["reference_x"] for f in held)
    < 1e-6,
    "physical_robot_holds": bool(held)
    and max(f["robot_x"] for f in held) - min(f["robot_x"] for f in held) < 0.05,
    "goal_preserved": max(f["reference_x"] for f in finals)
    - min(f["reference_x"] for f in finals)
    < 1e-4,
  }
