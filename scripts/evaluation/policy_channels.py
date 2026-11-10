"""Channel ablations of a motion checkpoint and the summary of each arm."""

from __future__ import annotations

import torch

from mc_mjlab.tasks.locomanip.mdp.accessors import FALL_TERMINATIONS

ARMS = ("baseline", "policy", "joints_only", "motion_only")


def select_channels(
  actions: torch.Tensor, arms: tuple[str, ...] = ARMS
) -> torch.Tensor:
  """Keep each cohort's baseline, full policy and optional channel ablations."""
  selected = actions.clone()
  for index, arm in enumerate(arms):
    if arm == "baseline":
      selected[index :: len(arms)] = 0.0
    elif arm == "joints_only":
      selected[index :: len(arms), -1] = 0.0
    elif arm == "motion_only":
      selected[index :: len(arms), :-1] = 0.0
  return selected


def summarize(samples: list[dict], step_dt: float) -> dict:
  """Measure route progress, explicit holds and repeated braking transitions."""
  first, final = samples[0], samples[-1]
  count = len(samples)
  return {
    "mass_kg": final["mass_kg"],
    "arm": final["arm"],
    "time_s": final["time_s"],
    "complete": bool(final["complete"]),
    "failed": any(
      f[key] for f in samples for key in (*FALL_TERMINATIONS, "controller_failed")
    ),
    "worker_failed": any(f["worker_failed"] for f in samples),
    "robot_displacement_m": final["robot_x"] - first["robot_x"],
    "cart_displacement_m": final["cart_x"] - first["cart_x"],
    "reference_displacement_m": final["reference_x"] - first["reference_x"],
    "min_height_m": min(f["root_z"] for f in samples),
    "max_tilt_rad": max(f["tilt_rad"] for f in samples),
    "max_forward_lag_m": max(max(f["reference_x"] - f["cart_x"], 0.0) for f in samples),
    "braking_seconds": sum(f["motion_state"] == 1 for f in samples) * step_dt,
    "holding_seconds": sum(f["motion_state"] == 2 for f in samples) * step_dt,
    "braking_starts": sum(
      f["motion_state"] == 1 and before["motion_state"] != 1
      for before, f in zip(samples[:-1], samples[1:], strict=True)
    ),
    "explicit_hold_requests": sum(f["motion_request"] >= 0.95 for f in samples),
    "mean_motion_request": sum(f["motion_request"] for f in samples) / count,
    "mean_applied_scale": sum(f["applied_scale"] for f in samples) / count,
    "mean_joint_request_norm": sum(f["joint_request_norm"] for f in samples) / count,
    "input_delivery_verified": all(
      abs(f["native_input_scale"] - f["dispatched_scale"]) < 1e-6 for f in samples
    ),
  }
