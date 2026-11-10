"""Compare normal motion, half-speed replanning and a four-second hold/resume."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import TYPE_CHECKING, cast

import _scripts_path  # noqa: F401
import mjlab  # noqa: F401
import torch
from evaluation.locomanip_inputs import (
  assert_payload_masses,
  fixed_payloads,
  matched_encoder_bias,
)
from evaluation.motion_probe import capture_frames, motion_checks
from evaluation.rollout import managed_env, reset_done
from mjlab.managers.event_manager import EventTermCfg
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg

from mc_mjlab.rl.controller_provenance import collect_controller_provenance
from mc_mjlab.tasks.locomanip.cart import cart_nominal_mass_kg
from mc_mjlab.tasks.locomanip.mdp import accessors
from mc_mjlab.tasks.locomanip_motion import TASK_IDS
from mc_mjlab.tasks.locomanip_motion.motion_action import (
  MOTION_STATE_GETTER,
  LocomanipMotionAction,
)

if TYPE_CHECKING:
  from mjlab.rl import RslRlOnPolicyRunnerCfg

  from mc_mjlab.tasks.locomanip_motion.motion_action import LocomanipMotionActionCfg

ARMS = ("baseline", "slow", "hold_resume")


def main() -> None:
  """Write terminal-safe traces and fail when commanded motion is not demonstrated."""
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--robot", choices=list(TASK_IDS), default="HRP5P")
  parser.add_argument("--mass", type=float, default=10.0)
  parser.add_argument("--seed", type=int, default=42)
  parser.add_argument("--hold-seconds", type=float, default=4.0)
  parser.add_argument("--resume-scale", type=float, default=1.0)
  parser.add_argument("--check-partial-reset", action="store_true")
  parser.add_argument("--registered-cap", action="store_true")
  parser.add_argument("--reward-audit", action="store_true")
  parser.add_argument("--jitter", action="store_true")
  parser.add_argument("--encoder-bias", action="store_true")
  parser.add_argument("--output", type=Path, required=True)
  parser.add_argument("--device", default="cuda:0")
  args = parser.parse_args()
  if args.mass <= 0 or args.hold_seconds <= 0:
    parser.error("mass and hold duration must be positive")
  if not 0.1 <= args.resume_scale <= 1:
    parser.error("resume scale must be in [0.1, 1]")
  args.output.mkdir(parents=True, exist_ok=True)
  arms = (*ARMS, "hold_forever") if args.reward_audit else ARMS
  if args.jitter:
    arms = (*arms, "jitter_0.1", "jitter_0.05")
  cfg = load_env_cfg(TASK_IDS[args.robot])
  cfg.scene.num_envs = len(arms)
  cfg.seed = args.seed
  cfg.auto_reset = False
  if not args.registered_cap:
    cfg.episode_length_s = (
      cfg.episode_length_s / min(0.5, args.resume_scale) + args.hold_seconds + 10.0
    )
  action_cfg = cast("LocomanipMotionActionCfg", cfg.actions[accessors.ACTION_NAME])
  action_cfg.num_workers = len(arms)
  conditions = [
    {"mass_kg": args.mass, "condition_id": f"motion/{args.seed}/{args.mass:g}"}
    for _ in arms
  ]
  payload = cfg.events["cart_payload"]
  cfg.events["cart_payload"] = EventTermCfg(
    func=fixed_payloads,
    mode="reset",
    params={
      "rows": conditions,
      "nominal_mass": cart_nominal_mass_kg(),
      "asset_cfg": payload.params["asset_cfg"],
    },
  )
  cfg.events["encoder_bias"] = EventTermCfg(
    func=matched_encoder_bias,
    mode="startup",
    params={"rows": conditions, "enabled": args.encoder_bias},
  )
  samples: list[list[dict]] = [[] for _ in arms]
  results: list[dict | None] = [None] * len(arms)
  triggered: list[float | None] = [None] * len(arms)
  held_since: float | None = None
  with managed_env(cfg, args.device) as env:
    env.reset()
    assert_payload_masses(accessors.object_mass_kg(env), conditions)
    term = cast(LocomanipMotionAction, accessors.residual_action(env))
    provenance = collect_controller_provenance(RslRlVecEnvWrapper(env))
    reward_weights = {
      name: env.reward_manager.get_term_cfg(name).weight
      for name in env.reward_manager.active_terms
    }
    start = (
      env.scene[accessors.OBJECT_ENTITY].data.root_link_pos_w[:, 0]
      - env.scene.env_origins[:, 0]
    ).clone()
    actions = torch.zeros(
      env.num_envs, env.action_manager.total_action_dim, device=env.device
    )
    noise_generator = torch.Generator(device=env.device).manual_seed(args.seed)
    with (args.output / "trace.jsonl").open("w") as stream:
      for step in range(env.max_episode_length):
        time = step * env.step_dt
        holding = accessors.holding(env).bool().cpu().tolist()
        reference = term.datastore_vector_output(accessors.OBJECT_REFERENCE_POSITION)
        progress = (reference[:, 0] - start).cpu().tolist()
        states = term.datastore_scalar_output(MOTION_STATE_GETTER).cpu().tolist()
        for index in range(1, len(arms)):
          if triggered[index] is None and holding[index] and progress[index] >= 0.15:
            triggered[index] = time
        if triggered[1] is not None:
          actions[1, -1] = 0.5
        if triggered[2] is not None:
          if states[2] == 2.0 and held_since is None:
            held_since = time
          actions[2, -1] = (
            1.0
            if held_since is None or time - held_since < args.hold_seconds
            else 1.0 - args.resume_scale
          )
        if args.reward_audit and triggered[3] is not None:
          actions[3, -1] = 1.0
        if args.jitter:
          for index, std in zip(
            range(len(arms) - 2, len(arms)), (0.1, 0.05), strict=True
          ):
            actions[index, -1] = (
              torch.randn((), device=env.device, generator=noise_generator) * std
            ).clamp(-1.0, 1.0)
        _, rewards, terminated, truncated, _ = env.step(actions)
        frames = capture_frames(env, term, time + env.step_dt)
        rates = env.reward_manager._step_reward.cpu().tolist()
        reward_values = rewards.cpu().tolist()
        terminated_values = terminated.cpu().tolist()
        truncated_values = truncated.cpu().tolist()
        done = (terminated | truncated).cpu().tolist()
        for index, frame in enumerate(frames):
          if results[index] is not None:
            continue
          frame.update(
            arm=arms[index],
            trigger_time_s=triggered[index],
            reward=reward_values[index],
            reward_rates=dict(zip(reward_weights, rates[index], strict=True)),
            terminated=terminated_values[index],
            truncated=truncated_values[index],
          )
          samples[index].append(frame)
          stream.write(json.dumps(frame) + "\n")
          if done[index]:
            results[index] = frame
        if all(result is not None for result in results):
          break
        if any(done):
          reset_done(env, (terminated | truncated).nonzero().flatten())
    for index, result in enumerate(results):
      if result is None:
        results[index] = samples[index][-1]
  report = {
    "mass_kg": args.mass,
    "seed": args.seed,
    "encoder_bias": args.encoder_bias,
    "resume_scale": args.resume_scale,
    "episode_cap_s": cfg.episode_length_s,
    "step_dt": env.step_dt,
    "gamma": cast(
      "RslRlOnPolicyRunnerCfg", load_rl_cfg(TASK_IDS[args.robot])
    ).algorithm.gamma,
    "reward_weights": reward_weights,
    "jitter": args.jitter,
    "results": results,
    "provenance": provenance,
    "motion_decision_period_s": action_cfg.motion_decision_period_s,
    "requested_hold_s": args.hold_seconds,
    "checks": motion_checks(samples[: len(ARMS)], args.hold_seconds, args.resume_scale),
  }
  if args.check_partial_reset:
    held = [f for f in samples[2] if f["motion_state"] == 2.0]
    report["checks"]["other_row_reset_preserves_hold"] = bool(held) and (
      held[0]["time_s"] < samples[0][-1]["time_s"] < held[-1]["time_s"]
    )
  if args.jitter:
    report["checks"]["jitter_completed"] = all(
      bool(arm[-1]["complete"])
      and not any(
        f[key]
        for f in arm
        for key in (*accessors.FALL_TERMINATIONS, "controller_failed", "worker_failed")
      )
      for arm in samples[-2:]
    )
    report["checks"]["jitter_no_braking"] = all(
      arm[-1]["braking_count"] == 0.0 for arm in samples[-2:]
    )
  report["checks"]["native_event_accounting"] = all(
    abs(sum(f["braking_events"] for f in arm) - arm[-1]["braking_count"]) < 1e-6
    for arm in samples
  )
  held_frames = [f for f in samples[2] if f["motion_state"] == 2.0]
  if held_frames:
    report["observed_hold_s"] = len(held_frames) * env.step_dt
    first_feet = held_frames[0]["feet_position"]
    report["hold_foot_drift_m"] = max(
      math.dist(foot, first)
      for frame in held_frames
      for foot, first in zip(frame["feet_position"], first_feet, strict=True)
    )
    report["checks"]["feet_stationary_during_hold"] = report["hold_foot_drift_m"] < 0.01
  (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
  print(json.dumps({"results": results, "checks": report["checks"]}, indent=2))
  if not all(report["checks"].values()):
    raise SystemExit(1)


if __name__ == "__main__":
  main()
