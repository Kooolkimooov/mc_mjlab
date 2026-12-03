"""Separate-policy matched rollouts with completed warm-up and terminal capture."""

from __future__ import annotations

import math
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, cast

import torch
from mjlab.managers.event_manager import (
  EventTermCfg,
  RecomputeLevel,
  requires_model_fields,
)
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls

from evaluation.locomanip_authority import group_columns
from evaluation.locomanip_inputs import (
  assert_payload_masses,
  draw_encoder_bias,
  fixed_payloads,
)
from evaluation.pd_demand import PdDemandSummary
from evaluation.rollout import managed_env, reset_done
from evaluation.study_io import write_json
from evaluation.study_scenarios import Scenario
from evaluation.study_trace import StudyTrace
from mc_mjlab.actions.grouped_residual_action import GroupedResidualJointPositionAction
from mc_mjlab.actions.mc_rtc_residual_action import McRtcResidualActionCfg
from mc_mjlab.rl.controller_provenance import collect_controller_provenance
from mc_mjlab.robots.pd_telemetry import instrument_pd
from mc_mjlab.tasks.locomanip.cart import cart_nominal_mass_kg
from mc_mjlab.tasks.locomanip.mdp import accessors


class ReferenceUnavailable(RuntimeError):
  """A checkpoint whose recorded configuration or provenance does not load here."""


def run_study_conditions(
  task: str,
  rows: list[dict],
  checkpoint: Path | None = None,
  workers: int = 4,
  device: str = "cuda:0",
  trace_path: Path | None = None,
  pd_telemetry: bool = False,
  pd_rate_ids: frozenset[str] = frozenset(),
  pd_rate_prefix: Path | None = None,
  constant: tuple[tuple[str, ...], float] | None = None,
  names_path: Path | None = None,
  scenario: Scenario | None = None,
  handover_at_hold: bool = False,
  console_output: str = "none",
) -> dict:
  """Evaluate one arm, applying no policy during a recycled row's warm-up."""
  if not rows or workers < 1:
    raise ValueError("nonempty rows and positive workers required")
  if constant is not None and checkpoint is not None:
    raise ValueError("an arm is either a checkpoint or a constant request")
  cfg = load_env_cfg(task)
  cfg.seed = rows[0]["seed"]
  cfg.scene.num_envs = len(rows)
  cfg.auto_reset = False
  cfg.observations["actor"].enable_corruption = False
  action_cfg = cast(McRtcResidualActionCfg, cfg.actions[accessors.ACTION_NAME])
  action_cfg.num_workers = min(workers, len(rows))
  action_cfg.console_output = console_output  # ty: ignore[invalid-assignment]
  payload = cfg.events["cart_payload"]
  cfg.events.pop("encoder_bias", None)
  cfg.events["cart_payload"] = EventTermCfg(
    func=study_inputs,
    mode="reset",
    params={"rows": rows, "asset_cfg": payload.params["asset_cfg"]},
  )
  if pd_telemetry:
    instrument_pd(cfg)
  if scenario is not None:
    scenario.configure(cfg, rows)
  with managed_env(cfg, device) as env:
    applied = scenario.install(env) if scenario is not None else {}
    wrapped = RslRlVecEnvWrapper(env)
    policy = None
    manifest = None
    if checkpoint is not None:
      runner_cls = load_runner_cls(task)
      if runner_cls is None:
        raise ValueError("study requires the provenance-checking runner")
      agent = asdict(load_rl_cfg(task))
      agent["seed"] = cfg.seed
      runner = runner_cls(wrapped, agent, device=device)
      try:
        runner.load(
          str(checkpoint), load_cfg={"actor": True}, strict=True, map_location=device
        )
      except RuntimeError as error:
        raise ReferenceUnavailable(f"{checkpoint}: {error}") from error
      policy = runner.get_inference_policy(device=device)
      manifest = runner._effective_manifest
    elif constant is not None:
      policy = ConstantRequest(env, *constant)
    if handover_at_hold:
      if policy is None:
        raise ValueError("a hold handover needs a policy to hand over to")
      policy = HoldHandover(env, policy)
    env.reset()
    names = trace_names(env)
    if names_path is not None:
      write_json(names_path, names)
    pd = (
      PdDemandSummary(env, rows, pd_rate_ids, pd_rate_prefix) if pd_telemetry else None
    )
    trace = StudyTrace(env, rows, trace_path, pd)
    start = time.perf_counter()
    try:
      steps = _rollout(env, wrapped, policy, trace, rows)
    finally:
      trace.close()
    elapsed = time.perf_counter() - start
    for row in trace.results:
      assert row is not None
      row["trace_file"] = trace_path.name if trace_path else None
      row["trace_names"] = names
    return {
      "task": task,
      "checkpoint": str(checkpoint) if checkpoint else None,
      "controller_provenance": collect_controller_provenance(wrapped),
      "effective_manifest": manifest,
      "pd_telemetry": pd_telemetry,
      "constant": None if constant is None else list(constant),
      "handover_at_hold": handover_at_hold,
      "scenario": None if scenario is None else asdict(scenario) | {"applied": applied},
      "rollout_wall_s": elapsed,
      "env_steps": steps,
      "rows": trace.results,
      "trace_names": names,
    }


class HoldHandover:
  """Zero until a row's first fresh bilateral Hold, then the wrapped policy."""

  def __init__(self, env: Any, policy: Any) -> None:
    self.env, self.policy = env, policy
    self.engaged = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)

  def __call__(self, observations: Any) -> torch.Tensor:
    term = accessors.residual_action(self.env)
    fresh = term._datastore_output_fresh
    self.engaged |= accessors.holding(self.env).bool() & fresh
    return self.policy(observations) * self.engaged.unsqueeze(1)

  def reset(self, dones: torch.Tensor) -> None:
    self.engaged[dones] = False
    self.policy.reset(dones)


class ConstantRequest:
  """A fixed normalized request on named residual groups, zero elsewhere."""

  def __init__(self, env: Any, groups: tuple[str, ...], level: float) -> None:
    if not -1.0 <= level <= 1.0:
      raise ValueError("constant requests are normalized actions in [-1, 1]")
    term = accessors.residual_action(env)
    joints = torch.zeros(1, len(term.residual_names), device=env.device)
    for group in groups:
      joints[:, group_columns(env, group)] = level
    self.action = torch.zeros(
      env.num_envs, env.action_manager.total_action_dim, device=env.device
    )
    if not isinstance(term, GroupedResidualJointPositionAction):
      self.action[:, : joints.shape[1]] = joints
      return

    # Each output takes its first joint's request; the expansion must reproduce all.
    first = [
      term.group_index.tolist().index(g) for g in range(term.policy_action.shape[1])
    ]
    outputs = joints[:, first]
    if not torch.equal(term.expand(outputs), joints):
      raise ValueError(f"{groups} at {level} is not expressible by this grouping")
    self.action[:, : outputs.shape[1]] = outputs

  def __call__(self, observations: Any) -> torch.Tensor:
    del observations
    return self.action

  def reset(self, dones: torch.Tensor) -> None:
    del dones


def trace_names(env: Any) -> dict[str, Any]:
  """Column names the per-step trace arrays are ordered by."""
  return {
    "joints": list(env.scene["robot"].joint_names),
    "residual": list(accessors.residual_action(env).residual_names),
    "rewards": list(env.reward_manager.active_terms),
    "step_dt": env.step_dt,
  }


@requires_model_fields(
  "body_mass",
  "body_ipos",
  "body_inertia",
  "body_iquat",
  recompute=RecomputeLevel.set_const,
)
def study_inputs(
  env: Any, env_ids: torch.Tensor | None, rows: list[dict], asset_cfg: Any
) -> None:
  """Apply exact payload and encoder draws only to resetting rows."""
  if not hasattr(env, "_study_active"):
    env._study_active = torch.tensor(
      [r["lifecycle"] == "fresh" for r in rows], device=env.device
    )
  active = env._study_active.cpu().tolist()
  payload_rows = [
    {**r, "mass_kg": r["mass_kg"] if active[i] else r["warmup_mass_kg"]}
    for i, r in enumerate(rows)
  ]
  fixed_payloads(env, env_ids, payload_rows, cart_nominal_mass_kg(), asset_cfg)
  ids = list(range(env.num_envs)) if env_ids is None else env_ids.tolist()
  bias = env.scene["robot"].data.encoder_bias
  for i in ids:
    bias[i] = draw_encoder_bias(
      rows[i]["input_id"], bias.shape[1], active[i] and not rows[i]["nominal"]
    ).to(env.device)


def _rollout(
  env: Any, wrapped: Any, policy: Any, trace: StudyTrace, rows: list[dict]
) -> int:
  zeros = torch.zeros(
    env.num_envs, env.action_manager.total_action_dim, device=env.device
  )
  for step in range(2 * math.ceil(env.cfg.episode_length_s / env.step_dt) + 2):
    action = zeros.clone()
    live = ~trace.finished
    active = env._study_active & live
    if policy is not None:
      with torch.inference_mode():
        proposed = policy(wrapped.get_observations())
      action[active] = proposed[active]
    _, _, terminated, truncated, _ = env.step(action)
    frame = trace.update(active)
    done = terminated | truncated
    trace.finish((done & active).nonzero().flatten(), frame)
    warming = done & ~env._study_active & live
    ready = []
    for i in warming.nonzero().flatten().tolist():
      flags = frame["terminations"][i]
      if flags.get("task_complete", False) and not any(
        flags.get(n, False)
        for n in (
          *accessors.FALL_TERMINATIONS,
          "controller_failed",
          "controller_worker_failed",
        )
      ):
        ready.append(i)
      else:
        trace.finish(torch.tensor([i], device=env.device), frame, warmup_failed=True)
    if trace.finished.all():
      return step + 1
    if done.any():
      env._study_active[ready] = True
      if policy is not None:
        policy.reset(done)
      reset_done(env, done.nonzero().flatten())
      if ready:
        ids = torch.tensor(ready, device=env.device)
        trace.begin(ids)
        assert_payload_masses(
          accessors.object_mass_kg(env)[ids], [rows[i] for i in ready]
        )
  trace.finish((~trace.finished).nonzero().flatten(), frame, observed=False)
  return step + 1
