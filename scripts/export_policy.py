"""Export a residual checkpoint for mc_rtc deployment: ONNX actor, manifest, C++ header and trace."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections.abc import Mapping
from dataclasses import asdict
from pathlib import Path
from typing import Any, cast

import mujoco
import numpy as np
import onnx
import torch
from deploy_header import HEADER_FILE, cpp_header
from evaluation.rollout import managed_env
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
from onnx.reference import ReferenceEvaluator

from mc_mjlab.actions.mc_rtc_residual_action import (
  McRtcResidualActionBase,
  McRtcResidualActionCfg,
)

FORMAT_VERSION = 3
MODEL_FILE = "policy.onnx"
ACTION_NAME = "mc_rtc_residual"
ACTOR_GROUP = "actor"
# The plugin computes each actor term from mc_rtc state; these name from which.
TERM_SOURCES = {
  "base_lin_vel": "real_root_lin_vel_b",
  "base_ang_vel": "real_root_ang_vel_b",
  "projected_gravity": "real_root_projected_gravity",
  "root_height": "real_root_height",
  "root_vertical_velocity": "real_root_vertical_velocity",
  "joint_pos": "encoder_pos_rel",
  "joint_vel": "encoder_vel_rel",
  "joint_torque": "joint_torque_fraction",
  "actions": "executed_residual",
  "controller_planned_com_vel": "control_com_velocity",
  "manipulation_phase": "datastore_scalars",
  "task_complete": "datastore_scalars",
  "left_foot_lin_vel": "real_site_lin_vel",
  "right_foot_lin_vel": "real_site_lin_vel",
}
DATASTORE_SCALARS = {
  "manipulation_phase": ["Locomanip::leftPhase", "Locomanip::rightPhase"],
  "task_complete": ["Locomanip::complete"],
}


def main() -> None:
  """Write policy.onnx, deploy.json, deploy.h and trace.json for one checkpoint."""
  args = _parse_args()
  args.out.mkdir(parents=True, exist_ok=True)
  model = args.out / MODEL_FILE

  cfg = _rollout_cfg(args.task, args.seed)
  with managed_env(cfg, args.device) as env:
    wrapped = RslRlVecEnvWrapper(env)
    runner = _load_runner(args.task, wrapped, args.checkpoint, cfg.seed, args.device)
    runner.export_policy_to_onnx(str(args.out), MODEL_FILE)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    manifest = _manifest(env, cfg, checkpoint, args)
    trace = _trace(
      env, wrapped, runner.get_inference_policy(device=args.device), args.steps
    )

  attach_metadata(model, _metadata(manifest))
  trace["reference_actions"] = evaluate_onnx(model, trace["observations"])
  error = max_abs_error(trace["reference_actions"], trace["actions"])
  if error > args.tolerance:
    raise SystemExit(f"{MODEL_FILE} differs from the runner policy by {error:.3g}")
  trace["reference_max_abs_error"] = error
  manifest["model"] = {"file": MODEL_FILE, "sha256": _sha256(model)}

  deploy = args.out / "deploy.json"
  _write_json(deploy, manifest, indent=1)
  (args.out / HEADER_FILE).write_text(cpp_header(manifest, _sha256(deploy)))
  _write_json(args.out / "trace.json", trace)
  steps = len(trace["actions"])
  print(
    f"wrote {args.out}: {MODEL_FILE}, deploy.json, {HEADER_FILE}, trace.json ({steps} steps)"
  )
  print(f"ONNX vs runner policy: max |error| {error:.3g}")


def _parse_args() -> argparse.Namespace:
  """Command line for one export."""
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--checkpoint", type=Path, required=True)
  parser.add_argument("--out", type=Path, required=True)
  parser.add_argument("--task", required=True)
  parser.add_argument("--steps", type=int, default=250)
  parser.add_argument("--seed", type=int, default=1001)
  parser.add_argument("--device", default="cuda:0")
  parser.add_argument("--tolerance", type=float, default=1e-5)
  return parser.parse_args()


def _rollout_cfg(task: str, seed: int) -> Any:
  """One deterministic env: no observation noise, no simulated encoder bias."""
  cfg = load_env_cfg(task)
  cfg.seed = seed
  cfg.scene.num_envs = 1
  cfg.observations[ACTOR_GROUP].enable_corruption = False
  cfg.events.pop("encoder_bias", None)

  action_cfg = cast(McRtcResidualActionCfg, cfg.actions[ACTION_NAME])
  action_cfg.num_workers = 1
  action_cfg.console_output = "none"
  return cfg


def _load_runner(
  task: str, wrapped: RslRlVecEnvWrapper, checkpoint: Path, seed: int, device: str
) -> Any:
  """The provenance-checking runner with the checkpoint's actor loaded."""
  runner_cls = load_runner_cls(task)
  if runner_cls is None:
    raise SystemExit(f"{task} has no provenance-checking runner")
  agent = asdict(load_rl_cfg(task))
  agent["seed"] = seed
  runner = runner_cls(wrapped, agent, device=device)
  runner.load(
    str(checkpoint), load_cfg={"actor": True}, strict=True, map_location=device
  )
  return runner


def _manifest(
  env: Any, cfg: Any, checkpoint: dict[str, Any], args: Any
) -> dict[str, Any]:
  """Everything the plugin needs that the model file and RobotModule cannot supply."""
  term = cast(McRtcResidualActionBase, env.action_manager.get_term(ACTION_NAME))
  robot = env.scene[term.cfg.entity_name]
  infos = checkpoint["infos"]
  provenance = infos.get("base_controller_provenance")
  if not provenance:
    raise SystemExit(
      "the checkpoint records no base controller provenance to deploy against"
    )
  action_cfg = cast(McRtcResidualActionCfg, cfg.actions[ACTION_NAME])

  return {
    "format_version": FORMAT_VERSION,
    "provenance": {
      "task": args.task,
      "checkpoint": str(args.checkpoint.resolve()),
      "checkpoint_sha256": _sha256(args.checkpoint),
      "iteration": int(checkpoint["iter"]),
      "policy_interface_sha256": infos["effective_training_manifest"].get(
        "policy_interface_sha256"
      ),
      "base_controller_provenance": provenance,
    },
    "timing": {
      "policy_dt": float(env.step_dt),
      "physics_dt": float(cfg.sim.mujoco.timestep),
      "decimation": int(cfg.decimation),
      "frameskip": int(action_cfg.frameskip),
    },
    "robot": {
      "mc_rtc_module": action_cfg.mc_rtc_robot_name,
      "root_body": _strip(env.sim.mj_model.body(robot.indexing.root_body_id).name),
    },
    "observation": {"terms": _observation_terms(env, term, robot)},
    "operating_limits": operating_limits(cfg.terminations),
    "residual": _residual(term),
  }


def operating_limits(terminations: Mapping[str, Any]) -> dict[str, float]:
  """Training's fall limits; a task disables a termination by setting it to None."""
  limits = {}
  collapsed = terminations.get("collapsed")
  if collapsed is not None:
    limits["minimum_root_height"] = float(collapsed.params["minimum_height"])
  fell_over = terminations.get("fell_over")
  if fell_over is not None:
    limits["maximum_base_tilt_deg"] = math.degrees(fell_over.params["limit_angle"])
  return limits


def _observation_terms(env: Any, term: Any, robot: Any) -> list[dict[str, Any]]:
  """Actor terms in concatenation order, each with what its C++ twin needs."""
  manager = env.observation_manager
  names = manager.active_terms[ACTOR_GROUP]
  cfgs = manager._group_obs_term_cfgs[ACTOR_GROUP]
  dims = manager.group_obs_term_dim[ACTOR_GROUP]

  terms = []
  for name, term_cfg, dim in zip(names, cfgs, dims, strict=True):
    if name not in TERM_SOURCES:
      raise SystemExit(
        f"actor term {name} has no mc_rtc source; add one before deploying"
      )
    history = max(int(term_cfg.history_length), 1)
    entry: dict[str, Any] = {
      "name": name,
      "source": TERM_SOURCES[name],
      "history": history,
      "frame_dim": math.prod(dim) // history,
    }
    entry |= _term_details(env, name, term_cfg, term, robot)
    terms.append(entry)
  return terms


def _term_details(
  env: Any, name: str, term_cfg: Any, term: Any, robot: Any
) -> dict[str, Any]:
  """Names, offsets and frames a term needs beyond its width."""
  if name in ("joint_pos", "joint_vel"):
    asset_cfg = term_cfg.params.get("asset_cfg")
    ids = slice(None) if asset_cfg is None else asset_cfg.joint_ids
    names = list(robot.joint_names)
    joints = names[ids] if isinstance(ids, slice) else [names[i] for i in ids]
    default = (
      robot.data.default_joint_pos
      if name == "joint_pos"
      else robot.data.default_joint_vel
    )
    return {"joints": joints, "default": default[0, ids].double().tolist()}

  if name == "joint_torque":
    instance = term_cfg.func
    joints = [term.target_names[i] for i in instance._cols.tolist()]
    return {"joints": joints, "limits": instance._limits.double().tolist()}

  if name == "actions":
    return {"joints": _residual_names(term)}

  if name in DATASTORE_SCALARS:
    return {"datastore": DATASTORE_SCALARS[name]}

  if TERM_SOURCES[name] == "real_site_lin_vel":
    return _site(env, term_cfg.params["sensor_name"])

  return {}


def _site(env: Any, sensor_name: str) -> dict[str, Any]:
  """The velocimeter's site: parent body and pose in it, MuJoCo wxyz."""
  model = env.sim.mj_model
  sensor = model.sensor(sensor_name)
  velocimeter = mujoco.mjtSensor.mjSENS_VELOCIMETER  # ty: ignore[unresolved-attribute]
  if int(sensor.type[0]) != int(velocimeter):
    raise SystemExit(f"{sensor_name} is not a velocimeter")
  site = model.site(int(sensor.objid[0]))
  return {
    "site": _strip(site.name),
    "body": _strip(model.body(int(site.bodyid[0])).name),
    "position": site.pos.tolist(),
    "quaternion_wxyz": site.quat.tolist(),
  }


def _residual(term: Any) -> dict[str, Any]:
  """Residual joints with their affine map, clip and the projection bounds."""
  ids = term.residual_ids.tolist()
  offset = term._offset
  offset = (
    offset[0] if isinstance(offset, torch.Tensor) else torch.full((len(ids),), offset)
  )
  return {
    "mode": "joint_position",
    "joints": _residual_names(term),
    "scale": term._scale[0].double().tolist(),
    "offset": offset.double().tolist(),
    "clip_lower": term._clip[0, :, 0].double().tolist(),
    "clip_upper": term._clip[0, :, 1].double().tolist(),
    "position_lower": term._position_lower[0, ids].double().tolist(),
    "position_upper": term._position_upper[0, ids].double().tolist(),
  }


def _residual_names(term: Any) -> list[str]:
  """Residual joint names in action-column order."""
  return [term.target_names[i] for i in term.residual_ids.tolist()]


def _metadata(manifest: dict[str, Any]) -> dict[str, str]:
  """ONNX metadata in the keys RL-QP's policy loader reads, plus the export identity."""
  provenance = manifest["provenance"]
  residual = manifest["residual"]
  return {
    "joint_names": ",".join(residual["joints"]),
    "action_scale": ",".join(repr(float(x)) for x in residual["scale"]),
    "observation_names": ",".join(t["name"] for t in manifest["observation"]["terms"]),
    "mc_mjlab_deploy_format": str(FORMAT_VERSION),
    "task": provenance["task"],
    "iteration": str(provenance["iteration"]),
    "checkpoint_sha256": provenance["checkpoint_sha256"],
  }


def attach_metadata(model: Path, metadata: Mapping[str, str]) -> None:
  """Replace the model's metadata entries with these, keeping the graph as exported."""
  proto = onnx.load(str(model))
  del proto.metadata_props[:]
  for key, value in metadata.items():
    proto.metadata_props.append(onnx.StringStringEntryProto(key=key, value=value))
  onnx.checker.check_model(proto)
  onnx.save(proto, str(model))


def evaluate_onnx(model: Path, observations: list[list[float]]) -> list[list[float]]:
  """The model file evaluated row by row in float32, as the plugin runs it."""
  session = ReferenceEvaluator(str(model))
  (name,) = session.input_names
  rows = np.asarray(observations, dtype=np.float32)
  outputs = [cast(list, session.run(None, {name: row[None, :]}))[0] for row in rows]
  return [np.asarray(out, dtype=float)[0].tolist() for out in outputs]


def _trace(env: Any, wrapped: Any, policy: Any, steps: int) -> dict[str, Any]:
  """Raw actor observations, policy outputs and the residual they produced."""
  term = cast(McRtcResidualActionBase, env.action_manager.get_term(ACTION_NAME))
  observations, actions, requested, executed = [], [], [], []

  obs = wrapped.get_observations()
  for _ in range(steps):
    with torch.inference_mode():
      action = policy(obs)
    observations.append(obs[ACTOR_GROUP][0].double().tolist())
    actions.append(action[0].double().tolist())

    obs, _, dones, _ = wrapped.step(action)
    requested.append(term.requested_physical_action[0].double().tolist())
    executed.append(term.executed_physical_action[0].double().tolist())
    if bool(dones[0]):
      break

  return {
    "observations": observations,
    "actions": actions,
    "requested_residual": requested,
    "executed_residual": executed,
  }


def max_abs_error(a: list, b: list) -> float:
  """Largest elementwise difference between two equally shaped nested lists."""
  return float(np.abs(np.asarray(a, dtype=float) - np.asarray(b, dtype=float)).max())


def _strip(name: str) -> str:
  """Drop mjlab's ``robot/`` entity prefix."""
  return name.split("/", 1)[-1]


def _sha256(path: Path) -> str:
  """Hex digest of a file."""
  return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_json(path: Path, data: dict[str, Any], indent: int | None = None) -> None:
  """JSON with an optional indent; the trace stays compact."""
  separators = None if indent else (",", ":")
  path.write_text(json.dumps(data, indent=indent, separators=separators) + "\n")


if __name__ == "__main__":
  main()
