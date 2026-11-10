"""Capture the external mc_rtc files that define a run's base controller."""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path
from typing import cast

from mjlab.rl import RslRlVecEnvWrapper

from mc_mjlab.actions.mc_rtc_residual_action import McRtcResidualActionCfg
from mc_mjlab.bridge.config import get_controller_name, get_main_robot_name
from mc_mjlab.rl.controller_artifacts import collect_controller_artifacts
from mc_mjlab.robots.robot_module import get_robot_module
from mc_mjlab.utils.controller_install import (
  controller_config_paths,
  user_controller_config_paths,
)


def _file_record(role: str, path: Path) -> dict[str, str | bool]:
  """Capture one provenance file as content plus a stable digest."""
  path = path.expanduser().resolve()
  if not path.is_file():
    return {"role": role, "source": str(path), "present": False}
  content = path.read_text(errors="replace")
  return {
    "role": role,
    "source": str(path),
    "present": True,
    "sha256": hashlib.sha256(content.encode()).hexdigest(),
    "content": content,
  }


def collect_controller_provenance(env: RslRlVecEnvWrapper) -> dict:
  """Collect all non-checkpoint inputs that define the base controller."""
  action_cfg = cast(
    McRtcResidualActionCfg, env.unwrapped.cfg.actions["mc_rtc_residual"]
  )
  project_cfg = Path(action_cfg.mc_rtc_config_path)
  controller_name = get_controller_name(project_cfg)
  records = [
    _file_record("project_mc_rtc", project_cfg),
    _file_record("user_mc_rtc", Path.home() / ".config/mc_rtc/mc_rtc.yaml"),
  ]
  if action_cfg.pd_gains_path is not None:
    records.append(_file_record("pd_gains", Path(action_cfg.pd_gains_path)))
  records.extend(
    _file_record(f"controller_config_{index}", path)
    for index, path in enumerate(controller_config_paths(controller_name))
  )
  records.extend(
    _file_record(f"user_controller_config_{index}", path)
    for index, path in enumerate(user_controller_config_paths(controller_name))
  )
  return {
    "controller_name": controller_name,
    "robot_module": _main_robot_module(project_cfg),
    "files": records,
    "artifacts": collect_controller_artifacts(controller_name),
  }


def _main_robot_module(project_cfg: Path) -> str:
  """The module name mc_rtc keys the main robot's controller files by."""
  name = get_robot_module(get_main_robot_name(project_cfg)).name
  return name.decode() if isinstance(name, bytes) else str(name)


def materialize_provenance(provenance: dict, log_dir: Path) -> None:
  """Write readable copies alongside the run's ordinary parameter dump."""
  output_dir = log_dir / "base_controller_config"
  output_dir.mkdir(parents=True, exist_ok=True)
  manifest = {
    "controller_name": provenance["controller_name"],
    "robot_module": provenance.get("robot_module"),
    "files": [],
    "artifacts": provenance.get("artifacts", []),
  }
  for index, record in enumerate(provenance["files"]):
    public_record = {key: value for key, value in record.items() if key != "content"}
    if record["present"]:
      source = Path(record["source"])
      snapshot = f"{index:02d}_{record['role']}{source.suffix}"
      shutil.copy2(source, output_dir / snapshot)
      public_record["snapshot"] = snapshot
    manifest["files"].append(public_record)
  (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


def provenance_signature(provenance: dict, robot_module: str | None = None) -> tuple:
  """Reduce provenance to the values that affect reproducibility."""
  robot_module = robot_module or provenance.get("robot_module")
  controller_name = provenance["controller_name"]

  # Both sides are reduced here, so an absent file is simply not a record: a role
  # added after a checkpoint leaves it loadable, while a file appearing under one
  # still trips the comparison. docs/coupling.md#user_controller_config_paths
  files = sorted(
    (_record_key(record), record["sha256"])
    for record in provenance["files"]
    if record["present"] and _configures(record, controller_name, robot_module)
  )
  artifacts = tuple(record["sha256"] for record in provenance.get("artifacts", []))
  return controller_name, tuple(files), artifacts


def provenance_matches(saved: dict, current: dict) -> bool:
  """Compare binaries when recorded while preserving older checkpoints."""
  width = 3 if "artifacts" in saved else 2
  # The active robot decides for both: a checkpoint never recorded its own.
  robot_module = current.get("robot_module")
  return (
    provenance_signature(saved, robot_module)[:width]
    == provenance_signature(current, robot_module)[:width]
  )


def _record_key(record: dict) -> tuple[str, str]:
  """Name a record by role and file, never by its position in a directory listing."""
  role, _, index = record["role"].rpartition("_")
  if not index.isdigit() or "source" not in record:
    return record["role"], ""
  return role, Path(record["source"]).name


def _configures(record: dict, controller_name: str, robot_module: str | None) -> bool:
  """Whether mc_rtc reads this file when the main robot is this module."""
  if robot_module is None or "source" not in record:
    return True
  source = Path(record["source"])
  per_robot = source.parent.name == controller_name and record["role"].startswith(
    ("controller_config_", "user_controller_config_")
  )
  return not per_robot or source.stem == robot_module
