"""Building the registered task ids from the active mc_rtc configuration."""

from __future__ import annotations

from pathlib import Path

from mc_mjlab.bridge.config import (
  get_controller_commit,
  get_controller_name,
  get_main_robot_name,
)

MC_MJLAB_PREFIX: str = "Mc-Mjlab-"


def get_task_name(dir_name: str, mc_rtc_config_path: Path, suffix: str = "") -> str:
  task_name: str = MC_MJLAB_PREFIX
  task_name += dir_name + "-"
  task_name += get_controller_name(mc_rtc_config_path) + "-"
  if commit := get_controller_commit(mc_rtc_config_path):
    task_name += commit + "-"
  task_name += get_main_robot_name(mc_rtc_config_path)
  if suffix:
    task_name += "-"
    task_name += suffix
  # A wrapped module's MainRobot carries its prefix: LMC/G1 becomes Lmc-G1.
  return task_name.title().replace("_", "-").replace("/", "-")
