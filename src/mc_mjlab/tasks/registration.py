"""The guards a controller- or robot-specific task package registers behind."""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Protocol, TypeVar

from mc_mjlab.bridge.config import get_controller_name, get_main_robot_name
from mc_mjlab.utils.controller_install import (
  controller_is_installed,
  robot_module_is_installed,
)


class _Profile(Protocol):
  @property
  def mc_rtc_yaml(self) -> Path: ...


ProfileT = TypeVar("ProfileT", bound=_Profile)


def controller_ships_tasks(mc_rtc_yaml: Path, task_dir: str) -> bool:
  """Whether the config's controller is installed, warning when it is not."""
  controller_name = get_controller_name(mc_rtc_yaml)
  if controller_is_installed(controller_name):
    return True

  # Its assets are read while the cfgs are built, so raising here would take every
  # other package's registration down too. docs/coupling.md#controller_is_installed
  warnings.warn(
    f"{controller_name} is not installed: no {task_dir} task is registered",
    RuntimeWarning,
    stacklevel=2,
  )
  return False


def registered_profiles(
  profiles: tuple[ProfileT, ...], task_dir: str
) -> tuple[ProfileT, ...]:
  """The profiles whose shared controller and own main robot the workspace ships."""
  if not profiles or not controller_ships_tasks(profiles[0].mc_rtc_yaml, task_dir):
    return ()
  return tuple(p for p in profiles if robot_ships_tasks(p.mc_rtc_yaml, task_dir))


def robot_ships_tasks(mc_rtc_yaml: Path, task_dir: str) -> bool:
  """Whether the config's MainRobot module is installed, warning when it is not."""
  robot = get_main_robot_name(mc_rtc_yaml)
  if robot_module_is_installed(robot):
    return True

  # A wrapper module such as LMC/G1 ships only on its controller's robot branch.
  warnings.warn(
    f"robot module {robot} is not installed: no {task_dir} task for it",
    RuntimeWarning,
    stacklevel=2,
  )
  return False
