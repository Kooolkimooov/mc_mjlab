"""The one guard a controller-specific task package registers behind."""

from __future__ import annotations

import warnings
from typing import TYPE_CHECKING

from mc_mjlab.bridge.config import get_controller_name
from mc_mjlab.utils.controller_install import controller_is_installed

if TYPE_CHECKING:
  from pathlib import Path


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
