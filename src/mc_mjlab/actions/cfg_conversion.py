"""Rebuild one action cfg as a subclass that adds fields to it."""

from __future__ import annotations

from dataclasses import fields
from typing import TYPE_CHECKING, Any, TypeVar

if TYPE_CHECKING:
  from mjlab.managers.action_manager import ActionTermCfg

CfgT = TypeVar("CfgT")


def convert_action_cfg(
  base: ActionTermCfg, cfg_cls: type[CfgT], **changes: Any
) -> CfgT:
  """Carry every field of ``base`` into ``cfg_cls``, then apply ``changes``."""
  carried = {field.name: getattr(base, field.name) for field in fields(base)}
  return cfg_cls(**{**carried, **changes})
