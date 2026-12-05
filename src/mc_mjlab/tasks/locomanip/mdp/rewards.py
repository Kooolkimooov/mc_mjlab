"""Balance and safety rewards only the Locomanip task scores."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from mjlab.utils.lab_api.math import euler_xyz_from_quat

from mc_mjlab.mdp.sensors import contact_zmp_sensors
from mc_mjlab.tasks.locomanip.mdp import accessors
from mc_mjlab.tasks.locomanip.mdp.observations import (
  root_height,
  root_vertical_velocity,
)
from mc_mjlab.tasks.locomanip.mdp.walking import ForwardProgress, walking_gate

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.managers.manager_base import ManagerTermBaseCfg
  from mjlab.managers.scene_entity_config import SceneEntityCfg


class contact_dcm_stability:
  """Score commanded CoM motion against the net contact wrench."""

  def __init__(self, cfg: ManagerTermBaseCfg, env: ManagerBasedRlEnv) -> None:
    self._contacts, self._ground = contact_zmp_sensors(
      env,
      cfg.params["sensor_names"],
      cfg.params.get("contact_sensor_names"),
      cfg.params["asset_cfg"].name,
    )

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    sensor_names: tuple[str, ...],
    asset_cfg: SceneEntityCfg,
    std: float,
    contact_sensor_names: tuple[str, ...] | None = None,
    action_name: str = accessors.ACTION_NAME,
    min_normal_force: float = 20.0,
  ) -> torch.Tensor:
    del sensor_names, asset_cfg, contact_sensor_names  # Resolved at init.
    error, _ = self._contacts.dcm_offset(env, action_name, min_normal_force)
    _, normal_force = self._ground.measured_offset(env, min_normal_force)
    # Unloaded feet have no centre of pressure, so they score nothing rather than
    # a free maximum. docs/locomanip.md#locomanip-safety-objective
    return torch.exp(-error.square() / std**2) * (normal_force >= min_normal_force)


class walking_contact_dcm_stability:
  """contact_dcm_stability, paid during Hold only while the robot keeps walking."""

  def __init__(self, cfg: ManagerTermBaseCfg, env: ManagerBasedRlEnv) -> None:
    self._stability = contact_dcm_stability(cfg, env)
    steps = round(cfg.params["window_s"] / env.step_dt)
    self._progress = ForwardProgress(env.num_envs, steps, env.device)
    self._hold_steps = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    """Forget the window and the Hold time of the environments that reset."""
    self._progress.reset(env_ids)
    self._hold_steps[slice(None) if env_ids is None else env_ids] = 0

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    sensor_names: tuple[str, ...],
    asset_cfg: SceneEntityCfg,
    std: float,
    min_speed_m_s: float,
    window_s: float,
    walk_onset_s: float,
    contact_sensor_names: tuple[str, ...] | None = None,
    action_name: str = accessors.ACTION_NAME,
    min_normal_force: float = 20.0,
  ) -> torch.Tensor:
    stability = self._stability(
      env,
      sensor_names=sensor_names,
      asset_cfg=asset_cfg,
      std=std,
      contact_sensor_names=contact_sensor_names,
      action_name=action_name,
      min_normal_force=min_normal_force,
    )

    holding = accessors.holding(env, action_name) > 0
    self._hold_steps = torch.where(holding, self._hold_steps + 1, 0)
    root = env.scene[accessors.ROBOT_ENTITY].data
    _, _, yaw = euler_xyz_from_quat(root.root_link_quat_w)
    progress = self._progress.update(root.root_link_pos_w[:, :2], yaw)

    # A product, not a bonus: a stalled step earns nothing however stable it is.
    hold_s = self._hold_steps * env.step_dt
    gate = walking_gate(progress, hold_s, min_speed_m_s, window_s, walk_onset_s)
    return stability * gate


def collapse_risk(
  env: ManagerBasedRlEnv,
  minimum_height: float,
  warning_margin: float,
  downward_speed: float,
) -> torch.Tensor:
  """Penalize a low root earlier when it is still descending."""
  shortfall = minimum_height + warning_margin - root_height(env).squeeze(-1)
  proximity = (shortfall / warning_margin).clamp(min=0.0, max=1.0)
  descent = (-root_vertical_velocity(env).squeeze(-1) / downward_speed).clamp(
    min=0.0, max=1.0
  )
  return proximity.square() * (1.0 + descent)


def rapid_tilt(env: ManagerBasedRlEnv, free_rate: float) -> torch.Tensor:
  """Charge only roll and pitch rates above the normal motion band."""
  velocity = env.scene[accessors.ROBOT_ENTITY].data.root_link_ang_vel_b[:, :2]
  rate = torch.linalg.vector_norm(velocity, dim=-1)
  return (rate - free_rate).clamp(min=0.0).square()
