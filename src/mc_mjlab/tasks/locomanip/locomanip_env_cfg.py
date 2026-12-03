"""Play-only reach, grasp, push and release scene, one robot per profile."""

from __future__ import annotations

from typing import cast

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs import mdp as env_mdp
from mjlab.managers.termination_manager import TerminationTermCfg

from mc_mjlab import mdp
from mc_mjlab.actions.mc_rtc_residual_action import McRtcResidualActionCfg
from mc_mjlab.bridge.config import get_main_robot_name
from mc_mjlab.tasks.locomanip.cart import (
  cart_cfg,
  cart_floor_contact,
  hand_cart_contact_sensors,
)
from mc_mjlab.tasks.locomanip.locomanip_residual_env_cfg import (
  FALL_LIMIT_ANGLE,
  minimum_root_height,
)
from mc_mjlab.tasks.locomanip.mdp import accessors
from mc_mjlab.tasks.locomanip.profiles import LocomanipProfile
from mc_mjlab.tasks.zero_residual.zero_residual_env_cfg import (
  ACTION_NAME,
  make_zero_residual_env_cfg,
)


def locomanip_env_cfg(
  profile: LocomanipProfile, play: bool = False
) -> ManagerBasedRlEnvCfg:
  """Build one zero-residual position-controlled cart-pushing environment."""
  cfg = make_zero_residual_env_cfg(
    "position",
    num_envs=1,
    num_workers=1,
    mc_rtc_yaml=profile.mc_rtc_yaml,
    console_output="single" if play else "none",
  )
  cfg.scene.entities[accessors.OBJECT_ENTITY] = cart_cfg(profile.cart_init_x)
  cfg.scene.spec_fn = cart_floor_contact
  cfg.scene.sensors = hand_cart_contact_sensors(profile.hand_bodies)
  cfg.scene.env_spacing = 5.0
  cfg.episode_length_s = 60.0
  cfg.sim.mujoco.jacobian = "sparse"

  action = cast(McRtcResidualActionCfg, cfg.actions[ACTION_NAME])
  # Fake force sensors read zero, as under mc_mujoco.
  action.controller_force_feedback = profile.real_force_sensors
  action.controller_objects = {"obj": accessors.OBJECT_ENTITY}
  action.datastore_vectors_outputs = (
    accessors.OBJECT_REFERENCE_POSITION,
    accessors.OBJECT_REFERENCE_RPY,
  )
  action.datastore_scalar_outputs = (
    accessors.LEFT_PHASE,
    accessors.RIGHT_PHASE,
    accessors.COMPLETE,
  )

  minimum_height = minimum_root_height(get_main_robot_name(profile.mc_rtc_yaml))
  cfg.terminations = {
    "time_out": TerminationTermCfg(func=env_mdp.time_out, time_out=True),
    "fell_over": TerminationTermCfg(
      func=env_mdp.bad_orientation,
      params={"limit_angle": FALL_LIMIT_ANGLE},
    ),
    "collapsed": TerminationTermCfg(
      func=mdp.terminations.collapsed,
      params={"minimum_height": minimum_height, "limit_angle": FALL_LIMIT_ANGLE},
    ),
    "controller_failed": TerminationTermCfg(
      func=mdp.terminations.controller_failed,
      params={"action_name": ACTION_NAME},
    ),
    "controller_worker_failed": TerminationTermCfg(
      func=mdp.terminations.controller_worker_failed,
      params={"action_name": ACTION_NAME},
      time_out=True,
    ),
  }
  return cfg
