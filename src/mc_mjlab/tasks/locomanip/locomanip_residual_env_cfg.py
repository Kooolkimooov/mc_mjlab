"""Trainable locomanip task: an RL residual on the cart-pushing controller."""

from __future__ import annotations

import functools
import math
import re
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from typing import Literal

from mjlab.entity import EntityCfg
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs import mdp as envs_mdp
from mjlab.envs.mdp import dr
from mjlab.managers.action_manager import ActionTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.metrics_manager import MetricsTermCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.scene import SceneCfg
from mjlab.sim import MujocoCfg, SimulationCfg
from mjlab.terrains import TerrainEntityCfg
from mjlab.utils.noise import UniformNoiseCfg as Unoise

from mc_mjlab import mdp
from mc_mjlab.actions.mc_rtc_residual_joint_position_actions import (
  McRtcResidualJointPositionActionCfg,
)
from mc_mjlab.bridge.controller_datastore import (
  CONTROL_COM,
  CONTROL_COM_VEL,
  PLANNED_ZMP,
)
from mc_mjlab.residuals.authority import TORQUE_FRACTION, hardware_residual_scales
from mc_mjlab.robots import robot_module as mc_rtc
from mc_mjlab.robots.registry import (
  RobotSpec,
  get_main_robot_spec,
  prepare_cfg_for_mc_rtc,
)
from mc_mjlab.tasks.locomanip import mdp as locomanip_mdp
from mc_mjlab.tasks.locomanip.cart import (
  cart_cfg,
  cart_floor_contact,
  cart_nominal_mass_kg,
  hand_cart_contact_sensors,
)
from mc_mjlab.tasks.locomanip.profiles import HRP5P, LocomanipProfile

#: 1 kHz physics, 500 Hz controller, 50 Hz policy; must divide by `FRAMESKIP`.
DECIMATION = 20
FRAMESKIP = 2

# One Locomanip controller per environment, built serially, plus its own cart:
# memory-bound, not GPU-bound. 85 MB each. docs/locomanip.md#num_envs
NUM_ENVS = 256
NUM_WORKERS = 64

# A 10 kg HRP5P cycle raises completion by 49.66 s; the cap adds 2 s for slower
# ones. docs/locomanip.md#EPISODE_LENGTH_S
EPISODE_LENGTH_S = HRP5P.episode_length_s

#: Authority for a joint with no hardware entry, in radians. Every residual joint
#: has one, so this only fills the partition. docs/locomanip.md#residual_fallback_scale
RESIDUAL_FALLBACK_SCALE = 0.01

#: `contact_dcm_stability` width, m. docs/locomanip.md#locomanip-safety-objective
CONTACT_DCM_STD = 0.10
#: `collapse_risk` starts this far above the collapse height, in metres.
COLLAPSE_WARNING_MARGIN = 0.08
#: Descent speed at which `collapse_risk` doubles, in m/s.
DOWNWARD_SPEED = 0.30
#: Roll/pitch rate `rapid_tilt` leaves uncharged, in rad/s.
FREE_TILT_RATE = 0.50
SOLE_VELOCIMETERS = ("left_foot_lin_vel", "right_foot_lin_vel")
SAFETY_HISTORY = 5

#: Price of a bounded request, magnitude and rate alike.
REQUEST_WEIGHT = -0.3
#: The registered position task's price: at -0.3 its exploration noise alone cost
#: 85% of the objective. docs/locomanip.md#POSITION_REQUEST_WEIGHT
POSITION_REQUEST_WEIGHT = -0.05

# 0.4 s at 50 Hz covers the hand-wrench filter and a footstep.
FORCE_HISTORY = 20

#: The two hands the controller grasps the cart with, in policy order.
HAND_FORCE_SENSORS = ("LeftHandForceSensor", "RightHandForceSensor")

ZMP_PARAMS = {
  "sensor_names": mdp.sensors.GROUND_CONTACT_SENSORS,
  "asset_cfg": SceneEntityCfg("robot"),
}

#: The planned ZMP inverts every contact, hands included. docs/locomanip.md#zmp_tracking
CONTACT_ZMP_PARAMS = {
  **ZMP_PARAMS,
  "contact_sensor_names": mdp.sensors.GROUND_CONTACT_SENSORS + HAND_FORCE_SENSORS,
}

#: Straddles the baseline's failure edge. docs/locomanip.md#cart_mass_range_kg
CART_MASS_RANGE_KG = locomanip_mdp.events.CART_MASS_RANGE_KG

#: Difficulty dial; baseline fails from ~650 kg. docs/locomanip.md#cart_push_friction
CART_PUSH_FRICTION = 0.05

FALL_LIMIT_ANGLE = math.radians(45.0)
#: Share of the nominal root height below which the robot counts as down.
MINIMUM_HEIGHT_FRACTION = 0.7

#: What `verify_locomanip.py` accepts as a placed cart. docs/locomanip.md#task_success
SUCCESS_POSITION_TOLERANCE_M = 0.15
SUCCESS_YAW_TOLERANCE_RAD = math.radians(10.0)

# 50 Hz is unreadable; every 10th step is 5 Hz. `MC_MJLAB_PRINT_RESIDUAL` retunes.
PLAY_PRINT_RESIDUAL_EVERY = 10


def locomanip_residual_env_cfg(
  profile: LocomanipProfile,
  play: bool = False,
  request_weight: float = POSITION_REQUEST_WEIGHT,
  apply_scale_gains: bool = True,
) -> ManagerBasedRlEnvCfg:
  """Build the trainable locomanip residual task, or its viewer variant."""
  cfg = make_locomanip_residual_env_cfg(
    profile=profile,
    episode_length_s=profile.episode_length_s,
    cart_mass_range_kg=profile.cart_mass_range_kg,
    request_weight=request_weight,
    residual_scale_gains=profile.residual_scale_gains if apply_scale_gains else None,
    console_output="single" if play else "none",
    print_residual_every=PLAY_PRINT_RESIDUAL_EVERY if play else 0,
  )
  if play:
    apply_play_overrides(cfg)
  return cfg


def apply_play_overrides(cfg: ManagerBasedRlEnvCfg) -> None:
  """Retune a trainable locomanip cfg for a one-robot viewer session."""
  cfg.scene.num_envs = 1
  # None, not 1: `--num-envs` is applied after this, so the pool has to size
  # itself from the env count it actually gets.
  cfg.actions[locomanip_mdp.accessors.ACTION_NAME].num_workers = None
  cfg.observations["actor"].enable_corruption = False
  _add_cart_mass_printout(cfg)


def _add_cart_mass_printout(cfg: ManagerBasedRlEnvCfg) -> None:
  """Announce each episode's drawn payload, which no viewer surfaces itself."""
  # Last in the dict, so it runs after `cart_payload` has drawn.
  if "cart_payload" not in cfg.events:
    return
  cfg.events["cart_payload_printout"] = EventTermCfg(
    func=locomanip_mdp.events.print_object_mass, mode="reset"
  )


def make_locomanip_residual_env_cfg(
  *,
  profile: LocomanipProfile = HRP5P,
  num_envs: int = NUM_ENVS,
  num_workers: int = NUM_WORKERS,
  episode_length_s: float = EPISODE_LENGTH_S,
  torque_fraction: float = TORQUE_FRACTION,
  residual_scale_gains: Mapping[str, float] | None = None,
  cart_pose_range: dict[str, tuple[float, float]] | None = None,
  cart_mass_range_kg: tuple[float, float] | None = CART_MASS_RANGE_KG,
  cart_push_friction: float = CART_PUSH_FRICTION,
  request_weight: float = REQUEST_WEIGHT,
  console_output: Literal["none", "single", "all"] = "none",
  print_residual_every: int = 0,
) -> ManagerBasedRlEnvCfg:
  """Assemble the managers from the builders below, one builder per manager."""
  mc_rtc_yaml = profile.mc_rtc_yaml
  robot_name, robot = get_main_robot_spec(mc_rtc_yaml)
  robot_cfg = prepare_cfg_for_mc_rtc(
    robot.cfg_fn(), names_collision_geoms=robot.names_collision_geoms
  )

  return ManagerBasedRlEnvCfg(
    scene=_scene(robot_cfg, num_envs, profile, cart_push_friction),
    actions=_actions(
      robot_name,
      robot,
      mc_rtc_yaml,
      torque_fraction,
      residual_scale_gains or {},
      num_workers,
      console_output,
      print_residual_every,
    ),
    observations=_observations(),
    rewards=_rewards(robot_name, request_weight),
    terminations=_terminations(robot_name),
    events=_events(cart_pose_range, cart_mass_range_kg),
    metrics=_metrics(),
    decimation=DECIMATION,
    episode_length_s=episode_length_s,
    sim=_sim(),
  )


def _scene(
  robot_cfg: EntityCfg,
  num_envs: int,
  profile: LocomanipProfile,
  cart_push_friction: float,
) -> SceneCfg:
  """The robot, the cart it pushes, and the ground they share."""
  return SceneCfg(
    num_envs=num_envs,
    terrain=TerrainEntityCfg(terrain_type="plane"),
    entities={
      "robot": robot_cfg,
      locomanip_mdp.accessors.OBJECT_ENTITY: cart_cfg(profile.cart_init_x),
    },
    # The cart's own directional friction pair needs the scene's ground plane.
    spec_fn=functools.partial(cart_floor_contact, push_friction=cart_push_friction),
    sensors=hand_cart_contact_sensors(profile.hand_bodies),
    env_spacing=5.0,
  )


def _actions(
  robot_name: str,
  robot: RobotSpec,
  mc_rtc_yaml: Path,
  torque_fraction: float,
  scale_gains: Mapping[str, float],
  num_workers: int | None,
  console_output: Literal["none", "single", "all"],
  print_residual_every: int,
) -> dict[str, ActionTermCfg]:
  """One position residual on top of the controller's joint targets."""
  # Per joint, not uniform: 0.01 rad is 27% of a knee's torque capacity and 4% of
  # a wrist's, and the wrists are what push. docs/locomanip.md#residual_fallback_scale
  scales = hardware_residual_scales(
    robot_name,
    "position",
    robot.get_residual_joints(),
    robot.pd_gains_path,
    robot.get_actuated_joints(),
    fallback=RESIDUAL_FALLBACK_SCALE,
  )
  if torque_fraction != TORQUE_FRACTION:
    scales = {
      pattern: value * torque_fraction / TORQUE_FRACTION
      for pattern, value in scales.items()
    }
  scales = _apply_scale_gains(scales, robot.get_residual_joints(), scale_gains)

  return {
    locomanip_mdp.accessors.ACTION_NAME: McRtcResidualJointPositionActionCfg(
      entity_name="robot",
      actuator_names=(".*",),
      residual_actuator_names=robot.get_residual_joints(),
      mc_rtc_config_path=str(mc_rtc_yaml),
      mc_rtc_robot_name=robot_name,
      required_controller=locomanip_mdp.accessors.REQUIRED_CONTROLLER,
      frameskip=FRAMESKIP,
      num_workers=num_workers,
      pd_gains_path=str(robot.pd_gains_path),
      controller_objects={"obj": locomanip_mdp.accessors.OBJECT_ENTITY},
      # Needs the controller's NoSensors override, or the feet drift on zero wrenches.
      controller_force_feedback=False,
      datastore_vectors_outputs=(
        locomanip_mdp.accessors.OBJECT_REFERENCE_POSITION,
        locomanip_mdp.accessors.OBJECT_REFERENCE_RPY,
        # The ZMP metric compares these two. docs/coupling.md#planned_zmp
        PLANNED_ZMP,
        CONTROL_COM,
        CONTROL_COM_VEL,
      ),
      datastore_scalar_outputs=(
        locomanip_mdp.accessors.LEFT_PHASE,
        locomanip_mdp.accessors.RIGHT_PHASE,
        locomanip_mdp.accessors.COMPLETE,
      ),
      # The dict partitions every actuator; an unmatched joint would silently get
      # scale 1.0 and no clip. docs/residual-authority.md#residual_scales
      scale=scales,
      clip={pattern: (-value, value) for pattern, value in scales.items()},
      console_output=console_output,
      print_residual_every=print_residual_every,
    )
  }


def _apply_scale_gains(
  scales: dict[str, float],
  residual_joints: tuple[str, ...],
  gains: Mapping[str, float],
) -> dict[str, float]:
  """Multiply the residual joints each regex matches; a regex matching none raises."""
  scaled = dict(scales)
  for pattern, gain in gains.items():
    matched = [joint for joint in residual_joints if re.fullmatch(pattern, joint)]
    if not matched:
      raise ValueError(f"scale gain {pattern!r} matches no residual joint")
    for joint in matched:
      scaled[re.escape(joint)] *= gain
  return scaled


def _observations() -> dict[str, ObservationGroupCfg]:
  """Balance state for the actor and ground truth for the critic."""
  # Noise levels are residual_balance's, measured on this robot, except
  # joint_torque's, measured here. docs/observations.md
  terms = {
    "base_lin_vel": ObservationTermCfg(
      func=envs_mdp.base_lin_vel, noise=Unoise(n_min=-0.02, n_max=0.02)
    ),
    "base_ang_vel": ObservationTermCfg(
      func=envs_mdp.base_ang_vel,
      noise=Unoise(n_min=-0.03, n_max=0.03),
      history_length=SAFETY_HISTORY,
    ),
    "projected_gravity": ObservationTermCfg(
      func=envs_mdp.projected_gravity, noise=Unoise(n_min=-0.05, n_max=0.05)
    ),
    "root_height": ObservationTermCfg(
      func=locomanip_mdp.observations.root_height,
      noise=Unoise(n_min=-0.01, n_max=0.01),
    ),
    "root_vertical_velocity": ObservationTermCfg(
      func=locomanip_mdp.observations.root_vertical_velocity,
      noise=Unoise(n_min=-0.02, n_max=0.02),
      history_length=SAFETY_HISTORY,
    ),
    # `biased=True` is what makes the `encoder_bias` startup event take effect.
    "joint_pos": ObservationTermCfg(
      func=envs_mdp.joint_pos_rel,
      noise=Unoise(n_min=-0.01, n_max=0.01),
      params={"biased": True},
    ),
    "joint_vel": ObservationTermCfg(
      func=envs_mdp.joint_vel_rel, noise=Unoise(n_min=-0.05, n_max=0.05)
    ),
    "joint_torque": ObservationTermCfg(
      func=mdp.observations.joint_torque,
      noise=Unoise(n_min=-0.005, n_max=0.005),
      history_length=SAFETY_HISTORY,
    ),
    "actions": ObservationTermCfg(
      func=mdp.observations.executed_action, history_length=SAFETY_HISTORY
    ),
    "controller_planned_com_vel": ObservationTermCfg(
      func=mdp.observations.controller_planned_com_velocity,
      history_length=SAFETY_HISTORY,
    ),
    "manipulation_phase": ObservationTermCfg(
      func=locomanip_mdp.observations.manipulation_phase
    ),
    "task_complete": ObservationTermCfg(func=locomanip_mdp.observations.task_complete),
    **{
      name: ObservationTermCfg(
        func=envs_mdp.builtin_sensor,
        params={"sensor_name": f"robot/{name}"},
        history_length=SAFETY_HISTORY,
      )
      for name in SOLE_VELOCIMETERS
    },
  }

  # Copy the terms rather than rebuilding them from `func`/`params`: a rebuild
  # silently drops every other field, history included.
  critic_terms = {
    name: replace(term, noise=None, params=dict(term.params))
    for name, term in terms.items()
  }
  critic_terms["joint_pos"] = replace(critic_terms["joint_pos"], params={})

  # Privileged: exogenous, and the single largest source of return variance here.
  critic_terms |= {
    "object_mass": ObservationTermCfg(func=locomanip_mdp.observations.object_mass),
    "hand_contact_force": ObservationTermCfg(
      func=locomanip_mdp.observations.hand_contact_force,
      history_length=FORCE_HISTORY,
    ),
    "com_state": ObservationTermCfg(func=locomanip_mdp.observations.com_state),
    "measured_zmp_offset": ObservationTermCfg(func=mdp.sensors.measured_zmp_offset),
  }
  return {
    "actor": ObservationGroupCfg(
      terms=terms, concatenate_terms=True, enable_corruption=True
    ),
    "critic": ObservationGroupCfg(
      terms=critic_terms, concatenate_terms=True, enable_corruption=False
    ),
  }


def _rewards(robot_name: str, request_weight: float) -> dict[str, RewardTermCfg]:
  """Reward dynamic balance and charge near falls and unsafe contact."""
  minimum_height = minimum_root_height(robot_name)
  return {
    "contact_dcm_stability": RewardTermCfg(
      func=locomanip_mdp.rewards.contact_dcm_stability,
      weight=1.0,
      params={**CONTACT_ZMP_PARAMS, "std": CONTACT_DCM_STD},
    ),
    "termination_penalty": RewardTermCfg(func=envs_mdp.is_terminated, weight=-200.0),
    "upright": RewardTermCfg(func=envs_mdp.flat_orientation_l2, weight=-2.0),
    "collapse_risk": RewardTermCfg(
      func=locomanip_mdp.rewards.collapse_risk,
      weight=-2.0,
      params={
        "minimum_height": minimum_height,
        "warning_margin": COLLAPSE_WARNING_MARGIN,
        "downward_speed": DOWNWARD_SPEED,
      },
    ),
    "rapid_tilt": RewardTermCfg(
      func=locomanip_mdp.rewards.rapid_tilt,
      weight=-0.2,
      params={"free_rate": FREE_TILT_RATE},
    ),
    "foot_slip": RewardTermCfg(
      func=mdp.rewards.foot_slip,
      weight=-1.0,
      params={**ZMP_PARAMS, "velocimeter_names": SOLE_VELOCIMETERS},
    ),
    "residual_magnitude": RewardTermCfg(
      func=mdp.rewards.requested_action_l2, weight=request_weight
    ),
    "residual_rate": RewardTermCfg(
      func=mdp.rewards.requested_action_rate_l2, weight=request_weight
    ),
  }


def minimum_root_height(robot_name: str) -> float:
  """Root height, in metres, below which this robot has collapsed."""
  return MINIMUM_HEIGHT_FRACTION * mc_rtc.get_default_root_position(robot_name)[2]


def _terminations(robot_name: str) -> dict[str, TerminationTermCfg]:
  """Falls end the episode; a dead worker only truncates it."""
  return {
    "time_out": TerminationTermCfg(func=envs_mdp.time_out, time_out=True),
    "fell_over": TerminationTermCfg(
      func=envs_mdp.bad_orientation, params={"limit_angle": FALL_LIMIT_ANGLE}
    ),
    "collapsed": TerminationTermCfg(
      func=mdp.terminations.collapsed,
      params={
        "minimum_height": minimum_root_height(robot_name),
        "limit_angle": FALL_LIMIT_ANGLE,
      },
    ),
    "task_complete": TerminationTermCfg(
      func=locomanip_mdp.terminations.task_complete, time_out=True
    ),
    "controller_failed": TerminationTermCfg(func=mdp.terminations.controller_failed),
    # Exogenous, so bootstrap instead of charging the fall penalty to the policy.
    # docs/coupling.md#worker-failure-is-a-truncation
    "controller_worker_failed": TerminationTermCfg(
      func=mdp.terminations.controller_worker_failed, time_out=True
    ),
  }


def _events(
  cart_pose_range: dict[str, tuple[float, float]] | None,
  cart_mass_range_kg: tuple[float, float] | None,
) -> dict[str, EventTermCfg]:
  """Reset the scene, and vary the cart whose mass the controller cannot see."""
  # Must come first and must not be dropped: declaring `events` replaces mjlab's
  # default, and this is the only term that resets joints.
  events = {
    "reset_scene_to_default": EventTermCfg(
      func=envs_mdp.reset_scene_to_default, mode="reset"
    ),
    "encoder_bias": EventTermCfg(
      func=dr.encoder_bias,
      mode="startup",
      params={"asset_cfg": SceneEntityCfg("robot"), "bias_range": (-0.01, 0.01)},
    ),
  }
  if cart_pose_range is not None:
    events["reset_cart"] = EventTermCfg(
      func=envs_mdp.reset_root_state_uniform,
      mode="reset",
      params={
        "pose_range": cart_pose_range,
        "velocity_range": {},
        "asset_cfg": SceneEntityCfg(locomanip_mdp.accessors.OBJECT_ENTITY),
      },
    )
  if cart_mass_range_kg is not None:
    events["cart_payload"] = EventTermCfg(
      func=dr.pseudo_inertia,
      mode="reset",
      params={
        # Needs mujoco-warp >= 3.11. docs/locomanip.md#cart_mass_range_kg
        # Against the asset's own mass, read now: the draw is absolute
        # kilograms whatever the XML says. docs/locomanip.md#cart_mass_range_kg
        "alpha_range": locomanip_mdp.events.mass_alpha_range(
          cart_mass_range_kg, cart_nominal_mass_kg()
        ),
        # Flat in kilograms, not log-uniform: keeps grasp-shoved light carts rare.
        "distribution": locomanip_mdp.events.FLAT_MASS,
        "asset_cfg": SceneEntityCfg(
          locomanip_mdp.accessors.OBJECT_ENTITY,
          body_names=(locomanip_mdp.accessors.OBJECT_BODY,),
        ),
      },
    )
  return events


def _metrics() -> dict[str, MetricsTermCfg]:
  """Length-independent readouts; episode reward sums cannot replace these."""
  return {
    "contact_dcm_stability": MetricsTermCfg(
      func=locomanip_mdp.rewards.contact_dcm_stability,
      params={**CONTACT_ZMP_PARAMS, "std": CONTACT_DCM_STD},
      reduce="mean",
    ),
    "forward_cart_lag": MetricsTermCfg(
      func=locomanip_mdp.metrics.forward_cart_lag, reduce="max"
    ),
    "object_position_error": MetricsTermCfg(
      func=locomanip_mdp.metrics.object_position_error
    ),
    # Read tracking quality as `zmp_error / zmp_grounded`, never zmp_error alone.
    "zmp_error": MetricsTermCfg(
      func=mdp.metrics.zmp_error, params=dict(CONTACT_ZMP_PARAMS)
    ),
    "zmp_grounded": MetricsTermCfg(
      func=mdp.metrics.zmp_grounded, params=dict(ZMP_PARAMS)
    ),
    "object_yaw_error": MetricsTermCfg(func=locomanip_mdp.metrics.object_yaw_error),
    # `task_complete` is the FSM's own verdict; `task_success` is the physical
    # one, and they are not the same. docs/locomanip.md#task_success
    "task_complete": MetricsTermCfg(
      func=locomanip_mdp.metrics.task_complete, reduce="last"
    ),
    "safe_completion": MetricsTermCfg(
      func=locomanip_mdp.metrics.safe_completion, reduce="last"
    ),
    "robot_displacement": MetricsTermCfg(
      func=locomanip_mdp.metrics.robot_displacement, reduce="last"
    ),
    "task_success": MetricsTermCfg(
      func=locomanip_mdp.metrics.task_success,
      params={
        "position_tolerance_m": SUCCESS_POSITION_TOLERANCE_M,
        "yaw_tolerance_rad": SUCCESS_YAW_TOLERANCE_RAD,
      },
      reduce="last",
    ),
    "hands_released": MetricsTermCfg(
      func=locomanip_mdp.metrics.hands_released, reduce="last"
    ),
    # Every readout above has to be stratified by this. docs/locomanip.md#cart_mass_range_kg
    "cart_mass": MetricsTermCfg(func=locomanip_mdp.metrics.cart_mass, reduce="last"),
  }


def _sim() -> SimulationCfg:
  """mc_mujoco's solver settings, with the Jacobian the cart forces."""
  return SimulationCfg(
    njmax=1500,
    nconmax=100,
    mujoco=MujocoCfg(
      timestep=0.001,
      integrator="euler",
      solver="newton",
      iterations=50,
      tolerance=1e-10,
      # HRP5P plus the free cart is 65 velocities, over Warp's dense limit of 60.
      jacobian="sparse",
    ),
  )
