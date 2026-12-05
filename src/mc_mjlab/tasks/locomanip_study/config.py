"""Typed variants of the safe-completion study control, all at original authority."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

from mc_mjlab.actions.cfg_conversion import convert_action_cfg
from mc_mjlab.actions.grouped_residual_action import (
  GroupedResidualJointPositionActionCfg,
)
from mc_mjlab.actions.mc_rtc_residual_joint_position_actions import (
  McRtcResidualJointPositionActionCfg,
)
from mc_mjlab.tasks.locomanip.cart import cart_nominal_mass_kg
from mc_mjlab.tasks.locomanip.locomanip_ppo_cfg import locomanip_ppo_cfg
from mc_mjlab.tasks.locomanip.locomanip_residual_env_cfg import (
  locomanip_residual_env_cfg,
)
from mc_mjlab.tasks.locomanip.mdp import rewards as locomanip_rewards
from mc_mjlab.tasks.locomanip.mdp.accessors import ACTION_NAME
from mc_mjlab.tasks.locomanip.mdp.events import mass_alpha_range
from mc_mjlab.tasks.locomanip.profiles import HRP5P, LocomanipProfile

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnvCfg
  from mjlab.rl import RslRlOnPolicyRunnerCfg

#: HRP5P joint groups the phase probe excites, as actuator-name regexes.
STUDY_GROUPS = {"arms": r"[LR](S[CPRY]|EP)", "waist": r"W[PRY]"}
#: Discrete actor channels that stay instantaneous under observation history.
INSTANTANEOUS_TERMS = frozenset({"manipulation_phase", "task_complete"})

#: Discount whose weight on the release fall survives Hold. Read with the two below.
CREDIT_GAMMA = 0.999
#: Fixed latent std: the learned one sat on its 0.05 floor in every run.
CREDIT_STD = 0.15
#: The band where a residual can change the outcome, in kilograms.
CREDIT_MASS_RANGE_KG = (550.0, 800.0)


@dataclass(frozen=True)
class WalkGate:
  """The Hold-phase walk the stability reward is paid for."""

  min_speed_m_s: float
  window_s: float
  onset_s: float


@dataclass(frozen=True)
class StudySpec:
  """One change to the control: residual joints, grouping, history or credit."""

  suffix: str
  groups: tuple[str, ...] = ()
  coordinated: bool = False
  history_frames: int = 0
  cart_mass_range_kg: tuple[float, float] | None = None
  gamma: float | None = None
  fixed_std: float | None = None
  walk_gate: WalkGate | None = None


CONTROL = StudySpec("control")
ARMS_WAIST = StudySpec("arms-waist", groups=("arms", "waist"))
COORDINATED = StudySpec("coordinated", groups=("arms", "waist"), coordinated=True)
HISTORY_10 = StudySpec("history-10", history_frames=10)
HISTORY_20 = StudySpec("history-20", history_frames=20)
# One bundle, not three variants. docs/locomanip-study-plan.md#credit-variant
CREDIT = StudySpec(
  "credit",
  cart_mass_range_kg=CREDIT_MASS_RANGE_KG,
  gamma=CREDIT_GAMMA,
  fixed_std=CREDIT_STD,
)
SPECS = (CONTROL, ARMS_WAIST, COORDINATED, HISTORY_10, HISTORY_20, CREDIT)

#: G1's credit band: HRP5P's scaled by the edges' ratio, 22.3 / 650 kg.
G1_CREDIT_MASS_RANGE_KG = (19.0, 27.5)
# The credit bundle on G1, nothing else changed. docs/locomanip-study-plan.md#g1_credit
G1_CREDIT = replace(CREDIT, cart_mass_range_kg=G1_CREDIT_MASS_RANGE_KG)
# Seeds 44 and 45 stood still for stability. docs/locomanip-study-plan.md#g1_walk_gate
G1_WALK_GATE = WalkGate(min_speed_m_s=0.02, window_s=3.0, onset_s=2.8)
G1_CREDIT_WALK = replace(G1_CREDIT, suffix="credit-walk", walk_gate=G1_WALK_GATE)
G1_SPECS = (G1_CREDIT, G1_CREDIT_WALK)


def study_cfg(
  spec: StudySpec, play: bool = False, profile: LocomanipProfile = HRP5P
) -> ManagerBasedRlEnvCfg:
  """The original-scale control with only the spec's change applied."""
  cfg = locomanip_residual_env_cfg(profile, play=play, apply_scale_gains=False)
  if spec.history_frames:
    _apply_history(cfg, spec.history_frames)
  if spec.groups:
    _narrow_residual(cfg, spec)
  if spec.cart_mass_range_kg is not None:
    _narrow_payload(cfg, spec.cart_mass_range_kg)
  if spec.walk_gate is not None:
    _gate_stability(cfg, spec.walk_gate)
  return cfg


def study_ppo_cfg(spec: StudySpec, experiment_name: str) -> RslRlOnPolicyRunnerCfg:
  """The shared PPO settings with only the spec's discount and exploration applied."""
  cfg = locomanip_ppo_cfg(experiment_name=experiment_name)
  if spec.gamma is not None:
    cfg.algorithm.gamma = spec.gamma
  if spec.fixed_std is None:
    return cfg

  cfg.actor.distribution_cfg = {
    **(cfg.actor.distribution_cfg or {}),
    "init_std": spec.fixed_std,
    "std_range": (spec.fixed_std, spec.fixed_std),
    "learn_std": False,
  }
  return cfg


def _apply_history(cfg: ManagerBasedRlEnvCfg, frames: int) -> None:
  """Give every continuous actor channel, and its critic copy, the same history."""
  actor = cfg.observations["actor"].terms
  shared = [name for name in actor if name not in INSTANTANEOUS_TERMS]
  for group in ("actor", "critic"):
    terms = cfg.observations[group].terms
    for name in shared:
      terms[name] = replace(terms[name], history_length=frames)


def _narrow_residual(cfg: ManagerBasedRlEnvCfg, spec: StudySpec) -> None:
  action = cfg.actions[ACTION_NAME]
  assert type(action) is McRtcResidualJointPositionActionCfg
  joints = tuple(STUDY_GROUPS[g] for g in spec.groups)
  if not spec.coordinated:
    cfg.actions[ACTION_NAME] = replace(action, residual_actuator_names=joints)
    return

  cfg.actions[ACTION_NAME] = convert_action_cfg(
    action,
    GroupedResidualJointPositionActionCfg,
    residual_actuator_names=joints,
    residual_groups=tuple((pattern,) for pattern in joints),
  )


def _narrow_payload(
  cfg: ManagerBasedRlEnvCfg, mass_range_kg: tuple[float, float]
) -> None:
  """Redraw the cart payload over a narrower band, keeping its law and target."""
  payload = cfg.events["cart_payload"]
  alpha_range = mass_alpha_range(mass_range_kg, cart_nominal_mass_kg())
  cfg.events["cart_payload"] = replace(
    payload, params={**payload.params, "alpha_range": alpha_range}
  )


def _gate_stability(cfg: ManagerBasedRlEnvCfg, gate: WalkGate) -> None:
  """Pay the stability reward during Hold only while the robot keeps walking."""
  term = cfg.rewards["contact_dcm_stability"]
  cfg.rewards["contact_dcm_stability"] = replace(
    term,
    func=locomanip_rewards.walking_contact_dcm_stability,
    params={
      **term.params,
      "min_speed_m_s": gate.min_speed_m_s,
      "window_s": gate.window_s,
      "walk_onset_s": gate.onset_s,
    },
  )
