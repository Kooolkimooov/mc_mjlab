"""Study isolation and original-authority contracts."""

from __future__ import annotations

import re
from dataclasses import replace
from typing import TYPE_CHECKING, cast

import pytest
from conftest import requires_controller
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg

from mc_mjlab.actions.grouped_residual_action import (
  GroupedResidualJointPositionActionCfg,
  group_of_joint,
)
from mc_mjlab.actions.mc_rtc_residual_joint_position_actions import (
  McRtcResidualJointPositionActionCfg,
)
from mc_mjlab.bridge.config import get_main_robot_name
from mc_mjlab.tasks.locomanip import RESIDUAL_TASK_IDS
from mc_mjlab.tasks.locomanip.cart import cart_nominal_mass_kg
from mc_mjlab.tasks.locomanip.locomanip_residual_env_cfg import (
  locomanip_residual_env_cfg,
)
from mc_mjlab.tasks.locomanip.mdp.accessors import ACTION_NAME
from mc_mjlab.tasks.locomanip.mdp.events import mass_alpha_range
from mc_mjlab.tasks.locomanip.mdp.rewards import walking_contact_dcm_stability
from mc_mjlab.tasks.locomanip.profiles import G1, HRP5P, PROFILES
from mc_mjlab.tasks.locomanip_study import (
  CONTROL_TASK_ID,
  G1_CREDIT_TASK_ID,
  G1_TASK_IDS,
  TASK_IDS,
)
from mc_mjlab.tasks.locomanip_study.config import (
  CREDIT,
  G1_CREDIT,
  G1_CREDIT_WALK,
  INSTANTANEOUS_TERMS,
  STUDY_GROUPS,
)

if TYPE_CHECKING:
  from mjlab.rl import RslRlOnPolicyRunnerCfg

pytestmark = requires_controller(HRP5P.mc_rtc_yaml)


def _agent(task_id: str) -> RslRlOnPolicyRunnerCfg:
  return cast("RslRlOnPolicyRunnerCfg", load_rl_cfg(task_id))


def test_study_control_preserves_production_and_hardware_authority() -> None:
  control = load_env_cfg(CONTROL_TASK_ID)
  original = locomanip_residual_env_cfg(HRP5P, apply_scale_gains=False)
  assert control.actions[ACTION_NAME] == original.actions[ACTION_NAME]
  assert control.rewards == original.rewards
  assert control.observations == original.observations
  assert CONTROL_TASK_ID not in RESIDUAL_TASK_IDS.values()
  for profile in PROFILES:
    production = locomanip_residual_env_cfg(profile)
    robot = get_main_robot_name(profile.mc_rtc_yaml)
    registered = load_env_cfg(RESIDUAL_TASK_IDS[robot])
    assert registered.actions[ACTION_NAME] == production.actions[ACTION_NAME]


def test_study_variants_change_only_the_residual_joints() -> None:
  control = load_env_cfg(CONTROL_TASK_ID)
  original = control.actions[ACTION_NAME]
  assert isinstance(original, McRtcResidualJointPositionActionCfg)
  residual = original.residual_actuator_names
  assert residual is not None
  expected = [
    n for n in residual if any(re.fullmatch(p, n) for p in STUDY_GROUPS.values())
  ]
  assert len(expected) == 13
  for suffix in ("arms-waist", "coordinated"):
    variant = load_env_cfg(TASK_IDS[suffix])
    action = variant.actions[ACTION_NAME]
    assert isinstance(action, McRtcResidualJointPositionActionCfg)
    patterns = action.residual_actuator_names
    assert patterns is not None
    assert [
      n for n in residual if any(re.fullmatch(p, n) for p in patterns)
    ] == expected
    assert action.scale == original.scale
    assert variant.rewards == control.rewards
    assert variant.observations == control.observations
    assert variant.events == control.events
  coordinated = load_env_cfg(TASK_IDS["coordinated"]).actions[ACTION_NAME]
  assert isinstance(coordinated, GroupedResidualJointPositionActionCfg)
  assert group_of_joint(tuple(expected), coordinated.residual_groups) == [
    0 if re.fullmatch(STUDY_GROUPS["arms"], n) else 1 for n in expected
  ]


def test_grouping_rejects_gaps_and_overlaps() -> None:
  names = ("RSP", "LEP", "WP")
  with pytest.raises(ValueError, match="outside"):
    group_of_joint(names, ((STUDY_GROUPS["arms"],),))
  with pytest.raises(ValueError, match="two"):
    group_of_joint(names, ((".*",), ("WP",)))


@pytest.mark.parametrize("frames", [10, 20])
def test_history_variants_share_channels_and_keep_discrete_terms_instant(
  frames: int,
) -> None:
  control = load_env_cfg(CONTROL_TASK_ID)
  variant = load_env_cfg(TASK_IDS[f"history-{frames}"])
  assert variant.actions == control.actions and variant.rewards == control.rewards
  actor = variant.observations["actor"].terms
  critic = variant.observations["critic"].terms
  assert list(actor) == list(control.observations["actor"].terms)
  for name, term in actor.items():
    original = control.observations["actor"].terms[name].history_length
    expected = original if name in INSTANTANEOUS_TERMS else frames
    assert term.history_length == expected, name
    assert critic[name].history_length == term.history_length, name
    assert term.noise == control.observations["actor"].terms[name].noise
  for name in critic.keys() - actor.keys():
    assert critic[name] == control.observations["critic"].terms[name]


def test_credit_variant_changes_only_payload_discount_and_exploration() -> None:
  control = load_env_cfg(CONTROL_TASK_ID)
  variant = load_env_cfg(TASK_IDS[CREDIT.suffix])
  assert variant.actions == control.actions and variant.rewards == control.rewards
  assert variant.observations == control.observations
  assert variant.terminations == control.terminations
  changed = {n for n in control.events if variant.events[n] != control.events[n]}
  assert changed == {"cart_payload"} and list(variant.events) == list(control.events)
  payload = variant.events["cart_payload"]
  assert CREDIT.cart_mass_range_kg is not None
  assert payload.params["alpha_range"] == mass_alpha_range(
    CREDIT.cart_mass_range_kg, cart_nominal_mass_kg()
  )
  shared = control.events["cart_payload"].params
  assert {k: v for k, v in payload.params.items() if k != "alpha_range"} == {
    k: v for k, v in shared.items() if k != "alpha_range"
  }

  base = _agent(CONTROL_TASK_ID)
  agent = _agent(TASK_IDS[CREDIT.suffix])
  assert agent.algorithm.gamma == CREDIT.gamma != base.algorithm.gamma
  distribution = agent.actor.distribution_cfg
  assert distribution is not None and base.actor.distribution_cfg is not None
  assert distribution["std_range"] == (CREDIT.fixed_std, CREDIT.fixed_std)
  assert distribution["init_std"] == CREDIT.fixed_std
  assert distribution["learn_std"] is False
  untouched = {"init_std", "std_range", "learn_std"}
  assert {k: v for k, v in distribution.items() if k not in untouched} == {
    k: v for k, v in base.actor.distribution_cfg.items() if k not in untouched
  }
  assert replace(agent.algorithm, gamma=base.algorithm.gamma) == base.algorithm
  assert agent.critic == base.critic
  assert agent.num_steps_per_env == base.num_steps_per_env


def test_g1_credit_is_the_credit_bundle_on_the_g1_control() -> None:
  control = locomanip_residual_env_cfg(G1, apply_scale_gains=False)
  variant = load_env_cfg(G1_CREDIT_TASK_ID)
  assert variant.actions == control.actions and variant.rewards == control.rewards
  assert variant.observations == control.observations
  assert variant.episode_length_s == G1.episode_length_s
  assert G1_CREDIT.cart_mass_range_kg is not None
  assert variant.events["cart_payload"].params["alpha_range"] == mass_alpha_range(
    G1_CREDIT.cart_mass_range_kg, cart_nominal_mass_kg()
  )
  assert replace(G1_CREDIT, cart_mass_range_kg=CREDIT.cart_mass_range_kg) == CREDIT

  agent, hrp5p = _agent(G1_CREDIT_TASK_ID), _agent(TASK_IDS[CREDIT.suffix])
  assert agent.experiment_name == G1_CREDIT_TASK_ID
  assert replace(agent, experiment_name=hrp5p.experiment_name) == hrp5p


def test_g1_credit_walk_gates_only_the_stability_reward() -> None:
  credit = load_env_cfg(G1_CREDIT_TASK_ID)
  variant = load_env_cfg(G1_TASK_IDS[G1_CREDIT_WALK.suffix])
  assert variant.actions == credit.actions
  assert variant.observations == credit.observations
  assert variant.events == credit.events and variant.terminations == credit.terminations
  gated, original = (cfg.rewards["contact_dcm_stability"] for cfg in (variant, credit))
  assert {k: v for k, v in variant.rewards.items() if k != "contact_dcm_stability"} == {
    k: v for k, v in credit.rewards.items() if k != "contact_dcm_stability"
  }
  gate = G1_CREDIT_WALK.walk_gate
  assert gate is not None
  assert gated.func is walking_contact_dcm_stability
  assert gated.weight == original.weight
  assert gated.params == {
    **original.params,
    "min_speed_m_s": gate.min_speed_m_s,
    "window_s": gate.window_s,
    "walk_onset_s": gate.onset_s,
  }

  # Nothing else pays, so a stall cannot buy reward the gate withholds.
  paying = [name for name, term in variant.rewards.items() if term.weight > 0]
  assert paying == ["contact_dcm_stability"]

  agent = _agent(G1_TASK_IDS[G1_CREDIT_WALK.suffix])
  base = _agent(G1_CREDIT_TASK_ID)
  assert replace(agent, experiment_name=base.experiment_name) == base


def test_other_variants_keep_the_shared_ppo_settings() -> None:
  base = _agent(CONTROL_TASK_ID)
  for suffix, task_id in TASK_IDS.items():
    if suffix == CREDIT.suffix:
      continue
    agent = _agent(task_id)
    assert agent.algorithm == base.algorithm and agent.actor == base.actor, suffix
