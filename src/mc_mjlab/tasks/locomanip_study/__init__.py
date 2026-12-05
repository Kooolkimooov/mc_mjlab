"""Explicit study registrations independent of the production locomanip task."""

from __future__ import annotations

from pathlib import Path

from mjlab.tasks.registry import register_mjlab_task

from mc_mjlab.rl.runner import McRtcResidualOnPolicyRunner
from mc_mjlab.tasks.evaluation import register_evaluation
from mc_mjlab.tasks.locomanip.evaluation import LOCOMANIP_EVALUATION
from mc_mjlab.tasks.locomanip.profiles import G1, HRP5P
from mc_mjlab.tasks.locomanip_study.config import (
  CONTROL,
  G1_CREDIT,
  G1_SPECS,
  SPECS,
  study_cfg,
  study_ppo_cfg,
)
from mc_mjlab.tasks.naming import get_task_name
from mc_mjlab.tasks.registration import controller_ships_tasks, robot_ships_tasks

TASK_DIR = Path(__file__).resolve().parent.name

MC_RTC_YAML = HRP5P.mc_rtc_yaml
TASK_IDS = {
  spec.suffix: get_task_name(TASK_DIR, MC_RTC_YAML, spec.suffix) for spec in SPECS
}
CONTROL_TASK_ID = TASK_IDS[CONTROL.suffix]

if controller_ships_tasks(MC_RTC_YAML, TASK_DIR):
  for spec in SPECS:
    task_id = TASK_IDS[spec.suffix]
    register_mjlab_task(
      task_id=task_id,
      env_cfg=study_cfg(spec),
      play_env_cfg=study_cfg(spec, play=True),
      rl_cfg=study_ppo_cfg(spec, experiment_name=task_id),
      runner_cls=McRtcResidualOnPolicyRunner,
    )
    register_evaluation(task_id, LOCOMANIP_EVALUATION)

#: The credit bundle on G1, and the same with its stability reward walk-gated.
G1_TASK_IDS = {
  spec.suffix: get_task_name(TASK_DIR, G1.mc_rtc_yaml, spec.suffix) for spec in G1_SPECS
}
G1_CREDIT_TASK_ID = G1_TASK_IDS[G1_CREDIT.suffix]

if controller_ships_tasks(G1.mc_rtc_yaml, TASK_DIR) and robot_ships_tasks(
  G1.mc_rtc_yaml, TASK_DIR
):
  for spec in G1_SPECS:
    task_id = G1_TASK_IDS[spec.suffix]
    register_mjlab_task(
      task_id=task_id,
      env_cfg=study_cfg(spec, profile=G1),
      play_env_cfg=study_cfg(spec, play=True, profile=G1),
      rl_cfg=study_ppo_cfg(spec, experiment_name=task_id),
      runner_cls=McRtcResidualOnPolicyRunner,
    )
    register_evaluation(task_id, LOCOMANIP_EVALUATION)
