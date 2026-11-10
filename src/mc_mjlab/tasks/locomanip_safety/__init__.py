"""Register the HRP5P safety feedback task under a distinct experiment name."""

from __future__ import annotations

from pathlib import Path

from mjlab.tasks.registry import register_mjlab_task

from mc_mjlab.tasks.evaluation import register_evaluation
from mc_mjlab.tasks.locomanip.evaluation import LOCOMANIP_EVALUATION
from mc_mjlab.tasks.locomanip.locomanip_ppo_cfg import locomanip_ppo_cfg
from mc_mjlab.tasks.locomanip_safety.locomanip_safety_env_cfg import (
  MAX_ITERATIONS,
  SAFETY_CONFIG,
  locomanip_safety_env_cfg,
)
from mc_mjlab.tasks.locomanip_safety.runner import LocomanipSafetyRunner
from mc_mjlab.tasks.naming import get_task_name
from mc_mjlab.tasks.registration import controller_ships_tasks

TASK_DIR = Path(__file__).resolve().parent.name

TASK_ID = get_task_name(TASK_DIR, SAFETY_CONFIG, "position-feedback")

if controller_ships_tasks(SAFETY_CONFIG, TASK_DIR):
  register_mjlab_task(
    task_id=TASK_ID,
    env_cfg=locomanip_safety_env_cfg(),
    play_env_cfg=locomanip_safety_env_cfg(play=True),
    rl_cfg=locomanip_ppo_cfg(experiment_name=TASK_ID, max_iterations=MAX_ITERATIONS),
    runner_cls=LocomanipSafetyRunner,
  )
  register_evaluation(TASK_ID, LOCOMANIP_EVALUATION)
