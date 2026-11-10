"""Run one bounded study training job and validate each scheduled checkpoint."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import _scripts_path  # noqa: F401
import mjlab  # noqa: F401
from evaluation.identity import file_identity, revision
from evaluation.study_io import write_json
from evaluation.tmux_launch import (
  TRAINING_WINDOW,
  PaneProcess,
  idle_pane,
  in_training_window,
  launch,
  new_window,
  training_session,
)

from mc_mjlab.tasks.locomanip_study import CONTROL_TASK_ID, TASK_IDS

EVALUATION_ITERATIONS = (*range(200, 2000, 200), 1999)


def main() -> None:
  """Coordinate from the training window; every run gets a named window."""
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--variant", choices=tuple(TASK_IDS), default="control")
  parser.add_argument("--seed", type=int, choices=(42, 43, 44), default=42)
  parser.add_argument("--reference", type=Path, required=True)
  parser.add_argument("--output", type=Path, required=True)
  parser.add_argument("--eval-workers", type=int, default=4)
  parser.add_argument("--eval-batch-size", type=int, default=32)
  args = parser.parse_args()
  if args.eval_workers < 1 or args.eval_batch_size < 1:
    parser.error("positive evaluation worker and batch counts required")
  dirty = subprocess.check_output(
    ["git", "diff", "HEAD", "--name-only"], text=True
  ).splitlines()
  if set(dirty) - {"pyproject.toml"}:
    parser.error("commit source/configuration changes before launching training")
  reference = file_identity(args.reference)
  if not reference["present"]:
    parser.error("reference checkpoint is missing")
  args.output = args.output.resolve()
  if args.output.exists():
    parser.error("output directory already exists")

  session = training_session(Path.cwd())
  if not in_training_window(session):
    relay_into_training_window(session)
    return

  args.output.mkdir(parents=True)
  task = TASK_IDS[args.variant]
  command = [
    "uv",
    "run",
    "--no-sync",
    "train",
    task,
    "--log-root",
    str(args.output / "training"),
    "--agent.run-name",
    f"study-{args.variant}-s{args.seed}",
    "--agent.seed",
    str(args.seed),
    "--agent.logger",
    "tensorboard",
    "--env.scene.num-envs",
    "256",
    "--agent.num-steps-per-env",
    "64",
    "--agent.max-iterations",
    "2000",
    "--agent.save-interval",
    "20",
  ]
  state: dict[str, Any] = {
    "source": revision(Path.cwd()),
    "mjlab": revision(Path(mjlab.__file__).resolve().parents[2]),
    "command": command,
    "reference": reference,
    "seed": args.seed,
    "task": task,
    "budget": {"envs": 256, "rollout_steps": 64, "iterations": 2000},
    "evaluation_iterations": EVALUATION_ITERATIONS,
    "evaluations": [],
    "status": "starting",
    "tmux_session": session,
    "label": f"{args.variant}-s{args.seed}",
  }
  save_status(args.output, state)

  # Bare and unredirected: the window is the training log, and it outlives this script.
  trainer = launch(command, new_window(session, f"train-{state['label']}", Path.cwd()))
  print(f"[study] training in tmux {trainer.window}", flush=True)
  state.update(
    training_pid=trainer.pid,
    tmux_window=trainer.window,
    tmux_pane=trainer.pane,
    status="training",
  )
  save_status(args.output, state)

  try:
    monitor(trainer, args, state)
  finally:
    state["training_running"] = trainer.running()
    save_status(args.output, state)


def relay_into_training_window(session: str) -> None:
  """Retype this invocation into the session's training window."""
  command = ["uv", "run", "--no-sync", "python", *sys.argv]
  pane = idle_pane(f"={session}:{TRAINING_WINDOW}", Path.cwd())
  coordinator = launch(command, pane)
  print(f"coordinator sent to tmux {coordinator.window}; attach with `training`")


def monitor(trainer: PaneProcess, args: argparse.Namespace, state: dict) -> None:
  """Validate saved milestones serially while training proceeds independently."""
  evaluated: set[int] = set()
  while True:
    # Read before the pass, so checkpoints saved just before exit still get one.
    running = trainer.running()
    runs = list((args.output / "training" / state["task"]).glob("*"))
    runs = [path for path in runs if path.is_dir()]
    if len(runs) > 1:
      raise RuntimeError("campaign output contains more than one training run")
    run = runs[0] if runs else None
    if run is not None:
      state["run_directory"] = str(run)
      for iteration in EVALUATION_ITERATIONS:
        checkpoint = run / f"model_{iteration}.pt"
        if iteration in evaluated or not checkpoint.is_file():
          continue
        size = checkpoint.stat().st_size
        time.sleep(2)
        if checkpoint.stat().st_size != size or not size:
          continue
        evaluate(checkpoint, iteration, args, state)
        evaluated.add(iteration)
    state["training_running"] = running
    if not running:
      # The last milestone is the final checkpoint, so none missing means it trained out.
      missing = sorted(set(EVALUATION_ITERATIONS) - evaluated)
      state["missing_evaluations"] = missing
      failed = any(not e["reported"] for e in state["evaluations"])
      state["status"] = "needs_attention" if missing or failed else "run_finished"
      save_status(args.output, state)
      print(f"[study] {state['status']}; missing {missing}", flush=True)
      return
    state["status"] = "training"
    save_status(args.output, state)
    time.sleep(10)


def evaluate(
  checkpoint: Path, iteration: int, args: argparse.Namespace, state: dict
) -> None:
  """Record checkpoint identities and compare on the fixed validation cohort."""
  output = args.output / f"validation-{iteration}"
  command = [
    "uv",
    "run",
    "--no-sync",
    "python",
    "scripts/locomanip/evaluate_locomanip_study.py",
    "--candidate-task",
    state["task"],
    "--candidate-checkpoint",
    str(checkpoint),
    "--reference-task",
    CONTROL_TASK_ID,
    "--reference-checkpoint",
    str(args.reference.resolve()),
    "--batch-size",
    str(args.eval_batch_size),
    "--workers",
    str(args.eval_workers),
    "--output",
    str(output),
  ]
  entry = {
    "iteration": iteration,
    "checkpoint": file_identity(checkpoint),
    "command": command,
    "output": str(output),
    "started_at": datetime.now().astimezone().isoformat(),
    "reported": False,
  }
  state["evaluations"].append(entry)
  state["status"] = "validating"

  # Its own window, left open: the evaluator's output is read there, not in a file.
  name = f"validate-{state['label']}-{iteration}"
  try:
    validation = launch(command, new_window(state["tmux_session"], name, Path.cwd()))
  except RuntimeError as error:
    # A validation that cannot start is recorded; it must not end the campaign.
    print(f"[study] validation {iteration}: {error}", flush=True)
    save_status(args.output, state)
    return

  entry["tmux_window"] = validation.window
  save_status(args.output, state)
  print(f"[study] validation {iteration} in tmux {validation.window}", flush=True)
  validation.wait()

  entry["finished_at"] = datetime.now().astimezone().isoformat()
  report = output / "report.json"
  entry["reported"] = report.is_file()
  if entry["reported"]:
    summary = json.loads(report.read_text())
    entry["report"] = file_identity(report)
    entry["complete_matched_data"] = summary["complete_matched_data"]
    entry["full_range_standardized"] = summary["full_range_standardized"]
    gain = summary["full_range_standardized"]["completion_gain"]
    print(f"[study] validation {iteration}: completion gain {gain:+.4f}", flush=True)
  else:
    print(f"[study] validation {iteration} left no report", flush=True)
  save_status(args.output, state)


def save_status(output: Path, state: dict) -> None:
  """Atomically expose progress so an observer never reads a partial record."""
  state["updated_at"] = datetime.now().astimezone().isoformat()
  temporary = output / "status.tmp.json"
  write_json(temporary, state)
  temporary.replace(output / "status.json")


if __name__ == "__main__":
  main()
