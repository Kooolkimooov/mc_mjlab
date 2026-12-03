"""Run bounded study training jobs, one seed after another, and validate each."""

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

from mc_mjlab.tasks.locomanip_study import CONTROL_TASK_ID, G1_CREDIT_TASK_ID, TASK_IDS
from mc_mjlab.tasks.locomanip_study.config import G1_CREDIT

EVALUATION_ITERATIONS = (*range(200, 2000, 200), 1999)
FINAL_ITERATION = EVALUATION_ITERATIONS[-1]

#: Study robot to its trainable variants, the first being the default.
VARIANTS = {"HRP5P": TASK_IDS, "G1": {G1_CREDIT.suffix: G1_CREDIT_TASK_ID}}
#: Robots validated against a control checkpoint; the rest against zero residual.
REFERENCE_TASKS = {"HRP5P": CONTROL_TASK_ID}


def main() -> None:
  """Coordinate from the training window; every run gets a named window."""
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--robot", choices=tuple(VARIANTS), default="HRP5P")
  parser.add_argument(
    "--variant", choices=sorted({v for ids in VARIANTS.values() for v in ids})
  )
  parser.add_argument("--seed", type=int, nargs="+", choices=(42, 43, 44), default=[42])
  parser.add_argument("--reference", type=Path, help="control checkpoint, HRP5P only")
  parser.add_argument(
    "--output", required=True, help="campaign directory; {seed} names one per seed"
  )
  parser.add_argument(
    "--validate-at",
    type=int,
    nargs="+",
    choices=EVALUATION_ITERATIONS,
    default=list(EVALUATION_ITERATIONS),
  )
  parser.add_argument("--eval-workers", type=int, default=4)
  parser.add_argument("--eval-batch-size", type=int, default=32)
  args = parser.parse_args()

  if args.eval_workers < 1 or args.eval_batch_size < 1:
    parser.error("positive evaluation worker and batch counts required")
  args.variant = args.variant or next(iter(VARIANTS[args.robot]))
  if args.variant not in VARIANTS[args.robot]:
    parser.error(f"{args.robot} has variants {', '.join(VARIANTS[args.robot])}")
  if (args.robot in REFERENCE_TASKS) != (args.reference is not None):
    parser.error("--reference is required for HRP5P and has no G1 counterpart")
  if len(set(args.seed)) != len(args.seed):
    parser.error("name each seed once")
  if len(args.seed) > 1 and "{seed}" not in args.output:
    parser.error("several seeds need {seed} in --output")
  if FINAL_ITERATION not in args.validate_at:
    parser.error(f"--validate-at must include {FINAL_ITERATION}: it ends a run")
  if uncommitted():
    parser.error("commit source/configuration changes before launching training")
  reference = file_identity(args.reference) if args.reference else None
  if reference is not None and not reference["present"]:
    parser.error("reference checkpoint is missing")
  outputs = [Path(args.output.format(seed=seed)).resolve() for seed in args.seed]
  if any(output.exists() for output in outputs):
    parser.error("output directory already exists")

  session = training_session(Path.cwd())
  if not in_training_window(session):
    relay_into_training_window(session)
    return

  head = revision(Path.cwd())["head"]
  for seed, output in zip(args.seed, outputs, strict=True):
    # The checkout is shared; a later seed must train what the first one did.
    if revision(Path.cwd())["head"] != head or uncommitted():
      print(f"[study] source changed since launch; seed {seed} not started", flush=True)
      return
    run = argparse.Namespace(**{**vars(args), "seed": seed, "output": output})
    run_seed(run, session, reference)


def uncommitted() -> set[str]:
  """Tracked changes other than the machine-local dependency override."""
  dirty = subprocess.check_output(["git", "diff", "HEAD", "--name-only"], text=True)
  return set(dirty.splitlines()) - {"pyproject.toml"}


def relay_into_training_window(session: str) -> None:
  """Retype this invocation into the session's training window."""
  command = ["uv", "run", "--no-sync", "python", *sys.argv]
  pane = idle_pane(f"={session}:{TRAINING_WINDOW}", Path.cwd())
  coordinator = launch(command, pane)
  print(f"coordinator sent to tmux {coordinator.window}; attach with `training`")


def run_seed(args: argparse.Namespace, session: str, reference: dict | None) -> None:
  """Train one seed in its own window and validate its scheduled checkpoints."""
  args.output.mkdir(parents=True)
  task = VARIANTS[args.robot][args.variant]
  prefix = "" if args.robot == "HRP5P" else f"{args.robot.lower()}-"
  label = f"{prefix}{args.variant}-s{args.seed}"
  command = [
    "uv",
    "run",
    "--no-sync",
    "train",
    task,
    "--log-root",
    str(args.output / "training"),
    "--agent.run-name",
    f"study-{label}",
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
    "robot": args.robot,
    "reference": reference,
    "seed": args.seed,
    "task": task,
    "budget": {"envs": 256, "rollout_steps": 64, "iterations": 2000},
    "evaluation_iterations": sorted(args.validate_at),
    "evaluations": [],
    "status": "starting",
    "tmux_session": session,
    "label": label,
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


def monitor(trainer: PaneProcess, args: argparse.Namespace, state: dict) -> None:
  """Validate saved milestones serially while training proceeds independently."""
  schedule = state["evaluation_iterations"]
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
      for iteration in schedule:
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
      # The schedule ends at the final checkpoint: none missing means it trained out.
      missing = sorted(set(schedule) - evaluated)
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
  # Without a control checkpoint the reference arm is the candidate task at zero.
  reference = REFERENCE_TASKS.get(args.robot)
  command = [
    "uv",
    "run",
    "--no-sync",
    "python",
    "scripts/locomanip/evaluate_locomanip_study.py",
    "--robot",
    args.robot,
    "--candidate-task",
    state["task"],
    "--candidate-checkpoint",
    str(checkpoint),
    "--reference-task",
    reference or state["task"],
    *(["--reference-checkpoint", str(args.reference.resolve())] if reference else []),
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
