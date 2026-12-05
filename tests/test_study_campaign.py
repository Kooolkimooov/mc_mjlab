"""Bounded campaign scheduling must drain milestones and report missing results."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from unittest.mock import Mock

import pytest
import run_locomanip_study as campaign


@pytest.mark.parametrize("missing", [False, True])
def test_completed_training_drains_saved_milestones(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch, missing: bool
) -> None:
  run = tmp_path / "training" / "task" / "only-run"
  run.mkdir(parents=True)
  expected = list(campaign.EVALUATION_ITERATIONS)
  if missing:
    expected.remove(400)
  for iteration in expected:
    (run / f"model_{iteration}.pt").write_bytes(b"checkpoint")
  visited = []

  def evaluate(
    checkpoint: Path, iteration: int, args: argparse.Namespace, state: dict
  ) -> None:
    visited.append(iteration)
    state["evaluations"].append({"iteration": iteration, "reported": True})

  monkeypatch.setattr(campaign, "evaluate", evaluate)
  monkeypatch.setattr(campaign.time, "sleep", lambda duration: None)
  schedule = list(campaign.EVALUATION_ITERATIONS)
  state = {"task": "task", "evaluations": [], "evaluation_iterations": schedule}
  trainer = Mock(running=Mock(side_effect=[True, False]))
  campaign.monitor(trainer, argparse.Namespace(output=tmp_path), state)
  assert visited == expected and trainer.running.call_count == 2
  assert state["training_running"] is False
  assert state["status"] == ("needs_attention" if missing else "run_finished")
  assert state["missing_evaluations"] == ([400] if missing else [])


def test_only_scheduled_checkpoints_are_validated(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
  run = tmp_path / "training" / "task" / "only-run"
  run.mkdir(parents=True)
  for iteration in campaign.EVALUATION_ITERATIONS:
    (run / f"model_{iteration}.pt").write_bytes(b"checkpoint")
  visited = []

  def evaluate(
    checkpoint: Path, iteration: int, args: argparse.Namespace, state: dict
  ) -> None:
    visited.append(iteration)
    state["evaluations"].append({"iteration": iteration, "reported": True})

  monkeypatch.setattr(campaign, "evaluate", evaluate)
  monkeypatch.setattr(campaign.time, "sleep", lambda duration: None)
  final = [campaign.FINAL_ITERATION]
  state = {"task": "task", "evaluations": [], "evaluation_iterations": final}
  campaign.monitor(
    Mock(running=lambda: False), argparse.Namespace(output=tmp_path), state
  )
  assert visited == final and state["status"] == "run_finished"


def _queue(
  monkeypatch: pytest.MonkeyPatch, tmp_path: Path, heads: list[str], *extra: str
) -> list[tuple[int, Path]]:
  """Run main as the training window would, recording each seed it starts."""
  started: list[tuple[int, Path]] = []
  argv = ["run_locomanip_study.py", "--variant", "credit", "--reference", "ref.pt"]
  output = str(tmp_path / "campaign-credit-s{seed}")
  monkeypatch.setattr(campaign.sys, "argv", [*argv, "--output", output, *extra])
  monkeypatch.setattr(campaign, "uncommitted", set)
  monkeypatch.setattr(campaign, "file_identity", lambda path: {"present": True})
  monkeypatch.setattr(campaign, "training_session", lambda directory: "s")
  monkeypatch.setattr(campaign, "in_training_window", lambda session: True)
  revisions = iter(heads)
  monkeypatch.setattr(campaign, "revision", lambda path: {"head": next(revisions)})
  monkeypatch.setattr(
    campaign,
    "run_seed",
    lambda args, session, reference: started.append((args.seed, args.output)),
  )
  campaign.main()
  return started


def test_seeds_run_in_order_each_in_its_own_directory(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
  started = _queue(monkeypatch, tmp_path, ["a"] * 3, "--seed", "1234", "7")
  assert started == [
    (1234, tmp_path / "campaign-credit-s1234"),
    (7, tmp_path / "campaign-credit-s7"),
  ]


def test_a_moved_checkout_stops_the_queue(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
  started = _queue(monkeypatch, tmp_path, ["a", "a", "b"], "--seed", "43", "44")
  assert [seed for seed, _ in started] == [43]


@pytest.mark.parametrize(
  "extra",
  [("--seed", "43", "43"), ("--validate-at", "1800")],
)
def test_the_queue_refuses_an_ambiguous_request(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch, extra: tuple[str, ...]
) -> None:
  with pytest.raises(SystemExit):
    _queue(monkeypatch, tmp_path, ["a"] * 3, *extra)


def test_ambiguous_run_directory_is_rejected(tmp_path: Path) -> None:
  for name in ("first", "second"):
    (tmp_path / "training" / "task" / name).mkdir(parents=True)
  with pytest.raises(RuntimeError, match="more training runs than starts"):
    campaign.monitor(
      Mock(running=lambda: False),
      argparse.Namespace(output=tmp_path),
      {"task": "task", "evaluation_iterations": [campaign.FINAL_ITERATION]},
    )


def test_relay_retypes_this_invocation_into_the_training_window(
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  sent: dict = {}
  argv = ["scripts/locomanip/run_locomanip_study.py", "--variant", "credit"]
  monkeypatch.setattr(campaign.sys, "argv", argv)
  monkeypatch.setattr(campaign, "idle_pane", lambda target, directory: target)
  monkeypatch.setattr(
    campaign,
    "launch",
    lambda command, pane: sent.update(command=command, pane=pane) or Mock(),
  )
  campaign.relay_into_training_window("repo_training")
  assert sent["command"] == ["uv", "run", "--no-sync", "python", *argv]
  assert sent["pane"] == f"=repo_training:{campaign.TRAINING_WINDOW}"


def test_a_validation_that_cannot_start_is_recorded_not_raised(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
  checkpoint = tmp_path / "model_200.pt"
  checkpoint.write_bytes(b"checkpoint")
  monkeypatch.setattr(campaign, "new_window", lambda session, name, directory: name)
  launch = Mock(side_effect=RuntimeError("no start"))
  monkeypatch.setattr(campaign, "launch", launch)
  state = {"task": "task", "evaluations": [], "tmux_session": "s", "label": "x-s42"}
  args = argparse.Namespace(
    output=tmp_path,
    reference=checkpoint,
    robot="HRP5P",
    eval_batch_size=1,
    eval_workers=1,
  )
  campaign.evaluate(checkpoint, 200, args, state)
  assert [e["reported"] for e in state["evaluations"]] == [False]
  assert launch.call_args.args[1] == "validate-x-s42-200"


@pytest.mark.parametrize("robot", tuple(campaign.VARIANTS))
def test_validation_uses_the_robot_grid_and_its_reference(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch, robot: str
) -> None:
  checkpoint = tmp_path / "model_200.pt"
  checkpoint.write_bytes(b"checkpoint")
  monkeypatch.setattr(campaign, "new_window", lambda session, name, directory: name)
  launch = Mock(side_effect=RuntimeError("no start"))
  monkeypatch.setattr(campaign, "launch", launch)
  state = {"task": "candidate", "evaluations": [], "tmux_session": "s", "label": "x"}
  reference = checkpoint if robot in campaign.REFERENCE_TASKS else None
  args = argparse.Namespace(
    output=tmp_path,
    reference=reference,
    robot=robot,
    eval_batch_size=1,
    eval_workers=1,
  )
  campaign.evaluate(checkpoint, 200, args, state)
  command = launch.call_args.args[0]
  assert command[command.index("--robot") + 1] == robot
  task = command[command.index("--reference-task") + 1]
  assert task == campaign.REFERENCE_TASKS.get(robot, "candidate")
  assert ("--reference-checkpoint" in command) == (reference is not None)


def test_g1_queues_its_credit_variant_without_a_reference(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
  started: list[argparse.Namespace] = []
  output = str(tmp_path / "g1-credit-s{seed}")
  argv = ["run_locomanip_study.py", "--robot", "G1", "--output", output]
  monkeypatch.setattr(campaign.sys, "argv", argv)
  monkeypatch.setattr(campaign, "uncommitted", set)
  monkeypatch.setattr(campaign, "training_session", lambda directory: "s")
  monkeypatch.setattr(campaign, "in_training_window", lambda session: True)
  monkeypatch.setattr(campaign, "revision", lambda path: {"head": "a"})
  monkeypatch.setattr(
    campaign,
    "run_seed",
    lambda args, session, reference: started.append(args) or None,
  )
  campaign.main()
  assert [(a.variant, a.reference) for a in started] == [("credit", None)]


@pytest.mark.parametrize(
  "argv",
  [
    ("--robot", "G1", "--reference", "ref.pt"),
    ("--robot", "HRP5P"),
    ("--robot", "G1", "--variant", "control"),
  ],
)
def test_the_reference_and_variant_must_fit_the_robot(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch, argv: tuple[str, ...]
) -> None:
  output = ["--output", str(tmp_path / "out")]
  monkeypatch.setattr(campaign.sys, "argv", ["run_locomanip_study.py", *argv, *output])
  with pytest.raises(SystemExit):
    campaign.main()


def _stopped_seed(
  tmp_path: Path, running: bool, monkeypatch: pytest.MonkeyPatch
) -> dict:
  """A G1 seed stopped at model_820 while validating its 400 milestone."""
  task = campaign.VARIANTS["G1"]["credit"]
  run = tmp_path / "training" / task / "2026-12-03_14-42-18_study-g1-credit-s42"
  run.mkdir(parents=True)
  for iteration in (200, 400, 800, 820):
    (run / f"model_{iteration}.pt").write_bytes(b"checkpoint")
  (tmp_path / "validation-400").mkdir()
  state = {
    "task": task,
    "seed": 42,
    "label": "g1-credit-s42",
    "command": ["train", task, "--agent.max-iterations", "2000"],
    "budget": {"iterations": 2000},
    "evaluations": [
      {"iteration": 200, "reported": True},
      {"iteration": 400, "reported": False, "output": str(tmp_path / "validation-400")},
    ],
    "tmux_pane": "%1",
    "tmux_window": "s:3",
    "training_pid": 1,
  }
  (tmp_path / "status.json").write_text(json.dumps(state))
  monkeypatch.setattr(campaign, "PaneProcess", lambda *a: Mock(running=lambda: running))
  monkeypatch.setattr(campaign, "revision", lambda path: {"head": "a"})
  monkeypatch.setattr(campaign, "file_identity", lambda path: {"path": str(path)})
  return state


def test_a_resume_trains_on_from_the_newest_checkpoint(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
  _stopped_seed(tmp_path, False, monkeypatch)
  started: list[tuple[list[str], dict]] = []
  monkeypatch.setattr(
    campaign,
    "train_and_validate",
    lambda command, args, session, state: started.append((command, state)),
  )
  args = argparse.Namespace(robot="G1", variant="credit", seed=42, output=tmp_path)
  campaign.resume_seed(args, "s")

  ((command, state),) = started
  assert command[2:] == [
    "--agent.max-iterations",
    "1180",
    "--agent.resume",
    "True",
    "--agent.load-run",
    "2026\\-12\\-03_14\\-42\\-18_study\\-g1\\-credit\\-s42",
    "--agent.load-checkpoint",
    "model_820\\.pt",
  ]
  assert [e["iteration"] for e in state["evaluations"]] == [200]
  ((abandoned,),) = [r["abandoned_evaluations"] for r in state["resumes"]]
  assert abandoned["output"] == str(tmp_path / "validation-400-interrupted-1")
  assert (tmp_path / "validation-400-interrupted-1").is_dir()


def test_attach_follows_the_running_trainer_and_reruns_unfinished_validation(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
  _stopped_seed(tmp_path, True, monkeypatch)
  (tmp_path / "validation-400-interrupted-1").mkdir()
  followed: list[dict] = []
  monkeypatch.setattr(
    campaign, "follow", lambda trainer, args, state: followed.append(state)
  )
  monkeypatch.setattr(campaign, "launch", Mock(side_effect=AssertionError))
  args = argparse.Namespace(robot="G1", variant="credit", seed=42, output=tmp_path)
  campaign.attach_seed(args)

  (state,) = followed
  assert [e["iteration"] for e in state["evaluations"]] == [200]
  assert "resumes" not in state
  ((abandoned,),) = [r["abandoned_evaluations"] for r in state["attachments"]]
  assert abandoned["output"] == str(tmp_path / "validation-400-interrupted-2")


@pytest.mark.parametrize("running", [True, False])
def test_only_resume_starts_training_and_only_attach_follows_it(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch, running: bool
) -> None:
  _stopped_seed(tmp_path, running, monkeypatch)
  args = argparse.Namespace(robot="G1", variant="credit", seed=42, output=tmp_path)
  with pytest.raises(SystemExit, match="--attach" if running else "--resume"):
    if running:
      campaign.resume_seed(args, "s")
    else:
      campaign.attach_seed(args)
  assert (tmp_path / "validation-400").is_dir()


def test_a_report_without_a_gain_is_recorded_not_raised(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
  checkpoint = tmp_path / "model_200.pt"
  checkpoint.write_bytes(b"checkpoint")
  summary = {
    "verdict": "not_measured",
    "complete_matched_data": False,
    "full_range_standardized": None,
    "unmeasured_conditions": ["a", "b"],
  }

  def launch(command: list[str], pane: str) -> Mock:
    (tmp_path / "validation-200").mkdir()
    (tmp_path / "validation-200" / "report.json").write_text(json.dumps(summary))
    return Mock(window="s:4", wait=lambda: None)

  monkeypatch.setattr(campaign, "new_window", lambda session, name, directory: name)
  monkeypatch.setattr(campaign, "launch", launch)
  state = {"task": "task", "evaluations": [], "tmux_session": "s", "label": "x-s42"}
  args = argparse.Namespace(
    output=tmp_path, robot="G1", eval_batch_size=1, eval_workers=1
  )
  campaign.evaluate(checkpoint, 200, args, state)
  ((entry,),) = [state["evaluations"]]
  assert entry["reported"] and entry["verdict"] == "not_measured"
  assert campaign.headline(summary) == "not_measured, 2 conditions unmeasured"


def test_a_resumed_seed_validates_each_milestone_from_the_run_that_saved_it(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
  saved = {"first": (200, 400, 420), "resumed": (420, 600, campaign.FINAL_ITERATION)}
  for name, iterations in saved.items():
    run = tmp_path / "training" / "task" / name
    run.mkdir(parents=True)
    for iteration in iterations:
      (run / f"model_{iteration}.pt").write_bytes(b"checkpoint")
  visited = []

  def evaluate(
    checkpoint: Path, iteration: int, args: argparse.Namespace, state: dict
  ) -> None:
    visited.append((iteration, checkpoint.parent.name))
    state["evaluations"].append({"iteration": iteration, "reported": True})

  monkeypatch.setattr(campaign, "evaluate", evaluate)
  schedule = [200, 400, 420, 600, campaign.FINAL_ITERATION]
  state = {
    "task": "task",
    "evaluations": [{"iteration": 200, "reported": True}],
    "evaluation_iterations": schedule,
    "resumes": [{}],
  }
  campaign.monitor(
    Mock(running=lambda: False), argparse.Namespace(output=tmp_path), state
  )
  assert visited == [
    (400, "first"),
    (420, "first"),
    (600, "resumed"),
    (campaign.FINAL_ITERATION, "resumed"),
  ]
  assert state["status"] == "run_finished"
