"""Bounded campaign scheduling must drain milestones and report missing results."""

from __future__ import annotations

import argparse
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
  state = {"task": "task", "evaluations": []}
  trainer = Mock(running=Mock(side_effect=[True, False]))
  campaign.monitor(trainer, argparse.Namespace(output=tmp_path), state)
  assert visited == expected and trainer.running.call_count == 2
  assert state["training_running"] is False
  assert state["status"] == ("needs_attention" if missing else "run_finished")
  assert state["missing_evaluations"] == ([400] if missing else [])


def test_ambiguous_run_directory_is_rejected(tmp_path: Path) -> None:
  for name in ("first", "second"):
    (tmp_path / "training" / "task" / name).mkdir(parents=True)
  with pytest.raises(RuntimeError, match="more than one"):
    campaign.monitor(
      Mock(running=lambda: False),
      argparse.Namespace(output=tmp_path),
      {"task": "task"},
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
    output=tmp_path, reference=checkpoint, eval_batch_size=1, eval_workers=1
  )
  campaign.evaluate(checkpoint, 200, args, state)
  assert [e["reported"] for e in state["evaluations"]] == [False]
  assert launch.call_args.args[1] == "validate-x-s42-200"
