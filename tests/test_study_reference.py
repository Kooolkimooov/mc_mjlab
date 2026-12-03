"""A checkpoint-less reference arm is reused only where nothing it depends on moved."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest
from evaluation.identity import revision
from evaluation.study_io import write_json
from evaluation.study_reference import find_reference, same_controller

PROVENANCE = {"controller_name": "C", "files": [], "artifacts": [{"sha256": "a"}]}


def git(repo: Path, *args: str) -> None:
  subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True)


@pytest.fixture
def repo(tmp_path: Path) -> Path:
  repo = tmp_path / "repo"
  for name in ("src/task.py", "scripts/evaluate.py"):
    (repo / name).parent.mkdir(parents=True, exist_ok=True)
    (repo / name).write_text("x = 1\n")
  git(repo, "init", "-q")
  git(repo, "add", ".")
  git(repo, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "init")
  return repo


def manifest(repo: Path, checkpoint: str = "model_200.pt") -> dict:
  return {
    "robot": "G1",
    "cohort": {"masses": [14.0, 31.0]},
    "conditions": [{"condition_id": "a"}, {"condition_id": "b"}],
    "source": revision(repo),
    "batch_size": 32,
    "max_retries": 2,
    "action_mode": "deterministic",
    "actor_white_noise": False,
    "scenario": None,
    "pd_telemetry": False,
    "pd_rate_trace": [],
    "candidate": {"task": "T", "checkpoint": {"path": checkpoint}},
    "reference": {"task": "T", "checkpoint": None},
    "purpose": "validation",
  }


def measured_study(
  folder: Path, saved: dict, ids: tuple[str, ...] = ("a", "b")
) -> None:
  folder.mkdir(parents=True)
  write_json(folder / "cohort.json", saved)
  rows = [
    {"condition_id": i, "arm": arm} for arm in ("reference", "candidate") for i in ids
  ]
  write_json(folder / "episodes.json", rows)
  history = [
    {"label": f"{arm}-batch-0-attempt-0"} for arm in ("reference", "candidate")
  ]
  write_json(folder / "retry_history.json", history)
  write_json(
    folder / "reference-batch-0-attempt-0.json", {"controller_provenance": PROVENANCE}
  )


def test_a_finished_sibling_reference_is_reused(repo: Path, tmp_path: Path) -> None:
  measured_study(tmp_path / "campaign/validation-200", manifest(repo))
  # Only the evaluator changed since: the task code is the same.
  (repo / "scripts/evaluate.py").write_text("x = 2\n")

  found = find_reference(tmp_path / "campaign/validation-400", manifest(repo, "m400"))

  assert found is not None
  assert found.output == tmp_path / "campaign/validation-200"
  assert {r["condition_id"] for r in found.rows} == {"a", "b"}
  assert {r["arm"] for r in found.rows} == {"reference"}
  assert [h["label"] for h in found.history] == ["reference-batch-0-attempt-0"]
  assert same_controller(found, [PROVENANCE])
  assert not same_controller(found, [{**PROVENANCE, "artifacts": [{"sha256": "b"}]}])


@pytest.mark.parametrize(
  "change", ["task_source", "conditions", "checkpointed", "reused", "unfinished"]
)
def test_a_reference_that_may_differ_is_measured_again(
  repo: Path, tmp_path: Path, change: str
) -> None:
  saved, current = manifest(repo), manifest(repo, "m400")
  ids = ("a", "b")
  if change == "conditions":
    current["conditions"] = [{"condition_id": "a"}, {"condition_id": "c"}]
  if change == "checkpointed":
    saved["reference"] = current["reference"] = {"task": "T", "checkpoint": {}}
  if change == "reused":
    saved["reference_source"] = str(tmp_path / "older")
  if change == "unfinished":
    ids = ("a",)
  measured_study(tmp_path / "campaign/validation-200", saved, ids)
  if change == "task_source":
    (repo / "src/task.py").write_text("x = 2\n")

  assert find_reference(tmp_path / "campaign/validation-400", current) is None


def test_uncommitted_task_edits_behind_a_study_block_reuse(
  repo: Path, tmp_path: Path
) -> None:
  (repo / "src/task.py").write_text("x = 2\n")
  measured_study(tmp_path / "campaign/validation-200", manifest(repo))

  assert find_reference(tmp_path / "campaign/validation-400", manifest(repo)) is None
