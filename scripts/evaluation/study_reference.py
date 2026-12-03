"""Reuse a zero-residual reference arm a sibling study already measured."""

from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass
from pathlib import Path

from evaluation.study_io import finite_json
from mc_mjlab.rl.controller_provenance import provenance_matches

#: The manifest fields that decide every reference row; the candidate's do not.
REFERENCE_FIELDS = (
  "robot",
  "cohort",
  "conditions",
  "batch_size",
  "max_retries",
  "action_mode",
  "actor_white_noise",
  "scenario",
  "pd_telemetry",
  "pd_rate_trace",
  "reference",
  "purpose",
)

#: What the simulated task is built from; any change here re-measures the reference.
TASK_SOURCES = ("src/", "etc/")


@dataclass(frozen=True)
class MeasuredReference:
  """A finished reference arm: its study folder, rows, retries and controller."""

  output: Path
  rows: list[dict]
  history: list[dict]
  provenance: dict


def find_reference(output: Path, manifest: dict) -> MeasuredReference | None:
  """The first sibling of ``output`` that measured this checkpoint-less reference."""
  if manifest["reference"]["checkpoint"] is not None:
    return None
  for cohort_file in sorted(output.parent.glob("*/cohort.json")):
    if cohort_file.parent == output:
      continue
    measured = _measured_reference(cohort_file.parent, manifest)
    if measured is not None:
      return measured
  return None


def same_controller(measured: MeasuredReference, provenances: list[dict]) -> bool:
  """Whether every candidate batch ran the controller files the reference did."""
  return all(provenance_matches(measured.provenance, p) for p in provenances)


def _measured_reference(folder: Path, manifest: dict) -> MeasuredReference | None:
  """A folder's own complete reference arm, if its inputs are this manifest's."""
  saved = json.loads((folder / "cohort.json").read_text())
  current = json.loads(json.dumps(finite_json(manifest)))
  if saved.get("reference_source") is not None:
    return None
  if any(saved.get(field) != current[field] for field in REFERENCE_FIELDS):
    return None
  if not _same_task_sources(saved["source"], current["source"]):
    return None

  episodes, history = folder / "episodes.json", folder / "retry_history.json"
  batches = sorted(folder.glob("reference-batch-*-attempt-*.json"))
  if not (episodes.is_file() and history.is_file() and batches):
    return None
  rows = [r for r in json.loads(episodes.read_text()) if r["arm"] == "reference"]
  wanted = [c["condition_id"] for c in current["conditions"]]
  if sorted(r["condition_id"] for r in rows) != sorted(wanted):
    return None

  retries = json.loads(history.read_text())
  return MeasuredReference(
    output=folder,
    rows=rows,
    history=[h for h in retries if h["label"].startswith("reference-")],
    provenance=json.loads(batches[0].read_text())["controller_provenance"],
  )


def _same_task_sources(saved: dict, current: dict) -> bool:
  """Whether the task sources then, a clean head, are the working tree's now."""
  if saved["path"] != current["path"]:
    return False
  edited = (line.split()[1:] for line in saved["status"].splitlines())
  if any(path.startswith(TASK_SOURCES) for paths in edited for path in paths):
    return False
  diff = subprocess.run(
    ["git", "-C", current["path"], "diff", "--quiet", saved["head"], "--"]
    + list(TASK_SOURCES),
    check=False,
    capture_output=True,
  )
  return diff.returncode == 0
