"""Archived study validations rescore under today's statistics."""

from __future__ import annotations

import json
from pathlib import Path

import rescore_locomanip_study
from evaluation.study_cohort import StudyCohort
from evaluation.study_io import write_json


def test_rows_recorded_before_the_warmup_mass_field_rescore(tmp_path: Path) -> None:
  cohort = StudyCohort(masses=(600.0,), seeds=(1001,), draws=2)
  rows = [
    {
      **{k: v for k, v in row.items() if k != "warmup_mass_kg"},
      "arm": arm,
      "observed": True,
      "worker_failure": False,
      "complete": True,
      "combined_failure": False,
      "timeout": False,
      "robot_displacement_m": 1.0,
      "actual_mass_kg": row["mass_kg"],
    }
    for row in cohort.conditions()
    for arm in ("reference", "candidate")
  ]
  archived = {"masses": [600.0], "seeds": [1001], "draws": 2}
  write_json(
    tmp_path / "cohort.json",
    {
      "cohort": archived,
      "reference": {"checkpoint": None},
      "candidate": {"checkpoint": None},
    },
  )
  write_json(tmp_path / "episodes.json", rows)

  rescore_locomanip_study.rescore(tmp_path)

  report = json.loads((tmp_path / "rescored-report.json").read_text())
  assert report["complete_matched_data"] is True
  assert report["walking_preserved"] is True
