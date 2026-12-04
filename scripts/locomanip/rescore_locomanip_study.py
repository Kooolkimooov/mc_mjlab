"""Rescore archived study validations with the current paired statistics."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import _scripts_path  # noqa: F401
import mjlab  # noqa: F401
from evaluation.identity import file_identity, revision
from evaluation.study_cohort import WARMUP_MASS_KG, StudyCohort
from evaluation.study_io import write_json
from evaluation.study_statistics import summarize


def main() -> None:
  """Write rescored-report.json beside each report.json, which stays as measured."""
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("validations", type=Path, nargs="+")
  args = parser.parse_args()
  for directory in args.validations:
    rescore(directory)


def rescore(directory: Path) -> None:
  """Recompute one validation's report from its own episode records and cohort."""
  manifest = json.loads((directory / "cohort.json").read_text())
  fields = dict(manifest["cohort"])
  for key in ("masses", "seeds", "lifecycles", "transition_masses"):
    if key in fields:
      fields[key] = tuple(fields[key])
  episodes = directory / "episodes.json"
  rows = json.loads(episodes.read_text())
  for row in rows:
    # Rows recorded before the field existed all warmed up at this fixed mass.
    row.setdefault("warmup_mass_kg", WARMUP_MASS_KG)
  report = summarize(rows, StudyCohort(**fields))

  report["reference_checkpoint"] = manifest["reference"]["checkpoint"]
  report["candidate_checkpoint"] = manifest["candidate"]["checkpoint"]
  report["rescored_from"] = {
    "episodes": file_identity(episodes),
    "source": revision(Path(__file__).resolve().parents[2]),
  }
  write_json(directory / "rescored-report.json", report)

  halts = report["halted_completions"] or {"reference": [], "candidate": []}
  print(
    f"{directory}: halted {len(halts['reference'])} -> {len(halts['candidate'])}, "
    f"ratio {report['jointly_completed_displacement_ratio']}, "
    f"walking_preserved {report['walking_preserved']}",
    flush=True,
  )


if __name__ == "__main__":
  main()
