"""Delete all but each training run's best checkpoints, keeping any still in use."""

from __future__ import annotations

import argparse
import json
import re
import time
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

REPO = Path(__file__).resolve().parents[1]
DEFAULT_METRIC = "Train/mean_reward"
CHECKPOINT = re.compile(r"model_(\d+)\.pt$")
CHECKPOINT_TOKEN = re.compile(rb"[\w./-]*model_\d+\.pt")
EVAL_DIR = re.compile(r"^[a-z][a-z-]*-(\d+)(-zero)?$")
# .jsonl traces are excluded: they are most of the bytes and name no checkpoint.
TEXT_SUFFIXES = {".json", ".yaml", ".yml", ".log", ".md", ".txt", ".csv", ".diff"}


@dataclass
class RunPlan:
  """One run's checkpoints split into kept (with reasons) and deleted."""

  run: Path
  keep: dict[int, list[str]] = field(default_factory=dict)
  delete: list[Path] = field(default_factory=list)
  top: list[tuple[int, float]] = field(default_factory=list)
  skipped: str | None = None
  warning: str | None = None

  @property
  def delete_bytes(self) -> int:
    """Bytes freed by this run's deletions."""
    return sum(p.stat().st_size for p in self.delete)


def main() -> None:
  """Plan the prune, print it, and delete only with --delete."""
  args = _parser().parse_args()
  root = args.root.resolve()

  references = _referenced_checkpoints(root)
  doc_lines = _doc_lines()
  plans = [
    _plan_run(run, checkpoints, root, references, doc_lines, args)
    for run, checkpoints in sorted(_runs(root).items())
  ]
  plans = [p for p in plans if p.delete or p.skipped]

  _print_plans(plans, root)
  if args.plan:
    _write_plan(plans, args.plan)
  if not args.delete:
    print("dry run: pass --delete to remove these files")
    return

  for plan in plans:
    for path in plan.delete:
      path.unlink()
  print(f"deleted {sum(len(p.delete) for p in plans)} checkpoints")


def _parser() -> argparse.ArgumentParser:
  parser = argparse.ArgumentParser(
    description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter
  )
  parser.add_argument("--root", type=Path, default=REPO / "logs")
  parser.add_argument("--keep", type=int, default=5, help="best checkpoints per run")
  parser.add_argument(
    "--metric",
    default=DEFAULT_METRIC,
    help=f"a run without it warns and ranks by {DEFAULT_METRIC}",
  )
  parser.add_argument(
    "--minimize", action="store_true", help="lower --metric is better"
  )
  parser.add_argument("--window", type=int, default=20, help="iterations averaged")
  parser.add_argument(
    "--min-age-hours", type=float, default=1.0, help="skip runs written more recently"
  )
  parser.add_argument("--plan", type=Path, help="also write the plan as JSON")
  parser.add_argument("--delete", action="store_true", help="actually delete")
  return parser


def _referenced_checkpoints(root: Path) -> set[tuple[str, str]]:
  """Return (run dir, file) of every checkpoint a log, report or doc names."""
  sources = {root, REPO / "logs", REPO / "docs", REPO / "scripts", REPO / "tests"}
  references = set()
  for source in sources:
    for path in source.rglob("*"):
      if path.suffix not in TEXT_SUFFIXES and path.suffix != ".py":
        continue
      if not path.is_file():
        continue
      for token in set(CHECKPOINT_TOKEN.findall(path.read_bytes())):
        named = Path(token.decode(errors="ignore"))
        references.add((named.parent.name, named.name))
  return references


def _doc_lines() -> list[str]:
  """Return every line of the hand-written docs and the README."""
  files = [*(REPO / "docs").rglob("*.md"), REPO / "README.md"]
  return [line for f in files for line in f.read_text(errors="ignore").splitlines()]


def _runs(root: Path) -> dict[Path, list[tuple[int, Path]]]:
  """Group numbered checkpoints by the directory holding them."""
  runs = defaultdict(list)
  for path in root.rglob("model_*.pt"):
    match = CHECKPOINT.search(path.name)
    if match:
      runs[path.parent].append((int(match.group(1)), path))
  return {run: sorted(checkpoints) for run, checkpoints in runs.items()}


def _plan_run(
  run: Path,
  checkpoints: list[tuple[int, Path]],
  root: Path,
  references: set[tuple[str, str]],
  doc_lines: list[str],
  args: argparse.Namespace,
) -> RunPlan:
  """Keep the top checkpoints plus the protected ones; delete the rest."""
  plan = RunPlan(run)
  if len(checkpoints) <= args.keep:
    return plan

  newest = max(p.stat().st_mtime for p in run.iterdir())
  if time.time() - newest < args.min_age_hours * 3600:
    plan.skipped = "written recently; may still be training"
    return plan

  scalars = _metric_series(run, {args.metric, DEFAULT_METRIC})
  series, minimize = scalars.get(args.metric), args.minimize
  if not series:
    plan.warning = f"no {args.metric}; ranked by {DEFAULT_METRIC}"
    series, minimize = scalars.get(DEFAULT_METRIC), False
  if not series:
    plan.skipped = f"no {args.metric} or {DEFAULT_METRIC} in its event files"
    return plan

  iterations = {i for i, _ in checkpoints}
  plan.top = _rank(series, iterations, args.window, minimize)[: args.keep]
  reasons: dict[int, list[str]] = defaultdict(list)
  for iteration, _ in plan.top:
    reasons[iteration].append("top")
  reasons[max(iterations)].append("last")
  for iteration, path in checkpoints:
    if (run.name, path.name) in references:
      reasons[iteration].append("ref")
  for iteration in _doc_mentions(run, iterations, doc_lines):
    reasons[iteration].append("doc")
  for iteration in _evaluated(run, iterations, root):
    reasons[iteration].append("eval")

  plan.keep = dict(sorted(reasons.items()))
  plan.delete = [p for i, p in checkpoints if i not in reasons]
  return plan


def _metric_series(run: Path, metrics: set[str]) -> dict[str, dict[int, float]]:
  """Read the named scalars from every event file in the run, keyed by iteration."""
  series: dict[str, dict[int, float]] = defaultdict(dict)
  for events in sorted(run.glob("events.out.tfevents*")):
    accumulator = EventAccumulator(str(events), size_guidance={"scalars": 0})
    accumulator.Reload()
    for metric in metrics & set(accumulator.Tags()["scalars"]):
      series[metric].update({e.step: e.value for e in accumulator.Scalars(metric)})
  return series


def _rank(
  series: dict[int, float], iterations: set[int], window: int, minimize: bool
) -> list[tuple[int, float]]:
  """Order checkpoints by the metric's trailing mean, best first, later on ties."""
  scored = []
  for iteration in iterations:
    steps = range(iteration - window + 1, iteration + 1)
    values = [series[s] for s in steps if s in series]
    if values:
      scored.append((iteration, sum(values) / len(values)))

  # Deterministic ties keep a rerun from deleting another arbitrary checkpoint.
  sign = 1 if minimize else -1
  return sorted(scored, key=lambda item: (sign * item[1], -item[0]))


def _doc_mentions(run: Path, iterations: set[int], doc_lines: list[str]) -> set[int]:
  """Return iterations a doc line names beside this run's name or label."""
  names = {run.name}
  label = run.name.split("_", 2)[-1]
  if not label[:1].isdigit():
    names.add(label)

  mentioned = set()
  for line in doc_lines:
    if any(name in line for name in names):
      mentioned |= {int(m) for m in re.findall(r"model_(\d+)", line)}
  return mentioned & iterations


def _evaluated(run: Path, iterations: set[int], root: Path) -> set[int]:
  """Return iterations with an evaluation dir (validation-1999, held-out-1999)."""
  evaluated = set()
  for ancestor in run.parents:
    if ancestor == root or ancestor.parent == root:
      break
    for child in ancestor.iterdir():
      match = EVAL_DIR.match(child.name)
      if child.is_dir() and match:
        evaluated.add(int(match.group(1)))
  return evaluated & iterations


def _print_plans(plans: list[RunPlan], root: Path) -> None:
  total = 0
  for plan in plans:
    name = plan.run.relative_to(root)
    if plan.skipped:
      print(f"  skip       | {name}: {plan.skipped}")
      continue
    size = plan.delete_bytes
    total += size
    keep = " ".join(f"{i}({','.join(r)})" for i, r in plan.keep.items())
    print(f"{size / 1e9:5.2f}GB del {len(plan.delete):3d} | {name}")
    if plan.warning:
      print(f"      WARNING: {plan.warning}")
    print(f"      keep: {keep}")
  print(f"\nTOTAL delete: {total / 1e9:.2f} GB")


def _write_plan(plans: list[RunPlan], path: Path) -> None:
  record = {
    str(p.run): {
      "skipped": p.skipped,
      "warning": p.warning,
      "keep": {str(i): r for i, r in p.keep.items()},
      "top": p.top,
      "delete": [str(d) for d in p.delete],
    }
    for p in plans
  }
  path.write_text(json.dumps(record, indent=1))


if __name__ == "__main__":
  main()
