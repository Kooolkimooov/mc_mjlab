"""Split one control tick's wall time into controller wait, state exchange and GPU sim."""

from __future__ import annotations

import argparse
import json
import os
import statistics
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch
import warp as wp
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg

from mc_mjlab.actions.mc_rtc_residual_action import McRtcResidualActionBase

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnvCfg

DEFAULT_TASK = "Mc-Mjlab-Locomanip-Study-Locomanipcontroller-Hrp5P-Control"


@dataclass
class TickLog:
  """Per-phase wall seconds, accumulated across the measured window."""

  phase_seconds: dict[str, float] = field(default_factory=dict)
  collect_waits: list[float] = field(default_factory=list)
  collect_resets: list[int] = field(default_factory=list)
  solve_latencies: list[float] = field(default_factory=list)
  recording: bool = False

  def add(self, phase: str, seconds: float) -> None:
    """Accumulate one phase sample while the measured window is open."""
    if self.recording:
      self.phase_seconds[phase] = self.phase_seconds.get(phase, 0.0) + seconds


class TimedManager:
  """Forward to the native manager, timing the blocking collect and the dispatch."""

  def __init__(self, manager: Any, term: McRtcResidualActionBase, log: TickLog) -> None:
    self._manager = manager
    self._term = term
    self._log = log
    self._dispatched_at = 0.0
    self._dispatched_resets = 0

  def __getattr__(self, name: str) -> Any:
    return getattr(self._manager, name)

  def dispatch(self, command: Any) -> None:
    """Send the command and remember how many resets ride inside it."""
    start = time.perf_counter()
    self._manager.dispatch(command)
    self._dispatched_at = time.perf_counter()

    self._dispatched_resets = int(self._term._dispatch_resets.sum())
    self._log.add("dispatch", self._dispatched_at - start)

  def collect(self) -> Any:
    """Block on the workers and record how long the simulation waited for them."""
    start = time.perf_counter()
    failed = self._manager.collect()
    end = time.perf_counter()

    self._log.add("collect_wait", end - start)
    if self._log.recording:
      self._log.collect_waits.append(end - start)
      self._log.collect_resets.append(self._dispatched_resets)
      self._log.solve_latencies.append(end - self._dispatched_at)
    return failed


def timed(
  function: Callable[..., Any], phase: str, log: TickLog, sync: bool
) -> Callable[..., Any]:
  """Wrap a call so its wall time, GPU work included when syncing, lands on one phase."""

  def wrapper(*args: Any, **kwargs: Any) -> Any:
    start = time.perf_counter()
    result = function(*args, **kwargs)
    if sync:
      wp.synchronize()
    log.add(phase, time.perf_counter() - start)
    return result

  return wrapper


def apply_scale(cfg: ManagerBasedRlEnvCfg, num_envs: int, num_workers: int) -> None:
  """Point a registered cfg at this benchmark's environment and worker counts."""
  cfg.scene.num_envs = num_envs
  for action in cfg.actions.values():
    if hasattr(action, "num_workers"):
      action.num_workers = num_workers  # ty: ignore[invalid-assignment]
    if hasattr(action, "console_output"):
      action.console_output = "none"  # ty: ignore[invalid-assignment]
    if hasattr(action, "print_residual_every"):
      action.print_residual_every = 0  # ty: ignore[invalid-assignment]


def controller_term(env: ManagerBasedRlEnv) -> McRtcResidualActionBase:
  """Return the environment's one mc_rtc action term."""
  for name in env.action_manager.active_terms:
    term = env.action_manager.get_term(name)
    if isinstance(term, McRtcResidualActionBase):
      return term
  raise RuntimeError("task has no mc_rtc action term")


def worker_pids() -> list[int]:
  """List this process's live controller workers."""
  children = Path(f"/proc/{os.getpid()}/task/{os.getpid()}/children").read_text()
  pids = []
  for pid in map(int, children.split()):
    command = Path(f"/proc/{pid}/comm").read_text().strip()
    if command.startswith("mc_rtc_interfac"):
      pids.append(pid)
  return sorted(pids)


def pin_workers(cpus: list[int]) -> int:
  """Give each worker one CPU from the list, round-robin; return the worker count."""
  pids = worker_pids()
  for index, pid in enumerate(pids):
    os.sched_setaffinity(pid, {cpus[index % len(cpus)]})
  return len(pids)


def instrument(env: ManagerBasedRlEnv, log: TickLog, sync: bool) -> None:
  """Install the phase timers on the live environment."""
  term = controller_term(env)
  term._manager = TimedManager(term._manager, term, log)

  bridge = term._bridge
  bridge.fill_controller_input = timed(  # ty: ignore[invalid-assignment]
    bridge.fill_controller_input, "state_download", log, sync=False
  )
  bridge.upload_controller_output = timed(  # ty: ignore[invalid-assignment]
    bridge.upload_controller_output, "output_upload", log, sync
  )
  env.sim.step = timed(env.sim.step, "sim_step", log, sync)  # ty: ignore[invalid-assignment]


def percentile(values: list[float], share: float) -> float:
  """Nearest-rank percentile of a non-empty sample."""
  ordered = sorted(values)
  return ordered[min(len(ordered) - 1, round(share * (len(ordered) - 1)))]


def wait_summary(waits: list[float]) -> dict[str, float | int]:
  """Count, median, p99 and total of one class of collect waits, in milliseconds."""
  if not waits:
    return {"ticks": 0}
  return {
    "ticks": len(waits),
    "median_ms": 1e3 * statistics.median(waits),
    "p99_ms": 1e3 * percentile(waits, 0.99),
    "max_ms": 1e3 * max(waits),
    "total_s": sum(waits),
  }


def summarize(
  log: TickLog, wall: float, steps: int, num_envs: int, ticks_per_step: int
) -> dict[str, Any]:
  """Reduce the tick log to throughput, phase shares and reset-conditioned waits."""
  phases = dict(log.phase_seconds)
  phases["other"] = wall - sum(phases.values())

  plain = [
    w for w, r in zip(log.collect_waits, log.collect_resets, strict=True) if r == 0
  ]
  resetting = [
    w for w, r in zip(log.collect_waits, log.collect_resets, strict=True) if r > 0
  ]
  plain_latency = [
    s for s, r in zip(log.solve_latencies, log.collect_resets, strict=True) if r == 0
  ]

  return {
    "env_steps_per_s": num_envs * steps / wall,
    "policy_step_ms": 1e3 * wall / steps,
    "control_tick_ms": 1e3 * wall / (steps * ticks_per_step),
    "wall_s": wall,
    "phase_share": {name: seconds / wall for name, seconds in phases.items()},
    "phase_ms_per_tick": {
      name: 1e3 * seconds / (steps * ticks_per_step) for name, seconds in phases.items()
    },
    "collect_wait_plain": wait_summary(plain),
    "collect_wait_resetting": wait_summary(resetting),
    "solve_latency_plain_median_ms": (
      1e3 * statistics.median(plain_latency) if plain_latency else None
    ),
    "resets_dispatched": sum(log.collect_resets),
  }


def measure(args: argparse.Namespace) -> dict[str, Any]:
  """Build the task, run the warmup and measured windows, and return the summary."""
  cfg = load_env_cfg(args.task)
  apply_scale(cfg, args.num_envs, args.num_workers)
  if args.no_events:
    cfg.events = {
      name: event for name, event in cfg.events.items() if event.mode != "interval"
    }

  env = ManagerBasedRlEnv(cfg, device=args.device)
  # After the build: the action term sets its own thread count when it starts.
  if args.torch_threads is not None:
    torch.set_num_threads(args.torch_threads)

  term = controller_term(env)
  log = TickLog()
  try:
    pinned = pin_workers(args.pin_cpus) if args.pin_cpus else 0
    instrument(env, log, sync=not args.no_sync)
    env.reset()
    action = torch.zeros(args.num_envs, env.action_manager.total_action_dim)
    action = action.to(args.device)

    with torch.inference_mode():
      for _ in range(args.warmup):
        env.step(action)
      wp.synchronize()

      log.recording = True
      start = time.perf_counter()
      for _ in range(args.steps):
        env.step(action)
      wp.synchronize()
      wall = time.perf_counter() - start
      log.recording = False

    ticks_per_step = cfg.decimation // term.cfg.frameskip
    summary = summarize(log, wall, args.steps, args.num_envs, ticks_per_step)
    summary["config"] = {
      "task": args.task,
      "num_envs": args.num_envs,
      "num_workers": len(worker_pids()),
      "pinned_workers": pinned,
      "pin_cpus": args.pin_cpus,
      "torch_threads": torch.get_num_threads(),
      "steps": args.steps,
      "warmup": args.warmup,
      "sync": not args.no_sync,
      "no_events": args.no_events,
      "label": args.label,
    }
    return summary
  finally:
    term.close()
    env.close()


def parse_cpus(text: str) -> list[int]:
  """Expand a taskset-style list such as `0-15` or `0,2,4-7`."""
  cpus: list[int] = []
  for part in text.split(","):
    first, _, last = part.partition("-")
    cpus.extend(range(int(first), int(last or first) + 1))
  return cpus


def main() -> None:
  """Run one benchmark configuration and print its summary as one JSON line."""
  parser = argparse.ArgumentParser()
  parser.add_argument("--task", default=DEFAULT_TASK)
  parser.add_argument("--num-envs", type=int, default=256)
  parser.add_argument("--num-workers", type=int, default=64)
  parser.add_argument("--steps", type=int, default=100)
  parser.add_argument("--warmup", type=int, default=20)
  parser.add_argument("--torch-threads", type=int, default=None)
  parser.add_argument("--pin-cpus", type=parse_cpus, default=None)
  parser.add_argument("--no-sync", action="store_true")
  parser.add_argument("--no-events", action="store_true")
  parser.add_argument("--label", default="")
  parser.add_argument("--device", default="cuda:0")
  parser.add_argument("--output", type=Path, default=None)
  args = parser.parse_args()

  summary = measure(args)
  line = json.dumps(summary)
  print(line, flush=True)
  if args.output is not None:
    with args.output.open("a") as stream:
      stream.write(line + "\n")


if __name__ == "__main__":
  main()
