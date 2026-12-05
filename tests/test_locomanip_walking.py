"""The walk gate: progress over a sliding window, and no stability for a stall."""

from __future__ import annotations

import math

import pytest
import torch

from mc_mjlab.tasks.locomanip.mdp.walking import ForwardProgress, walking_gate

WINDOW = 5


def _walk(progress: ForwardProgress, xs: list[float], yaw: float = 0.0) -> list[float]:
  out = []
  for x in xs:
    xy = torch.tensor([[x, 0.0]])
    out.append(progress.update(xy, torch.tensor([yaw])).item())
  return out


def test_progress_spans_exactly_the_window() -> None:
  progress = ForwardProgress(1, WINDOW, "cpu")
  xs = [0.01 * step for step in range(3 * WINDOW)]
  measured = _walk(progress, xs)
  assert measured[:WINDOW] == pytest.approx(xs[:WINDOW])
  assert measured[WINDOW:] == pytest.approx([0.01 * WINDOW] * (2 * WINDOW))


def test_progress_is_measured_along_the_heading() -> None:
  progress = ForwardProgress(1, WINDOW, "cpu")
  sideways = _walk(progress, [0.01 * step for step in range(2 * WINDOW)], math.pi / 2)
  assert sideways[-1] == pytest.approx(0.0, abs=1e-6)

  backwards = ForwardProgress(1, WINDOW, "cpu")
  assert _walk(backwards, [-0.01 * step for step in range(2 * WINDOW)])[-1] < 0


def test_a_reset_restarts_only_its_own_window() -> None:
  progress = ForwardProgress(2, WINDOW, "cpu")
  for step in range(2 * WINDOW):
    progress.update(torch.full((2, 2), 0.01 * step), torch.zeros(2))
  progress.reset(torch.tensor([0]))
  moved = progress.update(torch.full((2, 2), 1.0), torch.zeros(2))
  assert moved[0].item() == 0.0 and moved[1].item() > 0.0


def test_a_stall_earns_no_stability_once_walking_is_due() -> None:
  speed, window, onset = 0.02, 3.0, 2.8
  due = torch.tensor([onset + window])
  stability = torch.linspace(0.0, 1.0, 11)
  stalled = stability * walking_gate(torch.tensor([0.0]), due, speed, window, onset)
  walking = walking_gate(torch.tensor([speed * window]), due, speed, window, onset)
  # However stable a stall is, it scores no more than the least stable walk.
  assert stalled.max().item() == 0.0 <= (stability * walking).min().item()
  assert walking.item() == 1.0


def test_no_walk_is_asked_before_the_first_step_has_a_full_window() -> None:
  speed, window, onset = 0.02, 3.0, 2.8
  hold = torch.tensor([0.0, onset + window - 0.02, onset + window])
  gate = walking_gate(torch.zeros(3), hold, speed, window, onset)
  assert gate.tolist() == [1.0, 1.0, 0.0]
