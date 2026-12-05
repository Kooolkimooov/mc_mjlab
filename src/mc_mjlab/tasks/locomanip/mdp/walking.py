"""Forward walking progress over a sliding window, and the gate it drives."""

from __future__ import annotations

import torch


class ForwardProgress:
  """Distance each root covered along its heading over the last window of steps."""

  def __init__(
    self, num_envs: int, window_steps: int, device: torch.device | str
  ) -> None:
    self._history = torch.zeros(num_envs, window_steps + 1, 2, device=device)
    self._cursor = 0
    self._fresh = torch.ones(num_envs, dtype=torch.bool, device=device)

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    """Restart the window; the next update fills it with that step's position."""
    self._fresh[slice(None) if env_ids is None else env_ids] = True

  def update(self, xy: torch.Tensor, yaw: torch.Tensor) -> torch.Tensor:
    """Record this step's position; return the progress along ``yaw``, in metres."""
    self._history[self._fresh] = xy[self._fresh].unsqueeze(1)
    self._fresh[:] = False

    self._history[:, self._cursor] = xy
    self._cursor = (self._cursor + 1) % self._history.shape[1]
    oldest = self._history[:, self._cursor]

    heading = torch.stack((torch.cos(yaw), torch.sin(yaw)), dim=-1)
    return ((xy - oldest) * heading).sum(dim=-1)


def walking_gate(
  progress_m: torch.Tensor,
  hold_s: torch.Tensor,
  min_speed_m_s: float,
  window_s: float,
  walk_onset_s: float,
) -> torch.Tensor:
  """0 where walking is due and the window fell short of the speed, else 1."""
  # Due once the controller's first step has had a full window to show progress.
  due = hold_s >= walk_onset_s + window_s
  walking = progress_m >= min_speed_m_s * window_s
  return (~due | walking).to(progress_m.dtype)
