"""Type bare commands into the `training` tmux session and follow their processes."""

from __future__ import annotations

import os
import re
import shlex
import subprocess
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

#: Builds `<dir>_training`; a shell function. docs/locomanip-study-plan.md#tmux_launch
SESSION_ALIAS = ("zsh", "-ic", "training")
#: The shell window that function leaves beside its tensorboard one.
TRAINING_WINDOW = "training"
#: Foreground commands that mean a pane is sitting at its prompt.
SHELLS = frozenset({"zsh", "bash", "sh", "dash", "fish"})


@dataclass(frozen=True)
class PaneProcess:
  """A command typed into a pane and the process its shell started for it."""

  command: tuple[str, ...]
  pane: str
  window: str
  pid: int

  def running(self) -> bool:
    """Whether that process is alive; the argv match survives a recycled pid."""
    return _argv(self.pid) == self.command

  def wait(self, poll_s: float = 5.0) -> None:
    """Block until the process is gone; its exit status stays with the pane."""
    while self.running():
      time.sleep(poll_s)


def training_session(directory: Path, create: Sequence[str] = SESSION_ALIAS) -> str:
  """Name this directory's training session, building it by the alias when absent."""
  name = re.sub(r"[.:]", "-", f"{directory.resolve().name}_training")
  if not _has_session(name):
    # The alias ends in `tmux attach`; without a terminal that fails harmlessly.
    subprocess.run(
      create, cwd=directory, stdin=subprocess.DEVNULL, capture_output=True, check=False
    )
  if not _has_session(name):
    raise RuntimeError(f"`{create[-1]}` did not create tmux session {name}")
  return name


def in_training_window(session: str) -> bool:
  """Whether this process runs in the session's own training window."""
  pane = os.environ.get("TMUX_PANE")
  if "TMUX" not in os.environ or pane is None:
    return False
  here, window = _display(pane, "#{session_name}\t#{window_name}").split("\t")
  return here == session and window == TRAINING_WINDOW


def idle_pane(target: str, directory: Path, settle_s: float = 15.0) -> str:
  """Resolve a pane by target, refusing one that is busy or in another directory."""
  pane = _display(target, "#{pane_id}")

  # A window the alias just opened is still running its shell's startup files.
  deadline = time.monotonic() + settle_s
  while _display(pane, "#{pane_current_command}") not in SHELLS:
    if time.monotonic() > deadline:
      raise RuntimeError(f"tmux {target} is running a command")
    time.sleep(0.2)

  if Path(_display(pane, "#{pane_current_path}")).resolve() != directory.resolve():
    raise RuntimeError(f"tmux {target} is not in {directory}")
  return pane


def new_window(session: str, name: str, directory: Path) -> str:
  """Open a background window in the session and return its pane."""
  where = ["-d", "-P", "-F", "#{pane_id}", "-c", str(directory)]
  return _tmux("new-window", "-t", f"={session}:", "-n", name, *where)


def launch(command: list[str], pane: str, timeout_s: float = 60.0) -> PaneProcess:
  """Type the command into the pane and wait for its process to appear."""
  shell_pid = int(_display(pane, "#{pane_pid}"))
  window = _display(pane, "#{session_name}:#{window_index}")

  # Typed, not run by tmux: only the pane's own shell has the sourced workspace.
  _tmux("send-keys", "-t", pane, "-l", shlex.join(command))
  _tmux("send-keys", "-t", pane, "Enter")

  deadline = time.monotonic() + timeout_s
  while time.monotonic() < deadline:
    for pid in _children(shell_pid):
      if _argv(pid) == tuple(command):
        return PaneProcess(tuple(command), pane, window, pid)
    time.sleep(0.2)
  raise RuntimeError(f"{command[0]} did not start in tmux {window}; read that pane")


def _has_session(name: str) -> bool:
  probe = subprocess.run(["tmux", "has-session", "-t", f"={name}"], capture_output=True)
  return probe.returncode == 0


def _display(target: str, field: str) -> str:
  return _tmux("display-message", "-p", "-t", target, field)


def _tmux(*args: str) -> str:
  return subprocess.check_output(["tmux", *args], text=True).strip()


def _children(pid: int) -> list[int]:
  """Direct children of a process; ps exits nonzero when there are none."""
  listing = subprocess.run(
    ["ps", "-o", "pid=", "--ppid", str(pid)], capture_output=True, text=True
  )
  return [int(line) for line in listing.stdout.split()]


def _argv(pid: int) -> tuple[str, ...] | None:
  """A live process's arguments; None once it has exited or become a zombie."""
  try:
    raw = Path(f"/proc/{pid}/cmdline").read_bytes()
  except OSError:
    return None
  return tuple(raw.decode().split("\0")[:-1]) or None
