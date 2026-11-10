"""The tmux launcher against a private server, so no real session is touched."""

from __future__ import annotations

import shutil
import subprocess
import time
from typing import TYPE_CHECKING

import pytest
from evaluation.tmux_launch import (
  TRAINING_WINDOW,
  idle_pane,
  in_training_window,
  launch,
  new_window,
  training_session,
)

if TYPE_CHECKING:
  from collections.abc import Callable, Iterator
  from pathlib import Path

pytestmark = pytest.mark.skipif(shutil.which("tmux") is None, reason="needs tmux")

#: What the `training` shell function does, down to the attach that cannot succeed.
ALIAS = (
  "sh",
  "-c",
  'name="$(basename "$PWD")_training"; '
  'tmux new-session -d -s "$name" -n tensorboard -c "$PWD"; '
  f'tmux new-window -t "=$name" -n {TRAINING_WINDOW} -c "$PWD"; '
  'tmux attach -t "=$name"',
)


@pytest.fixture
def session(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[str]:
  """Build the training session on an empty socket directory, then stop it."""
  monkeypatch.setenv("TMUX_TMPDIR", str(tmp_path))
  monkeypatch.delenv("TMUX", raising=False)
  monkeypatch.delenv("TMUX_PANE", raising=False)
  monkeypatch.setenv("SHELL", "/bin/sh")
  yield training_session(tmp_path, ALIAS)
  subprocess.run(["tmux", "kill-server"], capture_output=True)


def _wait_until(condition: Callable[[], bool], timeout_s: float = 10.0) -> bool:
  deadline = time.monotonic() + timeout_s
  while time.monotonic() < deadline:
    if condition():
      return True
    time.sleep(0.1)
  return False


def test_session_is_built_once_by_the_alias(session: str, tmp_path: Path) -> None:
  assert session == f"{tmp_path.name}_training"
  windows = subprocess.check_output(
    ["tmux", "list-windows", "-t", f"={session}", "-F", "#{window_name}"], text=True
  )
  assert windows.split() == ["tensorboard", TRAINING_WINDOW]
  assert training_session(tmp_path, ("false",)) == session


def test_an_alias_that_builds_nothing_is_reported(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
  monkeypatch.setenv("TMUX_TMPDIR", str(tmp_path))
  monkeypatch.delenv("TMUX", raising=False)
  with pytest.raises(RuntimeError, match="did not create"):
    training_session(tmp_path, ("true",))


def test_launch_types_the_bare_command_and_follows_it(
  session: str, tmp_path: Path
) -> None:
  target = f"={session}:{TRAINING_WINDOW}"
  process = launch(["sleep", "1.5"], idle_pane(target, tmp_path))
  assert process.running() and process.window.startswith(f"{session}:")
  shown = subprocess.check_output(
    ["tmux", "capture-pane", "-p", "-t", process.pane], text=True
  )
  assert "sleep 1.5" in shown and ">" not in shown and "|" not in shown
  with pytest.raises(RuntimeError, match="running a command"):
    idle_pane(target, tmp_path, settle_s=0.3)
  assert _wait_until(lambda: not process.running())
  assert idle_pane(target, tmp_path) == process.pane


def test_idle_pane_refuses_another_directory(session: str, tmp_path: Path) -> None:
  with pytest.raises(RuntimeError, match="is not in"):
    idle_pane(f"={session}:{TRAINING_WINDOW}", tmp_path.parent)


def test_launch_reports_a_command_that_never_starts(
  session: str, tmp_path: Path
) -> None:
  pane = new_window(session, "coordinator", tmp_path)
  with pytest.raises(RuntimeError, match="did not start"):
    launch(["no-such-command-here"], pane, timeout_s=1.0)


def test_only_the_training_window_coordinates(
  session: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
  assert not in_training_window(session)
  socket = subprocess.check_output(
    ["tmux", "display-message", "-p", "-t", f"={session}:", "#{socket_path}"],
    text=True,
  ).strip()
  monkeypatch.setenv("TMUX", f"{socket},0,0")

  monkeypatch.setenv("TMUX_PANE", new_window(session, "validate-200", tmp_path))
  assert not in_training_window(session)
  training = idle_pane(f"={session}:{TRAINING_WINDOW}", tmp_path)
  monkeypatch.setenv("TMUX_PANE", training)
  assert in_training_window(session) and not in_training_window("another")


def test_wait_returns_once_the_process_is_gone(session: str, tmp_path: Path) -> None:
  process = launch(["sleep", "0.6"], new_window(session, "train-test", tmp_path))
  process.wait(poll_s=0.1)
  assert not process.running()
  names = subprocess.check_output(
    ["tmux", "list-windows", "-t", f"={session}", "-F", "#{window_name}"], text=True
  )
  assert "train-test" in names.split()
