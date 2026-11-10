"""Exact identities of the artifacts and checkouts a study record cites."""

from __future__ import annotations

import hashlib
import subprocess
from pathlib import Path


def file_identity(path: Path) -> dict:
  """Hash exact artifact bytes without storing checkpoint contents in Git."""
  if not path.is_file():
    return {"path": str(path.resolve()), "present": False}
  with path.open("rb") as stream:
    digest = hashlib.file_digest(stream, "sha256").hexdigest()
  return {"path": str(path.resolve()), "present": True, "sha256": digest}


def revision(path: Path) -> dict:
  """Record a checkout revision and tracked worktree changes separately."""

  def git(*args: str) -> str:
    return subprocess.check_output(["git", "-C", str(path), *args], text=True).strip()

  return {
    "path": str(path.resolve()),
    "head": git("rev-parse", "HEAD"),
    "status": git("status", "--short", "--untracked-files=no"),
  }
