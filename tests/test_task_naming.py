"""Task ids name the controller build only where the mc_rtc config does."""

from __future__ import annotations

from pathlib import Path

import mjlab  # noqa: F401
import pytest

from mc_mjlab.tasks.naming import get_task_name


@pytest.mark.parametrize(
  ("entry", "expected"),
  [
    ("", "Mc-Mjlab-Cart-Pushcontroller-Lmc-G1-Credit"),
    (
      'ControllerCommit: "12e4567"\n',
      "Mc-Mjlab-Cart-Pushcontroller-12E4567-Lmc-G1-Credit",
    ),
  ],
)
def test_the_controller_commit_follows_the_controller(
  tmp_path: Path, entry: str, expected: str
) -> None:
  config = tmp_path / "mc_rtc.yaml"
  config.write_text(f"MainRobot: LMC/G1\nEnabled: PushController\n{entry}")
  assert get_task_name("cart", config, "credit") == expected
