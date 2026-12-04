"""play_locomanip pins the cart payload and hands everything else to mjlab's play."""

from __future__ import annotations

import math
import sys

import mjlab.scripts.play as mjlab_play
import play_locomanip
import pytest
from conftest import requires_controller
from mjlab.tasks.registry import load_env_cfg

from mc_mjlab.tasks.locomanip.cart import cart_nominal_mass_kg
from mc_mjlab.tasks.locomanip.profiles import HRP5P
from mc_mjlab.tasks.locomanip_study import CONTROL_TASK_ID

pytestmark = requires_controller(HRP5P.mc_rtc_yaml)


def test_play_draws_every_cart_at_the_pinned_mass(
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  # Registered so teardown restores what main() replaces.
  monkeypatch.setattr(mjlab_play, "load_env_cfg", mjlab_play.load_env_cfg)
  played = {}

  def fake_play() -> None:
    played["argv"] = list(sys.argv)
    played["cfg"] = mjlab_play.load_env_cfg(CONTROL_TASK_ID, play=True)

  monkeypatch.setattr(mjlab_play, "main", fake_play)
  argv = [CONTROL_TASK_ID, "--mass-kg", "26", "--num-envs", "1"]
  monkeypatch.setattr(sys, "argv", ["play_locomanip.py", *argv])

  play_locomanip.main()

  assert played["argv"] == ["play", CONTROL_TASK_ID, "--num-envs", "1"]
  pinned = played["cfg"].events["cart_payload"].params
  drawn = [math.exp(2.0 * a) * cart_nominal_mass_kg() for a in pinned["alpha_range"]]
  assert drawn == pytest.approx([26.0, 26.0])
  original = load_env_cfg(CONTROL_TASK_ID, play=True).events["cart_payload"].params
  assert {**pinned, "alpha_range": None} == {**original, "alpha_range": None}


def test_a_task_without_a_cart_payload_is_refused() -> None:
  cfg = load_env_cfg(CONTROL_TASK_ID, play=True)
  del cfg.events["cart_payload"]

  with pytest.raises(SystemExit, match="cart payload"):
    play_locomanip.pin_cart_mass(cfg, 26.0)
