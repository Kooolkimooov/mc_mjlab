"""mjlab's `play` with every episode's cart payload pinned to one mass."""

from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from typing import TYPE_CHECKING

import mjlab.scripts.play as mjlab_play

from mc_mjlab.tasks.locomanip.cart import cart_nominal_mass_kg
from mc_mjlab.tasks.locomanip.mdp.events import mass_alpha_range

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnvCfg


def main() -> None:
  """Take --mass-kg and hand every other argument to `uv run play`."""
  parser = argparse.ArgumentParser(
    description=__doc__ + " Every other argument goes to `uv run play`.",
    usage="%(prog)s TASK --mass-kg KG [play options]",
    allow_abbrev=False,
  )
  parser.add_argument("--mass-kg", type=float, required=True)
  args, play_args = parser.parse_known_args()

  load_env_cfg = mjlab_play.load_env_cfg

  def load_pinned(task_name: str, play: bool = False) -> ManagerBasedRlEnvCfg:
    """The registered cfg, its cart drawn at --mass-kg."""
    return pin_cart_mass(load_env_cfg(task_name, play=play), args.mass_kg)

  mjlab_play.load_env_cfg = load_pinned  # ty: ignore[invalid-assignment]
  sys.argv = ["play", *play_args]
  mjlab_play.main()


def pin_cart_mass(cfg: ManagerBasedRlEnvCfg, mass_kg: float) -> ManagerBasedRlEnvCfg:
  """Narrow the cart payload's draw to exactly ``mass_kg``."""
  payload = cfg.events.get("cart_payload")
  if payload is None:
    raise SystemExit("--mass-kg needs a task that draws a cart payload")
  alpha = mass_alpha_range((mass_kg, mass_kg), cart_nominal_mass_kg())
  cfg.events["cart_payload"] = replace(
    payload, params={**payload.params, "alpha_range": alpha}
  )
  return cfg


if __name__ == "__main__":
  main()
