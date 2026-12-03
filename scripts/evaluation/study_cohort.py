"""Typed, batch-independent inputs for the locomanip completion study."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Literal

from evaluation.locomanip_inputs import condition_id

MASS_GRID = (400, 450, 500, 550, 600, 625, 650, 675, 700, 725, 750, 775, 800, 850, 900)
TRANSITION_GRID = tuple(range(600, 801, 25))
#: A nominal zero-residual cart HRP5P always completes, for a recycled row's warm-up.
WARMUP_MASS_KG = 600.0

# HRP5P's layout on G1's 20-24 kg edge. docs/locomanip-study-plan.md#g1_mass_grid
G1_MASS_GRID = (14, 15.5, 17, 18.5, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29.5, 31)
G1_TRANSITION_GRID = tuple(range(20, 29))
# 20 kg warm-ups fell 4 in 480. docs/locomanip-study-plan.md#g1_mass_grid
G1_WARMUP_MASS_KG = 17.0

#: Study robot to its mass axes: grid, equal-weight transition subset, warm-up.
ROBOT_GRIDS: dict[str, dict[str, Any]] = {
  "HRP5P": {
    "masses": MASS_GRID,
    "transition_masses": TRANSITION_GRID,
    "warmup_mass_kg": WARMUP_MASS_KG,
  },
  "G1": {
    "masses": G1_MASS_GRID,
    "transition_masses": G1_TRANSITION_GRID,
    "warmup_mass_kg": G1_WARMUP_MASS_KG,
  },
}


@dataclass(frozen=True)
class StudyCohort:
  """Independent input draws shared across arms and lifecycle cohorts."""

  masses: tuple[float, ...] = MASS_GRID
  seeds: tuple[int, ...] = (1001, 1002)
  draws: int = 8
  lifecycles: tuple[Literal["fresh", "recycled"], ...] = ("fresh", "recycled")
  nominal: bool = False
  transition_masses: tuple[float, ...] = TRANSITION_GRID
  warmup_mass_kg: float = WARMUP_MASS_KG

  def __post_init__(self) -> None:
    # JSON integers would otherwise build Long tensors that cannot meet float masses.
    object.__setattr__(self, "masses", tuple(float(m) for m in self.masses))
    transition = tuple(float(m) for m in self.transition_masses)
    object.__setattr__(self, "transition_masses", transition)
    for values in (self.masses, self.seeds, self.lifecycles):
      if not values or len(values) != len(set(values)):
        raise ValueError("cohort axes must be nonempty and unique")
    if self.draws < 1 or any(not math.isfinite(m) or m <= 0 for m in self.masses):
      raise ValueError("positive draws and finite positive masses required")
    if not set(self.lifecycles) <= {"fresh", "recycled"}:
      raise ValueError("unknown lifecycle")

  def conditions(self) -> list[dict]:
    """Keep nominal repeats in one statistical cluster rather than inflating n."""
    rows = []
    for mass in self.masses:
      for seed in self.seeds:
        for draw in range(self.draws):
          input_id = condition_id(seed, mass, draw)
          cluster = f"nominal/mass={mass:g}" if self.nominal else input_id
          for lifecycle in self.lifecycles:
            rows.append(
              {
                "condition_id": f"{input_id}/lifecycle={lifecycle}",
                "input_id": input_id,
                "cluster_id": cluster,
                "seed": seed,
                "repeat": draw,
                "mass_kg": mass,
                "warmup_mass_kg": self.warmup_mass_kg,
                "lifecycle": lifecycle,
                "nominal": self.nominal,
              }
            )
    return rows
