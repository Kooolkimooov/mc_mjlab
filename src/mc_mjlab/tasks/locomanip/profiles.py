"""The per-robot Locomanip inputs that no mc_rtc module can supply."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

from mc_mjlab import MC_RTC_CONFIG_PATH
from mc_mjlab.tasks.locomanip.mdp.events import CART_MASS_RANGE_KG


@dataclass(frozen=True)
class LocomanipProfile:
  """One robot's mc_rtc profile plus the per-robot values that go with it."""

  mc_rtc_yaml: Path
  """The profile whose ``MainRobot`` decides the robot, and so the task id."""

  cart_init_x: float
  """Where the cart stands, bounded by the arms' reach. docs/locomanip.md#cart_init_x"""

  hand_bodies: dict[str, str]
  """Side to the MuJoCo body whose subtree grasps -- not an mc_rtc frame name."""

  cart_mass_range_kg: tuple[float, float] = CART_MASS_RANGE_KG
  """The payload band, straddling this robot's zero-residual completion edge."""

  episode_length_s: float = 51.66
  """Nominal zero-residual completion plus 2 s. docs/locomanip.md#EPISODE_LENGTH_S"""

  residual_scale_gains: Mapping[str, float] = field(default_factory=dict)
  """Joint regex to a multiplier on the position task's hardware residual scale."""

  real_force_sensors: bool = True
  """False where the module's force sensors are fake; none is fed a wrench."""


HRP5P = LocomanipProfile(
  mc_rtc_yaml=MC_RTC_CONFIG_PATH / "mc_rtc_hrp5_locomanip.yaml",
  cart_init_x=0.90,
  hand_bodies={"left": "Lhand_Link0_Plan2", "right": "Rhand_Link0_Plan2"},
  # Shoulders and elbows: the authority that carries heavy carts.
  # docs/locomanip.md#residual_scale_gains
  residual_scale_gains={"[LR](S[CPRY]|EP)": 2.0},
)

JVRC1 = LocomanipProfile(
  mc_rtc_yaml=MC_RTC_CONFIG_PATH / "mc_rtc_jvrc1_locomanip.yaml",
  cart_init_x=0.75,
  hand_bodies={"left": "L_WRIST_Y_S", "right": "R_WRIST_Y_S"},
)

G1 = LocomanipProfile(
  mc_rtc_yaml=MC_RTC_CONFIG_PATH / "mc_rtc_g1_locomanip.yaml",
  # The controller's own G1 placement: the bar 0.37 m ahead of the feet.
  cart_init_x=0.75,
  # The rubber hand is a geom of the wrist-yaw body, not a body of its own.
  hand_bodies={"left": "left_wrist_yaw_link", "right": "right_wrist_yaw_link"},
  # HRP5P's band scaled by the edges' ratio, 22.3 / 650 kg. docs/locomanip.md#g1
  cart_mass_range_kg=(13.5, 31.0),
  episode_length_s=41.14,
  real_force_sensors=False,
)

#: Every robot the task registers, in registration order.
PROFILES: tuple[LocomanipProfile, ...] = (HRP5P, JVRC1, G1)
