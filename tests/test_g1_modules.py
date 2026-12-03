"""LocomanipController's LMC/G1 must be mc_g1's default G1 plus its force sensors."""

from __future__ import annotations

import mjlab  # noqa: F401
import pytest

from mc_mjlab.robots import robot_module as mc_rtc
from mc_mjlab.robots.G1 import g1_constants
from mc_mjlab.robots.registry import ROBOTS
from mc_mjlab.utils.controller_install import robot_module_is_installed

DEFAULT, WRAPPER = g1_constants.G1_MC_RTC_MODULE_NAME, "LMC/G1"

pytestmark = pytest.mark.skipif(
  not all(robot_module_is_installed(name) for name in (DEFAULT, WRAPPER)),
  reason="mc_g1's G1 and LocomanipController's LMC/G1 are not both installed",
)


def force_sensors(module_name: str) -> set[str]:
  module = mc_rtc.get_robot_module(module_name)
  return {mc_rtc._decode_joint_key(s.name()) for s in module.forceSensors()}


def test_the_wrapper_shares_every_joint_table_with_the_default() -> None:
  for query in (
    mc_rtc.get_ref_joint_order,
    mc_rtc.get_default_root_position,
    mc_rtc.get_fixed_joints,
    mc_rtc.get_effort_limits,
    mc_rtc.get_position_bounds,
    mc_rtc.get_root_body,
  ):
    assert query(WRAPPER) == query(DEFAULT), query.__name__
  joints = set(mc_rtc.get_ref_joint_order(DEFAULT))
  assert mc_rtc.get_default_joint_positions(
    WRAPPER, joints
  ) == mc_rtc.get_default_joint_positions(DEFAULT, joints)
  assert ROBOTS[WRAPPER] == ROBOTS[DEFAULT]


def test_only_the_wrapper_declares_the_force_sensors_the_mjcf_carries() -> None:
  assert not force_sensors(DEFAULT)
  assert force_sensors(WRAPPER) == set(g1_constants.G1_FORCE_SENSOR_SITES)
  spec = g1_constants.get_spec()  # The sensors dangle once their spec is freed.
  sensors = {s.name for s in spec.sensors}
  for name in g1_constants.G1_FORCE_SENSOR_SITES:
    assert {f"{name}_fsensor", f"{name}_tsensor"} <= sensors
