"""LocomanipController's LMC/G1 must be mc_g1's default G1 plus its force sensors."""

from __future__ import annotations

import mjlab  # noqa: F401
import numpy as np
import pytest

from mc_mjlab.robots import robot_module as mc_rtc
from mc_mjlab.robots.G1 import g1_constants
from mc_mjlab.robots.registry import ROBOTS
from mc_mjlab.utils.controller_install import robot_module_is_installed

DEFAULT, WRAPPER = g1_constants.G1_MC_RTC_MODULE_NAME, "LMC/G1"
WEIGHED = g1_constants.G1_WEIGHED_MODULE_NAME

pytestmark = pytest.mark.skipif(
  not all(robot_module_is_installed(name) for name in (DEFAULT, WRAPPER, WEIGHED)),
  reason="mc_g1's G1 and LocomanipController's wrappers are not all installed",
)


def force_sensors(module_name: str) -> set[str]:
  module = mc_rtc.get_robot_module(module_name)
  return {mc_rtc._decode_joint_key(s.name()) for s in module.forceSensors()}


@pytest.mark.parametrize("wrapper", [WRAPPER, WEIGHED])
def test_the_wrappers_share_every_joint_table_with_the_default(wrapper: str) -> None:
  for query in (
    mc_rtc.get_ref_joint_order,
    mc_rtc.get_default_root_position,
    mc_rtc.get_fixed_joints,
    mc_rtc.get_effort_limits,
    mc_rtc.get_position_bounds,
    mc_rtc.get_root_body,
  ):
    assert query(wrapper) == query(DEFAULT), query.__name__
  joints = set(mc_rtc.get_ref_joint_order(DEFAULT))
  assert mc_rtc.get_default_joint_positions(
    wrapper, joints
  ) == mc_rtc.get_default_joint_positions(DEFAULT, joints)


def test_the_unweighed_wrapper_is_the_same_robot() -> None:
  assert ROBOTS[WRAPPER] == ROBOTS[DEFAULT]


def test_the_simulated_g1_weighs_what_its_controller_module_does() -> None:
  default, weighed = g1_constants.get_spec(), g1_constants.get_weighed_spec()
  base, scaled = default.compile(), weighed.compile()
  for module, model in ((DEFAULT, base), (WEIGHED, scaled)):
    assert model.body_mass.sum() == pytest.approx(mc_rtc.get_total_mass(module))

  ratio = mc_rtc.get_total_mass(WEIGHED) / mc_rtc.get_total_mass(DEFAULT)
  np.testing.assert_allclose(scaled.body_mass, ratio * base.body_mass)
  np.testing.assert_allclose(scaled.body_inertia, ratio * base.body_inertia)
  np.testing.assert_allclose(scaled.body_ipos, base.body_ipos)


def test_only_the_wrapper_declares_the_force_sensors_the_mjcf_carries() -> None:
  assert not force_sensors(DEFAULT)
  assert force_sensors(WRAPPER) == set(g1_constants.G1_FORCE_SENSOR_SITES)
  spec = g1_constants.get_spec()  # The sensors dangle once their spec is freed.
  sensors = {s.name for s in spec.sensors}
  for name in g1_constants.G1_FORCE_SENSOR_SITES:
    assert {f"{name}_fsensor", f"{name}_tsensor"} <= sensors
