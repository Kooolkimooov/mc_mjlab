"""Unitree G1 (29-DoF rev 1.0) constants and helpers."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import mujoco
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg

from mc_mjlab.robots import robot_module as mc_rtc
from mc_mjlab.robots.actuators import (
  get_armature_from_spec,
  get_pd_actuator_cfgs,
)
from mc_mjlab.robots.collisions import (
  get_collision_presets,
  group_and_disable_collision_geoms,
  is_collision_geom,
  name_remaining_collision_geoms,
)
from mc_mjlab.robots.mc_mujoco_assets import (
  MC_MUJOCO_SHARE_DIR,
  ensure_asset_symlink,
)
from mc_mjlab.robots.sensors import add_locomotion_sensors

# MJCF and assets.

# mc_g1's default G1, the 29-DoF rev 1.0. LocomanipController's LMC/G1 wraps it
# only to declare fake force sensors, without which it does not build. docs/robots.md#g1
G1_MC_RTC_MODULE_NAME = "G1"
# LMC/G1 with its links scaled to the lab robot's weight. docs/robots.md#g1_weighed_module_name
G1_WEIGHED_MODULE_NAME = "LMC/G1_37.4kg"
G1_MODEL = "g1_29dof_rev_1_0"
G1_MC_RTC_ASSETS_DIR = MC_MUJOCO_SHARE_DIR / "g1"
G1_XML: Path = Path(__file__).parent / "xmls" / f"{G1_MODEL}.xml"
G1_MESH_DIR: Path = Path(__file__).parent / "meshes"
G1_PD_GAINS_DIR: Path = Path(__file__).parent / "pdgains"
G1_PD_GAINS_PATH: Path = G1_PD_GAINS_DIR / "PDgains_sim.dat"


def ensure_assets() -> None:
  """Link the MJCF, meshes and PD gains in from the mc_mujoco share."""
  ensure_asset_symlink(G1_MESH_DIR, G1_MC_RTC_ASSETS_DIR / "meshes")
  ensure_asset_symlink(G1_XML, G1_MC_RTC_ASSETS_DIR / "xml" / f"{G1_MODEL}.xml")
  ensure_asset_symlink(G1_PD_GAINS_DIR, G1_MC_RTC_ASSETS_DIR / "pdgains" / G1_MODEL)


# Root body, for the subtree angular-momentum sensor.
G1_ROOT_BODY = "pelvis"

#: Each foot collides through four unnamed corner spheres on its ankle-roll link.
G1_FOOT_BODIES: dict[str, str] = {
  "left_ankle_roll_link": "left_foot_collision",
  "right_ankle_roll_link": "right_foot_collision",
}
G1_FOOT_SPHERES = 4

# Simulation-only, for the privileged ZMP terms, under LMC/G1's names and frames; the
# hands on the rubber-hand link the MJCF merges into the wrist-yaw body.
G1_FORCE_SENSOR_SITES: dict[str, tuple[str, str, tuple[float, float, float]]] = {
  "LeftFootForceSensor": ("left_ankle_roll_link", "lf_force", (0.035, 0.0, -0.03)),
  "RightFootForceSensor": ("right_ankle_roll_link", "rf_force", (0.035, 0.0, -0.03)),
  "LeftHandForceSensor": ("left_wrist_yaw_link", "lh_force", (0.0415, 0.003, 0.0)),
  "RightHandForceSensor": ("right_wrist_yaw_link", "rh_force", (0.0415, -0.003, 0.0)),
}


def get_spec() -> mujoco.MjSpec:
  """Load the G1 MJCF with named feet and the force sensors mc_rtc names."""
  ensure_assets()

  spec = mujoco.MjSpec.from_file(str(G1_XML))
  _name_foot_spheres(spec)
  name_remaining_collision_geoms(spec, "g1")
  _add_force_sensors(spec)
  add_locomotion_sensors(spec, root_body=G1_ROOT_BODY)
  group_and_disable_collision_geoms(spec)
  return spec


def get_weighed_spec() -> mujoco.MjSpec:
  """The G1 spec at the weighed module's total mass."""
  spec = get_spec()
  _scale_links(spec, mc_rtc.get_total_mass(G1_WEIGHED_MODULE_NAME))
  return spec


def _name_foot_spheres(spec: mujoco.MjSpec) -> None:
  """Name each foot's corner spheres ``<side>_foot_collision_<i>``."""
  for body_name, stem in G1_FOOT_BODIES.items():
    spheres = [
      g for g in spec.body(body_name).geoms if not g.name and is_collision_geom(g)
    ]
    if len(spheres) != G1_FOOT_SPHERES:
      raise ValueError(
        f"expected {G1_FOOT_SPHERES} collision spheres on {body_name}, found "
        f"{len(spheres)}; the foot geometry changed."
      )
    for i, geom in enumerate(spheres):
      geom.name = f"{stem}_{i}"


def _add_force_sensors(spec: mujoco.MjSpec) -> None:
  """Add a site and an mc_mujoco-named force/torque pair per module force sensor."""
  for sensor, (body_name, site_name, pos) in G1_FORCE_SENSOR_SITES.items():
    spec.body(body_name).add_site(name=site_name, pos=pos, size=[0.01, 0.0, 0.0])
    for suffix, kind in (
      ("fsensor", mujoco.mjtSensor.mjSENS_FORCE),
      ("tsensor", mujoco.mjtSensor.mjSENS_TORQUE),
    ):
      spec.add_sensor(
        name=f"{sensor}_{suffix}",
        type=kind,
        objtype=mujoco.mjtObj.mjOBJ_SITE,
        objname=site_name,
      )


def _scale_links(spec: mujoco.MjSpec, total_kg: float) -> None:
  """Scale every link's mass and inertia alike, which keeps every center of mass."""
  links = [body for body in spec.bodies if body.name != "world"]
  if not all(body.explicitinertial for body in links):
    raise ValueError(
      "a G1 link takes its inertia from its geoms; scaling would miss it"
    )

  scale = total_kg / sum(body.mass for body in links)
  for body in links:
    body.mass *= scale
    body.inertia = body.inertia * scale


# Joint tables.


def get_actuated_joints() -> tuple[str, ...]:
  """The joints the MJCF gives an actuator, which here is all of refJointOrder."""
  return mc_rtc.get_actuated_joints(G1_MC_RTC_MODULE_NAME)


def get_residual_joints() -> tuple[str, ...]:
  """The joints a residual may act on: refJointOrder minus the carve-outs."""
  return mc_rtc.get_residual_joints(
    G1_MC_RTC_MODULE_NAME,
    non_residual=mc_rtc.get_fixed_joints(G1_MC_RTC_MODULE_NAME),
  )


# Collision presets. See collision.get_collision_presets for the contact model.

G1_FOOT_COLLISION_EXPR = r"^(left|right)_foot_collision_\d$"

(
  G1_FEET_ONLY_COLLISION,
  G1_FULL_COLLISION,
  G1_FULL_COLLISION_WITHOUT_SELF,
) = get_collision_presets("g1", G1_FOOT_COLLISION_EXPR)

G1_COLLISION = G1_FULL_COLLISION


def get_weighed_robot_cfg() -> EntityCfg:
  """Return a fresh EntityCfg of the G1 at the lab robot's weight."""
  return get_robot_cfg(get_weighed_spec)


def get_robot_cfg(spec_fn: Callable[[], mujoco.MjSpec] = get_spec) -> EntityCfg:
  """Return a fresh G1 EntityCfg."""
  spec = spec_fn()

  joints = get_actuated_joints()

  simulated = {j.name for j in spec.joints}

  init_state = EntityCfg.InitialStateCfg(
    pos=mc_rtc.get_default_root_position(G1_MC_RTC_MODULE_NAME),
    joint_pos=mc_rtc.get_default_joint_positions(G1_MC_RTC_MODULE_NAME, simulated),
    joint_vel={".*": 0.0},
  )

  articulation = EntityArticulationInfoCfg(
    actuators=get_pd_actuator_cfgs(
      joints,
      get_armature_from_spec(spec, joints),
      effort_limit=mc_rtc.get_effort_limits(G1_MC_RTC_MODULE_NAME),
    ),
    soft_joint_pos_limit_factor=0.99,
  )

  return EntityCfg(
    init_state=init_state,
    collisions=(G1_COLLISION,),
    spec_fn=spec_fn,
    articulation=articulation,
  )
