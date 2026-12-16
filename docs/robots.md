# Robot configuration

The four robots (HRP5P, JVRC1, RHPS1, G1) are parallel by construction: each
`robots/<ROBOT>/<robot>_constants.py` is thin and delegates to the shared helpers
in `robots/*.py`, differing only in robot-specific names — root body, foot bodies,
deactivated joints.

`etc/mc_rtc.yaml`'s `MainRobot` is the single source of truth for which robot
runs. Both the demo and the RL task resolve it through `robots/registry`, so the
two sides cannot drift, and the host raises if the entity's joints do not exist
on the controller's robot.

## Assets

Robot assets (MJCF, meshes, PD gains) are **not tracked** in this repo. Each robot
package symlinks them in on first use from
`$HOME/workspace/install/share/mc_mujoco/<ROBOT>` (`mc_mujoco_assets`).

## robot_module

The controller's `RobotModule` owns the ground truth for refJointOrder, the
half-sitting stance, the default floating-base attitude, and (via `bounds`) the
nominal torque limits. Reading them from the module keeps the mjlab side from
carrying hand-copied transcriptions that drift from the robot the controller
actually drives.

Everything is lazy and cached on purpose: importing this module — and through it
the registry and the per-robot constants — must not require a sourced mc_rtc
workspace, and must not pay the module's construction cost until something needs
controller-derived data.

**Binding quirk:** `stance()` keys come back as `bytes` while `bounds()` keys come
back as `str`; `_decode_joint_key` normalises both.

`_Tree` is built from `joints()`/`bodies()` rather than `jointIndexByName`,
because that binding throws a C++ `std::out_of_range` on a missing name which
terminates the process uncatchably — the same trap `ControllerHost.joint_index`
avoids.

Limbs are derived from mc_rtc's standard sensor names rather than a per-robot
table of body names. The stabilizer is written against those names, so a humanoid
module that runs a walking controller has them by construction.
`get_limb_bodies` raises if one is missing rather than guessing.

## collisions

The mc_mujoco robot XMLs mark collision geoms through MJCF default classes
(`class="collision"`) but leave them **unnamed**, and everything in mjlab that
selects geoms does so by regex on their names. Hence the lifecycle:

1. `name_remaining_collision_geoms` / `is_collision_geom` — give the unnamed geoms
   stable names, so presets and randomization can address them.
2. `group_and_disable_collision_geoms` — stamp the geom-group convention
   (visual 2 / collision 3 / sites 4) and turn every collision off, so a consumer
   re-enables a chosen set rather than inheriting the XML's.
3. Re-enable, one of two ways:
   - `get_collision_presets` — `CollisionCfg` sets for a robot whose geoms are
     named (mjlab applies them by regex), or
   - `enable_all_collision_geoms` — the blanket fallback for a robot whose geoms
     are still unnamed, keyed on the group-3 mark from step 2.

Keeping the whole story in one file keeps the group-3 convention defined and
consumed in the same place: `group_and_disable_collision_geoms` sets it,
`enable_all_collision_geoms` reads it, and they must not drift.

**The flag matters.** `RobotSpec.names_collision_geoms` records that a robot named
its geoms, and `prepare_cfg_for_mc_rtc` keeps the presets only then. A robot that
has *not* named its geoms must fall back to enabling group 3 wholesale, because a
preset matching nothing drops the robot through the floor. The flag cannot be
inferred from a non-empty `EntityCfg.collisions` for exactly that reason.
`prepare_cfg_for_mc_rtc` also always deletes the XMLs' own motors, since mjlab
adds its own.

Primitive geoms carry no mesh to name them after, so the parent body is the only
stable handle. They are not an edge case worth skipping: on RHPS1 the only two are
the sole boxes, i.e. exactly the geoms presets most need to address.

Each robot names its soles semantically so presets can address the feet apart
from the body — one primitive box on the last leg link (HRP5P), one collision mesh
on the ankle-pitch link (JVRC1), one box per foot (RHPS1, whose ankle collision
mesh is commented out in the XML).

## actuators

Every robot drives its motorized joints with the same natural-frequency PD model,
with per-joint gains derived from the reflected rotor inertia the MJCF already
carries. Those defaults are then overwritten by `PDgains_sim.dat` at action-term
init — see [coupling.md](coupling.md#invariants-and-traps).

Actuators are hard-clamped at the mc_rtc RobotModule effort limits. The previously
measured settled zero-residual baseline reaches only `0.133/0.203/0.229/0.40` of
those limits at median/p90/p99/max. That measurement does not cover every
controller: JVRC1's 10 kg cart gait saturates its 100 Nm knee limits in
42.46% / 40.72% of 5,000 samples over Hold +4 to +14 s. Its mc_mujoco reference
uses unclamped PD and reaches 117.45 Nm. Removing only the knee caps restores
nominal stability in a diagnostic; see
[JVRC1 knee effort limits](locomanip.md#jvrc1-knee-effort-limits).

The torque action also clamps explicitly, making the safety boundary independent
of the actuator implementation. HRP5P finger bounds are empty in the module;
those upper-body joints retain the unclamped actuator fallback and are excluded
from the robot's residual-capable joint set.

## sensors

The mc_mujoco XMLs ship the force/IMU sensors the stabilizer needs, but not the
sole velocimeters and root angular-momentum sensor the RL rewards read. Those are
added here, uniformly, keyed on frames every robot already has: the
`lf_force`/`rf_force` sole sites the foot force sensors sit on, and the
floating-base body.

The root angular-momentum sensor is a subtree sensor, which is what makes
`mj_subtreeVel` run — and therefore what makes `subtree_linvel` available to the
`com_velocity_error` metric (and, until 2026-08-19, to the `com_velocity_tracking`
reward it replaced).

## Actuated joint sets

**HRP5P** — every joint in the mc_rtc refJointOrder (all 53, fingers included) is
actuated, matching the 53 motors its MJCF declares. Gains come from
`PDgains_sim.dat` at action-term init, so the fingers get their real gains without
a special case.

**RHPS1** — all 30 rotary joints; no fingers, and the 8 passive slide linkages are
zero-DoF in the module and excluded. Matches the 30 motors the MJCF declares.

**JVRC1** — the hands are an underactuated grasp: five finger joints per side
follow `<side>_UTHUMB` through active `mjEQ_JOINT` equalities with fixed gear
ratios (+/-1, +/-3). That leaves two coherent configurations, and the spec and the
actuator set must pick the same one:

- `True` (default) — keep the couplings and leave the five slaves per hand
  unactuated. One commanded grasp DoF per hand, the fingers following it; this is
  the joint set mc_mujoco motorizes.
- `False` — delete the couplings and actuate all 44, giving mc_rtc the per-finger
  control its refJointOrder and its 44 gain rows imply. Pick this for a task that
  actually manipulates something.

**Actuating a slave while its equality is live** puts the PD and the constraint
solver on one DoF, pulling against each other. The whole finger stance is zero and
zero satisfies every ratio, so the conflict stays invisible until something
commands a finger away from zero — which is why it can hide.

To leave a joint fully passive on any robot, pass it to `get_actuated_joints`'s
`non_actuated`; nothing needs it today.

`coupled_fingers` is threaded through six functions in `jvrc1_constants.py` and
is never passed `False` in this repo. That is **intentional and retained**: the
two configurations are not interchangeable — the spec and the actuator set must
pick the same one, and picking differently is the invisible failure described
above — so the parameter is the only safe way to switch, and deleting it would
leave `True` hardcoded in six places. A 2026-09-16 scope review proposed
removing it; it was kept for this reason.

## g1

**Current:** `robots/G1` is mc_g1's default G1, MainRobot `G1`: the 29-DoF
rev 1.0 (module name `g1_29dof_rev_1_0`), which declares no force sensors.
`LMC/G1` is LocomanipController's wrapper of it (`description/src/g1_fake_ft.cpp`,
branch `mc_mjlab-g1-setup`) and registers the same `RobotSpec`. The wrapper only
declares four fake force sensors (feet on the ankle-roll links, hands on the
rubber-hand links), without which the controller's impedance tasks do not build;
the real G1 has none, and mc_mujoco reports them as zero. It shares refJointOrder,
stance, limits and URDF with `G1` (`tests/test_g1_modules.py`).
LocomanipController takes a wrapper, which is `LMC/G1_37.4kg` for the locomanip
tasks (#g1_weighed_module_name); anything else takes `G1`. Assets link from
mc_mujoco's `g1/` share (`g1/xml/g1_29dof_rev_1_0.xml`,
`g1/pdgains/g1_29dof_rev_1_0/`), which keys them by model, not by `<ROBOT>`.

Zero residual under mc_rtc's `Posture` controller, `MainRobot: G1`, position
control, 2 envs, 10 s, 2026-12-03: pelvis z 0.760 m at reset, 0.752 m from 1 s
to 10 s, 0.1 mm horizontal drift, no termination.

Three differences from the other robots' MJCFs:

- No force sensors. `G1_FORCE_SENSOR_SITES` adds MuJoCo `_fsensor`/`_tsensor`
  pairs under the wrapper's names and frames, under either module. They are
  simulation-only instruments for the privileged terms that look those names up
  (`mdp.sensors.GROUND_CONTACT_SENSORS`): the locomanip ZMP rewards and metrics and
  the critic's `measured_zmp_offset`. The actor reads none of them. Nothing feeds
  them to the controller either: the bridge forwards only a module's declared
  sensors (none under `G1`), the G1 locomanip tasks run
  `controller_force_feedback=False`, which zero-fills the wrapper's slots as
  mc_mujoco does, and `real_force_sensors=False` keeps the hand-force feedback task
  off G1. The hand sites sit on `<side>_wrist_yaw_link` at the rubber-hand offset
  (0.0415, +-0.003, 0), since the MJCF merges the fixed rubber-hand link into that
  body.
- Each foot collides through four r = 5 mm corner spheres, not one sole geom,
  named `<side>_foot_collision_<i>`.
- All 29 joints are in refJointOrder and actuated; the module has no fixed joints,
  so every one takes the residual.

**Re-measure if:** the wrapper moves its sensor frames, or mc_mujoco's G1 model
changes its foot geometry (`G1_FOOT_SPHERES` raises).

**History:**
- 2026-12-03 -- added for the G1 locomanip port.

## G1_WEIGHED_MODULE_NAME

**Current:** `LMC/G1_37.4kg`, MainRobot of `etc/mc_rtc_g1_locomanip.yaml` and so of
every G1 locomanip task. It is `LMC/G1` with each link's mass and inertia scaled by
1.1217, from the URDF's 33.34 kg to the 37.4 kg the lab's G1 weighs on a scale
(`description/src/g1_fake_ft.cpp` in LocomanipController). The simulated robot is
scaled the same way: `get_weighed_spec` reads the total off the module
(`robot_module.get_total_mass`), so the simulation and the controller cannot
disagree. Every link's center of mass, the joint limits, the stance and the PD
gains stay `G1`'s. The module keeps the name `g1_29dof_rev_1_0`, so the controller
still reads `etc/robots/g1_29dof_rev_1_0.yaml`. `G1` and `LMC/G1` still build the
33.34 kg robot.

**Re-measure if:** the robot is weighed again, or its payload changes.

**History:**
- 2026-12-16 -- the G1 locomanip tasks moved from `LMC/G1` to this module, which
  put `Lmc-G1-37.4Kg` in their ids. Every G1 checkpoint before it trained on
  33.34 kg in both the simulation and the controller.

