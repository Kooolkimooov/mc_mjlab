"""Deploy header: terms, residual and provenance as C++ constexpr data."""

from __future__ import annotations

import copy
from typing import Any

import pytest
from deploy_header import cpp_header, training_timestep

MANIFEST: dict[str, Any] = {
  "format_version": 3,
  "provenance": {
    "task": "Task",
    "iteration": 7,
    "checkpoint_sha256": "c0ffee",
    "base_controller_provenance": {
      "controller_name": "LocomanipController",
      "robot_module": "g1_29dof_rev_1_0",
      "files": [
        {
          "role": "project_mc_rtc",
          "source": "/etc/mc_rtc.yaml",
          "present": True,
          "sha256": "aa",
          "content": "MainRobot: LMC/G1\nTimestep: 0.002\n",
        },
        {"role": "user_controller_config_0", "source": "/u.yaml", "present": False},
      ],
      "artifacts": [{"source": "/lib/c.so", "sha256": "bb"}],
    },
  },
  "timing": {"policy_dt": 0.02},
  "robot": {"mc_rtc_module": "LMC/G1", "root_body": "pelvis"},
  "operating_limits": {"maximum_base_tilt_deg": 45.0},
  "observation": {
    "terms": [
      {
        "name": "base_lin_vel",
        "source": "real_root_lin_vel_b",
        "history": 1,
        "frame_dim": 3,
      },
      {
        "name": "joint_pos",
        "source": "encoder_pos_rel",
        "history": 1,
        "frame_dim": 2,
        "joints": ["a", "b"],
        "default": [0.1, -0.25],
      },
      {
        "name": "left_foot_lin_vel",
        "source": "real_site_lin_vel",
        "history": 5,
        "frame_dim": 3,
        "body": "left_ankle_roll_link",
        "position": [0.035, 0.0, -0.03],
        "quaternion_wxyz": [1.0, 0.0, 0.0, 0.0],
      },
    ]
  },
  "residual": {
    "mode": "joint_position",
    "joints": ["a", "b"],
    "scale": [0.05, 0.09],
    "offset": [0.0, 0.0],
    "clip_lower": [-0.05, -0.09],
    "clip_upper": [0.05, 0.09],
    "position_lower": [-1.0, -2.0],
    "position_upper": [1.0, 2.0],
  },
  "model": {"file": "policy.onnx", "sha256": "dd"},
}


def test_header_declares_terms_residual_and_provenance() -> None:
  header = cpp_header(MANIFEST, "ee")
  assert '#include "export_types.h"' in header
  assert 'inline constexpr char deploy_json_sha256[] = "ee";' in header
  assert (
    "inline constexpr std::optional<double> minimum_root_height = std::nullopt;"
    in header
  )
  assert 'inline constexpr const char *joint_pos_joints[] = {"a", "b"};' in header
  assert "inline constexpr double joint_pos_values[] = {0.1, -0.25};" in header
  assert (
    '  {"joint_pos", Source::encoder_pos_rel, 1, 2, joint_pos_joints, joint_pos_values, '
    "{}, nullptr, {}}," in header
  )
  assert (
    '  {"left_foot_lin_vel", Source::real_site_lin_vel, 5, 3, {}, {}, {}, '
    '"left_ankle_roll_link", {{0.035, 0.0, -0.03}, {1.0, 0.0, 0.0, 0.0}}},' in header
  )
  assert "inline constexpr double residual_scale[] = {0.05, 0.09};" in header
  assert '  {"/u.yaml" ' not in header
  assert '  {"user_controller_config_0", "/u.yaml", false, ""},' in header
  assert (
    'inline constexpr Provenance provenance = {"LocomanipController", '
    '"g1_29dof_rev_1_0", 0.002, provenance_files, provenance_artifacts};' in header
  )


def test_timestep_comes_from_project_mc_rtc() -> None:
  files = MANIFEST["provenance"]["base_controller_provenance"]["files"]
  assert training_timestep(files) == 0.002
  assert training_timestep(files[1:]) is None


@pytest.mark.parametrize(
  ("path", "value"),
  [
    (("timing", "policy_dt"), float("nan")),
    (("observation", "terms", 0, "source"), "real root"),
    (("residual", "mode"), "joint_velocity"),
  ],
)
def test_rejects_what_cpp_cannot_hold(path: tuple, value: object) -> None:
  manifest = copy.deepcopy(MANIFEST)
  target: Any = manifest
  for key in path[:-1]:
    target = target[key]
  target[path[-1]] = value
  with pytest.raises(ValueError):
    cpp_header(manifest, "ee")
