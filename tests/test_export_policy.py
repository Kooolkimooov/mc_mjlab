"""Deploy export: disabled fall limits, ONNX metadata and the float32 model evaluation."""

from __future__ import annotations

import math
from pathlib import Path
from types import SimpleNamespace

import onnx
import pytest
import torch
from export_policy import (
  attach_metadata,
  evaluate_onnx,
  max_abs_error,
  operating_limits,
)


def export_tanh_mlp(path: Path) -> torch.nn.Module:
  torch.manual_seed(0)
  model = torch.nn.Sequential(
    torch.nn.Linear(6, 8), torch.nn.ELU(), torch.nn.Linear(8, 3), torch.nn.Tanh()
  )
  torch.onnx.export(
    model,
    (torch.zeros(1, 6),),
    str(path),
    input_names=["obs"],
    output_names=["actions"],
    dynamo=False,
  )
  return model


def test_disabled_termination_gives_no_limit() -> None:
  fell_over = SimpleNamespace(params={"limit_angle": 0.5})
  limits = operating_limits({"collapsed": None, "fell_over": fell_over})
  assert limits == {"maximum_base_tilt_deg": pytest.approx(math.degrees(0.5))}


def test_metadata_replaces_previous_entries(tmp_path: Path) -> None:
  path = tmp_path / "policy.onnx"
  export_tanh_mlp(path)
  attach_metadata(path, {"joint_names": "a,b,c", "action_scale": "0.1,0.2,0.3"})
  attach_metadata(path, {"action_scale": "0.023333333432674408"})
  entries = {p.key: p.value for p in onnx.load(str(path)).metadata_props}
  assert entries == {"action_scale": "0.023333333432674408"}


def test_model_file_evaluates_like_torch(tmp_path: Path) -> None:
  path = tmp_path / "policy.onnx"
  model = export_tanh_mlp(path)
  observations = torch.randn(5, 6)
  with torch.inference_mode():
    expected = model(observations).double().tolist()
  assert max_abs_error(evaluate_onnx(path, observations.tolist()), expected) < 1e-6
