"""The supervisor's own repo-root resolver must equal ``config``'s (it is a copy, to skip importing config)."""

from __future__ import annotations

import os
import subprocess
import sys

import pytest

from model_prediction import config, run_supervisor


def test_default_root_matches_config(monkeypatch) -> None:
    monkeypatch.delenv("MODEL_PREDICTION_ROOT", raising=False)
    assert run_supervisor._project_root() == config._project_root()
    assert run_supervisor.PROJECT_ROOT == config.PROJECT_ROOT


def test_env_override_matches_config(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("MODEL_PREDICTION_ROOT", str(tmp_path))
    assert run_supervisor._project_root() == config._project_root() == tmp_path.resolve()


@pytest.mark.parametrize("env_root", [None, "tmp"])
def test_import_does_not_load_config(env_root, tmp_path) -> None:
    """The point of the copy: importing the supervisor must not drag config (yaml, units, pricing) in."""
    env = {
        k: v
        for k, v in os.environ.items()
        if k not in ("MODEL_PREDICTION_ROOT", "MODEL_PREDICTION_RUNTIME_ROOT")
    }
    env["MODEL_PREDICTION_RUNTIME_ROOT"] = str(tmp_path / "rt")
    if env_root:
        env["MODEL_PREDICTION_ROOT"] = str(tmp_path)
    code = (
        "import sys, model_prediction.run_supervisor;"
        "sys.exit(0 if 'model_prediction.config' not in sys.modules else 3)"
    )
    done = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=False)
    assert done.returncode == 0, done.stderr
