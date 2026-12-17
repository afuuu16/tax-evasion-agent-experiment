"""A mock run of --batas 3. Needs data/seed_<s>/sistem and B4 predictions. Skip when either is missing."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SISTEM = [
    "src.ml.b2",
    "src.ml.b2_smote",
    "src.ml.b3",
    "src.ml.b4",
    "src.genai.b5",
    "src.genai.mas_langgraph",
    "src.genai.mas_autogen",
    "src.genai.mas_openai",
]


def test_mock_batas_3() -> None:
    data = ROOT / "data" / "seed_20261209" / "sistem"
    b4 = ROOT / "results" / "b4" / "seed_20261209" / "predictions.csv"
    if not data.is_dir() or not b4.is_file():
        pytest.skip("this repo has no seed data or B4 predictions yet")
    env = os.environ.copy()
    env["LLM_PROVIDER"] = "mock"
    for mod in SISTEM:
        cmd = [sys.executable, "-m", mod, "--provider", "mock", "--batas", "3", "--seed", "20261209",
               "--graf", "networkx"]
        if mod.startswith("src.ml"):
            cmd = [sys.executable, "-m", mod, "--seed", "20261209"]
        proc = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True)
        assert proc.returncode == 0, proc.stderr[-500:]
