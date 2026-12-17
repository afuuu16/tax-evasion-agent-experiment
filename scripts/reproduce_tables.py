"""Rebuild tables from saved predictions. No LLM calls.

    uv run python scripts/reproduce_tables.py
    uv run python scripts/reproduce_tables.py --outputs run_outputs
"""

from __future__ import annotations

import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.outputs_dir import outputs_dir  # noqa: E402
from src.evaluate import kumpulkan  # noqa: E402


def main_script() -> None:
    folder = outputs_dir()
    print(f"runs: {folder}")
    kumpulkan(folder, tulis=False)
    for nama in ("lift_drift_fairness.py", "retrieval.py", "bootstrap_ci.py"):
        jalur = ROOT / "scripts" / "analisis" / nama
        print(f"\n== {nama}")
        runpy.run_path(str(jalur), run_name="__main__")


if __name__ == "__main__":
    main_script()
