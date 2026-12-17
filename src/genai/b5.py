"""B5: one LLM and two calls, on the same triage pool as the multi-agent systems.

Usage: uv run python -m src.genai.b5 [--seed S ...] [--provider azure|qwen|mock] [--batas N]
"""

from __future__ import annotations

from typing import Any

from src.genai.shared import agen
from src.genai.shared.runner import argumen, jalankan


def kasus(L: agen.Layanan, npwp: str) -> dict[str, Any]:
    return agen.b5_evidence(L, npwp)


if __name__ == "__main__":
    a = argumen()
    if getattr(a, "ablation", None):
        raise SystemExit("ablation is not used on B5")
    jalankan("b5", kasus, a, framework={"nama": "B5", "panggilan": 2})
