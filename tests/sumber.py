"""Official run locations under run_outputs/<system>/seed_<s>/.

The default folder is run_outputs/ in this repository. Set RUN_OUTPUTS to use another directory.
"""

from __future__ import annotations

import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SEEDS = [20261209, 11, 22, 33, 44]
MAS = ("mas_langgraph", "mas_autogen", "mas_openai")
LLM = ("b5",) + MAS


def akar() -> Path | None:
    raw = os.environ.get("RUN_OUTPUTS")
    p = Path(raw) if raw else REPO / "run_outputs"
    return p if p.is_dir() else None


def _berkas(root: Path, sistem: str, seed: int, nama: str) -> Path | None:
    p = root / sistem / f"seed_{seed}" / nama
    return p if p.is_file() else None


def case_skor(root: Path, sistem: str, seed: int) -> Path | None:
    """Case file that holds the explainer score, before citations are attached.

    Multi-agent systems store that stage in case_files_before_citation.jsonl.
    B5 is a single run, so the score is in case_files.jsonl.
    """
    if sistem == "b5":
        return _berkas(root, sistem, seed, "case_files.jsonl")
    if sistem in MAS:
        return _berkas(root, sistem, seed, "case_files_before_citation.jsonl")
    raise KeyError(sistem)


def prediksi_resmi(root: Path, sistem: str, seed: int) -> Path | None:
    return _berkas(root, sistem, seed, "predictions.csv")


def metrik_resmi(pred: Path) -> Path:
    return pred.parent / "metrics.json"


def b4_prediksi(root: Path, seed: int) -> Path | None:
    return prediksi_resmi(root, "b4", seed)


def evaluator(seed: int) -> Path:
    return REPO / "data" / f"seed_{seed}" / "evaluator"
