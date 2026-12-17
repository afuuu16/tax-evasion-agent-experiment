"""A6 on seed 20261209 must match B4: AP 0.59562 and TP@100 94."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from src.common import kapasitas
from src.evaluate import nilai_run
from src.genai.ablation import hasil_tanpa_skor
from src.genai.shared.evidence_score import susun_populasi
from tests import sumber as S


def test_a6_sama_b4(tmp_path: Path) -> None:
    root = S.akar()
    if root is None:
        pytest.skip("run_outputs/ is missing")
    seed = 20261209
    b4 = S.b4_prediksi(root, seed)
    assert b4
    skor = pd.read_csv(b4, dtype={"case_id": str}).set_index("case_id").score
    top = list(skor.sort_values(ascending=False, kind="mergesort").index[: kapasitas(len(skor))])
    _, tabel = susun_populasi(skor, hasil_tanpa_skor(top), 0.5, 0.5, dasar="kolam")
    pred = tabel.reset_index(drop=True)[["case_id", "score"]]
    pred.to_csv(tmp_path / "predictions.csv", index=False)
    (tmp_path / "config.json").write_text(json.dumps({"sistem": "ablation_A6", "seed": seed}), encoding="utf-8")
    m = nilai_run(tmp_path)
    assert m["AP"] == 0.59562
    assert m["TP@100"] == 94
