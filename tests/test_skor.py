"""Score formula: rapikan, in-pool key, outside-pool key, and final S."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from src.genai.shared.evidence_score import (
    DIMENSI,
    kunci_kolam,
    kunci_luar,
    rapikan,
    s_final,
    susun_populasi,
)

FIXTURE = Path(__file__).parent / "fixtures" / "mini_populasi.json"


def test_rapikan_membuang_putusan_dan_menghitung_skor() -> None:
    sah = {"F01", "G01", "JDIH:uu:pasal-1"}
    dimensi = [{"nama": n, "status": "tersedia", "skor": 80, "bukti": ["F01", "G01"], "alasan": "uji"}
               for n in DIMENSI]
    cf = rapikan({"dimensi": dimensi, "temuan": [{"jenis": "siklus_faktur", "bukti": ["G01", "JDIH:uu:pasal-1"],
                                                  "uraian": "uji", "hubungan": "uji"}],
                  "putusan": "mengonfirmasi"}, sah)
    assert cf["mas_evidence_score"] == 80.0
    assert cf["mas_norm"] == 0.8
    assert "putusan" not in cf
    assert cf["red_flags"][0]["sitasi"] == ["JDIH:uu:pasal-1"]


def test_s_final_dan_kunci() -> None:
    assert s_final(0.5, 0.8, 0.5, 0.5) == 0.65
    assert s_final(0.4, None, 0.5, 0.5) == 0.4
    assert kunci_kolam(0.5, 1, 100) == 1.0 + 0.5 + 99 / 100 * 1e-9
    assert kunci_luar(0.2, 50, 100) < 1


def test_fixture_susun_kolam() -> None:
    data = json.loads(FIXTURE.read_text(encoding="utf-8"))
    skor = pd.Series(data["skor"])
    _, tabel = susun_populasi(skor, data["hasil"], 0.5, 0.5, dasar="kolam")
    assert tabel.loc["a", "b4_percentile"] == 1
    assert tabel.loc["b", "status_bukti"] == "tidak_tersedia"
    assert tabel.loc["c", "status_bukti"] == "di_luar_kolam"
    assert tabel.loc["c", "score"] < 1 < tabel.loc["b", "score"]
    assert int(tabel.loc["a", "final_rank"]) == 1
