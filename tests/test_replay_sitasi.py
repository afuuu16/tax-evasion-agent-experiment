"""The citation-step regulation answer is fed through a fake client. Red-flag citations must match."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from src.genai.shared.agen import Layanan, langkah_sitasi
from src.genai.shared.llm import ModelCfg
from src.genai.shared.regulasi import PencariRegulasi
from tests import sumber as S


class _Klien:
    def __init__(self, jawaban: dict[str, Any]) -> None:
        self._jawaban = jawaban
        self.chat = self

    class completions:  # diisi per instance di bawah
        pass

    def __init_subclass__(cls) -> None:
        return None


def _klien(jawaban: dict[str, Any]) -> Any:
    class Completions:
        @staticmethod
        def create(**_kw: Any) -> Any:
            teks = json.dumps(jawaban, ensure_ascii=False)

            class Msg:
                content = teks

            class Choice:
                message = Msg()

            class Resp:
                choices = [Choice()]

            return Resp()

    class Chat:
        completions = Completions()

    class Klien:
        chat = Chat()

    return Klien()


def _muat(path: Path) -> dict[str, dict]:
    out = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            out[str(r["case_id"])] = r
    return out


def _sitasi(cf: dict) -> list:
    return [list(f.get("sitasi") or []) for f in (cf or {}).get("red_flags") or []]


def test_replay_sitasi() -> None:
    root = S.akar()
    if root is None:
        pytest.skip("run_outputs/ is missing")
    cfg = ModelCfg("mock", "mock", "", 0.0, 1500)
    pencari = PencariRegulasi(None)
    n = 0
    for sistem in S.MAS:
        for seed in S.SEEDS:
            cf_skor = S.case_skor(root, sistem, seed)
            pred = S.prediksi_resmi(root, sistem, seed)
            assert cf_skor and pred
            resmi = _muat(pred.parent / "case_files.jsonl")
            awal = _muat(cf_skor)
            for cid, asal in awal.items():
                if not asal.get("valid"):
                    continue
                cita = resmi.get(cid)
                if not cita:
                    continue
                pilihan = ((cita.get("hasil_agen") or {}).get("regulasi") or {}).get("kutipan") or []
                st = {"npwp": cid, "hasil": asal.get("hasil_agen") or {},
                      "fakta_ids": list(asal.get("fakta_ids") or []),
                      "case_file": asal.get("case_file")}
                L = Layanan(cfg, _klien({"kutipan": pilihan}), None, pencari)  # type: ignore[arg-type]
                keluar = langkah_sitasi(L, st)
                assert _sitasi(keluar["case_file"]) == _sitasi(cita["case_file"]), f"{sistem} {seed} {cid}"
                assert keluar["case_file"].get("mas_evidence_score") == (asal.get("case_file") or {}).get(
                    "mas_evidence_score")
                n += 1
    print(f"identical citations {n}")
    assert n > 0
