"""The citation-step regulation message matches a fresh import of the same builder, on official case files."""

from __future__ import annotations

import json
import subprocess
import sys

import pytest

from src.genai.shared.agen import kueri_regulasi
from src.genai.shared.prompt import pesan_regulasi
from src.genai.shared.regulasi import PencariRegulasi
from tests import sumber as S

_KODE_SUMBER = r"""
import json, sys
from src.genai.shared.agen import kueri_regulasi
from src.genai.shared.prompt import pesan_regulasi
from src.genai.shared.regulasi import PencariRegulasi
paket = json.load(sys.stdin)
p = PencariRegulasi(None)
keluar = []
for temuan in paket:
    kut = p.cari_untuk([t["jenis"] for t in temuan], kueri_regulasi(temuan)) if temuan else []
    keluar.append(pesan_regulasi(temuan, kut))
json.dump(keluar, sys.stdout, ensure_ascii=False)
"""


def _temuan(baris: dict) -> list[dict]:
    hasil = baris.get("hasil_agen") or {}
    if "anomali" in hasil or "jaringan" in hasil:
        return [t for a in ("anomali", "jaringan") for t in (hasil.get(a) or {}).get("temuan") or []
                if isinstance(t, dict)]
    return [t for t in ((hasil.get("b5") or {}).get("temuan") or []) if isinstance(t, dict)]


def _pesan_publik(daftar: list[list[dict]]) -> list[str]:
    p = PencariRegulasi(None)
    keluar = []
    for temuan in daftar:
        kut = p.cari_untuk([t["jenis"] for t in temuan], kueri_regulasi(temuan)) if temuan else []
        keluar.append(pesan_regulasi(temuan, kut))
    return keluar


def test_pesan_20_kasus_per_sistem() -> None:
    root = S.akar()
    if root is None:
        pytest.skip("run_outputs/ is missing")
    for sistem in S.LLM:
        pred = S.prediksi_resmi(root, sistem, 20261209)
        assert pred
        sampel: list[list[dict]] = []
        for line in (pred.parent / "case_files.jsonl").read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            temuan = _temuan(json.loads(line))
            if temuan:
                sampel.append(temuan)
            if len(sampel) == 20:
                break
        assert len(sampel) == 20, sistem
        publik = _pesan_publik(sampel)
        proc = subprocess.run([sys.executable, "-c", _KODE_SUMBER], cwd=S.REPO, input=json.dumps(sampel),
                              capture_output=True, text=True, encoding="utf-8", check=True)
        lama = json.loads(proc.stdout)
        assert publik == lama, sistem
