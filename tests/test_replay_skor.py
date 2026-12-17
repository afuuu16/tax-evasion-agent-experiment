"""The scoring step against predictions.csv in run_outputs/. Skip when that folder is missing."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.genai.shared.evidence_score import susun_populasi
from tests import sumber as S


def _hasil(path: Path) -> list[dict]:
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        out.append({"case_id": str(r["case_id"]), "valid": bool(r.get("valid")),
                    "case_file": r.get("case_file")})
    return out


def _banding(sistem: str, seed: int, root: Path) -> tuple[int, int]:
    cf = S.case_skor(root, sistem, seed)
    pred = S.prediksi_resmi(root, sistem, seed)
    b4 = S.b4_prediksi(root, seed)
    assert cf and pred and b4, f"berkas resmi hilang {sistem} {seed}"
    skor = pd.read_csv(b4, dtype={"case_id": str}).set_index("case_id").score
    _, tabel = susun_populasi(skor, _hasil(cf), 0.5, 0.5, dasar="kolam")
    resmi = pd.read_csv(pred, dtype={"case_id": str})
    baru = tabel.reset_index(drop=True)
    gab = resmi.merge(baru, on="case_id", suffixes=("_resmi", "_baru"))
    assert len(gab) == len(resmi) == len(baru)
    skor_sama = np.allclose(gab.score_resmi.to_numpy(float), gab.score_baru.to_numpy(float),
                            rtol=0, atol=1e-9)
    rank_sama = (gab.final_rank_resmi.astype(int) == gab.final_rank_baru.astype(int)).all()
    assert skor_sama and rank_sama, f"{sistem} seed {seed}: skor atau rank beda"
    metrik = json.loads(S.metrik_resmi(pred).read_text(encoding="utf-8"))
    return len(gab), int(metrik["TP@100"])


def test_replay_skor_semua_seed(tmp_path: Path) -> None:
    root = S.akar()
    if root is None:
        pytest.skip("run_outputs/ is missing")
    from src.evaluate import nilai_run

    total = 0
    for sistem in S.LLM:
        for seed in S.SEEDS:
            n, tp = _banding(sistem, seed, root)
            total += n
            pred = S.prediksi_resmi(root, sistem, seed)
            assert pred
            resmi = json.loads(S.metrik_resmi(pred).read_text(encoding="utf-8"))
            out = tmp_path / f"{sistem}_{seed}"
            out.mkdir()
            pd.read_csv(pred, dtype={"case_id": str})[["case_id", "score"]].to_csv(
                out / "predictions.csv", index=False)
            (out / "config.json").write_text(json.dumps({"sistem": sistem, "seed": seed,
                                                        "biaya_llm_usd": resmi.get("biaya_llm_usd") or 0,
                                                        "kasus_diproses_llm": resmi.get("kasus_diproses") or 1,
                                                        "waktu_detik": 0}), encoding="utf-8")
            if (pred.parent / "case_files.jsonl").is_file():
                (out / "case_files.jsonl").write_bytes((pred.parent / "case_files.jsonl").read_bytes())
            baru = nilai_run(out)
            assert baru["AP"] == resmi["AP"], (sistem, seed, baru["AP"], resmi["AP"])
            assert baru["TP@100"] == resmi["TP@100"], (sistem, seed, baru["TP@100"], resmi["TP@100"])
            assert tp == resmi["TP@100"]
            print(f"identical {sistem} seed {seed}: {n} cases AP {resmi['AP']} TP@100 {resmi['TP@100']}")
    print(f"identical cases in total {total}")
    assert total > 0
