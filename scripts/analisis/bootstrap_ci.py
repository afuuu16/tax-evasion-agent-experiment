"""Paired bootstrap for AP, TP@100, and citation accuracy. No LLM.

B = 2000. Parent seed 20261217. Each dataset seed uses SeedSequence([20261217, seed]).
One population-weight draw is shared by every system. Citation uses a second draw inside the B4 pool.
The combined statistic is the mean across seeds. The main table uses the four confirmatory seeds.
Holm is applied separately inside each metric and each comparison group.

    uv run python scripts/analisis/bootstrap_ci.py
    uv run python scripts/analisis/bootstrap_ci.py --outputs run_outputs
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.outputs_dir import outputs_dir  # noqa: E402
from src.common import kapasitas  # noqa: E402
from src.evaluate import _evaluator  # noqa: E402

B = 2000
INDUK = 20261217
SEEDS = [20261209, 11, 22, 33, 44]
KONFIRMASI = [11, 22, 33, 44]
SIS = {
    "B2": "b2", "B2-SMOTE": "b2_smote", "B3": "b3", "B4": "b4", "B5": "b5",
    "MAS LangGraph": "mas_langgraph", "MAS AutoGen": "mas_autogen", "MAS OpenAI": "mas_openai",
}
LLM = ["B5", "MAS LangGraph", "MAS AutoGen", "MAS OpenAI"]
OUT = ROOT / "results" / "analisis"


def folder(sistem: str, seed: int) -> Path:
    p = outputs_dir() / SIS[sistem] / f"seed_{seed}"
    if not (p / "predictions.csv").is_file():
        raise SystemExit(f"missing {p}")
    return p


def holm(p: np.ndarray) -> np.ndarray:
    urut = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    jalan = 0.0
    for i, idx in enumerate(urut):
        jalan = max(jalan, min(1.0, (m - i) * float(p[idx])))
        adj[idx] = jalan
    return adj


def tp_terbobot(y: np.ndarray, urut: np.ndarray, bobot: np.ndarray, k: int = 100) -> float:
    sisa = float(k)
    tp = 0.0
    for i in urut:
        if sisa <= 0:
            break
        ambil = min(float(bobot[i]), sisa)
        tp += ambil * y[i]
        sisa -= ambil
    return tp


def muat(sistem: str, seed: int) -> dict:
    f = folder(sistem, seed)
    gt = _evaluator(seed)
    pred = pd.read_csv(f / "predictions.csv", dtype={"case_id": str})
    d = gt.merge(pred, on="case_id", how="left")
    d["score"] = d.score.fillna(-np.inf)
    rng = np.random.default_rng(0)
    d = d.assign(_u=rng.random(len(d))).sort_values(["score", "_u"], ascending=[False, True])
    y = d.true_evasion.to_numpy(int)
    s = np.where(np.isfinite(d.score.to_numpy(float)), d.score.to_numpy(float), -1e300)
    urut = np.arange(len(d))
    resmi = json.loads((f / "metrics.json").read_text(encoding="utf-8")) if (f / "metrics.json").is_file() else {}
    ap = float(average_precision_score(y, s))
    if resmi:
        assert round(ap, 5) == resmi["AP"], (sistem, seed, round(ap, 5), resmi["AP"])
        assert tp_terbobot(y, urut, np.ones(len(y))) == resmi["TP@100"]
    pool = set()
    b4 = folder("B4", seed) / "predictions.csv"
    skor = pd.read_csv(b4, dtype={"case_id": str}).set_index("case_id").score
    top = list(skor.sort_values(ascending=False, kind="mergesort").index[: kapasitas(len(skor))])
    pool = set(top)
    di_kolam = d.case_id.isin(pool).to_numpy()
    tepat = np.zeros(len(d))
    total = np.zeros(len(d))
    if (f / "case_files.jsonl").is_file():
        peta: dict[str, set[str]] = {}
        for baris in pd.read_csv("regulasi/peta_redflag.csv", dtype=str).itertuples():
            peta.setdefault(str(baris.jenis_redflag), set()).add(str(baris.id_pasal))
        berkas = {}
        for line in (f / "case_files.jsonl").read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                berkas[str(r["case_id"])] = r
        for i, cid in enumerate(d.case_id):
            h = berkas.get(str(cid))
            if not h or not h.get("valid"):
                continue
            ids = set(h.get("kutipan_ids") or [])
            for rf in (h.get("case_file") or {}).get("red_flags") or []:
                for sitas in rf.get("sitasi") or []:
                    total[i] += 1
                    if sitas in ids and sitas in peta.get(rf.get("jenis"), set()):
                        tepat[i] += 1
    return {"y": y, "s": s, "urut": urut, "di_kolam": di_kolam, "tepat": tepat, "total": total,
            "biaya": float(json.loads((f / "config.json").read_text(encoding="utf-8")).get("biaya_llm_usd") or 0)
            if (f / "config.json").is_file() else 0.0}


def persentil(x: np.ndarray) -> tuple[float, float]:
    x = x[np.isfinite(x)]
    return float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))


def nilai_p(delta: np.ndarray) -> float:
    d = delta[np.isfinite(delta)]
    return float(min(1.0, 2 * min(np.mean(d <= 0), np.mean(d >= 0))))


def main() -> None:
    data = {seed: {nama: muat(nama, seed) for nama in SIS} for seed in SEEDS}
    rngs = {seed: np.random.default_rng(np.random.SeedSequence([INDUK, seed])) for seed in SEEDS}
    nama = list(SIS)
    simpan_ap = {n: np.zeros((B, len(SEEDS))) for n in nama}
    simpan_tp = {n: np.zeros((B, len(SEEDS))) for n in nama}
    simpan_cit = {n: np.full((B, len(SEEDS)), np.nan) for n in LLM}
    for b in range(B):
        for j, seed in enumerate(SEEDS):
            n = len(data[seed]["B4"]["y"])
            bobot = rngs[seed].multinomial(n, np.full(n, 1 / n)).astype(float)
            indeks = np.flatnonzero(data[seed]["B4"]["di_kolam"])
            if len(indeks):
                bobot_kolam = np.zeros(n)
                bobot_kolam[indeks] = rngs[seed].multinomial(len(indeks), np.full(len(indeks), 1 / len(indeks)))
            else:
                bobot_kolam = np.zeros(n)
            for sistem in nama:
                d = data[seed][sistem]
                simpan_ap[sistem][b, j] = average_precision_score(d["y"], d["s"], sample_weight=bobot)
                simpan_tp[sistem][b, j] = tp_terbobot(d["y"], d["urut"], bobot)
            for sistem in LLM:
                d = data[seed][sistem]
                penyebut = float((bobot_kolam * d["total"]).sum())
                simpan_cit[sistem][b, j] = ((bobot_kolam * d["tepat"]).sum() / penyebut) if penyebut else np.nan
    OUT.mkdir(parents=True, exist_ok=True)
    baris = []
    for sistem in nama:
        for label, seeds in (("4seed", KONFIRMASI), ("5seed", SEEDS)):
            kolom = [SEEDS.index(s) for s in seeds]
            ap = simpan_ap[sistem][:, kolom].mean(axis=1)
            tp = simpan_tp[sistem][:, kolom].mean(axis=1)
            lo_ap, hi_ap = persentil(ap)
            lo_tp, hi_tp = persentil(tp)
            baris.append(dict(sistem=sistem, kelompok=label, metrik="AP", rata=float(ap.mean()),
                              ci_bawah=lo_ap, ci_atas=hi_ap))
            baris.append(dict(sistem=sistem, kelompok=label, metrik="TP@100", rata=float(tp.mean()),
                              ci_bawah=lo_tp, ci_atas=hi_tp))
        if sistem in LLM:
            for label, seeds in (("4seed", KONFIRMASI), ("5seed", SEEDS)):
                kolom = [SEEDS.index(s) for s in seeds]
                cit = np.nanmean(simpan_cit[sistem][:, kolom], axis=1)
                lo, hi = persentil(cit)
                baris.append(dict(sistem=sistem, kelompok=label, metrik="citation", rata=float(np.nanmean(cit)),
                                  ci_bawah=lo, ci_atas=hi))
    pd.DataFrame(baris).to_csv(OUT / "bootstrap_per_sistem.csv", index=False)

    pasangan = [("H1", a, b) for a in LLM for b in ("B4", "B2-SMOTE", "B2")] + [("H1", "B5", "B4")]
    pasangan += [("H2", a, "B5") for a in ("MAS LangGraph", "MAS AutoGen", "MAS OpenAI")]
    pasangan += [("antarframework", "MAS LangGraph", "MAS AutoGen"),
                 ("antarframework", "MAS LangGraph", "MAS OpenAI"),
                 ("antarframework", "MAS AutoGen", "MAS OpenAI")]
    hasil = []
    for kelompok in ("4seed", "5seed"):
        seeds = KONFIRMASI if kelompok == "4seed" else SEEDS
        kolom = [SEEDS.index(s) for s in seeds]
        for metrik, simpan in (("AP", simpan_ap), ("TP@100", simpan_tp), ("citation", simpan_cit)):
            grup: dict[str, list[int]] = {}
            for i, (g, a, b) in enumerate(pasangan):
                if metrik == "citation" and (a not in simpan or b not in simpan):
                    continue
                if a not in simpan or b not in simpan:
                    continue
                delta = simpan[a][:, kolom].mean(axis=1) - simpan[b][:, kolom].mean(axis=1)
                if metrik == "citation":
                    delta = np.nanmean(simpan[a][:, kolom], axis=1) - np.nanmean(simpan[b][:, kolom], axis=1)
                lo, hi = persentil(delta)
                hasil.append(dict(kelompok_seed=kelompok, grup=g, metrik=metrik, a=a, b=b,
                                  delta=float(np.nanmean(delta)), ci_bawah=lo, ci_atas=hi, p=nilai_p(delta)))
                grup.setdefault(g + "|" + metrik, []).append(len(hasil) - 1)
            for idxs in grup.values():
                p = np.array([hasil[i]["p"] for i in idxs])
                for i, adj in zip(idxs, holm(p)):
                    hasil[i]["p_holm"] = adj
    pd.DataFrame(hasil).to_csv(OUT / "bootstrap_berpasangan.csv", index=False)
    print(f"bootstrap {B} ulangan -> {OUT}")


if __name__ == "__main__":
    main()
