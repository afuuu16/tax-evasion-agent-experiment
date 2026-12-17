"""Lift, drift, and fairness from saved metrics. No LLM.

Reads <outputs>/<system>/seed_<s>/. Default outputs folder: run_outputs/.
Writes results/analisis/. Override the inputs with --outputs.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.outputs_dir import outputs_dir  # noqa: E402
from src import evaluate as E  # noqa: E402
from src.common import kapasitas  # noqa: E402

OUT = ROOT / "results" / "analisis"
SEEDS = [20261209, 11, 22, 33, 44]
SIS = {
    "B2": "b2", "B2-SMOTE": "b2_smote", "B3": "b3", "B4": "b4", "B5": "b5",
    "MAS LangGraph": "mas_langgraph", "MAS AutoGen": "mas_autogen", "MAS OpenAI": "mas_openai",
}


def folder(sistem: str, seed: int) -> Path:
    p = outputs_dir() / sistem / f"seed_{seed}"
    if not (p / "metrics.json").is_file():
        raise SystemExit(f"missing {p}")
    return p


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for nama, sistem in SIS.items():
        for seed in SEEDS:
            m = json.loads((folder(sistem, seed) / "metrics.json").read_text(encoding="utf-8"))
            prev = m["prevalensi"]
            rows.append(dict(sistem=nama, seed=seed, prevalensi=prev, P100=m["P@100"],
                             Pkap=m["P@kapasitas"], lift100=m["P@100"] / prev,
                             liftkap=m["P@kapasitas"] / prev))
    lift = pd.DataFrame(rows)
    lift.to_csv(OUT / "lift_per_seed.csv", index=False)
    ringkas = lift.groupby("sistem", sort=False).agg(lift100_5=("lift100", "mean"),
                                                      liftkap_5=("liftkap", "mean"))
    empat = lift[lift.seed != 20261209].groupby("sistem", sort=False).agg(
        lift100_4=("lift100", "mean"), liftkap_4=("liftkap", "mean"))
    ringkas = ringkas.join(empat).round(1)
    ringkas.to_csv(OUT / "lift_ringkas.csv")

    rows = []
    for nama, sistem in SIS.items():
        for seed in SEEDS:
            m = json.loads((folder(sistem, seed) / "metrics.json").read_text(encoding="utf-8"))
            for tipe, nilai in m["per_tipologi"].items():
                rows.append(dict(sistem=nama, seed=seed, kelompok=tipe, AP=nilai["AP"],
                                 R100=nilai["R@100"], Rkap=nilai["R@kapasitas"]))
            for obs, nilai in m.get("AP_per_keterlihatan", {}).items():
                rows.append(dict(sistem=nama, seed=seed, kelompok=f"keterlihatan_{obs}", AP=nilai))
            rows.append(dict(sistem=nama, seed=seed, kelompok="positif_tidak_ditandai_audit",
                             AP=m.get("AP_kasus_tidak_ditandai_audit")))
    drift = pd.DataFrame(rows)
    drift.to_csv(OUT / "drift_per_seed.csv", index=False)
    drift.groupby(["sistem", "kelompok"], sort=False)[["AP", "R100", "Rkap"]].mean().round(3).to_csv(
        OUT / "drift_ringkas.csv")

    seksi_batas = [(1, 3, "A Pertanian"), (5, 9, "B Tambang"), (10, 33, "C Industri"),
                   (35, 39, "D-E Utilitas"), (41, 43, "F Konstruksi"), (45, 47, "G Perdagangan"),
                   (49, 53, "H Transportasi"), (55, 56, "I Akomodasi"), (58, 63, "J Informasi"),
                   (64, 66, "K Keuangan"), (68, 68, "L Real estat"), (69, 75, "M Profesional"),
                   (77, 82, "N Jasa usaha"), (84, 99, "O-U Lainnya")]

    def seksi(kode: object) -> str:
        try:
            dua = int(str(kode)[:2])
        except ValueError:
            return "unknown"
        for a, b, nama in seksi_batas:
            if a <= dua <= b:
                return nama
        return "unknown"

    rows = []
    for seed in SEEDS:
        gt = E._evaluator(seed)[["case_id", "true_evasion"]]
        inp = Path("data") / f"seed_{seed}" / "sistem" / "input"
        ent = pd.read_csv(inp / "entitas.csv", dtype=str)[["npwp", "kd_klu", "kd_kanwil"]]
        ent = ent.rename(columns={"npwp": "case_id"})
        spt = pd.read_csv(inp / "spt_tahunan.csv", dtype={"npwp": str})
        spt = spt[spt.tahun_pajak == 2023][["npwp", "jml_pu"]].rename(columns={"npwp": "case_id"})
        seg = gt.merge(ent, on="case_id", how="left").merge(spt, on="case_id", how="left")
        seg["ukuran"] = pd.qcut(seg.jml_pu.rank(method="first"), 4,
                                labels=["Q1 kecil", "Q2", "Q3", "Q4 besar"]).astype(str)
        seg["ukuran"] = seg.ukuran.where(seg.jml_pu.notna(), "tanpa SPT")
        seg["sektor"] = seg.kd_klu.map(seksi)
        seg["wilayah"] = "kanwil " + seg.kd_kanwil.fillna("?")
        for nama_k, k in [("kapasitas", kapasitas(len(seg))), ("top100", 100)]:
            for nama, sistem in SIS.items():
                pred = pd.read_csv(folder(sistem, seed) / "predictions.csv", dtype={"case_id": str})
                d = seg.merge(pred[["case_id", "score"]], on="case_id", how="left")
                d["score"] = d.score.fillna(-np.inf)
                d = d.assign(_u=np.random.default_rng(0).random(len(d))).sort_values(
                    ["score", "_u"], ascending=[False, True])
                d["flag"] = 0
                d.iloc[:k, d.columns.get_loc("flag")] = 1
                for dim in ["ukuran", "sektor", "wilayah"]:
                    grup = d.groupby(dim).apply(lambda x: pd.Series(dict(
                        n=len(x), pos=int(x.true_evasion.sum()), flag=int(x.flag.sum()),
                        tp=int((x.flag & x.true_evasion).sum()),
                        fp=int((x.flag & (1 - x.true_evasion)).sum()))), include_groups=False)
                    for segmen, baris in grup.iterrows():
                        rows.append(dict(k=nama_k, sistem=nama, seed=seed, dimensi=dim, segmen=segmen,
                                         **baris.to_dict()))
    fair = pd.DataFrame(rows)
    fair.to_csv(OUT / "fairness_per_seed.csv", index=False)
    gab = fair.groupby(["k", "sistem", "dimensi", "segmen"], sort=False)[["n", "pos", "flag", "tp", "fp"]].sum()
    gab["prevalensi"] = gab.pos / gab.n
    gab["tingkat_flag"] = gab.flag / gab.n
    gab["presisi"] = gab.tp / gab.flag.replace(0, np.nan)
    gab["recall"] = gab.tp / gab.pos.replace(0, np.nan)
    gab["FPR"] = gab.fp / (gab.n - gab.pos)
    gab.round(4).to_csv(OUT / "fairness_gabungan_5seed.csv")
    disparitas = []
    for kunci, bagian in gab[gab.pos >= 20].groupby(level=[0, 1, 2], sort=False):
        disparitas.append(dict(k=kunci[0], sistem=kunci[1], dimensi=kunci[2], n_segmen=len(bagian),
                               FPR_min=bagian.FPR.min(), FPR_max=bagian.FPR.max(),
                               FPR_rasio=bagian.FPR.max() / max(bagian.FPR.min(), 1e-9),
                               recall_min=bagian.recall.min(), recall_max=bagian.recall.max(),
                               presisi_min=bagian.presisi.min(), presisi_max=bagian.presisi.max()))
    pd.DataFrame(disparitas).round(4).to_csv(OUT / "fairness_disparitas.csv", index=False)
    print(ringkas.to_string())


if __name__ == "__main__":
    main()
