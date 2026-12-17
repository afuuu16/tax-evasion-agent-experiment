"""Table IX ablations. A1-A5 go through LangGraph. A6 calls no model; the in-pool order is the B4 rank."""

from __future__ import annotations

import argparse

import pandas as pd

from src.common import buat_folder_run, daftar_seed, sekarang, simpan_config, simpan_prediksi
from src.evaluate import nilai_run
from src.genai.shared import populasi
from src.genai.shared.evidence_score import bobot, susun_populasi, tulis

DEFINISI = {
    "A1": "The supervisor is removed. Fixed order: anomaly, graph, regulation, then explainer. No supervisor model call.",
    "A2": ("Raw profile. Remaining facts: turnover, commercial profit, fiscal profit, income tax due, employees, "
           "output-invoice base, input-invoice base, export value, import value, number of officers, number of shareholders, "
           "number of debt relationships, number of wage-tax slips, and M01. Ratios, graph facts, and data-quality notes are absent."),
    "A3": "The anomaly agent is not run. There are no A facts. M01 stays in the profile.",
    "A4": "The graph agent and graph tools are not run. Graph facts stay in the profile.",
    "A5": "The regulation agent is not run. There is no article search.",
    "A6": "The explainer is not run and there is no evidence score. The in-pool order matches the B4 rank.",
}


def hasil_tanpa_skor(kasus: list[str]) -> list[dict]:
    return [{"case_id": n, "valid": True,
             "case_file": {"status_skor": "tidak_tersedia"}, "token": {}} for n in kasus]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--a6", action="store_true")
    ap.add_argument("--seed", type=int, nargs="*")
    a = ap.parse_args()
    if not a.a6:
        raise SystemExit("A1–A5: uv run python -m src.genai.mas_langgraph --ablation A1")
    w_b4, w_mas = bobot()
    for seed in a.seed or daftar_seed():
        mulai = sekarang()
        pop = populasi.bangun_v4(seed, "neo4j", dengan_graf=False)
        _, tabel = susun_populasi(pop.skor_ml, hasil_tanpa_skor(pop.top), w_b4, w_mas, dasar="kolam")
        out = buat_folder_run("ablation_A6", seed)
        kolom = ["case_id", "score", "b4_rank", "b4_score", "b4_percentile", "b4_percentile_populasi",
                 "mas_evidence_score", "s_final", "final_rank"]
        pred = tabel.loc[:, kolom].reset_index(drop=True)
        if not isinstance(pred, pd.DataFrame):
            raise TypeError("A6 predictions must be a table")
        simpan_prediksi(out, seed, pred)
        tulis(out, tabel)
        simpan_config(out, "ablation_A6", seed, {
            "_mulai": mulai,
            "framework": {"nama": "no LLM", "ablation": "A6",
                          "definisi": DEFINISI["A6"]},
            "populasi": pop.meta(),
            "aturan_skor": ("A6: the explainer is not run; there is no evidence score, so "
                            "S_final inside the pool equals the in-pool B4 percentile; "
                            "score = 1 + pool percentile."),
            "dasar_persentil": "kolam",
            "bobot": {"w_b4": w_b4, "w_mas": w_mas},
            "ablation": ["penjelas"],
            "kasus_diproses_llm": 0,
            "case_file_gagal": 0,
            "token": {"input": 0, "output": 0, "embedding": 0, "panggilan_llm": 0, "panggilan_alat": 0, "gagal": 0},
            "biaya_llm_usd": 0.0,
            "waktu_detik": 0.0,
        })
        m = nilai_run(out)
        print(f"ablation_A6 seed {seed}: AP {m['AP']} TP@100 {m['TP@100']} -> {out}")


if __name__ == "__main__":
    main()
