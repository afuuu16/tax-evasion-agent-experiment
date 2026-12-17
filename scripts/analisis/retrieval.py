"""Retrieval and citation selection from saved case files. No LLM."""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.outputs_dir import outputs_dir  # noqa: E402

OUT = ROOT / "results" / "analisis"
SIS = {"B5": "b5", "MAS LangGraph": "mas_langgraph", "MAS AutoGen": "mas_autogen",
       "MAS OpenAI": "mas_openai"}


def main() -> None:
    peta: dict[str, set[str]] = defaultdict(set)
    for baris in pd.read_csv("regulasi/peta_redflag.csv", dtype=str).itertuples():
        peta[baris.jenis_redflag].add(baris.id_pasal)
    rows = []
    for nama, sistem in SIS.items():
        for berkas in sorted((outputs_dir() / sistem).glob("seed_*/case_files.jsonl")):
            seed = berkas.parent.name.removeprefix("seed_")
            for line in berkas.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                h = json.loads(line)
                if not h.get("valid"):
                    continue
                rf = h["case_file"].get("red_flags", [])
                jenis = {r["jenis"] for r in rf}
                jangkar = set().union(*(peta[j] for j in jenis)) if jenis else set()
                ret = set(h.get("kutipan_ids") or [])
                cit = [(r["jenis"], c) for r in rf for c in (r.get("sitasi") or [])]
                cit_set = {c for _, c in cit}
                rf_peta = [r for r in rf if peta[r["jenis"]]]
                rows.append(dict(
                    sistem=nama, seed=seed, n_redflag=len(rf), n_ret=len(ret), n_jangkar=len(jangkar),
                    ret_precision=len(ret & jangkar) / len(ret) if ret else np.nan,
                    ret_recall=len(ret & jangkar) / len(jangkar) if jangkar else np.nan,
                    sel_precision=sum(c in peta[j] for j, c in cit) / len(cit) if cit else np.nan,
                    sel_recall=len(cit_set & jangkar) / len(jangkar) if jangkar else np.nan,
                    rf_tercakup=(sum(bool(r.get("sitasi")) for r in rf_peta) / len(rf_peta)
                                 if rf_peta else np.nan),
                    rf_tanpa_peta=(sum(1 for r in rf if not peta[r["jenis"]]) / len(rf) if rf else np.nan)))
    if not rows:
        raise SystemExit(f"no case file in {outputs_dir()} yet")
    tabel = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    tabel.to_csv(OUT / "retrieval_per_kasus.csv", index=False)
    ringkas = tabel.groupby("sistem", sort=False).agg(
        kasus=("seed", "size"), redflag_per_kasus=("n_redflag", "mean"),
        pasal_diambil=("n_ret", "mean"), retrieval_precision=("ret_precision", "mean"),
        retrieval_recall=("ret_recall", "mean"), pemilihan_precision=("sel_precision", "mean"),
        pemilihan_recall=("sel_recall", "mean"), redflag_bersitasi=("rf_tercakup", "mean"),
        redflag_tanpa_peta=("rf_tanpa_peta", "mean")).round(3)
    ringkas.to_csv(OUT / "retrieval_ringkas.csv")
    print(ringkas.T.to_string())


if __name__ == "__main__":
    main()
