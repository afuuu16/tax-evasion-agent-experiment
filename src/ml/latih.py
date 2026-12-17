"""Shared training for B2 and B4 (supervised, audit labels) and the B3 score (no labels).

Procedure:
1. Train on labeled 2021 rows for every grid setting and score average precision on labeled 2022 rows.
2. Keep the best setting and retrain the final model on labeled 2021+2022 rows.
3. Score every 2023 taxpayer-year. The 2023 label and the ground truth are never read here.
"""

from __future__ import annotations

import argparse
import itertools
import json
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score

from src.common import (
    Stopwatch,
    baca_label,
    buat_folder_run,
    daftar_seed,
    konfigurasi,
    sekarang,
    simpan_config,
    simpan_prediksi,
    tahun,
)
from src.features import fitur_tabular
from src.graph_features import backend_b4, fitur_graf


def matriks(seed: int, graf: bool) -> pd.DataFrame:
    X = fitur_tabular(seed)
    if graf:
        X = X.join(fitur_graf(seed))
    X = X.copy()
    kode = {k: i for i, k in enumerate(sorted(X.sektor.dropna().unique()))}
    X["sektor"] = X.sektor.map(kode)
    return X.replace([np.inf, -np.inf], np.nan)


def _model(params: dict[str, Any], seed: int, smote: bool):
    c = konfigurasi()["ml"]
    kw = {"learning_rate": params["learning_rate"], "max_leaf_nodes": params["max_leaf_nodes"],
              "max_iter": c["max_iter"], "min_samples_leaf": c["min_samples_leaf"],
              "early_stopping": False, "random_state": seed}
    if not smote:
        return HistGradientBoostingClassifier(class_weight="balanced", **kw)
    # SMOTE is applied only at fit time (training rows). Median imputation is required before SMOTE.
    from imblearn.over_sampling import SMOTE
    from imblearn.pipeline import Pipeline
    return Pipeline([("imputasi", SimpleImputer(strategy="median", keep_empty_features=True)),
                     ("smote", SMOTE(random_state=seed, k_neighbors=5)),
                     ("gb", HistGradientBoostingClassifier(**kw))])


def latih_supervised(sistem: str, seed: int, graf: bool, smote: bool) -> None:
    mulai, sw = sekarang(), Stopwatch()
    X = matriks(seed, graf)
    lab = baca_label(seed).dropna(subset=["label_teramati"]).set_index(["npwp", "tahun_pajak"])
    y = lab.label_teramati.astype(int)
    idx_tr = [i for i in y.index if i[1] in tahun("train")]
    idx_va = [i for i in y.index if i[1] in tahun("val")]
    c = konfigurasi()["ml"]
    grid = [{"learning_rate": a, "max_leaf_nodes": b}
            for a, b in itertools.product(c["grid_learning_rate"], c["grid_max_leaf_nodes"])]
    hasil_grid = []
    for p in grid:
        m = _model(p, seed, smote).fit(X.loc[idx_tr], y.loc[idx_tr])
        ap = average_precision_score(y.loc[idx_va], m.predict_proba(X.loc[idx_va])[:, 1])
        hasil_grid.append({**p, "ap_val": round(float(ap), 6)})
    terbaik = max(hasil_grid, key=lambda d: d["ap_val"])  # seri: urutan grid pertama
    p = {k: terbaik[k] for k in ("learning_rate", "max_leaf_nodes")}
    akhir = _model(p, seed, smote).fit(X.loc[idx_tr + idx_va], y.loc[idx_tr + idx_va])
    uji = X[X.index.get_level_values("tahun_pajak").isin(tahun("test"))]
    skor = akhir.predict_proba(uji)[:, 1]
    pred = pd.DataFrame({"case_id": uji.index.get_level_values("npwp"), "score": skor})
    out = buat_folder_run(sistem, seed)
    simpan_prediksi(out, seed, pred)
    simpan_config(out, sistem, seed, {
        "_mulai": mulai, "model": "HistGradientBoostingClassifier",
        "penanganan_ketimpangan": "SMOTE (training rows only)" if smote else "class_weight=balanced",
        "fitur": list(X.columns), "fitur_graf": graf, "backend_graf": backend_b4() if graf else None,
        "grid_val": hasil_grid, "setelan_terpilih": p,
        "pelatihan_final": "label audit 2021+2022 (opsi B)",
        "n_label_latih": {"train": len(idx_tr), "val": len(idx_va),
                          "positif_train": int(y.loc[idx_tr].sum()),
                          "positif_val": int(y.loc[idx_va].sum())},
        "waktu_detik": sw.detik(), "token": None, "biaya_llm_usd": 0.0,
    })
    print(f"{sistem} seed {seed}: AP val terbaik {terbaik['ap_val']:.4f} {p} -> {out}")


def skor_isolation_forest(seed: int) -> None:
    mulai, sw = sekarang(), Stopwatch()
    X = matriks(seed, graf=False)
    th = X.index.get_level_values("tahun_pajak")
    imp = SimpleImputer(strategy="median").fit(X[th.isin(tahun("train") + tahun("val"))])
    c = konfigurasi()["ml"]
    m = IsolationForest(n_estimators=c["if_n_estimators"], random_state=seed, n_jobs=-1)
    m.fit(imp.transform(X[th.isin(tahun("train") + tahun("val"))]))
    uji = X[th.isin(tahun("test"))]
    skor = -m.score_samples(imp.transform(uji))
    pred = pd.DataFrame({"case_id": uji.index.get_level_values("npwp"), "score": skor})
    out = buat_folder_run("b3", seed)
    simpan_prediksi(out, seed, pred)
    simpan_config(out, "b3", seed, {
        "_mulai": mulai, "model": "IsolationForest", "n_estimators": c["if_n_estimators"],
        "label": "not used", "data_fit": "every taxpayer-year in 2021+2022 (no labels)",
        "fitur": list(X.columns), "waktu_detik": sw.detik(), "token": None, "biaya_llm_usd": 0.0,
    })
    print(f"b3 seed {seed} -> {out}")


def main(sistem: str) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, nargs="*", help="default: every seed in config")
    a = ap.parse_args()
    for s in a.seed or daftar_seed():
        if sistem == "b3":
            skor_isolation_forest(s)
        else:
            latih_supervised(sistem, s, graf=sistem.startswith("b4"), smote=sistem.endswith("smote"))
    print(json.dumps({"selesai": sistem}))
