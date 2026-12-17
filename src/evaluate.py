"""Evaluate every run and write Table XIV. The only module that reads the evaluator package.

Usage:
    uv run python -m src.evaluate            # score runs that have no metrics.json, then write the tables
    uv run python -m src.evaluate --ulang    # rescore every run

Each run gets `metrics.json`. Summaries: `results/tabel_xiv.md` and `.csv`,
`results/hipotesis.md` (H1, H3), `results/metrik_lengkap.csv`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from src.common import (
    ROOT,
    daftar_seed,
    folder_hasil,
    kapasitas,
    konfigurasi,
    tahun_test,
)

URUTAN = ["b2", "b2_smote", "b3", "b4", "b5", "mas_langgraph", "mas_autogen", "mas_openai"]
NAMA = {"b2": "B2 Boosting", "b2_smote": "B2 Boosting + SMOTE (pembanding)", "b3": "B3 Isolation Forest",
        "b4": "B4 Graph + Boosting", "b5": "B5 LLM + RAG", "mas_langgraph": "MAS in LangGraph",
        "mas_autogen": "MAS in AutoGen", "mas_openai": "MAS in OpenAI Agents SDK"}
NAMA.update({f"ablation_{k}": f"Ablation {k}: LangGraph tanpa {v}" for k, v in
             konfigurasi()["ablation"].items()})
TIPOLOGI_REDFLAG = {"T1": {"siklus_faktur", "faktur_tidak_wajar"},
                    "T2": {"omzet_di_bawah_jejak", "laba_tidak_wajar"},
                    "T3": {"harga_transfer_tidak_wajar", "hubungan_istimewa"},
                    "T4": {"pemecahan_usaha"}}


def _evaluator(seed: int) -> pd.DataFrame:
    p = ROOT / "data" / f"seed_{seed}" / "evaluator"
    gt = pd.read_csv(p / "ground_truth.csv")
    gt = gt[gt.tahun_pajak == tahun_test()]
    peta = pd.read_csv(p / "peta_identitas_opsiB.csv", dtype=str)
    peta = peta[peta.jenis == "NPWP"].set_index("entity_id").identitas_terlihat
    lab = pd.read_csv(p / "label_teramati_test.csv")
    gt = gt.merge(lab[["entity_id", "ditandai"]], on="entity_id", how="left")
    gt["case_id"] = gt.entity_id.map(peta)
    if gt.case_id.isna().any():
        raise SystemExit("a test-year taxpayer has no id in the identity map")
    return gt


def _at_k(y: np.ndarray, urut: np.ndarray, k: int) -> tuple[float, float, int]:
    tp = int(y[urut[:k]].sum())
    return tp / k, tp / max(int(y.sum()), 1), tp


def _peta_redflag() -> dict[str, set[str]]:
    """Optional: regulasi/peta_redflag.csv (jenis_redflag, id_pasal) for exact-citation checks."""
    peta: dict[str, set[str]] = {}
    f = ROOT / "regulasi" / "peta_redflag.csv"
    if f.exists():
        for r in pd.read_csv(f, dtype=str).itertuples():
            peta.setdefault(str(r.jenis_redflag), set()).add(str(r.id_pasal))
    return peta


def _metrik_case_files(folder: Path, gt: pd.DataFrame) -> dict:
    f = folder / "case_files.jsonl"
    if not f.exists():
        return {}
    peta = _peta_redflag()
    tip = gt.set_index("case_id").tipologi.to_dict()
    n = n_valid = 0
    kut = kut_ada = kut_tepat = 0
    buk = buk_ada = 0
    rf_pos = rf_pos_cocok = 0
    bg_valid = bg_total = 0
    rub: dict[str, list[dict]] = {"positif": [], "negatif": []}
    graf_pos = graf_pos_kuat = 0
    for b in f.read_text(encoding="utf-8").splitlines():
        if not b.strip():
            continue
        r = json.loads(b)
        n += 1
        cf = r.get("case_file")
        if not r.get("valid") or not cf:
            continue
        n_valid += 1
        fakta = set(r.get("fakta_ids", []))
        ids = set(r.get("kutipan_ids", []))   # articles actually returned for this case
        jenis_cf = set()
        for rf in cf.get("red_flags", []):
            jenis_cf.add(rf.get("jenis"))
            for s in rf.get("sitasi", []):
                kut += 1
                kut_ada += s in ids
                kut_tepat += s in ids and (not peta or s in peta.get(rf.get("jenis"), set()))
            for e in rf.get("bukti", []):
                buk += 1
                buk_ada += e in fakta
        t = tip.get(r["case_id"], "NONE")
        rb = r.get("rubrik") or {}
        if rb:
            bg_valid += rb.get("bukti_graf_valid", 0)
            bg_total += rb.get("bukti_graf_total", 0)
            rub["positif" if t != "NONE" else "negatif"].append(rb)
            if t in ("T1", "T4"):          # network typologies (circular invoices, business splitting)
                graf_pos += 1
                graf_pos_kuat += rb.get("s_graf", 0) >= 2
        if t != "NONE":
            rf_pos += 1
            rf_pos_cocok += bool(jenis_cf & TIPOLOGI_REDFLAG.get(t, set()))
    def bagi(a: float, b: float) -> float | None:
        return round(a / b, 4) if b else None
    return {
        "kasus_diproses": n, "case_file_valid": bagi(n_valid, n), "tingkat_gagal": bagi(n - n_valid, n),
        "kutipan": kut, "citation_accuracy": bagi(kut_tepat, kut), "kutipan_dari_law_analyzer": bagi(kut_ada, kut),
        "citation_accuracy_definisi": "the citation is in that case's Law Analyzer results"
        + (" and matches the red-flag map" if peta else " (red-flag map is missing)"),
        "groundedness": bagi(buk_ada, buk), "bukti": buk,
        "redflag_sesuai_tipologi_positif": bagi(rf_pos_cocok, rf_pos),
        "groundedness_graf": bagi(bg_valid, bg_total),
        "graf_kuat_pada_positif_T1_T4": bagi(graf_pos_kuat, graf_pos),
        "rubrik_per_kelas": {k: {"n": len(v),
                                 "rata_s_graf": bagi(sum(x.get("s_graf", 0) for x in v), len(v)),
                                 "rata_s_reg": bagi(sum(x.get("s_reg", 0) for x in v), len(v)),
                                 "porsi_bantahan": bagi(sum(bool(x.get("bantahan")) for x in v), len(v))}
                             for k, v in rub.items()},
    }


def nilai_run(folder: Path) -> dict:
    cfg = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    seed = int(cfg["seed"])
    gt = _evaluator(seed)
    pred = pd.read_csv(folder / "predictions.csv", dtype={"case_id": str})
    d = gt.merge(pred, on="case_id", how="left")
    hilang = int(d.score.isna().sum())
    d["score"] = d.score.fillna(-np.inf)
    rng = np.random.default_rng(0)                     # fixed random tie-break; file order is not favored
    d = d.assign(_u=rng.random(len(d))).sort_values(["score", "_u"], ascending=[False, True])
    y = d.true_evasion.to_numpy(int)
    s = np.where(np.isfinite(d.score.to_numpy(float)), d.score.to_numpy(float), -1e300)
    urut = np.arange(len(d))
    k = konfigurasi()["umum"]["k_metrik"]
    kap = kapasitas(len(d))
    p_k, r_k, tp_k = _at_k(y, urut, k)
    p_c, r_c, tp_c = _at_k(y, urut, kap)
    prev = y.mean()
    m: dict = {
        "sistem": cfg["sistem"], "seed": seed, "run": folder.name, "n_kasus_test": len(d),
        "n_positif": int(y.sum()), "prevalensi": round(float(prev), 5), "prediksi_hilang": hilang,
        "AP": round(float(average_precision_score(y, s)), 5),
        "ROC_AUC": round(float(roc_auc_score(y, s)), 5),
        f"P@{k}": round(p_k, 4), f"R@{k}": round(r_k, 4), f"TP@{k}": tp_k,
        f"lift@{k}": round(p_k / prev, 3) if prev else None,
        "kapasitas": kap, "P@kapasitas": round(p_c, 4), "R@kapasitas": round(r_c, 4),
        "F1@kapasitas": round(2 * p_c * r_c / (p_c + r_c), 4) if p_c + r_c else 0.0,
        "TP@kapasitas": tp_c,
    }
    top_k, top_c = set(d.case_id.iloc[:k]), set(d.case_id.iloc[:kap])
    per = {}
    for t in ["T1", "T2", "T3", "T4"]:
        mt = (d.tipologi == t) | (d.true_evasion == 0)
        yt = (d.tipologi[mt] == t).to_numpy(int)
        pos = d[d.tipologi == t].case_id
        per[t] = {"n": int(yt.sum()),
                  "AP": round(float(average_precision_score(yt, s[mt.to_numpy()])), 5) if yt.sum() else None,
                  f"R@{k}": round(float(pos.isin(top_k).mean()), 4) if len(pos) else None,
                  "R@kapasitas": round(float(pos.isin(top_c).mean()), 4) if len(pos) else None}
    m["per_tipologi"] = per
    tt = d.ditandai.fillna(0).to_numpy(int) == 0
    m["AP_kasus_tidak_ditandai_audit"] = round(float(average_precision_score(y[tt], s[tt])), 5) \
        if y[tt].sum() else None
    m["n_positif_tidak_ditandai"] = int(y[tt].sum())
    obs = {}
    for lv in ["OBSERVABLE", "PARTIAL", "NONE"]:
        mt = (d.observability_level == lv) | (d.true_evasion == 0)
        yt = (d.observability_level[mt] == lv).to_numpy(int)
        obs[lv] = round(float(average_precision_score(yt, s[mt.to_numpy()])), 5) if yt.sum() else None
    m["AP_per_keterlihatan"] = obs
    # cost and efficiency
    biaya = float(cfg.get("biaya_llm_usd") or 0.0)
    n_proses = int(cfg.get("kasus_diproses_llm") or len(d))
    m["biaya_llm_usd"] = round(biaya, 4)
    m["biaya_per_kasus_usd"] = round(biaya / n_proses, 6) if n_proses else None
    m["detik_total"] = cfg.get("waktu_detik")
    m["detik_per_kasus"] = round(float(cfg.get("waktu_detik") or 0) / n_proses, 4) if n_proses else None
    m["token"] = cfg.get("token")
    tok = cfg.get("token") or {}
    m["panggilan_llm_per_kasus"] = round(tok.get("panggilan_llm", 0) / n_proses, 3) if tok and n_proses else None
    m["panggilan_alat_per_kasus"] = round(tok.get("panggilan_alat", 0) / n_proses, 3) if tok and n_proses else None
    m[f"biaya_per_kasus_terkonfirmasi@{k}_usd"] = round(biaya / tp_k, 4) if tp_k else None
    m["biaya_per_kasus_terkonfirmasi@kapasitas_usd"] = round(biaya / tp_c, 4) if tp_c else None
    m.update(_metrik_case_files(folder, gt))
    (folder / "metrics.json").write_text(json.dumps(m, indent=1, ensure_ascii=False), encoding="utf-8")
    return m


def _fmt(v: pd.Series, d: int = 3) -> str:
    v = v.dropna()
    if v.empty:
        return "n/a"
    return f"{v.mean():.{d}f} ± {v.std(ddof=1):.{d}f}" if len(v) > 1 else f"{v.mean():.{d}f}"


def tabel(semua: list[dict]) -> None:
    out = folder_hasil()
    df = pd.DataFrame(semua)
    if df.empty:
        print("no runs yet")
        return
    # latest run per system and seed
    df = df.sort_values("run").groupby(["sistem", "seed"], as_index=False).last()
    k = konfigurasi()["umum"]["k_metrik"]
    rata = df.drop(columns=["per_tipologi", "AP_per_keterlihatan", "token", "rubrik_per_kelas"], errors="ignore")
    rata.to_csv(out / "metrik_lengkap.csv", index=False)
    baris = []
    urutan = [s for s in URUTAN if s in set(df.sistem)] + sorted(set(df.sistem) - set(URUTAN))
    for s in urutan:
        g = df[df.sistem == s]
        llm = bool("citation_accuracy" in g.columns and g["citation_accuracy"].notna().any())
        baris.append({
            "Sistem": NAMA.get(s, s), "seed": len(g), "AP": _fmt(g.AP, 4), f"P@{k}": _fmt(g[f"P@{k}"]),
            f"R@{k}": _fmt(g[f"R@{k}"]),
            "Citation Accuracy": _fmt(g["citation_accuracy"]) if llm else "n/a",
            "Cost/case (USD)": _fmt(g.biaya_per_kasus_usd, 5),
            "Detik/kasus": _fmt(g.detik_per_kasus, 3),
        })
    t = pd.DataFrame(baris)
    t.to_csv(out / "tabel_xiv.csv", index=False)
    teks = ["# Table XIV (rata-rata ± simpangan baku lintas seed)", "",
            f"Seed: {daftar_seed()}. Test {tahun_test()}. Run terbaru per sistem-seed.", "",
            "| " + " | ".join(t.columns) + " |", "|" + "---|" * len(t.columns)]
    teks += ["| " + " | ".join(str(v) for v in r) + " |" for r in t.itertuples(index=False)]
    (out / "tabel_xiv.md").write_text("\n".join(teks) + "\n", encoding="utf-8")
    # H1 (MAS average precision vs the best single model among B2-B4, per seed) and H3 (cost per confirmed case)
    h = ["# Hipotesis", "", "## H1: AP MAS vs baseline single-model terbaik (B2, B3, B4) per seed", "",
         "| Sistem | seed | AP MAS | AP terbaik B2–B4 | selisih |", "|---|---|---|---|---|"]
    base = df[df.sistem.isin(["b2", "b3", "b4"])].groupby("seed").AP.max()
    for s in [x for x in urutan if x.startswith(("mas", "ablation")) or x == "b5"]:
        for r in df[df.sistem == s].itertuples():
            b = base.get(r.seed)
            if b is not None:
                h.append(f"| {NAMA.get(s, s)} | {r.seed} | {r.AP:.4f} | {b:.4f} | {r.AP - b:+.4f} |")
    h += ["", f"## H3: biaya per kasus terkonfirmasi (TP di top-{k} dan top-kapasitas)", "",
          "| Sistem | Biaya/kasus | Biaya/kasus terkonfirmasi @k | @kapasitas |", "|---|---|---|---|"]
    for s in urutan:
        g = df[df.sistem == s]
        h.append(f"| {NAMA.get(s, s)} | {_fmt(g.biaya_per_kasus_usd, 5)} | "
                 f"{_fmt(g[f'biaya_per_kasus_terkonfirmasi@{k}_usd'], 4)} | "
                 f"{_fmt(g['biaya_per_kasus_terkonfirmasi@kapasitas_usd'], 4)} |")
    (out / "hipotesis.md").write_text("\n".join(h) + "\n", encoding="utf-8")
    print(t.to_string(index=False))


def kumpulkan(folder: Path, ulang: bool = False, *, tulis: bool = False) -> None:
    """Build Table XIV from folder/<system>/seed_<s>/.

    tulis=True scores a run that has no metrics.json and writes that file (used for results/).
    Saved paper runs are read only.
    """
    semua = []
    for f in sorted(folder.glob("*/*/predictions.csv")):
        run = f.parent
        met = run / "metrics.json"
        if tulis and (ulang or not met.is_file()):
            semua.append(nilai_run(run))
        elif not met.is_file():
            raise SystemExit(f"missing {met}")
        else:
            semua.append(json.loads(met.read_text(encoding="utf-8")))
    tabel(semua)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ulang", action="store_true", help="rescore runs that already have metrics.json")
    ap.add_argument("--outputs", type=Path, default=None,
                    help="folder of saved runs (default: results/)")
    a = ap.parse_args()
    folder = a.outputs if a.outputs is not None else folder_hasil()
    if a.outputs is not None and not folder.is_absolute():
        folder = Path.cwd() / folder
    kumpulkan(folder, a.ulang, tulis=a.outputs is None)


if __name__ == "__main__":
    main()
