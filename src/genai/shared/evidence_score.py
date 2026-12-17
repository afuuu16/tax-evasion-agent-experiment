"""Evidence score and rank inside the triage pool.

This module does not read ground truth, audit labels, or the evaluator package.
Model scores (M01, A01) and any verdict are outside the formula.
The 0.5/0.5 weights are read from config and are not tuned on the test set.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import pandas as pd

from src.common import konfigurasi
from src.genai.shared import prompt as P

VERSI_PROMPT = "skor-kolam"
MAKS_TOKEN_PENJELAS = 6000  # the shared 1500 cap truncates explainer JSON; recorded, not tuned
DIMENSI = ("kekuatan_bukti", "koroborasi", "relevansi_pajak", "keandalan")
ATURAN = (
    "Inside the pool, score = 1 + 0.5 x B4 percentile + 0.5 x evidence score/100; "
    "if the evidence score is missing, the MAS component is the B4 percentile, so S_final is that percentile; "
    "outside the pool, score = 0.999 x B4 percentile. Ties break on the B4 rank. "
    "A verdict is not used. The +1 keeps every triage candidate above the outside population."
)


def bobot() -> tuple[float, float]:
    e = konfigurasi()["skor"]
    return float(e["w_b4"]), float(e["w_mas"])


def sidik_prompt() -> str:
    blob = (P.ANOMALI_EVIDENCE + "\n" + P.JARINGAN_EVIDENCE + "\n" + P.REGULASI_EVIDENCE
            + "\n" + P.SUPERVISOR_EVIDENCE + "\n" + P.PENJELAS_EVIDENCE)
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


def _keluarga(bukti: list[str]) -> set[str]:
    out = set()
    for i in bukti:
        if i in ("M01", "A01"):
            continue
        if i.startswith("JDIH") or ":" in i:
            out.add("regulasi")
        elif i.startswith(("GP", "F")):
            out.add("profil")
        elif i.startswith(("G", "N")):
            out.add("graf")
        elif i.startswith("A"):
            out.add("anomali")
    return out


def _saring(bukti: Any, sah: set[str]) -> list[str]:
    if not isinstance(bukti, list):
        return []
    return [b for b in bukti if isinstance(b, str) and b in sah and b not in ("M01", "A01")]


def _dimensi(mentah: list[dict[str, Any]], sah: set[str]) -> tuple[list[dict[str, Any]], list[str]]:
    """A dimension score with no valid evidence ID becomes unavailable, so it neither raises nor lowers the score."""
    by = {}
    for d in mentah:
        if isinstance(d, dict) and d.get("nama") in DIMENSI and d["nama"] not in by:
            by[d["nama"]] = d
    penyesuaian: list[str] = []
    hasil = []
    for nama in DIMENSI:
        d = by.get(nama) or {}
        bukti = _saring(d.get("bukti"), sah)
        alasan = str(d.get("alasan") or "")
        if d.get("status") != "tersedia" or not bukti:
            if d.get("status") == "tersedia" and d.get("skor") not in (None, ""):
                penyesuaian.append(f"{nama}: score ignored because there is no valid evidence ID")
            hasil.append({"nama": nama, "status": "tidak_tersedia", "skor": None, "bukti": bukti,
                          "alasan": alasan or "not available"})
            continue
        try:
            skor = float(d.get("skor"))
        except (TypeError, ValueError):
            penyesuaian.append(f"{nama}: score is not a number")
            hasil.append({"nama": nama, "status": "tidak_tersedia", "skor": None, "bukti": bukti, "alasan": alasan})
            continue
        skor = min(100.0, max(0.0, skor))
        fam = _keluarga(bukti)
        if nama == "koroborasi" and len(fam) < 2 and skor > 50:
            skor = 50.0
            penyesuaian.append("corroboration lowered to 50: fewer than two source families")
        if fam == {"anomali"} and skor > 50:
            skor = 50.0
            penyesuaian.append(f"{nama} lowered to 50: feature deviation alone is not evidence of evasion")
        hasil.append({"nama": nama, "status": "tersedia", "skor": round(skor, 1), "bukti": bukti, "alasan": alasan})
    return hasil, penyesuaian


def _temuan(mentah: list[dict[str, Any]], sah: set[str]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    sahih, tolak = [], []
    for i, t in enumerate(mentah, 1):
        if not isinstance(t, dict):
            continue
        bukti = _saring(t.get("bukti"), sah)
        item = {**t, "id": f"FND{i:02d}", "bukti": bukti}
        (sahih if bukti else tolak).append(item)
    return sahih, tolak


def rapikan(cf: dict[str, Any], sah: set[str]) -> dict[str, Any]:
    """Drop invalid IDs and compute the score. A verdict key, if the model added one, is removed."""
    cf = {k: v for k, v in cf.items() if k != "putusan"}
    dimensi, cat = _dimensi(list(cf.get("dimensi") or []), sah)
    temuan, tolak = _temuan(list(cf.get("temuan") or []), sah)
    ada = [d["skor"] for d in dimensi if d["status"] == "tersedia"]
    if ada:
        mas = round(sum(ada) / len(ada), 1)
        status = "tersedia" if len(ada) == len(DIMENSI) else "sebagian"
        norm = mas / 100.0
    else:
        mas, status, norm = None, "tidak_tersedia", None
    pasal = {i for i in sah if i.startswith("JDIH") or ":" in i}
    bendera = []
    for t in temuan:
        sit = [b for b in t["bukti"] if b in pasal]
        buk = [b for b in t["bukti"] if b not in pasal]
        bendera.append({"jenis": t.get("jenis"), "uraian": t.get("uraian", ""), "bukti": buk, "sitasi": sit})
    return {**cf, "temuan": temuan, "temuan_tanpa_bukti": tolak, "dimensi": dimensi,
            "penyesuaian_kode": cat, "mas_evidence_score": mas, "mas_norm": norm,
            "status_skor": status, "red_flags": bendera}


def pasang_sitasi(cf: dict[str, Any], temuan_mentah: list[dict[str, Any]], pilihan: list[dict[str, Any]],
                  sah: set[str]) -> dict[str, Any]:
    """Citations are only retrieved articles the regulation step chose for the same red-flag type. Dimension scores stay put."""
    pasal = {i for i in sah if str(i).startswith("JDIH") or ":" in str(i)}
    boleh: dict[str, list[str]] = {}
    for k in pilihan:
        pid = k.get("id_pasal")
        if pid in pasal:
            boleh.setdefault(k.get("jenis"), [])
            if pid not in boleh[k.get("jenis")]:
                boleh[k.get("jenis")].append(pid)
    sumber = [t for t in temuan_mentah if isinstance(t, dict) and _saring(t.get("bukti"), sah)]
    cat = list(cf.get("penyesuaian_kode") or [])
    for flag, t in zip(cf.get("red_flags") or [], sumber):
        jenis = flag.get("jenis")
        daftar = boleh.get(jenis, [])
        sit: list[str] = []
        for s in t.get("sitasi") or []:
            if s in daftar and s not in sit:
                sit.append(s)
            elif isinstance(s, str) and (s.startswith("JDIH") or ":" in s):
                cat.append("citation dropped because it was not retrieved for this red-flag type")
        if not sit and daftar:
            sit = list(daftar)
            cat.append("citations filled from the regulation agent's choice")
        flag["sitasi"] = sit
    cf["penyesuaian_kode"] = cat
    return cf


def komponen(cf: dict[str, Any] | None) -> dict[str, Any] | None:
    if not cf:
        return None
    return {"mas_evidence_score": cf.get("mas_evidence_score"), "mas_norm": cf.get("mas_norm"),
            "status": cf.get("status_skor") or "tidak_tersedia"}


def s_final(persentil: float, mas_norm: float | None, w_b4: float, w_mas: float) -> float:
    """A missing evidence score uses the B4 percentile, not zero."""
    if mas_norm is None:
        mas_norm = persentil
    return w_b4 * persentil + w_mas * mas_norm


def kunci_kolam(s: float, peringkat_b4: int, n: int) -> float:
    return 1.0 + s + (n - peringkat_b4) / n * 1e-9


def kunci_luar(persentil: float, peringkat_b4: int, n: int) -> float:
    return 0.999 * persentil + (n - peringkat_b4) / n * 1e-12


def susun_populasi(skor_ml: pd.Series, hasil: list[dict[str, Any]], w_b4: float, w_mas: float,
                   dasar: str = "populasi") -> tuple[pd.Series, pd.DataFrame]:
    """dasar='populasi' is the percentile of every taxpayer. dasar='kolam' is the percentile inside the investigated candidates only."""
    n = len(skor_ml)
    urut = skor_ml.sort_values(ascending=False, kind="mergesort")
    peringkat = pd.Series(range(1, n + 1), index=urut.index)
    persentil = 1.0 - (peringkat - 1) / max(n - 1, 1)
    oleh = {h["case_id"]: h for h in hasil}
    anggota = list(peringkat[peringkat.index.isin(oleh)].sort_values(kind="mergesort").index)
    urutan_kolam = {npwp: i for i, npwp in enumerate(anggota, 1)}
    n_kolam = len(anggota)
    baris = []
    kunci: dict[Any, float] = {}
    for npwp in skor_ml.index:
        r = int(peringkat[npwp])
        p_pop = float(persentil[npwp])
        h = oleh.get(npwp)
        if h is None:
            mas, norm, status, s, p = None, None, "di_luar_kolam", None, p_pop
            kunci[npwp] = kunci_luar(p_pop, r, n)
        else:
            komp = komponen(h.get("case_file") if h.get("valid") else None)
            mas = None if komp is None else komp["mas_evidence_score"]
            norm = None if komp is None else komp["mas_norm"]
            status = "gagal" if komp is None else komp["status"]
            if dasar == "kolam":
                p = 1.0 - (urutan_kolam[npwp] - 1) / max(n_kolam - 1, 1)
            else:
                p = p_pop
            s = s_final(p, norm, w_b4, w_mas)
            kunci[npwp] = kunci_kolam(s, r, n)
        item = {"case_id": npwp, "b4_rank": r, "b4_score": float(skor_ml[npwp]), "b4_percentile": round(p, 6),
                "mas_evidence_score": mas, "s_final": None if s is None else round(s, 6),
                "status_bukti": status}
        if dasar == "kolam":
            item["b4_percentile_populasi"] = round(p_pop, 6)
        baris.append(item)
    tabel = pd.DataFrame(baris).set_index("case_id", drop=False)
    skor = pd.Series(kunci)
    tabel["score"] = skor
    tabel = tabel.sort_values(["score", "b4_rank"], ascending=[False, True])
    tabel["final_rank"] = range(1, len(tabel) + 1)
    return skor, tabel


def ringkas(tabel: pd.DataFrame, w_b4: float, w_mas: float) -> dict[str, Any]:
    kolam = tabel[tabel.status_bukti != "di_luar_kolam"]
    return {"sidik_prompt": sidik_prompt(),
            "bobot": {"w_b4": w_b4, "w_mas": w_mas},
            "n_kolam": len(kolam),
            "n_skor_tersedia": int((kolam.status_bukti == "tersedia").sum()),
            "n_skor_sebagian": int((kolam.status_bukti == "sebagian").sum()),
            "n_skor_tidak_tersedia": int((kolam.status_bukti == "tidak_tersedia").sum()),
            "n_gagal": int((kolam.status_bukti == "gagal").sum()),
            "max_tokens_penjelas": MAKS_TOKEN_PENJELAS,
            "alasan_max_tokens_penjelas": "1500 truncates JSON; the cap is 6000 for anomaly, graph, regulation, and explainer"}


def tulis(folder: Path, tabel: pd.DataFrame) -> None:
    kolom = ["case_id", "score", "b4_rank", "b4_score", "b4_percentile",
             "mas_evidence_score", "s_final", "final_rank"]
    if "b4_percentile_populasi" in tabel.columns:
        kolom.insert(5, "b4_percentile_populasi")
    pred = tabel[kolom].copy()
    pred.to_csv(folder / "predictions.csv", index=False)
    banding = tabel[tabel.status_bukti != "di_luar_kolam"][
        ["case_id", "b4_rank", "b4_score", "b4_percentile", "mas_evidence_score", "s_final", "final_rank",
         "status_bukti"]].copy()
    banding["delta_peringkat"] = banding["b4_rank"] - banding["final_rank"]
    banding.sort_values("final_rank").to_csv(folder / "ranking_comparison.csv", index=False)


def tulis_ringkasan(folder: Path, seed: int) -> None:
    import json
    met = {}
    f = folder / "metrics.json"
    if f.exists():
        met = json.loads(f.read_text(encoding="utf-8"))
    cfg = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    bobot_cfg = cfg.get("bobot") or {}
    teks = f"""# Run summary

Seed {seed}. Test year {cfg.get("tahun_uji", [2023])}.

## Formula

S_final = {bobot_cfg.get("w_b4")} x B4 percentile inside the pool + {bobot_cfg.get("w_mas")} x (evidence score / 100).

The in-pool B4 percentile is 1 at rank 1 and 0 at the last rank in the pool. The weights are not tuned on test labels.

The `score` column is the sort key: 1 + S_final inside the pool, and 0.999 x the population percentile outside it.

If all four dimensions are unavailable, the MAS component equals the in-pool B4 percentile.

## Prompt

Fingerprint {cfg.get("sidik_prompt")}.

## Metrics

{json.dumps({k: met.get(k) for k in ("AP", "ROC_AUC", "P@100", "R@100", "TP@100", "P@kapasitas", "R@kapasitas", "TP@kapasitas", "per_tipologi", "citation_accuracy", "groundedness", "redflag_sesuai_tipologi_positif", "case_file_valid", "biaya_per_kasus_usd", "detik_total", "detik_per_kasus", "token")}, ensure_ascii=False, indent=1) if met else "Not computed yet."}

## Limitations

- One seed. This file is not a conclusion that the multi-agent system works or does not work.
- Inside the top of the pool, the population percentile only moves at the upper end. The B4 share of S_final inside the pool is small next to the evidence-score range. That is the requested formula, not a retune.
- Cases with no evidence score stay close to the B4 order. A low evidence score moves a case down. A high evidence score does not jump far past cases whose data is missing, because missing information is not read as low risk.
- The weights were not changed after the test results were seen.
- Agents and the ranking module do not read ground truth. The metrics above are computed by the evaluator after the order is locked.
"""
    (folder / "run_summary.md").write_text(teks, encoding="utf-8")


def _uji() -> None:
    sah = {"F01", "A01", "A02", "G01", "JDIH:uu:pasal-1"}
    dasar = [{"nama": n, "status": "tersedia", "skor": 80, "bukti": ["F01", "G01"], "alasan": "uji"} for n in DIMENSI]
    cf = rapikan({"dimensi": dasar, "temuan": [{"jenis": "siklus_faktur", "bukti": ["G01", "JDIH:uu:pasal-1"],
                                                "uraian": "uji", "hubungan": "uji"}], "putusan": "mengonfirmasi"}, sah)
    assert cf["mas_evidence_score"] == 80.0
    assert "putusan" not in cf
    assert cf["red_flags"][0]["sitasi"] == ["JDIH:uu:pasal-1"]
    lain = rapikan({"dimensi": dasar, "putusan": "membantah"}, sah)
    assert lain["mas_evidence_score"] == cf["mas_evidence_score"]
    palsu = rapikan({"dimensi": [{"nama": "kekuatan_bukti", "status": "tersedia", "skor": 100, "bukti": ["F99"]}]}, sah)
    assert palsu["dimensi"][0]["status"] == "tidak_tersedia"
    assert palsu["mas_evidence_score"] is None
    model = rapikan({"dimensi": [{"nama": n, "status": "tersedia", "skor": 100, "bukti": ["A01"]} for n in DIMENSI]}, sah)
    assert model["mas_evidence_score"] is None
    kor = rapikan({"dimensi": [{"nama": "koroborasi", "status": "tersedia", "skor": 90, "bukti": ["F01"]}]}, sah)
    assert kor["dimensi"][1]["skor"] == 50.0
    anom = rapikan({"dimensi": [{"nama": n, "status": "tersedia", "skor": 90, "bukti": ["A02"]} for n in DIMENSI]}, sah)
    assert all(d["skor"] == 50.0 for d in anom["dimensi"])
    assert abs(s_final(0.8, None, 0.5, 0.5) - 0.8) < 1e-9
    assert abs(s_final(0.8, 0.4, 0.5, 0.5) - 0.6) < 1e-9
    n = 20064
    rendah = kunci_kolam(s_final(0.99, 0.2, 0.5, 0.5), 10, n)
    tinggi = kunci_kolam(s_final(0.99, 0.9, 0.5, 0.5), 11, n)
    assert tinggi > rendah
    sama = s_final(0.99, 0.5, 0.5, 0.5)
    assert kunci_kolam(sama, 1, n) > kunci_kolam(sama, 2, n)
    assert kunci_luar(0.999, 1, n) < kunci_kolam(s_final(0.5, 0.0, 0.5, 0.5), n, n)
    skor_ml = pd.Series({"a": 5.0, "b": 4.0, "c": 3.0, "d": 2.0, "e": 1.0})
    kosong = {"mas_norm": None, "mas_evidence_score": None, "status_skor": "tidak_tersedia"}
    hasil = [{"case_id": x, "valid": True, "case_file": kosong} for x in ("a", "b")]
    _, kolam = susun_populasi(skor_ml, hasil, 0.5, 0.5, dasar="kolam")
    assert kolam.loc["a", "b4_percentile"] == 1
    assert kolam.loc["b", "b4_percentile"] == 0
    assert abs(kolam.loc["b", "b4_percentile_populasi"] - 0.75) < 1e-9
    assert kolam.loc["c", "score"] < 1 < kolam.loc["b", "score"]
    _, populasi = susun_populasi(skor_ml, hasil, 0.5, 0.5)
    assert abs(populasi.loc["b", "b4_percentile"] - 0.75) < 1e-9
    import inspect
    sumber = inspect.getsource(rapikan) + inspect.getsource(s_final) + inspect.getsource(susun_populasi)
    for kata in ("ground_truth", "true_evasion", "paket_evaluator", "label_teramati"):
        assert kata not in sumber
    print("evidence_score self-check passed")


if __name__ == "__main__":
    _uji()
