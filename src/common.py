"""Satu-satunya pintu ke data eksperimen.

Sistem membaca `data/seed_<s>/sistem/`. Only `src/evaluate.py` reads the evaluator folder.
"""

from __future__ import annotations

import json
import math
import platform
import subprocess
import sys
import time
import tomllib
from datetime import datetime, timedelta, timezone
from functools import cache
from importlib import metadata
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
WIB = timezone(timedelta(hours=7))

# Identity and code columns are read as text (many start with zeros).
KOLOM_TEKS = {
    "npwp", "nik", "no_kk", "kd_klu", "kd_kpp", "kd_kanwil", "kd_wil", "kd_klu_di_spt",
    "npwp_penjual", "npwp_pembeli", "id_asal", "id_tujuan", "npwp_partner", "npwp_pemotong",
    "id_penerima", "no_bukti_potong",
}
TABEL_INPUT = ["entitas", "spt_tahunan", "faktur", "relasi", "transaksi", "pihak_ketiga",
               "bupot_pph21", "bupot_pph23_26"]
NPWP_KOSONG = "000000000000000"


@cache
def konfigurasi() -> dict[str, Any]:
    return tomllib.loads((ROOT / "config" / "eksperimen.toml").read_text(encoding="utf-8"))


def daftar_seed() -> list[int]:
    return [int(s) for s in konfigurasi()["data"]["seed"]]


def tahun(split: str) -> list[int]:
    kunci = {"train": "tahun_latih", "val": "tahun_validasi", "test": "tahun_uji"}[split]
    return [int(y) for y in konfigurasi()["data"][kunci]]


def tahun_test() -> int:
    return tahun("test")[0]


def _paket_sistem(seed: int) -> Path:
    p = ROOT / "data" / f"seed_{seed}" / "sistem"
    if not p.is_dir():
        sys.exit(f"Data folder is missing: {p}")
    return p


@cache
def baca_input(seed: int, tabel: str) -> pd.DataFrame:
    """Table `data/seed_<s>/sistem/input/<tabel>.csv`. Identifiers are read as text."""
    if tabel not in TABEL_INPUT:
        raise ValueError(f"unknown table: {tabel}")
    f = _paket_sistem(seed) / "input" / f"{tabel}.csv"
    kolom = pd.read_csv(f, nrows=0).columns
    df = pd.read_csv(f, dtype={c: str for c in kolom if c in KOLOM_TEKS}, low_memory=False)
    if tabel == "transaksi":
        df["pihak_berelasi"] = df["pihak_berelasi"].astype(str).str.lower() == "true"
    if tabel == "entitas":
        df["status_pkp"] = df["status_pkp"].astype(str).str.lower() == "true"
    return df


@cache
def baca_label(seed: int) -> pd.DataFrame:
    """Train and validation audit labels: npwp, tahun_pajak, label_teramati (NaN = not audited).

    Only B2, B4, and the anomaly agent may read these. Test-year labels are not in this folder.
    """
    p = _paket_sistem(seed)
    bag = []
    for sub, nama in [("label_train", "label_teramati_train"), ("label_val", "label_teramati_val")]:
        bag.append(pd.read_csv(p / sub / f"{nama}.csv", dtype={"npwp": str}))
    df = pd.concat(bag, ignore_index=True)
    if set(df.tahun_pajak) & set(tahun("test")):
        sys.exit("A test-year label was found in the system package. Stopping.")
    return df


def unit_wp_tahun(seed: int) -> pd.DataFrame:
    """Every corporate VAT taxpayer-year (an SPT row): npwp, tahun_pajak. The prediction and label unit."""
    return baca_input(seed, "spt_tahunan")[["npwp", "tahun_pajak"]].copy()


def ambang_omzet(seed: int) -> float:
    """Policy turnover threshold estimated from the first year's SPT (quantile 0.6 of positive turnover).

    The authority is assumed to know the threshold. It is computed from data the system receives,
    not from generator metadata.
    """
    s = baca_input(seed, "spt_tahunan")
    y0 = min(s.tahun_pajak)
    v = s.loc[(s.tahun_pajak == y0) & (s.jml_pu > 0), "jml_pu"]
    return float(v.quantile(konfigurasi()["umum"]["kuantil_ambang"]))


def kapasitas(n: int) -> int:
    return math.ceil(konfigurasi()["umum"]["porsi_kapasitas"] * n)


# ---------------------------------------------------------------- run output


def folder_hasil() -> Path:
    return ROOT / "results"


def buat_folder_run(sistem: str, seed: int) -> Path:
    f = folder_hasil() / sistem / f"seed_{seed}"
    f.mkdir(parents=True, exist_ok=True)
    return f


def run_terbaru(sistem: str, seed: int) -> Path | None:
    f = folder_hasil() / sistem / f"seed_{seed}"
    if (f / "predictions.csv").is_file():
        return f
    return None


def simpan_prediksi(folder: Path, seed: int, pred: pd.DataFrame) -> None:
    """Output contract: case_id (test-year taxpayer id), score (higher means higher risk).

    Other columns may follow score. The evaluator reads only case_id and score.
    """
    uji = set(unit_wp_tahun(seed).query("tahun_pajak == @tahun_test()").npwp)
    if list(pred.columns)[:2] != ["case_id", "score"]:
        raise ValueError("the first two columns of predictions.csv must be case_id, score")
    if pred.case_id.duplicated().any():
        raise ValueError("duplicate case_id")
    if set(pred.case_id) != uji:
        raise ValueError(f"case_id does not match the test-year taxpayers ({len(set(pred.case_id) ^ uji)} differ)")
    if pred.score.isna().any():
        raise ValueError("score is empty")
    pred.to_csv(folder / "predictions.csv", index=False)


def versi_pustaka(nama: list[str]) -> dict[str, str]:
    out = {}
    for n in nama:
        try:
            out[n] = metadata.version(n)
        except metadata.PackageNotFoundError:
            out[n] = "not installed"
    return out


def git_commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True,
                              text=True, check=False).stdout.strip() or "unknown"
    except OSError:
        return "unknown"


def simpan_config(folder: Path, sistem: str, seed: int, isi: dict[str, Any]) -> None:
    cfg = {
        "sistem": sistem,
        "seed": seed,
        "tahun_latih": tahun("train"),
        "tahun_validasi": tahun("val"),
        "tahun_uji": tahun("test"),
        "waktu_mulai": isi.pop("_mulai", None),
        "waktu_selesai": datetime.now(WIB).isoformat(timespec="seconds"),
        "git_commit": git_commit(),
        "python": platform.python_version(),
        "pustaka": versi_pustaka(["pandas", "numpy", "scikit-learn", "imbalanced-learn", "networkx",
                                  "openai", "langgraph", "autogen-agentchat", "openai-agents"]),
        **isi,
    }
    (folder / "config.json").write_text(json.dumps(cfg, indent=1, ensure_ascii=False, default=str),
                                        encoding="utf-8")


def sekarang() -> str:
    return datetime.now(WIB).isoformat(timespec="seconds")


class Stopwatch:
    def __init__(self) -> None:
        self.t0 = time.perf_counter()

    def detik(self) -> float:
        return round(time.perf_counter() - self.t0, 2)
