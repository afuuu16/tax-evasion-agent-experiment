"""Case data and the deterministic profiling, anomaly, and graph tools.

Every tool reads only the system package (through src.common) and the selected model scores.
Identities are masked: the taxpayer under review is "WP"; other parties are P01, P02, and so on.
Each fact has a case-unique id used to measure groundedness.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from src.common import ambang_omzet, tahun_test
from src.features import fitur_tabular
from src.genai.shared.alat_graf import AlatGraf, backend_alat
from src.genai.shared.populasi import Populasi

JT = 1e6

# (feature column, display name, unit). Profile facts. Display names stay as the model sees them.
PROFIL = [
    ("omzet", "omzet SPT (peredaran usaha)", "juta"), ("laba_komersial", "laba neto komersial", "juta"),
    ("laba_fiskal", "laba neto fiskal", "juta"), ("pph_terutang", "PPh terutang", "juta"),
    ("lk_lengkap", "laporan keuangan lengkap (1/0)", ""), ("gpm", "gross profit margin", "rasio"),
    ("npm", "net profit margin", "rasio"), ("npm_rel_sektor", "NPM dikurangi median sektor", "rasio"),
    ("gpm_rel_sektor", "GPM dikurangi median sektor", "rasio"), ("dar", "debt to asset ratio", "rasio"),
    ("etr", "PPh terutang / laba komersial", "rasio"), ("pegawai", "jumlah pegawai", ""),
    ("tumbuh_omzet", "pertumbuhan omzet dari tahun lalu", "rasio"),
    ("ada_spt_tahun_lalu", "ada SPT tahun lalu (1/0)", ""), ("umur_terdaftar", "umur terdaftar (tahun)", ""),
    ("dpp_keluar", "DPP faktur keluaran", "juta"), ("n_pembeli", "jumlah pembeli faktur", ""),
    ("dpp_masuk", "DPP faktur masukan", "juta"), ("n_penjual", "jumlah pemasok faktur", ""),
    ("rasio_faktur_omzet", "DPP faktur keluaran / omzet SPT", "rasio"),
    ("nilai_peb", "nilai ekspor (PEB)", "juta"),
    ("rasio_jejak_eksternal", "(faktur keluaran + PEB) / omzet SPT", "rasio"),
    ("nilai_pib", "nilai impor (PIB)", "juta"), ("n_transaksi", "jumlah baris transaksi harga", ""),
    ("porsi_trx_berelasi", "porsi transaksi dengan pihak berelasi", "rasio"),
    ("dev_harga_berelasi", "median deviasi harga transaksi berelasi (1 − harga/pembanding)", "rasio"),
    ("dev_harga_tak_berelasi", "median deviasi harga transaksi tidak berelasi", "rasio"),
    ("n_pengurus", "jumlah pengurus tercatat", ""), ("n_pemegang_saham", "jumlah pemegang saham tercatat", ""),
    ("n_saham_dari_badan", "pemegang saham berbentuk badan", ""), ("n_utang", "relasi utang (debitur)", ""),
    ("n_slip21", "jumlah bukti potong PPh 21", ""), ("rasio_gaji_beban", "gaji bukti potong / beban usaha", "rasio"),
    ("rasio_pph23_omzet", "DPP PPh 23 diterima / omzet", "rasio"),
    ("rasio_omzet_ambang", "omzet / ambang omzet kebijakan", "rasio"),
]
MENTAH = {"omzet", "laba_komersial", "laba_fiskal", "pph_terutang", "pegawai", "dpp_keluar", "dpp_masuk",
          "nilai_peb", "nilai_pib", "n_pengurus", "n_pemegang_saham", "n_utang", "n_slip21"}
DEVIASI = ["npm", "gpm", "atr", "dar", "etr", "rasio_faktur_omzet", "rasio_jejak_eksternal",
           "rasio_masukan_hpp", "dev_harga_berelasi", "porsi_trx_berelasi", "rasio_gaji_beban",
           "rasio_pph23_omzet", "omzet_per_pegawai", "tumbuh_omzet"]


def _nilai(v: Any, satuan: str) -> Any:
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return None
    if satuan == "juta":
        return round(float(v) / JT, 1)
    if satuan == "rasio":
        return round(float(v), 3)
    return int(v) if float(v).is_integer() else round(float(v), 3)


class Penyamar:
    def __init__(self, npwp: str) -> None:
        self.npwp = npwp
        self.peta: dict[str, str] = {npwp: "WP"}

    def __call__(self, x: str) -> str:
        if x not in self.peta:
            self.peta[x] = f"P{len(self.peta):02d}"
        return self.peta[x]


class Konteks:
    """One seed's test-year data, loaded once and reused for every case."""

    def __init__(self, seed: int, graf: str, pop: Populasi) -> None:
        self.seed, self.y = seed, tahun_test()
        X = fitur_tabular(seed)
        self.X = X.xs(self.y, level="tahun_pajak")
        self.sektor = self.X.sektor
        self.thr = ambang_omzet(seed)
        self.pop = pop
        self.alat = backend_alat(seed, graf)
        self.ml_nama = pop.jalur.upper()
        self.ml_peringkat = pop.peringkat
        self.ml_persentil = pop.skor_ml.rank(pct=True)
        # Sector median and robust spread for anomaly facts. Every test-year taxpayer, no labels.
        g = self.X[DEVIASI].groupby(self.sektor)
        self.med = g.median()
        self.iqr = (g.quantile(0.75) - g.quantile(0.25)).replace(0, np.nan)

    # ---------------- profiling (Data Profiling agent)
    def profil(self, npwp: str, mentah: bool = False, tanpa_ml: bool = False,
               tanpa_graf: bool = False) -> dict[str, Any]:
        x = self.X.loc[npwp]
        fakta = []
        for i, (c, nama, sat) in enumerate([p for p in PROFIL if not mentah or p[0] in MENTAH], 1):
            fakta.append({"id": f"F{i:02d}", "nama": nama + (" (juta rupiah)" if sat == "juta" else ""),
                          "nilai": _nilai(x.get(c), sat)})
        if not tanpa_ml:
            n = len(self.ml_peringkat)
            r = int(self.ml_peringkat[npwp])
            if self.ml_nama == "B2":
                ket_model = "gradient boosting, dilatih label audit 2021-2022"
            elif self.ml_nama == "B4":
                ket_model = "gradient boosting dengan fitur graf, dilatih label audit 2021-2022"
            else:
                ket_model = "isolation forest, tanpa label"
            fakta.append({"id": "M01", "nama": f"peringkat risiko model ML {self.ml_nama} ("
                          + ket_model + f") di antara {n} WP tahun {self.y}",
                          "nilai": {"peringkat": r, "dari": n, "persen_teratas": round(100 * r / n, 2)}})
        if not tanpa_graf:
            fakta += self.pop.fakta_graf(npwp)
        hasil: dict[str, Any] = {"tahun_pajak": self.y, "fakta": fakta}
        if not mentah:
            catatan = []
            if x.jenis_usaha_kosong:
                catatan.append("jenis_usaha di SPT kosong")
            if not x.lk_lengkap:
                catatan.append("laporan keuangan tidak lengkap: aset, utang, HPP, beban bernilai 0")
            if x.get("porsi_pembeli_000", 0) and x.porsi_pembeli_000 > 0:
                catatan.append("sebagian faktur keluaran ber-NPWP pembeli 000… (tidak teridentifikasi)")
            if x.n_rujukan_cacat > 0:
                catatan.append("ada rujukan relasi yang bukan NPWP valid (nama atau 000…)")
            catatan.append("NPWP diharmonisasi (spasi akhir dibuang); identitas disamarkan")
            hasil["kualitas_data"] = catatan
            hasil["sektor"] = None if pd.isna(x.sektor) else int(x.sektor)
        return hasil

    # ---------------- anomaly agent
    def alat_anomali(self, npwp: str) -> dict[str, Any]:
        x = self.X.loc[npwp]
        fakta = []
        fakta.append({"id": "A01", "nama": f"persentil skor model ML {self.ml_nama} di antara WP tahun {self.y}",
                      "nilai": round(float(self.ml_persentil.get(npwp, np.nan)), 4)})
        s = x.sektor
        dev = []
        if not pd.isna(s) and s in self.med.index:
            for c in DEVIASI:
                v, m, q = x.get(c), self.med.at[s, c], self.iqr.at[s, c]
                if pd.notna(v) and pd.notna(m) and pd.notna(q):
                    dev.append((abs((v - m) / (q / 1.349)), c, v, m))
        for i, (z, c, v, m) in enumerate(sorted(dev, reverse=True)[:5], 2):
            fakta.append({"id": f"A{i:02d}", "nama": f"{c}: nilai WP vs median sektor (z robust)",
                          "nilai": {"wp": round(float(v), 3), "median_sektor": round(float(m), 3),
                                    "z": round(float(z), 2)}})
        return {"fakta": fakta}

    # ---------------- graph agent (top-k investigation with the registered tools)
    def alat_graf(self, npwp: str, samar: Penyamar) -> AlatGraf:
        return AlatGraf(self.alat, self.seed, self.y, npwp, samar)


def id_fakta(*bagian: dict[str, Any] | None) -> list[str]:
    out = []
    for b in bagian:
        if b:
            out += [f["id"] for f in b.get("fakta", [])]
    return out
