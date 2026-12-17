"""Population stage, once per seed, shared by B5 and the three multi-agent systems.

The triage pool is the existing B4 ranking. Graph indicators for every test-year taxpayer
are context for the agents. They use the same definitions as the B4 graph features.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from functools import cache
from typing import Any

import pandas as pd

from src.common import konfigurasi, run_terbaru, tahun_test

# (B4 graph-feature column, display name). Population graph context per taxpayer.
INDIKATOR = [
    ("pagerank_persentil", "persentil PageRank faktur (berbobot DPP) di antara WP tahun test"),
    ("g_dalam_siklus", "WP berada dalam komponen terhubung kuat graf faktur (ada siklus) (1/0)"),
    ("g_ukuran_scc", "jumlah entitas dalam komponen siklus WP"),
    ("g_siklus_sepengendali", "siklus faktur memuat pihak sepengendali (1/0)"),
    ("g_ukuran_komunitas", "ukuran komunitas Louvain WP pada graf faktur"),
    ("g_etr_z_komunitas", "z-score ETR WP terhadap komunitasnya"),
    ("g_n_sepengendali", "jumlah badan sepengendali"),
    ("g_n_sepengendali_pita", "badan sepengendali beromzet 80–100% ambang"),
    ("g_omzet_kelompok_ambang", "omzet WP + sepengendali PKP / ambang"),
    ("g_n_kerabat_dagang", "badan milik kerabat yang juga mitra dagang"),
    ("g_n_mitra_utang_dagang", "mitra dagang yang juga berelasi utang-piutang"),
]


@cache
def _fitur_graf(seed: int, backend: str) -> pd.DataFrame:
    if backend == "neo4j":
        from src.graph_features_neo4j import fitur_graf_neo4j
        return fitur_graf_neo4j(seed)
    from src.graph_features import fitur_graf_networkx
    return fitur_graf_networkx(seed)


def k_agen(n_populasi: int) -> int:
    """k is a fixed number, or "kapasitas" = ceil(capacity share x test-year taxpayers), matching the @capacity metric."""
    import math
    g = konfigurasi()["genai"]
    if g["k_agen"] == "kapasitas":
        return math.ceil(float(konfigurasi()["umum"]["porsi_kapasitas"]) * n_populasi - 1e-9)
    return int(g["k_agen"])


@dataclass
class Populasi:
    seed: int
    y: int
    jalur: str                       # "b4" on the final path
    label: dict[str, Any]
    run_ml: str
    skor_ml: pd.Series               # raw model score, every test-year taxpayer
    top: list[str]
    graf: pd.DataFrame = field(default_factory=pd.DataFrame)
    ringkasan: dict[str, Any] = field(default_factory=dict)

    @property
    def peringkat(self) -> pd.Series:
        return self.skor_ml.rank(ascending=False, method="first").astype(int)

    def fakta_graf(self, npwp: str) -> list[dict[str, Any]]:
        if npwp not in self.graf.index:
            return []
        x = self.graf.loc[npwp]
        out = []
        for i, (c, nama) in enumerate(INDIKATOR, 1):
            v = x.get(c)
            out.append({"id": f"GP{i:02d}", "nama": nama,
                        "nilai": None if pd.isna(v) else (round(float(v), 3) if c in (
                            "pagerank_persentil", "g_etr_z_komunitas", "g_omzet_kelompok_ambang") else int(v))})
        return out

    def meta(self) -> dict[str, Any]:
        return {"jalur_ml": self.jalur, "label_historis": self.label, "run_ml": self.run_ml,
                "k_agen": len(self.top), "sha256_top": hashlib.sha256("\n".join(self.top).encode()).hexdigest()[:16],
                "ringkasan": self.ringkasan}


def bangun_v4(seed: int, graf_backend: str, dengan_graf: bool = True) -> Populasi:
    """Top-k from an existing B4 predictions.csv. B4 is not retrained. The B4 score is not put in the prompt."""
    y = tahun_test()
    run = run_terbaru("b4", seed)
    if run is None:
        raise SystemExit(f"B4 run for seed {seed} is missing.")
    skor = pd.read_csv(run / "predictions.csv", dtype={"case_id": str}).set_index("case_id").score
    top = list(skor.sort_values(ascending=False, kind="mergesort").index[:k_agen(len(skor))])
    pop = Populasi(seed, y, "b4", {"tersedia": None, "catatan": "the path is the existing B4 ranking; labels are not used to choose it"},
                   str(run.name), skor, top,
                   ringkasan={"alasan_jalur": "Top-k is the existing B4 ranking; B4 is not retrained"})
    if dengan_graf:
        G = _fitur_graf(seed, graf_backend).xs(y, level="tahun_pajak").copy()
        G["pagerank_persentil"] = G.g_pagerank.rank(pct=True)
        pop.graf = G
        pop.ringkasan["graf"] = {"backend": graf_backend, "n_wp": len(G)}
    return pop
