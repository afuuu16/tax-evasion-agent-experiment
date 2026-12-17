"""Graph features per taxpayer-year (B4) and the networkx graph (the reference and the agent-tool check).

The B4 feature backend is `config/eksperimen.toml [graf] backend_b4`: `neo4j` (used; see
`src/graph_features_neo4j.py`) or `networkx` (the reference definition, also used by `src.graf_neo4j cek-b4`).

One graph per year:
- a directed invoice from seller to buyer (NPWP `000…` is dropped);
- a controller is an officer or a shareholder (a person or a company);
- family (KELUARGA between persons) for related owners;
- debt.
Common control means two companies share at least one controller.
"""

from __future__ import annotations

from collections import defaultdict
from functools import cache

import networkx as nx
import numpy as np
import pandas as pd

from src.common import NPWP_KOSONG, ambang_omzet, baca_input, konfigurasi, unit_wp_tahun
from src.features import K, bersih_id


@cache
def struktur_tahun(seed: int, y: int) -> dict:
    """One year's graph. Reused by the B4 features and the network-agent tools."""
    fak = baca_input(seed, "faktur")
    rel = baca_input(seed, "relasi")
    spt = baca_input(seed, "spt_tahunan")
    f = fak[(fak.tahun_pajak == y) & (fak.npwp_pembeli != NPWP_KOSONG)]
    pas = f.groupby(["npwp_penjual", "npwp_pembeli"]).jml_dpp.sum()
    G = nx.DiGraph()
    G.add_weighted_edges_from((a, b, float(w)) for (a, b), w in pas.items() if a != b)
    scc_id: dict[str, int] = {}
    scc_size: dict[str, int] = {}
    for i, c in enumerate(nx.strongly_connected_components(G)):
        if len(c) > 1:
            for n in c:
                scc_id[n] = i
                scc_size[n] = len(c)
    r = rel[rel.tahun_pajak == y].copy()
    r["id_asal"] = bersih_id(r.id_asal)
    r["id_tujuan"] = bersih_id(r.id_tujuan)
    ctrl: dict[str, set[str]] = defaultdict(set)
    pemilik: dict[str, set[str]] = defaultdict(set)
    rc = r[r.jenis_relasi.isin(["PENGURUS", "SAHAM"])]
    for a, b, j in zip(rc.id_asal, rc.id_tujuan, rc.jenis_relasi):
        if a != b:
            ctrl[b].add(a)
            if j == "SAHAM":
                pemilik[b].add(a)
    firma_dari: dict[str, set[str]] = defaultdict(set)
    for b, cs in ctrl.items():
        for c in cs:
            firma_dari[c].add(b)
    seped: dict[str, set[str]] = {}
    for b, cs in ctrl.items():
        s: set[str] = set()
        for c in cs:
            s |= firma_dari[c]
        s.discard(b)
        seped[b] = s
    kin: dict[str, set[str]] = defaultdict(set)
    rk = r[r.jenis_relasi == "KELUARGA"]
    for a, b in zip(rk.id_asal, rk.id_tujuan):
        kin[a].add(b)
        kin[b].add(a)
    milik_dari: dict[str, set[str]] = defaultdict(set)
    for b, ps in pemilik.items():
        for p in ps:
            milik_dari[p].add(b)
    kerabat: dict[str, set[str]] = {}
    for b, ps in pemilik.items():
        s = set()
        for p in ps:
            for q in kin.get(p, ()):
                s |= milik_dari.get(q, set())
        s.discard(b)
        kerabat[b] = s
    ru = r[r.jenis_relasi == "UTANG"]
    utang = defaultdict(set)
    for a, b in zip(ru.id_asal, ru.id_tujuan):
        utang[a].add(b)
        utang[b].add(a)
    omzet = spt[spt.tahun_pajak == y].set_index("npwp").jml_pu.astype(float).to_dict()
    return {"G": G, "scc_id": scc_id, "scc_size": scc_size, "ctrl": ctrl, "seped": seped, "kerabat": kerabat,
                "utang": utang, "omzet": omzet}


def _mitra(G: nx.DiGraph, n: str) -> set[str]:
    if n not in G:
        return set()
    return set(G.successors(n)) | set(G.predecessors(n))


def backend_b4() -> str:
    return str(konfigurasi()["graf"]["backend_b4"])


@cache
def fitur_graf(seed: int) -> pd.DataFrame:
    if backend_b4() == "neo4j":
        from src.graph_features_neo4j import fitur_graf_neo4j
        return fitur_graf_neo4j(seed)
    return fitur_graf_networkx(seed)


@cache
def fitur_graf_networkx(seed: int) -> pd.DataFrame:
    thr = ambang_omzet(seed)
    spt = baca_input(seed, "spt_tahunan")
    unit = unit_wp_tahun(seed)
    baris = []
    for y in sorted(unit.tahun_pajak.unique()):
        S = struktur_tahun(seed, y)
        G, scc_id = S["G"], S["scc_id"]
        pr = nx.pagerank(G, weight="weight") if G.number_of_nodes() else {}
        UG = G.to_undirected()
        kom = nx.community.louvain_communities(UG, seed=seed) if UG.number_of_nodes() else []
        kom_id = {n: i for i, c in enumerate(kom) for n in c}
        kom_size = {i: len(c) for i, c in enumerate(kom)}
        sy = spt[spt.tahun_pajak == y].set_index("npwp")
        etr = (sy.jml_pph_terutang / sy.jml_ph_neto_komersial.where(sy.jml_ph_neto_komersial > 0)) \
            .fillna(0)
        ek = pd.Series({n: kom_id.get(n) for n in sy.index})
        etr_mean = etr.groupby(ek).mean()
        etr_sd = etr.groupby(ek).std()
        omz = S["omzet"]
        for n in unit[unit.tahun_pajak == y].npwp:
            mitra = _mitra(G, n)
            sp = S["seped"].get(n, set())
            sp_pkp = [x for x in sp if x in omz]
            k = scc_id.get(n)
            siklus_sp = int(k is not None and any(scc_id.get(p) == k for p in mitra & sp))
            pita = [x for x in sp_pkp if 0.8 * thr <= omz[x] < thr]
            ki = kom_id.get(n)
            sd = etr_sd.get(ki, np.nan) if ki is not None else np.nan
            baris.append({
                "npwp": n, "tahun_pajak": y,
                "g_n_pemasok": G.in_degree(n) if n in G else 0,
                "g_n_pembeli": G.out_degree(n) if n in G else 0,
                "g_pagerank": pr.get(n, 0.0) * 1e4,
                "g_dalam_siklus": int(k is not None),
                "g_ukuran_scc": S["scc_size"].get(n, 0),
                "g_siklus_sepengendali": siklus_sp,
                "g_n_pengendali": len(S["ctrl"].get(n, ())),
                "g_n_sepengendali": len(sp),
                "g_n_sepengendali_dagang": len(mitra & sp),
                "g_n_sepengendali_pita": len(pita),
                "g_omzet_kelompok_ambang": (omz.get(n, 0.0) + sum(omz[x] for x in sp_pkp)) / thr,
                "g_n_firma_kerabat": len(S["kerabat"].get(n, ())),
                "g_n_kerabat_dagang": len(mitra & S["kerabat"].get(n, set())),
                "g_n_mitra_utang_dagang": len(mitra & S["utang"].get(n, set())),
                "g_ukuran_komunitas": kom_size.get(ki, 0) if ki is not None else 0,
                "g_etr_z_komunitas": (etr.get(n, 0.0) - etr_mean.get(ki, 0.0)) / sd
                if ki is not None and sd and sd > 0 else np.nan,
            })
    return pd.DataFrame(baris).set_index(K).sort_index()
