"""audit selection: marks cases from the data available to the authority before the audit.

Called by generate.py (section 8b) after the system-package tables (option B) are written, and by the audit
script for a re-check. Functions here do NOT receive ground truth, typology, scenario, observability, or latent
attributes. The input is only the tables the system also receives: the annual return, invoices, relationships,
third parties, and transactions (keyed by NPWP), plus the taxpayer-year list and the turnover threshold in force
(a policy parameter).

Four signals (operational definitions in this docstring):
  S1 an invoice cycle with the same controller
  S2 an external trace (output invoices + export declaration) above the return's turnover
  S3 a price deviation of a related-party transaction from the comparable price
  S4 two or more entities with the same controller and turnover just below the threshold
A candidate is a taxpayer-year with at least one signal. The marking capacity per year is a fixed share of the
taxpayer-year count, filled by the weighted score (weight = -ln of the signal rate, from observed data) and then a draw.
"""
import math
from collections import defaultdict

import networkx as nx
import numpy as np
import pandas as pd

NPWP_KOSONG = "000000000000000"


def _pengendali(rel):
    """Company -> set of controllers (officer or shareholder id: a person or a company)."""
    ctrl = defaultdict(set)
    r = rel[rel.jenis_relasi.isin(["PENGURUS", "SAHAM"])]
    for a, b in zip(r.id_asal.astype(str), r.id_tujuan.astype(str)):
        if a != b:
            ctrl[b].add(a)
    return ctrl


def _sepengendali(ctrl):
    """Company -> set of other companies that share at least one controller."""
    firma = defaultdict(set)
    for b, cs in ctrl.items():
        for c in cs:
            firma[c].add(b)
    co = defaultdict(set)
    for b, cs in ctrl.items():
        for c in cs:
            co[b] |= firma[c]
        co[b].discard(b)
    return co


def hitung_sinyal(unit, spt, fak, rel, pk, trx, ambang, cfg):
    """unit: DataFrame [npwp, tahun_pajak]. Returns unit plus s1..s4, magnitudes, and the score."""
    rasio_s2, dev_s3, pita_s4 = cfg["s2_rasio_jejak"], cfg["s3_deviasi_harga"], cfg["s4_pita_bawah_ambang"]
    out = []
    for y in sorted(unit.tahun_pajak.unique()):
        u = unit[unit.tahun_pajak == y]
        f = fak[(fak.tahun_pajak == y)]
        f = f[(f.npwp_penjual.astype(str) != NPWP_KOSONG) & (f.npwp_pembeli.astype(str) != NPWP_KOSONG)]
        r = rel[rel.tahun_pajak == y]
        s = spt[spt.tahun_pajak == y].set_index("npwp")
        jual, beli = f.npwp_penjual.astype(str).values, f.npwp_pembeli.astype(str).values
        G = nx.DiGraph()
        G.add_edges_from((a, b) for a, b in zip(jual, beli) if a != b)
        scc = {}
        for k, c in enumerate(nx.strongly_connected_components(G)):
            if len(c) > 1:
                for n in c:
                    scc[n] = k
        mitra = defaultdict(set)
        for a, b in zip(jual, beli):
            if a != b:
                mitra[a].add(b)
                mitra[b].add(a)
        co = _sepengendali(_pengendali(r))
        # S2: external trace = output-invoice base (including buyers with no NPWP) + export declaration
        fy = fak[fak.tahun_pajak == y]
        jejak = fy.groupby(fy.npwp_penjual.astype(str)).jml_dpp.sum()
        peb = pk[(pk.tahun_pajak == y) & (pk.sumber == "PEB")]
        jejak = jejak.add(peb.groupby(peb.npwp.astype(str)).nilai_dpp.sum(), fill_value=0)
        # S3: price deviation on related-party transactions
        t = trx[(trx.tahun_pajak == y) & (trx.pihak_berelasi.astype(str).str.lower() == "true")
                & trx.harga_pembanding.notna() & (trx.harga_pembanding > 0)]
        dev = (1 - t.harga_satuan / t.harga_pembanding).groupby(t.npwp.astype(str)).median()
        omzet = pd.to_numeric(s["jml_pu"], errors="coerce")
        omzet.index = omzet.index.astype(str)
        di_pita = set(omzet[(omzet >= pita_s4 * ambang) & (omzet < ambang)].index)
        for b in u.npwp.astype(str):
            k = scc.get(b)
            s1 = int(k is not None and any(scc.get(p) == k for p in (mitra.get(b, set()) & co.get(b, set()))))
            R = omzet.get(b, np.nan)
            E = float(jejak.get(b, 0.0))
            if pd.isna(R):
                s2, g = 0, np.nan
            elif R <= 0:
                s2, g = int(E > 0), (np.inf if E > 0 else np.nan)
            else:
                g = E / R
                s2 = int(g > rasio_s2)
            d = dev.get(b, np.nan)
            s3 = int(pd.notna(d) and abs(d) >= dev_s3)
            s4 = int(b in di_pita and bool(co.get(b, set()) & di_pita))
            out.append(dict(npwp=b, tahun_pajak=y, s1=s1, s2=s2, s3=s3, s4=s4, rasio_jejak=g,
                            deviasi_harga=d, skor=s1 + s2 + s3 + s4))
    return pd.DataFrame(out)


def bobot_sinyal(sig):
    """Weight per signal per year from observed data only: w = -ln(signal rate among all taxpayer-years that year).
    A rare signal gets a higher priority (the anomaly principle). Labels and ground truth are not read.
"""
    w = {}
    for y, g in sig.groupby("tahun_pajak"):
        n = len(g)
        w[y] = {k: float(-np.log(max(g[k].sum(), 1) / n)) for k in ("s1", "s2", "s3", "s4")}
    return w


def pilih_ditandai(sig, u0, porsi_kapasitas):
    """Capacity per year = ceil(share x taxpayer-year count). Candidates (score >= 1) are ordered by weighted score
    descending, then by draw u0 ascending. u0 is draw 0 of the audit draw per taxpayer-year. Unfilled
    capacity is not topped up with cases that have no signal. Returns (marked, weighted score).
"""
    w = bobot_sinyal(sig)
    skor_b = pd.Series([sum(w[y][k] * r[k] for k in ("s1", "s2", "s3", "s4")) for y, r in
                        zip(sig.tahun_pajak, sig[["s1", "s2", "s3", "s4"]].to_dict("records"))], index=sig.index)
    tandai = pd.Series(0, index=sig.index)
    for y, g in sig.groupby("tahun_pajak"):
        kap = math.ceil(porsi_kapasitas * len(g))
        k = g.index[g.skor >= 1]
        urut = pd.DataFrame({"b": skor_b.loc[k], "u": u0.loc[k]}).sort_values(["b", "u"], ascending=[False, True])
        tandai.loc[urut.index[:kap]] = 1
    return tandai, skor_b, w
