"""R3: the sampling error of each characteristic measure, with the same definition as karakteristik.ukur().

Main method: a cluster bootstrap per entity (every row and year of one entity is drawn together).
- Table 4.5 quantiles and Table 4.18 ratios: the cluster is the taxpayer (corporate VAT return rows).
- Invoice base per row: the cluster is the seller. Export and import declarations per row: the cluster is the taxpayer.
- Degree, clique, and affiliation patterns: the per-taxpayer-year value is computed once from the full graph, then resampled per taxpayer.
- Invoice rows or pairs per corporate VAT taxpayer and the export or import share: a ratio of totals per taxpayer cluster.
Analytical approximation (not a bootstrap):
- Relationships per corporate VAT taxpayer (officers, shares, family, debt): Poisson, SE = sqrt(count) / taxpayer-year count.
- Data quality (a proportion per row): binomial.
Louvain and the graph ETR z-score are not computed (they cannot be compared).
Each full-data statistic is matched to ukur(); if they differ, the module stops with an error.
"""
import numpy as np, pandas as pd, networkx as nx
from pola_afiliasi import hitung_pola_tahun, POLA, POLA_SENSITIVITAS
from karakteristik import TOL, JT


def _q(p):
    return lambda v: float(np.quantile(v, p)) if len(v) else np.nan


def _boot(groups, stat, B, rng):
    """groups: a list of arrays per cluster; stat: a function of the concatenated array (or of two columns for a ratio)."""
    n = len(groups); out = []
    for _ in range(B):
        idx = rng.integers(0, n, n)
        out.append(stat(np.concatenate([groups[i] for i in idx])))
    return float(np.nanstd(out))


def unit_values(o, cfg):
    """Return a dict id -> (cluster, value, statistic function). A 2-column value is (numerator, denominator)."""
    SPT, FAK, REL, PK, GT = (o[k] for k in ["SPT", "FAK", "REL", "PK", "GT"])
    YEARS = cfg["populasi"]["tahun_pajak"]
    U = {}
    ey = GT[["entity_id", "tahun_pajak"]]
    n_ey = ey.groupby("entity_id").size()
    ratio = lambda a: float(a[:, 0].sum() / a[:, 1].sum())
    # invoice rows and pairs per corporate VAT taxpayer: per taxpayer = (count, living taxpayer-years)
    rows_by = FAK.groupby("entity_id_penjual").size()
    pairs_by = FAK.drop_duplicates(["tahun_pajak", "entity_id_penjual", "entity_id_pembeli"]).groupby("entity_id_penjual").size()
    for id_, s_ in [("pkp_faktur_baris", rows_by), ("pkp_buyfrom", pairs_by)]:
        c = n_ey.index.values
        U[id_] = (c, np.c_[s_.reindex(c).fillna(0).values, n_ey.values], ratio)
    for id_, src in [("pkp_peb", "PEB"), ("pkp_pib", "PIB")]:
        has = PK[PK.sumber == src].drop_duplicates(["entity_id", "tahun_pajak"]).groupby("entity_id").size()
        c = n_ey.index.values
        U[id_] = (c, np.c_[has.reindex(c).fillna(0).values, n_ey.values], ratio)
    pop = SPT.merge(ey, on=["entity_id", "tahun_pajak"])
    for col in ["jml_pu", "jml_ph_neto_komersial", "jml_ph_neto_fiskal", "jml_pph_terutang"]:
        d = pop[["entity_id", col]].dropna()
        for qn, p in zip(["Q1", "Q2", "Q3"], (0.25, 0.5, 0.75)):
            U[f"{col}_{qn}"] = (d.entity_id.values, d[col].values / JT, _q(p))
    for id_, c, v in [("dpp", FAK.entity_id_penjual.values, FAK.jml_dpp.values),
                      ("peb", PK[PK.sumber == "PEB"].entity_id.values, PK[PK.sumber == "PEB"].nilai_dpp.values),
                      ("pib", PK[PK.sumber == "PIB"].entity_id.values, PK[PK.sumber == "PIB"].nilai_dpp.values)]:
        for qn, p in zip(["Q1", "Q2", "Q3"], (0.25, 0.5, 0.75)):
            U[f"{id_}_{qn}"] = (c, v / JT, _q(p))
    d = pop.copy(); lk = d.total_aset > 0; rev = d.jml_pu
    gp = np.where(lk & (d.hpp > 0), rev - d.hpp, 0)
    R = {"gpm": np.where(lk & (rev > 0), gp / rev.where(rev != 0, 1), 0),
         "npm": np.where(lk & (rev > 0), d.jml_ph_neto_komersial / rev.where(rev != 0, 1), 0),
         "der": np.where(lk & (d.ekuitas != 0), d.total_utang / d.ekuitas.where(d.ekuitas != 0, 1), 0),
         "dar": np.where(lk, d.total_utang / d.total_aset.where(lk, 1), 0),
         "atr": np.where(lk, rev / d.total_aset.where(lk, 1), 0)}
    for k, v in R.items():
        for qn, p in zip(["Q1", "Q2", "Q3"], (0.25, 0.5, 0.75)):
            U[f"{k}_{qn}"] = (d.entity_id.values, np.asarray(v, float), _q(p))
    # graph: a value per taxpayer-year
    rec = []
    for y in YEARS:
        pkp = set(GT.loc[GT.tahun_pajak == y, "entity_id"])
        fy = FAK[FAK.tahun_pajak == y]
        pr = fy[["entity_id_pembeli", "entity_id_penjual"]].drop_duplicates()
        DG = nx.DiGraph(); DG.add_edges_from(zip(pr.entity_id_pembeli, pr.entity_id_penjual))
        ry = REL[REL.tahun_pajak == y]
        sh = ry[ry.jenis_relasi == "SAHAM"]
        SH = nx.Graph(); SH.add_edges_from(zip(sh.entity_id_asal, sh.entity_id_tujuan))
        cnt = {n: 0 for n in pkp}
        for c in nx.find_cliques(SH):
            if len(c) >= 3:
                for n in c:
                    if n in cnt: cnt[n] += 1
        pol = hitung_pola_tahun(pkp, fy, ry)
        for n in pkp:
            r = dict(e=n, deg_in=DG.in_degree(n) if n in DG else 0, deg_out=DG.out_degree(n) if n in DG else 0, clique=cnt[n])
            r.update(pol[n]); rec.append(r)
    G = pd.DataFrame(rec)
    for nm in ["in", "out"]:
        U[f"deg_{nm}_mean"] = (G.e.values, G[f"deg_{nm}"].values.astype(float), lambda v: float(v.mean()))
        U[f"deg_{nm}_q2"] = (G.e.values, G[f"deg_{nm}"].values.astype(float), _q(0.5))
        U[f"deg_{nm}_q3"] = (G.e.values, G[f"deg_{nm}"].values.astype(float), _q(0.75))
    U["clique_mean"] = (G.e.values, G.clique.values.astype(float), lambda v: float(v.mean()))
    for c in POLA:
        U[c] = (G.e.values, G[c].values.astype(float), lambda v: float(v.mean()))
    for c in POLA_SENSITIVITAS:
        U["sens_" + c] = (G.e.values, G[c].values.astype(float), lambda v: float(v.mean()))
    return U


def lebar_ambang(m):
    """Acceptance-band width (half width) in the measure's units."""
    jt, b = m["jenis_tol"], m["bab4"]
    if jt == "tidak":
        return None
    mode, thr, _ = TOL[jt]
    if mode == "abs":
        return thr
    if mode == "rel":
        if b == 0: return 0.005
        if abs(b) < 0.01 and jt == "kualitas": return 0.01
        return thr * abs(b)
    if mode == "pola":
        return 0.005 if b < 0.01 else thr * b
    return None


def hitung_galat(o, cfg, metrik, B=200, seed=0):
    """metrik: the output of karakteristik.ukur(o, cfg). Returns a dict id -> dict(se, method, band width)."""
    U = unit_values(o, cfg)
    rng = np.random.default_rng(seed)
    npkp_tahun = len(o["GT"])
    REL = o["REL"]
    out = {}
    for m in metrik:
        i = m["id"]; w = lebar_ambang(m)
        if i in U:
            c, v, f = U[i]
            full = f(v)
            if not (np.isclose(full, m["nilai"], rtol=1e-6, atol=1e-9) or (np.isnan(full) and np.isnan(m["nilai"]))):
                raise ValueError(f"galat_bootstrap: definisi {i} tidak cocok dengan ukur(): {full} vs {m['nilai']}")
            df = pd.DataFrame({"c": c}); idx = df.groupby("c").indices
            groups = [v[ix] for ix in idx.values()]
            out[i] = dict(se=_boot(groups, f, B, rng), metode="bootstrap klaster WP", lebar_ambang=w)
        elif i in ("pkp_board", "pkp_shares", "pkp_kinship", "pkp_debt"):
            j = {"pkp_board": "PENGURUS", "pkp_shares": "SAHAM", "pkp_kinship": "KELUARGA", "pkp_debt": "UTANG"}[i]
            n = (REL.jenis_relasi == j).sum()
            out[i] = dict(se=float(np.sqrt(n) / npkp_tahun), metode="Poisson (perkiraan)", lebar_ambang=w)
        elif i.startswith("q_"):
            if i == "q_master":
                n = o["ENT"].npwp.notna().sum()
            elif i == "q_fak000":
                n = len(o["FAK_B"])
            elif i in ("q_hinon", "q_hi000"):
                n = (o["REL_B"].jenis_relasi == "HUB_ISTIMEWA").sum()
            else:
                n = len(o["SPT"])
            p = m["nilai"] / 100
            out[i] = dict(se=float(np.sqrt(max(p * (1 - p), 0) / max(n, 1)) * 100), metode="binomial", lebar_ambang=w)
        else:
            out[i] = dict(se=None, metode="tidak dihitung", lebar_ambang=w)
    return out
