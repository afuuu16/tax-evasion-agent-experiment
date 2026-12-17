"""Characteristic measures of the synthetic data against thesis chapter IV, with the target, population equivalence, and tolerance [T].
Used by validate.py (the report) and to compare revisions. One definition for all of them.
"""
import numpy as np, pandas as pd, networkx as nx
from pola_afiliasi import hitung_pola_tahun, POLA, POLA_SENSITIVITAS

JT = 1e6

# Tolerance [T] per measure type (not a number from chapter IV).
TOL = {
    "rasio_keu": ("abs", 0.03, "Rasio keuangan, populasi setara (Tabel 4.18): selisih absolut ≤ 0,03"),
    "degree_mean": ("rel", 0.15, "Rata-rata degree, populasi setara (Tabel 4.9): selisih relatif ≤ 15%"),
    "degree_kuantil": ("abs", 1.0, "Kuantil degree (bilangan bulat): selisih absolut ≤ 1"),
    "pola": ("pola", 0.20, "Pola afiliasi [T] (Tabel 4.14): rata-rata selisih relatif ≤ 20% (absolut ≤ 0,005 jika target < 0,01) dan Q3 = 0"),
    "clique": ("pola", 0.20, "Clique (Tabel 4.10): rata-rata selisih relatif ≤ 20% dan Q3 = 0"),
    "per_pkp": ("rel", 0.15, "Jumlah per Badan PKP dari Tabel 4.2/4.8 (populasi tidak setara): selisih relatif ≤ 15%"),
    "kuantil_luas": ("rel", 0.20, "Kuantil Tabel 4.5 (populasi lebih luas, tidak setara): selisih relatif ≤ 20%; dibaca sebagai indikasi bentuk"),
    "kualitas": ("rel", 0.20, "Kualitas data (Tabel 4.6–4.7): selisih relatif ≤ 20%"),
    "tidak": (None, None, "Tidak dapat dibandingkan/divalidasi langsung"),
}


def ukur(o, cfg):
    """Returns a list of dicts: id, table, measure, equivalence, tolerance kind, chapter IV value, value, note."""
    SPT, FAK, REL, PK, GT, ENT = (o[k] for k in ["SPT", "FAK", "REL", "PK", "GT", "ENT"])
    YEARS = cfg["populasi"]["tahun_pajak"]
    ny = len(YEARS); npkp = GT.groupby("tahun_pajak").size().mean()
    pop = SPT.merge(GT[["entity_id", "tahun_pajak"]], on=["entity_id", "tahun_pajak"])
    M = []
    def add(id_, tabel, ukuran, setara, tol, bab4, nilai, ket=""):
        M.append(dict(id=id_, tabel=tabel, ukuran=ukuran, kesetaraan=setara, jenis_tol=tol, bab4=bab4, nilai=nilai, ket=ket))

    # Tables 4.2/4.8 per corporate VAT taxpayer (not equivalent)
    pairs = FAK.groupby("tahun_pajak").apply(lambda d: len(d[["entity_id_penjual", "entity_id_pembeli"]].drop_duplicates())).mean()
    relc = REL.groupby(["tahun_pajak", "jenis_relasi"]).size().groupby("jenis_relasi").mean()
    for id_, uk, v, b in [("pkp_faktur_baris", "Baris faktur (Tabel 4.2) ÷ 387.216 Badan PKP [turunan]", len(FAK) / ny / npkp, 12174082 / 387216),
                          ("pkp_buyfrom", "Relasi BUYFROM (Tabel 4.8) ÷ 387.216 Badan PKP [turunan]", pairs / npkp, 2847242 / 387216),
                          ("pkp_board", "BOARD_OF per Badan PKP", relc.get("PENGURUS", 0) / npkp, 855931 / 387216),
                          ("pkp_shares", "HAVE_SHARES_ON per Badan PKP", relc.get("SAHAM", 0) / npkp, 295732 / 387216),
                          ("pkp_kinship", "KINSHIP per Badan PKP", relc.get("KELUARGA", 0) / npkp, 294406 / 387216),
                          ("pkp_debt", "HAVE_DEBT_TO per Badan PKP", relc.get("UTANG", 0) / npkp, 44728 / 387216),
                          ("pkp_peb", "Badan PKP dengan PEB (proporsi)", PK[PK.sumber == "PEB"].groupby("tahun_pajak").entity_id.nunique().mean() / npkp, 10582 / 387216),
                          ("pkp_pib", "Badan PKP dengan PIB (proporsi)", PK[PK.sumber == "PIB"].groupby("tahun_pajak").entity_id.nunique().mean() / npkp, 35748 / 387216)]:
        add(id_, "4.2/4.8", uk, "tidak setara", "per_pkp", b, v)

    # Table 4.5 (not equivalent)
    def qs(s): s = s.dropna() / JT; return [float(s.quantile(x)) for x in (0.25, 0.5, 0.75)]
    for col, t in {"jml_pu": [35.50, 1230.72, 6487.89], "jml_ph_neto_komersial": [0.00, 35.14, 319.21],
                   "jml_ph_neto_fiskal": [0.00, 0.00, 133.21], "jml_pph_terutang": [0.00, 0.00, 22.84]}.items():
        a = qs(pop[col]); s = pop[col].dropna()
        # R6: chapter IV units [B4 tables 4.2, 4.4, 4.5]. The synthetic value is computed per corporate VAT taxpayer-year.
        satuan = ("tidak setara: Bab IV per baris Induk SPT (505.436 WP)" if col == "jml_pph_terutang"
                  else "tidak setara: Bab IV per baris Lampiran I SPT (1.454.644 baris, 548.566 WP)")
        for qn, x, y in zip(["Q1", "Q2", "Q3"], a, t):
            add(f"{col}_{qn}", "4.5", f"`{col}` {qn} (juta)", satuan, "kuantil_luas", y, x,
                f"nol {(s == 0).mean() * 100:.1f}%, negatif {(s < 0).mean() * 100:.1f}%" if qn == "Q2" else "")
    for id_, uk, s_, t, st in [("dpp", "`faktur.jml_dpp` per baris", FAK.jml_dpp, [3.39, 21.32, 141.44],
                                "tidak setara: Bab IV per baris rekap faktur (12.174.082 baris; 4,28 baris per pasangan, sama dengan sintetis)"),
                               ("peb", "PEB `nilai_dpp`", PK[PK.sumber == "PEB"].nilai_dpp, [518.71, 7028.53, 69696.02],
                                "tidak setara: Bab IV per baris PEB (10.582 baris = 10.582 WP; satuan sama dengan sintetis)"),
                               ("pib", "PIB `nilai_dpp`", PK[PK.sumber == "PIB"].nilai_dpp, [33.93, 251.08, 1181.00],
                                "tidak setara: Bab IV per baris PIB (596.035 baris, 35.748 WP; ±16,7 baris per WP)")]:
        for qn, x, y in zip(["Q1", "Q2", "Q3"], qs(s_), t):
            add(f"{id_}_{qn}", "4.5", f"{uk} {qn} (juta)", st, "kuantil_luas", y, x)

    # Table 4.18 (equivalent)
    d = pop.copy(); lk = d.total_aset > 0; rev = d.jml_pu
    gp = np.where(lk & (d.hpp > 0), rev - d.hpp, 0)
    R = {"gpm": np.where(lk & (rev > 0), gp / rev.where(rev != 0, 1), 0),
         "npm": np.where(lk & (rev > 0), d.jml_ph_neto_komersial / rev.where(rev != 0, 1), 0),
         "der": np.where(lk & (d.ekuitas != 0), d.total_utang / d.ekuitas.where(d.ekuitas != 0, 1), 0),
         "dar": np.where(lk, d.total_utang / d.total_aset.where(lk, 1), 0),
         "atr": np.where(lk, rev / d.total_aset.where(lk, 1), 0)}
    tg = {"gpm": [0.00, 0.17, 0.48], "npm": [0.00, 0.01, 0.07], "der": [0.00, 0.00, 0.40], "dar": [0.00, 0.02, 0.48], "atr": [0.00, 0.86, 2.64]}
    for k, v in R.items():
        v = pd.Series(v)
        for qn, q, y in zip(["Q1", "Q2", "Q3"], (0.25, 0.5, 0.75), tg[k]):
            add(f"{k}_{qn}", "4.18", f"{k.upper()} {qn}", "setara", "rasio_keu" if k != "der" else "rasio_keu", y, float(v.quantile(q)),
                "target DER Bab IV tidak konsisten dengan DAR (Q3 DER < Q3 DAR); tidak dipaksakan" if k == "der" and qn == "Q3" else "")

    # Graph
    deg_in, deg_out, cl_all, comm, etr, pat = [], [], [], [], [], []
    for y in YEARS:
        pkp = set(GT.loc[GT.tahun_pajak == y, "entity_id"])
        fy = FAK[FAK.tahun_pajak == y]
        pr = fy[["entity_id_pembeli", "entity_id_penjual"]].drop_duplicates()
        DG = nx.DiGraph(); DG.add_edges_from(zip(pr.entity_id_pembeli, pr.entity_id_penjual))
        deg_in += [DG.in_degree(n) if n in DG else 0 for n in pkp]
        deg_out += [DG.out_degree(n) if n in DG else 0 for n in pkp]
        UG = DG.to_undirected()
        cms = nx.community.louvain_communities(UG, seed=cfg["seed_master"])
        comm.append(max(len(c) for c in cms) / max(1, UG.number_of_nodes()))
        cid = {n: i for i, c in enumerate(cms) for n in c}
        sp = SPT[(SPT.tahun_pajak == y) & SPT.entity_id.isin(pkp)].copy()
        sp["etr"] = np.where(sp.jml_ph_neto_komersial > 0, sp.jml_pph_terutang / sp.jml_ph_neto_komersial.where(sp.jml_ph_neto_komersial > 0, 1), 0)
        sp["kom"] = sp.entity_id.map(cid)
        g_ = sp.dropna(subset=["kom"]).groupby("kom").etr
        etr += list((sp.etr - sp.kom.map(g_.mean())).dropna())
        ry = REL[REL.tahun_pajak == y]
        sh = ry[ry.jenis_relasi == "SAHAM"]
        SH = nx.Graph(); SH.add_edges_from(zip(sh.entity_id_asal, sh.entity_id_tujuan))
        cnt = {n: 0 for n in pkp}
        for c in nx.find_cliques(SH):
            if len(c) >= 3:
                for n in c:
                    if n in cnt: cnt[n] += 1
        cl_all += list(cnt.values())
        pat += list(hitung_pola_tahun(pkp, fy, ry).values())
    di, do = pd.Series(deg_in), pd.Series(deg_out)
    for nm, s_, b in [("in", di, (5.20, 0, 2)), ("out", do, (3.83, 0, 2))]:
        lab = "In-degree BUYFROM (jumlah pembeli; WP sebagai pemasok)" if nm == "in" else "Out-degree BUYFROM (jumlah pemasok WP)"
        add(f"deg_{nm}_mean", "4.9", f"{lab}: rata-rata", "setara", "degree_mean", b[0], float(s_.mean()),
            f"proporsi nol {(s_ == 0).mean() * 100:.1f}% (Bab IV: ≥ 50% karena Q2 = 0); maks {s_.max()}")
        add(f"deg_{nm}_q2", "4.9", f"{lab}: Q2", "setara", "degree_kuantil", b[1], float(s_.quantile(.5)))
        add(f"deg_{nm}_q3", "4.9", f"{lab}: Q3", "setara", "degree_kuantil", b[2], float(s_.quantile(.75)))
    cl = pd.Series(cl_all)
    add("clique_mean", "4.10", "Clique kepemilikan per Badan PKP: rata-rata", "setara", "clique", 0.108, float(cl.mean()),
        f"Q3 {cl.quantile(.75):.0f}; > 0: {(cl > 0).mean() * 100:.1f}%; definisi [T]: maximal clique ≥ 3 node di graf SAHAM tak berarah")
    add("louvain_top", "4.11", "Komunitas Louvain terbesar (% node graf)", "tidak dapat dibandingkan", "tidak", 153955 / 3256304, float(np.mean(comm)),
        "graf Bab IV 3,26 juta node, banyak tanpa edge")
    E = pd.Series(etr)
    add("etr_z", "4.12", "Graph z-score ETR: simpangan baku", "tidak dapat divalidasi", "tidak", 0.256, float(E.std()),
        "dihitung sebagai selisih ETR terhadap rata-rata komunitas; rumus Bab IV tidak dirinci")
    P = pd.DataFrame(pat)
    b4 = {"ptt_shares_01_a": 0, "ptt_shares_01_bc": 0.0044962, "ptt_shares_01_de": 0.07253058, "ptt_shares_00_a": 0.04016879,
          "ptt_shares_00_b": 0.23744628, "ptt_kinship_00_a": 0, "ptt_kinship_00_b": 0.10846659, "ptt_debt_00_a": 0.18048841,
          "ptt_debt_00_b": 0.4482227, "ptt_boardof_00_bc": 0.60266621, "ptt_circle_00_a": 0.039221, "ptt_circle_00_b": 0.0385857}
    for c in POLA:
        s_ = P[c]
        add(c, "4.14", f"`{c}`: rata-rata", "setara (definisi [T])", "pola", b4[c], float(s_.mean()),
            f"Q3 {s_.quantile(.75):.0f}; > 0: {(s_ > 0).mean() * 100:.1f}%; maks {s_.max()}")
    for c in POLA_SENSITIVITAS:
        s_ = P[c]; base = c.split("@")[0]
        add("sens_" + c, "4.14", f"`{base}` dengan siklus 2–5 entitas: rata-rata", "sensitivitas K4 (definisi [T] 2–5)", "pola", b4[base], float(s_.mean()),
            f"Q3 {s_.quantile(.75):.0f}; > 0: {(s_ > 0).mean() * 100:.1f}%; maks {s_.max()}")

    # Data quality
    nn = lambda s: s.astype(str).str.contains(r"[^0-9]", regex=True) & s.notna()
    FB, RB = o["FAK_B"], o["REL_B"]
    hi = RB[RB.jenis_relasi == "HUB_ISTIMEWA"]
    ent_bad = (ENT.npwp.notna() & (ENT.npwp.astype(str).str.startswith("000000000") | nn(ENT.npwp) | (ENT.npwp.astype(str).str.len() != 15))).sum()
    for id_, uk, v, b in [("q_master", "`entitas.npwp` cacat (%)", ent_bad / max(1, ENT.npwp.notna().sum()) * 100, 2 / 2587026 * 100),
                          ("q_fak000", "NPWP pembeli faktur `000…` (%)", (FB.npwp_pembeli == "000000000000000").mean() * 100, 66961 / 12174082 * 100),
                          ("q_hinon", "Partner HUB_ISTIMEWA bukan angka (%)", nn(hi.id_tujuan).mean() * 100, 31038 / 87105 * 100),
                          ("q_hi000", "Partner HUB_ISTIMEWA `000…` (%)", (hi.id_tujuan == "000000000000000").mean() * 100, 9214 / 87105 * 100),
                          ("q_jenis", "`spt.jenis_usaha` null (%)", SPT.jenis_usaha.isna().mean() * 100, 6160 / 505436 * 100),
                          ("q_klu", "`spt.kd_klu_di_spt` null (%)", SPT.kd_klu_di_spt.isna().mean() * 100, 3074 / 505436 * 100)]:
        add(id_, "4.6–4.7", uk, "tidak setara", "kualitas", b, float(v))
    return M


def status(m):
    jt, b, v = m["jenis_tol"], m["bab4"], m["nilai"]
    if jt == "tidak":
        return "Tidak dapat dibandingkan langsung"
    mode, thr, _ = TOL[jt]
    if mode == "abs":
        return "Lolos" if abs(v - b) <= thr + 1e-12 else "Tidak lolos"
    if mode == "rel":
        if b == 0:
            return "Lolos" if abs(v) <= 0.005 else "Tidak lolos"
        if abs(b) < 0.01 and jt == "kualitas":
            return "Lolos" if abs(v - b) <= 0.01 else "Tidak lolos"
        return "Lolos" if abs(v / b - 1) <= thr else "Tidak lolos"
    if mode == "pola":
        q3_ok = "Q3 0" in m["ket"]
        if b < 0.01:
            ok = abs(v - b) <= 0.005
        else:
            ok = abs(v / b - 1) <= thr
        return "Lolos" if ok and q3_ok else "Tidak lolos"
    return "?"
