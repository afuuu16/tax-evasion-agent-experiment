"""Tabular features per taxpayer-year from the system package (used by B2, B3, B4, and the agents).

Only the current year and the previous year are used. Later years are not used.
Identifiers are harmonized: a trailing space on an NPWP is dropped. An NPWP of `000…` and a
non-numeric reference count as a data-quality defect, not as a party.
"""

from __future__ import annotations

from functools import cache

import numpy as np
import pandas as pd

from src.common import NPWP_KOSONG, ambang_omzet, baca_input

K = ["npwp", "tahun_pajak"]


def _bagi(a: pd.Series | np.ndarray, b: pd.Series | np.ndarray) -> np.ndarray:
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(b > 0, a / np.where(b > 0, b, 1.0), np.nan)


def bersih_id(s: pd.Series) -> pd.Series:
    return s.astype(str).str.strip()


def angka_valid(s: pd.Series) -> pd.Series:
    t = bersih_id(s)
    return t.str.fullmatch(r"\d{15,16}") & (t != NPWP_KOSONG)


@cache
def fitur_tabular(seed: int) -> pd.DataFrame:
    spt = baca_input(seed, "spt_tahunan").copy()
    ent = baca_input(seed, "entitas")
    fak = baca_input(seed, "faktur")
    rel = baca_input(seed, "relasi")
    trx = baca_input(seed, "transaksi")
    pk = baca_input(seed, "pihak_ketiga")
    b21 = baca_input(seed, "bupot_pph21")
    b23 = baca_input(seed, "bupot_pph23_26")

    X = spt[K].copy()
    pu = spt.jml_pu.to_numpy(float)
    lk = spt.total_aset.to_numpy(float) > 0
    # ---- annual return
    X["omzet"] = pu
    X["log_omzet"] = np.sign(pu) * np.log1p(np.abs(pu))
    X["omzet_nol_atau_negatif"] = (pu <= 0).astype(int)
    X["laba_komersial"] = spt.jml_ph_neto_komersial
    X["laba_fiskal"] = spt.jml_ph_neto_fiskal
    X["pph_terutang"] = spt.jml_pph_terutang
    X["lk_lengkap"] = lk.astype(int)
    X["npm"] = _bagi(spt.jml_ph_neto_komersial, pu)
    X["gpm"] = np.where(lk, _bagi(pu - spt.hpp, pu), np.nan)
    X["dar"] = np.where(lk, _bagi(spt.total_utang, spt.total_aset), np.nan)
    X["atr"] = np.where(lk, _bagi(pu, spt.total_aset), np.nan)
    X["rasio_beban"] = np.where(lk, _bagi(spt.beban_usaha, pu), np.nan)
    X["rasio_fiskal_komersial"] = _bagi(spt.jml_ph_neto_fiskal, spt.jml_ph_neto_komersial)
    X["etr"] = _bagi(spt.jml_pph_terutang, spt.jml_ph_neto_komersial)
    X["pegawai"] = spt.jumlah_pegawai
    X["omzet_per_pegawai"] = _bagi(pu, spt.jumlah_pegawai)
    X["sektor"] = pd.to_numeric(spt.kd_klu_di_spt, errors="coerce")
    X["jenis_usaha_kosong"] = spt.jenis_usaha.isna().astype(int)
    # relative to the sector-year median; sector comes from the master file because the return code can be empty
    e = ent.dropna(subset=["npwp"]).drop_duplicates("npwp").set_index("npwp")
    klu = e.kd_klu
    sek = spt.npwp.map(klu)
    for c in ["npm", "gpm", "atr", "log_omzet"]:
        med = X.groupby([sek, X.tahun_pajak])[c].transform("median")
        X[f"{c}_rel_sektor"] = X[c] - med
    # previous year
    lag = X[K + ["omzet", "npm"]].copy()
    lag["tahun_pajak"] += 1
    X = X.merge(lag.rename(columns={"omzet": "omzet_lalu", "npm": "npm_lalu"}), on=K, how="left")
    X["ada_spt_tahun_lalu"] = np.where(X.tahun_pajak == X.tahun_pajak.min(), np.nan,
                                       X.omzet_lalu.notna().astype(float))
    X["tumbuh_omzet"] = _bagi(X.omzet - X.omzet_lalu, X.omzet_lalu.abs())
    X["beda_npm"] = X.npm - X.npm_lalu
    X = X.drop(columns=["omzet_lalu", "npm_lalu"])
    # master file
    tgl = pd.to_datetime(X.npwp.map(e.tgl_terdaftar), errors="coerce")
    X["umur_terdaftar"] = X.tahun_pajak - tgl.dt.year
    X["bentuk_cv"] = (X.npwp.map(e.regwp) == "BADAN-CV").astype(int)

    # ---- output and input invoices
    f = fak.copy()
    pkp_y = set(zip(spt.npwp, spt.tahun_pajak))
    f["pembeli_000"] = (f.npwp_pembeli == NPWP_KOSONG).astype(int)
    f["pembeli_pkp"] = [(b, y) in pkp_y for b, y in zip(f.npwp_pembeli, f.tahun_pajak)]
    g = f.groupby(["npwp_penjual", "tahun_pajak"])
    jual = pd.DataFrame({
        "dpp_keluar": g.jml_dpp.sum(),
        "n_pembeli": g.npwp_pembeli.nunique(),
        "n_baris_keluar": g.size(),
        "n_dok_keluar": g.jml_faktur.sum(),
        "porsi_pembeli_000": g.pembeli_000.mean(),
        "porsi_ke_pkp": g.pembeli_pkp.mean(),
        "dpp_maks_pasangan": f.groupby(["npwp_penjual", "tahun_pajak", "npwp_pembeli"]).jml_dpp.sum()
        .groupby(level=[0, 1]).max(),
    }).rename_axis(K).reset_index()
    g2 = f.groupby(["npwp_pembeli", "tahun_pajak"])
    beli = pd.DataFrame({"dpp_masuk": g2.jml_dpp.sum(), "n_penjual": g2.npwp_penjual.nunique()}) \
        .rename_axis(K).reset_index()
    X = X.merge(jual, on=K, how="left").merge(beli, on=K, how="left")
    for c in ["dpp_keluar", "n_pembeli", "n_baris_keluar", "n_dok_keluar", "dpp_masuk", "n_penjual"]:
        X[c] = X[c].fillna(0)
    X["konsentrasi_pembeli"] = _bagi(X.dpp_maks_pasangan, X.dpp_keluar)
    X = X.drop(columns=["dpp_maks_pasangan"])
    X["rasio_faktur_omzet"] = _bagi(X.dpp_keluar, X.omzet)
    X["rasio_masukan_hpp"] = _bagi(X.dpp_masuk, spt.set_index(K).hpp.reindex(
        pd.MultiIndex.from_frame(X[K])).to_numpy())

    # ---- export and import declarations
    pgb = pk.groupby(["npwp", "tahun_pajak", "sumber"]).nilai_dpp.agg(["sum", "size"]).unstack("sumber")
    pgb.columns = [f"{a}_{b}" for a, b in pgb.columns]
    pgb = pgb.reset_index()
    X = X.merge(pgb, on=K, how="left")
    for c in ["sum_PEB", "sum_PIB", "size_PEB", "size_PIB"]:
        if c not in X:
            X[c] = 0.0
        X[c] = X[c].fillna(0)
    X = X.rename(columns={"sum_PEB": "nilai_peb", "sum_PIB": "nilai_pib", "size_PEB": "n_peb",
                          "size_PIB": "n_pib"})
    X["rasio_peb_omzet"] = _bagi(X.nilai_peb, X.omzet)
    X["rasio_jejak_eksternal"] = _bagi(X.dpp_keluar + X.nilai_peb, X.omzet)
    X["jejak_tanpa_omzet"] = ((X.omzet <= 0) & (X.dpp_keluar + X.nilai_peb > 0)).astype(int)

    # ---- transactions (price)
    t = trx.copy()
    t["dev"] = 1 - _bagi(t.harga_satuan, t.harga_pembanding)
    gt = t.groupby(["npwp", "tahun_pajak"])
    tr = pd.DataFrame({
        "n_transaksi": gt.size(),
        "nilai_transaksi": gt.nilai_transaksi.sum(),
        "porsi_trx_berelasi": gt.pihak_berelasi.mean(),
    })
    rel_t = t[t.pihak_berelasi].groupby(["npwp", "tahun_pajak"]).dev
    tr["dev_harga_berelasi"] = rel_t.median()
    tr["dev_harga_berelasi_maks"] = rel_t.apply(lambda s: s.abs().max())
    tr["dev_harga_tak_berelasi"] = t[~t.pihak_berelasi].groupby(["npwp", "tahun_pajak"]).dev.median()
    tr = tr.rename_axis(K).reset_index()
    X = X.merge(tr, on=K, how="left")
    X["n_transaksi"] = X.n_transaksi.fillna(0)
    X["rasio_transaksi_omzet"] = _bagi(X.nilai_transaksi, X.omzet)
    tp = t[t.pihak_berelasi].groupby(["npwp_partner", "tahun_pajak"]).nilai_transaksi.sum()
    tp = tp.rename("beli_berelasi").rename_axis(K).reset_index()
    X = X.merge(tp, on=K, how="left")
    X["beli_berelasi"] = X.beli_berelasi.fillna(0)

    # ---- relationships (direct counts; network structure is in graph_features)
    r = rel.copy()
    r["id_asal"] = bersih_id(r.id_asal)
    r["id_tujuan"] = bersih_id(r.id_tujuan)
    hit = r.groupby(["id_tujuan", "tahun_pajak", "jenis_relasi"]).size().unstack(fill_value=0)
    hit = hit.rename(columns={"PENGURUS": "n_pengurus", "SAHAM": "n_pemegang_saham"})
    hit = hit[[c for c in ["n_pengurus", "n_pemegang_saham"] if c in hit]].rename_axis(K).reset_index()
    X = X.merge(hit, on=K, how="left")
    sah = r[r.jenis_relasi == "SAHAM"]
    sb = sah[sah.jenis_id_asal == "NPWP"].groupby(["id_tujuan", "tahun_pajak"]).size()
    X = X.merge(sb.rename("n_saham_dari_badan").rename_axis(K).reset_index(), on=K, how="left")
    ut = r[r.jenis_relasi == "UTANG"]
    deb = ut.groupby(["id_asal", "tahun_pajak"]).agg(n_utang=("id_tujuan", "size"),
                                                    nilai_utang_relasi=("nilai_utang", "sum"))
    kre = ut.groupby(["id_tujuan", "tahun_pajak"]).size().rename("n_piutang")
    hi = r[r.jenis_relasi == "HUB_ISTIMEWA"]
    hia = hi.groupby(["id_asal", "tahun_pajak"]).size().rename("n_hub_istimewa_keluar")
    hit2 = r[(r.jenis_relasi == "HUB_ISTIMEWA")].groupby(["id_tujuan", "tahun_pajak"]).size()
    for s_ in [deb.rename_axis(K).reset_index(), kre.rename_axis(K).reset_index(),
               hia.rename_axis(K).reset_index(),
               hit2.rename("n_hub_istimewa_masuk").rename_axis(K).reset_index()]:
        X = X.merge(s_, on=K, how="left")
    for c in ["n_pengurus", "n_pemegang_saham", "n_saham_dari_badan", "n_utang", "n_piutang",
              "n_hub_istimewa_keluar", "n_hub_istimewa_masuk", "nilai_utang_relasi"]:
        X[c] = X[c].fillna(0) if c in X else 0
    X["rasio_utang_relasi_omzet"] = _bagi(X.nilai_utang_relasi, X.omzet)
    # broken relationship references (partner is not a number, or is 000)
    cac = r[~angka_valid(r.id_tujuan)].groupby(["id_asal", "tahun_pajak"]).size()
    X = X.merge(cac.rename("n_rujukan_cacat").rename_axis(K).reset_index(), on=K, how="left")
    X["n_rujukan_cacat"] = X.n_rujukan_cacat.fillna(0)

    # ---- withholding slips
    p21 = b21.assign(npwp_pemotong=bersih_id(b21.npwp_pemotong)).groupby(
        ["npwp_pemotong", "tahun_pajak"]).agg(n_slip21=("no_bukti_potong", "size"),
                                              gaji_bupot21=("jml_dpp", "sum"),
                                              pph21=("jml_pph_dipotong", "sum"))
    X = X.merge(p21.rename_axis(K).reset_index(), on=K, how="left")
    b = b23.assign(npwp_pemotong=bersih_id(b23.npwp_pemotong), id_penerima=bersih_id(b23.id_penerima))
    b = b[b.jenis_pph.astype(str) == "23"]
    terima = b[b.kd_objek_pajak != "23-BUNGA"].groupby(["id_penerima", "tahun_pajak"]).jml_dpp.sum()
    potong = b.groupby(["npwp_pemotong", "tahun_pajak"]).jml_dpp.sum()
    X = X.merge(terima.rename("dpp23_diterima").rename_axis(K).reset_index(), on=K, how="left")
    X = X.merge(potong.rename("dpp23_dipotong").rename_axis(K).reset_index(), on=K, how="left")
    for c in ["n_slip21", "gaji_bupot21", "pph21", "dpp23_diterima", "dpp23_dipotong"]:
        X[c] = X[c].fillna(0)
    X["rasio_slip_pegawai"] = _bagi(X.n_slip21, X.pegawai)
    beban = spt.set_index(K).beban_usaha.reindex(pd.MultiIndex.from_frame(X[K])).to_numpy()
    X["rasio_gaji_beban"] = _bagi(X.gaji_bupot21, beban)
    X["rasio_pph23_omzet"] = _bagi(X.dpp23_diterima, X.omzet)

    # ---- policy threshold (T4 splits turnover below the threshold)
    thr = ambang_omzet(seed)
    X["rasio_omzet_ambang"] = X.omzet / thr
    X["di_pita_bawah_ambang"] = ((X.omzet >= 0.8 * thr) & (X.omzet < thr)).astype(int)
    return X.set_index(K).sort_index()
