"""e-Bupot (withholding slips for wage tax and articles 23/26).

Basis: paper draft [D] III-D ("withholding records") and Table VIII (e-Bupot: cross-check of income and withholding);
chapter IV [B4] tables 4.2 (volume), 4.3 (columns), 4.6 (broken NPWP). Every mechanism and value is a technical assumption [T];
rates follow the Income Tax Law [T-UU]. See rancangan_ebupot_v2.md.

Principles:
- Generated AFTER every other table is final (the return, final invoices, final relationships, third parties), with its own RNG
  substream (stage "ebupot"). No other table changes.
- It does not read ground truth, labels, or scenario metadata. Because it is built from invoices after injection, the e-Bupot pattern
  CAN correlate with T1-T4; that correlation is checked separately (uji_ebupot_label.py), not assumed to be zero.
- Article 23 withholding from invoices is derived from the final invoice (option E1): it is NOT an evidence channel independent of the invoice.
"""
import hashlib
import numpy as np
import pandas as pd

JT = 1e6


def _nomor(prefix, *keys):
    return prefix + hashlib.sha256("|".join(map(str, keys)).encode()).hexdigest()[:12]


def pph21_setahun(bruto, P):
    """A simplified year's wage withholding [T-UU]: the rate reference year is P['tahun_acuan_tarif'] (HPP Law, article 17),
    net = gross - occupational expense (5%, cap 6 million per year), taxable income = net - the standard personal exemption TK/0, progressive rates.
    Family status, pension contributions, and other rate rules are not applied.
"""
    bj = min(P["biaya_jabatan_persen"] * bruto, P["biaya_jabatan_maks_juta"] * JT)
    pkp = max(0.0, bruto - bj - P["ptkp_juta"] * JT)
    pajak, bawah = 0.0, 0.0
    for batas, tarif in P["lapisan_pasal17_juta"]:
        atas = float("inf") if batas is None else batas * JT
        if pkp > bawah:
            pajak += (min(pkp, atas) - bawah) * tarif
        bawah = atas
    return pajak


def bangkitkan(ctx):
    """ctx: a dict with CFG, YEARS, SPT (with _lk_ok), FAK (final invoices, entity_id), REL (final relationships), PK, ENT, LAT,
    SEKTOR, alive, actual_turnover, rng_k, u_k. Returns (bp21, bp23) in the audit version (keyed by entity_id).
"""
    C = ctx["CFG"]["ebupot"]; rng_k, u_k = ctx["rng_k"], ctx["u_k"]
    SPT, FAK, REL, PK, ENT, LAT, SEKTOR = (ctx[k] for k in ["SPT", "FAK", "REL", "PK", "ENT", "LAT", "SEKTOR"])
    jenis = ENT.set_index("entity_id").jenis_entitas
    P21, P23, P26, PB = C["pph21"], C["pph23"], C["pph26"], C["bunga"]

    # ---------------- wage withholding ----------------
    rows21 = []
    pengurus = REL[REL.jenis_relasi == "PENGURUS"]
    peng_by = pengurus.groupby(["entity_id_tujuan", "tahun_pajak"]).entity_id_asal.apply(lambda s: sorted(set(s))).to_dict()
    for r in SPT.sort_values(["entity_id", "tahun_pajak"]).rename(columns={"_lk_ok": "lk_ok"}).itertuples():
        n = int(r.jumlah_pegawai or 0)
        if n <= 0:
            continue
        e, y = r.entity_id, int(r.tahun_pajak)
        # a paid person-officer: the decision is stable per (employer, officer), not per year
        peng = [p for p in peng_by.get((e, y), []) if jenis.get(p) == "OP"
                and u_k("ebupot", "pph21_pengurus", e, p) < P21["p_pengurus_digaji"]][:n]
        n_ext = n - len(peng)
        penerima = [("INT", p) for p in peng] + [("EXT", j) for j in range(1, n_ext + 1)]   # the external slot is stable across years
        rg = rng_k("ebupot", "pph21", e, y)
        if bool(r.lk_ok) and (r.beban_usaha or 0) > 0:
            total = float(r.beban_usaha) * rg.uniform(*P21["porsi_beban_untuk_gaji"])
        elif (r.jml_pu or 0) > 0:
            total = float(r.jml_pu) * rg.uniform(*P21["porsi_omzet_untuk_gaji_jika_tanpa_lk"])
        else:
            total = n * P21["gaji_dasar_tahunan_juta"] * JT
        bagian = rg.dirichlet(np.full(n, P21["dirichlet_alpha"])) * total
        for (t, pid), bruto in zip(penerima, bagian):
            bruto = float(round(bruto))
            if t == "INT":
                ent_p, ext = pid, None
            else:
                ent_p, ext = None, f"PX{hashlib.sha256(f'{ctx['CFG']['seed_master']}|{e}|{pid}'.encode()).hexdigest()[:10]}"
            rows21.append(dict(no_bukti_potong=_nomor("BP21", ctx["CFG"]["seed_master"], e, t, pid, y), tahun_pajak=y,
                               masa_awal=1, masa_akhir=12, entity_id_pemotong=e, entity_id_penerima=ent_p,
                               id_penerima_eksternal=ext,
                               kd_objek_pajak=P21["kd_objek_pajak"], jml_dpp=bruto,
                               jml_pph_dipotong=float(round(pph21_setahun(bruto, P21)))))
    bp21 = pd.DataFrame(rows21)

    # ---------------- article 23 withholding from the final invoice (E1) ----------------
    sek = LAT.sektor_idx.map(lambda s: SEKTOR.nama_sektor[int(s)])
    rows23 = []
    F = FAK.copy()
    F["kemunculan"] = F.groupby(["entity_id_penjual", "entity_id_pembeli", "tahun_pajak", "masa_pajak"]).cumcount()
    tarif = P23["tarif"]
    aset = ctx.get("FAK_ASET")
    F["aset"] = aset if aset is not None else False
    for f in F.itertuples():
        if f.aset:            # a fixed-asset sale is a delivery of goods, not an article 23 object
            continue
        if jenis.get(f.entity_id_pembeli) != "BADAN":   # the article 23 withholder is a domestic company
            continue
        s_ = sek.get(f.entity_id_penjual)
        prof = P23["profil_penyerahan_per_sektor"].get(s_)
        if prof is None:
            continue
        kunci = (f.entity_id_penjual, f.entity_id_pembeli, f.tahun_pajak, f.masa_pajak, f.kemunculan)
        rr = rng_k("ebupot", "pph23_faktur", *kunci)
        u = rr.random(3)
        if u[0] >= prof["p_jasa_atau_sewa"]:
            continue                                     # delivery of goods: not an article 23 object
        jen = list(prof["komposisi_jenis"]); pr = np.array([prof["komposisi_jenis"][k] for k in jen], float)
        jn = jen[int(np.searchsorted(np.cumsum(pr / pr.sum()), u[1], side="right"))]
        if jn not in tarif:                              # construction services or land and building rent: final tax, not article 23
            continue
        if u[2] >= P23["p_dipotong"]:
            continue
        dpp = float(f.jml_dpp)
        rows23.append(dict(no_bukti_potong=_nomor("BP23", ctx["CFG"]["seed_master"], *kunci), tahun_pajak=int(f.tahun_pajak),
                           masa_pajak=int(f.masa_pajak), jenis_pph="23", entity_id_pemotong=f.entity_id_pembeli,
                           entity_id_penerima=f.entity_id_penjual, id_penerima_eksternal=None,
                           kd_objek_pajak=f"23-{jn.upper()}", jenis_penghasilan=jn, sumber="FAKTUR", tarif=tarif[jn],
                           jml_dpp=dpp, jml_pph_terutang=float(round(dpp * tarif[jn])),
                           _sumber_faktur="|".join(map(str, kunci))))

    # ---------------- article 23 on interest (final debt relationship) ----------------
    if PB["aktif"]:
        U_ = REL[(REL.jenis_relasi == "UTANG") & REL.bunga_utang_piutang.notna()]
        U_ = U_.assign(kemunculan=U_.groupby(["entity_id_asal", "entity_id_tujuan", "tahun_pajak"]).cumcount())
        for r in U_.itertuples():
            deb, kre = r.entity_id_asal, r.entity_id_tujuan
            if jenis.get(deb) != "BADAN" or jenis.get(kre) != "BADAN" or not (r.bunga_utang_piutang > 0):
                continue
            per = float(r.bunga_utang_piutang) / 12.0     # a year's interest is paid evenly across periods [T]
            for ms in range(1, 13):
                kunci = (deb, kre, r.tahun_pajak, ms, r.kemunculan)
                rows23.append(dict(no_bukti_potong=_nomor("BP23B", ctx["CFG"]["seed_master"], *kunci), tahun_pajak=int(r.tahun_pajak),
                                   masa_pajak=ms, jenis_pph="23", entity_id_pemotong=deb, entity_id_penerima=kre,
                                   id_penerima_eksternal=None, kd_objek_pajak="23-BUNGA", jenis_penghasilan="bunga",
                                   sumber="UTANG", tarif=PB["tarif"], jml_dpp=float(round(per)),
                                   jml_pph_terutang=float(round(round(per) * PB["tarif"])), _sumber_faktur=None))

    # ---------------- article 26 (importer to a foreign party) ----------------
    pib = PK[PK.sumber == "PIB"].groupby(["entity_id", "tahun_pajak"]).nilai_dpp.sum()
    for (e, y), tot in pib.items():
        if u_k("ebupot", "pph26", e, y) >= P26["p_importir_membayar_ke_luar_negeri"]:
            continue
        rr = rng_k("ebupot", "pph26_nilai", e, y)
        k = int(rr.integers(P26["slip_per_importir"][0], P26["slip_per_importir"][1] + 1))
        nilai = rr.dirichlet(np.full(k, 2.0)) * float(tot) * rr.uniform(*P26["porsi_terhadap_pib"])
        for i, v in enumerate(nilai):
            jn = str(rr.choice(list(P26["komposisi_jenis"]), p=list(P26["komposisi_jenis"].values())))
            asing = f"{rr.choice(P26['kode_negara'])}-{hashlib.sha256(f'{e}|{i}'.encode()).hexdigest()[:8].upper()}"
            ms = int(rr.integers(1, 13))
            rows23.append(dict(no_bukti_potong=_nomor("BP26", ctx["CFG"]["seed_master"], e, y, i), tahun_pajak=int(y),
                               masa_pajak=ms, jenis_pph="26", entity_id_pemotong=e, entity_id_penerima=None,
                               id_penerima_eksternal=asing, kd_objek_pajak=f"26-{jn.upper()}", jenis_penghasilan=jn,
                               sumber="PIB", tarif=P26["tarif"], jml_dpp=float(round(v)),
                               jml_pph_terutang=float(round(round(v) * P26["tarif"])), _sumber_faktur=None))
    bp23 = pd.DataFrame(rows23)
    bp21 = bp21.sort_values(["tahun_pajak", "entity_id_pemotong", "no_bukti_potong"]).reset_index(drop=True)
    bp23 = bp23.sort_values(["tahun_pajak", "masa_pajak", "entity_id_pemotong", "no_bukti_potong"]).reset_index(drop=True)
    return bp21, bp23


def opsi_b(bp21, bp23, vis, vis_type, ctx):
    """System-package version: the visible identity (NPWP/NIK), and the Table 4.6 NPWP defect [B4] on the reference column."""
    C = ctx["CFG"]["ebupot"]["cacat_npwp"]; u_k = ctx["u_k"]; seed = ctx["CFG"]["seed_master"]

    def ext_id(x, tipe):
        h = int(hashlib.sha256(f"{seed}|{x}".encode()).hexdigest(), 16)
        nik = str(h % 10**16).zfill(16)
        npwp = str((h // 10**16) % 10**15).zfill(15)
        return (npwp, "NPWP") if (h % 1000) / 1000 < ctx["CFG"]["ebupot"]["pph21"]["p_penerima_eksternal_punya_npwp"] else (nik, "NIK")

    # wage withholding
    b21 = pd.DataFrame(dict(no_bukti_potong=bp21.no_bukti_potong, tahun_pajak=bp21.tahun_pajak, masa_awal=bp21.masa_awal,
                            masa_akhir=bp21.masa_akhir, npwp_pemotong=bp21.entity_id_pemotong.map(vis)))
    idp, jen = [], []
    for e, x in zip(bp21.entity_id_penerima, bp21.id_penerima_eksternal):
        if isinstance(e, str):
            idp.append(vis[e]); jen.append(vis_type[e])
        else:
            a, b = ext_id(x, "OP"); idp.append(a); jen.append(b)
    b21["id_penerima"] = idp; b21["jenis_id_penerima"] = jen
    b21["kd_objek_pajak"] = bp21.kd_objek_pajak.values; b21["jml_dpp"] = bp21.jml_dpp.values
    b21["jml_pph_dipotong"] = bp21.jml_pph_dipotong.values
    u = np.array([u_k("ebupot", "cacat21", n) for n in b21.no_bukti_potong])
    m000 = u < C["pph21_penerima_000"]
    mnon = (u >= C["pph21_penerima_000"]) & (u < C["pph21_penerima_000"] + C["pph21_penerima_bukan_angka"])
    b21.loc[m000, "id_penerima"] = "000000000000000"
    b21.loc[mnon, "id_penerima"] = [f"NAMA PEGAWAI {int(x * 1e6) % 100000:05d}" for x in u[mnon]]

    # article 23/26 withholding
    b23 = pd.DataFrame(dict(no_bukti_potong=bp23.no_bukti_potong, tahun_pajak=bp23.tahun_pajak, masa_pajak=bp23.masa_pajak,
                            jenis_pph=bp23.jenis_pph))
    # Table 4.6: the article 23/26 withholder NPWP is 16 characters (an extra space) on every row
    b23["npwp_pemotong"] = bp23.entity_id_pemotong.map(vis) + C["pph23_akhiran_npwp"]
    idp, jen = [], []
    for e, x in zip(bp23.entity_id_penerima, bp23.id_penerima_eksternal):
        if isinstance(e, str):
            idp.append(vis[e]); jen.append(vis_type[e])
        else:
            idp.append(x); jen.append("ASING")
    b23["id_penerima"] = idp; b23["jenis_id_penerima"] = jen
    b23["kd_objek_pajak"] = bp23.kd_objek_pajak.values; b23["jml_dpp"] = bp23.jml_dpp.values
    b23["jml_pph_terutang"] = bp23.jml_pph_terutang.values
    u = np.array([u_k("ebupot", "cacat23", n) for n in b23.no_bukti_potong])
    dom = (b23.jenis_id_penerima != "ASING").values
    mnull = dom & (u < C["pph23_penerima_null"])
    m000 = dom & (u >= C["pph23_penerima_null"]) & (u < C["pph23_penerima_null"] + C["pph23_penerima_000"])
    a0 = C["pph23_penerima_null"] + C["pph23_penerima_000"]
    mnon = dom & (u >= a0) & (u < a0 + C["pph23_penerima_bukan_angka_domestik"])
    b23.loc[m000, "id_penerima"] = "000000000000000"
    b23.loc[mnon, "id_penerima"] = [f"PT REKANAN {int(x * 1e6) % 100000:05d}" for x in u[mnon]]
    b23["id_penerima"] = b23.id_penerima.astype(object)
    b23.loc[mnull, "id_penerima"] = None
    ok = b23.id_penerima.notna()
    b23.loc[ok, "id_penerima"] = b23.loc[ok, "id_penerima"].astype(str) + C["pph23_akhiran_npwp"]   # length is not 15 (Table 4.6)
    return b21, b23
