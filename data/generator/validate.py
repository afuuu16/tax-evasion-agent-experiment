"""Validation report for the synthetic data.
Part A = technical validation (financial consistency, scenarios, labels, relationships, package split, reproducibility).
Part B = characteristic validation against thesis chapter IV.
Usage: python validate.py output_dir
"""
import sys, os, json, glob
import numpy as np, pandas as pd, networkx as nx

OUT = sys.argv[1]
MG = os.path.join(OUT, "metadata_generator")
o = pd.read_pickle(os.path.join(MG, "_objek_validasi.pkl"))
cfg = json.load(open(os.path.join(MG, "config_used.json")))
SPT, FAK, REL, PK, TRX, GT, LAB, SCEN, ENT = (o[k] for k in ["SPT", "FAK", "REL", "PK", "TRX", "GT", "LAB", "SCEN", "ENT"])
SCEN = SCEN.rename(columns=lambda c: c.lstrip("_"))
YEARS = cfg["populasi"]["tahun_pajak"]
SPL = cfg["populasi"]["split"]
SPLIT = {y: k for k, ys in SPL.items() for y in ys}
TARIF = cfg["asumsi_generator"]["tarif_pph_badan"]
JT = 1e6
MET = {}
L = []
def h(t, lvl=2): L.append(f"\n{'#' * lvl} {t}\n")
def p(t=""): L.append(t)
def fmt(x, d=2):
    if x is None or (isinstance(x, float) and np.isnan(x)): return "—"
    return f"{x:,.{d}f}".replace(",", "X").replace(".", ",").replace("X", ".")
def ib(n): return f"{int(n):,}".replace(",", ".")
def ok(b): return "LULUS" if b else "**GAGAL**"
TEK = []  # technical-validation summary
def tek(nama, lulus, rincian):
    TEK.append((nama, lulus, rincian)); MET[f"teknis::{nama}"] = bool(lulus)

pkp_y = GT.groupby("tahun_pajak").size(); npkp = pkp_y.mean(); ny = len(YEARS)
pop = SPT.merge(GT[["entity_id", "tahun_pajak"]], on=["entity_id", "tahun_pajak"])

p("# Laporan Validasi Prototipe Generator Data Sintetis")
p(f"\nAcuan: the generator specification. Seed master {cfg['seed_master']}. "
  f"Populasi: {ib(cfg['populasi']['n_badan_pkp'])} Badan PKP awal × {ny} tahun = {ib(len(GT))} WP-tahun "
  f"(termasuk entitas baru, cangkang T1, dan pecahan T4). Split: train {SPL['train']}, val {SPL['val']}, test {SPL['test']}.")
p("\nHierarki sumber: draft paper menentukan definisi penelitian dan T1–T4; Bab IV menentukan karakteristik data; "
  "keputusan teknis lain bertanda [T].")

# ======================================================================
# A. TECHNICAL VALIDATION
# ======================================================================
h("A. Validasi teknis", 2)

# A1 financial statements
h("A1. Konsistensi laporan keuangan", 3)
lkm = SPT.total_aset > 0
v_id = ((SPT.jml_pu - SPT.hpp - SPT.beban_usaha - SPT.jml_ph_neto_komersial).abs() > 1.0) & lkm & (SPT.jml_pu > 0)
v_bal = ((SPT.total_aset - SPT.total_utang - SPT.ekuitas).abs() > 1.0) & lkm
v_pph = (SPT.jml_pph_terutang - SPT.jml_ph_neto_fiskal * TARIF).abs() > 1.0
v_neg = (SPT.hpp < -1) | (SPT.beban_usaha < -1)
trx_s = TRX.groupby(["entity_id", "tahun_pajak"]).nilai_transaksi.sum()
spt_i = SPT.set_index(["entity_id", "tahun_pajak"]).jml_pu
cmp_ = pd.concat([trx_s, spt_i.reindex(trx_s.index)], axis=1, keys=["trx", "pu"])
v_trx = cmp_.trx > cmp_.pu.clip(lower=0) + 1.0
p("| Pemeriksaan | Pelanggaran | Status |\n|---|---|---|")
for nama, v, n in [("Laba neto komersial = omzet − HPP − beban (LK lengkap, omzet > 0)", v_id, (lkm & (SPT.jml_pu > 0)).sum()),
                   ("Neraca: aset = utang + ekuitas", v_bal, lkm.sum()),
                   ("PPh terutang = tarif × laba neto fiskal", v_pph, len(SPT)),
                   ("HPP dan beban tidak negatif", v_neg, len(SPT)),
                   ("Total nilai `transaksi` penjual ≤ omzet dilaporkan", v_trx, len(cmp_))]:
    p(f"| {nama} | {ib(v.sum())} dari {ib(n)} | {ok(v.sum() == 0)} |")
    tek(nama, v.sum() == 0, f"{int(v.sum())} pelanggaran")

# A2 scenarios
h("A2. Mekanisme skenario T1–T4", 3)
gy = GT.groupby("tahun_pajak").true_evasion.agg(["sum", "count"])
p("| Tahun | Split | Positif | WP-tahun | Prevalensi | T1 | T2 | T3 | T4 |\n|---|---|---|---|---|---|---|---|---|")
for y, r_ in gy.iterrows():
    tc = GT[(GT.tahun_pajak == y) & (GT.true_evasion == 1)].tipologi.value_counts()
    p(f"| {y} | {SPLIT[y]} | {r_['sum']} | {ib(r_['count'])} | {fmt(r_['sum'] / r_['count'] * 100)}% | " + " | ".join(str(tc.get(t, 0)) for t in ["T1", "T2", "T3", "T4"]) + " |")
prev_ok = all(0.005 <= r_["sum"] / r_["count"] <= 0.02 for _, r_ in gy.iterrows())
tek("Prevalensi per tahun dalam 0,5%–2% (draft III-D)", prev_ok, "")
t4_nt = int(((GT.tipologi == "T4") & ~GT.tahun_pajak.isin(SPL["test"])).sum())
baru_bad = int(((GT.tipologi_baru_di_test == 1) & (GT.tipologi != "T4")).sum())
t13_tv = all(((GT.tahun_pajak == y) & (GT.tipologi == t)).sum() > 0 for y in SPL["train"] + SPL["val"] for t in ["T1", "T2", "T3"])
p(f"\n- T4 di train/val: {t4_nt} — {ok(t4_nt == 0)}\n- Penanda tipologi baru pada selain T4: {baru_bad} — {ok(baru_bad == 0)}\n- T1–T3 muncul di setiap tahun train/val: {ok(t13_tv)}")
tek("T4 tidak muncul di train/val", t4_nt == 0, f"{t4_nt}"); tek("T1–T3 muncul di train/val", t13_tv, "")

# T2
t2 = SCEN[SCEN.tipologi == "T2"]
p("\n**T2 — komponen omzet** (dari metadata internal, dibandingkan dengan SPT dan data eksternal aktual)\n")
p("| Skenario | Omzet sebenarnya | Dilaporkan (SPT) | Tersembunyi | Tersembunyi yang semula tercatat eksternal | Masih berjejak | Porsi berjejak (terukur) | Desain | Observabilitas |\n|---|---|---|---|---|---|---|---|---|")
bad_t2 = 0
if "omzet_dilaporkan" not in SCEN.columns:
    p("| (metadata komponen T2 tidak tersedia pada data ini) |||||||||"); t2 = t2.iloc[0:0]; bad_t2 = None
for r_ in t2.itertuples():
    rep = float(SPT.loc[(SPT.entity_id == r_.entitas) & (SPT.tahun_pajak == r_.tahun_pajak), "jml_pu"].iloc[0])
    good = abs(rep - r_.omzet_dilaporkan) < 1 and abs(r_.omzet_dilaporkan + r_.omzet_tersembunyi - r_.estimated_actual_turnover) < 1
    exp_lvl = {"OBSERVABLE": "OBSERVABLE", "PARTIAL": "PARTIAL", "NONE": "NONE"}[r_.desain_jejak]
    good &= exp_lvl == r_.observability_level
    bad_t2 += not good
    p(f"| {r_.scenario_id} | {fmt(r_.estimated_actual_turnover / JT, 0)} | {fmt(rep / JT, 0)} | {fmt(r_.omzet_tersembunyi / JT, 0)} | "
      f"{fmt(r_.tersembunyi_tercatat_eksternal / JT, 0)} | {fmt(r_.tersembunyi_berjejak / JT, 0)} | {fmt(r_.porsi_jejak_terukur, 3)} | {r_.desain_jejak} | {r_.observability_level} |")
p("\nNilai dalam juta rupiah. \"Masih berjejak\" = bagian omzet tersembunyi yang tetap muncul di faktur/PEB. Penjualan tersembunyi tanpa jejak "
  "direpresentasikan dengan menghapus baris faktur utuh (penjualan tanpa faktur), bukan mengecilkan semua faktur.")
tek("T2: dilaporkan + tersembunyi = omzet sebenarnya, dan observabilitas terukur = desain", bad_t2 == 0, f"{bad_t2} skenario tidak sesuai")

# T3
t3 = SCEN[SCEN.tipologi == "T3"]
p("\n**T3 — `actual_shifted_profit`**\n")
p("| Skenario | actual_shifted_profit | Turun di penjual | Naik di afiliasi (total) | Selisih | Observabilitas |\n|---|---|---|---|---|---|")
bad_t3 = 0
if "penjual_komersial" not in SCEN.columns:
    p("| (metadata actual_shifted_profit tidak tersedia pada data ini) ||||||"); t3 = t3.iloc[0:0]; bad_t3 = None
for r_ in t3.itertuples():
    sb, sa = json.loads(r_.penjual_komersial)
    rc = json.loads(r_.penerima_komersial)
    up = sum(a - b for b, a in rc.values())
    # also check that the current return values did not change after injection
    cur_s = float(SPT.loc[(SPT.entity_id == r_.entitas.split(";")[0]) & (SPT.tahun_pajak == r_.tahun_pajak), "jml_ph_neto_komersial"].iloc[0])
    cur_r = sum(float(SPT.loc[(SPT.entity_id == k) & (SPT.tahun_pajak == r_.tahun_pajak), "jml_ph_neto_komersial"].iloc[0]) - v[0] for k, v in rc.items())
    d1, d2 = sb - cur_s, cur_r
    diff = max(abs(d1 - r_.actual_shifted_profit), abs(d2 - r_.actual_shifted_profit))
    bad_t3 += diff > 1
    p(f"| {r_.scenario_id} | {fmt(r_.actual_shifted_profit / JT)} | {fmt(d1 / JT)} | {fmt(d2 / JT)} | {fmt(diff, 0)} | {r_.observability_level} |")
p("\nNilai dalam juta rupiah, dihitung dari SPT akhir. Afiliasi pembeli hanya dipilih jika laporan keuangannya lengkap dan HPP-nya cukup menampung penurunan biaya.")
tek("T3: penurunan laba penjual = kenaikan laba afiliasi = actual_shifted_profit", bad_t3 == 0, f"{bad_t3} skenario tidak sesuai")

# T4
t4 = SCEN[SCEN.tipologi == "T4"]
thr = o["thr_t4"]
p(f"\n**T4 — ambang dan total omzet grup** (ambang [T] = kuantil {cfg['skenario']['t4_ambang_kuantil']} omzet tahun pertama = Rp{fmt(thr / JT, 0)} juta; bukan ambang peraturan)\n")
p("| Skenario | Entitas | Omzet asal sebelum | Jumlah omzet grup sesudah | Omzet entitas terbesar | Semua < ambang | Total tetap | Desain hubungan | Observabilitas |\n|---|---|---|---|---|---|---|---|---|")
bad_t4 = 0
for r_ in t4.itertuples():
    ents = r_.entitas.split(";")
    pu = [float(SPT.loc[(SPT.entity_id == e) & (SPT.tahun_pajak == r_.tahun_pajak), "jml_pu"].iloc[0]) for e in ents]
    below = max(pu) < thr; same = abs(sum(pu) - r_.estimated_actual_turnover) < 1
    bad_t4 += not (below and same)
    p(f"| {r_.scenario_id} | {len(ents)} | {fmt(r_.estimated_actual_turnover / JT, 0)} | {fmt(sum(pu) / JT, 0)} | {fmt(max(pu) / JT, 0)} | {ok(below)} | {ok(same)} | {r_.desain_jejak} | {r_.observability_level} |")
tek("T4: semua entitas < ambang dan total omzet grup tetap", bad_t4 == 0 and len(t4) > 0, f"{bad_t4} skenario tidak sesuai dari {len(t4)}")

# design versus observability
p("\n**Desain skenario vs observabilitas terukur dari data** (per skenario)\n")
ct = pd.crosstab([SCEN.tipologi, SCEN.desain_jejak.astype(str)], SCEN.observability_level)
for c in ["OBSERVABLE", "PARTIAL", "NONE"]:
    if c not in ct.columns: ct[c] = 0
ct = ct[["OBSERVABLE", "PARTIAL", "NONE"]]
p("| Tipologi | Desain | OBSERVABLE | PARTIAL | NONE |\n|---|---|---|---|---|")
for (t, dsg), r_ in ct.iterrows():
    p(f"| {t} | {dsg} | " + " | ".join(str(v) for v in r_.values) + " |")
p("\nObservabilitas dihitung dari tabel input aktual: T1 dari graf faktur dan pengurus bersama; T2 dari jejak di faktur/PEB; "
  "T3 dari relasi tercatat dan deviasi harga; T4 dari graf relasi (pemilik/pengurus bersama, atau hanya KINSHIP).")

# A3 labels and the package (final option B)
h("A3. Label teramati, pemisahan paket, dan Opsi B", 3)
M = LAB.merge(GT, on=["entity_id", "tahun_pajak"])
for sp_ in ["train", "val", "test"]:
    mm = M[M.tahun_pajak.isin(SPL[sp_])]
    p(f"- {sp_}: label 1 = {int((mm.label_teramati == 1).sum())}, label 0 = {int((mm.label_teramati == 0).sum())} "
      f"(false negative {int(((mm.true_evasion == 1) & (mm.label_teramati == 0)).sum())}), kosong = {ib(mm.label_teramati.isna().sum())}; "
      f"positif sebenarnya {int(mm.true_evasion.sum())}, positif tidak ditandai {int(((mm.true_evasion == 1) & (mm.ditandai == 0)).sum())}.")
if cfg["audit"].get("seleksi"):
    p("\npenandaan memakai aturan atas data teramati (S1–S4, `seleksi_audit.py`) yang sama untuk semua WP-tahun; "
      "ground truth hanya dipakai sebagai hasil pemeriksaan. Bukan B1.\n")
else:
    p("\nPenandaan memakai `observability_level`, bukan aturan baseline B1. Ini pendekatan implementasi, tidak identik dengan mekanisme draft III-D (spesifikasi 5.4).\n")
import re
forbidden = {"true_evasion", "tipologi", "scenario_id", "peran", "evidence_ids", "injection_seed", "observability_level",
             "estimated_actual_turnover", "economic_group_id", "grup_usaha", "ukuran", "sektor", "porsi_berfaktur", "posisi_rantai",
             "_sintetis", "_berelasi_asli", "_lk_ok", "_sektor", "_hapus", "actual_shifted_profit"}
EID = re.compile(r"^E(\d{7}|S\d{5}[BO]\d{2})$")   # rev 6.1: includes injected entity ids
SID = re.compile(r"S\d{5}")                        # scenario_id anywhere in a value
SEMUA_EID = set(ENT.entity_id.astype(str))          # an exact entity_id value
SEMUA_SID = set(o["SCEN"].scenario_id.astype(str))
rows_chk = []
for f in sorted(glob.glob(os.path.join(OUT, "paket_sistem", "**", "*.csv"), recursive=True)):
    rel = os.path.relpath(f, OUT)
    df = pd.read_csv(f, dtype=str, low_memory=False)
    cols = set(df.columns)
    hit = (cols & forbidden) | {c for c in cols if "entity_id" in c}
    if "input" in rel: hit |= cols & {"label_teramati", "ditandai", "diperiksa"}
    eid_vals = int(sum((df[c].astype(str).str.match(EID) | df[c].astype(str).isin(SEMUA_EID)).sum() for c in df.columns))
    sid_vals = int(sum(df[c].astype(str).str.contains(SID).sum() for c in df.columns if df[c].astype(str).isin(SEMUA_SID).any()
                       or df[c].astype(str).str.contains(SID).any()))
    test_rows = int(df.tahun_pajak.astype(int).isin(SPL["test"]).sum()) if ("label_" in rel and "tahun_pajak" in cols) else 0
    rows_chk.append((rel, sorted(hit), eid_vals + sid_vals, test_rows))
other_pk = [d for d in os.listdir(OUT) if d.startswith("paket_sistem") and d != "paket_sistem"]
p("| File di `paket_sistem/` | Kolom terlarang | Nilai berbentuk `entity_id` atau `scenario_id` | Baris label tahun test |\n|---|---|---|---|")
for rel, hit, ev, tr in rows_chk:
    p(f"| `{rel}` | {', '.join(hit) if hit else '—'} | {ev} | {tr if 'label_' in rel else '—'} |")
no_leak = all(not hit and ev == 0 and tr == 0 for _, hit, ev, tr in rows_chk) and not other_pk
p(f"\nPaket sistem lain (mis. Opsi A): {', '.join(other_pk) if other_pk else 'tidak ada'}.")
ev_files = sorted(os.path.relpath(f, OUT) for f in glob.glob(os.path.join(OUT, "paket_evaluator", "*")))
p(f"Isi `paket_evaluator/`: {', '.join(f'`{f}`' for f in ev_files)}. Graf referensi berbasis `entity_id` hanya di `metadata_generator/audit_entity_id/`.")
tek("Opsi B: tidak ada entity_id (kolom maupun nilai), ground truth, metadata, atau label test di paket sistem", no_leak, "")

# audit metadata is not a feature, and the mark can be recomputed from the system package alone
if cfg["audit"].get("seleksi"):
    import seleksi_audit as _sa
    kol_lab = {c for f in glob.glob(os.path.join(OUT, "paket_sistem", "label_*", "*.csv")) for c in pd.read_csv(f, nrows=0).columns}
    tek("label paket sistem hanya npwp, tahun_pajak, label_teramati (tanpa ditandai/diperiksa/alasan)",
        kol_lab == {"npwp", "tahun_pajak", "label_teramati"}, f"kolom: {sorted(kol_lab)}")
    LG = pd.read_csv(os.path.join(MG, "log_audit.csv"), dtype={"npwp": str})
    _i = os.path.join(OUT, "paket_sistem", "input")
    _spt = pd.read_csv(f"{_i}/spt_tahunan.csv", dtype={"npwp": str})
    _fak = pd.read_csv(f"{_i}/faktur.csv", dtype={"npwp_penjual": str, "npwp_pembeli": str})
    _rel = pd.read_csv(f"{_i}/relasi.csv", dtype={"id_asal": str, "id_tujuan": str})
    _pk = pd.read_csv(f"{_i}/pihak_ketiga.csv", dtype={"npwp": str})
    _trx = pd.read_csv(f"{_i}/transaksi.csv", dtype={"npwp": str, "npwp_partner": str})
    _sig = _sa.hitung_sinyal(LG[["npwp", "tahun_pajak"]], _spt, _fak, _rel, _pk, _trx, o["thr_t4"], cfg["audit"]["seleksi"])
    beda_s = int((_sig[["s1", "s2", "s3", "s4"]].values != LG[["s1", "s2", "s3", "s4"]].values).any(axis=1).sum())
    _t, _, _ = _sa.pilih_ditandai(_sig, LG.u0, cfg["audit"]["seleksi"]["porsi_kapasitas"])
    beda_t = int((_t.values != LG.ditandai.values).sum())
    tek("sinyal S1–S4 dan `ditandai` terhitung ulang dari paket sistem + u0", beda_s == 0 and beda_t == 0,
        f"beda sinyal {beda_s}, beda ditandai {beda_t} dari {len(LG)}")
    kap = LG.groupby("tahun_pajak").ditandai.sum().to_dict()
    p(f"\n**Seleksi audit **: ditandai per tahun {kap}; kandidat (skor >= 1) {LG[LG.skor >= 1].groupby('tahun_pajak').size().to_dict()}.\n")

# option B identity: can the system resolve it?
SB_ = os.path.join(OUT, "paket_sistem", "input")
entB = pd.read_csv(os.path.join(SB_, "entitas.csv"), dtype=str)
known = set(entB.npwp.dropna()) | set(entB.nik.dropna())
fakB = pd.read_csv(os.path.join(SB_, "faktur.csv"), dtype=str)
relB = pd.read_csv(os.path.join(SB_, "relasi.csv"), dtype=str)
r_pj = fakB.npwp_penjual.isin(known).mean(); r_pb = fakB.npwp_pembeli.isin(known).mean()
r_ra = relB.id_asal.isin(known).mean(); r_rt = relB.id_tujuan.isin(known).mean()
op_nik = ((ENT.jenis_entitas == "OP") & ENT.npwp.isna()).sum()
p("\n**Identitas di paket sistem (Opsi B)** — porsi rujukan yang langsung cocok dengan `entitas.npwp` atau `entitas.nik`:\n")
p(f"| Kolom | Cocok langsung |\n|---|---|\n| `faktur.npwp_penjual` | {fmt(r_pj * 100, 2)}% |\n| `faktur.npwp_pembeli` | {fmt(r_pb * 100, 2)}% |\n| `relasi.id_asal` | {fmt(r_ra * 100, 2)}% |\n| `relasi.id_tujuan` | {fmt(r_rt * 100, 2)}% |")
p(f"\nSisanya adalah cacat rujukan meniru Tabel 4.6 (NPWP `000…`, partner bukan angka) yang harus ditangani sistem lewat harmonisasi. "
  f"{ib(op_nik)} OP tidak punya NPWP dan hanya dikenali lewat NIK; rujukan ke OP tersebut memakai NIK dengan kolom `jenis_id_*` = NIK.")
tek("Rujukan penjual faktur selalu dapat diresolusi (NPWP penjual tidak diberi cacat, sesuai Tabel 4.6)", r_pj == 1.0, f"{r_pj:.4f}")

# evaluator mapping
evm = os.path.join(OUT, "uji_pemetaan_evaluator.json")
if os.path.exists(evm):
    E_ = json.load(open(evm))
    p(f"\n**Pemetaan evaluator.** Prediksi contoh dari sistem (kunci NPWP/NIK + tahun, tanpa `entity_id`) dipetakan evaluator ke `entity_id`: "
      f"{E_['terpetakan']} dari {E_['baris_prediksi']} baris terpetakan; {E_['cocok_ground_truth']} cocok ke ground truth. "
      f"Identitas ambigu (satu NPWP/NIK ke lebih dari satu entity_id): {E_['ambigu']}.")
    tek("Evaluator dapat memetakan prediksi berkunci NPWP/NIK ke entity_id", E_["terpetakan"] == E_["baris_prediksi"] and E_["ambigu"] == 0, "")

# A4 relationships
h("A4. Integritas relasi", 3)
ids = set(ENT.entity_id)
miss_f = (~FAK.entity_id_penjual.isin(ids) | ~FAK.entity_id_pembeli.isin(ids)).sum()
miss_r = (~REL.entity_id_asal.isin(ids) | ~REL.entity_id_tujuan.isin(ids)).sum()
miss_t = (~TRX.entity_id.isin(ids) | ~TRX.entity_id_partner.isin(ids)).sum()
jt = ENT.set_index("entity_id").jenis_entitas
kel = REL[REL.jenis_relasi == "KELUARGA"]
kin_bad = ((kel.entity_id_asal.map(jt) != "OP") | (kel.entity_id_tujuan.map(jt) != "OP")).sum()
seller_bad = (~FAK.entity_id_penjual.map(ENT.set_index("entity_id").status_pkp).astype(bool)).sum()
p("| Pemeriksaan | Pelanggaran | Status |\n|---|---|---|")
for nama, v in [("Ujung faktur ada di `entitas`", miss_f), ("Ujung relasi ada di `entitas`", miss_r), ("Ujung transaksi ada di `entitas`", miss_t),
                ("KELUARGA hanya antar OP", kin_bad), ("Penjual di faktur berstatus PKP", seller_bad)]:
    p(f"| {nama} | {ib(v)} | {ok(v == 0)} |"); tek(nama, v == 0, f"{int(v)}")

# A5 reproducibility
h("A5. Reproduktibilitas dan uji mode T4", 3)
uji = os.path.join(OUT, "uji_hasil.json")
if os.path.exists(uji):
    U = json.load(open(uji))
    p(f"- Dua run dengan seed sama dan `PYTHONHASHSEED` berbeda: {U['reproduksi']['file_sama']} dari {U['reproduksi']['file_total']} file identik — {ok(U['reproduksi']['file_sama'] == U['reproduksi']['file_total'])}")
    tek("Reproduktibilitas", U['reproduksi']['file_sama'] == U['reproduksi']['file_total'], "")
    p("\n| Mode T4 (dipaksa) | Skenario | Observabilitas terukur | Semua entitas < ambang | Total omzet tetap |\n|---|---|---|---|---|")
    for m, r_ in U["mode_t4"].items():
        p(f"| {m} | {r_['n']} | {r_['observability']} | {r_['bawah_ambang']} dari {r_['n']} | {r_['total_tetap']} dari {r_['n']} |")
else:
    p("Belum dijalankan (`uji.py`).")

# A4b F-1 / F-2
h("A4b. Integritas temporal faktur (F-1) dan faktur melebihi omzet dilaporkan (F-2)", 3)
_pkp = ENT.set_index("entity_id").status_pkp
_alive = set(zip(GT.entity_id, GT.tahun_pajak))
_pb_mati = (FAK.entity_id_pembeli.map(_pkp) == True) & ~pd.Series([(b, y) in _alive for b, y in zip(FAK.entity_id_pembeli, FAK.tahun_pajak)], index=FAK.index)
_pj_mati = ~pd.Series([(b, y) in _alive for b, y in zip(FAK.entity_id_penjual, FAK.tahun_pajak)], index=FAK.index)
p("| Tahun | Baris faktur | Pembeli Badan PKP tidak hidup | Penjual tidak hidup |\n|---|---|---|---|")
for y_ in sorted(FAK.tahun_pajak.unique()):
    m_ = FAK.tahun_pajak == y_
    p(f"| {y_} | {ib(int(m_.sum()))} | {ib(int((_pb_mati & m_).sum()))} | {ib(int((_pj_mati & m_).sum()))} |")
tek("F-1: tidak ada faktur dengan pembeli Badan PKP yang tidak hidup pada tahun faktur (semua tahun)", int(_pb_mati.sum()) == 0, f"{int(_pb_mati.sum())}")
tek("F-1: tidak ada faktur dengan penjual yang tidak hidup pada tahun faktur", int(_pj_mati.sum()) == 0, f"{int(_pj_mati.sum())}")
MET["faktur_pembeli_pkp_tidak_hidup"] = float(_pb_mati.sum())
_fa = o.get("FAK_ASET")
_n_aset = int(np.sum(_fa)) if _fa is not None else 0
_fj = FAK.groupby(["entity_id_penjual", "tahun_pajak"]).jml_dpp.sum()
_gk = GT.merge(SPT[["entity_id", "tahun_pajak", "jml_pu"]], on=["entity_id", "tahun_pajak"])
_gk["fj"] = [_fj.get((e, y), 0.0) for e, y in zip(_gk.entity_id, _gk.tahun_pajak)]
_gk["lebih"] = _gk.fj > _gk.jml_pu.clip(lower=0)
_gk["kel"] = np.where(_gk.true_evasion == 1, _gk.tipologi, "NEGATIF")
_tab = _gk.groupby("kel").agg(n=("lebih", "size"), lebih=("lebih", "sum"))
p(f"\nFaktur penjualan aset tetap (F-2, [T]): {ib(_n_aset)} baris. WP-tahun dengan total DPP faktur penjualan > omzet dilaporkan:\n")
p("| Kelompok | WP-tahun | Faktur > omzet dilaporkan | Proporsi |\n|---|---|---|---|")
for k_, r_ in _tab.iterrows():
    p(f"| {k_} | {ib(int(r_.n))} | {ib(int(r_.lebih))} | {fmt(r_.lebih / r_.n * 100, 2)}% |")
_eks = int(_tab.loc["NEGATIF", "lebih"]) if "NEGATIF" in _tab.index else 0
tek("F-2: kondisi faktur > omzet dilaporkan tidak eksklusif T1 (ada WP-tahun negatif)", _eks > 0, f"{_eks}")
MET["f2_negatif_lebih"] = float(_eks); MET["f2_t1_lebih"] = float(_tab.loc["T1", "lebih"]) if "T1" in _tab.index else 0.0

# A6 e-Bupot
BP21, BP23 = o.get("BP21"), o.get("BP23")
if BP21 is not None and BP23 is not None:
    h("A6. e-Bupot (PPh 21, PPh 23/26)", 3)
    p("Dibangkitkan sesudah semua tabel lain final, dari SPT, faktur, relasi, dan PIB akhir; mekanisme dan nilai [T], tarif [T-UU]. "
      "PPh 23 dari faktur adalah turunan faktur akhir (opsi E1), **bukan kanal bukti independen dari faktur**. "
      "Rekonsiliasi kredit pajak PPh 23 di SPT belum dapat dilakukan karena SPT sintetis tidak memuat kolom kredit pajak (keputusan E-5).\n")
    entj = ENT.set_index("entity_id").jenis_entitas
    sptk = SPT.set_index(["entity_id", "tahun_pajak"])
    alive_ey = set(zip(GT.entity_id, GT.tahun_pajak))
    hasil6 = []
    def cek6(nama, n_lang, total, ket=""):
        hasil6.append((nama, n_lang, total, ket)); tek("e-Bupot: " + nama, n_lang == 0, f"{n_lang}/{total}")
    cek6("C1 `no_bukti_potong` unik (PPh 21)", int(BP21.no_bukti_potong.duplicated().sum()), len(BP21))
    cek6("C1 `no_bukti_potong` unik (PPh 23/26)", int(BP23.no_bukti_potong.duplicated().sum()), len(BP23))
    pkpj = ENT.set_index("entity_id").status_pkp
    for nm, d in [("PPh 21", BP21), ("PPh 23/26", BP23)]:
        bad = ~d.entity_id_pemotong.map(entj).eq("BADAN")
        cek6(f"C2 pemotong adalah Badan di `entitas` ({nm})", int(bad.sum()), len(d))
    bad21 = ~pd.Series([(e, y) in alive_ey for e, y in zip(BP21.entity_id_pemotong, BP21.tahun_pajak)], index=BP21.index)
    cek6("C2 pemotong PPh 21 = Badan PKP hidup dengan SPT tahun itu", int(bad21.sum()), len(BP21))
    mati23 = (BP23.entity_id_pemotong.map(pkpj) == True) & ~pd.Series([(e, y) in alive_ey for e, y in zip(BP23.entity_id_pemotong, BP23.tahun_pajak)], index=BP23.index)
    F_mati = (FAK.entity_id_pembeli.map(pkpj) == True) & ~pd.Series([(b, y) in alive_ey for b, y in zip(FAK.entity_id_pembeli, FAK.tahun_pajak)], index=FAK.index)
    cek6("C2 pemotong PKP PPh 23/26 hidup pada tahun slip (mengikuti F-1 di faktur)", int(mati23.sum()), len(BP23))
    MET["faktur_pembeli_pkp_tidak_hidup"] = float(F_mati.sum())
    b21_int = BP21.entity_id_penerima.notna()
    bad = (b21_int & ~BP21.entity_id_penerima.map(entj).eq("OP")) | (~b21_int & BP21.id_penerima_eksternal.isna())
    cek6("C3 penerima PPh 21: OP di `entitas` atau eksternal bertanda", int(bad.sum()), len(BP21))
    p23 = BP23.jenis_pph.astype(str) == "23"
    bad = (p23 & ~BP23.entity_id_penerima.map(entj).eq("BADAN")) | (~p23 & BP23.entity_id_penerima.notna())
    cek6("C3 penerima PPh 23 Badan di `entitas`; PPh 26 selalu eksternal", int(bad.sum()), len(BP23))
    nrec = BP21.assign(k=BP21.entity_id_penerima.fillna(BP21.id_penerima_eksternal)).groupby(["entity_id_pemotong", "tahun_pajak"]).k.nunique()
    peg = sptk.jumlah_pegawai
    peg_pos = peg[peg > 0]
    bad = sum(1 for k, v in peg_pos.items() if nrec.get(k, 0) != v) + sum(1 for k in nrec.index if k not in peg_pos.index)
    cek6("C4 penerima unik PPh 21 per pemotong-tahun = `jumlah_pegawai` SPT", int(bad), int(len(peg_pos)))
    tot21 = BP21.groupby(["entity_id_pemotong", "tahun_pajak"]).jml_dpp.sum()
    # C5 compares the invoice base with the expense read from e-Bupot (the return after round(0)), not the raw expense in the pickle.
    beban_c5 = sptk.beban_usaha.round(0)
    lk = sptk._lk_ok & (beban_c5 > 0)
    bad = sum(1 for k, v in tot21.items() if bool(lk.get(k, False)) and v > float(beban_c5.get(k)) + 1)
    cek6("C5 Σ DPP PPh 21 ≤ `beban_usaha` (LK lengkap)", int(bad), int(sum(1 for k in tot21.index if bool(lk.get(k, False)))))
    fk = BP23[BP23.sumber == "FAKTUR"]
    F_ = FAK.assign(k=FAK.groupby(["entity_id_penjual", "entity_id_pembeli", "tahun_pajak", "masa_pajak"]).cumcount())
    kunci_f = {f"{a}|{b}|{y}|{m}|{k}": d for a, b, y, m, k, d in zip(F_.entity_id_penjual, F_.entity_id_pembeli, F_.tahun_pajak, F_.masa_pajak, F_.k, F_.jml_dpp)}
    bad = 0
    for sf, pem, pen, dpp in zip(fk._sumber_faktur, fk.entity_id_pemotong, fk.entity_id_penerima, fk.jml_dpp):
        a_, b_ = sf.split("|")[:2]
        if sf not in kunci_f or abs(kunci_f[sf] - dpp) > 0.5 or pem != b_ or pen != a_: bad += 1
    cek6("C6 slip PPh 23 dari faktur menunjuk baris faktur akhir (DPP sama; pemotong = pembeli; penerima = penjual)", bad, len(fk))
    # C7: only slips from sales invoices; true turnover = reported + the hidden T2 part (validation metadata)
    S_ = o["SCEN"]
    tersembunyi = {}
    kol_t = "_omzet_tersembunyi" if "_omzet_tersembunyi" in S_.columns else "omzet_tersembunyi"
    t2_ = S_[S_.tipologi == "T2"]
    for ent_, th_, v_ in zip(t2_.entitas, t2_.tahun_pajak, t2_[kol_t]):
        tersembunyi[(ent_.split(";")[0], int(th_))] = float(v_ or 0)
    rec = fk.groupby(["entity_id_penerima", "tahun_pajak"]).jml_dpp.sum()
    gtt = GT.set_index(["entity_id", "tahun_pajak"]).tipologi
    lebih = [k for k, v in rec.items() if v > max(float(sptk.jml_pu.get(k, 0) or 0), 0) + tersembunyi.get(k, 0) + 1]
    tip_lebih = pd.Series([gtt.get(k, "NONE") for k in lebih]).value_counts().to_dict()
    bukan_t1 = [k for k in lebih if gtt.get(k, "NONE") != "T1"]
    cek6("C7 Σ DPP PPh 23 dari faktur ≤ omzet sebenarnya penerima (kecuali faktur fiktif T1)", len(bukan_t1), len(rec),
         f"melebihi: {tip_lebih or 'tidak ada'}; T1 = faktur fiktif antar cangkang, bukan penghasilan nyata")
    tar = BP23.jml_pph_terutang - (BP23.jml_dpp * BP23.tarif).round()
    cek6("C8 PPh 23/26 = tarif × DPP (pembulatan rupiah)", int((tar.abs() > 1).sum()), len(BP23))
    from ebupot import pph21_setahun
    P21 = cfg["ebupot"]["pph21"]
    d21 = BP21.jml_pph_dipotong - BP21.jml_dpp.map(lambda v: round(pph21_setahun(v, P21)))
    cek6("C8 PPh 21 = tarif Pasal 17 disederhanakan atas DPP", int((d21.abs() > 1).sum()), len(BP21))
    th = set(cfg["populasi"]["tahun_pajak"])
    cek6("C11 tahun slip dalam tahun prototipe (split sama dengan tabel lain)", int((~BP21.tahun_pajak.isin(th)).sum() + (~BP23.tahun_pajak.isin(th)).sum()), len(BP21) + len(BP23))
    p("| Aturan | Pelanggaran | Diperiksa | Keterangan |\n|---|---|---|---|")
    for nm, n_, t_, k_ in hasil6:
        p(f"| {nm} | {ib(n_)} | {ib(t_)} | {k_} |")
    # indicators (not equivalent; not a calibration target)
    ny_ = len(cfg["populasi"]["tahun_pajak"])
    b21B = pd.read_csv(os.path.join(OUT, "paket_sistem", "input", "bupot_pph21.csv"), dtype=str)
    b23B = pd.read_csv(os.path.join(OUT, "paket_sistem", "input", "bupot_pph23_26.csv"), dtype=str)
    nondig = lambda s: s.notna() & s.astype(str).str.strip().str.contains(r"[^0-9]", regex=True)
    p("\n**Indikator volume dan kualitas (tidak setara; bukan target kalibrasi):**\n")
    p("| Indikator | Bab IV [B4] | Sintetis |\n|---|---|---|")
    p(f"| Baris PPh 21 ÷ Badan PKP (per tahun) | {fmt(6312799 / 387216, 1)} | {fmt(len(BP21) / len(GT), 1)} |")
    pem23 = BP23.groupby("tahun_pajak").entity_id_pemotong.nunique().sum()
    p(f"| Baris PPh 23/26 per pemotong (per tahun) | {fmt(5648933 / 178720, 1)} | {fmt(len(BP23) / max(pem23, 1), 1)} |")
    p(f"| PPh 21: `id_penerima` `000…` (%) | {fmt(1865 / 6312799 * 100, 3)} | {fmt((b21B.id_penerima == '000000000000000').mean() * 100, 3)} |")
    p(f"| PPh 21: `id_penerima` bukan angka (%) | {fmt(15420 / 6312799 * 100, 3)} | {fmt(nondig(b21B.id_penerima).mean() * 100, 3)} |")
    p(f"| PPh 23/26: `npwp_pemotong` panjang ≠ 15 (%) | 100,000 | {fmt((b23B.npwp_pemotong.str.len() != 15).mean() * 100, 3)} |")
    p(f"| PPh 23/26: `id_penerima` null (%) | {fmt(22 / 5648933 * 100, 4)} | {fmt(b23B.id_penerima.isna().mean() * 100, 4)} |")
    p(f"| PPh 23/26: `id_penerima` `000…` (%) | {fmt(14867 / 5648933 * 100, 3)} | {fmt((b23B.id_penerima.str.strip() == '000000000000000').mean() * 100, 3)} |")
    p(f"| PPh 23/26: `id_penerima` bukan angka (%, termasuk PPh 26 asing) | {fmt(66971 / 5648933 * 100, 3)} | {fmt(nondig(b23B.id_penerima).mean() * 100, 3)} |")
    p(f"| Komposisi slip PPh 23/26 | gabungan, tidak dirinci | " + "; ".join(f"{k}: {v}" for k, v in BP23.groupby(['jenis_pph', 'sumber']).size().items()) + " |")
    MET["ebupot_baris_pph21"] = float(len(BP21)); MET["ebupot_baris_pph23_26"] = float(len(BP23))

h("Ringkasan validasi teknis", 3)
p("| Pemeriksaan | Status |\n|---|---|")
for nama, lulus, rinci in TEK:
    p(f"| {nama} | {ok(lulus)} |")

# ======================================================================
# B. CHAPTER IV CHARACTERISTIC VALIDATION
# ======================================================================
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from karakteristik import ukur, status, TOL
from pola_afiliasi import DEFINISI
h("B. Validasi karakteristik terhadap Bab IV", 2)
p("**Ambang penerimaan [T]** (kriteria teknis, bukan angka dari Bab IV; berbeda per jenis ukuran):\n")
p("| Jenis | Ambang |\n|---|---|")
for k, (_, _, txt) in TOL.items():
    p(f"| {k} | {txt} |")
p("\n**Kesetaraan populasi.** *Setara*: Tabel 4.9, 4.10, 4.14, 4.18 (dihitung atas 387.216 Badan PKP). *Tidak setara*: Tabel 4.2, 4.4–4.8 "
  "(seluruh WP di tabel sumber atau seluruh node graf) — hasilnya dibaca sebagai indikasi bentuk dan tidak dipaksakan. "
  "*Tidak dapat dibandingkan*: Tabel 4.11 (skala graf) dan 4.12 (rumus tidak dirinci).\n")
cur = ukur(o, cfg)
from galat_bootstrap import hitung_galat
GAL = hitung_galat(o, cfg, cur, B=200, seed=0)   # R3
prev = {}
if len(sys.argv) > 2 and os.path.exists(sys.argv[2]):
    o3 = pd.read_pickle(sys.argv[2]); cfg3 = json.load(open(sys.argv[3])) if len(sys.argv) > 3 else cfg
    prev = {m["id"]: m["nilai"] for m in ukur(o3, cfg3)}
stab = {}
sp = os.path.join(OUT, "stabilitas_seed.json")
if os.path.exists(sp):
    stab = json.load(open(sp))
PENJ = {
    "pkp_faktur_baris": "Keputusan K1: Tabel 4.8 dan 4.9 dipertahankan sebagai dua target terpisah. Angka ini turunan (total Tabel 4.2/4.8 ÷ 387.216), bukan statistik Bab IV; denominator Tabel 4.8 (graf 3.256.304 node) berbeda dengan Tabel 4.9. Generator dikalibrasi ke Tabel 4.9 (setara). Lihat pemeriksaan denominator K1.",
    "pkp_buyfrom": "Sama (K1).",
    "jml_ph_neto_komersial": "Keterbatasan (diagnosis r6): Tabel 4.5 dihitung per baris Lampiran I SPT (1.454.644 baris, 548.566 WP), bukan per Badan PKP. Bahkan korelasi laba–ukuran maksimum tidak mencapai Q2; korelasi sedang akan merusak PPh Q3. Rasio NPM (Tabel 4.18, setara) lolos. Tidak dipaksakan.",
    "jml_ph_neto_fiskal": "Mengikuti laba komersial; Q2 = 0 sesuai.",
    "jml_pph_terutang": "Mengikuti laba fiskal (tarif 22% [T]).",
    "peb": "Ditunda (R4): porsi PEB terhadap omzet eksportir [T] rendah dibanding rasio agregat Tabel 4.4; Q1 dipengaruhi galat sampling (±58 eksportir).",
    "pib": "Ditunda (R5): sebaran nilai antar baris PIB per importir; dievaluasi setelah baseline revisi 6.",
    "dpp": "Sangat bergantung seed pada skala prototipe.",
    "der": "Target DER Bab IV tidak konsisten dengan DAR; tidak dipaksakan (arahan).",
    "gpm": "Bergantung seed (sebaran sektor).", "npm": "", "dar": "",
    "louvain_top": "", "etr_z": "",
    "ptt_kinship_00_b": "Keputusan K2: keterbatasan sementara. Tabel 4.13 memberi deskripsi identik untuk _a dan _b, sedangkan Tabel 4.14 memberi statistik berbeda; definisi [T] tidak dibedakan lebih jauh tanpa query asli. Pola belum dapat direproduksi secara tepat.",
    "ptt_debt_00_a": "Keputusan K3: satuan hitung tetap jumlah pihak lain berbeda. Rata-rata Bab IV (0,18) melebihi jumlah HAVE_DEBT_TO per Badan PKP (0,116), sehingga ada perbedaan definisi atau denominator yang belum terjelaskan. Keterbatasan.",
    "ptt_debt_00_b": "Keputusan K3 (sama).",
    "ptt_circle_00_a": "K4: definisi utama 3–5 entitas [T]. Hasil definisi 2–5 [T] dilaporkan terpisah sebagai sensitivitas. Siklus 3–5 juga sangat bergantung skala graf.",
    "ptt_circle_00_b": "K4 (sama).",
    "sens_ptt_circle": "Sensitivitas K4, definisi 2–5 entitas [T] (bukan definisi asli Bab IV). Tidak dihitung dalam ringkasan status utama.",
    "ptt_boardof_00_bc": "Ekor terlalu tipis dibanding Bab IV (maks 566); proporsi WP > 0 sudah di batas Q3 = 0. Ditunda ke pemeriksaan ekor pada uji skala.",
    "ptt_shares_01_bc": "Bergantung seed (nilai kecil).", "ptt_shares_01_de": "Bergantung seed.", "ptt_shares_00_a": "Hanya grup dengan induk Badan PKP (25% grup [T]) yang menghasilkan pola ini. Menaikkannya akan menaikkan ptt_shares_01_bc yang targetnya sangat kecil.",
    "clique_mean": "Bergantung seed.", "deg_in_mean": "Bergantung seed.", "deg_out_mean": "Bergantung seed.", "pkp_board": "Bergantung seed.", "pkp_peb": "Bergantung seed.", "pkp_pib": "Bergantung seed.",
    "jml_pu": "Bergantung seed pada 2.000 WP.", "atr": "Bergantung seed.",
}
def penj(id_):
    for k in sorted(PENJ, key=len, reverse=True):
        if id_.startswith(k): return PENJ[k]
    return ""
p("| Tabel | Ukuran | Kesetaraan | Bab IV | Revisi 5 | Revisi 6 | Selisih abs | Selisih rel | Status revisi 6 | Galat bootstrap (SE) | 2·SE ÷ ambang | Rentang 3 seed | Penjelasan jika berbeda |\n|---|---|---|---|---|---|---|---|---|---|---|---|---|")
rows_b = []
for m in cur:
    st = status(m); b, v = m["bab4"], m["nilai"]
    d_abs = v - b; d_rel = (v / b - 1) * 100 if b else float("nan")
    rg = stab.get(m["id"])
    rgs = f"{fmt(rg[0], 3)}–{fmt(rg[1], 3)} ({rg[2]}/3 lolos)" if rg else "—"
    pv = prev.get(m["id"])
    g_ = GAL.get(m["id"], {}); gse = fmt(g_["se"], 4) if g_.get("se") is not None else "—"
    grat = fmt(2 * g_["se"] / g_["lebar_ambang"], 2) if g_.get("se") is not None and g_.get("lebar_ambang") else "—"
    ket = m["ket"] + (("; " if m["ket"] else "") + penj(m["id"]) if st != "Lolos" and penj(m["id"]) else "")
    p(f"| {m['tabel']} | {m['ukuran']} | {m['kesetaraan']} | {fmt(b, 4)} | {fmt(pv, 4) if pv is not None else '—'} | {fmt(v, 4)} | {fmt(d_abs, 4)} | "
      f"{fmt(d_rel, 1) + '%' if b else '—'} | {st} | {gse} | {grat} | {rgs} | {ket} |")
    rows_b.append((m["id"], st, m["kesetaraan"]))
utama = lambda k: not k.startswith("sensitivitas")
cnt = pd.Series([r[1] for r in rows_b if utama(r[2])]).value_counts()
p(f"\nRingkasan status revisi 6 (tanpa baris sensitivitas K4): " + "; ".join(f"{k}: {v}" for k, v in cnt.items()) + ".")
if prev:
    cnt3 = pd.Series([status(dict(m, nilai=prev[m["id"]])) for m in cur if m["id"] in prev and utama(m["kesetaraan"])]).value_counts()
    p("Dengan ambang yang sama, revisi 5: " + "; ".join(f"{k}: {v}" for k, v in cnt3.items()) + ".")
MET["status_karakteristik"] = cnt.to_dict()
for m in cur: MET[f"kar::{m['id']}"] = m["nilai"]
for k_, g_ in GAL.items(): MET[f"galat::{k_}"] = g_["se"]
p("\n**Galat bootstrap (R3).** SE = galat sampling ukuran pada skala ini (bootstrap klaster per WP, 200 ulangan; relasi per PKP: Poisson; "
  "kualitas data: binomial). Jika 2·SE ÷ ambang > 1, selisih sebesar ambang dapat muncul karena sampling saja: status ukuran itu "
  "dibaca **indikatif pada skala prototipe**, bukan bukti cocok atau tidak cocok.")

h("Definisi operasional 12 pola afiliasi [T] (dipakai validator; satu modul `pola_afiliasi.py`)", 3)
p("Ini tafsiran teknis, bukan query asli Bab IV. Konvensi: BUYFROM pembeli → penjual; dihitung per Badan PKP per tahun; satuan hitung = jumlah pihak lain berbeda "
  "(rantai/siklus berbeda untuk shares_01 dan circle), sehingga tidak ada hitungan ganda lewat jalur berbeda.\n")
p("| Pola | Definisi |\n|---|---|")
for k, v in DEFINISI.items():
    p(f"| `{k}` | {v} |")

open(os.path.join(OUT, "laporan_validasi.md"), "w").write("\n".join(L) + "\n")
def _j(v):
    if isinstance(v, (list, tuple)): return [float(x) for x in v]
    if isinstance(v, dict): return {k: int(x) for k, x in v.items()}
    if isinstance(v, (bool, np.bool_)): return bool(v)
    return None if v is None else float(v)
json.dump({k: _j(v) for k, v in MET.items()}, open(os.path.join(OUT, "metrik_validasi.json"), "w"), indent=1, ensure_ascii=False)
print("laporan ditulis;", "teknis gagal:", [t[0] for t in TEK if not t[1]])
