"""
Synthetic data generator. 

Usage:
    python generate.py config_prototipe.json output_dir

Principles:
- Evasion patterns T1-T4 from the paper draft (III-D).
- Data characteristics (columns, distribution, graph structure, data quality) from thesis chapter IV.
- Every other technical decision is in the configuration file and marked [T].
- B1 is not built. The audit mark follows observability_level.
"""
import json, os, sys, hashlib
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # companion module (ebupot.py)
import numpy as np
import pandas as pd
import networkx as nx
from statistics import NormalDist as _NDc
_ND0 = _NDc()

CFG = json.load(open(sys.argv[1]))
OUT = sys.argv[2]
P, KB, AS, SK, AU = CFG["populasi"], CFG["kalibrasi_bab4"], CFG["asumsi_generator"], CFG["skenario"], CFG["audit"]
# Extra mechanisms (config block "mekanisme_tambahan"). Without the block, or with every switch off, they are inactive.
MT = CFG.get("mekanisme_tambahan", {})
MT_KIN = MT.get("usaha_keluarga", {}).get("aktif", False)
MT_DEBT = MT.get("utang_dagang", {}).get("aktif", False)
MT_REL = MT.get("transaksi_relasi", {}).get("aktif", False)
MT_LABA = MT.get("laba", {}).get("aktif", False)
YEARS = P["tahun_pajak"]
TEST_YEARS = set(P["split"]["test"])
JT = 1e6  # one million rupiah

SEEDS = {}
def rng_for(stage):
    """A derived seed per stage from one master seed (draft IV-J). Used only for global structural steps
    (for example the group-formation permutation), not for a per-entity draw.
"""
    h = int(hashlib.sha256(f"{CFG['seed_master']}:{stage}".encode()).hexdigest()[:8], 16)
    SEEDS[stage] = h
    return np.random.default_rng(h)


def _hk(stage, keys):
    s_ = f"{CFG['seed_master']}:{stage}:" + "|".join(map(str, keys))
    return int.from_bytes(hashlib.sha256(s_.encode()).digest()[:8], "little")


def rng_k(stage, *keys):
    """R2: an RNG substream per key (stage, entity, year, ...). One entity's draw does not depend on
    processing order or on how many draws other entities take.
"""
    if stage not in SEEDS:
        SEEDS[stage] = int(hashlib.sha256(f"{CFG['seed_master']}:{stage}".encode()).hexdigest()[:8], 16)
    return np.random.default_rng(_hk(stage, keys))


def u_k(stage, *keys):
    """One uniform number in [0, 1) per key (faster than building a generator)."""
    if stage not in SEEDS:
        SEEDS[stage] = int(hashlib.sha256(f"{CFG['seed_master']}:{stage}".encode()).hexdigest()[:8], 16)
    return (_hk(stage, keys) >> 11) / float(1 << 53)


def _urut(seq):
    """Iteration order per entity. `_uji_urutan_terbalik` is only for the R2 check: the result must be identical."""
    s_ = sorted(seq)
    return s_[::-1] if CFG.get("_uji_urutan_terbalik") else s_

# --------------------------------------------------------------------------
# Sector (latent "sector" factor); synthetic 5-digit KLU code [T]
# --------------------------------------------------------------------------
SEKTOR = pd.DataFrame([
    # kd_klu, name, financial-statement template, share, gpm multiplier, atr multiplier, export probability, import probability
    ["46100", "Perdagangan besar", "8A-8", 0.28, 0.6, 1.8, 0.6, 1.6],
    ["47111", "Perdagangan eceran", "8A-8", 0.12, 0.8, 2.0, 0.1, 0.8],
    ["10790", "Industri makanan", "8A-3", 0.10, 1.0, 1.1, 1.6, 1.3],
    ["25990", "Industri logam", "8A-3", 0.08, 0.9, 0.9, 1.8, 1.8],
    ["41011", "Konstruksi", "8A-1", 0.10, 1.0, 0.7, 0.1, 0.4],
    ["49431", "Angkutan", "8A-1", 0.07, 1.1, 0.8, 0.3, 0.5],
    ["62019", "Jasa teknologi informasi", "8A-1", 0.07, 1.6, 1.0, 0.8, 0.9],
    ["68110", "Real estat", "8A-1", 0.06, 1.5, 0.3, 0.0, 0.2],
    ["70209", "Jasa konsultasi", "8A-1", 0.07, 1.7, 1.2, 0.5, 0.4],
    ["01135", "Pertanian", "8A-1", 0.05, 1.0, 0.6, 2.5, 0.6],
], columns=["kd_klu", "nama_sektor", "template_lk", "porsi", "m_gpm", "m_atr", "r_ekspor", "r_impor"])
SEKTOR["porsi"] /= SEKTOR["porsi"].sum()
KANWIL = [f"0{i}" for i in range(1, 10)] + [str(i) for i in range(10, 35)]
NEGARA = ["CHINA", "SINGAPURA", "JEPANG", "MALAYSIA", "AMERIKA SERIKAT", "KOREA SELATAN", "THAILAND", "INDIA", "VIETNAM", "JERMAN"]


def npwp15(r, n):
    return ["".join(map(str, r.integers(0, 10, 15))) for _ in range(n)]


def nik16(r, n):
    return ["".join(map(str, r.integers(0, 10, 16))) for _ in range(n)]


# ==========================================================================
# 1. Latent factors and entities
# ==========================================================================
N = P["n_badan_pkp"]


def _split_normal_omzet():
    """R1: split-normal parameters of log turnover (center, lower scale, upper scale) so the FINAL POPULATION
    quartiles (including the zero or negative turnover mass p0) match Table 4.5. The positive part must place Q1, Q2, Q3 at
    level a_k = (p_k - p0) / (1 - p0). On a 50:50 split-normal, level a < 0.5 is on the lower side:
    log q = c - s_lo * Phi^-1(1 - a); level a > 0.5 is on the upper side: log q = c + s_hi * Phi^-1(a).
"""
    q1_, q2_, q3_ = KB["jml_pu_kuartil_juta"]
    p0 = KB["p_jml_pu_nol"] + KB["p_jml_pu_negatif"]
    a1, a2, a3 = [(p - p0) / (1 - p0) for p in (0.25, 0.5, 0.75)]
    t1, t2 = _ND0.inv_cdf(1 - a1), _ND0.inv_cdf(1 - a2)
    assert a2 < 0.5 < a3
    s_lo = (np.log(q2_) - np.log(q1_)) / (t1 - t2)
    c_ = np.log(q2_) + s_lo * t2
    s_hi = (np.log(q3_) - c_) / _ND0.inv_cdf(a3)
    return float(c_), float(s_lo), float(s_hi)


SPLIT_OMZET = _split_normal_omzet()
n_nonpkp = int(N * P["rasio_badan_nonpkp_per_pkp"])
n_op = int(N * P["op_per_badan_pkp"])

ent_rows = []
lat_rows = []
_next = [1]

_ID_SKENARIO = {"sid": None, "urut": {}}   # rev 6.1: id context for entities created during injection


def new_id(jenis="B"):
    """Entity id. The initial population and entrants: sequential numbers E0000001.. (the count is fixed by the configuration).
    A new entity at injection (rev 6.1): E<scenario_id><kind><local order>, for example ES00035B01. It is keyed stably on
    the scenario, the entity kind (B = company, O = person), and the order inside the scenario. It does not depend on other scenarios.
"""
    if _ID_SKENARIO["sid"] is not None:
        k = (_ID_SKENARIO["sid"], jenis)
        _ID_SKENARIO["urut"][k] = _ID_SKENARIO["urut"].get(k, 0) + 1
        return f"E{_ID_SKENARIO['sid']}{jenis}{_ID_SKENARIO['urut'][k]:02d}"
    i = _next[0]; _next[0] += 1
    return f"E{i:07d}"

def make_badan(r, pkp, tgl, sektor_idx=None, log_size=None, grup=None):
    """`r` is ignored (R2): an entity draw uses the substream ("entitas", eid).
    `tgl` may be a date string or a tuple (start year, end year).
"""
    eid = new_id()
    r = rng_k("entitas", eid)
    if isinstance(tgl, tuple):
        tgl = rand_date(r, tgl[0], tgl[1])
    s = sektor_idx if sektor_idx is not None else r.choice(len(SEKTOR), p=SEKTOR["porsi"])
    kw = r.choice(KANWIL)
    ent_rows.append(dict(entity_id=eid, jenis_entitas="BADAN", npwp=npwp15(r, 1)[0], nik=None, no_kk=None,
                         status_pkp=bool(pkp), kd_klu=SEKTOR.kd_klu[s], kd_kpp=f"{kw}{r.integers(1, 9)}",
                         kd_kanwil=f"0{kw}" if len(kw) == 2 else kw, kd_wil=kw, tgl_terdaftar=tgl,
                         regwp="BADAN-PT" if r.random() < 0.9 else "BADAN-CV"))
    q1, q2, q3 = KB["jml_pu_kuartil_juta"]
    if log_size is not None:
        ls = log_size
    else:  # split-normal on the log (Table 4.5); parameters from _split_normal_omzet() (R1)
        c_, s_lo, s_hi = SPLIT_OMZET
        z = abs(r.normal())
        ls = c_ - z * s_lo if r.random() < 0.5 else c_ + z * s_hi
        if MT.get("ekor_omzet", {}).get("aktif", False) and ls > c_:
            # M6 [T]: the upper tail of firm size is Pareto (Zipf's law, Axtell 2001), starting from
            # the upper-side g0 quantile (above Q3, so the Table 4.5 quartiles do not move). Deterministic transform of z,
            # with no extra draw.
            EO = MT["ekor_omzet"]; g0 = EO["kuantil_awal_sisi_atas"]
            z0 = _ND0.inv_cdf(0.5 + g0 / 2)
            if z > z0:
                q_ = (1 - (2 * _ND0.cdf(z) - 1)) / (1 - g0)
                ls = c_ + z0 * s_hi + (-np.log(max(q_, 1e-300))) / EO["alpha_pareto"]
    lat_rows.append(dict(entity_id=eid, sektor_idx=s, log_ukuran_awal=ls, grup_usaha=grup, posisi_rantai=float(r.random()),
                         porsi_berfaktur=float(np.clip(r.normal(AS["porsi_omzet_berfaktur"]["mean"], AS["porsi_omzet_berfaktur"]["sd"]), 0.2, 0.98))))
    return eid

def rand_date(r, y0, y1):
    d = pd.Timestamp(f"{y0}-01-01") + pd.Timedelta(days=int(r.integers(0, (y1 - y0 + 1) * 365)))
    return d.date().isoformat()

pkp_ids = [make_badan(None, True, (1995, YEARS[0] - 2)) for _ in range(N)]
nonpkp_ids = [make_badan(None, False, (1995, YEARS[0] - 1)) for _ in range(n_nonpkp)]

# persons in a family (family-card number)
op_ids, fam_of = [], {}
fam = 0
while len(op_ids) < n_op:
    rk = rng_k("entitas", "kk", fam)
    size = int(rk.choice([1, 2, 3, 4], p=[0.55, 0.25, 0.12, 0.08]))
    kk = "".join(map(str, rk.integers(0, 10, 16)))
    for j in range(size):
        eid = new_id()
        r = rng_k("entitas", eid)
        ent_rows.append(dict(entity_id=eid, jenis_entitas="OP",
                             npwp=npwp15(r, 1)[0] if r.random() < P["p_op_punya_npwp"] else None,
                             nik=nik16(r, 1)[0], no_kk=kk, status_pkp=False, kd_klu=None,
                             kd_kpp=None, kd_kanwil=None, kd_wil=None,
                             tgl_terdaftar=rand_date(r, 1990, YEARS[0] - 1), regwp="OP"))
        op_ids.append(eid); fam_of[eid] = (fam, j)
    fam += 1

ENT = pd.DataFrame(ent_rows).set_index("entity_id", drop=False)
LAT = pd.DataFrame(lat_rows).set_index("entity_id", drop=False)

# business group (latent factor)
rg = rng_for("grup_usaha")
perm = list(rg.permutation(pkp_ids))
gid = 0
i = 0
grp_members = {}
n_in_group = int(N * AS["p_grup"])
while i < n_in_group:
    k = int(rg.integers(AS["ukuran_grup"][0], AS["ukuran_grup"][1] + 1))
    mem = perm[i:i + k]
    if len(mem) < 2:
        break
    g = f"G{gid:05d}"
    grp_members[g] = mem
    for m in mem:
        LAT.at[m, "grup_usaha"] = g
    gid += 1; i += k

# ==========================================================================
# 2. Base relationships (static structure, then yearly churn)
# ==========================================================================
base_rel = []  # (source, target, kind, attrs)
fam_members = {}
for o in op_ids:
    fam_members.setdefault(fam_of[o][0], []).append(o)
fam_list = list(fam_members.values())

def pick_op_family(rr):
    return fam_list[int(rr.integers(0, len(fam_list)))]

owner_of = {}
pemilik_op = {}   # owner persons recorded as a share edge, per corporate VAT taxpayer
if MT_KIN:
    # M2 [T]: family firms. Some corporate VAT taxpayers are owned by the same family members as another
    # (not always the head of the family), so owners of two firms can be relatives (Income Tax Law article 18(4)(c)).
    KF = MT["usaha_keluarga"]
    fam_pick = {}
    for b in pkp_ids:
        rr0 = rng_k("r7_keluarga", "pilih", b)
        fam_pick[b] = pick_op_family(rr0) if rr0.random() >= KF["p_ikut_keluarga_lain"] or not fam_pick else None
    kand = []   # families (>= 2 members) that already own a corporate VAT taxpayer, in order of appearance
    for b in pkp_ids:
        if fam_pick[b] is None:   # join the family of an existing corporate VAT taxpayer
            rr0 = rng_k("r7_keluarga", "ikut", b)
            fam_pick[b] = kand[int(rr0.integers(0, len(kand)))] if kand else pick_op_family(rr0)
        elif len(fam_pick[b]) >= 2:
            kand.append(fam_pick[b])
    _jml_usaha = {}; _urutan_usaha = {}
    for b in pkp_ids:
        _jml_usaha[fam_pick[b][0]] = _jml_usaha.get(fam_pick[b][0], 0) + 1
for b in pkp_ids:
    rr = rng_k("relasi", "pkp", b)   # R2: one substream per corporate VAT taxpayer
    famx = pick_op_family(rr)
    if MT_KIN:
        famx = fam_pick[b]
        multi = _jml_usaha[famx[0]] >= 2 and len(famx) >= 2
        rk = rng_k("r7_keluarga", "pemilik", b).random(2)
        if multi:   # the family's first firm is owned by the head; later firms by other members (round robin)
            _ke = _urutan_usaha.get(famx[0], 0); _urutan_usaha[famx[0]] = _ke + 1
            pem = famx[_ke % len(famx)]
        else:
            pem = famx[0]
        p_cat = KF["p_pemilik_tercatat_usaha_keluarga"] if multi else KF["p_pemilik_tercatat_lain"]
        if rk[1] < p_cat:
            base_rel.append((pem, b, "SAHAM", dict(persentase_modal_disetor=round(float(rr.uniform(10, 100)), 2))))
            pemilik_op[b] = pem
        rr.random()   # keep the draw count of the "relasi/pkp" substream fixed
    # person owners (some are not recorded as an edge: chapter IV shares/PKP = 0.76)
    elif rr.random() < KB["p_pemilik_op_tercatat"]:
        base_rel.append((famx[0], b, "SAHAM", dict(persentase_modal_disetor=round(float(rr.uniform(10, 100)), 2))))
    owner_of[b] = famx
    nb = max(1, int(rr.poisson(KB["board_per_pkp"])))
    cand = famx + [op_ids[int(x)] for x in rr.integers(0, len(op_ids), 3)]
    for o in list(dict.fromkeys(cand))[:nb]:
        base_rel.append((o, b, "PENGURUS", dict(jabatan=str(rr.choice(["DIREKTUR", "DIREKTUR UTAMA", "KOMISARIS"])))))
# group structure [T]: the parent is a non-VAT company (holding) or the first member VAT company
induk_of = {}
# the holding candidate per group is fixed once (a global permutation) and does not depend on other groups (R2)
holding_pool = list(rng_for("relasi").permutation(nonpkp_ids))
calon_holding = {g: str(holding_pool[i]) for i, g in enumerate(sorted(grp_members))}
for g, mem in grp_members.items():
    rr = rng_k("relasi", "grup", g)
    o = owner_of[mem[0]][0]
    if rr.random() < AS["p_grup_induk_pkp"]:
        H = mem[0]; anggota = mem[1:]
    else:
        H = calon_holding[g]; anggota = mem
        if rr.random() < AS["p_pemilik_holding_tercatat"]:
            base_rel.append((o, H, "SAHAM", dict(persentase_modal_disetor=round(float(rr.uniform(51, 100)), 2))))
    for b in anggota:
        induk_of[b] = H
        base_rel.append((H, b, "SAHAM", dict(persentase_modal_disetor=round(float(rr.uniform(51, 99)), 2))))
        if rr.random() < AS["p_saham_silang_grup"]:
            base_rel.append((o, b, "SAHAM", dict(persentase_modal_disetor=round(float(rr.uniform(1, 49)), 2))))
    for b in mem[1:]:
        base_rel.append((o, b, "PENGURUS", dict(jabatan="KOMISARIS")))
        base_rel.append((mem[0], b, "HUB_ISTIMEWA", {}))
# family
target_kin = int(KB["kinship_per_pkp"] * N)
kin = 0
for f in fam_list:
    for m in f[1:]:
        if kin >= target_kin:
            break
        base_rel.append((f[0], m, "KELUARGA", dict(stat_hbkel=str(rng_k("relasi", "kel", m).choice(["ISTRI", "SUAMI", "ANAK", "SAUDARA"])))))
        kin += 1
# debt
if MT_DEBT:
    _kreditur_pool = list(pkp_ids)
    _wk = np.exp(MT["utang_dagang"]["beta_ukuran_kreditur"] * np.array([LAT.at[x, "log_ukuran_awal"] for x in _kreditur_pool]))
    _kreditur_cdf = np.cumsum(_wk / _wk.sum()); _kreditur_cdf[-1] = 1.0
for b in pkp_ids:
    rr = rng_k("relasi", "utang", b)
    if rr.random() < KB["debt_per_pkp"]:
        g = LAT.at[b, "grup_usaha"]
        if isinstance(g, str) and rr.random() < 0.6:
            lender = str(rr.choice(grp_members[g]))
        elif MT_DEBT:
            # M1 [T]: trade creditors tilt toward large taxpayers (a large supplier extends trade credit to many buyers)
            lender = str(_kreditur_pool[int(np.searchsorted(_kreditur_cdf, rr.random(), side="right"))])
        else:
            lender = str(rr.choice(pkp_ids))
        if lender != b:
            base_rel.append((b, lender, "UTANG", dict(_rasio_utang=float(rr.uniform(0.05, 0.3)), _bunga=float(rr.uniform(0.04, 0.12)))))

# related pairs that also transact (every taxpayer, compliant or not) [T]
REL_BUYERS = {}
def _tambah_pembeli(a, b, p, jenis):
    # the supply-chain direction still holds (the seller is upstream of the buyer), so the relationship does not form a cycle by itself;
    # natural cycles are controlled separately by bobot_beli_ke_hulu and p_jual_balik
    if a != b and p > 0 and LAT.at[a, "posisi_rantai"] < LAT.at[b, "posisi_rantai"]:
        REL_BUYERS.setdefault(a, []).append((b, p, jenis))
_PKP_SET0 = set(pkp_ids)
if MT_DEBT:
    UD = MT["utang_dagang"]
    for (a, b, j, at) in base_rel:
        if j == "UTANG":   # a = debtor, b = creditor
            _tambah_pembeli(b, a, UD["p_kreditur_jual_ke_debitur"], "utang")   # trade credit: the supplier finances the buyer
            _tambah_pembeli(a, b, UD["p_debitur_jual_ke_kreditur"], "utang")
if MT_REL:
    TR = MT["transaksi_relasi"]
    _per_orang = {}
    for (a, b, j, at) in base_rel:
        if j == "PENGURUS" and b in _PKP_SET0:
            _per_orang.setdefault(a, []).append(b)
    for o_, fs in sorted(_per_orang.items()):
        fs = sorted(set(fs))
        for x in fs:
            for z in fs:
                _tambah_pembeli(x, z, TR["p_pengurus_bersama_dagang"], "pengurus")
if MT_KIN:
    _kin_pairs = set()
    for (a, b, j, at) in base_rel:
        if j == "KELUARGA":
            _kin_pairs.add((a, b)); _kin_pairs.add((b, a))
    _per_pemilik = {}
    for f_, o_ in pemilik_op.items():
        _per_pemilik.setdefault(o_, []).append(f_)
    for (pa, pb) in sorted(_kin_pairs):
        for x in sorted(_per_pemilik.get(pa, ())):
            for z in sorted(_per_pemilik.get(pb, ())):
                _tambah_pembeli(x, z, KF["p_kerabat_dagang"], "keluarga")
for _k in REL_BUYERS:
    REL_BUYERS[_k] = sorted(REL_BUYERS[_k])

# ==========================================================================
# 3. Yearly data: population, annual return, invoices, third parties, transactions
# ==========================================================================
alive = {y: set() for y in YEARS}
log_size = {}
spt_rows, fak_rows, pk_rows, trx_rows, rel_rows = [], [], [], [], []
actual_turnover = {}  # (eid, y) -> true turnover (rupiah)
pairs_prev = {}

def fin_from_turnover(r, eid, y, omzet, tahap="tahunan"):
    """Build the annual-return columns from turnover and the sector latent factor.
    R2: `r` is ignored; draws come from the substream (stage, "keu", eid, y) with a FIXED DRAW COUNT,
    so a branch (for example a zero, negative, or positive margin) does not shift the draws of other columns.
"""
    r = rng_k(tahap, "keu", eid, y)
    u = r.random(6); z = r.normal(size=6)  # fixed draw count
    s = int(LAT.at[eid, "sektor_idx"])
    lk_ok = u[0] >= KB["p_lk_tidak_lengkap"]
    g = KB["gpm_lognormal"]; gpm = min(g["maks"], np.exp(np.log(g["median"] * SEKTOR.m_gpm[s]) + g["sigma"] * z[0]))
    nm = KB["npm_campuran"]
    if u[1] < nm["p_nol"]:
        npm = 0.0
    elif u[1] < nm["p_nol"] + nm["p_negatif"]:
        npm = -abs(nm["negatif_sd"] * z[1])
    else:
        med_npm = nm["positif_median"]
        if MT_LABA:   # M5 [T]: a positive profit margin rises with firm size (economies of scale); no extra draw
            med_npm *= float(np.exp(MT["laba"]["gamma_ukuran_npm"] * (LAT.at[eid, "log_ukuran_awal"] - np.log(KB["jml_pu_kuartil_juta"][1])) / 2.5))
        npm = min(float(np.exp(np.log(med_npm) + nm["positif_sigma"] * z[1])), gpm * 0.9)
    a = KB["atr_lognormal"]; atr = np.exp(np.log(a["median"] * SEKTOR.m_atr[s]) + a["sigma"] * z[2])
    d = KB["dar_lognormal"]
    dar = 0.0 if u[2] < KB["p_tanpa_utang_jika_lk_lengkap"] else min(d["maks"], np.exp(np.log(d["median"]) + d["sigma"] * z[3]))
    if dar > 1 and u[3] >= KB["p_dar_di_atas_1"]:
        dar = 0.5 + 0.48 * u[4]
    komersial = omzet * npm
    pf = KB["p_fiskal_nol_jika_laba_kecil"] if komersial < KB["batas_laba_kecil_juta"] * JT else KB["p_fiskal_nol_jika_laba"]
    fiskal = 0.0 if (komersial <= 0 or u[5] < pf) else komersial * max(0.0, 1.05 + 0.2 * z[4])
    if MT_LABA:   # M5 [T]: net fiscal adjustment and loss carryforward (Income Tax Law article 6(2)) reduce fiscal profit
        fiskal *= MT["laba"]["faktor_fiskal"]
    pph = fiskal * AS["tarif_pph_badan"]
    aset = omzet / atr if omzet > 0 else abs(500 + 300 * z[5]) * JT
    utang = aset * dar
    pegawai = int(r.poisson(np.exp(-1.0 + 0.42 * np.log(max(omzet, JT) / JT))))
    row = dict(entity_id=eid, tahun_pajak=y, jenis_usaha=SEKTOR.nama_sektor[s], kd_klu_di_spt=SEKTOR.kd_klu[s],
               jml_pu=omzet, jml_ph_neto_komersial=komersial, jml_ph_neto_fiskal=fiskal, jml_pph_terutang=pph,
               template_lk=SEKTOR.template_lk[s],
               total_aset=aset if lk_ok else 0.0, total_utang=utang if lk_ok else 0.0,
               ekuitas=(aset - utang) if lk_ok else 0.0,
               hpp=omzet * (1 - gpm) if lk_ok and omzet > 0 else 0.0,
               beban_usaha=max(0.0, omzet * gpm - komersial) if lk_ok and omzet > 0 else 0.0,
               jumlah_pegawai=pegawai,
               _lk_ok=lk_ok)
    return row

q1, q2, q3 = KB["jml_pu_kuartil_juta"]
sig_size = (np.log(q3) - np.log(q1)) / 1.349
# R1: the Table 4.5 quartiles apply to tax year 2022 (the anchor year). With average growth
# per year [T], the starting size is shifted so the anchor-year population meets the target.
G_MEAN = AS["pertumbuhan_ukuran_mean"]
I_JANGKAR = YEARS.index(KB["tahun_jangkar_kuartil"]) if KB["tahun_jangkar_kuartil"] in YEARS else 0
def geser_jangkar(e, yi_masuk):
    LAT.at[e, "log_ukuran_awal"] = LAT.at[e, "log_ukuran_awal"] + G_MEAN * (yi_masuk - I_JANGKAR)
for e in pkp_ids:
    geser_jangkar(e, 0); log_size[e] = LAT.at[e, "log_ukuran_awal"]
for e in nonpkp_ids:
    geser_jangkar(e, 0); log_size[e] = LAT.at[e, "log_ukuran_awal"]

cur = set(pkp_ids)
log_size_y = {}
for yi, y in enumerate(YEARS):
    if yi > 0:
        exits = {e for e in _urut(cur) if u_k("tahunan", "keluar", e, y) < P["p_keluar_per_tahun"]}
        cur -= exits
        for _ in range(int(N * P["p_masuk_per_tahun"])):
            e = make_badan(None, True, (y - 1, y - 1))
            LAT.loc[e] = lat_rows[-1]; ENT.loc[e] = ent_rows[-1]
            geser_jangkar(e, yi)
            log_size[e] = LAT.at[e, "log_ukuran_awal"]
            cur.add(e)
        for e in _urut(cur):
            log_size[e] += G_MEAN + AS["pertumbuhan_ukuran_sd"] * rng_k("tahunan", "tumbuh", e, y).normal()
    alive[y] = set(cur)
    for e in cur:
        log_size_y[(e, y)] = log_size[e]
    for e in _urut(cur):
        ro = rng_k("tahunan", "omzet", e, y); u = ro.random(); zn = ro.normal()
        if u < KB["p_jml_pu_negatif"]:
            omzet = -abs(50 + 40 * zn) * JT
        elif u < KB["p_jml_pu_negatif"] + KB["p_jml_pu_nol"]:
            omzet = 0.0
        else:
            omzet = float(np.exp(log_size[e]) * JT)
        actual_turnover[(e, y)] = omzet
        spt_rows.append(fin_from_turnover(None, e, y, omzet))

SPT = pd.DataFrame(spt_rows).sort_values(["entity_id", "tahun_pajak"]).reset_index(drop=True)  # canonical order (R2)

from statistics import NormalDist
_ND = NormalDist()
JF = KB["jaringan_faktur"]
NETL = {}
def net_latent(e):
    """Network latent factors per company [T]: active as an invoice seller or buyer, buyer count, weight as a buyer.
    Correlated with firm size. Drawn once per entity (the call order is deterministic).
"""
    if e not in NETL:
        q1_, q2_, q3_ = KB["jml_pu_kuartil_juta"]
        zs = (LAT.at[e, "log_ukuran_awal"] - np.log(q2_)) / 2.5
        rho = JF["korelasi_ukuran"]; c_ = np.sqrt(1 - rho ** 2)
        zz = rng_k("jaringan", e).normal(size=4)   # R2: one substream per entity
        zj = rho * zs + c_ * zz[0]; zb = rho * zs + c_ * zz[1]
        zk = rho * zs + c_ * zz[2]; zw = rho * zs + c_ * zz[3]
        NETL[e] = dict(
            jual=zj > _ND.inv_cdf(JF["p_tanpa_penjualan_faktur"]),
            beli=zb > _ND.inv_cdf(JF["p_tanpa_pembelian_faktur"]),
            k=max(1, int(round(np.exp(np.log(JF["median_pembeli_aktif"]) + JF["sigma_pembeli_aktif"] * zk)))),
            w=float(np.exp(JF["sigma_bobot_pembeli"] * zw)))
    return NETL[e]

NONPKP_SET = set(nonpkp_ids)


def gen_faktur_year(r, y):
    pop = sorted(alive[y])
    for e in pop: net_latent(e)
    pk_buy = np.array([e for e in pop if NETL[e]["beli"]])
    w_pk = np.array([NETL[e]["w"] for e in pk_buy])
    pos_pk = np.array([LAT.at[e, "posisi_rantai"] for e in pk_buy])
    np_buy = np.array(nonpkp_ids)
    w_np = np.exp(0.5 * np.array([log_size.get(b, np.log(q2)) for b in np_buy])); w_np = w_np / w_np.sum()
    rows = []
    balik = []
    for e in _urut(pop):
        r = rng_k("faktur", e, y)   # R2: one substream per seller-year
        L_ = NETL[e]
        omzet = actual_turnover[(e, y)]
        if omzet <= 0:
            pairs_prev[e] = []
            continue
        # within-group transactions [T]: a member sells to the parent and to members further downstream
        grp_b = []
        H = induk_of.get(e)
        # F-1: a non-VAT parent (holding) is always allowed; a VAT parent only if it is alive this year AND further downstream
        if H is not None and r.random() < AS["p_jual_ke_induk"] and (H in NONPKP_SET or (H in alive[y] and LAT.at[H, "posisi_rantai"] > LAT.at[e, "posisi_rantai"])):
            grp_b.append(H)   # a sale to a VAT parent happens only if it is further downstream, so it does not form a natural cycle
        g_ = LAT.at[e, "grup_usaha"]
        if isinstance(g_, str) and r.random() < AS["p_faktur_antar_anggota"]:
            mates = [m for m in grp_members[g_] if m != e and m in alive[y] and m != H
                     and LAT.at[m, "posisi_rantai"] > LAT.at[e, "posisi_rantai"]]
            if mates:
                grp_b += list(r.choice(mates, size=min(len(mates), int(r.integers(1, 4))), replace=False))
        if REL_BUYERS:   # transactions between related parties (debt, shared officers, related owners); the draw is keyed per pair
            for b_, p_, _jn in REL_BUYERS.get(e, ()):
                if b_ != e and b_ not in grp_b and b_ in alive[y] and u_k("r7_relasi_faktur", e, b_, y) < p_:
                    grp_b.append(b_)
        if not L_["jual"]:
            k = 0
        else:
            k = L_["k"]
        if k == 0 and not grp_b:
            pairs_prev[e] = []
            continue
        # F-1: last year's pair is kept only if the buyer is alive this year (a non-VAT company has no
        # per-year alive status). A dropped pair is filled by the new-buyer draw below (the slot count stays fixed).
        prev = [b for b in pairs_prev.get(e, []) if b not in grp_b and (b in alive[y] or b in NONPKP_SET)
                and r.random() < AS["p_persist_pasangan_faktur"]] if k else []
        newb = []
        n_pk = int(r.binomial(k, JF["porsi_pembeli_pkp"]))
        n_np = k - n_pk
        if n_pk and len(pk_buy):
            # supply-chain direction [T]: each VAT-buyer choice goes upstream only with probability bobot_beli_ke_hulu;
            # if no VAT buyer is further downstream, the choice moves to a non-VAT buyer
            down = (pos_pk > LAT.at[e, "posisi_rantai"]) & (pk_buy != e)
            up = (pos_pk <= LAT.at[e, "posisi_rantai"]) & (pk_buy != e)
            n_up = int(r.binomial(n_pk, AS["bobot_beli_ke_hulu"]))
            n_dn = n_pk - n_up
            for msk, n_ in [(down, n_dn), (up, n_up)]:
                n_ = min(n_, int(msk.sum()))
                if n_ > 0:
                    ww = np.where(msk, w_pk, 0.0)
                    newb += list(r.choice(pk_buy, size=n_, replace=False, p=ww / ww.sum()))
                n_np += (n_dn if msk is down else n_up) - n_
        if n_np > 0:
            newb += list(r.choice(np_buy, size=n_np, replace=False, p=w_np))
        buyers = grp_b + [b for b in dict.fromkeys(prev + newb) if b != e and b not in grp_b][:k]
        pairs_prev[e] = buyers
        if not buyers:
            continue
        total = omzet * LAT.at[e, "porsi_berfaktur"]
        alloc = r.dirichlet(np.full(len(buyers), AS["dirichlet_alpha_pasangan"])) * total
        for b, v in zip(buyers, alloc):
            if b in alive[y] and NETL.get(b, {}).get("jual") and r.random() < AS["p_jual_balik"]:
                # reciprocal transactions [T] (K4 sensitivity check): the value is capped at a share of the buyer's turnover,
                # so the buyer's invoiced sales do not exceed its turnover. T1 shell entities are created after this stage,
                # so this mechanism does not touch T1 cycles.
                balik.append((b, e, min(v * float(r.uniform(0.2, 1.0)), AS["batas_balik_porsi_omzet"] * actual_turnover[(b, y)])))
            m = 1 + int(r.binomial(11, KB["p_masa_aktif_per_pasangan"]))
            masas = sorted(r.choice(np.arange(1, 13), size=m, replace=False))
            vv = r.dirichlet(np.full(m, 2.0)) * v
            for ms, dpp in zip(masas, vv):
                rows.append(dict(entity_id_penjual=e, entity_id_pembeli=b, tahun_pajak=y, masa_pajak=int(ms),
                                 jml_dpp=float(dpp), jml_ppn=float(dpp * AS["tarif_ppn"]),
                                 jml_faktur=1 + int(r.poisson(max(0.0, np.log1p(dpp / JT)))), _sintetis="normal"))
    for e, b, v in balik:
        r = rng_k("faktur", "balik", e, b, y)
        m = 1 + int(r.binomial(11, KB["p_masa_aktif_per_pasangan"]))
        masas = sorted(r.choice(np.arange(1, 13), size=m, replace=False))
        for ms, dpp in zip(masas, r.dirichlet(np.full(m, 2.0)) * v):
            rows.append(dict(entity_id_penjual=e, entity_id_pembeli=b, tahun_pajak=y, masa_pajak=int(ms),
                             jml_dpp=float(dpp), jml_ppn=float(dpp * AS["tarif_ppn"]),
                             jml_faktur=1 + int(r.poisson(max(0.0, np.log1p(dpp / JT)))), _sintetis="normal"))
    return rows

for y in YEARS:
    fak_rows += gen_faktur_year(None, y)
FAK = pd.DataFrame(fak_rows).sort_values(["tahun_pajak", "entity_id_penjual", "entity_id_pembeli", "masa_pajak"],
                                          kind="mergesort").reset_index(drop=True)   # canonical order (R2)
FAK["_hapus"] = False

# third parties: exporters and importers tilt toward large taxpayers [T]; values are capped by turnover (export) and cost of goods (import)
EI = KB["ekspor_impor"]
pkp_lat = LAT.loc[pkp_ids]
pct = pkp_lat.log_ukuran_awal.rank(pct=True)
w_e = (SEKTOR.porsi * SEKTOR.r_ekspor).sum(); w_i = (SEKTOR.porsi * SEKTOR.r_impor).sum()
ke, ki = EI["eksponen_ukuran_ekspor"], EI["eksponen_ukuran_impor"]
exporter, importer = set(), set()
for e, pc in pct.items():
    s_ = int(LAT.at[e, "sektor_idx"])
    if u_k("pihak_ketiga", "ekspor", e) < min(1, KB["p_eksportir"] * SEKTOR.r_ekspor[s_] / w_e * (ke + 1) * pc ** ke): exporter.add(e)
    if u_k("pihak_ketiga", "impor", e) < min(1, KB["p_importir"] * SEKTOR.r_impor[s_] / w_i * (ki + 1) * pc ** ki): importer.add(e)
spt_hpp = SPT.set_index(["entity_id", "tahun_pajak"]).hpp
for y in YEARS:
    for e in _urut(alive[y]):
        om = actual_turnover[(e, y)]
        if om <= 0:
            continue
        if e in exporter:
            rp = rng_k("pihak_ketiga", "peb", e, y)
            lo_, hi_ = EI["porsi_ekspor_omzet_loguniform"]
            pk_rows.append(dict(entity_id=e, tahun_pajak=y, masa_pajak=int(rp.integers(1, 13)), sumber="PEB",
                                nilai_dpp=float(om * np.exp(rp.uniform(np.log(lo_), np.log(hi_)))), nama_negara=str(rp.choice(NEGARA)), nm_pemasok=None))
        if e in importer:
            rp = rng_k("pihak_ketiga", "pib", e, y)
            nrow = max(1, int(rp.poisson(KB["baris_pib_per_importir"])))
            hp = spt_hpp.get((e, y), 0.0)
            basis = hp if hp > 0 else om * 0.7
            tot = basis * rp.uniform(*EI["porsi_impor_hpp"])
            for v in rp.dirichlet(np.full(nrow, EI["dirichlet_alpha_pib"])) * tot:
                pk_rows.append(dict(entity_id=e, tahun_pajak=y, masa_pajak=int(rp.integers(1, 13)), sumber="PIB",
                                    nilai_dpp=float(v), nama_negara=str(rp.choice(NEGARA)),
                                    nm_pemasok=f"SUPPLIER {int(rp.integers(1, 5000)):04d} LTD"))
PK = pd.DataFrame(pk_rows).sort_values(["tahun_pajak", "entity_id", "sumber"], kind="mergesort").reset_index(drop=True)  # canonical order (R2)

# relationships per year (small churn)
_kemunculan = {}
base_rel_kunci = []
for (a, b, j, at) in base_rel:           # unique key per relationship (the n-th occurrence of a duplicate relationship)
    k_ = (a, b, j); _kemunculan[k_] = _kemunculan.get(k_, 0) + 1
    base_rel_kunci.append(k_ + (_kemunculan[k_],))
for y in YEARS:
    for (a, b, j, at), kr in zip(base_rel, base_rel_kunci):
        if u_k("relasi_tahunan", *kr, y) < AS["p_churn_relasi"] * YEARS.index(y):
            continue
        row = dict(entity_id_asal=a, entity_id_tujuan=b, jenis_relasi=j, tahun_pajak=y,
                   jml_modal_disetor=None, persentase_modal_disetor=at.get("persentase_modal_disetor"),
                   jabatan=at.get("jabatan"), stat_hbkel=at.get("stat_hbkel"), nilai_utang=None, bunga_utang_piutang=None)
        if j == "SAHAM" and (b, y) in actual_turnover:
            row["jml_modal_disetor"] = float(max(actual_turnover[(b, y)], 100 * JT) * 0.1 * row["persentase_modal_disetor"] / 100)
        if j == "UTANG" and (a, y) in actual_turnover:
            nil = max(actual_turnover[(a, y)], 100 * JT) * at["_rasio_utang"]
            row["nilai_utang"] = float(nil); row["bunga_utang_piutang"] = float(nil * at["_bunga"])
        rel_rows.append(row)
REL = pd.DataFrame(rel_rows)

# transactions: related pairs (within the group) plus unrelated comparables
base_price = {}
def bprice(s, j, y):
    k = (s, j, y)
    if k not in base_price:
        base_price[k] = float(np.exp(rng_k("transaksi", "harga", s, j, y).normal(np.log(5e6), 1.0)) * (1.04 ** YEARS.index(y)))
    return base_price[k]

for y in YEARS:
    pop = alive[y]
    rel_pairs = []
    for g, mem in grp_members.items():
        mm = [m for m in mem if m in pop]
        for a in mm:
            for b in mm:
                if a != b and u_k("transaksi", "pasangan", a, b, y) < 0.5:
                    rel_pairs.append((a, b))
    fy = FAK[FAK.tahun_pajak == y][["entity_id_penjual", "entity_id_pembeli"]].drop_duplicates()
    fy = fy[fy.entity_id_pembeli.isin(pop)]
    n_unrel = max(len(rel_pairs) * 3, 200)
    # unrelated comparables: the n pairs with the smallest random key (R2: independent of row order)
    fy = fy.assign(_u=[u_k("transaksi", "pembanding", a, b, y) for a, b in zip(fy.entity_id_penjual, fy.entity_id_pembeli)])
    unrel = fy.nsmallest(min(n_unrel, len(fy)), "_u")[["entity_id_penjual", "entity_id_pembeli"]].values.tolist()
    for (a, b), rel in [((a, b), True) for a, b in rel_pairs] + [((a, b), False) for a, b in unrel]:
        if actual_turnover.get((a, y), 0) <= 0:
            continue
        rt = rng_k("transaksi", a, b, y, rel)
        s = int(LAT.at[a, "sektor_idx"])
        j = str(rt.choice(AS["jenis_transaksi"], p=[0.7, 0.2, 0.1]))
        for ms in sorted(rt.choice(np.arange(1, 13), size=int(rt.integers(1, 7)), replace=False)):
            q = float(rt.integers(1, 200))
            h = bprice(s, j, y) * float(np.exp(rt.normal(0, AS["harga_noise_sd"])))
            trx_rows.append(dict(entity_id=a, entity_id_partner=b, tahun_pajak=y, masa_pajak=int(ms), jenis_transaksi=j,
                                 _berelasi_asli=rel, kuantitas=q, harga_satuan=h, nilai_transaksi=q * h, _sektor=s))
TRX = pd.DataFrame(trx_rows)
# transaction value per seller-year is capped at a share of turnover so it stays consistent with the return [T]
_tot = TRX.groupby(["entity_id", "tahun_pajak"]).nilai_transaksi.transform("sum")
_cap = np.array([AS["porsi_transaksi_maks_omzet"] * actual_turnover[(a, y)] for a, y in zip(TRX.entity_id, TRX.tahun_pajak)])
_f = np.minimum(1.0, _cap / _tot.values)
TRX["kuantitas"] = TRX.kuantitas * _f
TRX["nilai_transaksi"] = TRX.kuantitas * TRX.harga_satuan

# ==========================================================================
# 4. Injection of typologies T1-T4 (draft III-D) plus internal variables
# ==========================================================================
rng_for("injeksi")   # records only the stage seed; injection draws use ri = rng_k("injeksi", scenario_id) per scenario (rev 6.1)
GT = {}          # (eid, y) -> dict
SCEN = []        # internal scenario metadata
hidden_rel = set()  # (a, b, y) relationships that are hidden (T3/T4)
used = set()

def mark(eid, y, tip, sid, peran, baru=0, extra=None):
    GT[(eid, y)] = dict(entity_id=eid, tahun_pajak=y, true_evasion=1, tipologi=tip, scenario_id=sid,
                        peran=peran, evidence_ids=[], tipologi_baru_di_test=baru,
                        injection_seed=SEEDS["injeksi"], observability_level=None)
    used.add((eid, y))

def pick_free(y, cond=lambda e: True):
    cands = [e for e in sorted(alive[y]) if (e, y) not in used and actual_turnover[(e, y)] > 0 and cond(e)]
    return str(ri.choice(cands)) if cands else None

thr_t4 = float(np.quantile([v for (e, y), v in actual_turnover.items() if y == YEARS[0] and v > 0], SK["t4_ambang_kuantil"]))

def add_spt_for_new(e, y, omzet):
    row = fin_from_turnover(None, e, y, omzet, tahap="injeksi")
    SPT.loc[len(SPT)] = row
    actual_turnover[(e, y)] = omzet
    alive[y].add(e)

def rel_row(a, b, j, y, **kw):
    row = dict(entity_id_asal=a, entity_id_tujuan=b, jenis_relasi=j, tahun_pajak=y, jml_modal_disetor=None,
               persentase_modal_disetor=None, jabatan=None, stat_hbkel=None, nilai_utang=None, bunga_utang_piutang=None)
    row.update(kw)
    REL.loc[len(REL)] = row

def connectors(e, y):
    """Persons or companies that are shareholders or officers of entity e in year y (from the actual relationship table)."""
    m = (REL.entity_id_tujuan == e) & (REL.tahun_pajak == y) & (REL.jenis_relasi.isin(["SAHAM", "PENGURUS"]))
    return sorted(set(REL.loc[m, "entity_id_asal"]))

def new_op_in_family(fam_id):
    """A new person in the same family (family-card number)."""
    kk = ENT.at[fam_members[fam_id][0], "no_kk"]
    eid = new_id("O")
    row = dict(entity_id=eid, jenis_entitas="OP", npwp=npwp15(ri, 1)[0] if ri.random() < P["p_op_punya_npwp"] else None,
               nik=nik16(ri, 1)[0], no_kk=kk, status_pkp=False, kd_klu=None, kd_kpp=None, kd_kanwil=None, kd_wil=None,
               tgl_terdaftar=rand_date(ri, 1990, YEARS[0] - 1), regwp="OP")
    ent_rows.append(row); ENT.loc[eid] = row
    fam_members[fam_id].append(eid); fam_of[eid] = (fam_id, len(fam_members[fam_id]) - 1); op_ids.append(eid)
    return eid

def spt_idx(e, y):
    return SPT.index[(SPT.entity_id == e) & (SPT.tahun_pajak == y)][0]

def set_pph(idx):
    SPT.at[idx, "jml_pph_terutang"] = SPT.at[idx, "jml_ph_neto_fiskal"] * AS["tarif_pph_badan"]

def inject_T1(y, sid):
    c = pick_free(y)
    if c is None: return 0
    L = SK["t1_panjang_siklus"]
    k = int(ri.integers(L[0], L[1] + 1)) - 1
    shells = []
    for _ in range(k):
        e = make_badan(ri, True, f"{y - 1}-{int(ri.integers(7, 13)):02d}-01", log_size=np.log(q1))
        LAT.loc[e] = lat_rows[-1]; ENT.loc[e] = ent_rows[-1]
        shells.append(e)
        add_spt_for_new(e, y, float(ri.uniform(0.5, 3) * q1 * JT))
    cyc = [c] + shells + [c]
    broken = ri.random() < SK["t1_p_siklus_putus"]
    amt = max(actual_turnover[(c, y)], 500 * JT) * ri.uniform(0.2, 0.6)
    ids = []
    for i in range(len(cyc) - 1):
        if broken and i == len(cyc) - 2:
            continue  # one side of the cycle does not appear on an invoice
        for ms in sorted(ri.choice(np.arange(1, 13), size=int(ri.integers(2, 5)), replace=False)):
            v = amt / 4 * ri.uniform(0.8, 1.2)
            FAK.loc[len(FAK)] = dict(entity_id_penjual=cyc[i], entity_id_pembeli=cyc[i + 1], tahun_pajak=y, masa_pajak=int(ms),
                                     jml_dpp=v, jml_ppn=v * AS["tarif_ppn"], jml_faktur=int(ri.integers(3, 30)), _sintetis=sid)
            ids.append(int(len(FAK) - 1))
    shared = ri.random() >= SK["t1_p_tanpa_pengurus_bersama"]
    if shared:
        o = str(ri.choice(op_ids))
        for e in [c] + shells:
            rel_row(o, e, "PENGURUS", y, jabatan="DIREKTUR")
    mark(c, y, "T1", sid, "pusat_siklus", 0)
    GT[(c, y)]["evidence_ids"] = [f"faktur:{i}" for i in ids]
    for e in shells:
        mark(e, y, "T1", sid, "entitas_cangkang", 0)
        GT[(e, y)]["evidence_ids"] = [f"faktur:{i}" for i in ids]
    SCEN.append(dict(scenario_id=sid, tipologi="T1", tahun_pajak=y, entitas=";".join([c] + shells),
                     siklus_putus=broken, tipologi_baru_di_test=0, estimated_actual_turnover=None, economic_group_id=None,
                     _desain_jejak=f"siklus_putus={broken}; pengurus_bersama={shared}"))
    return 1 + len(shells)

def inject_T2(y, sid):
    """User decision: only turnover is hidden. Profit and tax fall; cost of goods, expenses, assets, debt, and equity stay.
    The components are split internally: reported turnover, hidden turnover, and the part of hidden turnover that still
    leaves a trace on invoices or the export declaration. Hidden sales with no trace = invoice rows that are deleted (sales without an invoice).
    a candidate must have a sales invoice or an export declaration that year (T2 in the draft: relative to third-party data).
"""
    has_ext = set(FAK.loc[(FAK.tahun_pajak == y) & (FAK._hapus != True), "entity_id_penjual"]) | set(PK.loc[(PK.tahun_pajak == y) & (PK.sumber == "PEB"), "entity_id"])
    e = pick_free(y, lambda x: x in has_ext)
    if e is None: return 0
    act = actual_turnover[(e, y)]
    lo, hi = SK["t2_porsi_disembunyikan"]
    h = ri.uniform(lo, hi)
    hidden = act * h
    idx = spt_idx(e, y)
    SPT.at[idx, "jml_pu"] = act - hidden
    SPT.at[idx, "jml_ph_neto_komersial"] -= hidden          # fixed = reported turnover - cost of goods - expenses
    SPT.at[idx, "jml_ph_neto_fiskal"] = max(0.0, SPT.at[idx, "jml_ph_neto_fiskal"] - hidden)
    set_pph(idx)
    mf = FAK.index[(FAK.entity_id_penjual == e) & (FAK.tahun_pajak == y)]
    mp = PK.index[(PK.entity_id == e) & (PK.tahun_pajak == y) & (PK.sumber == "PEB")]
    ext_total = float(FAK.loc[mf, "jml_dpp"].sum()) + float(PK.loc[mp, "nilai_dpp"].sum())  # external trace of true turnover
    hidden_ext = ext_total * h                                   # the part of hidden turnover that was originally recorded externally
    pr = SK["t2_proporsi_jejak"]
    mode = str(ri.choice(list(pr), p=list(pr.values())))
    keep = {"OBSERVABLE": 1.0, "PARTIAL": float(ri.uniform(0.3, 0.7)), "NONE": 0.0}[mode]
    target = hidden_ext * (1 - keep)                             # the value that must disappear from the external data
    removed = 0.0
    for i in ri.permutation(np.array(mf)):
        if removed >= target - 1e-6: break
        v = FAK.at[i, "jml_dpp"]
        if removed + v <= target:
            FAK.at[i, "jml_dpp"] = 0.0; FAK.at[i, "jml_ppn"] = 0.0; FAK.at[i, "_hapus"] = True; removed += v
        else:
            rest = target - removed
            FAK.at[i, "jml_dpp"] -= rest; FAK.at[i, "jml_ppn"] = FAK.at[i, "jml_dpp"] * AS["tarif_ppn"]; removed += rest
    if removed < target - 1e-6 and len(mp):
        rest = target - removed; tot = PK.loc[mp, "nilai_dpp"].sum()
        PK.loc[mp, "nilai_dpp"] *= max(0.0, 1 - rest / tot); removed += min(rest, tot)
    mark(e, y, "T2", sid, "pelapor_omzet_rendah")
    GT[(e, y)]["evidence_ids"] = [f"spt:{idx}"] + [f"faktur:{i}" for i in mf[:20]]
    SCEN.append(dict(scenario_id=sid, tipologi="T2", tahun_pajak=y, entitas=e, siklus_putus=None, tipologi_baru_di_test=0,
                     estimated_actual_turnover=act, economic_group_id=None, _desain_jejak=mode,
                     _omzet_dilaporkan=act - hidden, _omzet_tersembunyi=hidden, _jejak_eksternal_awal=ext_total,
                     _tersembunyi_tercatat_eksternal=hidden_ext, _tersembunyi_berjejak=hidden_ext - removed))
    return 1

def inject_T3(y, sid):
    """One final actual_shifted_profit is used for the seller, the buying affiliate, fiscal profit, tax, and the metadata.
    Only a buying affiliate with a complete financial statement and enough cost of goods is used.
"""
    rel_trx = TRX[(TRX.tahun_pajak == y) & (TRX._berelasi_asli)]
    cands = sorted(set(rel_trx.entity_id) - {e for (e, yy) in used if yy == y})
    ri.shuffle(cands)
    for e in cands[:30]:
        if actual_turnover.get((e, y), 0) <= 0:
            continue
        lo, hi = SK["t3_deviasi_harga"]
        d = ri.uniform(lo, hi)
        m = (TRX.entity_id == e) & (TRX.tahun_pajak == y) & (TRX._berelasi_asli)
        v_p = (TRX.loc[m, "nilai_transaksi"] * d).groupby(TRX.loc[m, "entity_id_partner"]).sum()
        ok = []
        for p_, v in v_p.items():
            if (p_, y) in actual_turnover and (p_, y) not in used:
                j = spt_idx(p_, y)
                if SPT.at[j, "total_aset"] > 0 and SPT.at[j, "hpp"] >= v:
                    ok.append(p_)
        if not ok:
            continue
        m2 = m & TRX.entity_id_partner.isin(ok)
        TRX.loc[m2, "harga_satuan"] *= (1 - d)
        TRX.loc[m2, "nilai_transaksi"] = TRX.loc[m2, "kuantitas"] * TRX.loc[m2, "harga_satuan"]
        shift = {p_: float(v_p[p_]) for p_ in ok}
        actual_shifted_profit = sum(shift.values())
        idx = spt_idx(e, y)
        before_s = float(SPT.at[idx, "jml_ph_neto_komersial"])
        SPT.at[idx, "jml_pu"] -= actual_shifted_profit
        SPT.at[idx, "jml_ph_neto_komersial"] -= actual_shifted_profit
        SPT.at[idx, "jml_ph_neto_fiskal"] = max(0.0, SPT.at[idx, "jml_ph_neto_fiskal"] - actual_shifted_profit)
        set_pph(idx)
        recv = {}
        for p_, v in shift.items():
            j = spt_idx(p_, y)
            b_ = float(SPT.at[j, "jml_ph_neto_komersial"])
            SPT.at[j, "hpp"] -= v
            SPT.at[j, "jml_ph_neto_komersial"] += v
            SPT.at[j, "jml_ph_neto_fiskal"] = max(0.0, SPT.at[j, "jml_ph_neto_fiskal"] + v)
            set_pph(j)
            recv[p_] = [b_, float(SPT.at[j, "jml_ph_neto_komersial"])]
            used.add((p_, y))   # the receiving affiliate cannot be used by another scenario in the same year
        hide = ri.random() < SK["t3_p_relasi_disembunyikan"]
        if hide:
            for p_ in ok:
                hidden_rel.add((e, p_, y)); hidden_rel.add((p_, e, y))
        mark(e, y, "T3", sid, "penggeser_laba")
        GT[(e, y)]["evidence_ids"] = [f"transaksi:{i}" for i in TRX.index[m2]] + [f"spt:{idx}"]
        SCEN.append(dict(scenario_id=sid, tipologi="T3", tahun_pajak=y, entitas=";".join([e] + ok), siklus_putus=None,
                         tipologi_baru_di_test=0, estimated_actual_turnover=None, economic_group_id=None, _deviasi=d,
                         actual_shifted_profit=actual_shifted_profit, _desain_jejak=f"relasi_disembunyikan={hide}",
                         _penjual_komersial=json.dumps([before_s, float(SPT.at[idx, "jml_ph_neto_komersial"])]),
                         _penerima_komersial=json.dumps(recv)))
        return 1
    return 0

def inject_T4(y, sid):
    """One firm's turnover is split so EVERY entity (the original plus the fragments) is below the threshold; the group's total turnover stays."""
    global FAK
    thr = thr_t4
    nmax = SK["t4_maks_entitas"]
    e = pick_free(y, lambda x: 1.5 * thr <= actual_turnover[(x, y)] <= nmax * 0.85 * thr)
    if e is None: return 0
    act = actual_turnover[(e, y)]
    hard = ri.random() < SK["t4_p_jauh_di_bawah_ambang"]
    r = ri.uniform(0.6, 0.85) if hard else ri.uniform(0.85, 0.99)
    n = int(np.ceil(act / (r * thr)))
    for _ in range(50):
        parts = act * ri.dirichlet(np.full(n, 50.0))
        if parts.max() < thr: break
        n += 1
    assert parts.max() < thr and abs(parts.sum() - act) < 1e-3 * max(act, 1), "T4: pembagian omzet gagal"
    new = []
    for part in parts[1:]:
        ne = make_badan(ri, True, f"{y - 1}-{int(ri.integers(1, 13)):02d}-15", sektor_idx=int(LAT.at[e, "sektor_idx"]))
        LAT.loc[ne] = lat_rows[-1]; ENT.loc[ne] = ent_rows[-1]
        add_spt_for_new(ne, y, float(part))
        new.append(ne)
    idx = spt_idx(e, y)
    f = parts[0] / act
    for c in ["jml_pu", "jml_ph_neto_komersial", "jml_ph_neto_fiskal", "jml_pph_terutang", "hpp", "beban_usaha"]:
        SPT.at[idx, c] *= f   # the business activity is moved to the split entities
    SPT.at[idx, "jml_pu"] = float(parts[0])
    mt = (TRX.entity_id == e) & (TRX.tahun_pajak == y)   # the original firm's transactions shrink with it
    TRX.loc[mt, "kuantitas"] *= f
    TRX.loc[mt, "nilai_transaksi"] = TRX.loc[mt, "kuantitas"] * TRX.loc[mt, "harga_satuan"]
    # the seller's invoices are split across group entities in proportion to turnover
    ents_all = [e] + new
    w = parts / act
    _terpakai = np.zeros(len(ents_all)); _baris_baru = []
    for i in FAK.index[(FAK.entity_id_penjual == e) & (FAK.tahun_pajak == y)]:
        k = int(ri.choice(len(ents_all), p=w))
        if MT.get("t4_faktur_sesuai_omzet", False):
            # an invoice row must not make one split entity's invoiced sales exceed its turnover
            # (a random per-row split can exceed a small fragment's turnover, so T4 left a trace
            # of "invoices > turnover" that is not part of the typology). When it exceeds, the row moves to the entity
            # with the largest remaining capacity. The ri draws stay the same count.
            v_ = float(FAK.at[i, "jml_dpp"])
            if _terpakai[k] + v_ > parts[k]:
                k = int(np.argmax(parts - _terpakai))
            sisa_ = parts - _terpakai
            if v_ > sisa_[k]:
                # a row larger than every entity's remaining turnover is split by remaining capacity
                # (largest remainder first). Buyer, month, and year stay; base and VAT are split; the total stays.
                urut_ = [int(j) for j in np.argsort(-sisa_, kind="stable")]
                pot_, tinggal_ = [], v_
                for j in urut_:
                    if tinggal_ <= 0: break
                    ambil_ = min(tinggal_, max(sisa_[j], 0.0)) if j != urut_[-1] else tinggal_
                    if ambil_ > 0: pot_.append((j, ambil_)); tinggal_ -= ambil_
                if tinggal_ > 0:
                    j0, a0 = pot_[0]; pot_[0] = (j0, a0 + tinggal_)
                k, v0 = pot_[0]
                FAK.at[i, "jml_dpp"] = v0; FAK.at[i, "jml_ppn"] = v0 * AS["tarif_ppn"]
                _terpakai[k] += v0
                for j, aj in pot_[1:]:
                    rb_ = FAK.loc[i].to_dict()
                    rb_.update(entity_id_penjual=ents_all[j], jml_dpp=aj, jml_ppn=aj * AS["tarif_ppn"], jml_faktur=1,
                               _sintetis=sid if j else rb_["_sintetis"])
                    _baris_baru.append(rb_); _terpakai[j] += aj
            else:
                _terpakai[k] += v_
        if k:
            FAK.at[i, "entity_id_penjual"] = ents_all[k]; FAK.at[i, "_sintetis"] = sid
    if _baris_baru:
        FAK = pd.concat([FAK, pd.DataFrame(_baris_baru)], ignore_index=True)
    pr = SK["t4_proporsi_hubungan"]
    mode = str(ri.choice(list(pr), p=list(pr.values())))
    conn = [c for c in connectors(e, y) if c in fam_of]
    if not conn:
        mode = "TIDAK_ADA"
    for ne, part in zip(new, parts[1:]):
        modal = dict(jml_modal_disetor=float(part * 0.1), persentase_modal_disetor=100.0)
        if mode == "SAHAM_PENGURUS":
            o = conn[0]
            rel_row(o, ne, "SAHAM", y, **modal)
            rel_row(o, ne, "PENGURUS", y, jabatan="DIREKTUR")
        elif mode == "KELUARGA":
            c0 = conn[0]
            fid = fam_of[c0][0]
            linked = set(connectors(e, y))
            cand = [x for x in fam_members[fid] if x not in linked]
            o = cand[0] if cand else new_op_in_family(fid)
            rel_row(c0, o, "KELUARGA", y, stat_hbkel="SAUDARA")
            rel_row(o, ne, "SAHAM", y, **modal)
            rel_row(o, ne, "PENGURUS", y, jabatan="DIREKTUR")
        else:
            fams = {fam_of[c][0] for c in conn}
            pool = [x for x in op_ids if fam_of[x][0] not in fams]
            o = str(ri.choice(pool))
            rel_row(o, ne, "SAHAM", y, **modal)
    for x, per in [(e, "usaha_asal")] + [(n_, "entitas_pecahan") for n_ in new]:
        mark(x, y, "T4", sid, per, 1 if y in TEST_YEARS else 0)
        GT[(x, y)]["evidence_ids"] = [f"spt:{idx}"]
    SCEN.append(dict(scenario_id=sid, tipologi="T4", tahun_pajak=y, entitas=";".join(ents_all), siklus_putus=None,
                     tipologi_baru_di_test=1 if y in TEST_YEARS else 0, estimated_actual_turnover=act, economic_group_id=f"EG{sid}",
                     _desain_jejak=mode, _ambang_t4=thr, _jauh_di_bawah_ambang=hard,
                     _omzet_per_entitas=json.dumps([float(x) for x in parts])))
    return 1 + len(new)

split_of = {y: k for k, ys in P["split"].items() for y in ys}
ns = 0
for y in YEARS:
    target = int(round(SK["prevalensi"] * len(alive[y])))
    props = SK["proporsi_tipologi_per_split"][split_of[y]]
    quota = {t: int(round(target * p)) for t, p in props.items()}
    for t in SK["tipologi_hanya_di_test"]:
        assert y in TEST_YEARS or t not in quota, f"{t} tidak boleh muncul di tahun {y}"
    got = {t: 0 for t in quota}
    for t in ["T1", "T4", "T3", "T2"]:
        if t not in quota:
            continue
        tries = 0
        while got[t] < quota[t] and tries < 200:
            tries += 1
            ns += 1; sid = f"S{ns:05d}"
            ri = rng_k("injeksi", sid)   # R2: one substream per scenario
            _ID_SKENARIO["sid"] = sid      # rev 6.1: a new entity id is keyed by the scenario
            if CFG.get("_uji_geser_penghitung_id"):   # test only: the global counter is shifted before the scenario
                _next[0] += int(CFG["_uji_geser_penghitung_id"])
            if t == "T1": n = inject_T1(y, sid)
            elif t == "T2": n = inject_T2(y, sid)
            elif t == "T3": n = inject_T3(y, sid)
            else: n = inject_T4(y, sid)
            got[t] += n
            _ID_SKENARIO["sid"] = None

# apply hidden relationships (T3): drop the direct edge and the shared-owner or shared-officer edge
def build_own(df):
    ob = {}
    for a, b, j, y in zip(df.entity_id_asal, df.entity_id_tujuan, df.jenis_relasi, df.tahun_pajak):
        if j in ("SAHAM", "PENGURUS"):
            ob.setdefault((b, y), set()).add(a)
    return ob
if hidden_rel:
    ob0 = build_own(REL)
    extra = set()
    for (a, b, y) in list(hidden_rel):
        for o in ob0.get((a, y), set()) & ob0.get((b, y), set()):
            extra.add((o, a, y))
    hidden_rel |= extra
    key = list(zip(REL.entity_id_asal, REL.entity_id_tujuan, REL.tahun_pajak))
    REL = REL[[k not in hidden_rel for k in key]].reset_index(drop=True)
rel_pairs_y = set()
for a, b, y in zip(REL.entity_id_asal, REL.entity_id_tujuan, REL.tahun_pajak):
    rel_pairs_y.add((a, b, y)); rel_pairs_y.add((b, a, y))
# related party: direct, or through a shared owner or officer
own_by = {}
for a, b, j, y in zip(REL.entity_id_asal, REL.entity_id_tujuan, REL.jenis_relasi, REL.tahun_pajak):
    if j in ("SAHAM", "PENGURUS"):
        own_by.setdefault((b, y), set()).add(a)
def berelasi(a, b, y):
    return (a, b, y) in rel_pairs_y or bool(own_by.get((a, y), set()) & own_by.get((b, y), set()))
TRX["pihak_berelasi"] = [berelasi(a, b, y) for a, b, y in zip(TRX.entity_id, TRX.entity_id_partner, TRX.tahun_pajak)]
# comparable price: median price of unrelated transactions per sector, kind, and year [T]
cmp_ = TRX[~TRX.pihak_berelasi].groupby(["_sektor", "jenis_transaksi", "tahun_pajak"]).harga_satuan.median()
TRX["harga_pembanding"] = [cmp_.get((s, j, y), np.nan) for s, j, y in zip(TRX._sektor, TRX.jenis_transaksi, TRX.tahun_pajak)]

# ==========================================================================
# 5. observability_level is computed from the trace that is actually in the input tables
# ==========================================================================
def obs_T1(c, shells, y):
    fy = FAK[FAK.tahun_pajak == y]
    G = nx.DiGraph(); G.add_edges_from(zip(fy.entity_id_penjual, fy.entity_id_pembeli))
    in_cycle = False
    try:
        cyc = nx.find_cycle(G.subgraph([c] + shells), source=c)
        in_cycle = len(cyc) > 0
    except Exception:
        pass
    shared = any(bool(own_by.get((c, y), set()) & own_by.get((s, y), set())) for s in shells)
    return "OBSERVABLE" if (in_cycle and shared) else ("PARTIAL" if (in_cycle or shared) else "NONE")

def obs_T2(e, y, scen):
    """Share of the hidden turnover (the part originally recorded externally) that still leaves a trace on invoices or the export declaration, measured from the data."""
    now = float(FAK.loc[(FAK.entity_id_penjual == e) & (FAK.tahun_pajak == y), "jml_dpp"].sum()) + \
        float(PK.loc[(PK.entity_id == e) & (PK.tahun_pajak == y) & (PK.sumber == "PEB"), "nilai_dpp"].sum())
    base, hid = scen["_jejak_eksternal_awal"], scen["_tersembunyi_tercatat_eksternal"]
    if hid <= 0:
        return "NONE", 0.0
    frac = (now - (base - hid)) / hid
    th = SK["t2_ambang_jejak"]
    lvl = "OBSERVABLE" if frac >= th["OBSERVABLE"] else ("NONE" if frac <= th["NONE"] else "PARTIAL")
    return lvl, frac

def obs_T3(e, y):
    m = (TRX.entity_id == e) & (TRX.tahun_pajak == y) & (TRX._berelasi_asli)
    dev = float((1 - TRX.loc[m, "harga_satuan"] / TRX.loc[m, "harga_pembanding"]).median())
    rel = bool(TRX.loc[m, "pihak_berelasi"].any())
    if rel and dev >= 0.2: return "OBSERVABLE"
    if (rel and dev >= 0.08) or (dev >= 0.2): return "PARTIAL"
    return "NONE"

def obs_T4(e, new, y):
    """From the actual relationship graph: a shared owner or officer = OBSERVABLE; only a KINSHIP edge = PARTIAL; otherwise NONE."""
    ry_ = REL[REL.tahun_pajak == y]
    kin = set()
    for a_, b_ in zip(ry_.loc[ry_.jenis_relasi == "KELUARGA", "entity_id_asal"], ry_.loc[ry_.jenis_relasi == "KELUARGA", "entity_id_tujuan"]):
        kin.add((a_, b_)); kin.add((b_, a_))
    ce = own_by.get((e, y), set())
    lv = []
    for n in new:
        cn = own_by.get((n, y), set())
        if ce & cn: lv.append(2)
        elif any((x, z) in kin for x in ce for z in cn): lv.append(1)
        else: lv.append(0)
    return ["NONE", "PARTIAL", "OBSERVABLE"][min(lv)]

for s in SCEN:
    ents = s["entitas"].split(";"); y = s["tahun_pajak"]
    if s["tipologi"] == "T1": lvl = obs_T1(ents[0], ents[1:], y); tgt = ents
    elif s["tipologi"] == "T2":
        lvl, fr = obs_T2(ents[0], y, s); s["_porsi_jejak_terukur"] = fr; tgt = ents
    elif s["tipologi"] == "T3": lvl = obs_T3(ents[0], y); tgt = ents[:1]
    else: lvl = obs_T4(ents[0], ents[1:], y); tgt = ents
    s["observability_level"] = lvl
    for e in tgt:
        if (e, y) in GT:
            GT[(e, y)]["observability_level"] = lvl

# ==========================================================================
# 5b. F-2 — invoices for fixed-asset sales (not business turnover) [T]
#     A VAT taxpayer's delivery of assets is subject to VAT (VAT Law article 16D), so there is an invoice, but the value is not turnover
#     and it is not in the return's turnover. The rule is the same for EVERY corporate VAT taxpayer-year with a complete statement; labels are not read.
#     It runs AFTER observability is measured and after injection, so the injection and observability mechanisms
#     do not change. Return profit and assets are not adjusted (a simplification [T]).
# ==========================================================================
PA = AS.get("penjualan_aset", {"aktif": False})
FAK["_sintetis"] = FAK["_sintetis"].fillna("normal") if "_sintetis" in FAK.columns else "normal"
if PA.get("aktif"):
    _spt_k = SPT.set_index(["entity_id", "tahun_pajak"])
    _aset_rows = []
    for y in YEARS:
        _calon_pembeli = sorted(alive[y]) + sorted(NONPKP_SET)
        for e in _urut(alive[y]):
            row_ = _spt_k.loc[(e, y)]
            if not bool(row_["_lk_ok"]) or not (row_["total_aset"] > 0):
                continue
            ra_ = rng_k("penjualan_aset", e, y)
            u_ = ra_.random(3)
            if u_[0] >= PA["p_per_wp_tahun"]:
                continue
            nilai = float(row_["total_aset"]) * (PA["porsi_aset_dijual"][0] + (PA["porsi_aset_dijual"][1] - PA["porsi_aset_dijual"][0]) * u_[1])
            pemb = [b for b in _calon_pembeli if b != e]
            b = pemb[int(u_[2] * len(pemb))]
            _aset_rows.append(dict(entity_id_penjual=e, entity_id_pembeli=b, tahun_pajak=y, masa_pajak=int(ra_.integers(1, 13)),
                                   jml_dpp=nilai, jml_ppn=nilai * AS["tarif_ppn"], jml_faktur=1, _sintetis="penjualan_aset", _hapus=False))
    if _aset_rows:   # canonical order so the result does not depend on processing order (R2)
        _ar = pd.DataFrame(_aset_rows).sort_values(["tahun_pajak", "entity_id_penjual"], kind="mergesort")
        FAK = pd.concat([FAK, _ar], ignore_index=True)

# ==========================================================================
# 6. Full ground truth (every living corporate VAT taxpayer-year) plus the audit simulation
# ==========================================================================
gt_rows = []
for y in YEARS:
    for e in sorted(alive[y]):
        if (e, y) in GT:
            g = dict(GT[(e, y)]); g["evidence_ids"] = ";".join(g["evidence_ids"])
        else:
            g = dict(entity_id=e, tahun_pajak=y, true_evasion=0, tipologi="NONE", scenario_id=None, peran=None,
                     evidence_ids=None, tipologi_baru_di_test=0, injection_seed=None, observability_level=None)
        gt_rows.append(g)
GTD = pd.DataFrame(gt_rows)

rng_for("audit")
SELEKSI = AU.get("seleksi")   # the mark comes from observed data (section 8b); None = the probabilistic mechanism
UA = {}
lab = []
for g in GTD.itertuples():
    ua = rng_k("audit", g.entity_id, g.tahun_pajak).random(3)   # R2: 3 fixed draws per taxpayer-year
    if SELEKSI:
        UA[(g.entity_id, g.tahun_pajak)] = ua   # the same draw; the mark waits for the system-package tables
        continue
    if g.true_evasion == 1:
        p = AU["p_tandai_" + g.observability_level.lower()]
    else:
        p = AU["p_tandai_negatif"]
    tandai = ua[0] < p
    periksa = ua[1] < (AU["p_periksa_ditandai"] if tandai else AU["p_periksa_tidak_ditandai"])
    lbl = None
    if periksa:
        if g.true_evasion == 1:
            lbl = 1 if ua[2] < AU["p_terungkap"] else 0
        else:
            lbl = 1 if ua[2] < AU["p_salah_positif"] else 0
    lab.append(dict(entity_id=g.entity_id, tahun_pajak=g.tahun_pajak, ditandai=int(tandai), diperiksa=int(periksa),
                    alasan_terpilih=("DITANDAI" if tandai else "ACAK") if periksa else None, label_teramati=lbl))
LAB = pd.DataFrame(lab)
if not SELEKSI:
    LAB["label_teramati"] = LAB["label_teramati"].astype("Int64")

# ==========================================================================
# 7. Data-quality defects (nulls) — both options
# ==========================================================================
rng_for("kualitas_data")
def u_baris(tahap, df, cols):
    """R2: one uniform number per row, keyed by the row contents (plus an occurrence number for duplicate rows)."""
    occ = df.groupby(cols, dropna=False, sort=False).cumcount().values
    return np.array([u_k("kualitas_data", tahap, *k, o) for k, o in zip(zip(*[df[c].values for c in cols]), occ)])
for col, rate in KB["null_rate"].items():
    tb, c = col.split(".")
    df = SPT if tb == "spt" else REL
    kols = ["entity_id", "tahun_pajak"] if tb == "spt" else ["entity_id_asal", "entity_id_tujuan", "jenis_relasi", "tahun_pajak"]
    mask = u_baris(col, df, kols) < rate
    if tb == "relasi":
        mask &= (df.jenis_relasi == "KELUARGA").values
    df.loc[mask, c] = None

# ==========================================================================
# 8. Export with a physical split:
#    paket_sistem_opsiA/  -> input, train label, val label, graph (option A only)
#    paket_sistem_opsiB/  -> input, train label, val label (no entity_id)
#    paket_evaluator/     -> ground truth, test label, option B identity map
#    metadata_generator/  -> latent factors, internal scenarios, seed, configuration
# ==========================================================================
# option B is final. One system package (no entity_id). Tables keyed by entity_id and the reference graph
# are stored in metadata_generator for audit and validation only.
SB, EV, MG = (os.path.join(OUT, d) for d in ["paket_sistem", "paket_evaluator", "metadata_generator"])
SA = os.path.join(MG, "audit_entity_id")
for d in [f"{SA}/input", f"{SA}/graf_referensi", f"{SB}/input", f"{SB}/label_train", f"{SB}/label_val", EV, MG]:
    os.makedirs(d, exist_ok=True)

ENT_OUT = ENT.reset_index(drop=True)
SPT_OUT = SPT.drop(columns=["_lk_ok"])
FAK_ASET = (FAK.loc[FAK._hapus != True, "_sintetis"] == "penjualan_aset").values   # F-2: asset-row marker (audit only)
FAK_OUT = FAK[FAK._hapus != True].drop(columns=["_sintetis", "_hapus"]).reset_index(drop=True)
TRX_OUT = TRX[["entity_id", "entity_id_partner", "tahun_pajak", "masa_pajak", "jenis_transaksi", "pihak_berelasi",
               "kuantitas", "harga_satuan", "harga_pembanding", "nilai_transaksi"]].copy()
for df in [SPT_OUT, FAK_OUT, TRX_OUT, PK]:
    for c in df.columns:
        if df[c].dtype == object and c.startswith(("jml_", "total_", "ekuitas", "hpp", "beban", "nilai", "harga")):
            df[c] = pd.to_numeric(df[c], errors="coerce")
        if df[c].dtype == float and c not in ("kuantitas", "persentase_modal_disetor", "nilai_transaksi", "harga_satuan"):
            df[c] = df[c].round(0)
TRX_OUT["kuantitas"] = TRX_OUT.kuantitas.round(4)
TRX_OUT["harga_satuan"] = TRX_OUT.harga_satuan.round(2)
TRX_OUT["nilai_transaksi"] = (TRX_OUT.kuantitas * TRX_OUT.harga_satuan).round(2)   # consistent after rounding
REL_OUT = REL.copy()
for c in ["jml_modal_disetor", "nilai_utang", "bunga_utang_piutang"]:
    REL_OUT[c] = pd.to_numeric(REL_OUT[c], errors="coerce").round(0)
REL_OUT["persentase_modal_disetor"] = pd.to_numeric(REL_OUT["persentase_modal_disetor"], errors="coerce")

A = f"{SA}/input"
ENT_OUT.to_csv(f"{A}/entitas.csv", index=False)
SPT_OUT.to_csv(f"{A}/spt_tahunan.csv", index=False)
FAK_OUT.to_csv(f"{A}/faktur.csv", index=False)
REL_OUT.to_csv(f"{A}/relasi.csv", index=False)
PK.to_csv(f"{A}/pihak_ketiga.csv", index=False)
TRX_OUT.to_csv(f"{A}/transaksi.csv", index=False)

vis = {e: (n if isinstance(n, str) else k) for e, n, k in zip(ENT_OUT.entity_id, ENT_OUT.npwp, ENT_OUT.nik)}
vis_type = {e: ("NPWP" if isinstance(n, str) else "NIK") for e, n in zip(ENT_OUT.entity_id, ENT_OUT.npwp)}
B = f"{SB}/input"
ENT_OUT.drop(columns=["entity_id"]).to_csv(f"{B}/entitas.csv", index=False)
def swap(df, cols, newnames):
    d = df.copy()
    for c, nn in zip(cols, newnames):
        d[nn] = d[c].map(vis); d = d.drop(columns=[c])
    return d[[*newnames, *[c for c in d.columns if c not in newnames]]]
SPT_B = swap(SPT_OUT, ["entity_id"], ["npwp"])
FAK_B = swap(FAK_OUT, ["entity_id_penjual", "entity_id_pembeli"], ["npwp_penjual", "npwp_pembeli"])
cz = KB["cacat_npwp_opsiB"]
m0 = u_baris("faktur_000", FAK_OUT, ["entity_id_penjual", "entity_id_pembeli", "tahun_pajak", "masa_pajak"]) < cz["faktur.pembeli_000"]
FAK_B.loc[m0, "npwp_pembeli"] = "000000000000000"
REL_B = swap(REL_OUT, ["entity_id_asal", "entity_id_tujuan"], ["id_asal", "id_tujuan"])
REL_B.insert(2, "jenis_id_tujuan", REL_OUT.entity_id_tujuan.map(vis_type).values)
REL_B.insert(1, "jenis_id_asal", REL_OUT.entity_id_asal.map(vis_type).values)
hi = (REL_B.jenis_relasi == "HUB_ISTIMEWA").values
u = u_baris("hub_istimewa", REL_OUT, ["entity_id_asal", "entity_id_tujuan", "jenis_relasi", "tahun_pajak"])
nb = hi & (u < cz["relasi_hub_istimewa.partner_bukan_angka"])
REL_B.loc[nb, "id_tujuan"] = [f"PT MITRA {int(u_k('kualitas_data', 'mitra', a, t_, y_) * 9999):04d}"
                               for a, t_, y_ in zip(REL_OUT.entity_id_asal[nb], REL_OUT.entity_id_tujuan[nb], REL_OUT.tahun_pajak[nb])]
m000 = hi & (u >= cz["relasi_hub_istimewa.partner_bukan_angka"]) & (u < cz["relasi_hub_istimewa.partner_bukan_angka"] + cz["relasi_hub_istimewa.partner_000"])
REL_B.loc[m000, "id_tujuan"] = "000000000000000"
PK_B = swap(PK, ["entity_id"], ["npwp"])
TRX_B = swap(TRX_OUT, ["entity_id", "entity_id_partner"], ["npwp", "npwp_partner"])
SPT_B.to_csv(f"{B}/spt_tahunan.csv", index=False)
FAK_B.to_csv(f"{B}/faktur.csv", index=False)
REL_B.to_csv(f"{B}/relasi.csv", index=False)
PK_B.to_csv(f"{B}/pihak_ketiga.csv", index=False)
TRX_B.to_csv(f"{B}/transaksi.csv", index=False)

# ==========================================================================
# 8b. audit selection from observed data
#     Signals are computed from the system-package tables (option B) just written, without ground truth, typology, scenario,
#     or observability. Ground truth is used only after the examination (revealed or not).
# ==========================================================================
LOG_AUDIT = None
if SELEKSI:
    import seleksi_audit as _sa
    _unit = GTD[["entity_id", "tahun_pajak"]].copy()
    _unit["npwp"] = _unit.entity_id.map(vis).astype(str)
    _sig = _sa.hitung_sinyal(_unit[["npwp", "tahun_pajak"]], SPT_B.assign(npwp=SPT_B.npwp.astype(str)), FAK_B, REL_B,
                             PK_B, TRX_B, thr_t4, SELEKSI)
    assert len(_sig) == len(_unit) and (_sig.npwp.values == _unit.npwp.values).all()
    _sig.index = _unit.index
    _u = np.array([UA[(e, y)] for e, y in zip(_unit.entity_id, _unit.tahun_pajak)])
    _tandai, _skor_b, _bobot = _sa.pilih_ditandai(_sig, pd.Series(_u[:, 0], index=_unit.index), SELEKSI["porsi_kapasitas"])
    lab = []
    for i, g in enumerate(GTD.itertuples()):
        tandai = bool(_tandai.iloc[i]); ua = _u[i]
        periksa = ua[1] < (AU["p_periksa_ditandai"] if tandai else AU["p_periksa_tidak_ditandai"])
        lbl = None
        if periksa:   # examination outcome: the only place ground truth is used
            lbl = int(ua[2] < (AU["p_terungkap"] if g.true_evasion == 1 else AU["p_salah_positif"]))
        lab.append(dict(entity_id=g.entity_id, tahun_pajak=g.tahun_pajak, ditandai=int(tandai), diperiksa=int(periksa),
                        alasan_terpilih=("DITANDAI" if tandai else "ACAK") if periksa else None, label_teramati=lbl))
    LAB = pd.DataFrame(lab)
    LAB["label_teramati"] = LAB["label_teramati"].astype("Int64")
    LOG_AUDIT = pd.concat([_unit[["entity_id", "tahun_pajak"]], _sig[["npwp", "s1", "s2", "s3", "s4", "skor", "rasio_jejak", "deviasi_harga"]],
                           pd.DataFrame({"skor_bobot": _skor_b.values, "u0": _u[:, 0]}, index=_unit.index),
                           LAB[["ditandai", "diperiksa", "alasan_terpilih", "label_teramati"]].set_index(_unit.index)], axis=1)
    json.dump({str(k): v for k, v in _bobot.items()}, open(f"{MG}/bobot_seleksi_audit.json", "w"), indent=1)

tr_y, va_y, te_y = P["split"]["train"], P["split"]["val"], P["split"]["test"]
def lab_out(df, sub, name):
    b_ = df.copy(); b_.insert(0, "npwp", b_.entity_id.map(vis)); b_ = b_.drop(columns=["entity_id"])
    if SELEKSI:   # audit metadata is not a feature; only the observed label (empty = not audited)
        b_ = b_[["npwp", "tahun_pajak", "label_teramati"]]
    b_.to_csv(f"{SB}/{sub}/{name}.csv", index=False)
lab_out(LAB[LAB.tahun_pajak.isin(tr_y)], "label_train", "label_teramati_train")
lab_out(LAB[LAB.tahun_pajak.isin(va_y)], "label_val", "label_teramati_val")
LAB[LAB.tahun_pajak.isin(te_y)].to_csv(f"{EV}/label_teramati_test.csv", index=False)
if LOG_AUDIT is not None:
    LOG_AUDIT.to_csv(f"{MG}/log_audit.csv", index=False)
GTD.to_csv(f"{EV}/ground_truth.csv", index=False)
pd.DataFrame(dict(identitas_terlihat=list(vis.values()), jenis=[vis_type[e] for e in vis], entity_id=list(vis.keys()))) \
    .to_csv(f"{EV}/peta_identitas_opsiB.csv", index=False)
open(f"{EV}/BACA_DULU.txt", "w").write(
    "Paket ini HANYA untuk evaluator. Jangan dipasang, di-mount, atau dibaca oleh B2-B5 maupun ketiga implementasi MAS\n"
    "sebelum prediksi dan ranking pada tahun test selesai dan disimpan.\n")

lat_out = LAT.copy()
lat_out["sektor"] = lat_out.sektor_idx.map(lambda s: SEKTOR.nama_sektor[int(s)])
lat_out[["entity_id", "sektor", "log_ukuran_awal", "grup_usaha", "porsi_berfaktur", "posisi_rantai"]].rename(
    columns={"log_ukuran_awal": "ukuran_log_awal"}).to_csv(f"{MG}/latent_factors.csv", index=False)
pd.DataFrame(SCEN).to_csv(f"{MG}/skenario_internal.csv", index=False)
json.dump(SEEDS, open(f"{MG}/seeds.json", "w"), indent=2)
json.dump(CFG, open(f"{MG}/config_used.json", "w"), indent=2, ensure_ascii=False)
json.dump(P["split"], open(f"{MG}/split.json", "w"), indent=2)

# Neo4j graph (option A only). The BUYFROM convention follows chapter IV tables 4.8-4.9: (buyer)-[:BUYFROM]->(seller),
# so in-degree = number of buyers of the taxpayer (the taxpayer as supplier), out-degree = number of suppliers.
G = f"{SA}/graf_referensi"
for y in YEARS:
    nodes = set(FAK_OUT.loc[FAK_OUT.tahun_pajak == y, "entity_id_penjual"]) | set(FAK_OUT.loc[FAK_OUT.tahun_pajak == y, "entity_id_pembeli"]) \
        | set(REL_OUT.loc[REL_OUT.tahun_pajak == y, "entity_id_asal"]) | set(REL_OUT.loc[REL_OUT.tahun_pajak == y, "entity_id_tujuan"])
    ENT_OUT[ENT_OUT.entity_id.isin(nodes)][["entity_id", "jenis_entitas", "kd_klu", "status_pkp"]].to_csv(f"{G}/nodes_{y}.csv", index=False)
    e1 = FAK_OUT[FAK_OUT.tahun_pajak == y].groupby(["entity_id_pembeli", "entity_id_penjual"], as_index=False).agg(
        jml_dpp=("jml_dpp", "sum"), jml_ppn=("jml_ppn", "sum"), jml_faktur=("jml_faktur", "sum"))
    e1.columns = ["dari", "ke", "jml_dpp", "jml_ppn", "jml_faktur"]; e1.insert(2, "tipe", "BUYFROM")
    mp = {"SAHAM": "HAVE_SHARES_ON", "PENGURUS": "BOARD_OF", "KELUARGA": "KINSHIP", "UTANG": "HAVE_DEBT_TO", "HUB_ISTIMEWA": "RELATED_PARTY"}
    e2 = REL_OUT[REL_OUT.tahun_pajak == y][["entity_id_asal", "entity_id_tujuan", "jenis_relasi"]].copy()
    e2.columns = ["dari", "ke", "tipe"]; e2["tipe"] = e2.tipe.map(mp)
    e3 = TRX_OUT[TRX_OUT.tahun_pajak == y].groupby(["entity_id", "entity_id_partner"], as_index=False).agg(nilai=("nilai_transaksi", "sum"))
    e3.columns = ["dari", "ke", "nilai"]; e3.insert(2, "tipe", "TRANSACTS_WITH")
    pd.concat([e1, e2, e3]).to_csv(f"{G}/edges_{y}.csv", index=False)
open(f"{G}/load.cypher", "w").write("""// Muat graf satu tahun ke Neo4j (ganti {TAHUN}); file CSV ditaruh di folder import Neo4j
// Konvensi: (pembeli)-[:BUYFROM]->(penjual), seperti Bab IV Tabel 4.8-4.9.
CREATE CONSTRAINT entitas_id IF NOT EXISTS FOR (n:Entitas) REQUIRE n.entity_id IS UNIQUE;
LOAD CSV WITH HEADERS FROM 'file:///nodes_{TAHUN}.csv' AS r
MERGE (n:Entitas {entity_id: r.entity_id})
SET n.jenis = r.jenis_entitas, n.kd_klu = r.kd_klu, n.status_pkp = r.status_pkp;
LOAD CSV WITH HEADERS FROM 'file:///edges_{TAHUN}.csv' AS r
MATCH (a:Entitas {entity_id: r.dari}), (b:Entitas {entity_id: r.ke})
CALL apoc.create.relationship(a, r.tipe, {tahun: {TAHUN}, jml_dpp: toFloat(r.jml_dpp), nilai: toFloat(r.nilai)}, b) YIELD rel
RETURN count(rel);
// Catatan: membutuhkan plugin APOC.
""")
open(f"{G}/BACA_DULU.txt", "w").write(
    "Graf referensi berbasis entity_id. HANYA untuk audit generator dan validasi.\n"
    "Tidak boleh diberikan ke sistem yang diuji (Opsi B): sistem membangun graf sendiri dari hasil harmonisasi NPWP/NIK.\n"
    "Arah edge BUYFROM: pembeli -> penjual.\n")

# ==========================================================================
# 9. e-Bupot: generated LAST from the final tables, RNG substream "ebupot". It does not change other tables.
#    It does not read ground truth, labels, or scenarios. See ebupot.py and rancangan_ebupot_v2.md.
# ==========================================================================
BP21 = BP23 = None
if "ebupot" in CFG:
    import ebupot as _eb
    _ctx = dict(CFG=CFG, YEARS=YEARS, SPT=SPT_OUT.assign(_lk_ok=SPT["_lk_ok"].values), FAK=FAK_OUT, FAK_ASET=FAK_ASET, REL=REL_OUT, PK=PK,
                ENT=ENT_OUT, LAT=LAT, SEKTOR=SEKTOR, rng_k=rng_k, u_k=u_k)
    BP21, BP23 = _eb.bangkitkan(_ctx)
    BP21.to_csv(f"{A}/bupot_pph21.csv", index=False); BP23.to_csv(f"{A}/bupot_pph23_26.csv", index=False)
    _b21, _b23 = _eb.opsi_b(BP21, BP23, vis, vis_type, _ctx)
    _b21.to_csv(f"{B}/bupot_pph21.csv", index=False); _b23.to_csv(f"{B}/bupot_pph23_26.csv", index=False)

pd.to_pickle(dict(SPT=SPT, FAK=FAK_OUT, REL=REL_OUT, PK=PK, TRX=TRX_OUT, GT=GTD, LAB=LAB, SCEN=pd.DataFrame(SCEN),
                  FAK_B=FAK_B, REL_B=REL_B, alive={y: len(v) for y, v in alive.items()}, thr_t4=thr_t4, ENT=ENT_OUT,
                  BP21=BP21, BP23=BP23, FAK_ASET=FAK_ASET),
             os.path.join(MG, "_objek_validasi.pkl"))
print("selesai", {y: len(v) for y, v in alive.items()})
