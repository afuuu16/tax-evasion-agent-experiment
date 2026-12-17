"""Reproducibility check and a forced check of each T4 mode.
Usage: python uji.py config_prototipe.json output_dir_utama
Writes uji_hasil.json in output_dir_utama. It does not change the data in output_dir_utama.
"""
import sys, os, json, glob, hashlib, subprocess, tempfile
import pandas as pd

CFG_PATH, OUT = sys.argv[1], sys.argv[2]
HERE = os.path.dirname(os.path.abspath(__file__))
GEN = os.path.join(HERE, "generate.py")

def run(cfg_path, out, hashseed):
    env = dict(os.environ, PYTHONHASHSEED=str(hashseed))
    subprocess.run([sys.executable, GEN, cfg_path, out], check=True, env=env, stdout=subprocess.DEVNULL)

def digests(root):
    res = {}
    for f in sorted(glob.glob(os.path.join(root, "paket_*", "**", "*.csv"), recursive=True)):
        res[os.path.relpath(f, root)] = hashlib.sha256(open(f, "rb").read()).hexdigest()
    return res

MODE = sys.argv[3] if len(sys.argv) > 3 else "penuh"   # full: reproducibility + T4 mode + mapping; mapping: the evaluator mapping only
cfg = json.load(open(CFG_PATH))
if MODE == "penuh":
    hasil = {}
    tmp = tempfile.mkdtemp(prefix="uji_gen_")
    r2 = os.path.join(tmp, "ulang"); os.makedirs(r2)
    run(CFG_PATH, r2, 4242)
    a, b = digests(OUT), digests(r2)
    hasil["reproduksi"] = dict(file_total=len(a), file_sama=sum(1 for k in a if b.get(k) == a[k]),
                               beda=[k for k in a if b.get(k) != a[k]])

    cfg = json.load(open(CFG_PATH))
    hasil["mode_t4"] = {}
    for mode in ["SAHAM_PENGURUS", "KELUARGA", "TIDAK_ADA"]:
        c = json.loads(json.dumps(cfg))
        c["skenario"]["t4_proporsi_hubungan"] = {k: (1.0 if k == mode else 0.0) for k in ["SAHAM_PENGURUS", "KELUARGA", "TIDAK_ADA"]}
        c["skenario"]["proporsi_tipologi_per_split"]["test"] = {"T4": 1.0}
        cp = os.path.join(tmp, f"cfg_{mode}.json"); json.dump(c, open(cp, "w"))
        out = os.path.join(tmp, mode); os.makedirs(out)
        run(cp, out, 0)
        o = pd.read_pickle(os.path.join(out, "metadata_generator", "_objek_validasi.pkl"))
        S, SPT, thr = o["SCEN"], o["SPT"], o["thr_t4"]
        S = S[S.tipologi == "T4"]
        below = same = 0
        for r in S.itertuples():
            ents = r.entitas.split(";")
            pu = [float(SPT.loc[(SPT.entity_id == e) & (SPT.tahun_pajak == r.tahun_pajak), "jml_pu"].iloc[0]) for e in ents]
            below += max(pu) < thr; same += abs(sum(pu) - r.estimated_actual_turnover) < 1
        hasil["mode_t4"][mode] = dict(n=int(len(S)), observability=S.observability_level.value_counts().to_dict(),
                                      bawah_ambang=int(below), total_tetap=int(same))
    json.dump(hasil, open(os.path.join(OUT, "uji_hasil.json"), "w"), indent=1)


# --- evaluator mapping (option B): a sample prediction keyed by NPWP/NIK + year -> entity_id -> ground truth
import numpy as np
spt = pd.read_csv(os.path.join(OUT, "paket_sistem", "input", "spt_tahunan.csv"), dtype={"npwp": str})
test_years = cfg["populasi"]["split"]["test"]
pred = spt[spt.tahun_pajak.isin(test_years)][["npwp", "tahun_pajak"]].copy()
pred["skor"] = np.random.default_rng(0).random(len(pred))          # a dummy prediction, only for the mapping check
peta = pd.read_csv(os.path.join(OUT, "paket_evaluator", "peta_identitas_opsiB.csv"), dtype=str)
ambigu = int((peta.groupby("identitas_terlihat").entity_id.nunique() > 1).sum())
m = pred.merge(peta[["identitas_terlihat", "entity_id"]], left_on="npwp", right_on="identitas_terlihat", how="left")
gt = pd.read_csv(os.path.join(OUT, "paket_evaluator", "ground_truth.csv"))
j = m.merge(gt[["entity_id", "tahun_pajak", "true_evasion"]], on=["entity_id", "tahun_pajak"], how="left")
json.dump(dict(baris_prediksi=int(len(pred)), terpetakan=int(m.entity_id.notna().sum()), ambigu=ambigu,
               cocok_ground_truth=int(j.true_evasion.notna().sum())),
          open(os.path.join(OUT, "uji_pemetaan_evaluator.json"), "w"), indent=1)

print("uji selesai:", MODE)
