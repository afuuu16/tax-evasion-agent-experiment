"""Run B5 or one multi-agent system on the triage pool, then write the shared output contract.

The pool is the existing B4 ranking. Inside the pool the score mixes the in-pool B4 percentile
with the evidence score. Outside the pool the sort key is 0.999 times the population percentile.

Each run writes predictions.csv, case_files.jsonl, trace.jsonl, populasi.json, and config.json.
A `--batas N` run and every `mock` provider run go to results/_uji/ and stay out of the tables.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from src.common import (
    WIB,
    Stopwatch,
    buat_folder_run,
    daftar_seed,
    folder_hasil,
    konfigurasi,
    sekarang,
    simpan_config,
    simpan_prediksi,
)
from src.genai.shared import populasi
from src.genai.shared.agen import Layanan
from src.genai.shared.kasus import Konteks
from src.genai.shared.llm import JEJAK, Jejak, biaya_usd, klien, model_cfg
from src.genai.shared.regulasi import PencariRegulasi

FungsiKasus = Callable[[Layanan, str], dict[str, Any]]


def argumen(dengan_ablation: bool = False) -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, nargs="*", help="default: every seed in config")
    ap.add_argument("--provider", default=os.getenv("LLM_PROVIDER", "azure"), choices=["azure", "qwen", "mock"])
    ap.add_argument("--graf", default=os.getenv("GRAF_BACKEND", "neo4j"), choices=["neo4j", "networkx"])
    ap.add_argument("--regulasi", default=None, choices=["law_analyzer", "mock"],
                    help="default: REGULASI_BACKEND in .env")
    ap.add_argument("--batas", type=int, default=None, help="only the first N cases (trial run, outside the tables)")
    ap.add_argument("--paralel", type=int, default=4, help="cases processed at the same time")
    ap.add_argument("--lanjut", type=Path, default=None,
                    help="resume one run folder (one seed). Without this, an unfinished official run "
                         "for the same system and seed resumes automatically")
    ap.add_argument("--berhenti-pukul", default=None,
                    help="local HH:MM: do not start a new case after this time; the run stops cleanly "
                         "(no predictions.csv) and can resume on any machine")
    ap.add_argument("--baru", action="store_true", help="start a new run even if an unfinished run exists")
    ap.add_argument("--tanpa-ulang-gagal", action="store_true",
                    help="when resuming, do not retry cases whose case file failed")
    if dengan_ablation:
        ap.add_argument("--ablation", choices=list(konfigurasi()["ablation"]), default=None)
    return ap.parse_args()


def _run_belum_selesai(sistem: str, seed: int) -> Path | None:
    f = folder_hasil() / sistem / f"seed_{seed}"
    if (f / "run_meta.json").is_file() and not (f / "predictions.csv").is_file():
        return f
    return None


def _sha_berkas(*jalur: Path) -> str:
    h = hashlib.sha256()
    for p in jalur:
        # Line endings are normalized so the fingerprint matches CRLF and LF.
        h.update(p.read_bytes().replace(b"\r\n", b"\n") if p.exists() else b"-")
    return h.hexdigest()[:16]


def _meta(a: argparse.Namespace, cfg: Any, k_agen: int, ablation: frozenset[str], kasus: list[str],
          jalur_ml: str) -> dict[str, Any]:
    """Everything that must match before a run may resume. Finished cases stay comparable."""
    akar = folder_hasil().parent.parent
    return {"model": cfg.publik(), "graf": a.graf, "regulasi": PencariRegulasi(a.regulasi).backend,
            "k_agen": k_agen, "jalur_ml": jalur_ml, "ablation": sorted(ablation), "sha256_kasus": hashlib.sha256(
                "\n".join(kasus).encode()).hexdigest()[:16],
            "sha256_config": _sha_berkas(akar / "config" / "eksperimen.toml"),
            "sha256_regulasi": _sha_berkas(akar / "regulasi" / "peta_redflag.csv",
                                           akar / "regulasi" / "teks_jangkar.json",
                                           akar / "regulasi" / "snapshot_jdih.json")}


def _baca_jsonl(f: Path) -> list[dict[str, Any]]:
    """The last line can be cut off if the process is killed. Skip a line that is not complete JSON."""
    out = []
    if f.exists():
        for b in f.read_text(encoding="utf-8").splitlines():
            if b.strip():
                try:
                    out.append(json.loads(b))
                except json.JSONDecodeError:
                    continue
    return out


def _siapkan_lanjut(out: Path, ulang_gagal: bool) -> set[str]:
    """Finished cases. Failed cases are optionally moved to percobaan_gagal.jsonl so they are retried."""
    fcf, ftr = out / "case_files.jsonl", out / "trace.jsonl"
    hasil = _baca_jsonl(fcf)
    unik: dict[str, dict[str, Any]] = {}
    for h in hasil:
        unik[h["case_id"]] = h                       # a duplicate keeps the last copy
    gagal = {c for c, h in unik.items() if not h.get("valid")} if ulang_gagal else set()
    if gagal or len(unik) != len(hasil) or (fcf.exists() and len(hasil) != len(
            [b for b in fcf.read_text(encoding="utf-8").splitlines() if b.strip()])):
        if gagal:
            with (out / "percobaan_gagal.jsonl").open("a", encoding="utf-8") as f:
                for c in sorted(gagal):
                    f.write(json.dumps(unik[c], ensure_ascii=False, default=str) + "\n")
        tr = [t for t in _baca_jsonl(ftr) if t.get("case_id") not in gagal]
        for berkas, baris in ((fcf, [h for c, h in unik.items() if c not in gagal]), (ftr, tr)):
            tmp = berkas.with_suffix(".tmp")
            tmp.write_text("".join(json.dumps(x, ensure_ascii=False, default=str) + "\n" for x in baris),
                           encoding="utf-8")
            tmp.replace(berkas)
    return set(unik) - gagal


def _folder(sistem: str, seed: int, uji: bool, lanjut: Path | None, baru: bool = False) -> Path:
    if lanjut:
        return lanjut
    if not uji:
        lama = None if baru else _run_belum_selesai(sistem, seed)
        if lama is not None:
            print(f"{sistem} seed {seed}: resuming unfinished run {lama}")
            return lama
        return buat_folder_run(sistem, seed)
    import datetime as dt
    f = folder_hasil() / "_uji" / sistem / f"{dt.datetime.now(WIB):%Y-%m-%d-%H%M%S}-seed{seed}"
    f.mkdir(parents=True)
    return f


BATAS_WAKTU: list[dt.datetime] = []          # set when --berhenti-pukul is used
KODE_BERHENTI_TERJADWAL = 3
KODE_GAGAL_BANYAK = 4


def _lewat_batas() -> bool:
    return bool(BATAS_WAKTU) and dt.datetime.now() >= BATAS_WAKTU[0]


def _satu(L: Layanan, fungsi: FungsiKasus, kunci: threading.Lock, fcf: Path, ftr: Path, npwp: str) -> None:
    if _lewat_batas():
        return                                       # this case waits for the next session
    j = Jejak(npwp)
    tok = JEJAK.set(j)
    t0 = time.perf_counter()
    galat, st = None, None
    try:
        st = fungsi(L, npwp)
    except Exception as e:  # noqa: BLE001 - a failure is recorded in the failure rate
        galat = f"{type(e).__name__}: {str(e)[:500]}"
    finally:
        JEJAK.reset(tok)
    cf = (st or {}).get("case_file")
    baris = {"case_id": npwp, "valid": cf is not None and galat is None, "galat": galat,
             "detik": round(time.perf_counter() - t0, 3), "token": j.total(),
             "case_file": cf, "rubrik": (st or {}).get("rubrik"), "fakta_ids": (st or {}).get("fakta_ids", []),
             "kutipan_ids": [k["id_pasal"] for k in (st or {}).get("kutipan", [])],
             "riwayat": (st or {}).get("riwayat", []), "review": (st or {}).get("review"),
             "framework": (st or {}).get("framework")}
    baris["hasil_agen"] = (st or {}).get("hasil") or {}
    with kunci:
        with fcf.open("a", encoding="utf-8") as f:
            f.write(json.dumps(baris, ensure_ascii=False, default=str) + "\n")
        with ftr.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"case_id": npwp, "panggilan": j.panggilan}, ensure_ascii=False) + "\n")


def jalankan(sistem: str, fungsi: FungsiKasus, a: argparse.Namespace, framework: dict[str, Any],
             ablation: frozenset[str] = frozenset()) -> None:
    g = konfigurasi()["genai"]
    cfg = model_cfg(a.provider)
    for seed in a.seed or daftar_seed():
        mulai, sw = sekarang(), Stopwatch()
        pop = populasi.bangun_v4(seed, a.graf)
        pop.ringkasan["alasan_jalur"] = "Top-k is the B4 ranking; the B4 percentile is computed inside the pool"
        k_agen = len(pop.top)
        kasus = pop.top[: a.batas] if a.batas else pop.top
        L = Layanan(cfg=cfg, k=klien(a.provider), ctx=Konteks(seed, a.graf, pop),
                    pencari=PencariRegulasi(a.regulasi), ablation=ablation)
        if a.lanjut and len(a.seed or daftar_seed()) > 1:
            raise SystemExit("--lanjut is for one seed; without --lanjut an interrupted run resumes automatically")
        out = _folder(sistem, seed, bool(a.batas) or a.provider == "mock", a.lanjut, a.baru)
        fcf, ftr = out / "case_files.jsonl", out / "trace.jsonl"
        meta = _meta(a, cfg, k_agen, ablation, kasus, pop.jalur)
        (out / "populasi.json").write_text(json.dumps(pop.meta(), ensure_ascii=False, indent=1), encoding="utf-8")
        fm = out / "run_meta.json"
        if fm.exists():
            lama = json.loads(fm.read_text(encoding="utf-8"))
            beda = sorted(k for k in meta if lama.get(k) != meta[k])
            if beda:
                raise SystemExit(f"Run {out} cannot resume: these fields differ: {beda}. "
                                 "Restore the original settings or start a new run with --baru.")
        else:
            lama = {**meta, "dibuat": sekarang(), "sesi": []}
        sesi = {"mulai": sekarang()}
        lama.setdefault("sesi", []).append(sesi)
        fm.write_text(json.dumps(lama, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
        sudah = _siapkan_lanjut(out, not a.tanpa_ulang_gagal) if fcf.exists() else set()
        if sudah:
            print(f"{sistem} seed {seed}: {len(sudah)} cases already finished, {len(set(kasus) - sudah)} left")
        kunci = threading.Lock()

        BATAS_WAKTU.clear()
        if a.berhenti_pukul:
            j_, m_ = map(int, a.berhenti_pukul.split(":"))
            BATAS_WAKTU.append(dt.datetime.now().replace(hour=j_, minute=m_, second=0, microsecond=0))
        sisa = [n for n in kasus if n not in sudah]
        with ThreadPoolExecutor(max_workers=max(1, a.paralel)) as ex:
            for i, fu in enumerate(as_completed([ex.submit(_satu, L, fungsi, kunci, fcf, ftr, n) for n in sisa]), 1):
                fu.result()
                if i % 10 == 0 or i == len(sisa):
                    print(f"{sistem} seed {seed}: {i + len(sudah)}/{len(kasus)} cases")

        hasil = _baca_jsonl(fcf)
        sesi.update({"selesai": sekarang(), "kasus_tersimpan": len(hasil), "detik": sw.detik()})
        fm.write_text(json.dumps(lama, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
        belum = set(kasus) - {h["case_id"] for h in hasil}
        if belum:
            print(f"{sistem} seed {seed}: scheduled stop ({a.berhenti_pukul}), {len(hasil)}/{len(kasus)} cases "
                  f"saved in {out}. Resume with the same command on any machine.")
            raise SystemExit(KODE_BERHENTI_TERJADWAL)
        n_gagal = sum(not h["valid"] for h in hasil)
        if not a.batas and n_gagal > max(2, 0.02 * len(kasus)):
            print(f"{sistem} seed {seed}: {n_gagal} cases failed (> 2%). predictions.csv was NOT written. "
                  "Check the cause (see galat in case_files.jsonl), then run the same command: "
                  "failed cases are retried automatically.")
            raise SystemExit(KODE_GAGAL_BANYAK)
        from src.genai.shared import evidence_score as ev
        from src.genai.shared.prompt import sidik_b5_evidence
        w_b4, w_mas = ev.bobot()
        _skor, tabel_evidence = ev.susun_populasi(pop.skor_ml, hasil, w_b4, w_mas, dasar="kolam")
        if sistem == "b5":
            aturan = ("b5: one LLM, two calls; article search uses a fixed query; "
                      "the model chooses its own citations; B4 percentile inside the pool; "
                      "score = 1 + 0.5 x pool percentile + 0.5 x evidence score/100.")
            sidik = sidik_b5_evidence()
        elif sistem.startswith("ablation_"):
            aturan = ("ablation: one role removed; B4 percentile inside the pool; "
                      "score = 1 + 0.5 x pool percentile + 0.5 x evidence score/100. No citation step.")
            sidik = ev.sidik_prompt()
        else:
            aturan = ("MAS: B4 percentile inside the pool; "
                      "score = 1 + 0.5 x pool percentile + 0.5 x evidence score/100; "
                      "citations are attached in the same pass without changing the score.")
            sidik = ev.sidik_prompt()
        ekstra_skor = ev.ringkas(tabel_evidence, w_b4, w_mas)
        ekstra_skor["sidik_prompt"] = sidik
        ekstra_skor["dasar_persentil"] = "kolam"
        tot: dict[str, float] = {}
        for h in hasil:
            for k, v in h["token"].items():
                tot[k] = tot.get(k, 0) + v
        biaya = biaya_usd(a.provider, {"input": 0, "output": 0, "embedding": 0, **tot})
        if not a.batas:
            if tabel_evidence is not None:
                kolom = ["case_id", "score", "b4_rank", "b4_score", "b4_percentile",
                         "mas_evidence_score", "s_final", "final_rank"]
                if "b4_percentile_populasi" in tabel_evidence.columns:
                    kolom.insert(5, "b4_percentile_populasi")
                simpan_prediksi(out, seed, tabel_evidence[kolom].reset_index(drop=True))
                ev.tulis(out, tabel_evidence)
        simpan_config(out, sistem, seed, {
            "_mulai": mulai, "model": cfg.publik(), "framework": framework,
            "graf_backend": a.graf, "regulasi_backend": L.pencari.backend if L.pencari else None,
            "populasi": pop.meta(), "k_agen": k_agen, "k_agen_aturan": g["k_agen"],
            "aturan_skor": aturan, **ekstra_skor,
            "batas_graf": {k: g[k] for k in ("maks_alat_graf", "maks_lompatan_graf", "maks_entitas_alat",
                                             "tahun_graf_sebelum")},
            "maks_giliran": g["maks_giliran"],
            "ablation": sorted(ablation),
            "kasus_diproses_llm": len(hasil), "case_file_gagal": sum(not h["valid"] for h in hasil),
            "token": tot, "biaya_llm_usd": round(biaya, 6), "waktu_detik": round(sum(x.get("detik", 0.0) for x in lama["sesi"]), 1),
            "run_uji_batas": a.batas,
        })
        if tabel_evidence is not None and not a.batas:
            from src.evaluate import nilai_run
            from src.genai.shared import evidence_score as ev
            nilai_run(out)
            ev.tulis_ringkasan(out, seed)
        print(f"{sistem} seed {seed} finished: {len(hasil)} cases, failed {sum(not h['valid'] for h in hasil)}, "
              f"tokens {tot}, cost USD {biaya:.4f} -> {out}")
