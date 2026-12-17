"""Shared agents (Table IX) as plain functions. A framework only wires order and state.

Each function takes `L` (model, client, data, regulation search) and `st` (case state) and
returns a state delta. Ablation drops an agent, or replaces it with a fixed order, from
`config/eksperimen.toml [ablation]`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from src.common import konfigurasi, sekarang
from src.genai.shared import prompt as P
from src.genai.shared.alat_graf import SKEMA_ALAT
from src.genai.shared.kasus import Konteks, Penyamar, id_fakta
from src.genai.shared.llm import ModelCfg, chat_alat, chat_json
from src.genai.shared.regulasi import PencariRegulasi
from src.genai.shared.skema import (
    SPESIALIS,
    CaseFileB5Evidence,
    CaseFileEvidence,
    HasilBukti,
    HasilRegulasi,
    KeputusanSupervisor,
)

URUTAN_TETAP = ["anomali", "jaringan", "regulasi", "penjelas"]  # fixed order when the supervisor is ablated
# One fixed query per red-flag type. The anchor articles come from regulasi/peta_redflag.csv.
# An empty query means anchors only.
KATA_KUNCI = {
    "siklus_faktur": "faktur pajak tidak berdasarkan transaksi yang sebenarnya",
    "faktur_tidak_wajar": "pengkreditan pajak masukan",
    "omzet_di_bawah_jejak": "surat pemberitahuan tidak benar",
    "laba_tidak_wajar": "surat ketetapan pajak kurang bayar",
    "harga_transfer_tidak_wajar": "prinsip kewajaran dan kelaziman usaha",
    "hubungan_istimewa": "hubungan istimewa",
    "pemecahan_usaha": "peredaran bruto tertentu",
    "kualitas_data": "",
    "lainnya": "kewajiban perpajakan pemeriksaan",
}


@dataclass
class Layanan:
    cfg: ModelCfg
    k: Any                    # klien chat sinkron (dibungkus pencatat)
    ctx: Konteks
    pencari: PencariRegulasi | None
    ablation: frozenset[str] = frozenset()

    @property
    def maks_giliran(self) -> int:
        return int(konfigurasi()["genai"]["maks_giliran"])


def state_awal(npwp: str) -> dict[str, Any]:
    """Case state. Every value is JSON-serializable."""
    return {"npwp": npwp, "peta_samar": {npwp: "WP"}, "profil": None, "fakta_ids": [], "hasil": {},
            "alat": {}, "kutipan": [], "riwayat": [], "giliran": 0, "rencana": [], "case_file": None,
            "rubrik": None, "review": None}


# Keys merged rather than replaced. Agents return a delta only.
GABUNG_DICT = ("hasil", "alat", "peta_samar")
GABUNG_LIST = ("fakta_ids", "riwayat")


def terapkan(st: dict[str, Any], upd: dict[str, Any]) -> dict[str, Any]:
    for k, v in upd.items():
        if k in GABUNG_DICT:
            st[k] = {**st.get(k, {}), **v}
        elif k in GABUNG_LIST:
            st[k] = st.get(k, []) + list(v)
        else:
            st[k] = v
    return st


def _temuan(st: dict[str, Any]) -> list[dict[str, Any]]:
    return [t for a in ("anomali", "jaringan") for t in st["hasil"].get(a, {}).get("temuan", [])]


# ------------------------------------------------------------------ agent


def profiling(L: Layanan, st: dict[str, Any]) -> dict[str, Any]:
    if L.ablation:
        # A2 drops ratios and graph facts. A3 keeps M01. A4 keeps graph facts.
        p = L.ctx.profil(st["npwp"], mentah="profiling" in L.ablation, tanpa_ml=False,
                         tanpa_graf="profiling" in L.ablation)
    else:
        p = L.ctx.profil(st["npwp"], mentah="profiling" in L.ablation, tanpa_ml="anomali" in L.ablation,
                         tanpa_graf="jaringan" in L.ablation)
    return {"profil": p, "fakta_ids": id_fakta(p)}


def _cfg_bukti(L: Layanan) -> ModelCfg:
    """Higher output ceiling. The number is a cap, not a target."""
    from dataclasses import replace

    from src.genai.shared import evidence_score as ev

    return replace(L.cfg, max_tokens=ev.MAKS_TOKEN_PENJELAS)


def anomali(L: Layanan, st: dict[str, Any]) -> dict[str, Any]:
    alat = L.ctx.alat_anomali(st["npwp"])
    h = chat_json(_cfg_bukti(L), L.k, "anomali", P.ANOMALI_EVIDENCE,
                  P.pesan_spesialis(st["profil"], alat), HasilBukti)
    return {"hasil": {"anomali": h}, "alat": {"anomali": alat}, "fakta_ids": id_fakta(alat)}


def jaringan(L: Layanan, st: dict[str, Any]) -> dict[str, Any]:
    """Graph agent on the triage pool: a read-only investigation with the registered graph tools."""
    samar = Penyamar(st["npwp"])
    samar.peta.update(st["peta_samar"])
    alat = L.ctx.alat_graf(st["npwp"], samar)
    g = konfigurasi()["genai"]
    batas = {"maks_pemanggilan_alat": int(g["maks_alat_graf"]), "tahun_yang_boleh": alat.tahun,
             "maks_lompatan_dari_WP": int(g["maks_lompatan_graf"]), "maks_baris_per_hasil": alat.maks_baris}
    h = chat_alat(_cfg_bukti(L), L.k, "jaringan", P.JARINGAN_EVIDENCE,
                  P.pesan_spesialis(st["profil"], {"batas": batas}),
                  SKEMA_ALAT, alat.panggil, int(g["maks_alat_graf"]), HasilBukti)
    data = {"backend": L.ctx.alat.nama, "pemanggilan": alat.n_panggil, "fakta": alat.fakta}
    return {"hasil": {"jaringan": h}, "alat": {"jaringan": data}, "fakta_ids": id_fakta(data),
            "peta_samar": samar.peta}


def kueri_regulasi(temuan: list[dict[str, Any]]) -> list[str]:
    # One fixed query per red-flag type, without the finding text. A long narrative
    # query misses the snapshot. The same queries are used for B5 and every MAS.
    q = [KATA_KUNCI[t["jenis"]] for t in temuan if KATA_KUNCI.get(t["jenis"])]
    return list(dict.fromkeys(q))[:6]


def regulasi(L: Layanan, st: dict[str, Any]) -> dict[str, Any]:
    temuan = _temuan(st)
    if not temuan or L.pencari is None:
        return {"hasil": {"regulasi": {"kutipan": []}}, "kutipan": []}
    kut = L.pencari.cari_untuk([t["jenis"] for t in temuan], kueri_regulasi(temuan))
    h = chat_json(_cfg_bukti(L), L.k, "regulasi", P.REGULASI_EVIDENCE,
                  P.pesan_regulasi(temuan, kut), HasilRegulasi)
    return {"hasil": {"regulasi": h}, "kutipan": kut}


def status_supervisor(L: Layanan, st: dict[str, Any]) -> dict[str, Any]:
    tersedia = [a for a in SPESIALIS if a not in L.ablation] + ["penjelas"]
    return {
        "giliran": st["giliran"], "maks_giliran": L.maks_giliran,
        "sudah_dijalankan": sorted(st["hasil"]), "pilihan_tersedia": tersedia,
        "hasil_spesialis": {a: ({"skor_risiko": h.get("skor_risiko"),
                                 "temuan": [t["jenis"] for t in h.get("temuan", [])],
                                 "ringkasan": h.get("ringkasan", "")} if a != "regulasi"
                                else {"jumlah_kutipan": len(h.get("kutipan", []))})
                            for a, h in st["hasil"].items()},
    }


def supervisor(L: Layanan, st: dict[str, Any]) -> dict[str, Any]:
    """Next step. LangGraph and AutoGen both call this JSON decision."""
    tersedia = [a for a in SPESIALIS if a not in L.ablation]
    if "supervisor" in L.ablation:
        sisa = [a for a in URUTAN_TETAP if a not in st["hasil"] and (a in tersedia or a == "penjelas")]
        rencana = sisa[:1] or ["penjelas"]
        keputusan = {"berikutnya": rencana, "alasan": "fixed order (supervisor ablated)"}
    elif st["giliran"] >= L.maks_giliran:
        rencana = ["penjelas"]
        keputusan = {"berikutnya": rencana, "alasan": "turn limit reached"}
    else:
        keputusan = chat_json(L.cfg, L.k, "supervisor", P.SUPERVISOR_EVIDENCE,
                              P.pesan_supervisor(st["profil"], status_supervisor(L, st)), KeputusanSupervisor)
        rencana = [a for a in keputusan["berikutnya"] if a in tersedia]
        if "penjelas" in keputusan["berikutnya"] or not rencana:
            rencana = ["penjelas"]
    return {"rencana": rencana, "giliran": st["giliran"] + 1,
            "riwayat": [{"giliran": st["giliran"] + 1, **keputusan, "dijalankan": rencana}]}


def _salin(st: dict[str, Any]) -> dict[str, Any]:
    return {**st, **{k: dict(st.get(k) or {}) for k in GABUNG_DICT}, **{k: list(st.get(k) or []) for k in GABUNG_LIST}}


def _pastikan_wajib(L: Layanan, st: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Same rule for LangGraph, AutoGen, and the OpenAI Agents SDK, all of which call the explainer:
    the graph investigation runs for every triage candidate, and regulation runs once when a red flag
    exists and has not run yet. The supervisor may still call specialists earlier. Ablated agents are skipped."""
    st2, ekstra = _salin(st), {}
    if "jaringan" not in L.ablation and "jaringan" not in st2["hasil"]:
        upd = jaringan(L, st2)
        terapkan(st2, upd)
        terapkan(ekstra, {**upd, "riwayat": [{"giliran": st.get("giliran"), "berikutnya": ["jaringan"],
                          "dijalankan": ["jaringan"], "alasan": "graph investigation is required"}]})
    if "regulasi" not in L.ablation and "regulasi" not in st2["hasil"] and L.pencari is not None and _temuan(st2):
        upd = regulasi(L, st2)
        terapkan(st2, upd)
        terapkan(ekstra, {**upd, "riwayat": [{"giliran": st.get("giliran"), "berikutnya": ["regulasi"],
                          "dijalankan": ["regulasi"],
                          "alasan": "regulation is required before the case file when a red flag exists"}]})
    return st2, ekstra


def penjelas_evidence(L: Layanan, st: dict[str, Any]) -> dict[str, Any]:
    """Explainer. The code scores valid evidence IDs. A verdict is not read.

    The explainer output cap is higher than the config default: 1,500 tokens truncated the JSON.
    """
    from src.genai.shared import evidence_score as ev

    st, ekstra = _pastikan_wajib(L, st)
    cf = chat_json(_cfg_bukti(L), L.k, "penjelas", P.PENJELAS_EVIDENCE,
                   P.pesan_penjelas(st["profil"], dict(st["hasil"]), st.get("kutipan") or [],
                                    st["alat"].get("jaringan", {}).get("fakta", [])), CaseFileEvidence)
    sah = set(st.get("fakta_ids") or []) | {k["id_pasal"] for k in st.get("kutipan") or []}
    return {**ekstra, "case_file": ev.rapikan(cf, sah), "hasil": st["hasil"]}


def langkah_sitasi(L: Layanan, st: dict[str, Any]) -> dict[str, Any]:
    """Second regulation call. The message and inputs match the paper's citation step. The score does not change."""
    import copy

    from src.genai.shared import evidence_score as ev

    cf = st.get("case_file")
    if not isinstance(cf, dict):
        return st
    hasil = st.get("hasil") or {}
    dasar = state_awal(st["npwp"])
    dasar["hasil"] = {"anomali": hasil.get("anomali") or {}, "jaringan": hasil.get("jaringan") or {}}
    dasar["fakta_ids"] = list(st.get("fakta_ids") or [])
    upd = regulasi(L, dasar)
    terapkan(dasar, upd)
    skor = cf.get("mas_evidence_score")
    salinan = copy.deepcopy(cf)
    sah = set(dasar["fakta_ids"]) | {k["id_pasal"] for k in dasar.get("kutipan") or []}
    salinan = ev.pasang_sitasi(salinan, list(salinan.get("temuan") or []),
                               dasar["hasil"].get("regulasi", {}).get("kutipan", []), sah)
    if salinan.get("mas_evidence_score") != skor:
        raise RuntimeError("citation changed the explainer score")
    keluar = copy.deepcopy(st)
    keluar["case_file"] = salinan
    keluar["kutipan"] = dasar.get("kutipan") or []
    hasil2 = dict(keluar.get("hasil") or {})
    hasil2["regulasi"] = dasar["hasil"].get("regulasi") or {"kutipan": []}
    keluar["hasil"] = hasil2
    keluar["fakta_ids"] = dasar["fakta_ids"]
    return keluar


def review(st: dict[str, Any]) -> dict[str, Any]:
    """Recorded continuation. The run does not pause for a person."""
    return {"review": {"keputusan": "approve", "oleh": "automatic (experiment run)", "waktu": sekarang()}}


# B5: one LLM and retrieval


_CATATAN_SITASI_B5 = "citations filled from B5's own choice"
_CATATAN_SITASI_REGULASI = "citations filled from the regulation agent's choice"


def b5_evidence(L: Layanan, npwp: str) -> dict[str, Any]:
    """One LLM, two calls. Anomaly facts are deterministic. Article search matches the MAS. No specialist agents."""
    from src.genai.shared import evidence_score as ev

    st = state_awal(npwp)
    terapkan(st, profiling(L, st))
    alat = L.ctx.alat_anomali(st["npwp"])
    terapkan(st, {"alat": {"anomali": alat}, "fakta_ids": id_fakta(alat)})
    analisis = chat_json(_cfg_bukti(L), L.k, "b5_analisis", P.B5_ANALISIS_EVIDENCE,
                         P.pesan_spesialis(st["profil"], alat), HasilBukti)
    temuan = [t for t in analisis.get("temuan") or [] if isinstance(t, dict)]
    kut = (L.pencari.cari_untuk([t["jenis"] for t in temuan], kueri_regulasi(temuan))
           if (L.pencari and temuan) else [])
    mentah = chat_json(_cfg_bukti(L), L.k, "b5_penjelas", P.B5_PENJELAS_EVIDENCE,
                       P.pesan_b5(st["profil"], alat, analisis, kut), CaseFileB5Evidence)
    sah = set(st.get("fakta_ids") or []) | {k["id_pasal"] for k in kut}
    cf = ev.rapikan(mentah, sah)
    skor = cf.get("mas_evidence_score")
    pilihan = [k for k in mentah.get("kutipan") or [] if isinstance(k, dict)]
    cf = ev.pasang_sitasi(cf, mentah.get("temuan") or [], pilihan, sah)
    if cf.get("mas_evidence_score") != skor:
        raise RuntimeError("attaching citations changed the B5 score")
    cf["penyesuaian_kode"] = [_CATATAN_SITASI_B5 if c == _CATATAN_SITASI_REGULASI else c
                              for c in (cf.get("penyesuaian_kode") or [])]
    cf["kutipan"] = [k for k in pilihan if k.get("id_pasal") in sah]
    terapkan(st, {"case_file": cf, "kutipan": kut, "hasil": {"b5": analisis}})
    terapkan(st, review(st))
    return st
