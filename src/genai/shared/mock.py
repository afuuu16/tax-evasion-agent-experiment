"""Offline LLM client (provider `mock`): deterministic, no network, shaped like the OpenAI client.

It checks the B5 and multi-agent wiring (output contract, state, routing, traces) before Azure or Qwen.
Answers are simple rules over facts in the prompt. The scores are not a research result.
"""

from __future__ import annotations

import json
import os
import re
import time
from typing import Any

from openai.types.chat import ChatCompletion
from openai.types.create_embedding_response import CreateEmbeddingResponse


def _blok(teks: str) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for b in re.split(r"(?m)^## ", teks):
        if not b.strip():
            continue
        judul, _, isi = b.partition("\n")
        try:
            out[judul.strip()] = json.loads(isi)
        except json.JSONDecodeError:
            out[judul.strip()] = isi
    return out


def _fakta(obj: Any) -> dict[str, Any]:
    """Every fact {id: item} anywhere in the object."""
    hasil: dict[str, Any] = {}
    if isinstance(obj, dict):
        if "id" in obj and ("nilai" in obj or "jumlah" in obj):
            hasil[str(obj["id"])] = obj
        for v in obj.values():
            hasil.update(_fakta(v))
    elif isinstance(obj, list):
        for v in obj:
            hasil.update(_fakta(v))
    return hasil


def _jawab_json(peran: str, pengguna: str) -> dict[str, Any]:
    b = _blok(pengguna)
    f = _fakta(b)
    if peran == "supervisor":
        st = b.get("Status pemeriksaan", {})
        sudah, ada = set(st.get("sudah_dijalankan", [])), st.get("pilihan_tersedia", [])
        sisa = [a for a in ["anomali", "jaringan", "regulasi"] if a in ada and a not in sudah]
        n = 2 if os.getenv("MOCK_PARALEL") and not sudah else 1  # exercise the parallel branch
        return {"berikutnya": sisa[:n] or ["penjelas"], "alasan": "mock: specialists not yet run"}
    if peran == "anomali_evidence":
        ids = [i for i in f if i.startswith("A") and i != "A01"]
        if not ids:
            return {"temuan": [], "ringkasan": "mock anomali evidence", "tidak_tersedia": "hanya persentil model"}
        return {"temuan": [{"jenis": "laba_tidak_wajar", "arah": "belum_cukup",
                            "uraian": "Deviasi fitur terhadap median sektor.", "bukti": ids[:2],
                            "sumber": "alat anomali",
                            "hubungan": "menyimpang dari usaha sejenis; belum menjelaskan penggelapan",
                            "kekuatan": "rendah", "keterbatasan": "anomali tunggal bukan bukti penggelapan"}],
                "ringkasan": "mock anomali evidence", "tidak_tersedia": ""}
    if peran == "penjelas_evidence":
        hasil = b.get("Hasil agent spesialis", {})
        ids = [i for h in hasil.values() if isinstance(h, dict) for t in h.get("temuan", [])
               for i in t.get("bukti", []) if i not in ("M01", "A01")]
        kut = [k["id_pasal"] for k in b.get("Daftar kutipan", []) if isinstance(k, dict)]
        pakai = list(dict.fromkeys(ids + kut))
        if not pakai:
            dim = [{"nama": n, "status": "tidak_tersedia", "skor": None, "bukti": [],
                    "alasan": "tidak ada ID sah"} for n in
                   ("kekuatan_bukti", "koroborasi", "relevansi_pajak", "keandalan")]
            return {"temuan": [], "dimensi": dim, "kontradiksi": [], "fakta": "mock", "indikasi": "mock",
                    "inferensi": "mock", "keterbatasan": "keluaran mock, data tidak cukup"}
        dim = [{"nama": n, "status": "tersedia", "skor": 60, "bukti": pakai[:3], "alasan": "mock"}
               for n in ("kekuatan_bukti", "koroborasi", "relevansi_pajak", "keandalan")]
        return {"temuan": [{"jenis": "laba_tidak_wajar", "arah": "belum_cukup", "uraian": "mock",
                            "bukti": pakai[:3], "sumber": "paket kasus",
                            "hubungan": "ID dari paket, bukan hubungan yang dikarang",
                            "kekuatan": "sedang", "keterbatasan": "keluaran mock"}],
                "dimensi": dim, "kontradiksi": [], "fakta": "mock", "indikasi": "mock",
                "inferensi": "mock", "keterbatasan": "keluaran mock"}
    if peran == "regulasi":
        rf = b.get("Red flag yang ditemukan", [])
        kut = b.get("Daftar kutipan (hasil pencarian)", [])
        if not rf or not kut:
            return {"kutipan": []}
        return {"kutipan": [{"id_pasal": k["id_pasal"], "jenis": rf[0]["jenis"], "alasan": "mock"}
                            for k in kut[:2]]}
    if peran == "b5_analisis":
        anom = [i for i in f if i.startswith("A") and i != "A01"]
        prof = [i for i in f if i.startswith("F")]
        ids = (anom[:1] + prof[:1]) or anom[:1] or prof[:1]
        if not ids:
            return {"temuan": [], "ringkasan": "mock b5 tanpa fakta", "tidak_tersedia": "tanpa deviasi dan profil"}
        return {"temuan": [{"jenis": "laba_tidak_wajar", "arah": "belum_cukup",
                            "uraian": "Deviasi fitur bersama profil.", "bukti": ids[:2],
                            "sumber": "profil dan deviasi fitur",
                            "hubungan": "menyimpang dari usaha sejenis; belum menjelaskan penggelapan",
                            "kekuatan": "rendah", "keterbatasan": "bukan bukti penggelapan"}],
                "ringkasan": "mock b5 analisis", "tidak_tersedia": ""}
    if peran == "b5_penjelas":
        mentah_analisis = b.get("Analisis")
        analisis: dict[str, Any] = mentah_analisis if isinstance(mentah_analisis, dict) else {}
        temuan_mentah = analisis.get("temuan")
        temuan_a: list[Any] = temuan_mentah if isinstance(temuan_mentah, list) else []
        ids = [i for t in temuan_a if isinstance(t, dict) for i in t.get("bukti", []) if i not in ("M01", "A01")]
        jenis = "laba_tidak_wajar"
        if temuan_a and isinstance(temuan_a[0], dict):
            jenis = temuan_a[0].get("jenis") or jenis
        kut = [k for k in b.get("Daftar kutipan", []) if isinstance(k, dict) and k.get("id_pasal")]
        if not ids:
            dim = [{"nama": n, "status": "tidak_tersedia", "skor": None, "bukti": [],
                    "alasan": "tidak ada ID sah"} for n in
                   ("kekuatan_bukti", "koroborasi", "relevansi_pajak", "keandalan")]
            return {"temuan": [], "dimensi": dim, "kontradiksi": [], "fakta": "mock", "indikasi": "mock",
                    "inferensi": "mock", "keterbatasan": "keluaran mock, data tidak cukup", "kutipan": []}
        dim = [{"nama": n, "status": "tersedia", "skor": 60, "bukti": ids[:3], "alasan": "mock"}
               for n in ("kekuatan_bukti", "koroborasi", "relevansi_pajak", "keandalan")]
        pilihan = [{"id_pasal": kut[0]["id_pasal"], "jenis": jenis, "alasan": "mock"}] if kut else []
        pilihan.append({"id_pasal": "JDIH:palsu:pasal-9", "jenis": jenis, "alasan": "bukan daftar"})
        return {"temuan": [{"jenis": jenis, "arah": "belum_cukup", "uraian": "mock",
                            "bukti": ids[:3], "sumber": "paket kasus",
                            "hubungan": "ID dari paket, bukan hubungan yang dikarang",
                            "kekuatan": "sedang", "keterbatasan": "keluaran mock"}],
                "dimensi": dim, "kontradiksi": [], "fakta": "mock", "indikasi": "mock",
                "inferensi": "mock", "keterbatasan": "keluaran mock", "kutipan": pilihan}
    return {}


def _jawab_graf(pesan: list[dict[str, Any]], kw: dict[str, Any], n_in: int) -> ChatCompletion:
    """Fake graph investigation: a fixed tool order, then findings from the tool results."""
    hasil = []
    for m in pesan:
        if m.get("role") == "tool":
            try:
                hasil.append(json.loads(m["content"]))
            except (TypeError, json.JSONDecodeError):
                pass
    if kw.get("tool_choice") != "none" and len(hasil) < 3:
        pengguna = next((m.get("content") for m in pesan if m.get("role") == "user"), "") or ""
        thn = (_blok(str(pengguna)).get("Hasil alat", {}).get("batas", {}).get("tahun_yang_boleh") or [0])[-1]
        langkah = [("siklus_faktur", {"entitas": "WP", "tahun": thn}),
                   ("tetangga", {"entitas": "WP", "relasi": "sepengendali", "tahun": thn}),
                   ("tetangga", {"entitas": "WP", "relasi": "faktur_keluar", "tahun": thn})][len(hasil)]
        return _respons(None, [{"id": f"call_g{len(hasil)}", "type": "function",
                                "function": {"name": langkah[0], "arguments": json.dumps(langkah[1])}}],
                        n_in, kw["model"])
    t = []
    sistem = next((m.get("content") for m in pesan if m.get("role") == "system"), "") or ""
    for h in hasil:
        if h.get("alat") == "siklus_faktur" and h.get("jumlah"):
            t.append({"jenis": "siklus_faktur", "uraian": "Ada mitra dalam siklus faktur.", "bukti": [h["id"]],
                      "kekuatan": "tinggi"})
        if h.get("alat") == "tetangga" and h.get("argumen", {}).get("relasi") == "sepengendali" and h.get("jumlah"):
            t.append({"jenis": "hubungan_istimewa", "uraian": "Ada badan sepengendali.", "bukti": [h["id"]],
                      "kekuatan": "sedang"})
    if "jaringan_evidence" in str(sistem):
        lengkap = [{**x, "arah": "mendukung", "sumber": "alat graf",
                    "hubungan": "hasil alat pada giliran ini, bukan hubungan yang dikarang",
                    "keterbatasan": "satu pola graf belum membuktikan penggelapan"} for x in t]
        isi = {"temuan": lengkap, "ringkasan": "mock graph investigation",
               "tidak_tersedia": "" if lengkap else "the tool found no pattern"}
    else:
        isi = {"temuan": [], "ringkasan": "mock graph investigation", "tidak_tersedia": "unexpected role"}
    return _respons(json.dumps(isi, ensure_ascii=False), None, n_in, kw["model"])


def _respons(isi: str | None, panggilan: list[dict[str, Any]] | None, n_in: int, model: str) -> ChatCompletion:
    msg: dict[str, Any] = {"role": "assistant", "content": isi}
    if panggilan:
        msg["tool_calls"] = panggilan
    return ChatCompletion.model_validate({
        "id": f"mock-{time.time_ns()}", "object": "chat.completion", "created": int(time.time()), "model": model,
        "choices": [{"index": 0, "finish_reason": "tool_calls" if panggilan else "stop", "message": msg}],
        "usage": {"prompt_tokens": n_in, "completion_tokens": max(1, len(isi or "x") // 4),
                  "total_tokens": n_in + max(1, len(isi or "x") // 4)},
    })


def jawab(**kw: Any) -> ChatCompletion:
    pesan = kw["messages"]
    teks_semua = json.dumps(pesan, ensure_ascii=False, default=str)
    n_in = len(teks_semua) // 4
    sistem = next((m.get("content") for m in pesan if m.get("role") in ("system", "developer")), "") or ""
    peran = re.search(r"Peran: (\w+)", str(sistem))
    peran_s = peran.group(1) if peran else ""
    alat = [t["function"]["name"] for t in (kw.get("tools") or []) if t.get("type") == "function"]
    if "siklus_faktur" in alat:  # shared graph-tool loop (llm.chat_alat)
        return _jawab_graf(pesan, kw, n_in)
    if alat:  # tool-calling supervisor (OpenAI Agents SDK)
        sudah = {c["function"]["name"] for m in pesan if m.get("role") == "assistant"
                 for c in (m.get("tool_calls") or [])}
        for nama in ["periksa_anomali", "periksa_jaringan", "cari_regulasi", "susun_case_file",
                     "serahkan_ke_auditor"]:
            if nama in alat and nama not in sudah:
                return _respons(None, [{"id": f"call_{nama}", "type": "function",
                                        "function": {"name": nama, "arguments": "{}"}}], n_in, kw["model"])
        return _respons("SELESAI", None, n_in, kw["model"])
    pengguna = next((m.get("content") for m in reversed(pesan) if m.get("role") == "user"), "") or ""
    if "Keluaran tidak valid" in str(pengguna):
        pengguna = next((m.get("content") for m in pesan if m.get("role") == "user"), "")
    return _respons(json.dumps(_jawab_json(peran_s, str(pengguna)), ensure_ascii=False), None, n_in, kw["model"])


class _Completions:
    def __init__(self, asinkron: bool) -> None:
        self.asinkron = asinkron

    def create(self, **kw: Any) -> Any:
        if self.asinkron:
            async def _a() -> ChatCompletion:
                return jawab(**kw)
            return _a()
        return jawab(**kw)


class _Chat:
    def __init__(self, asinkron: bool) -> None:
        self.completions = _Completions(asinkron)


class _Embeddings:
    def __init__(self, asinkron: bool) -> None:
        self.asinkron = asinkron

    def create(self, **kw: Any) -> Any:
        inp = kw["input"] if isinstance(kw["input"], list) else [kw["input"]]
        r = CreateEmbeddingResponse.model_validate({
            "object": "list", "model": kw["model"],
            "data": [{"object": "embedding", "index": i, "embedding": [float(len(t) % 7), 1.0]}
                     for i, t in enumerate(inp)],
            "usage": {"prompt_tokens": sum(len(t) // 4 for t in inp), "total_tokens": sum(len(t) // 4 for t in inp)}})
        if self.asinkron:
            async def _a() -> CreateEmbeddingResponse:
                return r
            return _a()
        return r


class KlienMock:
    def __init__(self, asinkron: bool = False) -> None:
        self.chat = _Chat(asinkron)
        self.embeddings = _Embeddings(asinkron)
        self.base_url = "mock://"
        self.api_key = "mock"
