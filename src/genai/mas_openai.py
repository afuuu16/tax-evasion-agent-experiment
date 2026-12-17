"""Multi-agent system in the OpenAI Agents SDK. Orchestration only. Agents live in src/genai/shared.

The SDK "agents as tools" pattern: the supervisor is an SDK `Agent` that calls specialists as
`function_tool`s, with the same supervisor prompt and the same tool-calling order. There is no
approval pause and no `needs_approval`. The tool `serahkan_ke_auditor` remains. SDK tracing is off.

Usage: uv run python -m src.genai.mas_openai [--seed S ...] [--provider azure|qwen|mock] [--batas N]
"""

from __future__ import annotations

import asyncio
import json
from typing import Any

from agents import (
    Agent,
    MaxTurnsExceeded,
    ModelSettings,
    OpenAIChatCompletionsModel,
    Runner,
    function_tool,
    set_tracing_disabled,
)

from src.common import versi_pustaka
from src.genai.shared import agen
from src.genai.shared import prompt as P
from src.genai.shared.llm import AGEN, klien
from src.genai.shared.runner import argumen, jalankan

set_tracing_disabled(True)


def _penjelas(L: agen.Layanan):
    return agen.penjelas_evidence


async def _kasus(L: agen.Layanan, npwp: str, provider: str) -> dict[str, Any]:
    # An async client is created per case inside that case's event loop. A client shared across
    # threads (--paralel) with asyncio.run per case raises "Event loop is closed".
    k = klien(provider, asinkron=True)
    try:
        return await _kasus_inti(L, npwp, OpenAIChatCompletionsModel(model=L.cfg.model, openai_client=k))
    finally:
        tutup = getattr(k, "close", None)          # the mock client has no close
        if tutup is not None:
            hasil = tutup()
            if asyncio.iscoroutine(hasil):
                await hasil


async def _kasus_inti(L: agen.Layanan, npwp: str, model: OpenAIChatCompletionsModel) -> dict[str, Any]:
    st = agen.state_awal(npwp)
    agen.terapkan(st, agen.profiling(L, st))           # START, then profile, before the supervisor, as in the other systems

    async def jalan(f: Any) -> str:
        upd = await asyncio.to_thread(f, L, st)
        agen.terapkan(st, upd)
        # The same summary the LangGraph and AutoGen supervisors see.
        return json.dumps(agen.status_supervisor(L, st), ensure_ascii=False)

    @function_tool
    async def periksa_anomali() -> str:
        """Agent anomali: skor model numerik dan fitur yang menyimpang dari usaha sejenis."""
        return await jalan(agen.anomali)

    @function_tool
    async def periksa_jaringan() -> str:
        """Agent jaringan: investigasi graf dengan alat (siklus faktur, sepengendali, kerabat, ambang)."""
        return await jalan(agen.jaringan)

    @function_tool
    async def cari_regulasi() -> str:
        """Agent regulasi: pasal untuk red flag yang sudah ditemukan."""
        return await jalan(agen.regulasi)

    @function_tool
    async def susun_case_file() -> str:
        """Agent penjelas: susun case file dari semua bukti."""
        return await jalan(_penjelas(L))

    @function_tool
    async def serahkan_ke_auditor() -> str:
        """Catat bahwa berkas sudah disusun. Tidak menahan run."""
        return "berkas selesai"

    alat = [periksa_anomali, periksa_jaringan, cari_regulasi, susun_case_file, serahkan_ke_auditor]
    instruksi = P.SUPERVISOR_ALAT_EVIDENCE
    sup = Agent(name="supervisor", instructions=instruksi, tools=alat, model=model,
                model_settings=ModelSettings(temperature=L.cfg.temperature, max_tokens=L.cfg.max_tokens,
                                             parallel_tool_calls=True))
    masukan = P.pesan_supervisor(st["profil"], agen.status_supervisor(L, st))
    tok = AGEN.set("supervisor")
    try:
        try:
            r = await Runner.run(sup, masukan, max_turns=L.maks_giliran + 3)
            while r.interruptions:
                state = r.to_state()
                for it in r.interruptions:
                    state.approve(it)
                r = await Runner.run(sup, state, max_turns=L.maks_giliran + 3)
            akhir = str(r.final_output)[:200]
        except MaxTurnsExceeded:
            akhir = "batas giliran tercapai"
    finally:
        AGEN.reset(tok)
    if st["case_file"] is None:
        agen.terapkan(st, _penjelas(L)(L, st))
    st = agen.langkah_sitasi(L, st)
    st["framework"] = {"keluaran_akhir_supervisor": akhir, "alat_dipanggil": sorted(st["hasil"])}
    return st


def kasus_dengan(provider: str):
    def kasus(L: agen.Layanan, npwp: str) -> dict[str, Any]:
        return asyncio.run(_kasus(L, npwp, provider))
    return kasus


if __name__ == "__main__":
    a = argumen()
    jalankan("mas_openai", kasus_dengan(a.provider), a,
             framework={"nama": "OpenAI Agents SDK", **versi_pustaka(["openai-agents"]),
                        "tracing": "dimatikan", "supervisor": "SUPERVISOR_ALAT_EVIDENCE"})
