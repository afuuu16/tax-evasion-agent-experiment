"""Multi-agent system in AutoGen (autogen-agentchat). Orchestration only. Agents live in src/genai/shared.

Each shared agent is a `BaseChatAgent`. A `SelectorGroupChat` follows the shared supervisor decision
(the same JSON protocol as LangGraph). AutoGen runs the chosen specialists one at a time.
There is no `UserProxyAgent`. After the explainer, the selector returns None and
`SourceMatchTermination(["penjelas"])` ends the team.

Usage: uv run python -m src.genai.mas_autogen [--seed S ...] [--provider azure|qwen|mock] [--batas N]
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import Callable, Sequence
from functools import partial
from typing import Any

from autogen_agentchat.agents import BaseChatAgent
from autogen_agentchat.base import Response
from autogen_agentchat.conditions import MaxMessageTermination, SourceMatchTermination
from autogen_agentchat.messages import BaseChatMessage, TextMessage
from autogen_agentchat.teams import SelectorGroupChat
from autogen_core import CancellationToken
from autogen_ext.models.replay import ReplayChatCompletionClient

from src.common import versi_pustaka
from src.genai.shared import agen
from src.genai.shared.runner import argumen, jalankan

NAMA_AGEN = {"anomali": "anomali", "jaringan": "jaringan", "regulasi": "regulasi", "penjelas": "penjelas"}


class AgenBersama(BaseChatAgent):
    """Wraps one shared agent function. Case state is shared through the team's dict."""

    def __init__(self, nama: str, fungsi: Callable[[dict[str, Any]], dict[str, Any]], st: dict[str, Any]) -> None:
        super().__init__(nama, f"Agent {nama} (komponen bersama)")
        self._f, self._st = fungsi, st

    @property
    def produced_message_types(self) -> Sequence[type[BaseChatMessage]]:
        return (TextMessage,)

    async def on_messages(self, messages: Sequence[BaseChatMessage], cancellation_token: CancellationToken) -> Response:
        upd = await asyncio.to_thread(self._f, self._st)
        agen.terapkan(self._st, upd)
        ringkas = {k: v for k, v in upd.items() if k in ("rencana", "giliran")}
        if "hasil" in upd:
            ringkas["hasil"] = {a: {"skor_risiko": h.get("skor_risiko"), "temuan": [t["jenis"] for t in h.get("temuan", [])]}
                                if "temuan" in h else {"kutipan": len(h.get("kutipan", []))} for a, h in upd["hasil"].items()}
        if "case_file" in upd:
            ringkas["rubrik"] = {k: (upd.get("rubrik") or {}).get(k) for k in ("s_graf", "s_reg", "bantahan")}
        return Response(chat_message=TextMessage(content=json.dumps(ringkas, ensure_ascii=False), source=self.name))

    async def on_reset(self, cancellation_token: CancellationToken) -> None:
        return None


def kasus(L: agen.Layanan, npwp: str) -> dict[str, Any]:
    st = agen.state_awal(npwp)
    antrean: list[str] = []
    peserta: list[Any] = [
        AgenBersama("profiling", lambda s: agen.profiling(L, s), st),
        AgenBersama("supervisor", lambda s: agen.supervisor(L, s), st),
        AgenBersama("penjelas", lambda s: agen.penjelas_evidence(L, s), st),
    ]
    for n in agen.SPESIALIS:
        if n not in L.ablation:
            peserta.append(AgenBersama(n, partial(getattr(agen, n), L), st))

    def pilih(pesan: Sequence[Any]) -> str | None:
        akhir = pesan[-1].source if pesan else "user"
        if akhir == "user":
            return "profiling"
        if akhir == "profiling":
            return "supervisor"
        if akhir == "supervisor":
            antrean[:] = list(st["rencana"])
        if akhir == "penjelas":
            return None
        if antrean:
            return NAMA_AGEN[antrean.pop(0)]
        return "supervisor"

    tim = SelectorGroupChat(
        peserta,
        # SelectorGroupChat requires a model client. It is never called, because selector_func always chooses.
        model_client=ReplayChatCompletionClient(["supervisor"]),
        selector_func=pilih, allow_repeated_speaker=True,
        termination_condition=SourceMatchTermination(["penjelas"]) | MaxMessageTermination(6 * L.maks_giliran + 10),
    )
    hasil = asyncio.run(tim.run(task=f"Periksa kasus {npwp[-4:]} (identitas disamarkan)"))
    st = agen.langkah_sitasi(L, st)
    st["framework"] = {"urutan_pesan": [getattr(m, "source", "?") for m in hasil.messages],
                       "alasan_berhenti": hasil.stop_reason}
    return st


if __name__ == "__main__":
    a = argumen()
    jalankan("mas_autogen", kasus, a,
             framework={"nama": "AutoGen", **versi_pustaka(["autogen-agentchat", "autogen-core", "autogen-ext"]),
                        "supervisor": "SUPERVISOR_EVIDENCE"})
