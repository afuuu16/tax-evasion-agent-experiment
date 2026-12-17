"""Multi-agent system in LangGraph. Orchestration only. Agents live in src/genai/shared.

Per case: profile, then supervisor with anomaly, graph, and regulation, then the explainer, then citations.
Ablations A1-A5 on this framework do not attach citations. A6 calls no model.

Usage:
    uv run python -m src.genai.mas_langgraph [--seed S ...] [--provider azure|qwen|mock] [--batas N]
    uv run python -m src.genai.mas_langgraph --ablation A1
"""

from __future__ import annotations

import operator
from functools import partial
from typing import Annotated, Any, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.types import Send

from src.common import konfigurasi
from src.genai.shared import agen
from src.genai.shared.runner import argumen, jalankan


def _gabung(a: dict, b: dict) -> dict:
    return {**(a or {}), **(b or {})}


class State(TypedDict, total=False):
    npwp: str
    peta_samar: Annotated[dict, _gabung]
    profil: dict | None
    fakta_ids: Annotated[list, operator.add]
    hasil: Annotated[dict, _gabung]
    alat: Annotated[dict, _gabung]
    kutipan: list
    riwayat: Annotated[list, operator.add]
    giliran: int
    rencana: list
    case_file: dict | None
    rubrik: dict | None
    review: dict | None


def bangun(L: agen.Layanan):
    g = StateGraph(State)
    g.add_node("profile", partial(agen.profiling, L))
    g.add_node("supervise", partial(agen.supervisor, L))
    for nama in agen.SPESIALIS:
        if nama not in L.ablation:
            g.add_node(nama, partial(getattr(agen, nama), L))
            g.add_edge(nama, "supervise")
    g.add_node("explain", partial(agen.penjelas_evidence, L))

    def rute(st: State) -> Any:
        r = st.get("rencana") or ["penjelas"]
        if r == ["penjelas"]:
            return "explain"
        return [Send(n, st) for n in r]

    g.add_edge(START, "profile")
    g.add_edge("profile", "supervise")
    g.add_conditional_edges("supervise", rute, [n for n in agen.SPESIALIS if n not in L.ablation] + ["explain"])
    g.add_edge("explain", END)
    return g.compile()


_GRAF: dict[int, Any] = {}


def kasus(L: agen.Layanan, npwp: str) -> dict[str, Any]:
    if "penjelas" in L.ablation:
        raise SystemExit("A6 does not call a model. Run: uv run python -m src.genai.ablation --a6")
    kunci = id(L)
    if kunci not in _GRAF:
        _GRAF[kunci] = bangun(L)
    st = _GRAF[kunci].invoke(agen.state_awal(npwp))
    if not L.ablation:
        st = agen.langkah_sitasi(L, st)
    return st


if __name__ == "__main__":
    from src.genai.ablation import DEFINISI

    a = argumen(dengan_ablation=True)
    if a.ablation == "A6":
        raise SystemExit("A6 does not call a model. Run: uv run python -m src.genai.ablation --a6")
    peran = konfigurasi()["ablation"][a.ablation] if a.ablation else None
    abl = frozenset([peran]) if peran else frozenset()
    nama = f"ablation_{a.ablation}" if a.ablation else "mas_langgraph"
    kerangka = {"ablation": {"kode": a.ablation, "peran": peran, "definisi": DEFINISI[a.ablation]}} if a.ablation else {}
    jalankan(nama, kasus, a, framework={"nama": "LangGraph", "ablation": a.ablation, **kerangka}, ablation=abl)
