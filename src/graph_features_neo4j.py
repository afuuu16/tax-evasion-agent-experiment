"""B4 graph features computed in Neo4j.

The columns and definitions match `src/graph_features.py` (networkx), computed from the graph loaded by
`src.graf_neo4j muat`:
- graph algorithms through Neo4j Graph Data Science (GDS): DPP-weighted PageRank, strongly connected
  components (invoice cycles), and DPP-weighted Louvain on the undirected invoice graph;
- patterns through Cypher: suppliers and buyers, controllers, commonly controlled companies, companies
  owned by relatives, and debt partners.
Only the final arithmetic (counts, ratios to the threshold, community ETR z-score) runs in Python.

The GDS plugin is required. Check against networkx: `uv run python -m src.graf_neo4j cek-b4`.
"""

from __future__ import annotations

import os
from typing import Any

import numpy as np
import pandas as pd
from dotenv import load_dotenv

from src.common import ROOT, ambang_omzet, baca_input, unit_wp_tahun
from src.features import K

load_dotenv(ROOT / ".env")   # NEO4J_* (sama dengan src.graf_neo4j)


class _Neo4j:
    def __init__(self) -> None:
        from neo4j import GraphDatabase
        self.db = os.getenv("NEO4J_DATABASE") or None
        self.drv = GraphDatabase.driver(os.environ["NEO4J_URI"],
                                        auth=(os.environ["NEO4J_USER"], os.environ["NEO4J_PASSWORD"]))

    def q(self, cypher: str, **p: Any) -> list[dict[str, Any]]:
        r, _, _ = self.drv.execute_query(cypher, p, database_=self.db)  # type: ignore[arg-type]
        return [dict(x) for x in r]

    def tutup(self) -> None:
        self.drv.close()


def _gds(n: _Neo4j, seed: int, y: int) -> dict[str, dict[str, Any]]:
    """PageRank, SCC, and Louvain through GDS (stream mode; the projection is dropped afterwards)."""
    F = f"F_{y}"
    g_arah, g_tak = f"b4_{seed}_{y}_arah", f"b4_{seed}_{y}_tak"
    for g in (g_arah, g_tak):
        n.q("CALL gds.graph.drop($g, false) YIELD graphName RETURN graphName", g=g)
    n.q(f"MATCH (a:Entitas {{seed:$s}})-[r:{F}]->(b:Entitas {{seed:$s}}) "
        "WITH gds.graph.project($g, a, b, {relationshipProperties: {dpp: r.dpp}}) AS g RETURN g.graphName",
        s=seed, g=g_arah)
    n.q(f"MATCH (a:Entitas {{seed:$s}})-[r:{F}]->(b:Entitas {{seed:$s}}) "
        "WITH gds.graph.project($g, a, b, {relationshipProperties: {dpp: r.dpp}}, "
        "{undirectedRelationshipTypes: ['*']}) AS g RETURN g.graphName", s=seed, g=g_tak)
    pr = {r["id"]: r["skor"] for r in n.q(
        "CALL gds.pageRank.stream($g, {relationshipWeightProperty: 'dpp', dampingFactor: 0.85, "
        "maxIterations: 100, tolerance: 1e-6}) YIELD nodeId, score "
        "RETURN gds.util.asNode(nodeId).id AS id, score AS skor", g=g_arah)}
    total = sum(pr.values()) or 1.0
    pr = {k: v / total for k, v in pr.items()}             # dinormalkan berjumlah 1 seperti networkx
    scc = {r["id"]: r["k"] for r in n.q(
        "CALL gds.scc.stream($g) YIELD nodeId, componentId "
        "RETURN gds.util.asNode(nodeId).id AS id, componentId AS k", g=g_arah)}
    kom = {r["id"]: r["k"] for r in n.q(
        "CALL gds.louvain.stream($g, {relationshipWeightProperty: 'dpp', concurrency: 1}) "
        "YIELD nodeId, communityId RETURN gds.util.asNode(nodeId).id AS id, communityId AS k", g=g_tak)}
    for g in (g_arah, g_tak):
        n.q("CALL gds.graph.drop($g, false) YIELD graphName RETURN graphName", g=g)
    return {"pagerank": pr, "scc": scc, "kom": kom}


def _tetangga(n: _Neo4j, seed: int, y: int, ids: list[str]) -> dict[str, dict[str, set[str]]]:
    """Neighbor sets per taxpayer through Cypher (one query per pattern, for every taxpayer that year)."""
    F, Kd, KEL, U = f"F_{y}", f"K_{y}", f"KEL_{y}", f"U_{y}"
    pola = {
        "pemasok": f"OPTIONAL MATCH (m:Entitas)-[:{F}]->(n) WHERE m <> n",
        "pembeli": f"OPTIONAL MATCH (n)-[:{F}]->(m:Entitas) WHERE m <> n",
        "pengendali": f"OPTIONAL MATCH (m:Entitas)-[:{Kd}]->(n) WHERE m <> n",
        "sepengendali": f"OPTIONAL MATCH (n)<-[:{Kd}]-(:Entitas)-[:{Kd}]->(m:Entitas) WHERE m <> n",
        "kerabat": f"OPTIONAL MATCH (n)<-[:{Kd} {{jenis:'SAHAM'}}]-(:Entitas)-[:{KEL}]-(:Entitas)"
                   f"-[:{Kd} {{jenis:'SAHAM'}}]->(m:Entitas) WHERE m <> n",
        "utang": f"OPTIONAL MATCH (n)-[:{U}]-(m:Entitas) WHERE m <> n",
    }
    out: dict[str, dict[str, set[str]]] = {i: {} for i in ids}
    for nama, cocok in pola.items():
        for r in n.q("UNWIND $ids AS i MATCH (n:Entitas {seed:$s, id:i}) " + cocok +
                     " RETURN i AS id, collect(DISTINCT m.id) AS t", s=seed, ids=ids):
            out[r["id"]][nama] = set(r["t"])
    return out


def fitur_graf_neo4j(seed: int) -> pd.DataFrame:
    thr = ambang_omzet(seed)
    spt = baca_input(seed, "spt_tahunan")
    unit = unit_wp_tahun(seed)
    n = _Neo4j()
    baris = []
    try:
        for y in sorted(unit.tahun_pajak.unique()):
            ids = list(unit[unit.tahun_pajak == y].npwp)
            G = _gds(n, seed, y)
            T = _tetangga(n, seed, y, ids)
            pr, scc, kom = G["pagerank"], G["scc"], G["kom"]
            ukuran_scc = pd.Series(scc).value_counts().to_dict() if scc else {}
            ukuran_kom = pd.Series(kom).value_counts().to_dict() if kom else {}
            sy = spt[spt.tahun_pajak == y].set_index("npwp")
            omz = sy.jml_pu.astype(float).to_dict()
            etr = (sy.jml_pph_terutang / sy.jml_ph_neto_komersial.where(sy.jml_ph_neto_komersial > 0)).fillna(0)
            ek = pd.Series({i: kom.get(i) for i in sy.index})
            etr_mean, etr_sd = etr.groupby(ek).mean(), etr.groupby(ek).std()
            for i in ids:
                t = T[i]
                mitra = t.get("pemasok", set()) | t.get("pembeli", set())
                sp = t.get("sepengendali", set()) if t.get("pengendali") else set()
                sp_pkp = [x for x in sp if x in omz]
                k = scc.get(i)
                dalam = k is not None and ukuran_scc.get(k, 0) > 1
                ki = kom.get(i)
                sd = etr_sd.get(ki, np.nan) if ki is not None else np.nan
                ker = t.get("kerabat", set()) if t.get("pengendali") else set()
                baris.append({
                    "npwp": i, "tahun_pajak": y,
                    "g_n_pemasok": len(t.get("pemasok", ())), "g_n_pembeli": len(t.get("pembeli", ())),
                    "g_pagerank": pr.get(i, 0.0) * 1e4,
                    "g_dalam_siklus": int(dalam), "g_ukuran_scc": ukuran_scc.get(k, 0) if dalam else 0,
                    "g_siklus_sepengendali": int(dalam and any(scc.get(p) == k for p in mitra & sp)),
                    "g_n_pengendali": len(t.get("pengendali", ())), "g_n_sepengendali": len(sp),
                    "g_n_sepengendali_dagang": len(mitra & sp),
                    "g_n_sepengendali_pita": sum(1 for x in sp_pkp if 0.8 * thr <= omz[x] < thr),
                    "g_omzet_kelompok_ambang": (omz.get(i, 0.0) + sum(omz[x] for x in sp_pkp)) / thr,
                    "g_n_firma_kerabat": len(ker), "g_n_kerabat_dagang": len(mitra & ker),
                    "g_n_mitra_utang_dagang": len(mitra & t.get("utang", set())),
                    "g_ukuran_komunitas": ukuran_kom.get(ki, 0) if ki is not None else 0,
                    "g_etr_z_komunitas": (etr.get(i, 0.0) - etr_mean.get(ki, 0.0)) / sd
                    if ki is not None and sd and sd > 0 else np.nan,
                })
    finally:
        n.tutup()
    return pd.DataFrame(baris).set_index(K).sort_index()
