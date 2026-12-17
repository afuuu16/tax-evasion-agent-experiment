"""Graph tools for the network agent. Both backends use the same definitions.

- `neo4j`: Cypher against the database loaded by `src/graf_neo4j.py muat` (the experiment path);
- `networkx`: an in-memory graph from the same system package (a check without a server, and the reference).

`src/graf_neo4j.py cek` compares the two on a sample of cases.

Definitions for the current year:
- trading partner: a party with an invoice to or from the taxpayer (NPWP `000…` is dropped);
- cycle: a partner v with an invoice path taxpayer to v and v to taxpayer, each at most 5 steps and 6 in total;
- common control: another company that shares at least one officer or shareholder with the taxpayer;
- relatives: a company whose shareholder is related (KELUARGA) to a shareholder of the taxpayer;
- debt partner: a trading partner that also has a debt relationship with the taxpayer.
"""

from __future__ import annotations

import os
from typing import Any

import networkx as nx

from src.graph_features import struktur_tahun

MAKS_LANGKAH = 5
MAKS_SIKLUS = 6


def _ringkas(n: str, mitra: set[str], d1: dict[str, int], d2: dict[str, int], sep: set[str],
             kerabat: set[str], utang: set[str], omzet: dict[str, float], thr: float) -> dict[str, Any]:
    siklus = sorted(v for v in mitra if v in d1 and v in d2 and d1[v] + d2[v] <= MAKS_SIKLUS)
    sep_pkp = sorted(x for x in sep if x in omzet)
    pita = sorted(x for x in sep_pkp if 0.8 * thr <= omzet[x] < thr)
    return {
        "n_mitra_dagang": len(mitra),
        "mitra_siklus": siklus,
        "siklus_sepengendali": sorted(set(siklus) & sep),
        "sepengendali": sorted(sep),
        "sepengendali_dagang": sorted(mitra & sep),
        "sepengendali_pita_bawah_ambang": pita,
        "omzet_wp": omzet.get(n),
        "omzet_sepengendali_pkp": {x: omzet[x] for x in sep_pkp},
        "kerabat": sorted(kerabat),
        "kerabat_dagang": sorted(mitra & kerabat),
        "mitra_utang_dagang": sorted(mitra & utang),
    }


class GrafNetworkx:
    nama = "networkx"

    def __init__(self, seed: int) -> None:
        self.seed = seed

    def jaringan(self, n: str, y: int, thr: float) -> dict[str, Any]:
        S = struktur_tahun(self.seed, y)
        G: nx.DiGraph = S["G"]
        if n in G:
            mitra = set(G.successors(n)) | set(G.predecessors(n))
            d1 = nx.single_source_shortest_path_length(G, n, cutoff=MAKS_LANGKAH)
            d2 = nx.single_source_shortest_path_length(G.reverse(copy=False), n, cutoff=MAKS_LANGKAH)
        else:
            mitra, d1, d2 = set(), {}, {}
        return _ringkas(n, mitra, d1, d2, S["seped"].get(n, set()), S["kerabat"].get(n, set()),
                        S["utang"].get(n, set()), S["omzet"], thr)


class GrafNeo4j:
    nama = "neo4j"

    def __init__(self, seed: int) -> None:
        from neo4j import GraphDatabase
        self.seed = seed
        self.db = os.getenv("NEO4J_DATABASE") or None
        self.drv = GraphDatabase.driver(os.environ["NEO4J_URI"],
                                        auth=(os.environ["NEO4J_USER"], os.environ["NEO4J_PASSWORD"]))

    def _q(self, cypher: str, **p: Any) -> list[dict[str, Any]]:
        r, _, _ = self.drv.execute_query(cypher, p, database_=self.db)
        return [dict(x) for x in r]

    def jaringan(self, n: str, y: int, thr: float) -> dict[str, Any]:
        F, K, KEL, U = f"F_{y}", f"K_{y}", f"KEL_{y}", f"U_{y}"
        s = self.seed
        mitra = self._q(
            f"MATCH (n:Entitas {{seed:$s, id:$id}})-[:{F}]-(v:Entitas) WHERE v <> n "
            f"WITH DISTINCT n, v "
            f"OPTIONAL MATCH p1 = shortestPath((n)-[:{F}*..{MAKS_LANGKAH}]->(v)) "
            f"OPTIONAL MATCH p2 = shortestPath((v)-[:{F}*..{MAKS_LANGKAH}]->(n)) "
            f"RETURN v.id AS id, length(p1) AS d1, length(p2) AS d2", s=s, id=n)
        m = {r["id"] for r in mitra}
        d1 = {r["id"]: r["d1"] for r in mitra if r["d1"] is not None}
        d2 = {r["id"]: r["d2"] for r in mitra if r["d2"] is not None}
        sep = {r["id"] for r in self._q(
            f"MATCH (n:Entitas {{seed:$s, id:$id}})<-[:{K}]-(c:Entitas)-[:{K}]->(x:Entitas) "
            f"WHERE x <> n RETURN DISTINCT x.id AS id", s=s, id=n)}
        ker = {r["id"] for r in self._q(
            f"MATCH (n:Entitas {{seed:$s, id:$id}})<-[:{K} {{jenis:'SAHAM'}}]-(p:Entitas)-[:{KEL}]-(q:Entitas)"
            f"-[:{K} {{jenis:'SAHAM'}}]->(x:Entitas) WHERE x <> n RETURN DISTINCT x.id AS id", s=s, id=n)}
        ut = {r["id"] for r in self._q(
            f"MATCH (n:Entitas {{seed:$s, id:$id}})-[:{U}]-(x:Entitas) RETURN DISTINCT x.id AS id", s=s, id=n)}
        ids = sep | {n}
        omz = {r["id"]: r["o"] for r in self._q(
            f"MATCH (x:Entitas {{seed:$s}}) WHERE x.id IN $ids AND x.omzet_{y} IS NOT NULL "
            f"RETURN x.id AS id, x.omzet_{y} AS o", s=s, ids=list(ids))}
        return _ringkas(n, m, d1, d2, sep, ker, ut, omz, thr)

    def tutup(self) -> None:
        self.drv.close()


def backend(seed: int, nama: str) -> GrafNetworkx | GrafNeo4j:
    if nama == "neo4j":
        return GrafNeo4j(seed)
    if nama == "networkx":
        return GrafNetworkx(seed)
    raise SystemExit(f"unknown graph backend: {nama}")
