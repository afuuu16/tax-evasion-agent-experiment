"""Read-only graph tools for the graph agent's investigation of a top-k candidate.

The agent reaches data only through parameterized query tools. Free queries are not allowed. The agent
chooses the tool and the entity. The code enforces the limits in config [genai]:
- an entity may be expanded only if it is the taxpayer or a party that already appeared in an earlier
  tool result, and only up to `maks_lompatan_graf` - 1 hops from the taxpayer (a party at the last hop
  is visible but cannot be expanded);
- years are the test year and `tahun_graf_sebelum` earlier years;
- at most `maks_entitas_alat` rows per result (the total count is still reported);
- at most `maks_alat_graf` calls per investigation (enforced by the loop in llm.chat_alat).
Identities are masked (WP, P01, ...). A raw NPWP or NIK is never sent to the model.
Each valid result gets a fact id G01, G02, ... per case (used for groundedness).

Both backends use the same definitions: Neo4j (parameterized Cypher, used by an official run) and
networkx (the mock and the reference). Check: `uv run python -m src.graf_neo4j cek-alat`.
"""

from __future__ import annotations

import os
from functools import cache
from typing import Any

import networkx as nx
import pandas as pd

from src.common import ambang_omzet, baca_input, konfigurasi
from src.features import bersih_id, fitur_tabular
from src.genai.shared.graf import MAKS_LANGKAH, GrafNeo4j, GrafNetworkx
from src.graph_features import struktur_tahun

JT = 1e6
RELASI = ["faktur_keluar", "faktur_masuk", "pengendali", "dikendalikan", "sepengendali", "kerabat", "utang"]
_ARTI_RELASI = ("faktur_keluar = pembeli dari faktur yang diterbitkan entitas; faktur_masuk = penjual ke "
                "entitas; pengendali = pengurus/pemegang saham entitas; dikendalikan = badan yang diurus/"
                "dimiliki entitas; sepengendali = badan lain dengan pengendali yang sama; kerabat = badan milik "
                "kerabat pemegang saham entitas; utang = pihak berelasi utang-piutang")


def _fn(nama: str, ket: str, props: dict[str, Any]) -> dict[str, Any]:
    return {"type": "function", "function": {"name": nama, "description": ket, "parameters": {
        "type": "object", "properties": props, "required": list(props), "additionalProperties": False}}}


_ENT = {"type": "string", "description": "WP atau ID samaran pihak (P01, P02, …) yang sudah muncul"}
_THN = {"type": "integer", "description": "tahun pajak"}
SKEMA_ALAT = [
    _fn("tetangga", "Pihak yang berelasi langsung dengan satu entitas pada satu tahun. " + _ARTI_RELASI,
        {"entitas": _ENT, "relasi": {"type": "string", "enum": RELASI}, "tahun": _THN}),
    _fn("siklus_faktur", f"Mitra dagang yang berada dalam siklus faktur dengan entitas (jalur ke dan dari "
        f"entitas, masing-masing ≤ {MAKS_LANGKAH} langkah, total ≤ 6 entitas).", {"entitas": _ENT, "tahun": _THN}),
    _fn("jalur_faktur", f"Jalur faktur terpendek (≤ {MAKS_LANGKAH} langkah) dari satu entitas ke entitas lain.",
        {"dari": _ENT, "ke": _ENT, "tahun": _THN}),
    _fn("pengendali_bersama", "Pengurus/pemegang saham yang sama dari dua entitas.",
        {"entitas_a": _ENT, "entitas_b": _ENT, "tahun": _THN}),
    _fn("profil_pihak", "Profil singkat satu entitas: jenis, ada SPT, omzet terhadap ambang, umur terdaftar, "
        "pegawai.", {"entitas": _ENT, "tahun": _THN}),
]
NAMA_ALAT = [a["function"]["name"] for a in SKEMA_ALAT]


# ------------------------------------------------------------------ backend


class _Nx:
    nama = "networkx"

    def __init__(self, seed: int) -> None:
        self.seed, self.thr = seed, ambang_omzet(seed)
        self._g = GrafNetworkx(seed)

    def tetangga(self, n: str, relasi: str, y: int) -> list[tuple[str, float | None]]:
        S = struktur_tahun(self.seed, y)
        G: nx.DiGraph = S["G"]
        if relasi == "faktur_keluar":
            return [(m, float(G[n][m]["weight"])) for m in G.successors(n)] if n in G else []
        if relasi == "faktur_masuk":
            return [(m, float(G[m][n]["weight"])) for m in G.predecessors(n)] if n in G else []
        if relasi == "pengendali":
            ids = set(S["ctrl"].get(n, ()))
        elif relasi == "dikendalikan":
            ids = {b for b, cs in S["ctrl"].items() if n in cs}
        else:
            ids = set({"sepengendali": S["seped"], "kerabat": S["kerabat"], "utang": S["utang"]}[relasi].get(n, ()))
        return [(m, None) for m in ids if m != n]

    def siklus(self, n: str, y: int) -> list[str]:
        return self._g.jaringan(n, y, self.thr)["mitra_siklus"]

    def jalur(self, a: str, b: str, y: int) -> list[str] | None:
        G: nx.DiGraph = struktur_tahun(self.seed, y)["G"]
        if a not in G or b not in G:
            return None
        try:
            p = nx.shortest_path(G, a, b)
        except nx.NetworkXNoPath:
            return None
        return p if len(p) - 1 <= MAKS_LANGKAH else None

    def pengendali_bersama(self, a: str, b: str, y: int) -> list[str]:
        c = struktur_tahun(self.seed, y)["ctrl"]
        return sorted(set(c.get(a, ())) & set(c.get(b, ())))

    def tutup(self) -> None:
        return None


class _Neo:
    nama = "neo4j"

    def __init__(self, seed: int) -> None:
        self.seed, self.thr = seed, ambang_omzet(seed)
        self._g = GrafNeo4j(seed)
        self.db = os.getenv("NEO4J_DATABASE") or None

    def _q(self, cypher: str, **p: Any) -> list[dict[str, Any]]:
        r, _, _ = self._g.drv.execute_query(cypher, {"s": self.seed, **p}, database_=self.db)
        return [dict(x) for x in r]

    def tetangga(self, n: str, relasi: str, y: int) -> list[tuple[str, float | None]]:
        F, K, KEL, U = f"F_{y}", f"K_{y}", f"KEL_{y}", f"U_{y}"
        awal = "MATCH (n:Entitas {seed:$s, id:$id}) "
        if relasi in ("faktur_keluar", "faktur_masuk"):
            pola = f"(n)-[r:{F}]->(m:Entitas)" if relasi == "faktur_keluar" else f"(m:Entitas)-[r:{F}]->(n)"
            return [(r["id"], float(r["d"])) for r in self._q(
                awal + f"MATCH {pola} WHERE m <> n RETURN m.id AS id, r.dpp AS d", id=n)]
        pola = {
            "pengendali": f"MATCH (m:Entitas)-[:{K}]->(n)",
            "dikendalikan": f"MATCH (n)-[:{K}]->(m:Entitas)",
            "sepengendali": f"MATCH (n)<-[:{K}]-(:Entitas)-[:{K}]->(m:Entitas)",
            "kerabat": f"MATCH (n)<-[:{K} {{jenis:'SAHAM'}}]-(:Entitas)-[:{KEL}]-(:Entitas)"
                       f"-[:{K} {{jenis:'SAHAM'}}]->(m:Entitas)",
            "utang": f"MATCH (n)-[:{U}]-(m:Entitas)",
        }[relasi]
        return [(r["id"], None) for r in self._q(awal + pola + " WHERE m <> n RETURN DISTINCT m.id AS id", id=n)]

    def siklus(self, n: str, y: int) -> list[str]:
        return self._g.jaringan(n, y, self.thr)["mitra_siklus"]

    def jalur(self, a: str, b: str, y: int) -> list[str] | None:
        r = self._q(f"MATCH (a:Entitas {{seed:$s, id:$a}}), (b:Entitas {{seed:$s, id:$b}}) "
                    f"MATCH p = shortestPath((a)-[:F_{y}*..{MAKS_LANGKAH}]->(b)) "
                    "RETURN [x IN nodes(p) | x.id] AS ids", a=a, b=b)
        return list(r[0]["ids"]) if r else None

    def pengendali_bersama(self, a: str, b: str, y: int) -> list[str]:
        return sorted(r["id"] for r in self._q(
            f"MATCH (c:Entitas)-[:K_{y}]->(:Entitas {{seed:$s, id:$a}}), (c)-[:K_{y}]->(:Entitas {{seed:$s, id:$b}}) "
            "RETURN DISTINCT c.id AS id", a=a, b=b))

    def tutup(self) -> None:
        self._g.tutup()


def backend_alat(seed: int, nama: str) -> _Nx | _Neo:
    if nama == "neo4j":
        return _Neo(seed)
    if nama == "networkx":
        return _Nx(seed)
    raise SystemExit(f"unknown graph backend: {nama}")


@cache
def _jenis_entitas(seed: int) -> dict[str, str]:
    e = baca_input(seed, "entitas")
    ids = [n if isinstance(n, str) else k for n, k in zip(e.npwp, e.nik)]
    return dict(zip(bersih_id(pd.Series(ids)), e.jenis_entitas))


def profil_pihak(seed: int, n: str, y: int) -> dict[str, Any]:
    """The same for both backends. Read from the system package, with no labels."""
    X = fitur_tabular(seed)
    ada = (n, y) in X.index
    x = X.loc[(n, y)] if ada else None
    return {"jenis": _jenis_entitas(seed).get(n, "tidak tercatat"), "ada_spt_tahun_ini": ada,
            "omzet_per_ambang": round(float(x.omzet) / ambang_omzet(seed), 3) if x is not None else None,
            "umur_terdaftar": None if x is None or pd.isna(x.umur_terdaftar) else round(float(x.umur_terdaftar), 1),
            "pegawai": None if x is None or pd.isna(x.pegawai) else int(x.pegawai)}


# ------------------------------------------------------------------ tools for one case


class GalatAlat(ValueError):
    pass


class AlatGraf:
    """Runs the tools for one case. `samar` is that case's mask, shared with the other agents."""

    def __init__(self, backend: _Nx | _Neo, seed: int, y: int, npwp: str, samar: Any) -> None:
        g = konfigurasi()["genai"]
        self.b, self.seed, self.y, self.samar = backend, seed, y, samar
        self.tahun = list(range(y - int(g["tahun_graf_sebelum"]), y + 1))
        self.maks_lompatan, self.maks_baris = int(g["maks_lompatan_graf"]), int(g["maks_entitas_alat"])
        self.kedalaman: dict[str, int] = {npwp: 0}
        self.fakta: list[dict[str, Any]] = []
        self.n_panggil = 0

    def _asli(self, samaran: str, perluas: bool = True) -> str:
        balik = {v: k for k, v in self.samar.peta.items()}
        if samaran not in balik or balik[samaran] not in self.kedalaman:
            raise GalatAlat(f"entitas {samaran} belum muncul di hasil alat; telusuri dari WP atau pihak yang sudah muncul")
        n = balik[samaran]
        if perluas and self.kedalaman[n] >= self.maks_lompatan - 1:
            raise GalatAlat(f"entitas {samaran} berada di batas lompatan ({self.maks_lompatan}); tidak dapat diperluas")
        return n

    def _thn(self, t: Any) -> int:
        t = int(t)
        if t not in self.tahun:
            raise GalatAlat(f"tahun {t} tidak diizinkan; pilih dari {self.tahun}")
        return t

    def _kenal(self, ids: list[str], d: int) -> None:
        for m in ids:
            self.kedalaman[m] = min(self.kedalaman.get(m, d), d)

    def _daftar(self, pasangan: list[tuple[str, float | None]], d: int) -> tuple[list[Any], int]:
        urut = sorted(pasangan, key=lambda p: (-(p[1] or 0.0), p[0]))[: self.maks_baris]
        self._kenal([m for m, _ in urut], d)
        return ([{"pihak": self.samar(m), "dpp_juta": round(v / JT, 1)} if v is not None else self.samar(m)
                 for m, v in urut], len(pasangan))

    def panggil(self, nama: str, arg: dict[str, Any]) -> dict[str, Any]:
        """Tool result as a dict. An error comes back as {"galat": ...} and still counts as a call."""
        self.n_panggil += 1
        try:
            if nama not in NAMA_ALAT:
                raise GalatAlat(f"alat {nama} tidak terdaftar")
            nilai, jumlah = self._jalankan(nama, arg)
        except GalatAlat as e:
            return {"galat": str(e)}
        except (KeyError, TypeError, ValueError) as e:
            return {"galat": f"argumen tidak sah: {type(e).__name__}: {e}"}
        f = {"id": f"G{len(self.fakta) + 1:02d}", "alat": nama, "argumen": arg, "nilai": nilai}
        if jumlah is not None:
            f["jumlah"] = jumlah
        self.fakta.append(f)
        return f

    def _jalankan(self, nama: str, a: dict[str, Any]) -> tuple[Any, int | None]:
        if nama == "tetangga":
            n, y = self._asli(a["entitas"]), self._thn(a["tahun"])
            if a["relasi"] not in RELASI:
                raise GalatAlat(f"relasi {a['relasi']} tidak dikenal; pilih dari {RELASI}")
            return self._daftar(self.b.tetangga(n, a["relasi"], y), self.kedalaman[n] + 1)
        if nama == "siklus_faktur":
            n, y = self._asli(a["entitas"]), self._thn(a["tahun"])
            return self._daftar([(m, None) for m in self.b.siklus(n, y)], self.kedalaman[n] + 1)
        if nama == "jalur_faktur":
            x, z, y = self._asli(a["dari"]), self._asli(a["ke"], perluas=False), self._thn(a["tahun"])
            p = self.b.jalur(x, z, y)
            if p is None:
                return None, 0
            self._kenal(p, self.kedalaman[x] + 1)
            return [self.samar(m) for m in p], len(p) - 1
        if nama == "pengendali_bersama":
            x, z, y = self._asli(a["entitas_a"]), self._asli(a["entitas_b"], perluas=False), self._thn(a["tahun"])
            return self._daftar([(c, None) for c in self.b.pengendali_bersama(x, z, y)], self.kedalaman[x] + 1)
        n, y = self._asli(a["entitas"], perluas=False), self._thn(a["tahun"])
        return profil_pihak(self.seed, n, y), None
