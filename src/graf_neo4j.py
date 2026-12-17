"""Load the system-package graph into Neo4j and check it against the networkx backend.

Usage (Neo4j must already be running; set NEO4J_URI, NEO4J_USER, NEO4J_PASSWORD in .env):
    uv run python -m src.graf_neo4j muat [--seed S ...]     # delete and reload that seed's graph
    uv run python -m src.graf_neo4j cek  [--seed S ...] [--n 50]   # network-agent tools: Neo4j vs networkx
    uv run python -m src.graf_neo4j cek-b4 [--seed S ...]          # B4 features: Neo4j (GDS+Cypher) vs networkx
    uv run python -m src.graf_neo4j cek-alat [--seed S ...] [--n 50]  # investigation tools: Neo4j vs networkx

Graph model (one database, every seed; each node has a `seed` property):
    (:Entitas {seed, id, jenis, omzet_<year>})
    -[:F_<year> {dpp, baris}]->   seller to buyer invoice (NPWP 000… dropped)
    -[:K_<year> {jenis}]->        controller (officer or shareholder) to company
    -[:KEL_<year>]->              KELUARGA
    -[:U_<year>]->                debt, debtor to creditor
    -[:HUB_<year>]->              special relationship (a reference may be broken, as in the system package)
The identity is the NPWP or NIK from the system package (a trailing space is dropped). There is no entity_id.
"""

from __future__ import annotations

import argparse
import json
import os
import random

from dotenv import load_dotenv

from src.common import (
    NPWP_KOSONG,
    ROOT,
    ambang_omzet,
    baca_input,
    daftar_seed,
    folder_hasil,
    tahun_test,
)
from src.features import bersih_id

load_dotenv(ROOT / ".env")
BATCH = 10000


def _driver():
    from neo4j import GraphDatabase
    return GraphDatabase.driver(os.environ["NEO4J_URI"],
                                auth=(os.environ["NEO4J_USER"], os.environ["NEO4J_PASSWORD"]))


def _tulis(drv, cypher: str, baris: list[dict], **p) -> None:
    db = os.getenv("NEO4J_DATABASE") or None
    for i in range(0, len(baris), BATCH):
        drv.execute_query(cypher, {"rows": baris[i:i + BATCH], **p}, database_=db)


def muat(seed: int) -> None:
    db = os.getenv("NEO4J_DATABASE") or None
    drv = _driver()
    drv.execute_query("CREATE INDEX entitas_seed_id IF NOT EXISTS FOR (n:Entitas) ON (n.seed, n.id)",
                      database_=db)
    with drv.session(database=db) as ses:   # IN TRANSACTIONS is allowed only in an auto-commit transaction
        ses.run("MATCH (n:Entitas {seed:$s}) CALL { WITH n DETACH DELETE n } IN TRANSACTIONS OF 10000 ROWS",
                {"s": seed}).consume()
    ent = baca_input(seed, "entitas")
    spt = baca_input(seed, "spt_tahunan")
    fak = baca_input(seed, "faktur")
    rel = baca_input(seed, "relasi").copy()
    rel["id_asal"] = bersih_id(rel.id_asal)
    rel["id_tujuan"] = bersih_id(rel.id_tujuan)
    jenis = {}
    for n, k, j in zip(ent.npwp, ent.nik, ent.jenis_entitas):
        jenis[n if isinstance(n, str) else k] = j
    ids = set(jenis) | set(rel.id_asal) | set(rel.id_tujuan) | set(fak.npwp_penjual) | set(fak.npwp_pembeli)
    ids.discard(NPWP_KOSONG)
    _tulis(drv, "UNWIND $rows AS r CREATE (:Entitas {seed:$s, id:r.id, jenis:r.j})",
           [{"id": i, "j": jenis.get(i, "LAIN")} for i in sorted(ids)], s=seed)
    for y in sorted(spt.tahun_pajak.unique()):
        sy = spt[spt.tahun_pajak == y]
        _tulis(drv, f"UNWIND $rows AS r MATCH (n:Entitas {{seed:$s, id:r.id}}) SET n.omzet_{y} = r.o",
               [{"id": a, "o": float(b)} for a, b in zip(sy.npwp, sy.jml_pu)], s=seed)
        f = fak[(fak.tahun_pajak == y) & (fak.npwp_pembeli != NPWP_KOSONG) & (fak.npwp_penjual != fak.npwp_pembeli)]
        g = f.groupby(["npwp_penjual", "npwp_pembeli"]).jml_dpp.agg(["sum", "size"]).reset_index()
        _tulis(drv, f"UNWIND $rows AS r MATCH (a:Entitas {{seed:$s, id:r.a}}), (b:Entitas {{seed:$s, id:r.b}}) "
                    f"CREATE (a)-[:F_{y} {{dpp:r.d, baris:r.n}}]->(b)",
               [{"a": a, "b": b, "d": float(d), "n": int(n)} for a, b, d, n in g.itertuples(index=False)], s=seed)
        ry = rel[(rel.tahun_pajak == y) & (rel.id_asal != rel.id_tujuan)]
        for jr, tipe in [("PENGURUS", "K"), ("SAHAM", "K"), ("KELUARGA", "KEL"), ("UTANG", "U"), ("HUB_ISTIMEWA", "HUB")]:
            r = ry[ry.jenis_relasi == jr]
            prop = " {jenis:r.j}" if tipe == "K" else ""
            _tulis(drv, f"UNWIND $rows AS r MATCH (a:Entitas {{seed:$s, id:r.a}}), (b:Entitas {{seed:$s, id:r.b}}) "
                        f"CREATE (a)-[:{tipe}_{y}{prop}]->(b)",
                   [{"a": a, "b": b, "j": jr} for a, b in zip(r.id_asal, r.id_tujuan)], s=seed)
        print(f"seed {seed} year {y}: invoices {len(g)}, relationships {len(ry)}")
    drv.close()


def cek(seed: int, n: int) -> dict:
    from src.genai.shared.graf import GrafNeo4j, GrafNetworkx
    y = tahun_test()
    thr = ambang_omzet(seed)
    uji = sorted(baca_input(seed, "spt_tahunan").query("tahun_pajak == @y").npwp)
    sampel = random.Random(seed).sample(uji, min(n, len(uji)))
    # include cases with an interesting structure (a cycle, common control in the band) so the check is not trivial
    from src.graph_features import fitur_graf
    fg = fitur_graf(seed).xs(y, level="tahun_pajak")
    sampel += list(fg[fg.g_siklus_sepengendali == 1].index[:n // 2])
    sampel += list(fg[fg.g_n_sepengendali_pita > 0].index[:n // 2])
    a, b = GrafNetworkx(seed), GrafNeo4j(seed)
    beda = []
    for npwp in dict.fromkeys(sampel):
        x, z = a.jaringan(npwp, y, thr), b.jaringan(npwp, y, thr)
        for k in x:
            vx, vz = x[k], z[k]
            if isinstance(vx, dict):
                sama = vx.keys() == vz.keys() and all(abs(vx[i] - vz[i]) < 1 for i in vx)
            elif isinstance(vx, float):
                sama = vz is not None and abs(vx - vz) < 1
            else:
                sama = vx == vz
            if not sama:
                beda.append({"npwp": npwp, "kunci": k, "networkx": vx, "neo4j": vz})
    b.tutup()
    hasil = {"seed": seed, "kasus": len(dict.fromkeys(sampel)), "beda": len(beda), "contoh_beda": beda[:10]}
    print(json.dumps({k: v for k, v in hasil.items() if k != "contoh_beda"}))
    return hasil


KOLOM_PERSIS = ["g_n_pemasok", "g_n_pembeli", "g_dalam_siklus", "g_ukuran_scc", "g_siklus_sepengendali",
                "g_n_pengendali", "g_n_sepengendali", "g_n_sepengendali_dagang", "g_n_sepengendali_pita",
                "g_omzet_kelompok_ambang", "g_n_firma_kerabat", "g_n_kerabat_dagang", "g_n_mitra_utang_dagang"]


def cek_b4(seed: int) -> dict:
    """B4 features: count columns must match. PageRank and community columns are compared by correlation
    (GDS differs: dangling-node PageRank and Louvain order)."""
    from src.graph_features import fitur_graf_networkx
    from src.graph_features_neo4j import fitur_graf_neo4j
    a, b = fitur_graf_networkx(seed), fitur_graf_neo4j(seed).reindex(fitur_graf_networkx(seed).index)
    hasil: dict = {"seed": seed, "baris": len(a), "kolom_beda": {}, "korelasi": {}}
    for c in KOLOM_PERSIS:
        beda = int((~((a[c] - b[c]).abs() < 1e-6)).sum())
        if beda:
            hasil["kolom_beda"][c] = beda
    for c in ["g_pagerank", "g_ukuran_komunitas", "g_etr_z_komunitas"]:
        hasil["korelasi"][c] = round(float(a[c].rank().corr(b[c].rank())), 4)
    print(json.dumps(hasil))
    return hasil


def cek_alat(seed: int, n: int) -> dict:
    """Investigation tools: Neo4j versus networkx for a sample of taxpayers and their neighbors."""
    from src.genai.shared.alat_graf import RELASI, _Neo, _Nx
    y = tahun_test()
    uji = sorted(baca_input(seed, "spt_tahunan").query("tahun_pajak == @y").npwp)
    from src.graph_features import fitur_graf
    fg = fitur_graf(seed).xs(y, level="tahun_pajak")
    sampel = random.Random(seed).sample(uji, min(n, len(uji)))
    sampel += list(fg[fg.g_siklus_sepengendali == 1].index[:n // 2])
    sampel += list(fg[fg.g_n_sepengendali_pita > 0].index[:n // 2])
    a, b = _Nx(seed), _Neo(seed)
    beda = []
    for t in (y - 1, y):
        for w in dict.fromkeys(sampel):
            for r in RELASI:
                x = {m: round(v or 0.0) for m, v in a.tetangga(w, r, t)}
                z = {m: round(v or 0.0) for m, v in b.tetangga(w, r, t)}
                if x != z:
                    beda.append({"npwp": w, "tahun": t, "alat": f"tetangga:{r}", "n_networkx": len(x), "n_neo4j": len(z)})
            if sorted(a.siklus(w, t)) != sorted(b.siklus(w, t)):
                beda.append({"npwp": w, "tahun": t, "alat": "siklus_faktur"})
            for m in [m for m, _ in a.tetangga(w, "sepengendali", t)][:2]:
                if a.pengendali_bersama(w, m, t) != b.pengendali_bersama(w, m, t):
                    beda.append({"npwp": w, "tahun": t, "alat": "pengendali_bersama", "pihak": m})
            for m in a.siklus(w, t)[:2]:
                pa, pb = a.jalur(w, m, t), b.jalur(w, m, t)
                if (pa is None) != (pb is None) or (pa and pb and len(pa) != len(pb)):
                    beda.append({"npwp": w, "tahun": t, "alat": "jalur_faktur", "pihak": m})
    b.tutup()
    hasil = {"seed": seed, "kasus": len(dict.fromkeys(sampel)), "beda": len(beda), "contoh_beda": beda[:10]}
    print(json.dumps({k: v for k, v in hasil.items() if k != "contoh_beda"}))
    return hasil


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("aksi", choices=["muat", "cek", "cek-b4", "cek-alat"])
    ap.add_argument("--seed", type=int, nargs="*")
    ap.add_argument("--n", type=int, default=50)
    a = ap.parse_args()
    hasil = []
    for s in a.seed or daftar_seed():
        if a.aksi == "muat":
            muat(s)
        elif a.aksi == "cek-b4":
            hasil.append(cek_b4(s))
        elif a.aksi == "cek-alat":
            hasil.append(cek_alat(s, a.n))
        else:
            hasil.append(cek(s, a.n))
    if hasil and a.aksi == "cek-b4":
        out = folder_hasil() / "cek_fitur_b4_neo4j.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(hasil, indent=1, ensure_ascii=False), encoding="utf-8")
        if any(h["kolom_beda"] for h in hasil):
            raise SystemExit(f"B4 count columns differ between Neo4j and networkx; see {out}")
        print(f"B4 count columns match; PageRank and community correlation is in {out}")
    elif hasil and a.aksi == "cek-alat":
        out = folder_hasil() / "cek_alat_graf_neo4j.json"
        out.write_text(json.dumps(hasil, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
        if any(h["beda"] for h in hasil):
            raise SystemExit(f"Graph tools differ between Neo4j and networkx; see {out}")
        print(f"Neo4j and networkx graph tools match. Report: {out}")
    elif hasil:
        out = folder_hasil() / "cek_graf_neo4j.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(hasil, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
        if any(h["beda"] for h in hasil):
            raise SystemExit(f"Neo4j and networkx differ; see {out}")
        print(f"Neo4j and networkx match. Report: {out}")


if __name__ == "__main__":
    main()
