"""Operational definitions of 12 affiliation patterns (chapter IV tables 4.13, 4.14, 4.23). A technical reading [T], NOT the original chapter IV query.

The only implementation of the pattern definitions. Used by the validator and the calibration script. The generator does not compute patterns;
it only generates the mechanisms (group, parent, transactions) that are then measured with these definitions.

Conventions:
- The BUYFROM graph is directed buyer -> seller (chapter IV tables 4.8-4.9).
- "Transacts" means there is an invoice (seller-buyer pair) in the same year, in either direction.
- Every pattern is computed per corporate VAT taxpayer per year. The unit is the number of distinct OTHER PARTIES (X),
  except the chain pattern (shares_01), which counts distinct chains, and the cycle pattern (circle), which counts
  distinct cycles. One pair is therefore not counted twice through different paths.
"""
import networkx as nx

DEFINISI = {
    "ptt_shares_01_a": "Rantai SAHAM A→B→C (A≠C); WP = A. Hitung: jumlah rantai (B, C) berbeda",
    "ptt_shares_01_bc": "Rantai SAHAM A→B→C; WP = B (perantara). Hitung: jumlah rantai (A, C) berbeda",
    "ptt_shares_01_de": "Rantai SAHAM A→B→C; WP = C dan bertransaksi dengan A atau B. Hitung: jumlah rantai (A, B) berbeda",
    "ptt_shares_00_a": "SAHAM langsung WP→X dan WP bertransaksi dengan X (Tabel 4.23: kepemilikan langsung). Hitung: jumlah X",
    "ptt_shares_00_b": "SAHAM langsung X→WP dan WP bertransaksi dengan X. Hitung: jumlah X",
    "ptt_kinship_00_a": "Pemilik (SAHAM) WP berkerabat (KINSHIP) dengan pemilik X; WP menjual ke X. Hitung: jumlah X",
    "ptt_kinship_00_b": "Sama dengan kinship_00_a, tetapi WP membeli dari X. Hitung: jumlah X",
    "ptt_debt_00_a": "WP debitur (HAVE_DEBT_TO WP→X) dan bertransaksi dengan X. Hitung: jumlah X",
    "ptt_debt_00_b": "WP kreditur (HAVE_DEBT_TO X→WP) dan bertransaksi dengan X. Hitung: jumlah X",
    "ptt_boardof_00_bc": "WP dan X berbagi minimal satu pengurus (BOARD_OF) dan bertransaksi. Hitung: jumlah X. "
                         "Kode mengikuti Tabel 4.14/4.23 (Tabel 4.13 menulis ptt_boardof_00_b)",
    "ptt_circle_00_a": "Siklus BUYFROM berarah 3–5 entitas (sementara, lihat K4); WP = anggota siklus dengan nilai penjualan faktur terbesar "
                       "(awal/akhir) [T]. Hitung: jumlah siklus",
    "ptt_circle_00_b": "Siklus BUYFROM berarah 3–5 entitas (sementara, lihat K4); WP = anggota lain (layer). Hitung: jumlah siklus",
}
POLA = list(DEFINISI)
# K4 (decision): the main definition is 3-5 entities [T]; the 2-5 definition (including reciprocal A<->B) [T]
# is computed alongside it as a sensitivity check, under the key POLA_SENSITIVITAS. Neither is the original chapter IV query.
PANJANG_SIKLUS_MIN = 3
PANJANG_SIKLUS_MIN_SENSITIVITAS = 2
POLA_SENSITIVITAS = ["ptt_circle_00_a@2-5", "ptt_circle_00_b@2-5"]


def hitung_pola_tahun(pkp, faktur_y, relasi_y):
    """pkp: set of entity_id of corporate VAT taxpayers that year; faktur_y: that year's invoice DataFrame (entity_id_penjual, entity_id_pembeli, jml_dpp);
    relasi_y: that year's relationship DataFrame. Returns a dict {entity_id: {pattern: value}}.
"""
    pr = faktur_y[["entity_id_pembeli", "entity_id_penjual"]].drop_duplicates()
    sells = set(zip(pr.entity_id_penjual, pr.entity_id_pembeli))
    trx = lambda a, b: (a, b) in sells or (b, a) in sells
    def edges(j):
        d = relasi_y[relasi_y.jenis_relasi == j]
        return list(zip(d.entity_id_asal, d.entity_id_tujuan))
    own, owned, board, by_person, kin = {}, {}, {}, {}, {}
    for a, b in edges("SAHAM"):
        owned.setdefault(a, set()).add(b); own.setdefault(b, set()).add(a)
    for a, b in edges("PENGURUS"):
        board.setdefault(b, set()).add(a); by_person.setdefault(a, set()).add(b)
    for a, b in edges("KELUARGA"):
        kin.setdefault(a, set()).add(b); kin.setdefault(b, set()).add(a)
    debtor_to, creditor_of = {}, {}
    for a, b in edges("UTANG"):
        debtor_to.setdefault(a, set()).add(b); creditor_of.setdefault(b, set()).add(a)
    DG = nx.DiGraph(); DG.add_edges_from(zip(pr.entity_id_pembeli, pr.entity_id_penjual))
    vol = faktur_y.groupby("entity_id_penjual").jml_dpp.sum()
    cyc_a, cyc_b, s_a, s_b = {}, {}, {}, {}
    for cyc in nx.simple_cycles(DG, length_bound=5):
        if len(cyc) < PANJANG_SIKLUS_MIN_SENSITIVITAS:
            continue
        start = max(cyc, key=lambda n: (vol.get(n, 0), n))
        for n in cyc:
            t = s_a if n == start else s_b
            t[n] = t.get(n, 0) + 1
            if len(cyc) >= PANJANG_SIKLUS_MIN:
                t = cyc_a if n == start else cyc_b
                t[n] = t.get(n, 0) + 1
    out = {}
    for w in pkp:
        r = {}
        r["ptt_shares_01_a"] = len({(b, c) for b in owned.get(w, ()) for c in owned.get(b, ()) if c != w})
        r["ptt_shares_01_bc"] = len({(a, c) for a in own.get(w, ()) for c in owned.get(w, ()) if a != c})
        r["ptt_shares_01_de"] = len({(a, b) for b in own.get(w, ()) for a in own.get(b, ()) if a != w and (trx(w, a) or trx(w, b))})
        r["ptt_shares_00_a"] = len({x for x in owned.get(w, ()) if trx(w, x)})
        r["ptt_shares_00_b"] = len({x for x in own.get(w, ()) if trx(w, x)})
        kin_owned = {x for pp in own.get(w, ()) for qq in kin.get(pp, ()) for x in owned.get(qq, ()) if x != w}
        r["ptt_kinship_00_a"] = len({x for x in kin_owned if (w, x) in sells})
        r["ptt_kinship_00_b"] = len({x for x in kin_owned if (x, w) in sells})
        r["ptt_debt_00_a"] = len({x for x in debtor_to.get(w, ()) if trx(w, x)})
        r["ptt_debt_00_b"] = len({x for x in creditor_of.get(w, ()) if trx(w, x)})
        r["ptt_boardof_00_bc"] = len({c for p in board.get(w, ()) for c in by_person.get(p, ()) if c != w and trx(w, c)})
        r["ptt_circle_00_a"] = cyc_a.get(w, 0)
        r["ptt_circle_00_b"] = cyc_b.get(w, 0)
        r["ptt_circle_00_a@2-5"] = s_a.get(w, 0)
        r["ptt_circle_00_b@2-5"] = s_b.get(w, 0)
        out[w] = r
    return out
