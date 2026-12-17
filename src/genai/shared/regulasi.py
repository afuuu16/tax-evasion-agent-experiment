"""Regulation adapter: one door to the Law Analyzer for the regulation agent and B5.

Contract: `cari(kueri: list[str]) -> list[dict]`. Each item has at least
    {"id_pasal": str, "dokumen": str, "pasal": str, "teks": str}
`id_pasal` is stable for the same article across calls. Citation accuracy uses it.

Settings (.env):
    REGULASI_BACKEND=law_analyzer | mock
    WEB_JDIH_BEARER_TOKEN=...

The `law_analyzer` backend searches JDIH Kemenkeu. The flow follows the user's JDIH tool:
/api/search (title and body), then the local snapshot is what a run actually reads.
"""

from __future__ import annotations

import csv
import json
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from typing import Any

import httpx

from src.common import ROOT, konfigurasi
from src.genai.shared.llm import AGEN, JEJAK

JDIH_API = "https://jdih.kemenkeu.go.id/api"
JDIH_DOKUMEN = 3           # dokumen teratas yang pasalnya diambil
JDIH_MAKS_PASAL = 20       # pasal-1..pasal-N dicoba; jumlah_pasal di JDIH tidak andal
JDIH_MIN_HASIL = 3         # di bawah ini kueri dilonggarkan
JDIH_COBA_LONGGAR = 3
_KATA_BUANG = {"peraturan", "regulasi", "aturan", "dokumen", "hukum", "tentang", "mengenai", "terkait",
               "untuk", "dan", "atau", "yang", "pada", "dari", "di", "ke", "dengan", "atas", "dalam"}
_http: httpx.Client | None = None
_kunci_http = threading.Lock()


def _klien_jdih() -> httpx.Client:
    global _http
    with _kunci_http:
        if _http is None:
            token = os.getenv("WEB_JDIH_BEARER_TOKEN")
            if not token:
                raise RuntimeError("WEB_JDIH_BEARER_TOKEN is empty in .env")
            _http = httpx.Client(timeout=60, headers={"Accept": "application/json",
                                                       "Authorization": f"Bearer {token}"})
        return _http


JDIH_COBA = 6     # timeout/putus koneksi/5xx diulang dengan jeda 2, 4, 8, 16, 30 detik (14 Des 2026)


def _get(jalur: str, params: dict[str, str]) -> Any:
    for coba in range(JDIH_COBA):
        try:
            r = _klien_jdih().get(f"{JDIH_API}{jalur}", params=params)
        except (httpx.TimeoutException, httpx.TransportError):
            if coba == JDIH_COBA - 1:
                raise
            time.sleep(min(2 ** (coba + 1), 30))
            continue
        if r.status_code == 404:
            return None
        if r.status_code in (401, 403):
            raise RuntimeError(f"JDIH menolak token (HTTP {r.status_code}); perbarui WEB_JDIH_BEARER_TOKEN")
        if r.status_code == 200:
            return r.json()
        if coba == JDIH_COBA - 1:
            r.raise_for_status()
        time.sleep(min(2 ** (coba + 1), 30))
    return None


def _token(teks: str) -> list[str]:
    return [t for t in re.findall(r"\w+", teks.lower()) if t not in _KATA_BUANG]


def _bersih(teks: str) -> str:
    t = re.sub(r"<[^>]+>", "", teks)
    for a, b in (("&nbsp;", " "), ("&amp;", "&"), ("&lt;", "<"), ("&gt;", ">"), ("&quot;", '"'), ("&#39;", "'")):
        t = t.replace(a, b)
    return re.sub(r"\s+", " ", t).strip()


def _teks_blok(payload: Any) -> str:
    if isinstance(payload, dict):
        for amplop in ("block", "blocks", "data", "items", "result", "results"):
            if amplop in payload:
                return _teks_blok(payload[amplop])
        return _bersih(str(payload.get("content") or payload.get("text") or payload.get("html")
                           or payload.get("body") or ""))
    if isinstance(payload, list):
        return " ".join(_teks_blok(b) for b in payload)
    return ""


@lru_cache(maxsize=4096)
def _pasal(doc_id: str, n: int | str) -> str:
    return _teks_blok(_get("/search/block", {"docId": doc_id, "type": "CONTENT_PASAL", "key": f"pasal-{n}"}))


@lru_cache(maxsize=2048)
def _cari_dokumen(kueri: str) -> tuple[dict[str, Any], ...]:
    tok = _token(kueri)
    tangga = [" ".join(tok)] + [" ".join(tok[:i]) for i in range(len(tok) - 1, 0, -1)]
    hasil: list[dict[str, Any]] = []
    for q in list(dict.fromkeys(t for t in tangga if t))[:JDIH_COBA_LONGGAR]:
        d = _get("/search", {"q": q})
        hasil = list((d or {}).get("data") or [])
        if len(hasil) >= JDIH_MIN_HASIL:
            break
    return tuple(hasil)


@lru_cache(maxsize=2048)
def _jdih(kueri: str, k: int) -> tuple[dict[str, Any], ...]:
    dok = _cari_dokumen(kueri)[:JDIH_DOKUMEN]
    with ThreadPoolExecutor(max_workers=16) as ex:
        teks = list(ex.map(lambda p: _pasal(*p),
                           [(d["produk_hukum_id"], n) for d in dok for n in range(1, JDIH_MAKS_PASAL + 1)]))
    q = set(_token(kueri))
    calon: list[tuple[int, int, dict[str, Any]]] = []
    for i, d in enumerate(dok):
        nama = f"{d.get('bentuk', '')} {d.get('nomor', '')} tentang {d.get('judul', '')}".strip()
        ada = False
        for n in range(1, JDIH_MAKS_PASAL + 1):
            t = teks[i * JDIH_MAKS_PASAL + n - 1]
            if not t:
                continue
            ada = True
            calon.append((-len(q & set(_token(t))), i, {"id_pasal": f"JDIH:{d['slug']}:pasal-{n}",
                                                         "dokumen": nama, "pasal": f"Pasal {n}", "teks": t}))
        if not ada:
            t = _bersih(f"{d.get('judul', '')}. {d.get('abstrak', '')}")
            calon.append((-len(q & set(_token(t))), i, {"id_pasal": f"JDIH:{d['slug']}", "dokumen": nama,
                                                         "pasal": "", "teks": t}))
    calon.sort(key=lambda c: (c[0], c[1]))
    return tuple(c[2] for c in calon[:k])


def _panggil_law_analyzer(kueri: str, k: int) -> list[dict[str, Any]]:
    return [dict(h) for h in _jdih(kueri, k)]


PETA_REDFLAG = ROOT / "regulasi" / "peta_redflag.csv"


@lru_cache(maxsize=1)
def peta_jangkar() -> dict[str, tuple[dict[str, str], ...]]:
    """Pasal jangkar per jenis red flag (regulasi/peta_redflag.csv, disetujui pengguna 14 Des 2026)."""
    peta: dict[str, list[dict[str, str]]] = {}
    if PETA_REDFLAG.exists():
        with PETA_REDFLAG.open(encoding="utf-8", newline="") as f:
            for r in csv.DictReader(f):
                peta.setdefault(r["jenis_redflag"], []).append(r)
    return {k: tuple(v) for k, v in peta.items()}


@lru_cache(maxsize=64)
def _dokumen_jdih(kueri_dokumen: str, slug: str) -> dict[str, Any] | None:
    for d in _cari_dokumen(kueri_dokumen):
        if d.get("slug") == slug:
            return d
    return None


@lru_cache(maxsize=256)
def _jangkar_jdih(id_pasal: str, kueri_dokumen: str, slug: str, kunci: str, ket: str) -> dict[str, Any] | None:
    d = _dokumen_jdih(kueri_dokumen, slug)
    if d is None:
        return None
    nama = f"{d.get('bentuk', '')} {d.get('nomor', '')} tentang {d.get('judul', '')}".strip()
    if kunci:
        teks = _pasal(d["produk_hukum_id"], kunci)
        pasal = f"Pasal {kunci.upper()}"
    else:
        teks, pasal = _bersih(f"{d.get('judul', '')}. {d.get('abstrak', '')}"), ""
    if not teks:
        return None
    return {"id_pasal": id_pasal, "dokumen": nama, "pasal": pasal, "teks": teks, "keterangan": ket}


TEKS_JANGKAR = ROOT / "regulasi" / "teks_jangkar.json"
SNAPSHOT = ROOT / "regulasi" / "snapshot_jdih.json"


@lru_cache(maxsize=1)
def snapshot() -> dict[str, Any]:
    """Local JDIH snapshot: every anchor article and the experiment keyword-query results, fetched once.
    The snapshot backend reads this file and does not call JDIH."""
    if not SNAPSHOT.exists():
        raise SystemExit("regulasi/snapshot_jdih.json is missing; run: uv run python -m src.snapshot_jdih")
    return json.loads(SNAPSHOT.read_text(encoding="utf-8"))


def _dari_snapshot(kueri: str, k: int) -> list[dict[str, Any]]:
    hasil = snapshot()["kueri"].get(kueri)
    if hasil is None:
        raise RuntimeError(f"query is not in the JDIH snapshot: {kueri!r}; rebuild the snapshot")
    return [dict(h) for h in hasil[:k]]


@lru_cache(maxsize=1)
def teks_jangkar() -> dict[str, dict[str, str]]:
    """Article text from the official JDIH PDF or HTML for documents the JDIH API does not split by article.
    The source is still JDIH. id_pasal matches the red-flag map."""
    if not TEKS_JANGKAR.exists():
        return {}
    return json.loads(TEKS_JANGKAR.read_text(encoding="utf-8"))


def jangkar(jenis: str, backend: str) -> list[dict[str, Any]]:
    if backend == "snapshot":
        return [dict(h) for h in snapshot()["jangkar"].get(jenis, [])]
    out = []
    for r in peta_jangkar().get(jenis, ()):
        t = teks_jangkar().get(r["id_pasal"])
        if t is not None and backend != "mock":
            out.append({"id_pasal": r["id_pasal"], "dokumen": t["dokumen"], "pasal": t["pasal"],
                        "teks": t["teks"], "keterangan": r["keterangan"]})
            continue
        if backend == "mock":
            out.append({"id_pasal": r["id_pasal"], "dokumen": "Dokumen uji (bukan regulasi)",
                        "pasal": r["kunci_pasal"], "teks": f"Teks uji: {r['keterangan']}"})
            continue
        h = _jangkar_jdih(r["id_pasal"], r["kueri_dokumen"], r["slug"], r["kunci_pasal"], r["keterangan"])
        if h is not None:
            out.append(h)
    return out


_MOCK = [
    ("UJI:1", "Dokumen uji (bukan regulasi)", "Pasal uji 1", "Teks uji tentang faktur dan transaksi melingkar."),
    ("UJI:2", "Dokumen uji (bukan regulasi)", "Pasal uji 2", "Teks uji tentang SPT dan peredaran usaha."),
    ("UJI:3", "Dokumen uji (bukan regulasi)", "Pasal uji 3", "Teks uji tentang hubungan istimewa dan harga wajar."),
    ("UJI:4", "Dokumen uji (bukan regulasi)", "Pasal uji 4", "Teks uji tentang batas peredaran bruto dan ambang."),
]


def _mock(kueri: str, k: int) -> list[dict[str, Any]]:
    kata = set(kueri.lower().split())
    skor = [(len(kata & set(t.lower().split())), i) for i, (_, _, _, t) in enumerate(_MOCK)]
    return [dict(zip(["id_pasal", "dokumen", "pasal", "teks"], _MOCK[i])) for _, i in sorted(skor, reverse=True)[:k]]


class PencariRegulasi:
    def __init__(self, backend: str | None = None) -> None:
        self.backend = (backend or konfigurasi()["genai"].get("regulasi_backend")
                        or os.getenv("REGULASI_BACKEND", "law_analyzer"))
        if self.backend not in ("law_analyzer", "snapshot", "mock"):
            raise SystemExit(f"unknown REGULASI_BACKEND: {self.backend}")

    def cari_untuk(self, jenis: list[str], kueri: list[str], k: int | None = None) -> list[dict[str, Any]]:
        """Hybrid search, the same for B5 and every MAS: anchor articles per red-flag type from the curated map,
        then the remaining slots filled by keyword search, one query at a time."""
        k = k or int(konfigurasi()["genai"]["maks_kutipan"])
        gabung: dict[str, dict[str, Any]] = {}
        for j in dict.fromkeys(jenis):
            t0 = time.perf_counter()
            hasil = jangkar(j, self.backend)
            jj = JEJAK.get()
            if jj is not None:
                jj.tambah(jenis="regulasi", agen=AGEN.get(), detik=round(time.perf_counter() - t0, 3),
                          kueri=f"jangkar:{j}", n=len(hasil))
            for h in hasil:
                if len(gabung) < k:
                    gabung.setdefault(h["id_pasal"], {**h, "teks": str(h.get("teks", ""))[:2500]})
        if len(gabung) < k and kueri:
            for h in self.cari(kueri, k):
                if len(gabung) < k:
                    gabung.setdefault(h["id_pasal"], h)
        return list(gabung.values())

    def cari(self, kueri: list[str], k: int | None = None) -> list[dict[str, Any]]:
        k = k or int(konfigurasi()["genai"]["maks_kutipan"])
        f = {"mock": _mock, "snapshot": _dari_snapshot}.get(self.backend, _panggil_law_analyzer)
        per_kueri: list[list[dict[str, Any]]] = []
        for q in kueri:
            t0 = time.perf_counter()
            hasil = f(q, k)
            j = JEJAK.get()
            if j is not None:
                j.tambah(jenis="regulasi", agen=AGEN.get(), detik=round(time.perf_counter() - t0, 3),
                         kueri=q, n=len(hasil))
            per_kueri.append(hasil)
        # Round-robin across queries (one query per red-flag type), so each red flag gets a share of
        # the k slots. The first query used to fill every slot.
        gabung: dict[str, dict[str, Any]] = {}
        for i in range(max((len(h) for h in per_kueri), default=0)):
            for hasil in per_kueri:
                if i < len(hasil) and len(gabung) < k:
                    h = hasil[i]
                    gabung.setdefault(str(h["id_pasal"]), {**h, "id_pasal": str(h["id_pasal"]),
                                                           "teks": str(h.get("teks", ""))[:1200]})
        return list(gabung.values())
