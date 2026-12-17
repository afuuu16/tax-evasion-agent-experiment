"""Shared model configuration and LLM client for B5 and the three multi-agent systems.

Provider (LLM_PROVIDER or --provider):
- azure: Azure OpenAI (AZURE_OPENAI_*), the main provider;
- qwen: on-premise Qwen, an OpenAI-compatible endpoint (QWEN_ONPREM_*);
- mock: a deterministic fake client with no network, for a flow check at zero cost.

Every model call, from the shared code or from a framework, goes through a client wrapped by `Pencatat`,
so tokens, latency, and failures are recorded the same way for every system.
"""

from __future__ import annotations

import contextvars
import json
import os
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from dotenv import load_dotenv

from src.common import ROOT, konfigurasi

load_dotenv(ROOT / ".env")


@dataclass
class ModelCfg:
    provider: str
    model: str                 # nama deployment (Azure) atau nama model (Qwen)
    embedding: str
    temperature: float
    max_tokens: int

    def publik(self) -> dict[str, Any]:
        return {"provider": self.provider, "model": self.model, "embedding": self.embedding,
                "temperature": self.temperature, "max_tokens": self.max_tokens,
                "azure_api_version": os.getenv("AZURE_OPENAI_API_VERSION") if self.provider == "azure" else None,
                "parameter_azure": AZURE_CHAT if self.provider == "azure" else None}


def _wajib(nama: str) -> str:
    v = os.getenv(nama, "").strip()
    if not v:
        raise SystemExit(f"Variable {nama} is empty in .env")
    return v


def model_cfg(provider: str) -> ModelCfg:
    g = konfigurasi()["genai"]
    if provider == "azure":
        return ModelCfg("azure", _wajib("AZURE_OPENAI_DEPLOYMENT"), _wajib("AZURE_OPENAI_EMBEDDING"),
                        g["temperature"], g["max_tokens"])
    if provider == "qwen":
        return ModelCfg("qwen", _wajib("QWEN_ONPREM_MODEL_FAST"), _wajib("QWEN_ONPREM_MODEL_EMBEDDING"),
                        g["temperature"], g["max_tokens"])
    if provider == "mock":
        return ModelCfg("mock", "mock-chat", "mock-embedding", g["temperature"], g["max_tokens"])
    raise SystemExit(f"unknown provider: {provider}")


# ------------------------------------------------------------------ recording


@dataclass
class Jejak:
    """The trace for one case: every model call and tool call."""
    kasus: str
    panggilan: list[dict[str, Any]] = field(default_factory=list)

    def tambah(self, **kw: Any) -> None:
        self.panggilan.append(kw)

    def total(self) -> dict[str, float]:
        t = {"input": 0, "output": 0, "embedding": 0, "panggilan_llm": 0, "panggilan_alat": 0, "gagal": 0,
             "detik_llm": 0.0}
        for p in self.panggilan:
            if p.get("jenis") == "alat":
                t["panggilan_alat"] += 1
            if p.get("jenis") == "chat":
                t["input"] += p.get("token_input", 0)
                t["output"] += p.get("token_output", 0)
                t["panggilan_llm"] += 1
                t["detik_llm"] += p.get("detik", 0.0)
            elif p.get("jenis") == "embedding":
                t["embedding"] += p.get("token_input", 0)
            if p.get("galat"):
                t["gagal"] += 1
        return t


JEJAK: contextvars.ContextVar[Jejak | None] = contextvars.ContextVar("jejak", default=None)
AGEN: contextvars.ContextVar[str] = contextvars.ContextVar("agen", default="-")


def _catat(jenis: str, t0: float, resp: Any, galat: str | None = None) -> None:
    j = JEJAK.get()
    if j is None:
        return
    u = getattr(resp, "usage", None)
    j.tambah(jenis=jenis, agen=AGEN.get(), detik=round(time.perf_counter() - t0, 3),
             token_input=int(getattr(u, "prompt_tokens", 0) or 0),
             token_output=int(getattr(u, "completion_tokens", 0) or 0), galat=galat)


# Deployment Azure (gpt-6-luna) rejects `max_tokens` and, with reasoning on, rejects
# temperature 0 and tool calling on Chat Completions. Reasoning is off so every system
# uses the same decoding settings (temperature from config).
AZURE_CHAT = {"max_tokens": "dikirim sebagai max_completion_tokens", "reasoning_effort": "none"}


def _azure(kw: dict[str, Any]) -> dict[str, Any]:
    kw = dict(kw)
    if "max_tokens" in kw:
        kw["max_completion_tokens"] = kw.pop("max_tokens")
    kw.setdefault("reasoning_effort", "none")
    return kw


# A 429 and a transient error (dropped connection, timeout, 408/5xx) are not a case failure:
# wait (Retry-After from the server when present) and try again.
# About 30 minutes per call. Wait time is recorded in the trace (jenis "tunggu_429").
BATAS_ULANG_429 = 40


_GALAT_SEMENTARA = {"RateLimitError", "APIConnectionError", "APITimeoutError", "InternalServerError"}
_STATUS_SEMENTARA = {408, 409, 429, 500, 502, 503, 504}


def _jeda_429(e: Exception, coba: int) -> float | None:
    """Wait before retrying a transient error (429, dropped connection, timeout, 408/5xx). None means it is not transient."""
    if type(e).__name__ not in _GALAT_SEMENTARA and getattr(e, "status_code", None) not in _STATUS_SEMENTARA:
        return None
    if coba >= BATAS_ULANG_429 - 1:
        return None
    ra = None
    resp = getattr(e, "response", None)
    if resp is not None:
        try:
            h = resp.headers
            ra = float(h["retry-after-ms"]) / 1000 if h.get("retry-after-ms") else float(h.get("retry-after") or 0)
        except (TypeError, ValueError):
            ra = None
    return min(max(ra or 0.0, 2.0 * (1.6 ** min(coba, 8))), 60.0)


def _catat_tunggu(detik: float) -> None:
    j = JEJAK.get()
    if j is not None:
        j.tambah(jenis="tunggu_429", agen=AGEN.get(), detik=round(detik, 1))


class _Ujung:
    def __init__(self, asli: Any, jenis: str, asinkron: bool, azure: bool = False) -> None:
        self._asli, self._jenis, self._asinkron, self._azure = asli, jenis, asinkron, azure

    def create(self, *a: Any, **kw: Any) -> Any:
        if self._azure and self._jenis == "chat":
            kw = _azure(kw)
        if self._asinkron:
            return self._acreate(*a, **kw)
        for coba in range(BATAS_ULANG_429):
            t0 = time.perf_counter()
            try:
                r = self._asli.create(*a, **kw)
            except Exception as e:
                jeda = _jeda_429(e, coba)
                if jeda is not None:
                    _catat_tunggu(jeda)
                    time.sleep(jeda)
                    continue
                _catat(self._jenis, t0, None, repr(e)[:300])
                raise
            _catat(self._jenis, t0, r)
            return r
        raise RuntimeError("rate limit (429) did not clear after waiting")

    async def _acreate(self, *a: Any, **kw: Any) -> Any:
        import asyncio
        for coba in range(BATAS_ULANG_429):
            t0 = time.perf_counter()
            try:
                r = await self._asli.create(*a, **kw)
            except Exception as e:
                jeda = _jeda_429(e, coba)
                if jeda is not None:
                    _catat_tunggu(jeda)
                    await asyncio.sleep(jeda)
                    continue
                _catat(self._jenis, t0, None, repr(e)[:300])
                raise
            _catat(self._jenis, t0, r)
            return r
        raise RuntimeError("rate limit (429) did not clear after waiting")

    def __getattr__(self, n: str) -> Any:
        return getattr(self._asli, n)


class _Chat:
    def __init__(self, asli: Any, asinkron: bool, azure: bool) -> None:
        self._asli = asli
        self.completions = _Ujung(asli.completions, "chat", asinkron, azure)

    def __getattr__(self, n: str) -> Any:
        return getattr(self._asli, n)


class Pencatat:
    """Wraps an OpenAI-compatible client: forwards every attribute and records chat and embeddings."""

    def __init__(self, asli: Any, asinkron: bool = False, azure: bool = False) -> None:
        self._asli = asli
        self.chat = _Chat(asli.chat, asinkron, azure)
        self.embeddings = _Ujung(asli.embeddings, "embedding", asinkron)

    def __getattr__(self, n: str) -> Any:
        return getattr(self._asli, n)


def klien(provider: str, asinkron: bool = False, embedding: bool = False) -> Any:
    """A chat (or embedding) client already wrapped by the recorder."""
    if provider == "mock":
        from src.genai.shared.mock import KlienMock
        return Pencatat(KlienMock(asinkron), asinkron)
    import openai
    if provider == "azure":
        versi = os.getenv("AZURE_OPENAI_EMBEDDING_VERSION") if embedding else None
        kw = {"api_key": _wajib("AZURE_OPENAI_API_KEY"), "azure_endpoint": _wajib("AZURE_OPENAI_ENDPOINT"),
                  "api_version": versi or _wajib("AZURE_OPENAI_API_VERSION"), "max_retries": 2, "timeout": 120}
        asli = openai.AsyncAzureOpenAI(**kw) if asinkron else openai.AzureOpenAI(**kw)
    elif provider == "qwen":
        kw = {"base_url": _wajib("QWEN_ONPREM_ENDPOINT"), "api_key": _wajib("QWEN_ONPREM_KEY"),
                  "max_retries": 3, "timeout": 180}
        asli = openai.AsyncOpenAI(**kw) if asinkron else openai.OpenAI(**kw)
    else:
        raise SystemExit(f"unknown provider: {provider}")
    return Pencatat(asli, asinkron, azure=provider == "azure")


# ------------------------------------------------------------------ shared JSON call


class GagalJSON(RuntimeError):
    pass


def _muat_json(teks: str) -> dict[str, Any]:
    t = teks.strip()
    if t.startswith("```"):
        t = t.strip("`")
        t = t[t.find("{"):]
    i, j = t.find("{"), t.rfind("}")
    if i < 0 or j < 0:
        raise ValueError("tidak ada objek JSON")
    return json.loads(t[i:j + 1])


def chat_json(cfg: ModelCfg, k: Any, agen: str, sistem: str, pengguna: str,
              validasi: Any = None) -> dict[str, Any]:
    """One model call that must return a JSON object. Retried when the JSON is invalid.

    `validasi`: a pydantic class. The return value is the validated dict.
    """
    tok = AGEN.set(agen)
    try:
        pesan = [{"role": "system", "content": sistem}, {"role": "user", "content": pengguna}]
        galat = None
        for _ in range(1 + int(konfigurasi()["genai"]["percobaan_ulang"])):
            r = k.chat.completions.create(model=cfg.model, messages=pesan, temperature=cfg.temperature,
                                          max_tokens=cfg.max_tokens,
                                          response_format={"type": "json_object"})
            teks = r.choices[0].message.content or ""
            try:
                d = _muat_json(teks)
                return validasi.model_validate(d).model_dump() if validasi else d
            except Exception as e:  # noqa: BLE001
                galat = f"{type(e).__name__}: {str(e)[:300]}"
                pesan = pesan + [{"role": "assistant", "content": teks},
                                 {"role": "user", "content": f"Keluaran tidak valid ({galat}). "
                                  "Kirim ulang hanya satu objek JSON sesuai skema."}]
        raise GagalJSON(galat or "tidak diketahui")
    finally:
        AGEN.reset(tok)


def chat_alat(cfg: ModelCfg, k: Any, agen: str, sistem: str, pengguna: str, skema_alat: list[dict[str, Any]],
              eksekutor: Callable[[str, dict[str, Any]], dict[str, Any]], maks_alat: int,
              validasi: Any) -> dict[str, Any]:
    """Shared tool-call loop, used the same way by B5 and the three multi-agent systems. The model calls
    the registered tools until it answers with the final JSON, or until `maks_alat` calls. After that the
    model must conclude (tool_choice="none"). Each tool call is recorded in the trace (jenis "alat")."""
    tok = AGEN.set(agen)
    try:
        pesan: list[dict[str, Any]] = [{"role": "system", "content": sistem}, {"role": "user", "content": pengguna}]
        n_alat, galat = 0, None
        for _ in range(maks_alat + 1 + int(konfigurasi()["genai"]["percobaan_ulang"]) + 1):
            habis = n_alat >= maks_alat
            kw: dict[str, Any] = {"model": cfg.model, "messages": pesan, "temperature": cfg.temperature,
                                  "max_tokens": cfg.max_tokens, "tools": skema_alat,
                                  "tool_choice": "none" if habis else "auto"}
            if habis:
                kw["response_format"] = {"type": "json_object"}
            r = k.chat.completions.create(**kw)
            m = r.choices[0].message
            panggilan = list(m.tool_calls or []) if not habis else []
            if panggilan:
                pesan.append({"role": "assistant", "content": m.content, "tool_calls": [
                    {"id": c.id, "type": "function", "function": {"name": c.function.name,
                                                                  "arguments": c.function.arguments}}
                    for c in panggilan]})
                for c in panggilan:
                    t0 = time.perf_counter()
                    if n_alat >= maks_alat:
                        hasil: dict[str, Any] = {"galat": "batas pemanggilan alat tercapai"}
                    else:
                        try:
                            arg = json.loads(c.function.arguments or "{}")
                            hasil = eksekutor(c.function.name, arg if isinstance(arg, dict) else {})
                        except json.JSONDecodeError as e:
                            hasil = {"galat": f"argumen bukan JSON: {e}"}
                        n_alat += 1
                    j = JEJAK.get()
                    if j is not None:
                        j.tambah(jenis="alat", agen=agen, nama=c.function.name, argumen=c.function.arguments,
                                 detik=round(time.perf_counter() - t0, 3), galat=hasil.get("galat"))
                    pesan.append({"role": "tool", "tool_call_id": c.id,
                                  "content": json.dumps(hasil, ensure_ascii=False, default=str)})
                if n_alat >= maks_alat:
                    pesan.append({"role": "user", "content": "Batas pemanggilan alat tercapai. Simpulkan sekarang "
                                  "dengan satu objek JSON sesuai format."})
                continue
            teks = m.content or ""
            try:
                return validasi.model_validate(_muat_json(teks)).model_dump()
            except Exception as e:  # noqa: BLE001
                galat = f"{type(e).__name__}: {str(e)[:300]}"
                pesan += [{"role": "assistant", "content": teks},
                          {"role": "user", "content": f"Keluaran tidak valid ({galat}). Kirim ulang hanya satu "
                           "objek JSON sesuai format."}]
                n_alat = max(n_alat, maks_alat)       # jawaban akhir diminta tanpa alat
        raise GagalJSON(galat or "loop alat tidak selesai")
    finally:
        AGEN.reset(tok)


def biaya_usd(provider: str, total: dict[str, float]) -> float:
    h = konfigurasi()["harga"][provider]
    return (total["input"] * h["input_per_1m"] + total["output"] * h["output_per_1m"]
            + total["embedding"] * h["embedding_per_1m"]) / 1e6
