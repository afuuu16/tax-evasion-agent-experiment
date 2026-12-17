"""JSON schemas for agent output. The same schemas are used by B5 and the three multi-agent systems."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

JenisRedFlag = Literal[
    "siklus_faktur",               # circular invoices / shell entities
    "faktur_tidak_wajar",          # invoice volume or pattern does not match the business
    "omzet_di_bawah_jejak",        # return turnover below invoice and export traces
    "laba_tidak_wajar",            # margin or profit far from similar firms
    "harga_transfer_tidak_wajar",  # related-party price far from a comparator
    "hubungan_istimewa",           # a special relationship that affects a transaction
    "pemecahan_usaha",             # commonly controlled entities just under a threshold
    "kualitas_data",               # a data defect, not an evasion signal
    "lainnya",
]
JENIS_REDFLAG: list[str] = list(JenisRedFlag.__args__)  # type: ignore[attr-defined]
SPESIALIS = ["anomali", "jaringan", "regulasi"]


class Kutipan(BaseModel):
    id_pasal: str
    jenis: JenisRedFlag
    alasan: str = ""


class HasilRegulasi(BaseModel):
    kutipan: list[Kutipan] = Field(default_factory=list)


class KeputusanSupervisor(BaseModel):
    berikutnya: list[Literal["anomali", "jaringan", "regulasi", "penjelas"]]
    alasan: str = ""


class TemuanBukti(BaseModel):
    """One evidence finding. The finding id is filled by code, not by the model."""

    jenis: JenisRedFlag
    arah: Literal["mendukung", "melemahkan", "belum_cukup"] = "belum_cukup"
    uraian: str = ""
    bukti: list[str] = Field(default_factory=list)
    sumber: str = ""
    hubungan: str = ""
    kekuatan: Literal["tinggi", "sedang", "rendah"] = "sedang"
    keterbatasan: str = ""


class HasilBukti(BaseModel):
    """Specialist output. No verdict and no ranking score."""

    temuan: list[TemuanBukti] = Field(default_factory=list)
    ringkasan: str = ""
    tidak_tersedia: str = ""


class DimensiBukti(BaseModel):
    nama: Literal["kekuatan_bukti", "koroborasi", "relevansi_pajak", "keandalan"]
    status: Literal["tersedia", "tidak_tersedia"] = "tidak_tersedia"
    skor: float | None = None
    bukti: list[str] = Field(default_factory=list)
    alasan: str = ""


class CaseFileEvidence(BaseModel):
    """Evidence case file. No confirm/neutral/refute verdict. The code recomputes the score."""

    temuan: list[TemuanBukti] = Field(default_factory=list)
    dimensi: list[DimensiBukti] = Field(default_factory=list)
    kontradiksi: list[str] = Field(default_factory=list)
    fakta: str = ""
    indikasi: str = ""
    inferensi: str = ""
    keterbatasan: str = ""


class TemuanBuktiSitasi(TemuanBukti):
    """An evidence finding plus citations. Citations are not part of the four dimension scores."""

    sitasi: list[str] = Field(default_factory=list)


class CaseFileEvidenceCitation(CaseFileEvidence):
    """Case file with citations. The dimensions match the evidence explainer. Code checks the citations."""

    temuan: list[TemuanBuktiSitasi] = Field(default_factory=list)  # pyright: ignore[reportIncompatibleVariableOverride]


class CaseFileB5Evidence(CaseFileEvidence):
    """B5 case file. The four dimensions match the evidence explainer. This model chooses the articles."""

    kutipan: list[Kutipan] = Field(default_factory=list)
