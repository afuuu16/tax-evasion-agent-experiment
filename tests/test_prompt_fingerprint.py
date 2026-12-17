"""Prompt fingerprints must match the run that produced the paper numbers."""

from __future__ import annotations

import hashlib

from src.genai.shared import prompt as P
from src.genai.shared.evidence_score import sidik_prompt
from src.genai.shared.prompt import sidik_b5_evidence

SIDIK_MAS = "c56af1fa7a5ffa81"
SIDIK_B5 = "73ca8288ffa6ec45"


def test_sidik_mas_dan_b5() -> None:
    assert sidik_prompt() == SIDIK_MAS
    assert sidik_b5_evidence() == SIDIK_B5
    blob = (P.ANOMALI_EVIDENCE + "\n" + P.JARINGAN_EVIDENCE + "\n" + P.REGULASI_EVIDENCE
            + "\n" + P.SUPERVISOR_EVIDENCE + "\n" + P.PENJELAS_EVIDENCE)
    assert hashlib.sha256(blob.encode()).hexdigest()[:16] == SIDIK_MAS


def test_supervisor_alat_dan_prompt_sumber() -> None:
    tugas, pemisah, _ = P.SUPERVISOR_EVIDENCE.partition("\nFormat:")
    assert pemisah == "\nFormat:"
    assert P.SUPERVISOR_ALAT_EVIDENCE.startswith(tugas)
    assert P.SUPERVISOR_ALAT_EVIDENCE.endswith("satu kata SELESAI.")
    assert "\nFormat:" not in P.SUPERVISOR_ALAT_EVIDENCE
