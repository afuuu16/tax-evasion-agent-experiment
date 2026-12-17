"""Directory of saved paper runs. Default: <repo>/run_outputs. Override with --outputs."""

from __future__ import annotations

import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def outputs_dir() -> Path:
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--outputs", type=Path, default=None)
    args, _ = ap.parse_known_args()
    if args.outputs is not None:
        p = args.outputs
        return p if p.is_absolute() else Path.cwd() / p
    return ROOT / "run_outputs"
