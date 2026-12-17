#!/usr/bin/env bash
# Full paper order. One folder per system and seed: results/<system>/seed_<s>/
# Requires data/ (see data/DATASET.md), .env, and Neo4j from docker/neo4j.
set -euo pipefail
cd "$(dirname "$0")/.."
SEEDS=(20261209 11 22 33 44)

uv run python -m src.graf_neo4j muat --seed "${SEEDS[@]}"

uv run python -m src.ml.b2 --seed "${SEEDS[@]}"
uv run python -m src.ml.b2_smote --seed "${SEEDS[@]}"
uv run python -m src.ml.b3 --seed "${SEEDS[@]}"
uv run python -m src.ml.b4 --seed "${SEEDS[@]}"

uv run python -m src.genai.b5 --seed "${SEEDS[@]}"
uv run python -m src.genai.mas_langgraph --seed "${SEEDS[@]}"
uv run python -m src.genai.mas_autogen --seed "${SEEDS[@]}"
uv run python -m src.genai.mas_openai --seed "${SEEDS[@]}"

uv run python -m src.genai.ablation --a6 --seed "${SEEDS[@]}"
for A in A1 A2 A3 A4 A5; do
  uv run python -m src.genai.mas_langgraph --ablation "$A" --seed "${SEEDS[@]}"
done

uv run python -m src.evaluate
uv run python scripts/reproduce_tables.py
