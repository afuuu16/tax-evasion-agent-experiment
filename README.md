# When Agents Collaborate: Tax Evasion Detection

Multi-agent and single-model detectors on a synthetic corporate VAT population. The code ranks every test-year taxpayer. A higher score is a higher audit priority. Table metrics are average precision and hits inside a fixed audit budget.

The population is synthetic. There is no human auditor in the loop. A repeated run with a live model can move individual case files even when the decoding temperature is zero.

[citation]

License: [to be decided]

## Replication package

Three pieces. This repository is the code. The other two are published on Kaggle.

1. **Code.** This repository. It ranks a test year from the synthetic population and from saved runs.
2. **Synthetic Dataset.** Layout and column notes: [data/DATASET.md](data/DATASET.md). Download: <https://www.kaggle.com/datasets/afuuu16/tax-evasion-multi-agent-experimental-dataset>.
3. **Run Outputs.** The paper runs, one folder per system and seed: [run_outputs/RUN_OUTPUTS.md](run_outputs/RUN_OUTPUTS.md). Download: <https://www.kaggle.com/datasets/afuuu16/tax-evasion-multi-agent-experimental-results>.

Place the dataset under `data/` and the runs under `run_outputs/`. No environment variable is required. `RUN_OUTPUTS` overrides the run folder when you keep the files somewhere else.

Replay checks the stored scores, ranks, and citations without calling a model:

```bash
uv run pytest
```

Rebuild Table XIV and the extra tables from those runs, again without calling a model:

```bash
uv run python scripts/reproduce_tables.py
uv run python scripts/reproduce_tables.py --outputs run_outputs
```

The second form is the default. Tables are written under `results/`. The files in `run_outputs/` are not modified. `src.evaluate` without `--outputs` still scores new runs under `results/`.

## Flow

The score is computed once.

```mermaid
flowchart TD
  b4["1. B4 score"] --> triase["2. Triage: top k, ties kept at the boundary"]
  triase --> kasus["3. One case at a time"]
  kasus --> profil["4. Profiling"]
  profil --> supervisor["5. Supervisor, at most 4 turns"]
  supervisor --> anomali["7. Anomaly"]
  supervisor --> jaringan["8. Graph"]
  supervisor --> regulasi["9. Regulation, mandatory when a red flag exists"]
  anomali --> supervisor
  jaringan --> supervisor
  regulasi --> supervisor
  supervisor --> penjelas["10. Explainer"]
  penjelas --> skor["11. Score inside the triage pool"]
  skor --> sitasi["12. Regulation once more, then attach citations"]
  sitasi --> selesai["13. Assert the score did not change"]
```

Outside the pool the sort key is `0.999` times the population percentile (`kunci_luar`). Inside the pool the score is

`S = 0.5 * B4 percentile inside the pool + 0.5 * evidence score / 100`

and the sort key is `kunci_kolam`. If the evidence score is missing, that component is the pool percentile, so `S` equals the pool percentile. Cases inside the pool do not use the population percentile.

Anomaly facts compare a taxpayer with the sector median and interquartile range. That median is computed from every taxpayer in the test year. Labels are not used.

Step 12 calls the regulation model again on the anomaly and graph findings only, then attaches citations. It asserts that the evidence score is unchanged.

The experiment executed citation as a separate pass over stored case files; this code runs it in one pass; equivalence verified by replay tests.

Ablations A1–A6 (Table IX) run on LangGraph. They use the pool percentile and skip step 12. A6 calls no model: the in-pool order is the B4 order.

B5 is one model and two calls. It chooses its own citations from the retrieved articles. It does not use the specialist agents.

Review by a person is outside this graph. The OpenAI path does not pause for approval. The AutoGen path has no user proxy.

## Install

Python 3.12. [uv](https://docs.astral.sh/uv/) installs the lockfile.

```bash
uv sync
cp .env.example .env
```

Neo4j 5.26.35 with Graph Data Science 2.13.16:

```bash
docker compose -f docker/neo4j/docker-compose.yml up -d
```

If the image plugin download is not exactly GDS 2.13.16, install `neo4j-graph-data-science-2.13.16.jar` into the container's plugin directory. Put the Neo4j password and the model endpoint in `.env`. Do not commit `.env`.

## Data

See [data/DATASET.md](data/DATASET.md). Download: <https://www.kaggle.com/datasets/afuuu16/tax-evasion-multi-agent-experimental-dataset>. Systems must not read `data/seed_<s>/evaluator/`.

## Run

Each system writes `results/<system>/seed_<s>/` with `predictions.csv`, `metrics.json`, and `config.json`. LLM systems also write `case_files.jsonl` and `trace.jsonl`.

Load the seed's graph into Neo4j first. B4 features and the network agent read it:

```bash
uv run python -m src.graf_neo4j muat --seed 20261209
```

Then run the systems:

```bash
uv run python -m src.ml.b2 --seed 20261209
uv run python -m src.ml.b2_smote --seed 20261209
uv run python -m src.ml.b3 --seed 20261209
uv run python -m src.ml.b4 --seed 20261209
uv run python -m src.genai.b5 --seed 20261209
uv run python -m src.genai.mas_langgraph --seed 20261209
uv run python -m src.genai.mas_autogen --seed 20261209
uv run python -m src.genai.mas_openai --seed 20261209
uv run python -m src.genai.ablation --a6 --seed 20261209
uv run python -m src.genai.mas_langgraph --ablation A1 --seed 20261209
uv run python -m src.evaluate
```

`src.evaluate` writes `metrics.json` for every finished run. The paper runs used `--paralel 12`; parallelism changes only the run time, not the results.

A2–A5 use the same ablation flag. `scripts/run_all.sh` runs every system on all five seeds, then the tables. Omit `--seed` only when you intend to run every seed.

A bounded mock, which is not a paper result:

```bash
uv run python -m src.genai.b5 --provider mock --batas 3 --seed 20261209
```

## Tables without a model

`scripts/reproduce_tables.py` reads `run_outputs/` (or `--outputs`) and writes Table XIV plus lift, drift, fairness, retrieval, and bootstrap intervals under `results/analisis/`. See [Replication package](#replication-package). None of those steps call a model.

## Seeds

`20261209` was the seed used to choose the protocol. The main number is the mean of the five seeds. Seeds `11`, `22`, `33`, and `44` are the confirmatory set and are read as a sensitivity check, not as a second chance to change the protocol.

## Limits

The taxpayers and invoices are synthetic. No human auditor reviewed the case files. Live model calls can vary across runs, so a new API run is not expected to reproduce each sentence. The ranking tested here is the one checked against the stored case files.

## Glossary

| Term in the code | Meaning |
|---|---|
| penjelas | Explainer |
| kolam | triage pool (the B4 top k that the agents see) |
| temuan | finding |
| bukti | evidence |
| sitasi | citation |
| regulasi | regulation agent / retrieved articles |
| jaringan | graph agent |
| anomali | anomaly agent |
| kunci_kolam | sort key for a case inside the pool |
| kunci_luar | sort key for a case outside the pool |
| rapikan | drop illegal evidence ids and compute the evidence score |
