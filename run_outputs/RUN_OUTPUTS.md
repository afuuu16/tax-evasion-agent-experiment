# Run outputs

Download: https://www.kaggle.com/datasets/afuuu16/tax-evasion-multi-agent-experimental-results

These are the outputs of the runs reported in the paper. With them, every table can be recomputed without calling a
language model, and every case file written by B5 and the multi-agent systems can be read. Inputs are in
[data/DATASET.md](../data/DATASET.md).

## Layout

```text
run_outputs/<system>/seed_<s>/
```

Systems: `b2`, `b2_smote`, `b3`, `b4`, `b5`, `mas_langgraph`, `mas_autogen`, `mas_openai` (seeds 20261209, 11, 22, 33, 44)
and `ablation_A1` … `ablation_A6` (seed 20261209 only; numbering as in Table IX).

| File | Systems | Content |
|---|---|---|
| `predictions.csv` | all | One row per taxpayer in the test year (2023). `score` is the ranking key used by the evaluator. LLM systems also report the B4 rank, the B4 percentile within the triage pool, the evidence score, and the final rank. |
| `metrics.json` | all | Evaluation of that run (AP, P@k, R@k, TP@k, per-typology results, citation accuracy, cost, latency). |
| `config.json` | all | Settings of that run: model and decoding settings, prompt fingerprint, weights, triage size, library versions. |
| `case_files.jsonl` | B5, MAS, A1–A5 | One case file per triaged taxpayer: findings, red flags with evidence ids and cited articles, the four evidence dimensions, contradictions, limitations. |
| `trace.jsonl` | B5, MAS, A1–A5 | Every model call and tool call per case, with tokens and timing. For MAS this is the investigation and scoring run. |
| `case_files_before_citation.jsonl`, `trace_citation.jsonl`, `config_before_citation.json` | MAS | See below. |

## How the multi-agent runs were executed

The protocol is one flow per case: investigation, Explainer, evidence score, then citations, then the final score with B4.
In the experiment the citation step was executed as a second pass over the stored case files:

1. Investigation and scoring run → `case_files_before_citation.jsonl`, `trace.jsonl`, `config_before_citation.json`.
2. Citation pass: the Regulation RAG agent is called once more per case and the chosen articles are attached to the
   red flags → `case_files.jsonl`, `trace_citation.jsonl`. The evidence score is copied unchanged; the pass aborts if
   any score differs.
3. Final ranking with the B4 percentile within the triage pool → `predictions.csv`, `metrics.json`, `config.json`.

The public code runs these steps in one pass. `tests/` replays the stored case files through the public code and checks
that scores, ranks, metrics, and citations are identical.

B5 and the ablations were single runs. Ablations A1–A5 have no citation step; A6 calls no model.

## Notes

- Field names inside the files are in Indonesian, as in the code (see the glossary in the root README).
  `riwayat` is the supervisor's decision history for a case.
- Metadata was normalised for publication: machine information and internal labels were removed, and
  the scoring rule is stated in English. Scores, ranks, case files, traces, and metrics are unchanged.
- Live model calls vary between runs. A new run with the same code will not reproduce each sentence or each
  case score; these files are the record of the runs reported in the paper.
