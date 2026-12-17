# Dataset

Download: https://www.kaggle.com/datasets/afuuu16/tax-evasion-multi-agent-experimental-dataset

Five seeds, each with about 20,000 corporate VAT taxpayers (PKP) observed over tax years 2021, 2022, and 2023. The years are a chronological split: train 2021, validation 2022, test 2023. Seeds: `20261209`, `11`, `22`, `33`, `44`. Seed `20261209` was used to choose the protocol. The main reported result is the mean across all five seeds. The other four seeds are a sensitivity check.

Place each seed as follows (this is the only layout the code reads):

```text
data/seed_<s>/
  manifest.csv
  config_generator.json
  sistem/
    input/          entitas, spt_tahunan, faktur, relasi, transaksi,
                    pihak_ketiga, bupot_pph21, bupot_pph23_26
    label_train/label_teramati_train.csv
    label_val/label_teramati_val.csv
  evaluator/
    ground_truth.csv
    label_teramati_test.csv
    peta_identitas_opsiB.csv
    READ_FIRST.txt
```

Row counts without the header, seed `20261209` (other seeds differ slightly; the exact count is `jumlah_baris` in that seed's `manifest.csv`):

| File | Rows |
|---|---|
| `input/entitas.csv` | 140,977 |
| `input/spt_tahunan.csv` | 60,175 |
| `input/faktur.csv` | 1,643,502 |
| `input/relasi.csv` | 257,314 |
| `input/transaksi.csv` | 1,029,497 |
| `input/pihak_ketiga.csv` | 84,296 |
| `input/bupot_pph21.csv` | 662,567 |
| `input/bupot_pph23_26.csv` | 467,575 |
| `label_teramati_train.csv` | 20,049 |
| `label_teramati_val.csv` | 20,062 |
| `ground_truth.csv` | 60,175 |
| `label_teramati_test.csv` | 20,064 |
| `peta_identitas_opsiB.csv` | 140,977 |

CSV is UTF-8, comma-separated. Read taxpayer ids (`npwp`, `nik`, `no_kk`) and code columns (`kd_*`, `id_*`) as text. Money is in rupiah. `tahun_pajak` is 2021–2023.

## Who may read what

Systems (B2, B3, B4, B5, and the three multi-agent systems) may read only `sistem/`. Train and validation audit labels are for B2, B4, and a supervised anomaly model. B3, B5, and the LLM agents do not receive labels. `evaluator/` is the answer key. Only `src/evaluate.py` may read it, after predictions for the test year are already written. Do not point a system at `evaluator/`.

## Columns (short)

The unit of analysis is one corporate VAT taxpayer in one tax year.

- `entitas`: party id, visible taxpayer id, kind of party, industry code, tax office.
- `spt_tahunan`: annual return. Turnover, commercial profit, fiscal profit, tax due, employees.
- `faktur`: VAT invoices. Seller, buyer, tax base, related-party flag.
- `relasi`: shareholders and directors, including family links.
- `transaksi`: payments and debt between parties.
- `pihak_ketiga`: customs values (exports and imports).
- `bupot_pph21`, `bupot_pph23_26`: withholding slips.
- `label_teramati_*.csv`: `label_teramati` from the audit simulation. Empty means not audited. This is the training label, not the full ground truth.
- `ground_truth.csv`: full evasion label and typology (T1–T4) for evaluation only.
- `peta_identitas_opsiB.csv`: maps the hidden entity id to the taxpayer id the system is allowed to see.

## Regenerate

Each seed has its exact generator configuration in `data/generator/configs/seed_<s>.json` (also shipped as `data/seed_<s>/config_generator.json`). From the repository root:

```bash
python data/generator/generate.py data/generator/configs/seed_<s>.json <out_dir>
```

The generator writes `paket_sistem/`, `paket_evaluator/`, and `metadata_generator/` under `<out_dir>`. Copy `paket_sistem/{input,label_train,label_val}` to `data/seed_<s>/sistem/` and `paket_evaluator/*` to `data/seed_<s>/evaluator/`, then check the hashes below. `metadata_generator/` is not used by any system or by the evaluator and is not released. `data/generator/config.json` is the base template (10,000 taxpayers); the released data use the per-seed files (20,000 taxpayers).

## Check the manifest

`manifest.csv` has columns `file`, `ukuran_byte`, `sha256`, `sha256_lf`, `jumlah_baris`. `sha256` is the hash of the file bytes. `sha256_lf` is the hash after carriage returns are removed, so a copy whose line endings were converted to CRLF can still be checked. From the seed directory:

```bash
python -c "import hashlib,pathlib,csv; p=pathlib.Path('.');
rows=list(csv.DictReader(open('manifest.csv',encoding='utf-8')));
bad=[r['file'] for r in rows if (p/r['file']).is_file() and hashlib.sha256((p/r['file']).read_bytes()).hexdigest() not in (r['sha256'], r['sha256_lf'])];
print('mismatch', len(bad))"
```

A mismatch means the file is not the released table. Do not silently continue.
