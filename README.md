# CENG 463 – Machine Learning: Take-Home Midterm

Individual submission. All experiments use the global random seed defined in `src/config.py` (`SEED = 42`).

## Datasets
| Use | Dataset | Source | Target |
|---|---|---|---|
| Classification (Q1, Q2, Q4, Q5) | Bank Marketing, `bank-full.csv` | UCI ML Repository, id 222 (Moro et al., 2011) | `y` (yes/no) |
| Regression (Q3) | California Housing, 1990 census (Géron version) | `ageron/handson-ml2` GitHub repository | `median_house_value` (USD) |

Exact file checksums are recorded in `data/raw/CHECKSUMS.txt` after download.

## Project structure
```
CENG463_Midterm/
├── README.md            this file: setup and reproduction steps
├── requirements.txt     Python dependencies
├── LLM_USAGE_LOG.md     running log for the LLM Usage Disclosure section
├── src/
│   ├── config.py        global seed and all paths
│   ├── download_data.py downloads both datasets into data/raw/
│   ├── data_utils.py    raw loaders (no preprocessing)
│   ├── splits.py        creates/loads the fixed train/validation/test split
│   ├── preprocessing.py leakage-safe preprocessing pipeline (classification)
│   ├── models.py        model builders (same pipeline for every question)
│   ├── evaluation.py    tuning (5-fold CV) and evaluation helpers
│   ├── plot_style.py    shared figure style
│   └── env_info.py      writes results/environment.txt
├── data/
│   ├── raw/             downloaded CSV files + CHECKSUMS.txt
│   └── splits/          saved train/validation/test indices (fixed split)
├── notebooks/           one notebook per question (Q1_data_preparation.ipynb, ...)
├── results/
│   ├── tuned/           frozen hyperparameters (JSON) and the Q5 selection rule
│   ├── figures/         saved plots
│   └── tables/          saved result tables (CSV / LaTeX)
└── report/              LaTeX source and compiled PDF
```

## Reproducing the results
From the project root (Windows PowerShell shown; use `source .venv/bin/activate` on Linux/macOS):
```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
pip freeze > requirements-lock.txt   # exact versions used
python src/download_data.py
python src/env_info.py
jupyter notebook
```
Then run the notebooks in order: Q1 → Q2 → Q3 → Q4 → Q5.
Q1 creates the fixed split in `data/splits/`, which Q2, Q4 and Q5 reuse; Q2 and Q4 save tuned
hyperparameters to `results/tuned/`, which Q4 and Q5 read. Q3 is independent (regression).
The LaTeX report is `report/main.tex` (compile from `report/`).
