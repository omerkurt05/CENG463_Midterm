"""Central configuration shared by every script and notebook.

Keeping the seed and all paths in one place guarantees that every question
uses the same random seed and reads/writes the same files.
"""
from pathlib import Path

# Single global random seed used for splits, CV shuffling, models and bootstrap.
SEED = 42

# Project root = the folder that contains src/, data/, notebooks/, ...
ROOT = Path(__file__).resolve().parents[1]

DATA_RAW = ROOT / "data" / "raw"
SPLITS_DIR = ROOT / "data" / "splits"
FIGURES_DIR = ROOT / "results" / "figures"
TABLES_DIR = ROOT / "results" / "tables"

# Classification dataset (Questions 1, 2, 4, 5)
BANK_CSV = DATA_RAW / "bank-full.csv"
BANK_NAMES = DATA_RAW / "bank-names.txt"   # official variable documentation
BANK_TARGET = "y"                            # "yes" / "no": subscribed a term deposit?

# Regression dataset (Question 3)
HOUSING_CSV = DATA_RAW / "housing.csv"
HOUSING_TARGET = "median_house_value"        # US dollars, 1990 census

for _d in (DATA_RAW, SPLITS_DIR, FIGURES_DIR, TABLES_DIR):
    _d.mkdir(parents=True, exist_ok=True)
