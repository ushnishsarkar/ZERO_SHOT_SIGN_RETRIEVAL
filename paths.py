"""Locations of data that are not part of the repository. Each can be set with an environment variable; the
defaults are folders inside the repository (ignored by git)."""
import os

REPO = os.path.dirname(os.path.abspath(__file__))
# landmark archives, one folder per dataset (extractor/extract_landmarks.py writes them here)
LANDMARKS = os.environ.get("HYPRET_LANDMARKS", os.path.join(REPO, "data", "landmarks"))
# CISLR release (dataset.csv, prototype.csv, test.csv, videos) and its prepared eval/ folder
CISLR = os.environ.get("HYPRET_CISLR", os.path.join(REPO, "data", "cislr"))
# clone of https://github.com/Pwindle1/sign-transfer-learning (Lanza, 2026), only for analysis/d22, d23, v41_facts
LANZA = os.environ.get("HYPRET_LANZA", os.path.join(REPO, "external", "lanza"))
# signer-disjoint INCLUDE split (signer IDs), shipped with the repository
INCLUDE_SPLIT = os.path.join(REPO, "data", "include_signer_split")
