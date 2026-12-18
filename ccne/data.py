"""Loaders for the three UCI clinical datasets used in the study.

Every loader returns (X, y, groups, feature_names) with y = 1 for the MINORITY class.
groups is None except for Parkinsons, where it holds the subject id (recordings of the
same subject must never be split across train and test folds).
"""
from pathlib import Path
import numpy as np
import pandas as pd


def _find(root, pattern):
    hits = sorted(Path(root).rglob(pattern))
    if not hits:
        raise FileNotFoundError(f"{pattern} not found under {root}")
    return hits[0]


def load_haberman(root):
    df = pd.read_csv(_find(root, "haberman.data"), header=None,
                     names=["age", "op_year", "pos_nodes", "status"])
    y = (df.status == 2).astype(int).values            # died within 5 years (minority)
    X = df[["age", "op_year", "pos_nodes"]].astype(float).values
    return X, y, None, ["age", "op_year", "pos_nodes"]


def load_ilpd(root):
    cols = ["age", "gender", "TB", "DB", "alkphos", "sgpt", "sgot", "TP", "ALB", "AG", "sel"]
    df = pd.read_csv(_find(root, "*ILPD*.csv"), header=None, names=cols)
    df["gender"] = (df.gender.astype(str).str.strip() == "Male").astype(float)
    y = (df.sel == 2).astype(int).values                # non-liver patient (minority)
    X = df.drop(columns="sel").astype(float).values     # NaNs (4 in AG) imputed in-fold
    return X, y, None, cols[:-1]


def load_parkinsons(root):
    df = pd.read_csv(_find(root, "parkinsons.data"))
    groups = df.name.str.rsplit("_", n=1).str[0].values
    y = (df.status == 0).astype(int).values             # healthy (minority)
    feats = [c for c in df.columns if c not in ("name", "status")]
    return df[feats].astype(float).values, y, groups, feats


# ---------------------------------------------------------------- additional datasets
# Pima, Wisconsin-original (biopsy), birthwt, kyphosis and ischemic_stroke are the copies
# distributed with the R packages MASS / rpart / modeldata (via the `rdatasets` package);
# WDBC is the copy bundled with scikit-learn. Save them with experiments/fetch_extra.py.

def _csv(root, name):
    return pd.read_csv(_find(root, f"{name}.csv"))


def load_pima(root):
    df = pd.concat([_csv(root, "Pima.tr"), _csv(root, "Pima.te")], ignore_index=True)
    feats = ["npreg", "glu", "bp", "skin", "bmi", "ped", "age"]
    return df[feats].astype(float).values, (df.type == "Yes").astype(int).values, None, feats


def load_wdbc(root):
    df = _csv(root, "wdbc")
    feats = [c for c in df.columns if c != "target"]
    return df[feats].astype(float).values, (df.target == 0).astype(int).values, None, feats  # malignant


def load_biopsy(root):
    df = _csv(root, "biopsy")
    feats = [f"V{i}" for i in range(1, 10)]                      # NaNs (16 in V6) imputed in-fold
    return df[feats].astype(float).values, (df["class"] == "malignant").astype(int).values, None, feats


def load_birthwt(root):
    df = _csv(root, "birthwt")                                   # bwt dropped: it defines the label
    df = pd.get_dummies(df.drop(columns=["rownames", "bwt"]), columns=["race"], dtype=float)
    feats = [c for c in df.columns if c != "low"]
    return df[feats].astype(float).values, df.low.astype(int).values, None, feats


def load_kyphosis(root):
    df = _csv(root, "kyphosis")
    feats = ["Age", "Number", "Start"]
    return df[feats].astype(float).values, (df.Kyphosis == "present").astype(int).values, None, feats


def load_stroke(root):
    df = _csv(root, "ischemic_stroke")
    feats = [c for c in df.columns if c not in ("rownames", "stroke")]
    y = (df.stroke.astype(str).str.lower() == "yes").astype(int).values
    if y.mean() > 0.5:
        y = 1 - y
    return df[feats].astype(float).values, y, None, feats


LOADERS = {"haberman": load_haberman, "ilpd": load_ilpd, "parkinsons": load_parkinsons,
           "pima": load_pima, "wdbc": load_wdbc, "biopsy": load_biopsy, "birthwt": load_birthwt,
           "kyphosis": load_kyphosis, "stroke": load_stroke}


def load(name, root):
    return LOADERS[name.lower()](root)
