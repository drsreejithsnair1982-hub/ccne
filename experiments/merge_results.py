"""Merge result folders into one table and recompute summaries and statistics vs CC-NE.

The first-round CC-NE (pure parasite fitness) and its ablations are renamed with a -v1 suffix;
baselines come from the first full run (identical folds and seeds), CENNT from its own run,
and the revised CC-NE family from the rerun.
"""
import sys
from pathlib import Path
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_cv import compare

v1, cennt, v2, out = map(Path, sys.argv[1:5])
out.mkdir(parents=True, exist_ok=True)


def load(tag=""):
    a = pd.read_csv(v1 / f"folds{tag}.csv")
    ren = {"CCNE": "CCNE-v1", "CCNE-noHoF": "CCNE-v1-noHoF", "CCNE-noFilter": "CCNE-v1-noFilter",
           "CCNE-inner": "CCNE-v1-inner"}
    a["model"] = a.model.replace(ren)
    parts = [a]
    if (cennt / f"folds{tag}.csv").exists():
        c = pd.read_csv(cennt / f"folds{tag}.csv")
        parts.append(c[c.model == "CENNT-Castellani"])
    parts.append(pd.read_csv(v2 / f"folds{tag}.csv"))
    return pd.concat(parts, ignore_index=True)


mets = ["mcc", "gmean", "f1", "bacc", "auc", "acc", "sens", "spec", "fit_time", "n_params"]
for tag in ["", "_noise0.1", "_noise0.2"]:
    if not (v2 / f"folds{tag}.csv").exists():
        continue
    df = load(tag)
    df.to_csv(out / f"folds{tag}.csv", index=False)
    s = df.groupby(["dataset", "model"])[mets].agg(["mean", "std"])
    s.columns = [f"{m}_{k}" for m, k in s.columns]
    s.to_csv(out / f"summary{tag}.csv")
    compare(df).to_csv(out / f"stats_vs_CCNE{tag}.csv", index=False)
    print(tag or "clean", "->", len(df), "rows")
