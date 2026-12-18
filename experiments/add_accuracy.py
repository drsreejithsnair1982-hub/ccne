"""Add plain accuracy to a folds.csv written before the 'acc' column existed, using the
fold's sensitivity, specificity and class counts (acc = (sens*P + spec*N) / n)."""
import sys
from pathlib import Path
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ccne.data import load
from run_cv import splits

folds_csv, data, repeats = sys.argv[1], sys.argv[2], int(sys.argv[3])
df = pd.read_csv(folds_csv)
cnt = {}
for ds in df.dataset.unique():
    X, y, g, _ = load(ds, data)
    for r, f, tr, te in splits(X, y, g, repeats, 5):
        cnt[(ds, r, f)] = (int(y[te].sum()), int((y[te] == 0).sum()))
P = df.apply(lambda r: cnt[(r["dataset"], r["repeat"], r["fold"])][0], axis=1)
N = df.apply(lambda r: cnt[(r["dataset"], r["repeat"], r["fold"])][1], axis=1)
assert ((P + N) == df.n_test).all()
df["acc"] = (df.sens * P + df.spec * N) / (P + N)
df.to_csv(folds_csv, index=False)
print("added acc to", len(df), "rows")
