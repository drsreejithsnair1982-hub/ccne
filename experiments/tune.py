"""Choose ONE shared CC-NE configuration by inner CV on a development split.

For each dataset a single development outer split (seed 999) is drawn; only its TRAINING part
is used here, split again into 3 inner folds (subject-grouped for Parkinsons). The configuration
with the best mean inner G-mean across the three datasets is reported and is then fixed for
all datasets in run_cv.py. No outer test fold of the main experiment is touched for selection
decisions beyond this shared development split.
"""
import argparse, itertools, json, sys, warnings
from pathlib import Path
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold
from sklearn.metrics import recall_score
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ccne import CCNEClassifier
from ccne.data import load
warnings.filterwarnings("ignore")

GRID = dict(generations=[150, 300], subset_frac=[0.3, 0.6], parsimony=[0.01, 0.05], ensemble=[1, 5])


def cv(X, y, g, k, seed):
    if g is None:
        return StratifiedKFold(k, shuffle=True, random_state=seed).split(X, y)
    return StratifiedGroupKFold(k, shuffle=True, random_state=seed).split(X, y, g)


def fit_eval(cfg, X, y, tr, te, seed):
    imp = SimpleImputer(strategy="median").fit(X[tr]); sc = StandardScaler().fit(imp.transform(X[tr]))
    f = lambda A: sc.transform(imp.transform(A))
    m = CCNEClassifier(random_state=seed, **cfg).fit(f(X[tr]), y[tr])
    p = m.predict(f(X[te]))
    return np.sqrt(recall_score(y[te], p, pos_label=1) * recall_score(y[te], p, pos_label=0))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--data", required=True)
    ap.add_argument("--out", default="results"); ap.add_argument("--jobs", type=int, default=-1)
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--grid", default=None, help="JSON dict of lists overriding GRID")
    ap.add_argument("--base", default="{}", help="JSON dict of fixed parameters")
    a = ap.parse_args()
    grid = json.loads(a.grid) if a.grid else GRID
    base = json.loads(a.base)
    cfgs = [{**base, **dict(zip(grid, v))} for v in itertools.product(*grid.values())]
    tasks, keys = [], []
    for ds in ["haberman", "ilpd", "parkinsons"]:
        X, y, g, _ = load(ds, a.data)
        dev_tr, _ = next(cv(X, y, g, 5, 999))
        Xd, yd, gd = X[dev_tr], y[dev_tr], (None if g is None else g[dev_tr])
        for ci, cfg in enumerate(cfgs):
            for s in range(a.seeds):
                for itr, ite in cv(Xd, yd, gd, 3, s):
                    tasks.append(delayed(fit_eval)(cfg, Xd, yd, itr, ite, s)); keys.append((ds, ci))
    res = Parallel(n_jobs=a.jobs)(tasks)
    df = pd.DataFrame(keys, columns=["dataset", "cfg"]); df["gmean"] = res
    t = df.groupby(["cfg", "dataset"]).gmean.mean().unstack()
    t["mean"] = t.mean(1)
    t = t.join(pd.DataFrame(cfgs)).sort_values("mean", ascending=False)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    t.to_csv(Path(a.out) / "tuning.csv")
    print(t.round(3).to_string())
    best = cfgs[int(t.index[0])]
    json.dump(best, open(Path(a.out) / "best_config.json", "w"), indent=1)
    print("BEST", best)


if __name__ == "__main__":
    main()
