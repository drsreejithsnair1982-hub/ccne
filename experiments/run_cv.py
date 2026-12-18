"""Repeated cross-validation of CC-NE, its ablations and baselines.

Example
-------
python experiments/run_cv.py --data /path/to/datasets --out results \
       --datasets haberman ilpd parkinsons --repeats 10 --jobs -1

Protocol
--------
* Repeated stratified 5-fold CV (Haberman, ILPD); repeated *subject-grouped* stratified
  5-fold CV for Parkinsons, so no subject appears in both train and test.
* Imputation and scaling are fitted on the training fold only.
* Test folds are never seen during evolution, tuning or model selection.
* --label-noise p flips a fraction p of the TRAINING labels (test labels stay clean) for the
  robustness experiment on borderline / mislabelled cases.
"""
import argparse
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import stats
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score, matthews_corrcoef,
                             recall_score, roc_auc_score)
from sklearn.model_selection import (GridSearchCV, StratifiedGroupKFold, StratifiedKFold)
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ccne import CCNEClassifier          # noqa: E402
from ccne.castellani import CENNTClassifier   # noqa: E402
from ccne.data import load              # noqa: E402

warnings.filterwarnings("ignore")


def make_models(gens):
    pre = [("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]
    cc = dict(generations=gens)
    mlp_grid = {"clf__hidden_layer_sizes": [(4,), (8,), (16,), (8, 4)],
                "clf__alpha": [1e-4, 1e-2, 1.0]}
    return {
        # proposed method and ablations
        "CCNE":          Pipeline(pre + [("clf", CCNEClassifier(**cc))]),
        "CCNE-inner":    Pipeline(pre + [("clf", CCNEClassifier(selection="inner", **cc))]),
        "CCNE-noHoF":    Pipeline(pre + [("clf", CCNEClassifier(hof_size=0, n_opp_hof=0, **cc))]),
        "CCNE-noFilter": Pipeline(pre + [("clf", CCNEClassifier(noise_filter=False, **cc))]),
        "CCNE-v1":       Pipeline(pre + [("clf", CCNEClassifier(full_weight=0.0, phase_in=0.0, **cc))]),
        "NE-noCoevo":    Pipeline(pre + [("clf", CCNEClassifier(coevolve=False, **cc))]),
        # competing coevolutionary method (Castellani 2026, CENNT), same generation budget
        "CENNT-Castellani": Pipeline(pre + [("clf", CENNTClassifier(generations=gens))]),
        # baselines
        "LR-bal":   Pipeline(pre + [("clf", LogisticRegression(class_weight="balanced", max_iter=5000))]),
        "RF-bal":   Pipeline(pre + [("clf", RandomForestClassifier(300, class_weight="balanced"))]),
        "SVM-bal":  Pipeline(pre + [("clf", SVC(class_weight="balanced", probability=True))]),
        "MLP":      Pipeline(pre + [("clf", MLPClassifier((16,), max_iter=2000))]),
        "MLP-SMOTE": Pipeline(pre + [("sm", SMOTE(k_neighbors=5)), ("clf", MLPClassifier((16,), max_iter=2000))]),
        "MLP-SMOTE-tuned": GridSearchCV(
            Pipeline(pre + [("sm", SMOTE(k_neighbors=5)), ("clf", MLPClassifier(max_iter=2000))]),
            mlp_grid, scoring="balanced_accuracy", cv=3),
    }


def set_seed(est, seed):
    params = {k: seed for k in est.get_params() if k.endswith("random_state")}
    return est.set_params(**params)


def metrics(y, pred, score):
    sens = recall_score(y, pred, pos_label=1, zero_division=0)
    spec = recall_score(y, pred, pos_label=0, zero_division=0)
    return dict(mcc=matthews_corrcoef(y, pred), gmean=np.sqrt(sens * spec),
                f1=f1_score(y, pred, zero_division=0), bacc=balanced_accuracy_score(y, pred),
                acc=accuracy_score(y, pred), auc=roc_auc_score(y, score), sens=sens, spec=spec)


def splits(X, y, groups, repeats, folds):
    for r in range(repeats):
        if groups is None:
            cv = StratifiedKFold(folds, shuffle=True, random_state=r).split(X, y)
        else:
            cv = StratifiedGroupKFold(folds, shuffle=True, random_state=r).split(X, y, groups)
        for f, (tr, te) in enumerate(cv):
            yield r, f, tr, te


def run_one(ds, name, est, X, y, tr, te, r, f, noise, train_ir=0.0):
    seed = 1000 * r + f
    if train_ir > 0:                       # subsample the training minority to a target IR
        rng = np.random.default_rng(seed + 13)
        mn, mj = tr[y[tr] == 1], tr[y[tr] == 0]
        keep = max(6, int(round(len(mj) / train_ir)))
        if keep < len(mn):
            mn = rng.choice(mn, keep, replace=False)
        tr = np.sort(np.concatenate([mn, mj]))
    ytr = y[tr].copy()
    if noise > 0:
        rng = np.random.default_rng(seed + 7)
        flip = rng.random(len(ytr)) < noise
        ytr[flip] = 1 - ytr[flip]
    est = set_seed(clone(est), seed)
    t = time.time()
    est.fit(X[tr], ytr)
    fit_time = time.time() - t
    row = dict(dataset=ds, model=name, repeat=r, fold=f, n_train=len(tr), n_test=len(te),
               fit_time=fit_time, **metrics(y[te], est.predict(X[te]), est.predict_proba(X[te])[:, 1]))
    clf = est.named_steps["clf"] if hasattr(est, "named_steps") else None
    if isinstance(clf, CCNEClassifier):
        row.update(n_params=clf.best_info_["n_params"], hidden=str(clf.best_info_["hidden"]),
                   activation=clf.best_info_["activation"], features_used=clf.best_info_["features_used"],
                   threshold=clf.best_info_["threshold"], evaluations=clf.n_evaluations_,
                   hof_size=len(clf.hof_), suspected_noise=clf.instance_model_.n_suspect)
    elif isinstance(clf, CENNTClassifier):
        row.update(n_params=clf.n_params_, evaluations=clf.evaluations_)
    return row


def corrected_ttest(d, n_train, n_test):
    """Nadeau & Bengio corrected resampled t-test for repeated CV differences."""
    k = len(d)
    var = np.var(d, ddof=1)
    if var == 0:
        return 0.0, 1.0
    t = d.mean() / np.sqrt((1 / k + n_test / n_train) * var)
    return t, 2 * stats.t.sf(abs(t), k - 1)


def holm(p):
    p = np.asarray(p)
    o = np.argsort(p)
    adj = np.empty_like(p)
    run = 0.0
    for i, j in enumerate(o):
        run = max(run, (len(p) - i) * p[j])
        adj[j] = min(run, 1.0)
    return adj


def compare(df, ref="CCNE", mets=("mcc", "gmean", "f1", "bacc", "auc", "sens")):
    rows = []
    for ds, g in df.groupby("dataset"):
        a = g[g.model == ref].set_index(["repeat", "fold"])
        n_tr, n_te = g.n_train.mean(), g.n_test.mean()
        for m in mets:
            block = []
            for other in sorted(set(g.model) - {ref}):
                b = g[g.model == other].set_index(["repeat", "fold"])
                d = (a[m] - b[m]).dropna().values
                t, p = corrected_ttest(d, n_tr, n_te)
                try:
                    pw = stats.wilcoxon(d).pvalue
                except ValueError:
                    pw = 1.0
                block.append(dict(dataset=ds, metric=m, vs=other, mean_diff=d.mean(),
                                  wins=int((d > 0).sum()), losses=int((d < 0).sum()),
                                  p_corrected_t=p, p_wilcoxon=pw))
            adj = holm([x["p_corrected_t"] for x in block])
            for x, q in zip(block, adj):
                x["p_corrected_t_holm"] = q
            rows += block
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="folder that contains the dataset files")
    ap.add_argument("--out", default="results")
    ap.add_argument("--datasets", nargs="+", default=["haberman", "ilpd", "parkinsons"])
    ap.add_argument("--models", nargs="+", default=None, help="subset of model names")
    ap.add_argument("--repeats", type=int, default=10)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--generations", type=int, default=300)
    ap.add_argument("--label-noise", type=float, default=0.0)
    ap.add_argument("--train-ir", type=float, default=0.0,
                    help="subsample the minority class of each TRAINING fold to this imbalance ratio")
    ap.add_argument("--jobs", type=int, default=-1)
    a = ap.parse_args()

    models = make_models(a.generations)
    if a.models:
        models = {k: models[k] for k in a.models}
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tag = f"_noise{a.label_noise:g}" if a.label_noise > 0 else ""
    tag += f"_ir{a.train_ir:g}" if a.train_ir > 0 else ""

    tasks = []
    for ds in a.datasets:
        X, y, groups, _ = load(ds, a.data)
        for r, f, tr, te in splits(X, y, groups, a.repeats, a.folds):
            for name, est in models.items():
                tasks.append(delayed(run_one)(ds, name, est, X, y, tr, te, r, f, a.label_noise, a.train_ir))
    print(f"{len(tasks)} fits ...", flush=True)
    rows = Parallel(n_jobs=a.jobs, verbose=5)(tasks)
    df = pd.DataFrame(rows)
    df.to_csv(out / f"folds{tag}.csv", index=False)

    # headline metrics: MCC and G-mean; plain accuracy is reported only to show how it misleads
    mets = ["mcc", "gmean", "f1", "bacc", "auc", "acc", "sens", "spec", "fit_time"]
    extra = [c for c in ("n_params", "evaluations", "suspected_noise") if c in df]
    summ = df.groupby(["dataset", "model"])[mets + extra].agg(["mean", "std"])
    summ.columns = [f"{m}_{s}" for m, s in summ.columns]
    summ.to_csv(out / f"summary{tag}.csv")
    pretty = df.groupby(["dataset", "model"])[["mcc", "gmean", "f1", "bacc", "auc", "acc", "sens", "spec"]].agg(
        lambda s: f"{s.mean():.3f}±{s.std():.3f}")
    print(pretty.to_string())
    if "CCNE" in models and len(models) > 1:
        cmp_ = compare(df)
        cmp_.to_csv(out / f"stats_vs_CCNE{tag}.csv", index=False)
        print(cmp_[cmp_.metric.isin(["mcc", "gmean"])].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
