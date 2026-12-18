"""Multi-dataset comparison (Demsar, JMLR 2006): Friedman test, Iman-Davenport correction,
average ranks, Nemenyi critical difference, Holm post-hoc vs a control (CC-NE) and per-pair
Wilcoxon signed-rank tests on dataset means.

python experiments/friedman.py out_dir folds1.csv folds2.csv ... [--metric mcc gmean]
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

# Nemenyi q_0.05 values (Demsar 2006, Table 5a) for k = 2..11
Q05 = {2: 1.960, 3: 2.343, 4: 2.569, 5: 2.728, 6: 2.850, 7: 2.949, 8: 3.031, 9: 3.102,
       10: 3.164, 11: 3.219}


def analyse(means, control):
    """means: DataFrame datasets x models (higher is better)."""
    N, k = means.shape
    ranks = means.rank(axis=1, ascending=False)
    R = ranks.mean()
    chi2, p_f = stats.friedmanchisquare(*[means[c].values for c in means.columns])
    ff = (N - 1) * chi2 / (N * (k - 1) - chi2)
    p_id = stats.f.sf(ff, k - 1, (k - 1) * (N - 1))
    cd = Q05.get(k, np.nan) * np.sqrt(k * (k + 1) / (6 * N))
    se = np.sqrt(k * (k + 1) / (6 * N))
    rows = []
    for m in means.columns:
        if m == control:
            continue
        z = (R[m] - R[control]) / se
        p = 2 * stats.norm.sf(abs(z))
        try:
            pw = stats.wilcoxon(means[control] - means[m]).pvalue
        except ValueError:
            pw = 1.0
        rows.append(dict(vs=m, rank_diff=R[m] - R[control], z=z, p=p, p_wilcoxon_datasets=pw,
                         ds_wins=int((means[control] > means[m]).sum()),
                         ds_losses=int((means[control] < means[m]).sum())))
    post = pd.DataFrame(rows).sort_values("p")
    # Holm step-down
    adj, run = [], 0.0
    for i, p in enumerate(post.p):
        run = max(run, (len(post) - i) * p)
        adj.append(min(run, 1.0))
    post["p_holm"] = adj
    summary = dict(N=N, k=k, friedman_chi2=chi2, p_friedman=p_f, iman_davenport_F=ff,
                   p_iman_davenport=p_id, nemenyi_CD=cd)
    return R.sort_values(), post, summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("folds", nargs="+")
    ap.add_argument("--metric", nargs="+", default=["mcc", "gmean"])
    ap.add_argument("--models", nargs="+", default=None)
    ap.add_argument("--control", default="CCNE")
    a = ap.parse_args()
    df = pd.concat([pd.read_csv(f) for f in a.folds], ignore_index=True)
    if a.models:
        df = df[df.model.isin(a.models)]
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    for met in a.metric:
        means = df.groupby(["dataset", "model"])[met].mean().unstack().dropna(axis=1)
        means.round(4).to_csv(out / f"dataset_means_{met}.csv")
        R, post, summ = analyse(means, a.control)
        R.rename("avg_rank").to_csv(out / f"avg_ranks_{met}.csv")
        post.to_csv(out / f"posthoc_vs_{a.control}_{met}.csv", index=False)
        pd.Series(summ).to_csv(out / f"friedman_{met}.csv")
        print(f"\n=== {met.upper()}  N={summ['N']} datasets, k={summ['k']} methods")
        print(f"Friedman chi2={summ['friedman_chi2']:.2f} p={summ['p_friedman']:.4f}; "
              f"Iman-Davenport F={summ['iman_davenport_F']:.2f} p={summ['p_iman_davenport']:.4f}; "
              f"Nemenyi CD={summ['nemenyi_CD']:.2f}")
        print(R.round(2).to_string())
        print(post.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
