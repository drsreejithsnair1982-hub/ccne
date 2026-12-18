# CC-NE: Competitive Co-evolutionary Neuroevolution

Gradient-free framework that jointly evolves **network topology, hyperparameters and
weights** (host population) against **difficulty-weighted instance subsets** (parasite
population), with a **Hall of Fame Pareto archive** against cyclic forgetting.

## Install
    pip install -r requirements.txt

## Files
| File | What it does |
|---|---|
| `ccne/hosts.py` | Mixed-integer host genome: layers {1,2}, units, activation, feature mask, connection masks, weights, decision threshold, self-adaptive sigma. Vectorised forward pass for the whole population. |
| `ccne/parasites.py` | Instance model (EMA difficulty, kNN borderline score, suspected-mislabel trust), parasite subsets, Pareto Hall of Fame. |
| `ccne/model.py` | `CCNEClassifier` (scikit-learn API): the coevolutionary loop and final model selection. |
| `ccne/data.py` | Loaders for Haberman, ILPD, Parkinsons (y = 1 is the minority class). |
| `ccne/castellani.py` | Re-implementation of CENNT (Castellani, Neurocomputing 667 (2026) 132361), the competing coevolutionary baseline. Deviations are listed in its docstring. |
| `experiments/tune.py` | Chooses one shared configuration by inner 3-fold CV on the training part of a single development split (seed 999). |
| `experiments/merge_results.py` | Merges the v1 run, the CENNT run and the revised run into one table with statistics. |
| `experiments/run_cv.py` | Repeated (subject-grouped for Parkinsons) 5-fold CV of CC-NE, 4 ablations and 6 baselines; stats vs CC-NE. |

## Algorithm (one generation)
1. Every host predicts every training row once -> correctness matrix C (hosts x rows).
2. Instance model update: failure rate p_i, EMA difficulty d_i, trust tau_i
   (tau_i = 0.2 when d_i >= 0.9 and >= 80 % of the 5 nearest neighbours have the other label).
3. Parasite objectives on its subset S:
   o1 = mean tau_i * 4 p_i (1 - p_i)   (discriminative difficulty, 0 for trivial AND impossible rows -> no disengagement)
   o2 = mean tau_i * (d_i + border_i)/2 (hardness + class-boundary coverage)
   fitness = o1 + 0.5 o2.
4. Hall of Fame: top-5 parasites enter if non-dominated on (o1, o2, novelty); capacity 30, pruned by crowding distance (generation of discovery is a 4th objective).
5. Host fitness = lambda_t x S(full training fold) + (1 - lambda_t) x mean S(opponent subsets),
   where S = difficulty-weighted G-mean (w_i = tau_i (1 + d_i)) + 0.1 x soft balanced score, the
   opponents are the 5 best current parasites + 5 HoF samples, and a parsimony penalty
   0.01 x complexity is subtracted. lambda_t is annealed from 1 to 0.8 over the first 30 % of
   generations (parasite pressure is phased in). v1 used lambda = 0 (pure parasite fitness).
6. Host Pareto archive on (training G-mean, -complexity).
7. Reproduction: elitism + tournament(3); hosts use block-uniform crossover + self-adaptive Gaussian weight mutation + structural mutation; parasites use union crossover + difficulty-guided replacement.

Final model: from the host archive, the most parsimonious host within 0.01 G-mean of the best
(`selection="train"`), or chosen on a 20 % inner hold-out of the training fold (`selection="inner"`).
Test folds are never used.

Evaluation budget is logged as `n_evaluations_` (host x instance forward passes);
per-generation curves are in `history_` (fitness, complexity, engagement, HoF size, suspected-noise count).

## Configuration history (all chosen on the development split only)
* Round 0 (`results_tuning/tuning_round0.csv`): 300 generations, parasite subset 30 %, parsimony 0.01.
* Round 1 (`tuning_round1.csv`): blending the full-set score (lambda = 0.8) beat pure parasite fitness.
* Round 2 (`tuning_round2.csv`): phasing in parasites over 30 % of the run helped (mainly Parkinsons);
  a (1+lambda)-ES weight polish and a 5-host Hall of Fame ensemble did not, so both are off by default
  (`polish_iters`, `ensemble` parameters). The single-network setting was kept because it was within
  0.001 G-mean of the ensemble and five times smaller.
Note that dev-split estimates vary by up to 0.2 G-mean on Parkinsons between seeds, so these choices are weak.

## Datasets
Original three (UCI uploads): Haberman, ILPD, Parkinsons (subject-grouped CV).
Added five (UCI and OpenML are not reachable from the build environment, so the copies bundled with
R packages and scikit-learn are used; `experiments/fetch_extra.py` saves them):
Pima diabetes (MASS Pima.tr + Pima.te, 532 complete cases), WDBC (scikit-learn), Wisconsin original /
biopsy (MASS), low birth weight (MASS birthwt, `bwt` dropped because it defines the label), kyphosis (rpart).
ischemic_stroke has a loader but is excluded from the analysis because it is balanced (IR 1.03).

## Experiments and result folders
* `results_full/`            10x5 CV on Haberman, ILPD, Parkinsons; v1 and revised CC-NE, ablations, CENNT, baselines; label noise 10 % / 20 %.
* `results_new_datasets/`     10x5 CV on the five added datasets.
* `results_friedman/`         Friedman + Iman-Davenport, average ranks, Nemenyi CD, Holm post-hoc vs CC-NE over all 8 datasets
                              (`python experiments/friedman.py OUT results_full/folds.csv results_new_datasets/folds.csv --models ...`).
* `results_imbalance/`        5x5 CV with the TRAINING minority subsampled to IR 5 and IR 10 (`--train-ir`); test folds keep the natural ratio.

## Metrics
MCC and G-mean are the headline metrics; minority-class F1, balanced accuracy, AUC, sensitivity and
specificity are also reported. Plain accuracy (`acc`) is included only to show how it misleads on
imbalanced data (the untuned MLP has the highest accuracy and the lowest sensitivity).

## Run
    python experiments/run_cv.py --data /path/to/datasets --out results --repeats 10 --jobs -1
    # label-noise robustness (flip 10 % of training labels, test labels clean)
    python experiments/run_cv.py --data /path/to/datasets --out results --label-noise 0.1 --models CCNE CCNE-noFilter MLP-SMOTE-tuned LR-bal
    # quick check
    python experiments/run_cv.py --data /path/to/datasets --repeats 1 --models CCNE LR-bal

`--data` is any folder containing `haberman.data`, `Indian Liver Patient Dataset (ILPD).csv` and
`parkinsons.data` (searched recursively).

Outputs: `folds.csv` (one row per fold x model, incl. evolved architecture),
`summary.csv` (mean/std), `stats_vs_CCNE.csv` (Nadeau-Bengio corrected t-test with Holm
correction, plus Wilcoxon, wins/losses).

## Use directly
```python
from ccne import CCNEClassifier
clf = CCNEClassifier(generations=150, random_state=0, verbose=1).fit(X_train_scaled, y_train)
clf.predict(X_test_scaled); clf.best_info_   # {'hidden': [7], 'activation': 'relu', ...}
```
Scale inputs first (the runner does median imputation + standardisation inside each fold).

## Data
No datasets are redistributed here. Haberman, ILPD and Parkinsons come from the UCI Machine Learning
Repository; the five added datasets are fetched with `python experiments/fetch_extra.py data_extra`.

## Licence
MIT (see `LICENSE`).
