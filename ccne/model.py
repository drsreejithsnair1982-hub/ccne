"""CC-NE classifier: the competitive coevolutionary loop, scikit-learn compatible."""
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.model_selection import train_test_split

from .hosts import HostPopulation
from .parasites import (InstanceModel, ParasitePopulation, HallOfFame, subset_objectives,
                        nondominated)


def _tournament(fit, n, rng, k=3):
    c = rng.integers(0, len(fit), (n, k))
    return c[np.arange(n), np.argmax(fit[c], 1)]


def weighted_gmean(correct, y, w, idx):
    """Difficulty-weighted G-mean of every host on the instance subset idx. -> (P,)"""
    yy, ww, cc = y[idx], w[idx], correct[:, idx]
    pos, neg = yy == 1, yy == 0
    tpr = (cc[:, pos] * ww[pos]).sum(1) / max(ww[pos].sum(), 1e-12)
    tnr = (cc[:, neg] * ww[neg]).sum(1) / max(ww[neg].sum(), 1e-12)
    return np.sqrt(tpr * tnr)


def soft_balanced(prob, y, idx):
    """Mean probability given to the true class, averaged over the two classes. -> (P,)"""
    yy, pp = y[idx], prob[:, idx]
    return 0.5 * (pp[:, yy == 1].mean(1) + (1 - pp[:, yy == 0]).mean(1))


class CCNEClassifier(BaseEstimator, ClassifierMixin):
    """Competitive Co-evolutionary Neuroevolution.

    Parameters
    ----------
    n_hosts, n_parasites : population sizes.
    generations          : number of coevolutionary generations.
    max_hidden1/2        : size of the maximal topology envelope.
    subset_frac          : parasite subset size as a fraction of the training set
                           (split evenly between minority and majority rows).
    n_opp_current        : number of best current parasites each host is evaluated on.
    n_opp_hof            : number of Hall-of-Fame parasites each host is evaluated on.
    hof_size             : Hall of Fame capacity (0 disables it -> ablation "no HoF").
    parsimony            : weight alpha of the complexity penalty in host fitness.
    difficulty_beta      : strength of difficulty weighting of instances in host fitness.
    coevolve             : False -> hosts are scored on the full, unweighted training set
                           (plain neuroevolution ablation, no parasites).
    noise_filter         : enable suspected-mislabel down-weighting.
    full_weight          : lambda in [0, 1]; host fitness = lambda x (difficulty-weighted score on
                           the FULL training fold) + (1 - lambda) x (score against parasites).
                           0 = pure competitive evaluation.
    phase_in             : fraction of the run over which the full-set weight is annealed from
                           1 down to full_weight (parasite pressure is phased in). 0 = off.
    polish_iters         : steps of a gradient-free (1+lambda)-ES (lambda = 16, 1/5th success
                           rule) that refine the real-valued genes of the selected host(s) on
                           the difficulty-weighted training fitness. 0 = off.
    ensemble             : k > 1 averages the probabilities of the k best archive hosts
                           (by the selection score) instead of using a single host.
    selection            : 'train' -> final host picked from the host archive by G-mean on
                           the whole training fold (parsimony tie-break);
                           'inner'  -> a stratified 20 % of the training fold is held out
                           only to pick the final host (never used during evolution).
    """

    def __init__(self, n_hosts=60, n_parasites=40, generations=300, max_hidden1=12,
                 max_hidden2=6, subset_frac=0.3, n_opp_current=5, n_opp_hof=5, hof_size=30,
                 parsimony=0.01, difficulty_beta=1.0, soft_weight=0.1, p_struct=0.2,
                 elite_hosts=2, elite_parasites=2, coevolve=True, noise_filter=True,
                 selection="train", select_tol=0.01, ensemble=1, full_weight=0.8, phase_in=0.3, polish_iters=0, random_state=None, verbose=0):
        self.n_hosts = n_hosts
        self.n_parasites = n_parasites
        self.generations = generations
        self.max_hidden1 = max_hidden1
        self.max_hidden2 = max_hidden2
        self.subset_frac = subset_frac
        self.n_opp_current = n_opp_current
        self.n_opp_hof = n_opp_hof
        self.hof_size = hof_size
        self.parsimony = parsimony
        self.difficulty_beta = difficulty_beta
        self.soft_weight = soft_weight
        self.p_struct = p_struct
        self.elite_hosts = elite_hosts
        self.elite_parasites = elite_parasites
        self.coevolve = coevolve
        self.noise_filter = noise_filter
        self.selection = selection
        self.select_tol = select_tol
        self.ensemble = ensemble
        self.full_weight = full_weight
        self.phase_in = phase_in
        self.polish_iters = polish_iters
        self.random_state = random_state
        self.verbose = verbose

    # ------------------------------------------------------------------ helpers
    def _host_fitness(self, correct, prob, y, w, opponents):
        g = np.mean([weighted_gmean(correct, y, w, np.concatenate(s)) for s in opponents], 0)
        s = np.mean([soft_balanced(prob, y, np.concatenate(s)) for s in opponents], 0)
        return g + self.soft_weight * s, g

    def _update_host_archive(self, hosts, gm_full, cx, cap=40):
        cand = HostPopulation.concat([self.host_archive_, hosts]) if self.host_archive_ else hosts
        F = np.concatenate([self._ha_F, np.c_[gm_full, -cx]]) if self.host_archive_ else np.c_[gm_full, -cx]
        keep = np.flatnonzero(nondominated(F))
        if len(keep) > cap:
            keep = keep[np.argsort(-F[keep, 0])[:cap]]
        self.host_archive_, self._ha_F = cand.take(keep), F[keep]

    def _polish(self, h, X, y, w, full, rng, lam=16):
        """(1+lambda)-ES on the real-valued genes of one host; topology is kept fixed."""
        from .hosts import REAL

        def score(pop):
            prob = pop.predict_proba(X)
            cor = (prob >= pop.g["thr"][:, None]).astype(int) == y[None, :]
            f, _ = self._host_fitness(cor, prob, y, w, [full])
            return f
        best_f = score(h)[0]
        sigma = 0.05
        for _ in range(self.polish_iters):
            kids = h.take(np.zeros(lam, int))
            for k in REAL:
                kids.g[k] = kids.g[k] + sigma * rng.normal(size=kids.g[k].shape)
            f = score(kids)
            j = int(np.argmax(f))
            succ = (f > best_f).mean()
            if f[j] >= best_f:
                h, best_f = kids.take([j]), f[j]
            sigma *= np.exp((succ - 0.2) / 0.8)     # 1/5th success rule
            sigma = float(np.clip(sigma, 1e-4, 0.5))
        return h

    # ------------------------------------------------------------------ fit
    def fit(self, X, y):
        X = np.asarray(X, float)
        y = np.asarray(y).astype(int)
        self.classes_ = np.array([0, 1])
        rng = np.random.default_rng(self.random_state)

        Xs = ys = None
        if self.selection == "inner":
            X, Xs, y, ys = train_test_split(X, y, test_size=0.2, stratify=y,
                                            random_state=int(rng.integers(1 << 31)))
        n, d = X.shape
        n_min, n_maj = int((y == 1).sum()), int((y == 0).sum())
        k = max(10, int(round(self.subset_frac * n)))
        k_min, k_maj = min(k // 2, n_min), min(k - k // 2, n_maj)

        inst = InstanceModel(X, y, use_noise_filter=self.noise_filter)
        hosts = HostPopulation.random(self.n_hosts, d, self.max_hidden1, self.max_hidden2, rng)
        paras = ParasitePopulation.random(self.n_parasites, y, k_min, k_maj, rng)
        hof = HallOfFame(self.hof_size if self.coevolve else 0)
        self.host_archive_, self._ha_F = None, None
        self.history_ = []
        full = (np.flatnonzero(y == 1), np.flatnonzero(y == 0))
        evals = 0

        for gen in range(self.generations):
            prob = hosts.predict_proba(X)                         # (P, n): one pass, all rows
            correct = (prob >= hosts.g["thr"][:, None]).astype(int) == y[None, :]
            evals += len(hosts) * n
            inst.update(correct)
            cx = hosts.complexity()
            gm_full = weighted_gmean(correct, y, np.ones(n), np.arange(n))

            if self.coevolve:
                o1, o2 = subset_objectives(paras.sets, inst)
                pfit = o1 + 0.5 * o2
                order = np.argsort(-pfit)
                hof.update([paras.sets[i] for i in order[:5]], o1[order[:5]], o2[order[:5]], gen)
                opponents = [paras.sets[i] for i in order[:self.n_opp_current]]
                opponents += hof.sample(self.n_opp_hof, rng)
                w = inst.host_weights(self.difficulty_beta)
            else:
                opponents, w = [full], np.ones(n)
            hfit, hg = self._host_fitness(correct, prob, y, w, opponents)
            lam = self.full_weight
            if self.phase_in > 0:
                lam = lam + (1 - lam) * max(0.0, 1 - gen / (self.phase_in * self.generations))
            if self.coevolve and lam > 0:
                hfull, _ = self._host_fitness(correct, prob, y, w, [full])
                hfit = lam * hfull + (1 - lam) * hfit
            hfit = hfit - self.parsimony * cx
            self._update_host_archive(hosts, gm_full, cx)

            self.history_.append(dict(gen=gen, host_best=float(hfit.max()), host_mean=float(hfit.mean()),
                                      gmean_train_best=float(gm_full.max()), complexity_mean=float(cx.mean()),
                                      engagement=float(inst.discrim.mean()), hof_size=len(hof),
                                      suspected_noise=inst.n_suspect, evals=evals))
            if self.verbose and (gen % max(1, self.generations // 10) == 0):
                h = self.history_[-1]
                print(f"gen {gen:4d} host_best={h['host_best']:.3f} gm_train={h['gmean_train_best']:.3f} "
                      f"cx={h['complexity_mean']:.2f} engage={h['engagement']:.3f} hof={len(hof)} "
                      f"noise={inst.n_suspect}")

            # ---- host reproduction (elitism + tournament + crossover + mutation)
            elite = np.argsort(-hfit)[:self.elite_hosts]
            m = len(hosts) - len(elite)
            pa, pb = _tournament(hfit, m, rng), _tournament(hfit, m, rng)
            kids = hosts.crossover(pa, pb, rng).mutate(rng, self.p_struct)
            hosts = HostPopulation.concat([hosts.take(elite), kids])

            # ---- parasite reproduction
            if self.coevolve:
                pe = order[:self.elite_parasites]
                m = len(paras) - len(pe)
                qa, qb = _tournament(pfit, m, rng), _tournament(pfit, m, rng)
                kids = paras.vary(qa, qb, rng, inst.sampling_weights())
                elites = paras.take(pe)
                paras = ParasitePopulation(elites.sets + kids.sets, paras.pools)

        # final evaluation of the last population into the archive
        prob = hosts.predict_proba(X)
        correct = (prob >= hosts.g["thr"][:, None]).astype(int) == y[None, :]
        self._update_host_archive(hosts, weighted_gmean(correct, y, np.ones(n), np.arange(n)),
                                  hosts.complexity())
        self.n_evaluations_ = evals
        self.hof_ = hof
        self.instance_model_ = inst

        # ---- final model selection from the host Pareto archive
        A = self.host_archive_
        if self.selection == "inner":
            pr = A.predict_proba(Xs)
            cor = (pr >= A.g["thr"][:, None]).astype(int) == ys[None, :]
            score = weighted_gmean(cor, ys, np.ones(len(ys)), np.arange(len(ys)))
        else:
            score = self._ha_F[:, 0]
        if self.ensemble > 1:
            top = np.argsort(-score)[:self.ensemble]
            self.best_ = A.take(top)
        else:
            ok = np.flatnonzero(score >= score.max() - self.select_tol)
            best = ok[np.argmin(A.complexity()[ok])]
            self.best_ = A.take([best])
        if self.polish_iters > 0:
            w = inst.host_weights(self.difficulty_beta) if self.coevolve else np.ones(n)
            self.best_ = HostPopulation.concat([self._polish(self.best_.take([i]), X, y, w, full, rng)
                                                for i in range(len(self.best_))])
            self.n_evaluations_ += self.polish_iters * 16 * n * len(self.best_)
        infos = [self.best_.describe(i) for i in range(len(self.best_))]
        self.best_info_ = infos[0]
        self.best_info_["n_params"] = int(sum(i["n_params"] for i in infos))
        self.threshold_ = float(np.mean(self.best_.g["thr"]))
        return self

    # ------------------------------------------------------------------ predict
    def predict_proba(self, X):
        p = self.best_.predict_proba(np.asarray(X, float)).mean(0)
        return np.c_[1 - p, p]

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= self.threshold_).astype(int)
