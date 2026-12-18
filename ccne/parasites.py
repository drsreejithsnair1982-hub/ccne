"""Parasite population, instance-difficulty model and Hall of Fame archive.

A parasite is a class-stratified subset of training instances (k_min minority + k_maj
majority indices). Hosts are scored on parasites; parasites are rewarded for subsets
that still *separate* the current hosts (discriminative difficulty) and that cover the
class boundary, which drives the arms race towards hard, borderline and minority cases.

Safeguards against the known failure modes of competitive coevolution:
  * disengagement  - parasite reward uses 4p(1-p) (p = host failure rate), which is zero
                     for instances every host gets right AND for instances every host
                     gets wrong, so parasites cannot win by becoming unbeatable.
  * label noise    - an instance that is persistently failed by >= noise_fail of hosts
                     AND whose k nearest neighbours mostly carry the other label is
                     treated as a suspected mislabel and down-weighted (trust tau_i).
  * cyclic forgetting - the Hall of Fame keeps a Pareto archive of parasites from the
                     whole run; hosts are always also evaluated against a sample of it.
"""
import numpy as np
from sklearn.neighbors import NearestNeighbors


# ---------------------------------------------------------------------- instance model
class InstanceModel:
    def __init__(self, X, y, k=5, ema=0.2, noise_fail=0.9, noise_knn=0.8, noise_weight=0.2,
                 use_noise_filter=True):
        self.y = y
        k = min(k, len(y) - 1)
        nn = NearestNeighbors(n_neighbors=k + 1).fit(X)
        nbr = nn.kneighbors(X, return_distance=False)[:, 1:]
        self.r = (y[nbr] != y[:, None]).mean(1)          # fraction of enemy neighbours
        self.border = 4.0 * self.r * (1.0 - self.r)       # 1 on the boundary, 0 if safe/isolated
        self.diff = np.full(len(y), 0.5)                  # EMA of host failure rate
        self.p = np.full(len(y), 0.5)                     # current host failure rate
        self.ema, self.nf, self.nk, self.nw = ema, noise_fail, noise_knn, noise_weight
        self.use_noise_filter = use_noise_filter
        self.trust = np.ones(len(y))

    def update(self, correct):
        """correct: (P, n) boolean matrix of host correctness on every training row."""
        self.p = 1.0 - correct.mean(0)
        self.diff = (1 - self.ema) * self.diff + self.ema * self.p
        if self.use_noise_filter:
            suspect = (self.diff >= self.nf) & (self.r >= self.nk)
            self.trust = np.where(suspect, self.nw, 1.0)

    @property
    def discrim(self):
        return 4.0 * self.p * (1.0 - self.p)

    def host_weights(self, beta=1.0):
        """Difficulty-weighted importance of each instance in host fitness."""
        return self.trust * (1.0 + beta * self.diff)

    def sampling_weights(self):
        return self.trust * (0.2 + self.diff + self.border)

    @property
    def n_suspect(self):
        return int((self.trust < 1).sum())


# ---------------------------------------------------------------------- parasites
class ParasitePopulation:
    def __init__(self, sets, pools):
        self.sets = sets          # list of (idx_min, idx_maj) int arrays
        self.pools = pools        # (minority indices, majority indices)

    @classmethod
    def random(cls, Q, y, k_min, k_maj, rng, weights=None):
        pools = (np.flatnonzero(y == 1), np.flatnonzero(y == 0))
        sets = [cls._sample(pools, k_min, k_maj, rng, weights) for _ in range(Q)]
        return cls(sets, pools)

    @staticmethod
    def _draw(pool, k, rng, w=None, exclude=None):
        cand = pool if exclude is None else np.setdiff1d(pool, exclude)
        k = min(k, len(cand))
        p = None
        if w is not None:
            p = w[cand] / w[cand].sum()
        return rng.choice(cand, k, replace=False, p=p)

    @classmethod
    def _sample(cls, pools, k_min, k_maj, rng, w=None):
        return (cls._draw(pools[0], k_min, rng, w), cls._draw(pools[1], k_maj, rng, w))

    def __len__(self):
        return len(self.sets)

    def take(self, idx):
        return ParasitePopulation([(a.copy(), b.copy()) for a, b in (self.sets[i] for i in idx)],
                                  self.pools)

    def vary(self, parents_a, parents_b, rng, w, rate=0.15, cx_rate=0.5):
        """Union crossover + difficulty-guided replacement mutation."""
        out = []
        for ia, ib in zip(parents_a, parents_b):
            child = []
            for c in (0, 1):
                a, b = self.sets[ia][c], self.sets[ib][c]
                k = len(a)
                s = rng.choice(np.union1d(a, b), k, replace=False) if rng.random() < cx_rate else a.copy()
                m = rng.random(k) < rate
                if not m.any():
                    m[rng.integers(k)] = True
                keep = s[~m]
                new = self._draw(self.pools[c], m.sum(), rng, w, exclude=keep)
                child.append(np.concatenate([keep, new]))
            out.append(tuple(child))
        return ParasitePopulation(out, self.pools)


def subset_objectives(sets, inst):
    """o1: discriminative difficulty, o2: hardness + boundary coverage (trust-weighted)."""
    o1, o2 = np.empty(len(sets)), np.empty(len(sets))
    for j, (a, b) in enumerate(sets):
        idx = np.concatenate([a, b])
        t = inst.trust[idx]
        o1[j] = np.mean(t * inst.discrim[idx])
        o2[j] = np.mean(t * 0.5 * (inst.diff[idx] + inst.border[idx]))
    return o1, o2


def jaccard(s1, s2):
    a, b = np.concatenate(s1), np.concatenate(s2)
    inter = np.intersect1d(a, b).size
    return 1.0 - inter / (a.size + b.size - inter)


# ---------------------------------------------------------------------- Pareto helpers
def nondominated(F):
    """Boolean mask of non-dominated rows of F (all objectives maximised)."""
    n = len(F)
    keep = np.ones(n, bool)
    for i in range(n):
        if not keep[i]:
            continue
        dom = np.all(F >= F[i], 1) & np.any(F > F[i], 1)
        if dom.any():
            keep[i] = False
    return keep


def crowding(F):
    n, m = F.shape
    cd = np.zeros(n)
    if n <= 2:
        return np.full(n, np.inf)
    for j in range(m):
        o = np.argsort(F[:, j])
        rng_ = F[o[-1], j] - F[o[0], j]
        cd[o[0]] = cd[o[-1]] = np.inf
        if rng_ > 0:
            cd[o[1:-1]] += (F[o[2:], j] - F[o[:-2], j]) / rng_
    return cd


class HallOfFame:
    """External Pareto archive of parasites collected along the whole trajectory.

    Objectives (maximised), frozen at insertion so historical benchmarks persist:
    discriminative difficulty, boundary coverage, novelty (Jaccard distance to the
    archive) and generation of discovery (keeps the archive moving forward in time).
    When full, the most crowded entry is removed.
    """
    def __init__(self, capacity=30):
        self.capacity = capacity
        self.sets, self.F = [], np.empty((0, 4))

    def __len__(self):
        return len(self.sets)

    def novelty(self, s):
        if not self.sets:
            return 1.0
        return min(jaccard(s, t) for t in self.sets)

    def update(self, sets, o1, o2, gen):
        if self.capacity <= 0:
            return
        cand_F = np.array([[o1[i], o2[i], self.novelty(sets[i]), gen] for i in range(len(sets))])
        allsets = self.sets + list(sets)
        F = np.vstack([self.F, cand_F])
        keep = nondominated(F[:, :3]) | (np.arange(len(F)) < len(self.sets))
        allsets = [s for s, k in zip(allsets, keep) if k]
        F = F[keep]
        while len(allsets) > self.capacity:
            cd = crowding(F)
            drop = int(np.argmin(cd))
            allsets.pop(drop)
            F = np.delete(F, drop, 0)
        self.sets, self.F = allsets, F

    def sample(self, m, rng):
        if not self.sets:
            return []
        idx = rng.choice(len(self.sets), min(m, len(self.sets)), replace=False)
        return [self.sets[i] for i in idx]
