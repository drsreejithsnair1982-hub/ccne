"""Re-implementation of CENNT (Castellani, Neurocomputing 667 (2026) 132361), binary case.

Co-evolutionary ANN training: a population of fixed-architecture MLPs (predators) is pitted
against a GA-evolved population of training subsets (prey). Followed from Sections 3.1-3.2 and
Tables A.1-A.3 of the paper:

  predators  pSize = 52 MLPs, one hidden layer of 30 tanh units, sigmoid output,
             weights initialised in [-0.05, 0.05]; fitness-ranking selection (pSize-1 copies,
             with replacement), no crossover, each copy mutated with prob rho_w = 0.2 by adding
             U[-delta_w, delta_w], delta_w = 0.1 to ALL weights; elitism of 1.
  Lamarckian BP: each predator is trained with prob rho_bp = 0.8 for T_bp = 1 cycle of plain
             on-line BP (batch 1, lr 0.005, no momentum) on its paired subset.
  prey       vSize = 26 bit strings of length M (training-set size); fitness-ranking selection,
             random pairing, two-point crossover (rate 1), mutation prob rho_v = 0.3 with
             per-bit flip prob delta_d = 0.01; elitism of 1.
  interaction  each subset is paired with 2 random predators (pSize = 2 vSize);
             f(predator) = accuracy on its subset; f(subset) = mean error of its 2 predators.
             Learned-pattern removal: a pattern used this generation and classified correctly
             every time it was used is removed from each subset holding it with prob p_r = 0.2.
  termination  after T generations the offspring population is scored by accuracy on the full
             training set and the most accurate MLP is returned.

Deviations (stated in the paper text of the experiments): the output layer has one sigmoid
unit (binary problems) and T is set to the same generation budget as CC-NE rather than the
paper's 20k-100k cycles. The initial subset bits are drawn with probability 0.5 (the paper does
not state the initial density).
"""
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin


def _rank_select(fit, n, rng):
    """Linear fitness-ranking selection with replacement."""
    order = np.argsort(fit)                       # worst ... best
    ranks = np.empty(len(fit)); ranks[order] = np.arange(1, len(fit) + 1)
    return rng.choice(len(fit), n, replace=True, p=ranks / ranks.sum())


class CENNTClassifier(BaseEstimator, ClassifierMixin):
    def __init__(self, generations=300, p_size=52, v_size=26, hidden=30, w_init=0.05,
                 rho_w=0.2, delta_w=0.1, rho_bp=0.8, lr=0.005, rho_v=0.3, delta_d=0.01,
                 p_r=0.2, random_state=None):
        self.generations = generations
        self.p_size = p_size
        self.v_size = v_size
        self.hidden = hidden
        self.w_init = w_init
        self.rho_w = rho_w
        self.delta_w = delta_w
        self.rho_bp = rho_bp
        self.lr = lr
        self.rho_v = rho_v
        self.delta_d = delta_d
        self.p_r = p_r
        self.random_state = random_state

    # vectorised MLP population: W1 (P,d,H) b1 (P,H) w2 (P,H) b2 (P,)
    @staticmethod
    def _forward(W, X):
        h = np.tanh(np.einsum("nd,pdh->pnh", X, W["W1"]) + W["b1"][:, None, :])
        o = np.einsum("pnh,ph->pn", h, W["w2"]) + W["b2"][:, None]
        return 1 / (1 + np.exp(-np.clip(o, -30, 30)))

    def _online_bp(self, W, X, y, subsets, train):
        """One on-line BP epoch (squared error, batch 1) per selected network on its subset,
        all networks advanced in lock-step; padding steps are masked out."""
        P = len(train)
        orders = [rng_perm for rng_perm in subsets]
        L = max((len(o) for o in orders), default=0)
        for t in range(L):
            idx = np.array([o[t] if t < len(o) else -1 for o in orders])
            act = train & (idx >= 0)
            if not act.any():
                continue
            p = np.flatnonzero(act)
            x, tgt = X[idx[p]], y[idx[p]]                       # (k,d), (k,)
            W1, b1, w2, b2 = W["W1"][p], W["b1"][p], W["w2"][p], W["b2"][p]
            h = np.tanh(np.einsum("kd,kdh->kh", x, W1) + b1)
            o = 1 / (1 + np.exp(-np.clip((h * w2).sum(1) + b2, -30, 30)))
            do = (o - tgt) * o * (1 - o)                        # dE/dnet_out
            dh = do[:, None] * w2 * (1 - h ** 2)
            W["w2"][p] -= self.lr * do[:, None] * h
            W["b2"][p] -= self.lr * do
            W["W1"][p] -= self.lr * x[:, :, None] * dh[:, None, :]
            W["b1"][p] -= self.lr * dh

    def fit(self, X, y):
        X = np.asarray(X, float); y = np.asarray(y).astype(int)
        self.classes_ = np.array([0, 1])
        rng = np.random.default_rng(self.random_state)
        n, d = X.shape
        P, V, H = self.p_size, self.v_size, self.hidden
        u = lambda *s: rng.uniform(-self.w_init, self.w_init, s)
        W = {"W1": u(P, d, H), "b1": u(P, H), "w2": u(P, H), "b2": u(P)}
        S = rng.random((V, n)) < 0.5
        S[~S.any(1), 0] = True
        self.evaluations_ = 0

        for gen in range(self.generations):
            # ---- interaction: pair each subset with 2 predators
            perm = rng.permutation(P)
            pair = np.empty(P, int); pair[perm] = np.arange(P) // 2 % V
            subsets = [rng.permutation(np.flatnonzero(S[pair[i]])) for i in range(P)]
            train = rng.random(P) < self.rho_bp
            self._online_bp(W, X, y, subsets, train)
            self.evaluations_ += sum(len(s) for s, t in zip(subsets, train) if t)
            pred = (self._forward(W, X) >= 0.5).astype(int)
            correct = pred == y[None, :]
            pfit = np.array([correct[i, S[pair[i]]].mean() for i in range(P)])
            self.evaluations_ += int(S[pair].sum())
            vfit = np.array([1 - pfit[pair == j].mean() for j in range(V)])

            # ---- learned-pattern removal
            used = np.zeros(n, bool); always = np.ones(n, bool)
            for i in range(P):
                m = S[pair[i]]
                used |= m
                always &= ~m | correct[i]
            learned = used & always
            drop = S & learned[None, :] & (rng.random((V, n)) < self.p_r)
            S = S & ~drop

            # ---- predator reproduction
            best = int(np.argmax(pfit))
            sel = _rank_select(pfit, P - 1, rng)
            newW = {k: np.concatenate([v[[best]], v[sel]]) for k, v in W.items()}
            mut = np.r_[False, rng.random(P - 1) < self.rho_w]
            for k, v in newW.items():
                shape = (mut.sum(),) + v.shape[1:]
                v[mut] += rng.uniform(-self.delta_w, self.delta_w, shape)
            W = newW

            # ---- prey reproduction
            vb = int(np.argmax(vfit))
            pool = _rank_select(vfit, V, rng)
            rng.shuffle(pool)
            kids = []
            for a, b in zip(pool[0::2], pool[1::2]):
                c1, c2 = sorted(rng.choice(n + 1, 2, replace=False))
                k1, k2 = S[a].copy(), S[b].copy()
                k1[c1:c2], k2[c1:c2] = S[b][c1:c2], S[a][c1:c2]
                kids += [k1, k2]
            kids = np.array(kids[:V - 1])
            m = rng.random(len(kids)) < self.rho_v
            kids[m] ^= rng.random((m.sum(), n)) < self.delta_d
            S = np.vstack([S[[vb]], kids])
            S[~S.any(1), rng.integers(n)] = True

        # ---- termination: most accurate network on the full training set
        acc = ((self._forward(W, X) >= 0.5).astype(int) == y[None, :]).mean(1)
        b = int(np.argmax(acc))
        self.W_ = {k: v[[b]] for k, v in W.items()}
        self.n_params_ = d * H + H + H + 1
        return self

    def predict_proba(self, X):
        p = self._forward(self.W_, np.asarray(X, float))[0]
        return np.c_[1 - p, p]

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)
