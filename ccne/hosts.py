"""Host population: mixed-integer genomes encoding topology, hyperparameters and weights.

Each host is a feed-forward network inside a fixed maximal envelope
(d inputs -> H1 hidden -> [H2 hidden] -> 1 sigmoid output). The genome holds

  integer / binary genes (topology and hyperparameters)
    nl     number of hidden layers, {1, 2}
    u1,u2  active units in layer 1 / layer 2, {1..H1}, {1..H2}
    act    activation function index, {0: tanh, 1: relu, 2: sigmoid}
    fmask  input-feature mask (embedded feature selection), binary (d,)
    M1,M2  connection masks (sparse topology), binary
  real genes
    W1,b1,W2,b2,wo1,wo2,bo  connection weights and biases
    thr    decision threshold in [0.2, 0.8] (cost-sensitive operating point)
    sigma  self-adaptive mutation step size (log-normal self-adaptation)

The whole population is stored as stacked arrays with a leading population axis, so a
forward pass for all hosts on all training rows is a handful of einsum calls.
"""
import numpy as np

ACTS = ("tanh", "relu", "sigmoid")
REAL = ("W1", "b1", "W2", "b2", "wo1", "wo2", "bo")
ALL_KEYS = REAL + ("M1", "M2", "fmask", "nl", "u1", "u2", "act", "thr", "sigma")


def _activate(z, act):
    a = act.reshape((-1,) + (1,) * (z.ndim - 1))
    out = np.where(a == 0, np.tanh(z), 0.0)
    out = np.where(a == 1, np.maximum(z, 0.0), out)
    out = np.where(a == 2, 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30))), out)
    return out


class HostPopulation:
    def __init__(self, genes, d, H1, H2):
        self.g, self.d, self.H1, self.H2 = genes, d, H1, H2

    # ------------------------------------------------------------------ creation
    @classmethod
    def random(cls, P, d, H1, H2, rng, sigma0=0.3):
        g = {
            "W1": rng.normal(0, 1 / np.sqrt(d), (P, d, H1)),
            "b1": rng.normal(0, 0.1, (P, H1)),
            "W2": rng.normal(0, 1 / np.sqrt(H1), (P, H1, H2)),
            "b2": rng.normal(0, 0.1, (P, H2)),
            "wo1": rng.normal(0, 1 / np.sqrt(H1), (P, H1)),
            "wo2": rng.normal(0, 1 / np.sqrt(H2), (P, H2)),
            "bo": rng.normal(0, 0.1, P),
            "M1": rng.random((P, d, H1)) < rng.uniform(0.5, 1.0, (P, 1, 1)),
            "M2": rng.random((P, H1, H2)) < rng.uniform(0.5, 1.0, (P, 1, 1)),
            "fmask": rng.random((P, d)) < 0.9,
            "nl": rng.integers(1, 3, P),
            "u1": rng.integers(1, H1 + 1, P),
            "u2": rng.integers(1, H2 + 1, P),
            "act": rng.integers(0, len(ACTS), P),
            "thr": rng.uniform(0.35, 0.65, P),
            "sigma": np.full(P, sigma0),
        }
        g["fmask"][np.arange(P), rng.integers(0, d, P)] = True   # at least one input
        return cls(g, d, H1, H2)

    def __len__(self):
        return len(self.g["nl"])

    def take(self, idx):
        return HostPopulation({k: v[idx].copy() for k, v in self.g.items()}, self.d, self.H1, self.H2)

    @staticmethod
    def concat(pops):
        p0 = pops[0]
        return HostPopulation({k: np.concatenate([p.g[k] for p in pops]) for k in p0.g},
                              p0.d, p0.H1, p0.H2)

    # ------------------------------------------------------------------ phenotype
    def _unit_masks(self):
        um1 = np.arange(self.H1)[None, :] < self.g["u1"][:, None]
        um2 = (np.arange(self.H2)[None, :] < self.g["u2"][:, None]) & (self.g["nl"][:, None] == 2)
        return um1, um2

    def predict_proba(self, X):
        """Probability of the positive (minority) class, shape (P, n)."""
        g = self.g
        um1, um2 = self._unit_masks()
        W1 = g["W1"] * g["M1"] * g["fmask"][:, :, None] * um1[:, None, :]
        a1 = _activate(np.einsum("nd,pdh->pnh", X, W1, optimize=True) + g["b1"][:, None, :], g["act"])
        a1 = a1 * um1[:, None, :]
        W2 = g["W2"] * g["M2"] * um1[:, :, None] * um2[:, None, :]
        a2 = _activate(np.einsum("pnh,phk->pnk", a1, W2, optimize=True) + g["b2"][:, None, :], g["act"])
        a2 = a2 * um2[:, None, :]
        o1 = np.einsum("pnh,ph->pn", a1, g["wo1"] * um1)
        o2 = np.einsum("pnk,pk->pn", a2, g["wo2"] * um2)
        o = np.where(g["nl"][:, None] == 2, o2, o1) + g["bo"][:, None]
        return 1.0 / (1.0 + np.exp(-np.clip(o, -30, 30)))

    def predict(self, X):
        return (self.predict_proba(X) >= self.g["thr"][:, None]).astype(int)

    def n_params(self):
        """Number of effective (active, unmasked) parameters per host."""
        g = self.g
        um1, um2 = self._unit_masks()
        c1 = (g["M1"] & g["fmask"][:, :, None] & um1[:, None, :]).sum((1, 2)) + um1.sum(1)
        c2 = (g["M2"] & um1[:, :, None] & um2[:, None, :]).sum((1, 2)) + um2.sum(1)
        out = np.where(g["nl"] == 2, um2.sum(1), um1.sum(1)) + 1
        return c1 + np.where(g["nl"] == 2, c2, 0) + out

    def max_params(self):
        return self.d * self.H1 + self.H1 + self.H1 * self.H2 + self.H2 + self.H2 + 1

    def complexity(self):
        """Normalised parsimony term in [0, 1]."""
        return self.n_params() / self.max_params()

    def describe(self, i):
        g = self.g
        layers = [int(g["u1"][i])] + ([int(g["u2"][i])] if g["nl"][i] == 2 else [])
        return {"hidden": layers, "activation": ACTS[g["act"][i]],
                "features_used": int(g["fmask"][i].sum()), "threshold": float(g["thr"][i]),
                "n_params": int(self.n_params()[i])}

    # ------------------------------------------------------------------ variation
    def crossover(self, pa, pb, rng, rate=0.7):
        """Block-uniform crossover: each gene block (layer weights + its mask, each
        hyperparameter) is inherited as a unit from one parent, which keeps weights
        and the topology they were tuned for together."""
        A, B = self.take(pa), self.take(pb)
        n = len(A)
        do = rng.random(n) < rate
        blocks = [("W1", "b1", "M1"), ("W2", "b2", "M2"), ("wo1", "wo2", "bo"),
                  ("fmask",), ("nl", "u1", "u2"), ("act",), ("thr",), ("sigma",)]
        for blk in blocks:
            pick = do & (rng.random(n) < 0.5)
            for k in blk:
                A.g[k][pick] = B.g[k][pick]
        return A

    def mutate(self, rng, p_struct=0.2, sigma_bounds=(1e-3, 2.0)):
        g, P, d = self.g, len(self), self.d
        tau = 1.0 / np.sqrt(2.0 * np.sqrt(sum(g[k][0].size for k in REAL)))
        g["sigma"] = np.clip(g["sigma"] * np.exp(tau * rng.normal(size=P)), *sigma_bounds)
        for k in REAL:
            s = g["sigma"].reshape((-1,) + (1,) * (g[k].ndim - 1))
            g[k] = g[k] + s * rng.normal(size=g[k].shape)
        g["thr"] = np.clip(g["thr"] + 0.03 * rng.normal(size=P), 0.2, 0.8)

        st = rng.random(P) < p_struct                  # structural mutation (per host)
        if st.any():
            for k, n in (("M1", d * self.H1), ("M2", self.H1 * self.H2)):
                flip = (rng.random(g[k].shape) < 2.0 / n) & st[:, None, None]
                g[k] = g[k] ^ flip
            flip = (rng.random((P, d)) < 1.0 / d) & st[:, None]
            g["fmask"] = g["fmask"] ^ flip
            dead = ~g["fmask"].any(1)
            g["fmask"][dead, rng.integers(0, d, dead.sum())] = True
            step = rng.choice([-1, 0, 1], size=(P, 2), p=[0.3, 0.4, 0.3]) * st[:, None]
            g["u1"] = np.clip(g["u1"] + step[:, 0], 1, self.H1)
            g["u2"] = np.clip(g["u2"] + step[:, 1], 1, self.H2)
            sw = st & (rng.random(P) < 0.1)
            g["nl"] = np.where(sw, 3 - g["nl"], g["nl"])
            ch = st & (rng.random(P) < 0.1)
            g["act"] = np.where(ch, rng.integers(0, len(ACTS), P), g["act"])
        return self
