"""Search strategies on the unit hypercube: Latin hypercube, Bayesian optimisation, differential
evolution; plus surrogate-based Sobol sensitivity indices.  NumPy/SciPy only."""
from __future__ import annotations

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize
from scipy.stats import norm, qmc


def lhs(n, d, rng):
    return qmc.LatinHypercube(d, rng=rng).random(n)


class GP:
    """Gaussian process with an ARD Matern-5/2 kernel; hyper-parameters by maximum likelihood."""

    def __init__(self, X, y, rng, max_n=160):
        X, y = np.atleast_2d(np.asarray(X, float)), np.asarray(y, float)
        if len(y) > max_n:       # keep the best third and a random remainder
            best = np.argsort(-y, kind="stable")[: max_n // 3]
            rest = np.setdiff1d(np.arange(len(y)), best)
            keep = np.concatenate([best, rng.choice(rest, max_n - len(best), replace=False)])
            X, y = X[keep], y[keep]
        self.X, self.mu, self.sd = X, y.mean(), max(y.std(), 1e-9)
        self.y = (y - self.mu) / self.sd
        d = X.shape[1]
        starts = [np.concatenate([np.full(d, np.log(0.5)), [np.log(1e-3)]]),
                  np.concatenate([rng.uniform(np.log(0.1), np.log(2.0), d), [np.log(1e-2)]])]
        bnd = [(np.log(0.05), np.log(10.0))] * d + [(np.log(1e-6), np.log(0.5))]
        best = min((minimize(self._nll, s, bounds=bnd, method="L-BFGS-B", options={"maxiter": 40}) for s in starts),
                   key=lambda r: r.fun)
        self._fit(best.x)

    @staticmethod
    def _k(A, B, ell):
        r = np.sqrt(np.maximum(((A[:, None] - B[None]) ** 2 / ell ** 2).sum(-1), 1e-20)) * np.sqrt(5)
        return (1 + r + r * r / 3) * np.exp(-r)

    def _fit(self, h):
        self.ell, self.noise = np.exp(h[:-1]), np.exp(h[-1])
        K = self._k(self.X, self.X, self.ell) + (self.noise + 1e-8) * np.eye(len(self.y))
        self.c = cho_factor(K, lower=True)
        self.a = cho_solve(self.c, self.y)

    def _nll(self, h):
        try:
            self._fit(h)
        except np.linalg.LinAlgError:
            return 1e10
        return float(0.5 * self.y @ self.a + np.log(np.diag(self.c[0])).sum())

    def predict(self, Z):
        ks = self._k(np.atleast_2d(Z), self.X, self.ell)
        v = cho_solve(self.c, ks.T)
        s2 = np.maximum(1.0 - (ks * v.T).sum(1), 1e-12)
        return self.mu + self.sd * (ks @ self.a), self.sd * np.sqrt(s2)

    def loo_r2(self):
        inv = cho_solve(self.c, np.eye(len(self.y)))
        e = self.a / np.diag(inv)
        return float(1 - (e ** 2).sum() / max((self.y ** 2).sum(), 1e-12))


def bayes(X, y, n, rng, ncand=1500):
    """Batch expected improvement with the kriging-believer heuristic."""
    X, y = np.asarray(X, float), np.asarray(y, float)
    gp = GP(X, y, rng)
    top = X[np.argsort(-y, kind="stable")[:10]]
    C = np.vstack([rng.random((ncand, X.shape[1])),
                   np.clip(top[rng.integers(0, len(top), ncand // 2)] + rng.normal(0, 0.08, (ncand // 2, X.shape[1])), 0, 1)])
    out, best = [], y.max()
    for _ in range(n):
        mu, sd = gp.predict(C)
        u = (mu - best) / sd
        ei = sd * (u * norm.cdf(u) + norm.pdf(u))
        i = int(np.argmax(ei))
        out.append(C[i])
        gp.X = np.vstack([gp.X, C[i]])
        gp.y = np.append(gp.y, (mu[i] - gp.mu) / gp.sd)
        gp._fit(np.log(np.append(gp.ell, gp.noise)))
        best = max(best, mu[i])
    return np.array(out)


def evolve(X, y, n, rng, F=0.6, CR=0.8):
    """Differential evolution (rand-to-best/1/bin) using the fittest past experiments as parents."""
    X, y = np.asarray(X, float), np.asarray(y, float)
    P = X[np.argsort(-y, kind="stable")[: max(8, min(24, len(y)))]]
    out = []
    for _ in range(n):
        a, b, c = P[rng.integers(0, len(P), 3)]
        v = a + F * (P[0] - a) + F * (b - c)
        cross = rng.random(X.shape[1]) < CR
        cross[rng.integers(X.shape[1])] = True
        t = np.where(cross, v, a)
        out.append(np.where((t < 0) | (t > 1), rng.random(X.shape[1]), t))
    return np.array(out)


def sobol_indices(X, y, names, rng, n=1024) -> dict:
    """First-order and total Sobol indices of a GP surrogate (Saltelli 2010 estimators)."""
    X, y = np.asarray(X, float), np.asarray(y, float)
    if len(y) < 25 or y.std() < 1e-6:
        return {"r2": None, "S1": {}, "ST": {}}
    gp = GP(X, y, rng, max_n=240)
    d = X.shape[1]
    s = qmc.Sobol(2 * d, rng=rng).random(n)
    A, B = s[:, :d], s[:, d:]
    fa, fb = gp.predict(A)[0], gp.predict(B)[0]
    var = np.var(np.concatenate([fa, fb]))
    S1, ST = {}, {}
    for i, nm in enumerate(names):
        AB = A.copy()
        AB[:, i] = B[:, i]
        f = gp.predict(AB)[0]
        S1[nm] = float(np.clip(np.mean(fb * (f - fa)) / max(var, 1e-15), 0, 1))
        ST[nm] = float(np.clip(0.5 * np.mean((fa - f) ** 2) / max(var, 1e-15), 0, 1.5))
    return {"r2": gp.loo_r2(), "S1": S1, "ST": ST}
