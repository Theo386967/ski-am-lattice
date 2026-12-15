"""NSGA-II (Deb et al., 2002) en NumPy pur, avec gestion des contraintes.

Implémentation autonome (pas de dépendance compilée) :
  * domination contrainte de Deb : une solution admissible domine toute solution
    non admissible ; entre deux non admissibles, la moins violée gagne ;
  * tri non dominé rapide et distance d'encombrement (crowding distance) ;
  * sélection par tournoi binaire, croisement SBX (η = 15) et mutation polynomiale (η = 20).

Contraintes au format g(x) ≤ 0.
"""
from __future__ import annotations

import numpy as np


def _violation(G: np.ndarray) -> np.ndarray:
    return np.clip(G, 0, None).sum(axis=1) if G.size else np.zeros(len(G))


def _fronts(F: np.ndarray, cv: np.ndarray) -> list[np.ndarray]:
    """Fronts successifs selon la domination contrainte."""
    n = len(F)
    feas = np.where(cv <= 0)[0]
    infeas = np.where(cv > 0)[0]
    fronts = []
    if len(feas):
        Ff = F[feas]
        le = np.all(Ff[:, None, :] <= Ff[None, :, :], axis=2)
        lt = np.any(Ff[:, None, :] < Ff[None, :, :], axis=2)
        dom = le & lt                      # dom[i, j] : i domine j
        n_dom = dom.sum(axis=0)            # nombre de solutions qui dominent j
        remaining = np.ones(len(feas), bool)
        while remaining.any():
            cur = remaining & (n_dom == 0)
            idx = np.where(cur)[0]
            fronts.append(feas[idx])
            remaining[idx] = False
            n_dom = n_dom - dom[idx].sum(axis=0)
            n_dom[~remaining] = -1
    if len(infeas):
        order = infeas[np.argsort(cv[infeas], kind="stable")]
        fronts += [np.array([i]) for i in order]
    assert sum(len(f) for f in fronts) == n
    return fronts


def _crowding(F: np.ndarray) -> np.ndarray:
    n, m = F.shape
    if n <= 2:
        return np.full(n, np.inf)
    d = np.zeros(n)
    for k in range(m):
        o = np.argsort(F[:, k])
        span = F[o[-1], k] - F[o[0], k]
        d[o[0]] = d[o[-1]] = np.inf
        if span > 0:
            d[o[1:-1]] += (F[o[2:], k] - F[o[:-2], k]) / span
    return d


def _rank_crowd(F, cv):
    rank = np.empty(len(F), int)
    crowd = np.empty(len(F))
    for r, fr in enumerate(_fronts(F, cv)):
        rank[fr] = r
        crowd[fr] = _crowding(F[fr])
    return rank, crowd


def _tournament(rank, crowd, n, rng):
    a, b = rng.integers(0, len(rank), (2, n))
    better_a = (rank[a] < rank[b]) | ((rank[a] == rank[b]) & (crowd[a] >= crowd[b]))
    return np.where(better_a, a, b)


def _sbx(P1, P2, xl, xu, rng, eta=15.0, pc=0.9):
    """Croisement SBX borné (Deb et Agrawal) : les enfants restent dans les bornes sans écrêtage."""
    n, d = P1.shape
    C1, C2 = P1.copy(), P2.copy()
    do = (rng.random(n) < pc)[:, None] & (rng.random((n, d)) < 0.5) & (np.abs(P1 - P2) > 1e-14)
    y1, y2 = np.minimum(P1, P2), np.maximum(P1, P2)
    dy = np.where(do, y2 - y1, 1.0)
    rand = rng.random((n, d))

    def child(beta_bound):
        alpha = 2.0 - beta_bound ** -(eta + 1)
        betaq = np.where(rand <= 1.0 / alpha, (rand * alpha) ** (1 / (eta + 1)),
                         (1.0 / np.maximum(2.0 - rand * alpha, 1e-14)) ** (1 / (eta + 1)))
        return betaq

    bq1 = child(1.0 + 2.0 * (y1 - xl) / dy)
    bq2 = child(1.0 + 2.0 * (xu - y2) / dy)
    c1 = np.clip(0.5 * ((y1 + y2) - bq1 * dy), xl, xu)
    c2 = np.clip(0.5 * ((y1 + y2) + bq2 * dy), xl, xu)
    swap = rng.random((n, d)) < 0.5
    c1, c2 = np.where(swap, c2, c1), np.where(swap, c1, c2)
    C1[do], C2[do] = c1[do], c2[do]
    return np.vstack([C1, C2])


def _mutation(X, xl, xu, rng, eta=20.0):
    """Mutation polynomiale bornée (Deb et Goyal)."""
    n, d = X.shape
    m = rng.random((n, d)) < 1.0 / d
    span = xu - xl
    d1, d2 = (X - xl) / span, (xu - X) / span
    u = rng.random((n, d))
    p = 1.0 / (eta + 1)
    low = u <= 0.5
    val_l = 2 * u + (1 - 2 * u) * (1 - d1) ** (eta + 1)
    val_h = 2 * (1 - u) + 2 * (u - 0.5) * (1 - d2) ** (eta + 1)
    dq = np.where(low, val_l ** p - 1, 1 - val_h ** p)
    return np.clip(X + m * dq * span, xl, xu)


def _dedup(X, ref):
    """Indices des lignes de X qui ne sont ni en double entre elles ni présentes dans ref."""
    allX = np.vstack([ref, X])
    _, first = np.unique(np.round(allX, 9), axis=0, return_index=True)
    keep = np.sort(first[first >= len(ref)]) - len(ref)
    return keep


def minimize(evaluate, xl, xu, pop: int = 100, gen: int = 100, seed: int = 1, callback=None):
    """evaluate(X) -> (F, G) ; renvoie dict(X, F) des solutions admissibles non dominées (ou None)."""
    rng = np.random.default_rng(seed)
    xl, xu = np.asarray(xl, float), np.asarray(xu, float)
    X = xl + rng.random((pop, len(xl))) * (xu - xl)
    F, G = evaluate(X)
    cv = _violation(G)
    for g in range(gen):
        rank, crowd = _rank_crowd(F, cv)
        i1 = _tournament(rank, crowd, pop // 2 + 1, rng)
        i2 = _tournament(rank, crowd, pop // 2 + 1, rng)
        Xo = _mutation(_sbx(X[i1], X[i2], xl, xu, rng), xl, xu, rng)
        Xo = Xo[_dedup(Xo, X)][:pop]          # pas de doublons : la diversité est préservée
        if len(Xo) == 0:
            continue
        Fo, Go = evaluate(Xo)
        XA, FA, cvA = np.vstack([X, Xo]), np.vstack([F, Fo]), np.concatenate([cv, _violation(Go)])
        GA = np.vstack([G, Go])
        keep = []
        for fr in _fronts(FA, cvA):
            if len(keep) + len(fr) <= pop:
                keep += list(fr)
            else:
                c = _crowding(FA[fr])
                keep += list(fr[np.argsort(-c)[: pop - len(keep)]])
                break
        keep = np.array(keep)
        X, F, G, cv = XA[keep], FA[keep], GA[keep], cvA[keep]
        if callback is not None:
            callback(g + 1)
    feas = cv <= 0
    if not feas.any():
        return None
    Ff, Xf = F[feas], X[feas]
    first = _fronts(Ff, np.zeros(len(Ff)))[0]
    return dict(X=Xf[first], F=Ff[first])
