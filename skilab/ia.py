"""IA : modèles de substitution, validation croisée, sensibilité (Sobol), optimisation NSGA-II.

Démarche :
  1. plan d'expériences (hypercube latin) évalué par le modèle physique (doe.py) ;
  2. apprentissage de plusieurs modèles de substitution sur des descripteurs physiques ;
  3. validation croisée à 5 plis (R², erreur relative) : on ne garde que ce qui généralise ;
  4. analyse de sensibilité globale (indices de Sobol) sur le substitut, rapide ;
  5. optimisation multi-objectif NSGA-II, sur le substitut ou sur le modèle physique ;
  6. vérification obligatoire des solutions du front par le modèle physique.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

from .database import Database
from .design import Design
from .doe import TARGETS, Space

MODELS = {
    "Polynôme d'ordre 2 + Ridge": lambda: make_pipeline(
        StandardScaler(), PolynomialFeatures(2), Ridge(alpha=1.0)),
    "Forêt aléatoire": lambda: RandomForestRegressor(
        n_estimators=200, min_samples_leaf=2, n_jobs=-1, random_state=0),
    "Réseau de neurones (MLP)": lambda: make_pipeline(
        StandardScaler(), MLPRegressor(hidden_layer_sizes=(64, 64), alpha=1e-3,
                                       max_iter=3000, early_stopping=True, random_state=0)),
    "Processus gaussien": lambda: make_pipeline(
        StandardScaler(), GaussianProcessRegressor(
            kernel=ConstantKernel(1.0) * Matern(length_scale=3.0, nu=2.5) + WhiteKernel(1e-3),
            normalize_y=True, random_state=0)),
}
GP_MAX = 600  # le processus gaussien est en O(n³) : sous-échantillonnage


class Surrogate:
    """Un modèle multi-sorties ; les sorties sont standardisées avant apprentissage."""

    def __init__(self, name: str, targets: list[str]):
        self.name, self.targets = name, targets
        self.model = MODELS[name]()
        self.mu = self.sd = None

    def fit(self, X, Y):
        self.mu, self.sd = Y.mean(0), Y.std(0) + 1e-12
        if self.name == "Processus gaussien" and len(X) > GP_MAX:
            idx = np.random.default_rng(0).choice(len(X), GP_MAX, replace=False)
            X, Y = X[idx], Y[idx]
        self.model.fit(X, (Y - self.mu) / self.sd)
        return self

    def predict(self, X):
        y = self.model.predict(np.atleast_2d(X))
        y = np.atleast_2d(y)
        if y.shape[0] == 1 and len(self.targets) > 1 and y.shape[1] != len(self.targets):
            y = y.T
        return y * self.sd + self.mu


@dataclass
class CVResult:
    name: str
    r2: dict
    mape: dict
    t_fit: float
    t_pred_1000: float
    y_true: np.ndarray = field(repr=False)
    y_pred: np.ndarray = field(repr=False)


def cross_validate(name: str, X: np.ndarray, Y: np.ndarray, targets: list[str],
                   k: int = 5, seed: int = 0) -> CVResult:
    yp = np.zeros_like(Y)
    kf = KFold(k, shuffle=True, random_state=seed)
    t0 = time.time()
    for tr, te in kf.split(X):
        s = Surrogate(name, targets).fit(X[tr], Y[tr])
        yp[te] = s.predict(X[te])
    t_fit = (time.time() - t0) / k
    s = Surrogate(name, targets).fit(X, Y)
    Xp = X[np.random.default_rng(1).integers(0, len(X), 1000)]
    t0 = time.time()
    s.predict(Xp)
    t_pred = time.time() - t0
    r2, mape = {}, {}
    for j, t in enumerate(targets):
        ss_res = ((Y[:, j] - yp[:, j]) ** 2).sum()
        ss_tot = ((Y[:, j] - Y[:, j].mean()) ** 2).sum()
        r2[t] = float(1 - ss_res / ss_tot)
        denom = np.maximum(np.abs(Y[:, j]), 1e-9)
        mape[t] = float(np.median(np.abs(Y[:, j] - yp[:, j]) / denom))
    return CVResult(name, r2, mape, t_fit, t_pred, Y, yp)


def dataset_xy(df: pd.DataFrame, space: Space, db: Database, targets=TARGETS):
    U = df[space.names].to_numpy()
    X = space.features(U, db)
    Y = df[targets].to_numpy()
    return U, X, Y


# ------------------------------------------------------------------ Sobol
def sobol(surrogate: Surrogate, space: Space, db: Database, target: str, N: int = 256, seed: int = 0):
    from SALib.analyze import sobol as sobol_an
    from SALib.sample import sobol as sobol_sp
    lo, hi = space.bounds
    problem = {"num_vars": space.n_var, "names": space.names,
               "bounds": [[a, b] for a, b in zip(lo, hi)]}
    U = sobol_sp.sample(problem, N, calc_second_order=False, seed=seed)
    X = space.features(U, db)
    j = surrogate.targets.index(target)
    y = surrogate.predict(X)[:, j]
    Si = sobol_an.analyze(problem, y, calc_second_order=False, seed=seed)
    return pd.DataFrame({"variable": space.names, "S1": Si["S1"], "ST": Si["ST"],
                         "ST_conf": Si["ST_conf"]}).sort_values("ST", ascending=False)


# ----------------------------------------------------------- optimisation
OBJECTIVES = {
    # clé : (libellé, sens) ; sens = +1 minimiser, −1 maximiser
    "masse_g": ("Masse [g]", +1),
    "ecart_EI": ("Écart au profil EI de référence", +1),
    "eta1": ("Amortissement η₁", -1),
    "f1": ("1re fréquence [Hz]", -1),
    "log_sf_min": ("Sécurité (log₁₀ SF)", -1),
    "ratio_GJ_min": ("Torsion GJ min / réf.", -1),
}


@dataclass
class OptSettings:
    objectives: tuple = ("masse_g", "ecart_EI")
    tol_EI: float = 0.10          # écart RMS maxi au profil EI de référence
    ratio_GJ_min: float = 0.85    # GJ ≥ 85 % de la référence partout
    pop: int = 100
    gen: int = 120
    seed: int = 1
    n_starts: int = 3             # relances avec des graines différentes (problème mixte)
    margin: float = 0.05          # marge sur les contraintes quand on optimise sur le substitut
    use_surrogate: bool = True


def _constraints_from(vals: dict, design: Design, st: OptSettings, fab_v: float, rho_fix: float):
    """Contraintes g ≤ 0."""
    return np.array([
        np.log10(design.sf_req) - vals["log_sf_min"],
        vals["ecart_EI"] - st.tol_EI,
        st.ratio_GJ_min - vals["ratio_GJ_min"],
        fab_v,
        design.rho_fix_min - rho_fix,
    ])


CONSTRAINT_LABELS = ["Sécurité SF ≥ SF visé", "Écart EI ≤ tolérance", "GJ ≥ seuil",
                     "Fabricabilité", "Densité sous fixation ≥ seuil"]


def fab_rules(u: np.ndarray, space: Space, base: Design, db: Database):
    """Règles explicites (pas d'IA) : fabricabilité et densité sous la fixation."""
    from .evaluate import _fabrication
    d = space.decode(u, base)
    fab = _fabrication(d, db)
    iz = int(d.zone_index(np.array([d.geom.x_boot]))[0])
    z = d.zones[iz]
    return fab["violation"], (1.0 if z.topo == "plein" else z.rho)


def optimize(space: Space, base: Design, db: Database, st: OptSettings,
             surrogate: Surrogate | None = None, progress=None):
    from .evaluate import evaluate
    from .nsga2 import minimize

    lo, hi = space.bounds
    n_obj = len(st.objectives)
    log = []

    def eval_one(u):
        fab_v, rho_fix = fab_rules(u, space, base, db)
        if st.use_surrogate:
            y = surrogate.predict(space.features(u, db))[0]
            vals = dict(zip(surrogate.targets, y))
        else:
            r = evaluate(space.decode(u, base), db, light=True)
            vals = {t: r[t] for t in TARGETS if t in r}
            vals["log_sf_min"] = float(np.log10(max(r["sf_min"], 1e-6)))
        F = [OBJECTIVES[o][1] * vals[o] for o in st.objectives]
        G = _constraints_from(vals, base, st, fab_v, rho_fix)
        return F, G

    def eval_batch(X):
        if st.use_surrogate:
            fv = np.array([fab_rules(u, space, base, db) for u in X])
            Y = surrogate.predict(space.features(X, db))
            vals = {t: Y[:, j] for j, t in enumerate(surrogate.targets)}
            F = np.column_stack([OBJECTIVES[o][1] * vals[o] for o in st.objectives])
            m = st.margin
            G = np.column_stack([
                np.log10(base.sf_req * (1 + m)) - vals["log_sf_min"],
                vals["ecart_EI"] - st.tol_EI * (1 - m),
                st.ratio_GJ_min * (1 + m) - vals["ratio_GJ_min"],
                fv[:, 0], base.rho_fix_min - fv[:, 1]])
        else:
            FG = [eval_one(u) for u in X]
            F = np.array([f for f, _ in FG])
            G = np.array([g for _, g in FG])
        log.append(len(log) + 1)
        if progress is not None:
            progress(min(len(log) / ((st.gen + 1) * st.n_starts), 1.0))
        return F, G

    t0 = time.time()
    Xs, Fs = [], []
    for k in range(st.n_starts):
        res = minimize(eval_batch, lo, hi, pop=st.pop, gen=st.gen, seed=st.seed + k)
        if res is not None:
            Xs.append(np.atleast_2d(res["X"]))
            Fs.append(np.atleast_2d(res["F"]))
    dt = time.time() - t0
    X = np.vstack(Xs) if Xs else np.empty((0, space.n_var))
    F = np.vstack(Fs) if Fs else np.empty((0, n_obj))
    # suppression des doublons (mêmes solutions décodées)
    if len(X):
        _, idx = np.unique(np.round(X, 4), axis=0, return_index=True)
        X, F = X[np.sort(idx)], F[np.sort(idx)]
    return dict(X=X, F=F, time=dt, n_eval=st.pop * st.gen * st.n_starts, feasible=len(X) > 0)


def nondominated(df: pd.DataFrame, objectives) -> pd.DataFrame:
    """Solutions admissibles non dominées (au sens du modèle physique)."""
    d = df[df["admissible"]].copy()
    if d.empty:
        return d
    F = np.column_stack([OBJECTIVES[o][1] * d[o].to_numpy() for o in objectives])
    keep = np.ones(len(d), bool)
    for i in range(len(d)):
        dom = np.all(F <= F[i], axis=1) & np.any(F < F[i], axis=1)
        keep[i] = not dom.any()
    return d[keep].sort_values(objectives[0])


def wood_space(db: Database | None = None) -> Space:
    """Même vecteur de conception, mais noyau bois plein (essence au choix par zone)."""
    woods = db.woods() if db is not None else ["PEUPLIER", "PAULOWNIA", "FRENE"]
    return Space(["plein"], woods)


def verify(X: np.ndarray, space: Space, base: Design, db: Database,
           surrogate: Surrogate | None, st: OptSettings) -> pd.DataFrame:
    """Réévalue chaque solution du front avec le modèle physique (et compare au substitut)."""
    from .evaluate import evaluate
    rows = []
    for k, u in enumerate(X):
        d = space.decode(u, base)
        r = evaluate(d, db, light=True)
        row = {"solution": k + 1}
        vals = {t: r[t] for t in TARGETS if t in r}
        vals["log_sf_min"] = float(np.log10(max(r["sf_min"], 1e-6)))
        fab_v, rho_fix = fab_rules(u, space, base, db)
        G = _constraints_from(vals, base, st, fab_v, rho_fix)
        row.update({f"{t}": vals[t] for t in ("masse_g", "ecart_EI", "ratio_EI_pied",
                                               "ratio_GJ_min", "f1", "eta1")})
        row["sf_min"] = r["sf_min"]
        row["log_sf_min"] = vals["log_sf_min"]
        row["mode_critique"] = r["mode_critique"]
        row["admissible"] = bool(np.all(G <= 1e-9))
        if surrogate is not None:
            yp = surrogate.predict(space.features(u, db))[0]
            for t in ("masse_g", "ecart_EI", "eta1"):
                if t in surrogate.targets:
                    row[f"{t}_predit"] = float(yp[surrogate.targets.index(t)])
            if "log_sf_min" in surrogate.targets:
                row["sf_min_predit"] = float(10 ** yp[surrogate.targets.index("log_sf_min")])
        for i, z in enumerate(d.zones):
            row[f"zone{i+1}"] = f"{db.label('lat', z.topo)} · {db.label('mat', z.mat)} · ρ̄={z.rho:.2f}"
        row["t_peau_mm"] = d.layup.t_face * 1e3
        row["t_titanal_mm"] = d.layup.t_titanal * 1e3
        row["chant_mm"] = d.layup.w_sidewall * 1e3
        row["hc_pied_mm"] = d.geom.hc_center * 1e3
        rows.append(row)
    return pd.DataFrame(rows)
