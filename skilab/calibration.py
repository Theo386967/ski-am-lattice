"""Calibrage des lois de Gibson-Ashby à partir d'essais (compression sur éprouvettes lattice).

Modèle : ln(P*/Ps) = ln C + n · ln ρ̄   (régression linéaire en échelle log-log)

Deux estimations :
  * moindres carrés + intervalles de confiance à 95 % (loi de Student) ;
  * régression bayésienne (BayesianRidge) : loi a posteriori de (ln C, n) et bande
    de prédiction, utile quand il y a peu d'essais.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import BayesianRidge

from .database import Database

PROPS = {
    "E": ("E_MPa", "C_Ex", "n_Ex", "E"),
    "sigma": ("sigma_MPa", "C_sz", "n_sz", "sigma_z_r"),
}


def fit(df: pd.DataFrame, prop: str, db: Database, topo: str, mat: str) -> dict:
    col, cC, cn, base = PROPS[prop]
    d = df[(df["topologie"] == topo) & (df["materiau"] == mat)].dropna(subset=[col])
    if len(d) < 3:
        raise ValueError("Il faut au moins 3 essais pour cette topologie et ce matériau.")
    Ps = db.mat(mat)[base]
    x = np.log(d["rho_rel"].to_numpy())
    y = np.log(d[col].to_numpy() / Ps)
    # --- moindres carrés
    lr = stats.linregress(x, y)
    n_dof = len(x) - 2
    tq = stats.t.ppf(0.975, n_dof) if n_dof > 0 else np.nan
    ci_n = (lr.slope - tq * lr.stderr, lr.slope + tq * lr.stderr)
    ci_lnC = (lr.intercept - tq * lr.intercept_stderr, lr.intercept + tq * lr.intercept_stderr)
    # --- bayésien
    br = BayesianRidge(compute_score=True, fit_intercept=True)
    br.fit(x.reshape(-1, 1), y)
    n_b, lnC_b = float(br.coef_[0]), float(br.intercept_)
    sd_n = float(np.sqrt(br.sigma_[0, 0]))
    row = db.lat(topo)
    return dict(
        n=len(d), Ps=Ps, data=d, x=x, y=y,
        C=float(np.exp(lr.intercept)), n_exp=float(lr.slope), r2=float(lr.rvalue ** 2),
        ci_n=ci_n, ci_C=(float(np.exp(ci_lnC[0])), float(np.exp(ci_lnC[1]))),
        C_bayes=float(np.exp(lnC_b)), n_bayes=n_b, sd_n_bayes=sd_n, model=br,
        C_db=float(row[cC]), n_db=float(row[cn]), col_C=cC, col_n=cn,
    )


def prediction_band(res: dict, rho: np.ndarray):
    """Moyenne et écart-type prédictif (bayésien) de P* [MPa] pour une grille de ρ̄."""
    m, s = res["model"].predict(np.log(rho).reshape(-1, 1), return_std=True)
    Ps = res["Ps"]
    return Ps * np.exp(m), Ps * np.exp(m - 1.96 * s), Ps * np.exp(m + 1.96 * s)


def synthetic_tests(seed: int = 3) -> pd.DataFrame:
    """Jeu d'essais SYNTHÉTIQUE pour la démonstration (ce ne sont pas des mesures).

    Généré avec des lois « vraies » volontairement différentes de la base
    (pour montrer l'intérêt du calibrage) et un bruit de mesure de 8 %.
    """
    rng = np.random.default_rng(seed)
    truth = {("gyroid_feuille", "PA12_SLS"): (0.42, 1.38, 0.55, 1.45),
             ("octet", "PA12_SLS"): (0.09, 1.25, 0.22, 1.20),
             ("gyroid_feuille", "TPU_MJF"): (0.35, 1.60, 0.40, 1.50)}
    db = Database.load()
    rows = []
    for (topo, mat), (CE, nE, Cs, ns) in truth.items():
        m = db.mat(mat)
        for rho in (0.15, 0.20, 0.25, 0.30, 0.40):
            for rep in range(3):
                rows.append(dict(
                    eprouvette=f"{topo[:3]}-{mat[:4]}-{int(rho*100)}-{rep+1}",
                    topologie=topo, materiau=mat, rho_rel=round(rho * rng.normal(1, 0.02), 3),
                    E_MPa=round(m["E"] * CE * rho ** nE * rng.normal(1, 0.08), 2),
                    sigma_MPa=round(m["sigma_z_r"] * Cs * rho ** ns * rng.normal(1, 0.08), 3),
                    source="SYNTHÉTIQUE (démonstration)"))
    return pd.DataFrame(rows)
