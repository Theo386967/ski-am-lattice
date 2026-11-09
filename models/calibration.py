"""Calibrage de E/Es = C * rho^n a partir d'essais (compression / traction ISO 527)."""
import numpy as np
import pandas as pd


def fit_gibson_ashby(rho_rel, E_meas, Es):
    """Regression lineaire sur log(E/Es) = log C + n log rho. Retourne (C, n, R2)."""
    rho = np.asarray(rho_rel, float)
    y = np.log(np.asarray(E_meas, float) / Es)
    A = np.vstack([np.ones_like(rho), np.log(rho)]).T
    (lnC, n), *_ = np.linalg.lstsq(A, y, rcond=None)
    pred = A @ np.array([lnC, n])
    ss_res = float(np.sum((y - pred) ** 2)); ss_tot = float(np.sum((y - y.mean()) ** 2))
    return float(np.exp(lnC)), float(n), (1 - ss_res / ss_tot if ss_tot > 0 else 1.0)


def load_tests(df: pd.DataFrame):
    need = {"topologie", "densite_relative", "E_MPa"}
    if not need.issubset(df.columns):
        raise ValueError(f"Colonnes requises: {sorted(need)}")
    return df.dropna(subset=list(need))


def calibrate_db(lat_db: pd.DataFrame, tests: pd.DataFrame, Es):
    """Met a jour C_ashby et n_ashby des topologies ayant >= 2 essais. Retourne (base, rapport)."""
    out = lat_db.copy(); rep = []
    for topo, g in load_tests(tests).groupby("topologie"):
        if len(g) < 2 or topo not in set(out.topologie):
            continue
        C, n, r2 = fit_gibson_ashby(g.densite_relative, g.E_MPa, Es)
        out.loc[out.topologie == topo, ["C_ashby", "n_ashby"]] = [C, n]
        rep.append(dict(topologie=topo, C=C, n=n, R2=r2, n_essais=len(g)))
    return out, pd.DataFrame(rep)
