"""Paramètres d'action (PA) pour l'IA : vecteur de conception, plan d'expériences, descripteurs.

Le vecteur de conception u (19 variables) :
  pour chaque zone i (5 zones) : topologie (entier), matériau (entier), densité relative ρ̄ ;
  puis 4 variables globales : facteur d'épaisseur du noyau, épaisseur de peau,
  épaisseur de Titanal, largeur de chant.

Les variables entières sont codées en réel dans [0, n) puis tronquées : cela permet
d'utiliser le même vecteur pour l'hypercube latin, NSGA-II et l'analyse de Sobol.

Descripteurs physiques (« features ») pour l'apprentissage : au lieu d'un codage
one-hot des topologies et matériaux, chaque zone est décrite par ses propriétés
effectives (densité, log Eₓ, log E_z, log G, log τ, η). Le modèle de substitution
peut ainsi généraliser à une topologie ou un matériau ajouté à la base.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import qmc

from .database import Database
from .design import Design
from .lattice import effective

N_ZONES = 5
GLOBAL_VARS = [
    # nom, borne basse, borne haute, unité
    ("hc_facteur", 0.85, 1.40, "-"),
    ("t_peau_mm", 0.5, 1.5, "mm"),
    ("t_titanal_mm", 0.0, 0.6, "mm"),
    ("chant_mm", 1.5, 5.0, "mm"),
]
RHO_BOUNDS = (0.10, 0.60)
WOODS = {"PEUPLIER", "FRENE", "PAULOWNIA"}

TARGETS = ["masse_g", "ecart_EI", "ratio_EI_pied", "ratio_GJ_min", "f1", "eta1",
           "log_sf_min", "stabilite", "k_flexion"]
TARGET_LABELS = {
    "masse_g": "Masse du ski [g]",
    "ecart_EI": "Écart au profil EI(x) de référence [-]",
    "ratio_EI_pied": "EI sous le pied / référence [-]",
    "ratio_GJ_min": "GJ minimal / référence [-]",
    "f1": "1re fréquence de flexion [Hz]",
    "eta1": "Amortissement modal η₁ [-]",
    "log_sf_min": "log₁₀ du coefficient de sécurité minimal [-]",
    "stabilite": "Indice de stabilité (2e moment de pression) [N·m²]",
    "k_flexion": "Raideur 3 points [N/mm]",
}


@dataclass
class Space:
    topos: list
    mats: list
    woods: tuple = tuple(sorted(WOODS))

    @classmethod
    def from_db(cls, db: Database, with_wood: bool = True) -> "Space":
        """Espace hybride : chaque zone peut être un lattice imprimé ou un bois plein."""
        mats = db.core_materials() + (db.woods() if with_wood else [])
        return cls(db.lattice_ids(include_solid=True), mats, tuple(db.woods()))

    @property
    def names(self) -> list[str]:
        n = []
        for i in range(N_ZONES):
            n += [f"z{i+1}_topo", f"z{i+1}_mat", f"z{i+1}_rho"]
        return n + [g[0] for g in GLOBAL_VARS]

    @property
    def bounds(self) -> tuple[np.ndarray, np.ndarray]:
        lo, hi = [], []
        for _ in range(N_ZONES):
            lo += [0, 0, RHO_BOUNDS[0]]
            hi += [len(self.topos) - 1e-6, len(self.mats) - 1e-6, RHO_BOUNDS[1]]
        for _, a, b, _ in GLOBAL_VARS:
            lo.append(a)
            hi.append(b)
        return np.array(lo, float), np.array(hi, float)

    @property
    def n_var(self) -> int:
        return 3 * N_ZONES + len(GLOBAL_VARS)

    # ------------------------------------------------------------ codage
    def decode(self, u: np.ndarray, base: Design) -> Design:
        d = base.copy()
        for i, z in enumerate(d.zones[:N_ZONES]):
            z.topo = self.topos[int(np.clip(u[3 * i], 0, len(self.topos) - 1))]
            z.mat = self.mats[int(np.clip(u[3 * i + 1], 0, len(self.mats) - 1))]
            if z.mat in self.woods:            # un bois est toujours plein
                z.topo = "plein"
            z.rho = 1.0 if z.topo == "plein" else float(u[3 * i + 2])
            z.cell = 0.0
        k = 3 * N_ZONES
        d.geom.hc_center = base.ref_hc_center * u[k]      # facteur appliqué à l'épaisseur nominale
        d.layup.t_face = u[k + 1] / 1e3
        t_ti = u[k + 2] / 1e3
        d.layup.t_titanal = t_ti if t_ti >= 1e-4 else 0.0
        d.layup.w_sidewall = u[k + 3] / 1e3
        return d

    def encode(self, d: Design, base: Design) -> np.ndarray:
        u = []
        for z in d.zones[:N_ZONES]:
            u += [self.topos.index(z.topo) + 0.5 if z.topo in self.topos else 0.5,
                  self.mats.index(z.mat) + 0.5 if z.mat in self.mats else 0.5,
                  float(np.clip(z.rho, *RHO_BOUNDS))]
        u += [d.geom.hc_center / base.ref_hc_center, d.layup.t_face * 1e3,
              d.layup.t_titanal * 1e3, d.layup.w_sidewall * 1e3]
        return np.array(u)

    # -------------------------------------------------------- descripteurs
    def features(self, U: np.ndarray, db: Database) -> np.ndarray:
        U = np.atleast_2d(U)
        cache = {}
        rows = []
        for u in U:
            f = []
            for i in range(N_ZONES):
                topo = self.topos[int(np.clip(u[3 * i], 0, len(self.topos) - 1))]
                mat = self.mats[int(np.clip(u[3 * i + 1], 0, len(self.mats) - 1))]
                if mat in self.woods:
                    topo = "plein"
                rho = 1.0 if topo == "plein" else float(u[3 * i + 2])
                key = (topo, mat, round(rho, 4))
                if key not in cache:
                    p = effective(db, topo, mat, rho)
                    cache[key] = [p.rho, np.log10(p.Ex), np.log10(p.Ez), np.log10(p.G),
                                  np.log10(p.tau), p.eta]
                f += cache[key]
            f += list(u[3 * N_ZONES:])
            rows.append(f)
        return np.array(rows)

    def feature_names(self) -> list[str]:
        n = []
        for i in range(N_ZONES):
            n += [f"z{i+1}_masse_vol", f"z{i+1}_logEx", f"z{i+1}_logEz", f"z{i+1}_logG",
                  f"z{i+1}_logTau", f"z{i+1}_eta"]
        return n + [g[0] for g in GLOBAL_VARS]


def lhs(space: Space, n: int, seed: int = 0) -> np.ndarray:
    lo, hi = space.bounds
    s = qmc.LatinHypercube(d=space.n_var, seed=seed).random(n)
    return qmc.scale(s, lo, hi)


def run_doe(space: Space, U: np.ndarray, base: Design, db: Database, progress=None) -> pd.DataFrame:
    """Évalue le modèle physique sur chaque point du plan d'expériences."""
    from .evaluate import evaluate
    rows = []
    for k, u in enumerate(U):
        d = space.decode(u, base)
        r = evaluate(d, db, light=True)
        row = {n: v for n, v in zip(space.names, u)}
        row.update({t: r[t] for t in TARGETS if t in r})
        row["log_sf_min"] = float(np.log10(max(r["sf_min"], 1e-6)))
        row["sf_min"] = r["sf_min"]
        row["fab_violation"] = r["fab_violation"]
        row["rho_fixation"] = r["rho_fixation"]
        row["n_procedes"] = r["n_procedes"]
        rows.append(row)
        if progress is not None and (k % 10 == 0 or k == len(U) - 1):
            progress((k + 1) / len(U))
    return pd.DataFrame(rows)
