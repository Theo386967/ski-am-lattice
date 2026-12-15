"""Propriétés effectives des lattices (lois de Gibson-Ashby) et règles de fabricabilité.

Pour une topologie de coefficients (C, n) et une densité relative ρ̄ :
    P* / Ps = C · ρ̄ⁿ
appliqué à : E_x (module longitudinal, participe à la flexion du ski),
E_z (module dans l'épaisseur, plissement des peaux), G_xz (cisaillement
transverse, rigidité de Timoshenko), σ_z (écrasement) et τ_xz (rupture
en cisaillement du noyau).

Le facteur de perte η du lattice est pris égal à celui du matériau
(hypothèse linéaire, un seul matériau) : l'architecture change la rigidité,
pas l'amortissement intrinsèque.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .database import Database


@dataclass
class CoreProps:
    rho: float      # masse volumique effective [kg/m³]
    Ex: float       # [Pa]
    Ez: float       # [Pa]
    G: float        # [Pa]
    sz: float       # résistance à l'écrasement [Pa]
    tau: float      # résistance au cisaillement [Pa]
    eta: float      # facteur de perte [-]


def effective(db: Database, topo: str, mat: str, rho_rel: float) -> CoreProps:
    m = db.mat(mat)
    L = db.lat(topo)
    r = float(np.clip(rho_rel, 1e-3, 1.0))
    if topo == "plein":
        r = 1.0

    def law(C, n):
        return float(C) * r ** float(n)

    MPa = 1e6
    return CoreProps(
        rho=r * m["rho"],
        Ex=law(L["C_Ex"], L["n_Ex"]) * m["E"] * MPa,
        Ez=law(L["C_Ez"], L["n_Ez"]) * m["Ez"] * MPa,
        G=law(L["C_G"], L["n_G"]) * m["G"] * MPa,
        sz=law(L["C_sz"], L["n_sz"]) * m["sigma_z_r"] * MPa,
        tau=law(L["C_tau"], L["n_tau"]) * m["tau_r"] * MPa,
        eta=m["eta"],
    )


def wall_thickness(db: Database, topo: str, rho_rel: float, cell_mm: float) -> float:
    """Épaisseur de paroi (feuille) ou diamètre de poutre estimé [mm]."""
    L = db.lat(topo)
    g, k = L["geom"], float(L["k_geom"])
    if g == "solid":
        return float("inf")
    if g == "sheet":            # t = ρ̄ · a / (S/V·a)
        return rho_rel * cell_mm / k
    if g == "strut":            # ρ̄ = π r² · Lc / a²  avec Lc = k·a
        return 2.0 * cell_mm * np.sqrt(rho_rel / (np.pi * k))
    if g == "honeycomb":        # ρ̄ = (2/√3) t/l et a = √3 l  =>  t = ρ̄ a / 2
        return rho_rel * cell_mm / k
    raise ValueError(g)


def pore_size(db: Database, topo: str, rho_rel: float, cell_mm: float) -> float:
    """Taille d'ouverture approximative [mm] (dépoudrage)."""
    L = db.lat(topo)
    t = wall_thickness(db, topo, rho_rel, cell_mm)
    if L["geom"] == "solid":
        return float("inf")
    if L["geom"] == "sheet":
        return cell_mm / 2 - t
    return cell_mm - t


def manufacturability(db: Database, topo: str, mat: str, rho_rel: float,
                      cell_mm: float, hc_min_mm: float, machine: dict) -> dict:
    """Vérifie les règles de fabrication pour une zone.

    Retourne un dict avec les grandeurs et une violation normalisée (0 = OK).
    """
    out = {"paroi_mm": None, "pore_mm": None, "cellules_epaisseur": None,
           "ok": True, "violation": 0.0, "messages": []}
    if machine is None:
        out["ok"] = False
        out["violation"] += 1.0
        out["messages"].append(f"aucune machine de la base n'imprime {db.label('mat', mat)}")
        return out
    out["machine"] = machine["nom"]
    if topo == "plein":
        return out
    L = db.lat(topo)
    t = wall_thickness(db, topo, rho_rel, cell_mm)
    p = pore_size(db, topo, rho_rel, cell_mm)
    n = hc_min_mm / cell_mm
    out.update(paroi_mm=t, pore_mm=p, cellules_epaisseur=n)
    tmin, pmin = float(machine["paroi_min_mm"]), float(machine["pore_min_mm"])
    if t < tmin:
        out["ok"] = False
        out["violation"] += (tmin - t) / tmin
        out["messages"].append(f"paroi {t:.2f} mm < {tmin} mm (minimum machine)")
    if p < pmin:
        out["ok"] = False
        out["violation"] += (pmin - p) / pmin
        out["messages"].append(f"ouverture {p:.2f} mm < {pmin} mm (dépoudrage)")
    if not (float(L["rho_min"]) <= rho_rel <= float(L["rho_max"])):
        out["ok"] = False
        out["violation"] += 0.5
        out["messages"].append(
            f"ρ̄ = {rho_rel:.2f} hors du domaine de validité [{L['rho_min']}, {L['rho_max']}]")
    if n < 1.0:
        out["ok"] = False
        out["violation"] += (1.0 - n)
        out["messages"].append(
            f"moins d'une cellule dans l'épaisseur ({n:.2f}) : homogénéisation non valable")
    return out


def auto_cell(hc_mean_mm: float, lo: float = 3.0, hi: float = 10.0) -> float:
    """Taille de cellule automatique : une cellule dans l'épaisseur moyenne de la zone."""
    return float(np.clip(hc_mean_mm, lo, hi))
