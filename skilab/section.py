"""Propriétés de section du ski le long de x (section sandwich multicouche).

Empilement, de la semelle vers le dessus :
  semelle UHMW-PE + carres acier (+ liaison époxy)
  Titanal inférieur (option) | peau composite inférieure
  noyau imprimé (largeur b - 2·chant) + 2 chants ABS
  peau composite supérieure | Titanal supérieur (option)
  feuille de dessus

Calculs par la méthode des sections homogénéisées (axe neutre réel, section
non symétrique) :
  EI  = Σ Eᵢ (wᵢhᵢ³/12 + Aᵢ (zᵢ − z_n)²)
  GA  = (G_c b_c + 2 G_ch w_ch) · d² / h_c       (cisaillement du sandwich)
  GJ  = 4 Ω² / ∮ ds/(G t)  (Bredt, caisson peaux + chants) + G_c b_c h_c³/3
  μ   = Σ ρᵢ Aᵢ  (masse linéique)
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .database import Database
from .design import Design
from .lattice import effective


@dataclass
class Rect:
    tag: str
    E: float
    G: float
    rho: float
    eta: float
    strength: float
    w: np.ndarray
    z0: np.ndarray
    h: np.ndarray

    @property
    def A(self):
        return self.w * self.h

    @property
    def zc(self):
        return self.z0 + self.h / 2


def core_arrays(design: Design, db: Database, x: np.ndarray) -> dict:
    """Propriétés du noyau à chaque abscisse (selon la zone)."""
    idx = design.zone_index(x)
    props = [effective(db, z.topo, z.mat, z.rho) for z in design.zones]
    keys = ("rho", "Ex", "Ez", "G", "sz", "tau", "eta")
    out = {k: np.array([getattr(props[i], k) for i in idx]) for k in keys}
    out["zone"] = idx
    return out


def section(design: Design, db: Database, x: np.ndarray) -> dict:
    g, lay = design.geom, design.layup
    x = np.asarray(x, float)
    n = x.size
    one = np.ones(n)
    b = g.width(x)
    hc = g.core_thickness(x)
    core = core_arrays(design, db, x)

    MPa = 1e6
    M = {k: db.mat(k) for k in ("UHMWPE", "ACIER", "EPOXY", "TITANAL", "PA_TOP",
                                 lay.face_mat, lay.sidewall_mat)}
    f, ti, sw = M[lay.face_mat], M["TITANAL"], M[lay.sidewall_mat]

    rects: list[Rect] = []
    z = np.zeros(n)
    # --- semelle + carres
    we, te, tb = lay.w_edge, lay.t_edge, lay.t_base
    rects.append(Rect("carres", M["ACIER"]["E"] * MPa, M["ACIER"]["G"] * MPa, M["ACIER"]["rho"],
                      M["ACIER"]["eta"], M["ACIER"]["sigma_r"] * MPa, 2 * we * one, z.copy(), te * one))
    rects.append(Rect("semelle", M["UHMWPE"]["E"] * MPa, M["UHMWPE"]["G"] * MPa, M["UHMWPE"]["rho"],
                      M["UHMWPE"]["eta"], M["UHMWPE"]["sigma_r"] * MPa, b - 2 * we, z.copy(), tb * one))
    rects.append(Rect("liaison", M["EPOXY"]["E"] * MPa, M["EPOXY"]["G"] * MPa, M["EPOXY"]["rho"],
                      M["EPOXY"]["eta"], M["EPOXY"]["sigma_r"] * MPa, b - 2 * we, z + tb, (te - tb) * one))
    z = z + te
    # --- peaux inférieures
    if lay.t_titanal > 1e-5:
        rects.append(Rect("titanal_inf", ti["E"] * MPa, ti["G"] * MPa, ti["rho"], ti["eta"],
                          ti["sigma_r"] * MPa, b, z.copy(), lay.t_titanal * one))
        z = z + lay.t_titanal
    rects.append(Rect("peau_inf", f["E"] * MPa, f["G"] * MPa, f["rho"], f["eta"],
                      f["sigma_r"] * MPa, b, z.copy(), lay.t_face * one))
    z = z + lay.t_face
    z_core0 = z.copy()
    # --- noyau + chants
    ws = lay.w_sidewall
    bc = b - 2 * ws
    rects.append(Rect("noyau", 0.0, 0.0, 0.0, 0.0, 0.0, bc, z.copy(), hc))  # propriétés variables
    rects.append(Rect("chants", sw["E"] * MPa, sw["G"] * MPa, sw["rho"], sw["eta"],
                      sw["sigma_r"] * MPa, 2 * ws * one, z.copy(), hc))
    z = z + hc
    # --- peaux supérieures
    rects.append(Rect("peau_sup", f["E"] * MPa, f["G"] * MPa, f["rho"], f["eta"],
                      f["sigma_r"] * MPa, b, z.copy(), lay.t_face * one))
    z = z + lay.t_face
    if lay.t_titanal > 1e-5:
        rects.append(Rect("titanal_sup", ti["E"] * MPa, ti["G"] * MPa, ti["rho"], ti["eta"],
                          ti["sigma_r"] * MPa, b, z.copy(), lay.t_titanal * one))
        z = z + lay.t_titanal
    tp = M["PA_TOP"]
    rects.append(Rect("dessus", tp["E"] * MPa, tp["G"] * MPa, tp["rho"], tp["eta"],
                      tp["sigma_r"] * MPa, b, z.copy(), lay.t_top * one))
    z_total = z + lay.t_top

    # propriétés (éventuellement variables) de chaque rectangle
    def E_of(r):
        return core["Ex"] if r.tag == "noyau" else r.E * one

    def rho_of(r):
        return core["rho"] if r.tag == "noyau" else r.rho * one

    def eta_of(r):
        return core["eta"] if r.tag == "noyau" else r.eta * one

    EA = sum(E_of(r) * r.A for r in rects)
    zna = sum(E_of(r) * r.A * r.zc for r in rects) / EA
    EI_parts = {r.tag: E_of(r) * (r.w * r.h ** 3 / 12 + r.A * (r.zc - zna) ** 2) for r in rects}
    EI = sum(EI_parts.values())
    eta_bend = sum(eta_of(r) * EI_parts[r.tag] for r in rects) / EI

    mu = sum(rho_of(r) * r.A for r in rects)
    zcg = sum(rho_of(r) * r.A * r.zc for r in rects) / mu
    rhoI = sum(rho_of(r) * (r.w * r.h ** 3 / 12 + r.A * (r.zc - zcg) ** 2) for r in rects)
    Ip = sum(rho_of(r) * r.A * (r.w ** 2 / 12 + r.h ** 2 / 12 + (r.zc - zcg) ** 2) for r in rects)

    # --- cisaillement transverse (sandwich)
    below = [r for r in rects if r.tag in ("carres", "semelle", "liaison", "titanal_inf", "peau_inf")]
    above = [r for r in rects if r.tag in ("peau_sup", "titanal_sup", "dessus")]
    zb = sum(E_of(r) * r.A * r.zc for r in below) / sum(E_of(r) * r.A for r in below)
    zt = sum(E_of(r) * r.A * r.zc for r in above) / sum(E_of(r) * r.A for r in above)
    d = zt - zb
    Gsw = sw["G"] * MPa
    Gb = core["G"] * bc + Gsw * 2 * ws
    GA = Gb * d ** 2 / hc
    eta_shear = (core["eta"] * core["G"] * bc + sw["eta"] * Gsw * 2 * ws) / Gb
    share_core_shear = core["G"] * bc / Gb

    # --- torsion (Bredt) + Saint-Venant du noyau
    lam_bot = [r for r in rects if r.tag in ("titanal_inf", "peau_inf")]
    lam_top = [r for r in rects if r.tag in ("peau_sup", "titanal_sup", "dessus")]
    Gt_bot = sum(r.G * r.h for r in lam_bot)
    Gt_top = sum(r.G * r.h for r in lam_top)
    eta_bot = sum(r.eta * r.G * r.h for r in lam_bot) / Gt_bot
    eta_top = sum(r.eta * r.G * r.h for r in lam_top) / Gt_top
    bm = b - ws
    dt = hc + 0.5 * (sum(r.h for r in lam_bot) + sum(r.h for r in lam_top))
    c_bot, c_top, c_sw = bm / Gt_bot, bm / Gt_top, 2 * dt / (Gsw * ws)
    circ = c_bot + c_top + c_sw
    GJ_shell = 4 * (bm * dt) ** 2 / circ
    GJ_core = core["G"] * bc * hc ** 3 / 3 * np.clip(1 - 0.63 * hc / bc, 0.1, 1)
    GJ = GJ_shell + GJ_core
    eta_shell = (c_bot * eta_bot + c_top * eta_top + c_sw * sw["eta"]) / circ
    eta_tors = (eta_shell * GJ_shell + core["eta"] * GJ_core) / GJ

    # --- données pour le calcul des contraintes
    layers = []
    for r in rects:
        if r.tag in ("noyau", "liaison", "semelle", "dessus", "chants"):
            continue
        layers.append(dict(tag=r.tag, E=E_of(r), strength=r.strength,
                           z_lo=r.z0 - zna, z_hi=r.z0 + r.h - zna))
    # peau intérieure adjacente au noyau (pour le plissement)
    f_inner = dict(E=f["E"] * MPa, strength=f["sigma_r"] * MPa,
                   z_bot=z_core0 - zna, z_top=z_core0 + hc - zna)

    return dict(
        x=x, b=b, hc=hc, bc=bc, d=d, zna=zna, z_total=z_total,
        EI=EI, EI_parts=EI_parts, EI_core=EI_parts["noyau"], GA=GA, GJ=GJ,
        GJ_shell=GJ_shell, GJ_core=GJ_core, mu=mu, rhoI=rhoI, Ip=Ip,
        eta_bend=eta_bend, eta_shear=eta_shear, eta_tors=eta_tors,
        share_core_shear=share_core_shear, Gb=Gb,
        core=core, layers=layers, f_inner=f_inner,
        mass_core_lin=core["rho"] * bc * hc,
    )
