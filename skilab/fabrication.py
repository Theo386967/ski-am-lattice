"""Fabrication : segmentation du noyau selon la machine, export STL.

Règles de segmentation :
  1. une coupure à chaque changement de matériau (un même tirage peut contenir
     plusieurs topologies / densités, mais pas plusieurs matériaux) ;
  2. chaque tronçon doit tenir dans le volume de la machine (diagonale 3D,
     marge de 20 mm) ; sinon il est recoupé en parts égales ;
  3. aucune jonction (collage à enture) dans la zone de fixation, où le moment
     et l'effort tranchant sont maximaux ; une jonction qui y tombe est déplacée.
"""
from __future__ import annotations

import io
import zipfile

import numpy as np

from .database import Database
from .design import Design

MARGIN = 0.020  # [m]


def max_length(machine: dict, orientation: str = "3d") -> float:
    X, Y, Z = (float(machine[k]) / 1e3 for k in ("X", "Y", "Z"))
    if orientation == "xy":
        return float(np.hypot(X, Y)) - MARGIN
    return float(np.sqrt(X * X + Y * Y + Z * Z)) - MARGIN


def segment_core(design: Design, db: Database, sn: dict, orientation: str = "3d") -> dict:
    g, ld = design.geom, design.load
    # 1) groupes de zones consécutives de même matériau
    groups = []
    for z in design.zones:
        a, b = z.x0 * g.L, z.x1 * g.L
        if groups and groups[-1]["mat"] == z.mat:
            groups[-1]["x1"] = b
        else:
            groups.append(dict(mat=z.mat, x0=a, x1=b))
    # 2) découpe selon la machine de chaque groupe
    cuts = []
    for gr in groups:
        mach = db.machine_for(gr["mat"], design.machine)
        gr["machine"] = mach["nom"] if mach else "usinage (bois)"
        gr["Lmax"] = max_length(mach, orientation) if mach else np.inf
        Lg = gr["x1"] - gr["x0"]
        n = int(np.ceil(Lg / gr["Lmax"] - 1e-9)) if np.isfinite(gr["Lmax"]) else 1
        cuts.append(np.linspace(gr["x0"], gr["x1"], n + 1))
    bounds = np.unique(np.concatenate(cuts))
    Lmax = min(gr["Lmax"] for gr in groups)
    # 3) pas de jonction dans la zone de fixation
    lo, hi = g.x_boot - ld.boot_len / 2 - 0.05, g.x_boot + ld.boot_len / 2 + 0.05
    warnings = []
    moved = []
    for i in range(1, len(bounds) - 1):
        xj = bounds[i]
        if lo < xj < hi:
            cand = lo if (xj - lo) < (hi - xj) else hi
            prev_b, next_b = bounds[i - 1], bounds[i + 1]
            if (cand - prev_b) <= Lmax and (next_b - cand) <= Lmax and prev_b < cand < next_b:
                moved.append((xj, cand))
                bounds[i] = cand
            else:
                warnings.append(f"jonction à {xj*1e3:.0f} mm dans la zone de fixation (non déplaçable)")
    mats_at = design.zone_index(0.5 * (bounds[1:] + bounds[:-1]))
    x, lin = sn["x"], sn["mass_core_lin"]
    segs = []
    for i in range(len(bounds) - 1):
        a, b = bounds[i], bounds[i + 1]
        m = (x >= a) & (x <= b)
        xs = x[m]
        mass = float(np.trapezoid(lin[m], xs)) if m.sum() > 1 else 0.0
        segs.append(dict(
            n=i + 1, debut_mm=a * 1e3, fin_mm=b * 1e3, longueur_mm=(b - a) * 1e3,
            materiau=design.zones[int(mats_at[i])].mat,
            largeur_max_mm=float(sn["bc"][m].max() * 1e3) if m.any() else 0.0,
            epaisseur_max_mm=float(sn["hc"][m].max() * 1e3) if m.any() else 0.0,
            masse_g=mass * 1e3,
            tient=(b - a) <= Lmax + 1e-9,
        ))
    for sgm in segs:
        gr = next(gr for gr in groups if gr["mat"] == sgm["materiau"])
        sgm["machine"] = gr["machine"]
        sgm["tient"] = sgm["longueur_mm"] <= gr["Lmax"] * 1e3 + 1e-6
    return dict(segments=segs, n_jonctions=len(segs) - 1, L_max_mm=Lmax * 1e3,
                machine=", ".join(sorted({gr["machine"] for gr in groups})), deplacees=moved, alertes=warnings,
                n_materiaux=len({s["materiau"] for s in segs}))


# ------------------------------------------------------------------------ STL
def _tri_box_loft(xs, b, h, z0):
    """Volume fermé « lofté » : sections rectangulaires (largeur b, hauteur h, base z0) le long de x."""
    n = len(xs)
    V = []
    for i in range(n):
        y = b[i] / 2
        V += [(xs[i], -y, z0[i]), (xs[i], y, z0[i]), (xs[i], y, z0[i] + h[i]), (xs[i], -y, z0[i] + h[i])]
    V = np.array(V)
    F = []
    for i in range(n - 1):
        a, c = 4 * i, 4 * (i + 1)
        for k in range(4):
            k2 = (k + 1) % 4
            F += [(a + k, c + k, c + k2), (a + k, c + k2, a + k2)]
    F += [(0, 2, 1), (0, 3, 2)]
    e = 4 * (n - 1)
    F += [(e, e + 1, e + 2), (e, e + 2, e + 3)]
    return V, np.array(F)


def _stl_bytes(V, F, name="noyau") -> bytes:
    from stl import mesh as stlmesh
    m = stlmesh.Mesh(np.zeros(F.shape[0], dtype=stlmesh.Mesh.dtype))
    m.vectors[:] = V[F]
    buf = io.BytesIO()
    m.save(name, fh=buf)
    return buf.getvalue()


def core_segments_zip(design: Design, db: Database, sn_full: dict, seg: dict) -> bytes:
    """Archive ZIP : un STL (volume enveloppe, en mm) par tronçon de noyau, plus un README."""
    g = design.geom
    zbuf = io.BytesIO()
    with zipfile.ZipFile(zbuf, "w", zipfile.ZIP_DEFLATED) as zf:
        lines = ["Tronçons du noyau (volume enveloppe ; le lattice se génère dans nTop, Fusion ou Materialise)",
                 f"Machine : {seg['machine']} ; longueur max = {seg['L_max_mm']:.0f} mm", ""]
        for s in seg["segments"]:
            xs = np.linspace(s["debut_mm"], s["fin_mm"], 60) / 1e3
            b = g.width(xs) - 2 * design.layup.w_sidewall
            h = g.core_thickness(xs)
            z0 = g.base_height(xs)
            V, F = _tri_box_loft((xs - xs[0]) * 1e3, b * 1e3, h * 1e3, (z0 - z0.min()) * 1e3)
            name = f"troncon_{s['n']:02d}.stl"
            zf.writestr(name, _stl_bytes(V, F, name))
            zi = design.zones[int(design.zone_index(np.array([(xs[0] + xs[-1]) / 2]))[0])]
            lines.append(f"{name} : {s['debut_mm']:.0f}–{s['fin_mm']:.0f} mm, {s['longueur_mm']:.0f} mm, "
                         f"{db.label('mat', s['materiau'])}, {s['masse_g']:.0f} g")
        lines.append("")
        lines.append("Zones (topologie / densité relative) :")
        for z in design.zones:
            lines.append(f"  {z.name} : {z.x0*g.L*1e3:.0f}–{z.x1*g.L*1e3:.0f} mm, "
                         f"{db.label('lat', z.topo)}, {db.label('mat', z.mat)}, ρ̄ = {z.rho:.2f}")
        zf.writestr("LISEZMOI.txt", "\n".join(lines))
    return zbuf.getvalue()
