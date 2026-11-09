"""Export STL (ASCII) du noyau : contour de ski (cotes, bouts arrondis) extrude a l'epaisseur hc, cambre et spatules relevees."""
import numpy as np


def outline_width(x, L, w_tip=100.0, w_waist=70.0, w_tail=90.0):
    s = x / L
    return (w_waist + (w_tip - w_waist) * np.clip((0.5 - s) * 2, 0, 1) ** 2
            + (w_tail - w_waist) * np.clip((s - 0.5) * 2, 0, 1) ** 2)


def rounded_half_width(x, L, w_tip=100.0, w_waist=70.0, w_tail=90.0, double=False):
    """Demi-largeur avec bouts arrondis (quart d'ellipse). Double spatule : spatule et talon arrondis ;
    spatule simple : bout avant arrondi, talon presque droit. Purement esthetique."""
    h = outline_width(x, L, w_tip, w_waist, w_tail) / 2
    rt = 0.06 * L
    rb = rt if double else 0.015 * L
    ft = np.where(x < rt, np.sqrt(np.clip(1 - ((rt - x) / rt) ** 2, 0, 1)), 1.0)
    fb = np.where(L - x < rb, np.sqrt(np.clip(1 - ((rb - (L - x)) / rb) ** 2, 0, 1)), 1.0)
    return h * np.maximum(np.minimum(ft, fb), 0.03)


def tip_kick(x, L, height=30.0, double=False):
    """Relevage de la spatule (et du talon si double spatule), en mm. Esthetique : n'affecte pas les calculs."""
    rt = 0.10 * L
    k = np.where(x < rt, height * ((rt - x) / rt) ** 2, 0.0)
    if double:
        k = k + np.where(L - x < rt, height * ((rt - (L - x)) / rt) ** 2, 0.0)
    return k


def build_mesh(L, hc, w_tip, w_waist, w_tail, nx=120, ny=12, camber=0.0, double=False):
    """Maillage ferme (triangles N,3,3). camber = fleche centrale (mm, parabole). Bouts arrondis et spatules relevees."""
    x = np.linspace(0, L, nx)
    half = rounded_half_width(x, L, w_tip, w_waist, w_tail, double)
    v = np.linspace(-1, 1, ny)
    X = np.repeat(x[:, None], ny, 1)
    Y = half[:, None] * v[None, :]
    Zb = np.repeat((camber * (1 - (2 * x / L - 1) ** 2) + tip_kick(x, L, double=double))[:, None], ny, 1)
    top = np.stack([X, Y, Zb + hc], -1); bot = np.stack([X, Y, Zb], -1)
    tris = []

    def add(t, flip):
        tris.extend([tt[::-1] for tt in t] if flip else t)

    for i in range(nx - 1):
        for j in range(ny - 1):
            for P, flip in ((top, False), (bot, True)):
                a, b, c, d = P[i, j], P[i + 1, j], P[i + 1, j + 1], P[i, j + 1]
                add([(a, b, c), (a, c, d)], flip)
    for i in range(nx - 1):
        for j, flip in ((0, False), (ny - 1, True)):
            a, b, c, d = bot[i, j], bot[i + 1, j], top[i + 1, j], top[i, j]
            add([(a, b, c), (a, c, d)], flip)
    for i, flip in ((0, True), (nx - 1, False)):
        for j in range(ny - 1):
            a, b, c, d = bot[i, j], bot[i, j + 1], top[i, j + 1], top[i, j]
            add([(a, b, c), (a, c, d)], flip)
    return np.array(tris, float)


def to_stl_ascii(tris, name="ski_core"):
    lines = [f"solid {name}"]
    for t in tris:
        n = np.cross(t[1] - t[0], t[2] - t[0]); nn = np.linalg.norm(n)
        n = n / nn if nn > 0 else n
        lines.append(f"facet normal {n[0]:.6e} {n[1]:.6e} {n[2]:.6e}\n outer loop")
        lines.extend(f"  vertex {p[0]:.6e} {p[1]:.6e} {p[2]:.6e}" for p in t)
        lines.append(" endloop\nendfacet")
    lines.append(f"endsolid {name}")
    return "\n".join(lines)


def mesh_volume(tris):
    """Volume (mm^3) : doit etre > 0 pour un maillage ferme, normales vers l'exterieur."""
    return float(np.sum(np.einsum("ij,ij->i", tris[:, 0], np.cross(tris[:, 1], tris[:, 2]))) / 6)
