"""Génération d'éprouvettes lattice réelles (STL) pour les essais de calibrage.

Les TPMS sont des surfaces implicites ; les lattices à poutres sont décrits par une
fonction distance aux barres. On résout le niveau d'iso-surface qui donne la densité
relative visée (dichotomie sur une grille de voxels), puis on maille par
« marching cubes ». Le cube est fermé (bords bouchés) : le STL est imprimable.
"""
from __future__ import annotations

import io

import numpy as np
from skimage.measure import marching_cubes

TWO_PI = 2 * np.pi


def _tpms(kind: str, X, Y, Z):
    x, y, z = TWO_PI * X, TWO_PI * Y, TWO_PI * Z
    if kind == "gyroid":
        return np.sin(x) * np.cos(y) + np.sin(y) * np.cos(z) + np.sin(z) * np.cos(x)
    if kind == "diamant":
        return (np.sin(x) * np.sin(y) * np.sin(z) + np.sin(x) * np.cos(y) * np.cos(z)
                + np.cos(x) * np.sin(y) * np.cos(z) + np.cos(x) * np.cos(y) * np.sin(z))
    if kind == "schwarzP":
        return np.cos(x) + np.cos(y) + np.cos(z)
    raise ValueError(kind)


def _seg_dist(P, a, b):
    ab = b - a
    t = np.clip(((P - a) @ ab) / (ab @ ab), 0, 1)
    return np.linalg.norm(P - (a + t[:, None] * ab), axis=1)


def _struts(kind: str):
    c = np.array([0.5, 0.5, 0.5])
    corners = np.array([[i, j, k] for i in (0, 1) for j in (0, 1) for k in (0, 1)], float)
    if kind == "bcc":
        return [(c, p) for p in corners]
    if kind == "octet":
        fc = np.array([[0.5, 0.5, 0], [0.5, 0.5, 1], [0.5, 0, 0.5], [0.5, 1, 0.5], [0, 0.5, 0.5], [1, 0.5, 0.5]])
        segs = []
        for f in fc:                         # diagonales des faces : centre de face -> coins
            ax = int(np.where((f == 0) | (f == 1))[0][0])
            for p in corners:
                if p[ax] == f[ax]:
                    segs.append((f, p))
        for i in range(6):                   # octaèdre intérieur
            for j in range(i + 1, 6):
                if np.isclose(np.linalg.norm(fc[i] - fc[j]), np.sqrt(0.5)):
                    segs.append((fc[i], fc[j]))
        return segs
    raise ValueError(kind)


def field(topo: str, n_cells: int, res: int):
    """Champ scalaire sur la grille ; solide là où champ ≤ niveau. Renvoie (F, mode)."""
    g = np.linspace(0, n_cells, n_cells * res + 1)
    X, Y, Z = np.meshgrid(g, g, g, indexing="ij")
    if topo in ("gyroid_feuille", "diamant_feuille", "schwarzP_feuille"):
        return np.abs(_tpms(topo.split("_")[0], X, Y, Z)), "sheet"
    if topo == "gyroid_squelette":
        return _tpms("gyroid", X, Y, Z), "solid"
    if topo in ("bcc", "octet"):
        u = np.stack([X % 1, Y % 1, Z % 1], -1).reshape(-1, 3)
        d = np.min([_seg_dist(u, a, b) for a, b in _struts(topo)], axis=0)
        return d.reshape(X.shape), "strut"
    if topo == "nid_abeille":
        # nid d'abeille hexagonal extrudé suivant z (cellule de 1 entre plats)
        r3 = np.sqrt(3)
        def near(cx, cy):
            i = np.round(X - cx)
            j = np.round((Y - cy) / r3)
            return X - (i + cx), Y - (j * r3 + cy)
        dx1, dy1 = near(0.0, 0.0)
        dx2, dy2 = near(0.5, r3 / 2)
        use2 = dx2 ** 2 + dy2 ** 2 < dx1 ** 2 + dy1 ** 2
        dx, dy = np.where(use2, dx2, dx1), np.where(use2, dy2, dy1)
        hexn = np.maximum(np.abs(dx), 0.5 * np.abs(dx) + r3 / 2 * np.abs(dy))
        return 1 - hexn / 0.5, "strut"
    raise ValueError(topo)


def level_for_density(F: np.ndarray, rho: float) -> float:
    """Niveau t tel que la fraction de voxels solides (F ≤ t) vaille ρ̄."""
    return float(np.quantile(F, rho))


def coupon_mesh(topo: str, rho: float, cell_mm: float, n_cells: int = 4, res: int = 18,
                plates: bool = False):
    F, _ = field(topo, n_cells, res)
    t = level_for_density(F, rho)
    S = t - F                                     # > 0 dans la matière
    S = np.pad(S, 1, constant_values=-1.0)        # bouche les bords
    if plates:
        S[:, :, 1:3] = 1.0
        S[:, :, -3:-1] = 1.0
    h = cell_mm / res
    V, Fc, _, _ = marching_cubes(S, level=0.0, spacing=(h, h, h))
    V -= h
    rho_real = float((S[1:-1, 1:-1, 1:-1] > 0).mean())
    return V, Fc, rho_real, t


def stl_bytes(V, F) -> bytes:
    from stl import mesh as stlmesh
    m = stlmesh.Mesh(np.zeros(F.shape[0], dtype=stlmesh.Mesh.dtype))
    m.vectors[:] = V[F]
    buf = io.BytesIO()
    m.save("eprouvette", fh=buf)
    return buf.getvalue()
