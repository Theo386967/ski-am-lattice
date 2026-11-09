"""Torsion d'un caisson ferme (peaux) : Bredt-Batho, section rectangulaire mince."""
import numpy as np


def shear_modulus(Ef, nu=0.3, factor=1.0):
    """G = Ef/(2(1+nu)) ; factor > 1 pour des plis a +-45 deg."""
    return factor * Ef / (2 * (1 + nu))


def torsion(L, b, hc, tf, Gf, torque=1000.0):
    """J = 4 Am^2 / sum(ds/t). Retourne J (mm^4), GJ (N.mm^2), angle (deg) sous couple torque (N.mm)."""
    h = hc + tf
    bm = b - tf
    Am = bm * h
    J = 4 * Am**2 / (2 * (bm + h) / tf)
    GJ = Gf * J
    return dict(J=J, GJ=GJ, angle_deg=float(np.degrees(torque * L / GJ)))
