"""Poutre sandwich a noyau lattice gradue (flexion 3 points) - unites: mm, N, MPa ; masse en g (g/cm3 * mm3 * 1e-3)."""
import numpy as np


def lattice_modulus(Es, C, n, rho_rel):
    """Gibson-Ashby : E = Es * C * rho_rel**n (MPa)."""
    return Es * C * np.power(rho_rel, n)


def zone_index(x, L, nz):
    edges = np.linspace(0, L, nz + 1)
    return np.clip(np.searchsorted(edges, x, side="right") - 1, 0, nz - 1)


def bending(zones, L, b, hc, tf, Ef, rf, Es, rs, F, nx=300):
    """zones: liste de (C, n, rho_rel). EI = 2 Ef b (tf^3/12 + tf ((hc+tf)/2)^2) + Ec b hc^3/12.
    Fleche par double integration de M/EI, appuis simples, charge centree F."""
    nz = len(zones)
    x = np.linspace(0, L, nx)
    idx = zone_index(x, L, nz)
    Ec = np.array([lattice_modulus(Es, C, n, r) for C, n, r in zones])[idx]
    rho = np.array([r for _, _, r in zones])[idx]
    EI = 2 * Ef * b * (tf**3 / 12 + tf * ((hc + tf) / 2) ** 2) + Ec * b * hc**3 / 12
    M = np.where(x < L / 2, F / 2 * x, F / 2 * (L - x))
    dx = x[1] - x[0]
    theta = np.cumsum(M / EI) * dx
    w = np.cumsum(theta) * dx
    w = w - np.linspace(0, w[-1], nx)
    mass_core = rho.mean() * rs * hc * b * L * 1e-3
    mass_skins = 2 * rf * tf * b * L * 1e-3
    sigma_skin = float((M * (hc / 2 + tf) / EI * Ef).max())
    return dict(x=x, w=-w, EI=EI, rho=rho, Ec=Ec, M=M,
                w_max=float(np.abs(w).max()), sigma_skin=sigma_skin,
                mass=mass_core + mass_skins, mass_core=mass_core,
                EI_mean=float(EI.mean()))
