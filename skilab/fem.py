"""Éléments finis 1D : poutre de Timoshenko à propriétés variables + torsion.

Élément de Timoshenko à interpolation interdépendante (exact en statique
pour une poutre à section constante par élément) :

    K = EI / (L³ (1+Φ)) · [[12, 6L, −12, 6L],
                           [6L, (4+Φ)L², −6L, (2−Φ)L²],
                           [−12, −6L, 12, −6L],
                           [6L, (2−Φ)L², −6L, (4+Φ)L²]]     avec Φ = 12 EI / (GA L²)

Masse : matrice cohérente d'Euler-Bernoulli + inertie de rotation (ρI).
Torsion : éléments linéaires (GJ, inertie polaire massique Ip).

Analyses :
  * flexion 3 points (appuis aux points de contact, charge au centre chaussure) ;
  * torsion (encastrement au centre chaussure, couple au point de contact avant) ;
  * modes propres libre-libre en flexion et en torsion ;
  * ski posé sur la neige : fondation de Winkler unilatérale (contact seul),
    avec la cambre comme jeu initial -> pression de contact, moments, efforts.
  * amortissement modal par la méthode de l'énergie de déformation modale (MSE).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.linalg import eigh, solve


@dataclass
class Mesh:
    x: np.ndarray        # nœuds [m]
    xm: np.ndarray       # milieux d'éléments [m]
    Le: np.ndarray       # longueurs d'éléments [m]

    @classmethod
    def uniform(cls, L: float, n_el: int) -> "Mesh":
        x = np.linspace(0.0, L, n_el + 1)
        return cls(x, 0.5 * (x[1:] + x[:-1]), np.diff(x))

    @property
    def n_nodes(self):
        return self.x.size


def _k_timo(EI, GA, L):
    phi = 12 * EI / (GA * L ** 2)
    c = EI / (L ** 3 * (1 + phi))
    return c * np.array([
        [12, 6 * L, -12, 6 * L],
        [6 * L, (4 + phi) * L ** 2, -6 * L, (2 - phi) * L ** 2],
        [-12, -6 * L, 12, -6 * L],
        [6 * L, (2 - phi) * L ** 2, -6 * L, (4 + phi) * L ** 2]]), phi, c


def _m_beam(mu, rhoI, L):
    mt = mu * L / 420 * np.array([
        [156, 22 * L, 54, -13 * L],
        [22 * L, 4 * L ** 2, 13 * L, -3 * L ** 2],
        [54, 13 * L, 156, -22 * L],
        [-13 * L, -3 * L ** 2, -22 * L, 4 * L ** 2]])
    mr = rhoI / (30 * L) * np.array([
        [36, 3 * L, -36, 3 * L],
        [3 * L, 4 * L ** 2, -3 * L, -L ** 2],
        [-36, -3 * L, 36, -3 * L],
        [3 * L, -L ** 2, -3 * L, 4 * L ** 2]])
    return mt + mr


def internal_forces(fnet: np.ndarray, Le: np.ndarray):
    """Effort tranchant (par élément) et moment (aux nœuds) par équilibre, extrémités libres.

    fnet : efforts nodaux nets (positifs vers le bas). M > 0 : flexion « en berceau »
    (dessus comprimé, semelle tendue).
    """
    V = np.cumsum(fnet)[:-1]
    M = np.concatenate([[0.0], np.cumsum(-V * Le)])
    return V, M


def bridge_forces(x: np.ndarray, Le: np.ndarray, x_a: float, x_b: float, x_load: float, F: float):
    """Cas « pont » : ski sur deux appuis (points de contact), force F au centre chaussure."""
    ia, ib, il = (int(np.argmin(np.abs(x - v))) for v in (x_a, x_b, x_load))
    Rb = F * (x[il] - x[ia]) / (x[ib] - x[ia])
    fnet = np.zeros(x.size)
    fnet[il] += F
    fnet[ia] -= F - Rb
    fnet[ib] -= Rb
    return internal_forces(fnet, Le)


class BeamModel:
    """Assemble les matrices de flexion et de torsion à partir des propriétés d'éléments."""

    def __init__(self, mesh: Mesh, EI, GA, GJ, mu, rhoI, Ip):
        self.mesh = mesh
        self.EI, self.GA, self.GJ = map(np.asarray, (EI, GA, GJ))
        self.mu, self.rhoI, self.Ip = map(np.asarray, (mu, rhoI, Ip))
        n = mesh.n_nodes
        self.ndof = 2 * n
        K = np.zeros((2 * n, 2 * n))
        M = np.zeros((2 * n, 2 * n))
        self._kc = []     # (c, phi) par élément pour la récupération de V
        for e, L in enumerate(mesh.Le):
            ke, phi, c = _k_timo(self.EI[e], self.GA[e], L)
            me = _m_beam(self.mu[e], self.rhoI[e], L)
            s = slice(2 * e, 2 * e + 4)
            K[s, s] += ke
            M[s, s] += me
            self._kc.append((c, L))
        self.K, self.M = K, M
        Kt = np.zeros((n, n))
        Mt = np.zeros((n, n))
        for e, L in enumerate(mesh.Le):
            Kt[e:e + 2, e:e + 2] += self.GJ[e] / L * np.array([[1, -1], [-1, 1]])
            Mt[e:e + 2, e:e + 2] += self.Ip[e] * L / 6 * np.array([[2, 1], [1, 2]])
        self.Kt, self.Mt = Kt, Mt

    # -------------------------------------------------------------- utilitaires
    def node(self, x0: float) -> int:
        return int(np.argmin(np.abs(self.mesh.x - x0)))

    def element_energies(self, u: np.ndarray):
        """Énergies de flexion et de cisaillement de chaque élément pour un champ u."""
        Ub = np.empty(self.mesh.Le.size)
        Us = np.empty_like(Ub)
        for e, L in enumerate(self.mesh.Le):
            ue = u[2 * e:2 * e + 4]
            ke, _, c = _k_timo(self.EI[e], self.GA[e], L)
            Ue = 0.5 * ue @ ke @ ue
            V = c * (12 * ue[0] + 6 * L * ue[1] - 12 * ue[2] + 6 * L * ue[3])
            Us[e] = 0.5 * V ** 2 * L / self.GA[e]
            Ub[e] = max(Ue - Us[e], 0.0)
        return Ub, Us

    # ----------------------------------------------------------------- analyses
    def three_point(self, x_a: float, x_b: float, x_load: float, F: float):
        """Flexion 3 points : appuis simples en x_a, x_b ; force F (vers le bas) en x_load."""
        K = self.K.copy()
        f = np.zeros(self.ndof)
        f[2 * self.node(x_load)] = F
        fixed = [2 * self.node(x_a), 2 * self.node(x_b)]
        free = np.setdiff1d(np.arange(self.ndof), fixed)
        u = np.zeros(self.ndof)
        u[free] = solve(K[np.ix_(free, free)], f[free], assume_a="sym")
        v = u[0::2]
        return dict(v=v, delta=v[self.node(x_load)], k=F / v[self.node(x_load)])

    def torsion(self, x_clamp: float, x_load: float, T: float):
        n = self.mesh.n_nodes
        ic, il = self.node(x_clamp), self.node(x_load)
        free = np.setdiff1d(np.arange(n), [ic])
        f = np.zeros(n)
        f[il] = T
        th = np.zeros(n)
        th[free] = solve(self.Kt[np.ix_(free, free)], f[free], assume_a="sym")
        return dict(theta=th, angle=th[il], k=T / th[il])

    def modes_bending(self, n_modes: int = 3, eta_b=None, eta_s=None):
        w2, V = eigh(self.K, self.M)
        keep = np.where(w2 > 1e-3 * w2.max() * 1e-9)[0]
        # les deux premiers modes sont des modes rigides (≈ 0 Hz)
        flex = [i for i in keep if np.sqrt(abs(w2[i])) / (2 * np.pi) > 0.5][:n_modes]
        freqs = np.sqrt(w2[flex]) / (2 * np.pi)
        shapes = V[:, flex]
        etas = []
        if eta_b is not None:
            for j in range(len(flex)):
                Ub, Us = self.element_energies(shapes[:, j])
                etas.append(float((eta_b * Ub + eta_s * Us).sum() / (Ub + Us).sum()))
        return dict(f=freqs, shapes=shapes, eta=np.array(etas))

    def modes_torsion(self, n_modes: int = 1, eta_t=None):
        w2, V = eigh(self.Kt, self.Mt)
        idx = [i for i in range(len(w2)) if np.sqrt(abs(w2[i])) / (2 * np.pi) > 0.5][:n_modes]
        f = np.sqrt(w2[idx]) / (2 * np.pi)
        etas = []
        if eta_t is not None:
            for i in idx:
                th = V[:, i]
                Ue = np.array([0.5 * self.GJ[e] / L * (th[e + 1] - th[e]) ** 2
                               for e, L in enumerate(self.mesh.Le)])
                etas.append(float((eta_t * Ue).sum() / Ue.sum()))
        return dict(f=f, shapes=V[:, idx], eta=np.array(etas))

    def on_snow(self, z0: np.ndarray, b: np.ndarray, k_snow: float,
                P: float, x_c: float, l_boot: float, max_iter: int = 60):
        """Ski sur neige : fondation de Winkler unilatérale.

        z0 : hauteur de la semelle au-dessus du sol plan à chaque nœud (cambre, relevés).
        Charge P répartie uniformément sur l'appui chaussure [x_c ± l_boot/2].
        Inconnue v (positive vers le bas) ; pénétration δ = v − z0 ; réaction q = k b δ si δ > 0.
        """
        x = self.mesh.x
        n = x.size
        trib = np.zeros(n)
        trib[:-1] += self.mesh.Le / 2
        trib[1:] += self.mesh.Le / 2
        ks = k_snow * b * trib                           # raideur de ressort nodale [N/m]
        f = np.zeros(self.ndof)
        in_boot = np.abs(x - x_c) <= l_boot / 2
        w = trib * in_boot
        f[0::2] = P * w / w.sum()
        active = np.ones(n, bool)
        for _ in range(max_iter):
            K = self.K.copy()
            rhs = f.copy()
            kd = ks * active + 1e-9 * ks.max()
            K[0::2, 0::2] += np.diag(kd)
            rhs[0::2] += kd * z0
            u = solve(K, rhs, assume_a="sym")
            v = u[0::2]
            new = (v - z0) > 0
            if np.array_equal(new, active):
                break
            active = new
        pen = np.clip(v - z0, 0, None)
        R = ks * pen                                     # réactions nodales [N]
        q = R / trib                                     # réaction linéique [N/m]
        fnet = f[0::2] - R                               # efforts nodaux nets (vers le bas +)
        V, M = internal_forces(fnet, self.mesh.Le)
        Rtot = R.sum()
        xbar = (R * x).sum() / Rtot
        stab = (R * (x - xbar) ** 2).sum()               # 2e moment de pression [N·m²]
        contact = x[pen > 0]
        return dict(v=v, pen=pen, q=q, R=R, V=V, M=M, xbar=xbar, stab=stab,
                    contact_len=(contact.max() - contact.min()) if contact.size else 0.0,
                    q_max=q.max(), P=P, closure=M[-1])
