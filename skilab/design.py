"""Définition d'une conception de ski : géométrie, empilement, zones du noyau.

Toutes les longueurs sont en mètres dans le code (saisies en mm dans l'appli).
L'abscisse x part de la pointe de la spatule (x = 0) vers le talon (x = L).
"""
from __future__ import annotations

import copy
from dataclasses import asdict, dataclass, field

import numpy as np


@dataclass
class Geometry:
    L: float = 1.75             # longueur développée [m]
    w_tip: float = 0.128        # largeur spatule [m]
    w_waist: float = 0.085      # largeur au patin [m]
    w_tail: float = 0.112       # largeur talon [m]
    tip_len: float = 0.22       # pointe -> point de contact avant [m]
    tail_len: float = 0.10      # point de contact arrière -> talon [m]
    setback: float = 0.08       # recul du centre de chaussure / milieu du ski [m]
    hc_center: float = 0.0115   # épaisseur de noyau sous le pied [m]
    hc_tip: float = 0.0025      # épaisseur mini de noyau en pointe [m]
    hc_tail: float = 0.0030     # épaisseur mini de noyau au talon [m]
    plateau: float = 0.40       # longueur du plateau d'épaisseur constante [m]
    camber: float = 0.004       # cambre (hauteur au centre) [m]
    tip_rise: float = 0.045     # relevé de spatule [m]
    tail_rise: float = 0.015    # relevé de talon [m]

    # --------------------------------------------------------- grandeurs dérivées
    @property
    def x_ct(self) -> float:
        return self.tip_len

    @property
    def x_cl(self) -> float:
        return self.L - self.tail_len

    @property
    def contact_len(self) -> float:
        return self.x_cl - self.x_ct

    @property
    def x_boot(self) -> float:
        return self.L / 2 + self.setback

    @property
    def x_waist(self) -> float:
        # patin légèrement en arrière du milieu de la longueur de contact
        return self.x_ct + 0.55 * self.contact_len

    @property
    def sidecut_radius(self) -> float:
        s = ((self.w_tip + self.w_tail) / 2 - self.w_waist) / 2
        return self.contact_len ** 2 / (8 * s) if s > 0 else float("inf")

    # ---------------------------------------------------------------- profils
    def width(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, float)
        w = np.empty_like(x)
        xw, xct, xcl = self.x_waist, self.x_ct, self.x_cl
        front = x <= xw
        w[front] = self.w_waist + (self.w_tip - self.w_waist) * np.clip((xw - x[front]) / (xw - xct), 0, 1) ** 2
        w[~front] = self.w_waist + (self.w_tail - self.w_waist) * np.clip((x[~front] - xw) / (xcl - xw), 0, 1) ** 2
        # arrondi de pointe et de talon (quart d'ellipse)
        r_t = 0.5 * self.w_tip
        m = x < r_t
        w[m] *= np.sqrt(np.clip(1 - ((r_t - x[m]) / r_t) ** 2, 0.04, 1))
        r_q = 0.35 * self.w_tail
        m = x > self.L - r_q
        w[m] *= np.sqrt(np.clip(1 - ((x[m] - (self.L - r_q)) / r_q) ** 2, 0.09, 1))
        return w

    def core_thickness(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, float)
        xb, p = self.x_boot, self.plateau / 2
        a, b = xb - p, xb + p
        h = np.full_like(x, self.hc_center)
        def smooth(u):
            u = np.clip(u, 0, 1)
            return u * u * (3 - 2 * u)
        m = x < a
        h[m] = self.hc_tip + (self.hc_center - self.hc_tip) * smooth(x[m] / a)
        m = x > b
        h[m] = self.hc_tail + (self.hc_center - self.hc_tail) * smooth((self.L - x[m]) / (self.L - b))
        return h

    def base_height(self, x: np.ndarray) -> np.ndarray:
        """Hauteur de la semelle au-dessus d'un sol plan, ski posé sans charge [m]."""
        x = np.asarray(x, float)
        z = np.zeros_like(x)
        c, xct, xcl = self.contact_len, self.x_ct, self.x_cl
        m = (x >= xct) & (x <= xcl)
        z[m] = self.camber * 4 * (x[m] - xct) * (xcl - x[m]) / c ** 2
        m = x < xct
        z[m] = self.tip_rise * ((xct - x[m]) / xct) ** 2
        m = x > xcl
        z[m] = self.tail_rise * ((x[m] - xcl) / (self.L - xcl)) ** 2
        return z


@dataclass
class Layup:
    face_mat: str = "VERRE_EPOXY"
    t_face: float = 0.0008       # épaisseur de chaque peau composite [m]
    t_titanal: float = 0.0003    # épaisseur de chaque tôle de Titanal [m] (0 = aucune)
    sidewall_mat: str = "ABS"
    w_sidewall: float = 0.0035   # largeur de chaque chant [m]
    t_base: float = 0.0013       # épaisseur de semelle [m]
    t_edge: float = 0.0020       # hauteur de carre [m]
    w_edge: float = 0.0022       # largeur de carre [m]
    t_top: float = 0.0006        # feuille de dessus [m]


@dataclass
class Zone:
    name: str
    x0: float          # début (fraction de L)
    x1: float          # fin (fraction de L)
    topo: str = "gyroid_feuille"
    mat: str = "PA12_SLS"
    rho: float = 0.30  # densité relative
    cell: float = 0.0  # taille de cellule [mm] ; 0 = automatique


DEFAULT_ZONE_NAMES = ["Spatule", "Avant", "Fixation", "Arrière", "Talon"]
DEFAULT_BOUNDS = [0.0, 0.14, 0.38, 0.66, 0.90, 1.0]


def default_zones(topo="gyroid_feuille", mat="PA12_SLS", rho=0.30) -> list[Zone]:
    zs = []
    for i, n in enumerate(DEFAULT_ZONE_NAMES):
        zs.append(Zone(n, DEFAULT_BOUNDS[i], DEFAULT_BOUNDS[i + 1], topo, mat, rho))
    # règles de bon sens : spatule et talon très minces -> pleins ; fixation dense
    zs[0].topo, zs[0].rho = "plein", 1.0
    zs[-1].topo, zs[-1].rho = "plein", 1.0
    zs[2].rho = 0.50
    return zs


@dataclass
class LoadCase:
    skier_mass: float = 80.0     # [kg]
    n_dyn: float = 3.0           # facteur dynamique (réception, bosse)
    boot_len: float = 0.30       # longueur d'appui de la chaussure / plaque [m]
    k_snow: float = 1.0e8        # module de réaction de la neige [N/m³]
    n_pont: float = 1.0          # cas B « pont » : force = n_pont · m · g au centre chaussure
    F_3p: float = 500.0          # charge de l'essai 3 points [N]
    T_tors: float = 20.0         # couple de l'essai de torsion [N·m]


@dataclass
class Design:
    geom: Geometry = field(default_factory=Geometry)
    layup: Layup = field(default_factory=Layup)
    zones: list = field(default_factory=default_zones)
    load: LoadCase = field(default_factory=LoadCase)
    machine: str = "EOS_P396"
    rho_fix_min: float = 0.45    # règle d'ancrage des vis de fixation
    ref_layup: Layup = field(default_factory=Layup)   # empilement du ski bois de référence
    ref_hc_center: float = 0.0115                     # épaisseur de noyau de la référence [m]
    ref_wood: str = "PEUPLIER"
    sf_req: float = 1.0          # coefficient de sécurité visé (cas B déjà extrême)

    def copy(self) -> "Design":
        return copy.deepcopy(self)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Design":
        return cls(
            geom=Geometry(**d["geom"]), layup=Layup(**d["layup"]),
            zones=[Zone(**z) for z in d["zones"]], load=LoadCase(**d["load"]),
            machine=d.get("machine", "EOS_P396"),
            rho_fix_min=d.get("rho_fix_min", 0.45), sf_req=d.get("sf_req", 1.0),
            ref_layup=Layup(**d["ref_layup"]) if "ref_layup" in d else Layup(),
            ref_hc_center=d.get("ref_hc_center", 0.0115), ref_wood=d.get("ref_wood", "PEUPLIER"),
        )

    def zone_index(self, x: np.ndarray) -> np.ndarray:
        """Indice de zone de chaque abscisse x [m]."""
        f = np.asarray(x) / self.geom.L
        edges = np.array([z.x1 for z in self.zones[:-1]])
        return np.searchsorted(edges, f, side="right")


def wood_reference(design: Design, wood: str | None = None) -> Design:
    """Ski de série à égaler : même forme (ligne de cotes, cambre, longueur),
    empilement et épaisseur de noyau de référence, noyau bois plein."""
    ref = design.copy()
    ref.layup = copy.deepcopy(design.ref_layup)
    ref.geom.hc_center = design.ref_hc_center
    for z in ref.zones:
        z.topo, z.mat, z.rho, z.cell = "plein", wood or design.ref_wood, 1.0, 0.0
    return ref
