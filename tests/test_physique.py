"""Tests de validation : le modèle EF est comparé à des solutions analytiques connues."""
import numpy as np
import pytest
from scipy.linalg import solve

from skilab.database import Database
from skilab.design import Design, wood_reference
from skilab.evaluate import evaluate
from skilab.fem import BeamModel, Mesh, bridge_forces
from skilab.lattice import effective, wall_thickness

DB = Database.load()
L, EI, GA, GJ, MU = 1.5, 400.0, 2.0e4, 200.0, 1.2


def uniform(n=80, ga=GA, rhoI=0.0):
    m = Mesh.uniform(L, n)
    o = np.ones(n)
    return BeamModel(m, EI * o, ga * o, GJ * o, MU * o, rhoI * o, 1e-4 * o)


def test_console_timoshenko():
    """Console encastrée : δ = PL³/3EI + PL/GA (flexion + cisaillement)."""
    b = uniform()
    P = 100.0
    f = np.zeros(b.ndof)
    f[-2] = P
    free = np.arange(2, b.ndof)
    u = np.zeros(b.ndof)
    u[free] = solve(b.K[np.ix_(free, free)], f[free])
    exact = P * L ** 3 / (3 * EI) + P * L / GA
    assert u[-2] == pytest.approx(exact, rel=1e-6)


def test_flexion_3_points():
    """Appuis simples, charge centrée : δ = FL³/48EI + FL/4GA."""
    b = uniform()
    r = b.three_point(0.0, L, L / 2, 500.0)
    exact = 500 * L ** 3 / (48 * EI) + 500 * L / (4 * GA)
    assert r["delta"] == pytest.approx(exact, rel=1e-6)


def test_frequence_libre_libre():
    """Poutre libre-libre d'Euler-Bernoulli : f₁ = 22,373 / (2π L²) · √(EI/μ)."""
    b = uniform(n=120, ga=1e12)
    f1 = b.modes_bending(1)["f"][0]
    exact = 22.373 / (2 * np.pi * L ** 2) * np.sqrt(EI / MU)
    assert f1 == pytest.approx(exact, rel=2e-3)


def test_torsion():
    b = uniform()
    r = b.torsion(0.0, L, 10.0)
    assert r["angle"] == pytest.approx(10 * L / GJ, rel=1e-9)


def test_amortissement_homogene():
    """Si tout le ski a le même facteur de perte η, l'amortissement modal vaut η."""
    b = uniform()
    eta = 0.03 * np.ones(80)
    r = b.modes_bending(2, eta, eta)
    assert np.allclose(r["eta"], 0.03, rtol=1e-6)


def test_equilibre_neige():
    """Ski sur neige : la neige reprend toute la charge et le moment se referme à l'extrémité."""
    r = evaluate(Design(), DB)
    s = r["_profils"]["snow"]
    assert s["R"].sum() == pytest.approx(s["P"], rel=1e-6)
    assert abs(s["closure"]) < 1e-3 * np.abs(s["M"]).max()


def test_pont_statique():
    """Cas « pont » : moment maximal = F·a·b/L sous la charge."""
    x = np.linspace(0, 2, 201)
    V, M = bridge_forces(x, np.diff(x), 0.0, 2.0, 1.0, 1000.0)
    assert M.max() == pytest.approx(1000 * 1 * 1 / 2, rel=1e-9)


def test_gibson_ashby_plein():
    p = effective(DB, "plein", "PA12_SLS", 1.0)
    assert p.Ex == pytest.approx(1650e6)
    assert p.rho == pytest.approx(930)


def test_gibson_ashby_monotone():
    e = [effective(DB, "gyroid_feuille", "PA12_SLS", r).Ex for r in (0.1, 0.2, 0.4)]
    assert e[0] < e[1] < e[2]


def test_epaisseur_paroi_gyroide():
    # t = ρ̄ a / 3,09 : à ρ̄ = 0,309 et a = 10 mm, la paroi fait 1 mm
    assert wall_thickness(DB, "gyroid_feuille", 0.309, 10.0) == pytest.approx(1.0, rel=1e-3)


def test_reference_identique_a_elle_meme():
    ref = wood_reference(Design())
    r = evaluate(ref, DB)
    assert r["ecart_EI"] < 1e-9
    assert r["ratio_GJ_pied"] == pytest.approx(1.0)


def test_ordres_de_grandeur_reference():
    """Le ski bois de référence doit rester dans des ordres de grandeur réalistes."""
    r = evaluate(wood_reference(Design()), DB, with_reference=False, light=True)
    assert 1500 < r["masse_g"] < 2500          # ski all-mountain 175 cm avec Titanal
    assert 10 < r["f1"] < 40                    # 1re flexion libre-libre
    assert 10 < r["rayon_cote"] < 25            # rayon de cote [m]


def test_segmentation():
    r = evaluate(Design(), DB)
    seg = r["_segments"]
    assert all(s["tient"] for s in seg["segments"])
    g = Design().geom
    for s in seg["segments"][1:]:
        xj = s["debut_mm"] / 1e3
        assert not (abs(xj - g.x_boot) < 0.15)


def test_nsga2_zdt1():
    """L'optimiseur NSGA-II maison retrouve le front de Pareto exact du problème ZDT1."""
    from skilab.nsga2 import minimize

    def zdt1(X):
        f1 = X[:, 0]
        g = 1 + 9 * X[:, 1:].mean(1)
        return np.column_stack([f1, g * (1 - np.sqrt(f1 / g))]), np.zeros((len(X), 0))

    r = minimize(zdt1, np.zeros(10), np.ones(10), pop=60, gen=100, seed=1)
    F = r["F"]
    assert np.mean(F[:, 1] - (1 - np.sqrt(F[:, 0]))) < 0.02
