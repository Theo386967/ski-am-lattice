import numpy as np
from models.beam import bending
from models.torsion import torsion, shear_modulus
from models.calibration import fit_gibson_ashby
from models.stl_export import build_mesh, mesh_volume
from models.optimize import optimize


def test_beam_stiffer_with_density():
    a = bending([(0.45, 1.7, 0.1)] * 3, 1700, 70, 10, 1, 20000, 1.9, 5000, 1.05, 100)
    b = bending([(0.45, 1.7, 0.5)] * 3, 1700, 70, 10, 1, 20000, 1.9, 5000, 1.05, 100)
    assert b["w_max"] < a["w_max"] and b["mass"] > a["mass"]


def test_torsion_decreases_with_skin():
    G = shear_modulus(20000)
    assert torsion(1700, 70, 10, 2, G)["angle_deg"] < torsion(1700, 70, 10, 1, G)["angle_deg"]


def test_calibration_recovers_params():
    rho = np.array([0.1, 0.2, 0.3, 0.4]); E = 5000 * 0.45 * rho**1.7
    C, n, r2 = fit_gibson_ashby(rho, E, 5000)
    assert abs(C - 0.45) < 1e-6 and abs(n - 1.7) < 1e-6 and r2 > 0.999


def test_stl_volume_positive():
    assert mesh_volume(build_mesh(1000, 10, 100, 70, 90, nx=40, ny=6)) > 0


def test_optimize_runs():
    p = dict(L=1700, b=70, hc=10, tf=1, Ef=20000, rf=1.9, Es=5000, rs=1.05, F=100, torque=1000)
    r = optimize([(0.45, 1.7), (0.9, 2.0)], p, w_max=1e6, sigma_max_skin=1e6, angle_max=1e6, maxiter=5)
    assert r["feasible"]
