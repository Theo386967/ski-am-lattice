"""Optimisation : minimiser la masse sous contraintes de fleche, contrainte de peau et torsion."""
from scipy.optimize import differential_evolution
from .beam import bending
from .torsion import torsion, shear_modulus


def optimize(topologies, params, w_max, sigma_max_skin, angle_max, nz=3, seed=0, maxiter=40):
    """topologies: liste de (C, n). params: dict(L,b,hc,tf,Ef,rf,Es,rs,F,torque,G_factor).
    Variables: densite relative par zone + indice de topologie par zone (arrondi). Contraintes par penalite."""
    p = params
    Gf = shear_modulus(p["Ef"], factor=p.get("G_factor", 1.0))
    tors = torsion(p["L"], p["b"], p["hc"], p["tf"], Gf, p.get("torque", 1000.0))

    def build(v):
        zs = []
        for i in range(nz):
            C, n = topologies[min(int(v[nz + i]), len(topologies) - 1)]
            zs.append((C, n, v[i]))
        return zs

    def run(v):
        return bending(build(v), p["L"], p["b"], p["hc"], p["tf"], p["Ef"], p["rf"],
                       p["Es"], p["rs"], p["F"])

    def obj(v):
        r = run(v)
        pen = max(0, r["w_max"] / w_max - 1) + max(0, r["sigma_skin"] / sigma_max_skin - 1) \
            + max(0, tors["angle_deg"] / angle_max - 1)
        return r["mass"] + 1e4 * pen

    bounds = [(0.05, 0.6)] * nz + [(0, len(topologies) - 1e-9)] * nz
    res = differential_evolution(obj, bounds, seed=seed, maxiter=maxiter, popsize=12, tol=1e-6, polish=False)
    r = run(res.x)
    ok = (r["w_max"] <= w_max * 1.001 and r["sigma_skin"] <= sigma_max_skin * 1.001
          and tors["angle_deg"] <= angle_max * 1.001)
    return dict(zones=build(res.x), topo_idx=[min(int(t), len(topologies) - 1) for t in res.x[nz:]],
                rho=list(res.x[:nz]), result=r, torsion=tors, feasible=bool(ok))
