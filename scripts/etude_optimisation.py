"""Étude d'optimisation complète (hors appli), trois espaces de conception :

  * bois optimisé : noyau bois plein, essence au choix par zone (modèle physique direct) ;
  * lattice seul  : chaque zone est un lattice ou un plein imprimé (substitut + enrichissement) ;
  * hybride       : chaque zone est au choix bois plein ou lattice imprimé (substitut + enrichissement).

Mêmes variables d'empilement et mêmes contraintes partout. Produit data/etude_optimisation.json
et data/front_pareto.csv (front hybride), utilisés par l'appli et le rapport.
Usage : python scripts/etude_optimisation.py
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from skilab.database import Database  # noqa: E402
from skilab.design import Design, wood_reference  # noqa: E402
from skilab.doe import TARGETS, Space, run_doe  # noqa: E402
from skilab.evaluate import evaluate  # noqa: E402
from skilab.ia import (OptSettings, Surrogate, dataset_xy, nondominated, optimize,  # noqa: E402
                       verify, wood_space)

KEYS = ("masse_g", "ecart_EI", "sf_min", "ratio_GJ_min", "eta1", "f1")
db = Database.load()
base = Design()
hyb = Space.from_db(db, with_wood=True)
lat = Space.from_db(db, with_wood=False)
doe0 = pd.read_csv(ROOT / "data" / "plan_experiences.csv")
st = OptSettings(pop=100, gen=120, n_starts=3, margin=0.05)


def surrogate_study(space, label, iters=4):
    doe = doe0.copy()
    log, vers, Xs = [], [], []
    for it in range(iters):
        U, X, Y = dataset_xy(doe, hyb, db)          # le plan est décrit dans l'espace hybride
        s = Surrogate("Réseau de neurones (MLP)", TARGETS).fit(X, Y)
        t = time.time()
        res = optimize(space, base, db, st, s)
        ver = verify(res["X"], space, base, db, s, st)
        ver["iteration"] = it
        vers.append(ver)
        Xs.append(res["X"])
        ok = ver[ver.admissible]
        e = dict(espace=label, iteration=it, n_plan=len(doe), proposees=len(ver), admissibles=int(len(ok)),
                 masse_min=float(ok.masse_g.min()) if len(ok) else None,
                 err_masse=float(np.abs(ver.masse_g - ver.masse_g_predit).mean()),
                 err_sf=float(np.abs(ver.sf_min - ver.sf_min_predit).mean()), temps=time.time() - t)
        log.append(e)
        print(e, flush=True)
        # enrichissement : les points sont réexprimés dans l'espace hybride du plan
        designs = [space.decode(u, base) for u in res["X"]]
        Uh = np.array([hyb.encode(d, base) for d in designs])
        doe = pd.concat([doe, run_doe(hyb, Uh, base, db)], ignore_index=True)
    V = pd.concat(vers, ignore_index=True)
    XX = np.vstack(Xs)
    V["idx"] = np.arange(len(V))
    front = nondominated(V, st.objectives)
    best = front.sort_values("masse_g").iloc[0]
    return log, front, space.decode(XX[int(best["idx"])], base), best


t0 = time.time()
log_l, front_l, des_l, best_l = surrogate_study(lat, "lattice seul")
log_h, front_h, des_h, best_h = surrogate_study(hyb, "hybride")
front_h.to_csv(ROOT / "data" / "front_pareto.csv", index=False)

wsp = wood_space(db)
wst = OptSettings(pop=60, gen=50, n_starts=1, use_surrogate=False)
wres = optimize(wsp, base, db, wst)
wver = verify(wres["X"], wsp, base, db, None, wst)
wbest = nondominated(wver, wst.objectives).sort_values("masse_g").iloc[0]
des_w = wsp.decode(wres["X"][int(wbest["solution"]) - 1], base)

ref = evaluate(wood_reference(base), db, with_reference=False, light=True)


def pack(des, row):
    return dict(design=des.to_dict(), **{k: float(row[k]) for k in KEYS})


out = dict(
    log=log_l + log_h,
    reference=dict(masse_g=ref["masse_g"], sf_min=ref["sf_min"], f1=ref["f1"], eta1=ref["eta1"], ecart_EI=0.0),
    bois_optimise=pack(des_w, wbest),
    lattice_seul=pack(des_l, best_l),
    hybride=pack(des_h, best_h),
    duree_s=time.time() - t0,
)
(ROOT / "data" / "etude_optimisation.json").write_text(json.dumps(out, indent=2, ensure_ascii=False, default=float))
for k in ("reference", "bois_optimise", "lattice_seul", "hybride"):
    print(k, {a: round(b, 4) for a, b in out[k].items() if a != "design"})
for name, d in (("lattice seul", des_l), ("hybride", des_h), ("bois", des_w)):
    print("==", name, d.layup.t_face, d.layup.t_titanal, d.layup.w_sidewall, d.geom.hc_center)
    for z in d.zones:
        print("  ", z.name, z.topo, z.mat, round(z.rho, 3))
