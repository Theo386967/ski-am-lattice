"""Évaluation complète d'une conception : tous les paramètres d'évaluation (PE).

evaluate(design) -> dict avec
  * scalaires (PE) : masse, rigidités, fréquences, amortissement, sécurité, ...
  * profils (pour les graphiques) : EI(x), GJ(x), pression de contact, moments, ...
"""
from __future__ import annotations

import json
from functools import lru_cache

import numpy as np

from .database import Database
from .design import Design, wood_reference
from .fabrication import segment_core
from .fem import BeamModel, Mesh, bridge_forces
from .lattice import auto_cell, manufacturability
from .section import section

N_EL = 100
G0 = 9.81


def _model(design: Design, db: Database, n_el: int = N_EL):
    mesh = Mesh.uniform(design.geom.L, n_el)
    se = section(design, db, mesh.xm)            # propriétés d'éléments
    sn = section(design, db, mesh.x)             # propriétés aux nœuds (contraintes)
    model = BeamModel(mesh, se["EI"], se["GA"], se["GJ"], se["mu"], se["rhoI"], se["Ip"])
    return mesh, se, sn, model


def _strength_checks(design: Design, se: dict, sn: dict, M: np.ndarray, V: np.ndarray,
                     P_boot: float, mesh: Mesh) -> dict:
    """Coefficients de sécurité le long du ski pour un cas de charge (M aux nœuds, V aux éléments)."""
    kappa = M / sn["EI"]
    sf_faces = np.full(mesh.x.size, np.inf)
    gov_layer = np.array([""] * mesh.x.size, dtype=object)
    for lay in sn["layers"]:
        s = np.maximum(np.abs(lay["E"] * kappa * lay["z_lo"]), np.abs(lay["E"] * kappa * lay["z_hi"]))
        sf = lay["strength"] / np.maximum(s, 1e-9)
        better = sf < sf_faces
        gov_layer[better] = lay["tag"]
        sf_faces = np.minimum(sf_faces, sf)
    # plissement des peaux (wrinkling) : contrainte de compression dans la peau intérieure
    fi, c = sn["f_inner"], sn["core"]
    s_top = -fi["E"] * kappa * fi["z_top"]
    s_bot = -fi["E"] * kappa * fi["z_bot"]
    comp = np.maximum(np.maximum(-s_top, -s_bot), 0.0)
    s_wr = 0.5 * np.cbrt(fi["E"] * c["Ez"] * c["G"])
    sf_wr = s_wr / np.maximum(comp, 1e-9)
    # cisaillement du noyau (aux milieux d'éléments)
    tau = np.abs(V) * se["core"]["G"] / (se["Gb"] * se["d"])
    sf_shear = se["core"]["tau"] / np.maximum(tau, 1e-9)
    # écrasement du noyau sous la chaussure
    g, ld = design.geom, design.load
    in_boot = np.abs(mesh.x - g.x_boot) <= ld.boot_len / 2
    sz = P_boot / (sn["b"] * ld.boot_len)
    sf_crush = np.where(in_boot, c["sz"] / sz, np.inf)
    modes = {
        "Rupture des peaux": (sf_faces, mesh.x),
        "Plissement des peaux": (sf_wr, mesh.x),
        "Cisaillement du noyau": (sf_shear, mesh.xm),
        "Écrasement du noyau": (sf_crush, mesh.x),
    }
    mins = {k: float(np.min(v[0])) for k, v in modes.items()}
    gov = min(mins, key=mins.get)
    i = int(np.argmin(modes[gov][0]))
    return dict(modes=modes, mins=mins, governing=gov, sf_min=mins[gov],
                x_gov=float(modes[gov][1][i]), tau=tau, comp=comp, s_wr=s_wr)


def _fabrication(design: Design, db: Database, sn: dict | None = None) -> dict:
    """Règles de fabrication zone par zone (n'a besoin que de l'épaisseur de noyau)."""
    if sn is None:
        xs = np.linspace(0, design.geom.L, 201)
        sn = {"x": xs, "hc": design.geom.core_thickness(xs)}
    g = design.geom
    zones = []
    viol = 0.0
    printed_any = False
    for i, z in enumerate(design.zones):
        m = (sn["x"] >= z.x0 * g.L) & (sn["x"] <= z.x1 * g.L)
        hc_min = float(sn["hc"][m].min() * 1e3) if m.any() else g.hc_tip * 1e3
        cell = z.cell if z.cell > 0 else auto_cell(hc_min)
        if db.mat(z.mat)["categorie"] == "polymere_FA":
            printed_any = True
            machine = db.machine_for(z.mat, design.machine)
            chk = manufacturability(db, z.topo, z.mat, z.rho, cell, hc_min, machine)
        else:
            chk = {"ok": True, "violation": 0.0, "messages": ["bois usiné"], "machine": "usinage",
                   "paroi_mm": None, "pore_mm": None, "cellules_epaisseur": None}
            if z.topo != "plein":
                chk.update(ok=False, violation=1.0, messages=["un bois ne s'imprime pas en lattice"])
        chk.update(zone=z.name, cell_mm=cell, hc_min_mm=hc_min)
        viol += chk["violation"]
        zones.append(chk)
    printed = printed_any
    n_proc = len({db.mat(z.mat)["procede"] for z in design.zones})
    return dict(zones=zones, violation=float(viol), ok=viol == 0.0, printed=printed, n_procedes=n_proc)


def evaluate(design: Design, db: Database | None = None, with_reference: bool = True,
             light: bool = False) -> dict:
    """Évalue une conception. light=True : saute les sorties lourdes (pour l'IA / l'optimisation)."""
    db = db or Database.load()
    g, ld = design.geom, design.load
    mesh, se, sn, model = _model(design, db)

    mass = float((se["mu"] * mesh.Le).sum())
    mass_core = float((se["mass_core_lin"] * mesh.Le).sum())

    tp = model.three_point(g.x_ct, g.x_cl, g.x_boot, ld.F_3p)
    to = model.torsion(g.x_boot, g.x_ct, ld.T_tors)
    mb = model.modes_bending(3, se["eta_bend"], se["eta_shear"])
    mt = model.modes_torsion(1, se["eta_tors"])
    P = ld.skier_mass * G0 * ld.n_dyn
    snow = model.on_snow(g.base_height(mesh.x), sn["b"], ld.k_snow, P, g.x_boot, ld.boot_len)
    stA = _strength_checks(design, se, sn, snow["M"], snow["V"], P, mesh)
    FB = ld.skier_mass * G0 * ld.n_pont
    VB, MB = bridge_forces(mesh.x, mesh.Le, g.x_ct, g.x_cl, g.x_boot, FB)
    stB = _strength_checks(design, se, sn, MB, VB, FB, mesh)
    st = stA if stA["sf_min"] <= stB["sf_min"] else stB
    mins = {k: min(stA["mins"][k], stB["mins"][k]) for k in stA["mins"]}
    fab = _fabrication(design, db, sn)

    iz = int(design.zone_index(np.array([g.x_boot]))[0])
    zf = design.zones[iz]
    rho_fix = 1.0 if zf.topo == "plein" else zf.rho

    ib = model.node(g.x_boot)
    res = dict(
        masse_g=mass * 1e3, masse_noyau_g=mass_core * 1e3,
        EI_pied=float(sn["EI"][ib]), GJ_pied=float(sn["GJ"][ib]),
        k_flexion=float(tp["k"] / 1e3),                       # N/mm
        k_torsion=float(to["k"] * np.pi / 180),              # N·m/°
        f1=float(mb["f"][0]), f2=float(mb["f"][1]), f3=float(mb["f"][2]),
        eta1=float(mb["eta"][0]), eta2=float(mb["eta"][1]),
        ft1=float(mt["f"][0]), eta_t1=float(mt["eta"][0]),
        q_max=float(snow["q_max"]), longueur_contact=float(snow["contact_len"]),
        stabilite=float(snow["stab"]), decalage_pression=float(snow["xbar"] - g.x_boot),
        sf_min=st["sf_min"], mode_critique=st["governing"], x_critique=st["x_gov"],
        cas_critique="A (neige)" if st is stA else "B (pont)",
        sf_A=stA["sf_min"], sf_B=stB["sf_min"],
        sf_peaux=mins["Rupture des peaux"], sf_plissement=mins["Plissement des peaux"],
        sf_cisaillement=mins["Cisaillement du noyau"], sf_ecrasement=mins["Écrasement du noyau"],
        fab_violation=fab["violation"], fab_ok=fab["ok"], n_procedes=fab["n_procedes"],
        rho_fixation=float(rho_fix),
        rayon_cote=g.sidecut_radius,
    )

    if with_reference:
        ref = reference_metrics(design)
        run = (mesh.x >= g.x_ct) & (mesh.x <= g.x_cl)
        rEI = sn["EI"][run] / ref["EI"][run]
        rGJ = sn["GJ"][run] / ref["GJ"][run]
        res.update(
            ecart_EI=float(np.sqrt(np.mean((rEI - 1) ** 2))),
            ratio_EI_pied=float(res["EI_pied"] / ref["EI_pied"]),
            ratio_GJ_pied=float(res["GJ_pied"] / ref["GJ_pied"]),
            ratio_GJ_min=float(rGJ.min()),
            gain_masse_g=float(ref["masse_g"] - res["masse_g"]),
            ratio_eta1=float(res["eta1"] / ref["eta1"]),
        )

    if light:
        return res

    seg = segment_core(design, db, sn) if fab["printed"] else None
    res["_profils"] = dict(
        x=mesh.x, xm=mesh.xm, b=sn["b"], hc=sn["hc"], z0=g.base_height(mesh.x),
        EI=sn["EI"], GJ=sn["GJ"], GA=sn["GA"], EI_core=sn["EI_core"], mu=sn["mu"],
        zone=sn["core"]["zone"], v3p=tp["v"], theta=to["theta"],
        modes=mb["shapes"][0::2, :], modes_f=mb["f"], modes_eta=mb["eta"],
        snow=snow, strengthA=stA, strengthB=stB, MB=MB, VB=VB,
    )
    res["_fab"] = fab
    res["_segments"] = seg
    if with_reference:
        res["_ref"] = reference_metrics(design)
    return res


# --------------------------------------------------------------------- référence
@lru_cache(maxsize=64)
def _reference_cached(ref_json: str) -> dict:
    db = Database.load()
    des = Design.from_dict(json.loads(ref_json))
    r = evaluate(des, db, with_reference=False, light=False)
    p = r["_profils"]
    keys = ("masse_g", "EI_pied", "GJ_pied", "eta1", "f1", "k_flexion", "k_torsion", "sf_min",
            "stabilite", "masse_noyau_g", "q_max", "mode_critique", "sf_A", "sf_B", "ft1")
    out = {k: r[k] for k in keys}
    out.update(EI=p["EI"], GJ=p["GJ"], x=p["x"], snow_q=p["snow"]["q"])
    return out


def reference_metrics(design: Design) -> dict:
    ref = wood_reference(design)
    return _reference_cached(json.dumps(ref.to_dict(), sort_keys=True))
