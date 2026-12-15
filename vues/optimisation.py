import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from skilab import ui, viz
from skilab.doe import TARGETS, Space, run_doe
from skilab.evaluate import evaluate, reference_metrics
from skilab.ia import (CONSTRAINT_LABELS, MODELS, OBJECTIVES, OptSettings, Surrogate, dataset_xy,
                       nondominated, optimize, verify, wood_space)

ui.header("Optimisation multi-objectif (NSGA-II)",
          "Chercher les meilleurs compromis, les vérifier avec le modèle physique, puis mesurer la part du gain due au lattice.")
db = ui.db()
base = ui.design()
space = Space.from_db(db)
DATA = Path(__file__).resolve().parent.parent / "data" / "plan_experiences.csv"
if "doe" not in st.session_state:
    st.session_state.doe = pd.read_csv(DATA)
LAB = {k: v[0] for k, v in OBJECTIVES.items()}

SPACES = {"hybride": "Hybride : bois plein ou lattice, au choix par zone",
          "lattice": "Lattice imprimé seul",
          "bois": "Bois plein seul (essence au choix par zone)"}

with st.form("form_opt"):
    space_key = st.radio("Espace de conception", list(SPACES), format_func=SPACES.get, horizontal=True)
    c1, c2, c3 = st.columns(3)
    objs = c1.multiselect("Objectifs (2 conseillés)", list(OBJECTIVES), default=["masse_g", "ecart_EI"],
                          format_func=lambda k: f"{LAB[k]} ({'min' if OBJECTIVES[k][1] > 0 else 'max'})",
                          max_selections=3)
    tol = c1.slider("Contrainte : écart au profil EI ≤", 0.03, 0.30, 0.10, 0.01, format="%.2f")
    gj = c1.slider("Contrainte : GJ mini / référence ≥", 0.5, 1.0, 0.85, 0.05)
    mode = c2.radio("Évaluateur", ["Substitut (rapide) + vérification physique", "Modèle physique (lent)"])
    best = st.session_state.get("best_model", "Réseau de neurones (MLP)")
    mdl = c2.selectbox("Substitut", list(MODELS), index=list(MODELS).index(best))
    margin = c2.slider("Marge de sécurité sur les contraintes (substitut)", 0.0, 0.20, 0.05, 0.01)
    pop = c3.number_input("Population", 20, 300, 100, 10)
    gen = c3.number_input("Générations", 10, 400, 120, 10)
    starts = c3.number_input("Relances (graines différentes)", 1, 6, 3)
    n_iter = c3.number_input("Cycles d'enrichissement automatique", 1, 5, 1,
                             help="Chaque cycle : optimiser, vérifier, ajouter les solutions au plan, réapprendre.")
    st.caption(f"Contraintes toujours actives : SF ≥ {base.sf_req:.1f} (réglable dans Conception), fabricabilité, "
               f"densité sous fixation ≥ {base.rho_fix_min:.2f}. Les règles de fabrication sont calculées exactement "
               "(ce sont des règles, pas un apprentissage).")
    go_btn = st.form_submit_button("Lancer l'optimisation", type="primary")

if go_btn:
    if len(objs) < 1:
        st.error("Choisissez au moins un objectif.")
        st.stop()
    surro = mode.startswith("Substitut")
    space = {"hybride": Space.from_db(db, True), "lattice": Space.from_db(db, False), "bois": wood_space(db)}[space_key]
    if not surro:
        pop, gen, starts = min(pop, 40), min(gen, 40), 1
        st.warning("Mode physique : population et générations limitées à 40 pour rester sous la minute ou deux.")
    stt = OptSettings(objectives=tuple(objs), tol_EI=tol, ratio_GJ_min=gj, pop=int(pop), gen=int(gen),
                      n_starts=int(starts), margin=margin, use_surrogate=surro)
    s = None
    vers, Xs = [], []
    bar = st.progress(0.0, "NSGA-II…")
    for it in range(int(n_iter) if surro else 1):
        if surro:
            with st.spinner(f"Apprentissage du substitut « {mdl} » (cycle {it + 1})…"):
                U, X, Y = dataset_xy(st.session_state.doe, Space.from_db(db, True), db)
                s = Surrogate(mdl, TARGETS).fit(X, Y)
        res = optimize(space, base, db, stt, s, progress=lambda f: bar.progress(f, f"NSGA-II, cycle {it + 1}…"))
        if not res["feasible"]:
            continue
        with st.spinner(f"Vérification de {len(res['X'])} solutions par le modèle physique…"):
            v = verify(res["X"], space, base, db, s, stt)
        v["solution"] = v["solution"] + sum(len(x) for x in Xs)
        vers.append(v)
        Xs.append(res["X"])
        if surro and it < int(n_iter) - 1:
            hyb = Space.from_db(db, True)
            Uh = np.array([hyb.encode(space.decode(u, base), base) for u in res["X"]])
            st.session_state.doe = pd.concat([st.session_state.doe, run_doe(hyb, Uh, base, db)], ignore_index=True)
            st.session_state.pop("cv", None)
    if not vers:
        st.error("Aucune solution admissible trouvée. Relâchez une contrainte ou augmentez les générations.")
        st.stop()
    ver = pd.concat(vers, ignore_index=True)
    res = dict(res, X=np.vstack(Xs))
    bar.progress(1.0, f"Terminé : {len(ver)} solutions vérifiées.")
    st.session_state.opt = dict(res=res, ver=ver, st=stt, model=mdl if surro else "physique",
                                space=space, space_key=space_key)

ETUDE = Path(__file__).resolve().parent.parent / "data" / "etude_optimisation.json"
if ETUDE.exists():
    with st.expander("Résultats de l'étude de référence (calculée hors ligne avec scripts/etude_optimisation.py)",
                     expanded="opt" not in st.session_state):
        E = json.loads(ETUDE.read_text())
        rows = []
        for k, lab in (("reference", "Ski bois de série (peuplier)"), ("bois_optimise", "Bois optimisé (empilement + essences)"),
                       ("lattice_seul", "Lattice imprimé seul, optimisé"), ("hybride", "Hybride bois / lattice, optimisé")):
            if k not in E:
                continue
            e = E[k]
            rows.append([lab, e["masse_g"], e["masse_g"] - E["reference"]["masse_g"], e.get("ecart_EI", 0.0), e["sf_min"]])
        st.dataframe(pd.DataFrame(rows, columns=["Conception", "masse [g]", "vs série [g]", "écart EI", "SF mini"])
                     .style.format({"masse [g]": "{:.0f}", "vs série [g]": "{:+.0f}", "écart EI": "{:.3f}", "SF mini": "{:.2f}"}),
                     hide_index=True, use_container_width=True)
        cc = st.columns(3)
        for col, (k, lab) in zip(cc, (("bois_optimise", "bois optimisé"), ("lattice_seul", "lattice seul"), ("hybride", "hybride"))):
            if k in E and col.button(f"Charger le {lab}", key=f"load_{k}"):
                from skilab.design import Design as _D
                ui.set_design(_D.from_dict(E[k]["design"]))
                col.success("Chargé : voir la page Conception.")

if "opt" not in st.session_state:
    ui.note("Le substitut permet ≈ 30 000 à 70 000 évaluations en une dizaine de secondes. "
            "Toutes les solutions trouvées sont ensuite <b>recalculées par le modèle physique</b> : seules celles "
            "qui restent admissibles sont retenues.")
    st.stop()

o = st.session_state.opt
ver, stt = o["ver"], o["st"]
space = o.get("space", space)
front = nondominated(ver, stt.objectives)
ref = reference_metrics(base)

c = st.columns(4)
c[0].metric("Solutions proposées", len(ver))
c[1].metric("Admissibles après vérification", int(ver["admissible"].sum()))
c[2].metric("Front de Pareto vérifié", len(front))
if len(front):
    c[3].metric("Masse mini admissible", f"{front['masse_g'].min():.0f} g",
                f"{front['masse_g'].min() - ref['masse_g']:+.0f} g vs bois", delta_color="inverse")

if len(stt.objectives) >= 2:
    refpt = None
    if set(stt.objectives[:2]) <= {"masse_g", "ecart_EI"}:
        refv = {"masse_g": ref["masse_g"], "ecart_EI": 0.0}
        refpt = (refv[stt.objectives[0]], refv[stt.objectives[1]])
    st.plotly_chart(viz.pareto(ver, stt.objectives, LAB, refpt, front), use_container_width=True)

if o["model"] != "physique" and "masse_g_predit" in ver:
    err = pd.DataFrame({
        "PE": ["Masse [g]", "Écart EI [-]", "Coefficient de sécurité [-]"],
        "Erreur moyenne |substitut − physique|": [
            np.abs(ver["masse_g"] - ver["masse_g_predit"]).mean(),
            np.abs(ver["ecart_EI"] - ver["ecart_EI_predit"]).mean(),
            np.abs(ver["sf_min"] - ver["sf_min_predit"]).mean()]})
    st.dataframe(err.style.format({"Erreur moyenne |substitut − physique|": "{:.3g}"}), hide_index=True)
    st.caption("L'optimiseur va chercher les zones où le substitut est optimiste : l'erreur sur le front est "
               "souvent plus grande que l'erreur de validation croisée. La marge sur les contraintes et l'enrichissement "
               "ci-dessous corrigent ce biais.")

st.subheader("Solutions du front (vérifiées)")
if len(front):
    cols = ["solution", "masse_g", "ecart_EI", "ratio_EI_pied", "ratio_GJ_min", "sf_min", "mode_critique", "f1", "eta1",
            "t_peau_mm", "t_titanal_mm", "chant_mm", "hc_pied_mm"] + [f"zone{i}" for i in range(1, 6)]
    st.dataframe(front[cols].style.format(precision=3), hide_index=True, use_container_width=True)
    pick = st.selectbox("Solution à charger dans la page Conception", front["solution"].tolist())
    if st.button("Charger cette solution"):
        u = o["res"]["X"][int(pick) - 1]
        ui.set_design(space.decode(u, base))
        st.success("Solution chargée : ouvrez la page « Conception et simulation ».")

c1, c2 = st.columns(2)
with c1:
    st.markdown("**Enrichissement du plan d'expériences (apprentissage actif)**")
    st.caption("Ajoute les solutions vérifiées au plan d'expériences : le substitut apprend la région utile. "
               "Relancez ensuite l'optimisation.")
    if st.button("Enrichir le plan avec ces solutions"):
        hyb = Space.from_db(db, True)
        Uh = np.array([hyb.encode(space.decode(u, base), base) for u in o["res"]["X"]])
        new = run_doe(hyb, Uh, base, db)
        st.session_state.doe = pd.concat([st.session_state.doe, new], ignore_index=True)
        st.session_state.pop("cv", None)
        st.success(f"Plan enrichi : {len(st.session_state.doe)} points.")

# -------------------------------------------------------------- part du lattice
st.subheader("Quelle part du gain vient du lattice ?")
st.markdown("""
Comparer le ski lattice optimisé au ski bois **de série** serait injuste : l'optimiseur a aussi réglé les peaux,
le Titanal, les chants et l'épaisseur. On optimise donc **aussi le ski bois**, avec les mêmes variables d'empilement,
les mêmes contraintes, et le choix de l'essence par zone (peuplier, paulownia, frêne). La différence restante est le
vrai apport du lattice : elle peut être positive ou négative.
""")
with c2:
    st.markdown("**Ski bois optimisé (référence équitable)**")
    st.caption("Optimisation physique directe : essence de bois par zone + empilement (≈ 30 à 90 s).")
    if st.button("Optimiser le ski bois"):
        wsp = wood_space(db)
        wst = OptSettings(objectives=stt.objectives, tol_EI=stt.tol_EI, ratio_GJ_min=stt.ratio_GJ_min,
                          pop=50, gen=40, n_starts=1, use_surrogate=False)
        bar = st.progress(0.0)
        wres = optimize(wsp, base, db, wst, progress=lambda f: bar.progress(f))
        wver = verify(wres["X"], wsp, base, db, None, wst)
        st.session_state.wood_opt = nondominated(wver, wst.objectives)
if "wood_opt" in st.session_state and len(front):
    w = st.session_state.wood_opt
    m_ref, m_wood, m_lat = ref["masse_g"], w["masse_g"].min(), front["masse_g"].min()
    fig = go.Figure(go.Waterfall(
        x=["Ski bois de série", "Gain : empilement et essences", "Ski bois optimisé", "Écart dû au lattice",
           f"Ski {o.get('space_key', 'lattice')} optimisé"],
        measure=["absolute", "relative", "total", "relative", "total"],
        y=[m_ref, m_wood - m_ref, 0, m_lat - m_wood, 0],
        text=[f"{m_ref:.0f} g", f"{m_wood - m_ref:+.0f} g", f"{m_wood:.0f} g", f"{m_lat - m_wood:+.0f} g", f"{m_lat:.0f} g"],
        textposition="outside", connector=dict(line=dict(color="#999")),
        decreasing=dict(marker_color=viz.C_LAT), increasing=dict(marker_color=viz.C_ACC),
        totals=dict(marker_color="#8B5A2B")))
    fig.update_layout(title="Décomposition du gain de masse (mêmes contraintes)", yaxis_title="masse [g]",
                      yaxis_range=[min(m_lat, m_wood) * 0.9, m_ref * 1.04], height=420, **viz.LAYOUT)
    st.plotly_chart(fig, use_container_width=True)
    best_w = w.sort_values("masse_g").iloc[0]
    st.caption(f"Ski bois optimisé : peaux {best_w['t_peau_mm']:.2f} mm, Titanal {best_w['t_titanal_mm']:.2f} mm, "
               f"chants {best_w['chant_mm']:.1f} mm, noyau {best_w['hc_pied_mm']:.1f} mm sous le pied.")

with st.expander("Contraintes utilisées"):
    st.write(pd.DataFrame({"Contrainte (g ≤ 0)": CONSTRAINT_LABELS}))
