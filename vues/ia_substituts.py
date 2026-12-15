import time
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from skilab import ui, viz
from skilab.doe import TARGET_LABELS, TARGETS, Space, lhs, run_doe
from skilab.evaluate import evaluate
from skilab.ia import MODELS, Surrogate, cross_validate, dataset_xy, sobol

ui.header("Plan d'expériences et modèles de substitution",
          "Apprendre le modèle physique pour l'interroger des milliers de fois plus vite, puis mesurer ce qu'il vaut.")
db = ui.db()
base = ui.design()
space = Space.from_db(db, with_wood=True)
DATA = Path(__file__).resolve().parent.parent / "data" / "plan_experiences.csv"


@st.cache_data(show_spinner=False)
def load_default():
    return pd.read_csv(DATA)


if "doe" not in st.session_state:
    st.session_state.doe = load_default()

# ------------------------------------------------------------------ 1. DOE
st.subheader("1. Plan d'expériences")
st.markdown(f"""
Chaque point est une conception complète (**{space.n_var} PA** : topologie, matériau et ρ̄ des 5 zones,
plus 4 variables d'empilement), tirée par **hypercube latin** puis évaluée par le modèle physique
(éléments finis, neige, modes, rupture). Chaque zone peut être un lattice imprimé (6 polymères) ou un bois plein
(3 essences). Le plan livré contient {len(load_default())} points.
""")
c1, c2, c3 = st.columns([1, 1, 2])
n_new = c1.number_input("Nombre de points à générer", 50, 3000, 200, 50)
if c2.button("Générer un nouveau plan", help="Remplace le plan courant ; ≈ 20 à 50 ms par point."):
    bar = st.progress(0.0, "Évaluation par le modèle physique…")
    t = time.time()
    st.session_state.doe = run_doe(space, lhs(space, int(n_new), seed=int(time.time()) % 10000), base, db,
                                   progress=lambda f: bar.progress(f))
    st.session_state.t_phys = (time.time() - t) / n_new
    st.session_state.pop("cv", None)
    st.rerun()
up = c3.file_uploader("…ou importer un plan d'expériences (CSV)", type="csv")
if up is not None:
    st.session_state.doe = pd.read_csv(up)
    st.session_state.pop("cv", None)
doe = st.session_state.doe
adm = ((doe["sf_min"] >= base.sf_req) & (doe["ecart_EI"] <= 0.10) & (doe["fab_violation"] == 0)).sum()
c = st.columns(4)
c[0].metric("Points", len(doe))
c[1].metric("Variables (PA)", space.n_var)
c[2].metric("Sorties apprises (PE)", len(TARGETS))
c[3].metric("Points admissibles", int(adm), help="SF ≥ visé, écart EI ≤ 10 %, fabricable")
st.caption("Très peu de points tirés au hasard sont admissibles : l'espace utile est petit. C'est ce qui justifie "
           "un optimiseur, et non un simple tri des essais.")
with st.expander("Distribution des sorties du plan"):
    t = st.selectbox("Sortie", TARGETS, format_func=lambda k: TARGET_LABELS[k])
    st.plotly_chart(px.histogram(doe, x=t, nbins=50, template="plotly_white", height=300), use_container_width=True)
st.download_button("Télécharger le plan (CSV)", doe.to_csv(index=False).encode(), "plan_experiences.csv", "text/csv")

# ------------------------------------------------------------------ 2. Substituts
st.subheader("2. Entraîner et valider les modèles de substitution")
st.markdown("""
Les entrées ne sont pas codées en « one-hot » : chaque zone est décrite par ses **propriétés physiques effectives**
(masse volumique, log Eₓ, log E_z, log G, log τ, η), calculées depuis la base. Ce choix réduit la dimension et
permet au modèle de raisonner sur un matériau ajouté plus tard. La qualité est mesurée en **validation croisée
à 5 plis** : chaque point est prédit par un modèle qui ne l'a jamais vu.
""")
chosen = st.multiselect("Modèles à comparer", list(MODELS), default=list(MODELS))


@st.cache_resource(show_spinner=False)
def run_cv(names: tuple, n: int, h: int):
    U, X, Y = dataset_xy(st.session_state.doe, space, db)
    return {nm: cross_validate(nm, X, Y, TARGETS) for nm in names}


if st.button("Entraîner et valider", type="primary") or "cv" in st.session_state:
    if "cv" not in st.session_state or set(st.session_state.cv) != set(chosen):
        with st.spinner("Validation croisée en cours (de quelques secondes à une minute)…"):
            h = int(pd.util.hash_pandas_object(doe).sum() % 1e9)
            st.session_state.cv = run_cv(tuple(chosen), len(doe), h)
    cv = st.session_state.cv
    tab = pd.DataFrame({nm: r.r2 for nm, r in cv.items()}).T
    tab.columns = [TARGET_LABELS[c].split(" [")[0] for c in tab.columns]
    tab["R² moyen"] = tab.mean(1)
    st.markdown("**Coefficient de détermination R² en validation croisée** (1 = parfait)")
    st.dataframe(tab.style.format("{:.3f}").background_gradient(cmap="Blues", vmin=0.5, vmax=1.0),
                 use_container_width=True)
    t_phys = st.session_state.get("t_phys", 0.03)
    perf = pd.DataFrame({"Modèle": list(cv),
                         "Apprentissage moyen [s]": [r.t_fit for r in cv.values()],
                         "1 000 prédictions [ms]": [1e3 * r.t_pred_1000 for r in cv.values()],
                         "Accélération vs physique": [1000 * t_phys / max(r.t_pred_1000, 1e-6) for r in cv.values()]})
    st.dataframe(perf.style.format({"Apprentissage moyen [s]": "{:.2f}", "1 000 prédictions [ms]": "{:.1f}",
                                    "Accélération vs physique": "×{:.0f}"}), hide_index=True)
    best = tab["R² moyen"].idxmax()
    st.session_state.best_model = best
    st.success(f"Meilleur modèle en moyenne : **{best}** (R² moyen = {tab.loc[best, 'R² moyen']:.3f}). "
               "Il est proposé par défaut pour l'optimisation.")
    sel = st.selectbox("Graphique de parité pour", list(cv), index=list(cv).index(best))
    st.plotly_chart(viz.parity(cv[sel], TARGETS, TARGET_LABELS), use_container_width=True)
    ui.note("Lecture : chaque point est une conception du plan. Sur la diagonale, la prédiction est exacte. "
            "Le coefficient de sécurité et l'écart au profil EI sont les plus difficiles à apprendre : ce sont des "
            "minimums sur le ski, donc des fonctions non lisses (le mode critique change d'une zone à l'autre). "
            "D'où l'étape de vérification par le modèle physique après l'optimisation.")

    # -------------------------------------------------------------- 3. Sobol
    st.subheader("3. Analyse de sensibilité globale (indices de Sobol)")
    st.markdown("Quels PA expliquent la variance d'un PE sur tout le domaine ? L'analyse demande ≈ 10 000 évaluations : "
                "elle n'est faisable qu'avec le substitut.")
    c1, c2 = st.columns(2)
    tgt = c1.selectbox("PE étudié", TARGETS, format_func=lambda k: TARGET_LABELS[k], index=0)
    mdl = c2.selectbox("Substitut utilisé", list(cv), index=list(cv).index(best), key="sob_m")
    if st.button("Calculer les indices de Sobol"):
        with st.spinner("Échantillonnage de Saltelli et analyse…"):
            U, X, Y = dataset_xy(doe, space, db)
            s = Surrogate(mdl, TARGETS).fit(X, Y)
            st.session_state.sobol = (tgt, sobol(s, space, db, tgt, N=512))
    if "sobol" in st.session_state:
        tg, sdf = st.session_state.sobol
        st.plotly_chart(viz.sobol_bars(sdf, f"Sensibilité de « {TARGET_LABELS[tg]} »"), use_container_width=True)
        st.caption("S₁ : effet propre de la variable. Sₜ : effet total, interactions comprises. "
                   "z3 = zone de fixation ; « topo » et « mat » sont les choix de topologie et de matériau.")

    # -------------------------------------------------------------- 4. Essai
    st.subheader("4. Le substitut face au modèle physique, sur la conception courante")
    U, X, Y = dataset_xy(doe, space, db)
    s = Surrogate(best, TARGETS).fit(X, Y)
    u = space.encode(base, base)
    yp = s.predict(space.features(u, db))[0]
    r = evaluate(base, db, light=True)
    rows = []
    for j, t in enumerate(TARGETS):
        if t == "log_sf_min":                  # affiché en coefficient de sécurité, plus parlant
            p_, real, lab = 10 ** yp[j], r["sf_min"], "Coefficient de sécurité minimal [-]"
        else:
            p_, real, lab = yp[j], r[t], TARGET_LABELS[t]
        rows.append([lab, p_, real, 100 * (p_ - real) / (abs(real) + 1e-9)])
    st.dataframe(pd.DataFrame(rows, columns=["PE", "substitut", "modèle physique", "écart [%]"])
                 .style.format({"substitut": "{:.4g}", "modèle physique": "{:.4g}", "écart [%]": "{:+.1f}"}),
                 hide_index=True, use_container_width=True)
else:
    st.info("Cliquez sur « Entraîner et valider » pour lancer la validation croisée.")
