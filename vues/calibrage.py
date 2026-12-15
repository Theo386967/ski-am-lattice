import pandas as pd
import streamlit as st

from skilab import ui, viz
from skilab.calibration import fit, synthetic_tests
from skilab.coupon import coupon_mesh, stl_bytes
from skilab.database import Database

ui.header("Calibrage par les essais",
          "Imprimer des éprouvettes, les écraser, et recaler les lois de Gibson-Ashby de la base.")
db = ui.db()

st.subheader("1. Générer l'éprouvette à imprimer (STL réel du lattice)")
c1, c2, c3, c4 = st.columns(4)
topo = c1.selectbox("Topologie", db.lattice_ids(include_solid=False), format_func=lambda i: db.label("lat", i))
rho = c2.slider("Densité relative visée", 0.10, 0.60, 0.30, 0.01)
cell = c3.number_input("Cellule [mm]", 3.0, 20.0, 8.0, 0.5)
ncell = c4.number_input("Cellules par côté", 2, 6, 4)
plates = st.checkbox("Ajouter des plateaux d'appui (haut et bas)", value=False)
if st.button("Générer l'éprouvette"):
    with st.spinner("Champ implicite, recherche de l'iso-valeur, marching cubes…"):
        V, F, rr, t = coupon_mesh(topo, rho, cell, int(ncell), res=16, plates=plates)
        Vp, Fp, _, _ = coupon_mesh(topo, rho, cell, int(ncell), res=9, plates=plates)   # aperçu allégé
        st.session_state.coupon = (V, F, rr, topo, rho, cell, int(ncell), Vp, Fp)
if "coupon" in st.session_state:
    V, F, rr, tp, rh, ce, nc, Vp, Fp = st.session_state.coupon
    st.plotly_chart(viz.coupon_fig(Vp, Fp), use_container_width=True)
    c = st.columns(4)
    c[0].metric("Densité obtenue (voxels)", f"{rr:.3f}", f"visée {rh:.2f}", delta_color="off", delta_arrow="off")
    c[1].metric("Arête du cube", f"{ce*nc:.0f} mm")
    c[2].metric("Triangles", f"{len(F):,}".replace(",", " "))
    from skilab.lattice import wall_thickness
    c[3].metric("Paroi estimée", f"{wall_thickness(db, tp, rh, ce):.2f} mm")
    st.download_button("Télécharger le STL de l'éprouvette", stl_bytes(V, F),
                       file_name=f"eprouvette_{tp}_{int(100*rh)}.stl", mime="model/stl")
    st.caption("Essai conseillé : compression quasi statique entre plateaux (méthode de l'ISO 13314 pour les métaux "
               "poreux, transposable aux polymères), au moins 3 densités et 3 répétitions par densité.")

st.subheader("2. Importer les essais")
st.markdown("Colonnes attendues : `topologie`, `materiau`, `rho_rel`, `E_MPa` et/ou `sigma_MPa` (identifiants de la base).")
c1, c2 = st.columns([2, 1])
up = c1.file_uploader("Fichier d'essais (CSV)", type="csv")
if c2.button("Utiliser le jeu d'essais de démonstration"):
    st.session_state.tests = synthetic_tests()
if up is not None:
    st.session_state.tests = pd.read_csv(up)
if "tests" not in st.session_state:
    st.info("Importez vos essais, ou chargez le jeu de démonstration.")
    st.stop()
tests = st.session_state.tests
if "source" in tests and tests["source"].astype(str).str.contains("SYNTH").any():
    ui.note("⚠️ Jeu de <b>démonstration synthétique</b> : ces valeurs ont été générées pour illustrer la méthode, "
            "ce ne sont pas des mesures. Remplacez-les par vos propres essais.", "alerte")
st.dataframe(tests, hide_index=True, use_container_width=True, height=220)

st.subheader("3. Calibrer la loi P* / Ps = C · ρ̄ⁿ")
pairs = tests[["topologie", "materiau"]].drop_duplicates().values.tolist()
c1, c2 = st.columns(2)
pair = c1.selectbox("Couple topologie / matériau", pairs,
                    format_func=lambda p: f"{db.label('lat', p[0])} · {db.label('mat', p[1])}")
prop = c2.radio("Propriété", ["E", "sigma"], format_func=lambda p: "Module E" if p == "E" else "Résistance σ_z",
                horizontal=True)
try:
    res = fit(tests, prop, db, pair[0], pair[1])
except ValueError as e:
    st.error(str(e))
    st.stop()
st.plotly_chart(viz.calibration_plot(res, "E" if prop == "E" else "σ_z", None), use_container_width=True)
tab = pd.DataFrame({
    "": ["Base (littérature)", "Moindres carrés", "Bayésien"],
    "C": [res["C_db"], res["C"], res["C_bayes"]],
    "n": [res["n_db"], res["n_exp"], res["n_bayes"]],
    "IC 95 % sur n": ["—", f"[{res['ci_n'][0]:.2f} ; {res['ci_n'][1]:.2f}]",
                      f"± {1.96*res['sd_n_bayes']:.2f}"],
})
st.dataframe(tab.style.format({"C": "{:.3f}", "n": "{:.3f}"}), hide_index=True)
st.caption(f"{res['n']} essais, R² (log-log) = {res['r2']:.3f}. La régression bayésienne donne une loi a posteriori "
           "sur les paramètres : avec peu d'essais, l'intervalle est large et le signale honnêtement.")
if st.button("Appliquer la loi calibrée à la base (session)", type="primary"):
    lat = db.lattices.copy()
    m = lat["id"] == pair[0]
    lat.loc[m, res["col_C"]] = res["C_bayes"]
    lat.loc[m, res["col_n"]] = res["n_bayes"]
    if prop == "E":       # même loi pour E_z si la topologie est isotrope
        if res["col_C"] == "C_Ex" and pair[0] != "nid_abeille":
            lat.loc[m, "C_Ez"] = res["C_bayes"]
            lat.loc[m, "n_Ez"] = res["n_bayes"]
    lat.loc[m, "source"] = lat.loc[m, "source"].astype(str) + " ; recalé sur essais"
    st.session_state.db = Database(db.materials, lat, db.machines)
    st.session_state.pop("result", None)
    st.success("Base mise à jour. Les pages Conception et Optimisation utilisent maintenant la loi calibrée. "
               "Pour l'IA, régénérez le plan d'expériences (les anciens points ont été calculés avec l'ancienne loi).")
