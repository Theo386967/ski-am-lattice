import numpy as np
import pandas as pd
import streamlit as st

from skilab import ui, viz
from skilab.design import Design, Geometry, Layup, LoadCase

ui.header("Conception et simulation",
          "Réglez les paramètres d'action (PA), puis lisez les paramètres d'évaluation (PE), "
          "comparés au même ski avec un noyau bois de série.")

db = ui.db()
d = ui.design()

# ------------------------------------------------------------------ éditeur
with st.expander("① Paramètres d'action (PA) : modifier la conception", expanded=True):
    with st.form("form_design"):
        t1, t2, t3, t4, t5 = st.tabs(["Noyau (zones)", "Empilement", "Géométrie", "Chargement", "Fabrication"])
        with t1:
            st.markdown("Chaque zone du noyau a sa topologie, son matériau et sa densité relative ρ̄. "
                        "La **cellule** vaut par défaut l'épaisseur mini de noyau de la zone (une cellule dans l'épaisseur).")
            zones = ui.zones_editor(d)
        with t2:
            c1, c2, c3 = st.columns(3)
            face_ids = db.face_materials()
            face = c1.selectbox("Peaux composites", face_ids, index=face_ids.index(d.layup.face_mat),
                                format_func=lambda i: db.label("mat", i))
            t_face = c1.slider("Épaisseur de chaque peau [mm]", 0.3, 2.0, d.layup.t_face * 1e3, 0.05)
            t_ti = c2.slider("Titanal, chaque tôle [mm] (0 = sans)", 0.0, 0.8, d.layup.t_titanal * 1e3, 0.05)
            ws = c2.slider("Largeur de chaque chant ABS [mm]", 1.0, 6.0, d.layup.w_sidewall * 1e3, 0.25)
            hc = c3.slider("Épaisseur de noyau sous le pied [mm]", 7.0, 18.0, d.geom.hc_center * 1e3, 0.25)
            hct = c3.slider("Épaisseur de noyau en pointe [mm]", 1.5, 5.0, d.geom.hc_tip * 1e3, 0.1)
        with t3:
            c1, c2, c3 = st.columns(3)
            L = c1.number_input("Longueur [mm]", 1400, 2000, int(d.geom.L * 1e3), 5)
            setback = c1.number_input("Recul du centre chaussure [mm]", -50, 150, int(d.geom.setback * 1e3), 5)
            w_tip = c2.number_input("Largeur spatule [mm]", 90, 160, int(d.geom.w_tip * 1e3))
            w_waist = c2.number_input("Largeur patin [mm]", 60, 130, int(d.geom.w_waist * 1e3))
            w_tail = c2.number_input("Largeur talon [mm]", 80, 150, int(d.geom.w_tail * 1e3))
            camber = c3.number_input("Cambre [mm]", 0.0, 10.0, d.geom.camber * 1e3, 0.5)
            tip_len = c3.number_input("Longueur de spatule (pointe → contact) [mm]", 100, 400, int(d.geom.tip_len * 1e3), 5)
            tip_rise = c3.number_input("Relevé de spatule [mm]", 10, 80, int(d.geom.tip_rise * 1e3))
        with t4:
            c1, c2, c3 = st.columns(3)
            mass = c1.number_input("Masse du skieur [kg]", 40, 130, int(d.load.skier_mass))
            n_dyn = c1.slider("Cas A : facteur dynamique (neige)", 1.0, 5.0, d.load.n_dyn, 0.1)
            n_pont = c2.slider("Cas B : pont, force = n × poids", 0.2, 2.0, d.load.n_pont, 0.05)
            k_snow = c2.select_slider("Raideur de la neige [N/mm³]", [0.02, 0.05, 0.1, 0.2, 0.5, 1.0],
                                      value=min([0.02, 0.05, 0.1, 0.2, 0.5, 1.0], key=lambda v: abs(v - d.load.k_snow / 1e9)))
            sf_req = c3.number_input("Coefficient de sécurité visé", 0.5, 3.0, d.sf_req, 0.1)
            rho_fix = c3.slider("Densité mini sous la fixation (ancrage des vis)", 0.2, 1.0, d.rho_fix_min, 0.05)
        with t5:
            mids = db.machines["id"].tolist()
            mach = st.selectbox("Machine préférée", mids, index=mids.index(d.machine),
                                format_func=lambda i: f"{db.label('mach', i)} ({db.machine(i)['procede']})")
            st.caption("Si un matériau n'est pas imprimable sur cette machine, la première machine compatible de la base est utilisée.")
        ok = st.form_submit_button("Appliquer et recalculer", type="primary")
    if ok:
        nd = d.copy()
        nd.zones = zones
        nd.layup = Layup(**{**d.layup.__dict__, "face_mat": face, "t_face": t_face / 1e3,
                            "t_titanal": t_ti / 1e3, "w_sidewall": ws / 1e3})
        nd.geom = Geometry(**{**d.geom.__dict__, "L": L / 1e3, "setback": setback / 1e3, "w_tip": w_tip / 1e3,
                              "w_waist": w_waist / 1e3, "w_tail": w_tail / 1e3, "camber": camber / 1e3,
                              "tip_len": tip_len / 1e3, "tip_rise": tip_rise / 1e3,
                              "hc_center": hc / 1e3, "hc_tip": hct / 1e3})
        nd.load = LoadCase(**{**d.load.__dict__, "skier_mass": mass, "n_dyn": n_dyn, "n_pont": n_pont,
                              "k_snow": k_snow * 1e9})
        nd.sf_req, nd.rho_fix_min, nd.machine = sf_req, rho_fix, mach
        ui.set_design(nd)
        st.rerun()
    c1, c2, c3 = st.columns([1.3, 1, 2])
    pr = ui.presets()
    choice = c1.selectbox("Conceptions prêtes", list(pr), index=None, placeholder="Charger une conception prête…")
    if choice and c1.button("Charger"):
        ui.set_design(pr[choice])
        st.rerun()
    with c2:
        ui.design_download(d)
    with c3:
        ui.design_upload()

# ------------------------------------------------------------------ résultats
r = ui.result()
ref = r["_ref"]
st.subheader("② Paramètres d'évaluation (PE)")


def met(col, label, val, refv, fmt, better="low", unit=""):
    delta = val - refv
    col.metric(label, f"{val:{fmt}}{unit}", f"{delta:+{fmt}}{unit} vs bois",
               delta_color="inverse" if better == "low" else "normal")


c = st.columns(6)
met(c[0], "Masse du ski", r["masse_g"], ref["masse_g"], ".0f", "low", " g")
met(c[1], "EI sous le pied", r["EI_pied"], ref["EI_pied"], ".0f", "high", " N·m²")
met(c[2], "Raideur 3 points", r["k_flexion"], ref["k_flexion"], ".2f", "high", " N/mm")
met(c[3], "Raideur torsion", r["k_torsion"], ref["k_torsion"], ".2f", "high", " N·m/°")
met(c[4], "1re fréquence", r["f1"], ref["f1"], ".1f", "high", " Hz")
met(c[5], "Amortissement η₁", 100 * r["eta1"], 100 * ref["eta1"], ".2f", "high", " %")
c = st.columns(6)
c[0].metric("Gain de masse", f"{r['gain_masse_g']:.0f} g", f"noyau : {r['masse_noyau_g']:.0f} g", delta_color="off", delta_arrow="off")
c[1].metric("Écart au profil EI(x)", f"{100*r['ecart_EI']:.1f} %", "objectif ≤ 10 %", delta_color="off", delta_arrow="off")
c[2].metric("GJ mini / référence", f"{100*r['ratio_GJ_min']:.0f} %", "objectif ≥ 85 %", delta_color="off", delta_arrow="off")
c[3].metric("Sécurité mini", f"{r['sf_min']:.2f}", f"{r['mode_critique']}, cas {r['cas_critique'][0]}",
            delta_color="off", delta_arrow="off")
c[4].metric("Fabricable ?", "oui" if r["fab_ok"] else "non", f"{r['n_procedes']} procédé(s)", delta_color="off", delta_arrow="off")
seg = r["_segments"]
c[5].metric("Tronçons à imprimer", seg["n_jonctions"] + 1 if seg else "—",
            f"{seg['n_jonctions']} jonction(s)" if seg else "noyau bois", delta_color="off", delta_arrow="off")

checks = [
    ("Sécurité", r["sf_min"] >= d.sf_req, f"SF = {r['sf_min']:.2f} (visé {d.sf_req:.1f}) ; mode : {r['mode_critique']} à x = {1e3*r['x_critique']:.0f} mm"),
    ("Profil de flexion", r["ecart_EI"] <= 0.10, f"écart RMS {100*r['ecart_EI']:.1f} % (≤ 10 %)"),
    ("Torsion", r["ratio_GJ_min"] >= 0.85, f"GJ mini = {100*r['ratio_GJ_min']:.0f} % de la référence (≥ 85 %)"),
    ("Fabrication", r["fab_ok"], "règles machine respectées" if r["fab_ok"] else "voir l'onglet Fabricabilité"),
    ("Ancrage fixation", r["rho_fixation"] >= d.rho_fix_min, f"ρ̄ sous la fixation = {r['rho_fixation']:.2f} (≥ {d.rho_fix_min:.2f})"),
]
cols = st.columns(len(checks))
for col, (name, okk, txt) in zip(cols, checks):
    (col.success if okk else col.error)(f"**{name}** : {txt}")

tabs = st.tabs(["Géométrie et zones", "Rigidités", "Neige et moments", "Vibrations", "Sécurité",
                "Fabricabilité", "Tous les PE"])
with tabs[0]:
    st.plotly_chart(viz.planform(d, r, db), use_container_width=True)
    st.plotly_chart(viz.ski_3d(d, r), use_container_width=True)
    st.caption(f"Rayon de cote calculé : {r['rayon_cote']:.1f} m ; longueur de contact : {d.geom.contact_len*1e3:.0f} mm.")
with tabs[1]:
    st.plotly_chart(viz.stiffness_profiles(d, r), use_container_width=True)
    ui.note("Le lattice participe peu à EI (courbe pointillée) : la rigidité de flexion vient des peaux. "
            "Le noyau sert surtout à <b>écarter les peaux</b> et à <b>reprendre le cisaillement</b>. "
            "Pour retrouver la rigidité du bois, il faut donc épaissir les peaux ou le noyau, ce qui coûte de la masse : c'est le compromis que l'optimisation explore.")
with tabs[2]:
    st.plotly_chart(viz.snow_pressure(d, r), use_container_width=True)
    c1, c2, c3 = st.columns(3)
    c1.metric("Pression linéique max", f"{r['q_max']/1e3:.2f} N/mm", f"bois : {ref['q_max']/1e3:.2f}", delta_color="off", delta_arrow="off")
    c2.metric("Longueur en contact", f"{r['longueur_contact']*1e3:.0f} mm")
    c3.metric("Indice de stabilité", f"{r['stabilite']:.1f} N·m²", f"bois : {ref['stabilite']:.1f}", delta_color="off", delta_arrow="off")
    st.caption("Indice de stabilité : 2e moment de la répartition de pression autour de son centre, "
               "indicateur de stabilité directionnelle proposé par Truong et Lussier Desbiens (2018).")
with tabs[3]:
    st.plotly_chart(viz.modes(r), use_container_width=True)
    st.caption(f"1re torsion : {r['ft1']:.0f} Hz, η = {100*r['eta_t1']:.2f} %. Amortissement calculé par la méthode "
               "de l'énergie de déformation modale : η = Σ ηᵢ Uᵢ / Σ Uᵢ (flexion des couches + cisaillement du noyau et des chants).")
with tabs[4]:
    st.plotly_chart(viz.safety(d, r), use_container_width=True)
    t = pd.DataFrame({"Mode de ruine": ["Rupture des peaux", "Plissement des peaux", "Cisaillement du noyau", "Écrasement du noyau"],
                      "SF mini (cas A et B)": [r["sf_peaux"], r["sf_plissement"], r["sf_cisaillement"], r["sf_ecrasement"]]})
    st.dataframe(t.style.format({"SF mini (cas A et B)": "{:.2f}"}), hide_index=True)
with tabs[5]:
    fz = pd.DataFrame(r["_fab"]["zones"])
    show = fz[["zone", "machine", "cell_mm", "hc_min_mm", "paroi_mm", "pore_mm", "cellules_epaisseur", "ok"]].copy() \
        if "machine" in fz else fz
    show["messages"] = fz["messages"].apply(lambda m: " ; ".join(m))
    st.dataframe(show.rename(columns={"cell_mm": "cellule [mm]", "hc_min_mm": "noyau mini [mm]",
                                      "paroi_mm": "paroi [mm]", "pore_mm": "ouverture [mm]",
                                      "cellules_epaisseur": "cellules dans l'épaisseur"}),
                 hide_index=True, use_container_width=True)
    if seg:
        st.dataframe(pd.DataFrame(seg["segments"]), hide_index=True, use_container_width=True)
with tabs[6]:
    rows = [(k, v, ref.get(k)) for k, v in r.items() if not k.startswith("_")]
    st.dataframe(pd.DataFrame(rows, columns=["PE", "conception", "référence bois"]).astype(str),
                 hide_index=True, use_container_width=True)
