import numpy as np, pandas as pd, streamlit as st
import plotly.graph_objects as go
from models.beam import bending
from models.torsion import torsion, shear_modulus
from models.optimize import optimize
from models.calibration import calibrate_db
from models.stl_export import build_mesh, to_stl_ascii, mesh_volume
from models.viz import flexion_profile, flexion_3d, top_view, curve_figures

st.set_page_config(page_title="Ski AM - lattice", layout="wide")
mat = pd.read_csv("data/materials.csv")
if "lat" not in st.session_state:
    st.session_state.lat = pd.read_csv("data/lattice_db.csv")
lat = st.session_state.lat
LT = lat.set_index("topologie")

st.title("Faisabilite d'un noyau de ski imprime en lattice / TPMS")
st.caption("Modele pedagogique : poutre sandwich + Gibson-Ashby E/Es = C*rho^n. A calibrer par essais.")

with st.sidebar:
    st.header("Parametres d'action (PA)")
    L = st.slider("Longueur (mm)", 1500, 1900, 1700); b = st.slider("Largeur (mm)", 60, 110, 70)
    hc = st.slider("Epaisseur noyau (mm)", 6.0, 16.0, 10.0); tf = st.slider("Epaisseur peau (mm)", 0.5, 2.0, 1.0)
    skin = st.selectbox("Peau", ["Epoxy/verre 0-90", "Epoxy/carbone 0-90"])
    core = st.selectbox("Materiau du noyau", mat[mat.famille == "polymere"].materiau)
    gfac = st.slider("Facteur G (plis +-45 : >1)", 1.0, 4.0, 1.0)
    shape = st.radio("Forme des spatules (esthetique)", ["Spatule simple", "Double spatule (twin tip)"],
                     help="Ne change pas les calculs de flexion, torsion ou masse : seulement l'aspect du ski.")
    double = shape.startswith("Double")
    nz = st.slider("Nombre de zones", 2, 6, 3)
    zones_ui = []
    for i in range(nz):
        c1, c2 = st.columns(2)
        t = c1.selectbox(f"Z{i+1} topologie", lat.topologie, key=f"t{i}")
        r = c2.slider(f"Z{i+1} densite", 0.05, 0.6, 0.2, key=f"r{i}")
        zones_ui.append((t, r))
    F = st.number_input("Charge flexion 3 points (N)", 10, 1000, 100)
    torque = st.number_input("Couple de torsion (N.mm)", 100, 100000, 1000)

sk = mat[mat.materiau == skin].iloc[0]; cr = mat[mat.materiau == core].iloc[0]
Ef, rf, Es, rs = float(sk.E_MPa), float(sk.densite_g_cm3), float(cr.E_MPa), float(cr.densite_g_cm3)
Gf = shear_modulus(Ef, factor=gfac)
zones = [(LT.loc[t, "C_ashby"], LT.loc[t, "n_ashby"], r) for t, r in zones_ui]
res = bending(zones, L, b, hc, tf, Ef, rf, Es, rs, F)
tor = torsion(L, b, hc, tf, Gf, torque)

tab0, tab1, tab2, tab3, tab4, tab5 = st.tabs(["Guide des donnees", "Simulation", "Optimisation", "Calibrage", "Modele 3D / STL", "Bases de donnees"])

with tab0:
    st.subheader("A quoi servent les donnees saisies ?")
    st.info("Pour comprendre pourquoi un ski est un sandwich, ouvrez la page « Comprendre le sandwich » dans le menu de gauche.")
    st.markdown("""
**Idee generale** : on remplace le noyau (bois ou mousse) d'un ski par une structure lattice imprimee en 3D. On decoupe le ski en **zones** (spatule, patin, talon...). Chaque zone recoit un type de lattice et une densite. L'appli calcule ensuite comment le ski plie, ce qu'il pese et comment il se tord.

**Parametres d'action (PA) : ce que vous choisissez (barre laterale)**

| Donnee | Signification | Effet |
|---|---|---|
| Longueur, largeur | Dimensions du ski (mm) | Plus long = plus souple et plus lourd |
| Epaisseur du noyau | Hauteur de lattice entre les deux peaux (mm) | Eloigne les peaux l'une de l'autre : la rigidite en flexion augmente a peu pres comme le carre de cette distance, pour un surpoids modeste (voir la page « Comprendre le sandwich ») |
| Epaisseur de peau | Epaisseur des couches composites dessus et dessous (mm) | Les peaux portent l'essentiel de la flexion et de la torsion |
| Peau | Materiau des peaux (verre ou carbone) | Le carbone est plus rigide et plus cher |
| Materiau du noyau | Polymere imprime (PA12, PA12-CF, PA12-GF) | Module d'Young Es et densite du materiau plein |
| Facteur G | Rigidite en cisaillement des peaux | Plis a +-45 degres : G plus grand, torsion plus faible |
| Forme des spatules | Spatule simple ou double spatule (twin tip) | Esthetique seulement : aucun effet sur les calculs |
| Nombre de zones | Decoupage du noyau en segments (segmentation) | Plus de zones = rigidite plus finement reglable |
| Topologie (par zone) | Type de cellule : gyroide, Schwarz-P, BCC, octet-truss... | Donne les coefficients C et n de la loi de Gibson-Ashby |
| Densite (par zone) | Part de matiere dans le lattice (0,05 a 0,6) | Plus dense = plus rigide et plus lourd |
| Charge F | Force au centre dans l'essai de flexion 3 points (N) | Plus de charge = plus de fleche |
| Couple de torsion | Moment applique pour l'essai de torsion (N.mm) | Plus de couple = plus d'angle |

**Parametres d'evaluation (PE) : ce que l'appli calcule** : masse (g), fleche maximale (mm), contrainte maximale dans la peau (MPa), rigidite EI (N.mm2) et angle de torsion (degres).

**La loi de base** : le module du lattice vaut E = Es x C x densite^n. C et n dependent de la topologie, ce sont les valeurs que l'onglet Calibrage ajuste avec de vrais essais.

**Les trois onglets d'analyse** : Optimisation cherche la masse minimale respectant vos limites de fleche, de contrainte et de torsion. Calibrage corrige C et n avec un CSV d'essais. Modele 3D / STL exporte le noyau en fichier imprimable.

**Attention** : les valeurs des bases de donnees sont indicatives, et le modele est une poutre 1D pedagogique.
""")

with tab1:
    labels = [(t, r) for t, r in zones_ui]
    amp = st.slider("Amplification visuelle de la fleche (dessin uniquement)", 1, 30, 5)
    c = st.columns(5)
    c[0].metric("Masse (g)", f"{res['mass']:.0f}"); c[1].metric("Fleche max (mm)", f"{res['w_max']:.1f}")
    c[2].metric("Contrainte peau (MPa)", f"{res['sigma_skin']:.0f}"); c[3].metric("EI moyen (N.mm2)", f"{res['EI_mean']:.2e}")
    c[4].metric("Torsion (deg)", f"{tor['angle_deg']:.2f}")
    st.plotly_chart(flexion_3d(res, L, b, hc, tf, F, labels, amp=amp, double=double), use_container_width=True)
    st.plotly_chart(flexion_profile(res, L, hc, tf, F, labels, amp=amp, double=double), use_container_width=True)
    st.plotly_chart(top_view(L, b, labels, w_tip=100, w_tail=90, double=double), use_container_width=True)
    f1, f2 = curve_figures(res)
    g1, g2 = st.columns(2)
    g1.plotly_chart(f1, use_container_width=True); g2.plotly_chart(f2, use_container_width=True)
    st.caption("Dessin : epaisseurs exagerees x4, fleche amplifiee, bouts arrondis et spatules relevees pour la lisibilite. Les calculs utilisent les vraies valeurs. Vue 3D : tournez, zoomez, survolez les zones.")

with tab2:
    st.subheader("Minimiser la masse sous contraintes")
    c1, c2, c3 = st.columns(3)
    wm = c1.number_input("Fleche max admissible (mm)", 1.0, 1000.0, 120.0)
    sm = c2.number_input("Contrainte peau max (MPa)", 1.0, 2000.0, 100.0)
    am = c3.number_input("Torsion max (deg)", 0.01, 90.0, 1.0)
    if st.button("Lancer l'optimisation"):
        p = dict(L=L, b=b, hc=hc, tf=tf, Ef=Ef, rf=rf, Es=Es, rs=rs, F=F, torque=torque, G_factor=gfac)
        topos = list(zip(lat.C_ashby, lat.n_ashby))
        with st.spinner("Optimisation (evolution differentielle)..."):
            o = optimize(topos, p, wm, sm, am, nz=nz)
        st.success("Solution admissible" if o["feasible"] else "Aucune solution admissible : relachez une contrainte")
        st.dataframe(pd.DataFrame({"zone": range(1, nz + 1),
                                   "topologie": [lat.topologie.iloc[i] for i in o["topo_idx"]],
                                   "densite": np.round(o["rho"], 3)}))
        r = o["result"]
        st.write(f"Masse {r['mass']:.0f} g | fleche {r['w_max']:.1f} mm | contrainte {r['sigma_skin']:.0f} MPa | torsion {o['torsion']['angle_deg']:.2f} deg")

with tab3:
    st.subheader("Calibrer C et n avec vos essais")
    st.write("CSV avec colonnes : topologie, densite_relative, E_MPa (au moins 2 essais par topologie). Exemple dans data/essais_exemple.csv (valeurs fictives).")
    up = st.file_uploader("Fichier d'essais", type="csv")
    if up is not None:
        try:
            new, rep = calibrate_db(lat, pd.read_csv(up), Es)
            st.dataframe(rep)
            if st.button("Appliquer au modele"):
                st.session_state.lat = new; st.rerun()
        except Exception as e:
            st.error(str(e))
    st.download_button("Telecharger la base courante", lat.to_csv(index=False), "lattice_db_calibree.csv")

with tab4:
    st.subheader("Noyau 3D")
    c1, c2, c3, c4 = st.columns(4)
    wt = c1.slider("Largeur spatule", 70, 140, 100); ww = c2.slider("Largeur patin", 55, 120, int(b))
    wa = c3.slider("Largeur talon", 60, 130, 90); cam = c4.slider("Cambre (mm)", 0, 20, 8)
    tris = build_mesh(L, hc, wt, ww, wa, nx=80, ny=10, camber=cam, double=double)
    fig = go.Figure(go.Mesh3d(x=tris[:, :, 0].ravel(), y=tris[:, :, 1].ravel(), z=tris[:, :, 2].ravel(),
                              i=np.arange(0, len(tris) * 3, 3), j=np.arange(1, len(tris) * 3, 3),
                              k=np.arange(2, len(tris) * 3, 3), color="lightsteelblue", opacity=0.9))
    fig.update_layout(scene=dict(aspectmode="data"))
    st.plotly_chart(fig, use_container_width=True)
    st.write(f"Volume enveloppe : {mesh_volume(tris)/1000:.0f} cm3. Le STL est le volume plein ; le lattice se genere ensuite dans un logiciel dedie (nTop, Fusion, Materialise) a la densite par zone calculee ici.")
    st.download_button("Telecharger le STL", to_stl_ascii(tris), "noyau_ski.stl", mime="model/stl")

with tab5:
    st.dataframe(lat); st.dataframe(mat)
