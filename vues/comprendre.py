import numpy as np
import plotly.graph_objects as go
import streamlit as st

from skilab import ui, viz
from skilab.lattice import effective

ui.header("Comprendre le sandwich", "Pourquoi le noyau compte, et comment un sandwich casse.")
db = ui.db()

st.markdown("""
### 1. Rigidité : ce sont les peaux qui travaillent
Pour deux peaux d'épaisseur t et de module E_f, séparées de d (distance entre leurs plans moyens),
sur une largeur b :

**EI ≈ E_f · b · t · d² / 2  +  E_c · b · h_c³ / 12**

Le premier terme (les peaux) domine dès que les peaux sont minces : la rigidité croît comme le
**carré** de l'écartement d, pas comme le cube de l'épaisseur totale. Le noyau sert d'abord à tenir
les peaux écartées.

### 2. Cisaillement : le noyau doit le reprendre
Un noyau mou en cisaillement ajoute une flèche de cisaillement (poutre de Timoshenko) :

**δ = F·L³ / (48 EI) + F·L / (4 GA)**  avec  **GA ≈ G_c · b · d² / h_c**
""")

c1, c2, c3 = st.columns(3)
topo = c1.selectbox("Topologie", db.lattice_ids(include_solid=False), format_func=lambda i: db.label("lat", i))
mat = c2.selectbox("Matériau", db.core_materials(), format_func=lambda i: db.label("mat", i))
span = c3.slider("Portée entre appuis [mm]", 300, 1500, 1000, 50) / 1e3
b, tf, hc, Ef = 0.08, 0.001, 0.012, 22e9
d = hc + tf
r = np.linspace(0.08, 0.6, 60)
P = [effective(db, topo, mat, v) for v in r]
EI = np.array([Ef * b * tf * d ** 2 / 2 + p.Ex * b * hc ** 3 / 12 for p in P])
GA = np.array([p.G * b * d ** 2 / hc for p in P])
share = (span / (4 * GA)) / (span ** 3 / (48 * EI) + span / (4 * GA))
fig = go.Figure(go.Scatter(x=r, y=100 * share, line=dict(width=3, color=viz.C_LAT)))
fig.update_layout(title="Part de la flèche due au cisaillement du noyau (flexion 3 points)",
                  xaxis_title="densité relative ρ̄", yaxis_title="part de la flèche [%]", height=360, **viz.LAYOUT)
st.plotly_chart(fig, use_container_width=True)
st.caption("Peaux verre/époxy 1 mm, noyau 12 mm, largeur 80 mm. Un lattice peu dense rend le ski "
           "« mou » sans que EI change : c'est pour cela que le modèle de l'appli est un modèle de Timoshenko.")

st.markdown("""
### 3. Les quatre modes de ruine d'un sandwich
| Mode | Critère | Ce qui le provoque |
|---|---|---|
| Rupture des peaux | σ_f = E_f · κ · z ≥ σ_r | peaux trop minces, Titanal plastifié |
| Plissement des peaux (wrinkling) | σ_f ≥ 0,5 · (E_f · E_c · G_c)^(1/3) | noyau trop mou dans l'épaisseur |
| Cisaillement du noyau | τ = V · G_c / (G_b · d) ≥ τ_c* | noyau trop peu dense près des appuis |
| Écrasement du noyau | σ_z = P / (b · l) ≥ σ_c* | charge locale (chaussure, vis) |
""")

st.markdown("#### Carte des modes de ruine (poutre sandwich en flexion 3 points)")
c1, c2 = st.columns(2)
F = c1.slider("Charge F [N]", 200, 4000, 2000, 50)
spanm = c2.slider("Portée [mm]", 200, 1500, 400, 50, key="span2") / 1e3
rho = np.linspace(0.08, 0.6, 120)
tfs = np.linspace(0.3e-3, 2.0e-3, 120)
R, T = np.meshgrid(rho, tfs)
Pp = [effective(db, topo, mat, v) for v in rho]
Ez = np.array([p.Ez for p in Pp])[None, :]
G = np.array([p.G for p in Pp])[None, :]
tau = np.array([p.tau for p in Pp])[None, :]
M = F * spanm / 4
V = F / 2
dd = hc + T
s_face = M / (b * T * dd)
sf_face = 420e6 / s_face
sf_wr = 0.5 * np.cbrt(Ef * Ez * G) / s_face
sf_sh = tau / (V / (b * dd))
stack = np.stack([sf_face, sf_wr, sf_sh])
mode = np.argmin(stack, 0)
sfmin = np.min(stack, 0)
names = ["Rupture des peaux", "Plissement", "Cisaillement du noyau"]
fig = go.Figure(go.Heatmap(x=rho, y=tfs * 1e3, z=mode, colorscale=[[0, "#4C78A8"], [0.5, "#F58518"], [1, "#E45756"]],
                           showscale=False, hovertext=np.array(names)[mode], hoverinfo="text+x+y"))
fig.add_trace(go.Contour(x=rho, y=tfs * 1e3, z=sfmin, contours=dict(start=1, end=1, size=1, coloring="none", showlabels=True),
                         line=dict(color="black", width=3), showscale=False, name="SF = 1"))
for k, n in enumerate(names):
    fig.add_trace(go.Scatter(x=[None], y=[None], mode="markers", marker=dict(size=12, color=["#4C78A8", "#F58518", "#E45756"][k]), name=n))
fig.update_layout(xaxis_title="densité relative du noyau ρ̄", yaxis_title="épaisseur de peau [mm]", height=440, **viz.LAYOUT)
st.plotly_chart(fig, use_container_width=True)
st.caption("Chaque couleur indique le mode qui casse en premier. La ligne noire sépare les conceptions qui tiennent "
           "(au-dessus et à droite) de celles qui cassent. Ce type de carte est classique pour les sandwichs "
           "(Triantafillou et Gibson, 1987).")

st.markdown("""
### 4. Pourquoi segmenter le noyau ?
- **Sous la fixation** : effort tranchant et moment maximaux, vis à ancrer → zone dense.
- **Avant et arrière** : on peut alléger, la contrainte baisse vers les extrémités.
- **Spatule et talon** : le noyau ne fait que 2 à 3 mm. Une cellule lattice n'y entre pas (paroi mini 0,8 mm en SLS) : il faut une zone pleine, ou un autre matériau.
- **Machines** : un noyau de 1,75 m ne tient dans aucune machine SLS. Il faut le découper en tronçons collés, avec des jonctions hors de la zone de fixation.
""")
