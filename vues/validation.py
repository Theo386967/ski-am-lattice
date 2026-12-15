import numpy as np
import pandas as pd
import streamlit as st
from scipy.linalg import solve

from skilab import ui
from skilab.design import Design, wood_reference
from skilab.evaluate import evaluate
from skilab.fem import BeamModel, Mesh

ui.header("Validation, hypothèses, sources", "Ce que le modèle sait faire, ce qu'il ne sait pas faire, et d'où viennent les chiffres.")
db = ui.db()

st.subheader("1. Vérification du solveur contre des solutions analytiques")
L, EI, GA, GJ, MU = 1.5, 400.0, 2.0e4, 200.0, 1.2
m = Mesh.uniform(L, 80)
o = np.ones(80)
b = BeamModel(m, EI * o, GA * o, GJ * o, MU * o, 0 * o, 1e-4 * o)
rows = []
f = np.zeros(b.ndof)
f[-2] = 100
fr = np.arange(2, b.ndof)
u = np.zeros(b.ndof)
u[fr] = solve(b.K[np.ix_(fr, fr)], f[fr])
rows.append(["Console de Timoshenko : flèche [mm]", 1e3 * (100 * L ** 3 / (3 * EI) + 100 * L / GA), 1e3 * u[-2]])
r3 = b.three_point(0, L, L / 2, 500)
rows.append(["Flexion 3 points : flèche [mm]", 1e3 * (500 * L ** 3 / (48 * EI) + 500 * L / (4 * GA)), 1e3 * r3["delta"]])
b2 = BeamModel(m, EI * o, 1e12 * o, GJ * o, MU * o, 0 * o, 1e-4 * o)
rows.append(["Libre-libre : 1re fréquence [Hz]", 22.373 / (2 * np.pi * L ** 2) * np.sqrt(EI / MU), b2.modes_bending(1)["f"][0]])
rows.append(["Torsion : angle [rad]", 10 * L / GJ, b.torsion(0, L, 10)["angle"]])
res = evaluate(Design(), db)
s = res["_profils"]["snow"]
rows.append(["Ski sur neige : Σ réactions = charge [N]", s["P"], s["R"].sum()])
df = pd.DataFrame(rows, columns=["Cas test", "solution analytique", "modèle EF"])
df["écart [%]"] = 100 * (df["modèle EF"] - df["solution analytique"]) / df["solution analytique"]
st.dataframe(df.style.format({"solution analytique": "{:.5g}", "modèle EF": "{:.5g}", "écart [%]": "{:+.4f}"}),
             hide_index=True, use_container_width=True)
st.caption("Ces cas sont aussi des tests automatiques (pytest, dossier tests/).")

st.subheader("2. Plausibilité du ski bois de référence")
rr = evaluate(wood_reference(Design()), db, with_reference=False, light=True)
st.dataframe(pd.DataFrame([
    ["Masse d'un ski (175 cm, all-mountain, Titanal)", f"{rr['masse_g']:.0f} g", "≈ 1 600 à 2 200 g pour cette catégorie"],
    ["Rayon de cote", f"{rr['rayon_cote']:.1f} m", "13 à 20 m pour un ski all-mountain"],
    ["1re fréquence de flexion libre-libre", f"{rr['f1']:.1f} Hz", "quelques dizaines de Hz : ordre de grandeur des mesures publiées"],
    ["Raideur 3 points entre points de contact", f"{rr['k_flexion']:.1f} N/mm", "mesure de type ASTM (charge au centre, appuis aux contacts)"],
], columns=["Grandeur", "modèle", "repère"]), hide_index=True, use_container_width=True)

st.subheader("3. Hypothèses et limites assumées")
st.markdown("""
- **Poutre 1D** (Timoshenko) à propriétés variables : pas d'effets de bord transverses, pas de couplage flexion-torsion.
- **Homogénéisation** du lattice par les lois de Gibson-Ashby : valable si la cellule est petite devant l'épaisseur
  (l'appli exige au moins une cellule dans l'épaisseur, c'est un minimum).
- **Coefficients C et n** issus de la littérature : ordres de grandeur à calibrer sur éprouvettes imprimées.
- **Anisotropie d'impression** ignorée, sauf le PA12-CF (valeur médiane prudente retenue).
- **Amortissement** : facteur de perte du lattice = celui du matériau (linéaire, un seul matériau).
- **Cas de charge** : A, ski sur neige (fondation de Winkler unilatérale, facteur dynamique) ; B, ski en pont entre
  les points de contact sous n × poids. Pas de fatigue, pas de choc, pas de prise de carre en virage.
- **Ancrage des vis** : règle de densité minimale sous la fixation, non modélisée mécaniquement.
- **Jonctions** des tronçons supposées parfaites (peaux continues par-dessus).
- **Substituts** : valables dans le domaine du plan d'expériences seulement ; toute solution est revérifiée par le modèle physique.
""")

st.subheader("4. Sources")
st.markdown("""
- L. J. Gibson, M. F. Ashby, *Cellular Solids: Structure and Properties*, 2e éd., Cambridge University Press, 1997.
- O. Al-Ketan, R. K. Abu Al-Rub, « Multifunctional mechanical metamaterials based on triply periodic minimal surface lattices », *Advanced Engineering Materials*, 2019.
- I. Maskery et al., « Insights into the mechanical properties of several triply periodic minimal surface lattice structures made by polymer additive manufacturing », *Polymer*, 2018.
- V. S. Deshpande, N. A. Fleck, M. F. Ashby, « Effective properties of the octet-truss lattice material », *J. Mech. Phys. Solids*, 2001.
- T. C. Triantafillou, L. J. Gibson, « Failure mode maps for foam core sandwich beams », *Materials Science and Engineering*, 1987.
- J. Truong, A. Lussier Desbiens, « Evaluating the directional stability of alpine skis through the simulation of ski deformation during a steady-state turn », *Proceedings*, 2018.
- J. Truong, C. Brousseau, A. Lussier Desbiens, « A method for measuring the bending and torsional stiffness distributions of alpine skis », *Procedia Engineering*, 2016.
- Fiches matière : EOS PA 2200, PA 1101, CarbonMide ; HP 3D High Reusability PA 12 ; BASF Ultrasint TPU01 ; Polymaker PolyMide PA12-CF.
- USDA Forest Products Laboratory, *Wood Handbook* (propriétés des bois).
- K. Deb et al., « A fast and elitist multiobjective genetic algorithm: NSGA-II », *IEEE Trans. Evol. Comput.*, 2002 (implémentation NumPy de l’appli, skilab/nsga2.py).
- I. M. Sobol, 2001 ; A. Saltelli, 2002 ; bibliothèque SALib.
""")
