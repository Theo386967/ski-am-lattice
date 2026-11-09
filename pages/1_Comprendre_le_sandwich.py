import numpy as np, pandas as pd, streamlit as st
import plotly.graph_objects as go

st.set_page_config(page_title="Comprendre le sandwich", layout="wide")
mat = pd.read_csv("data/materials.csv"); lat = pd.read_csv("data/lattice_db.csv").set_index("topologie")

st.title("Comprendre le sandwich d'un ski")
st.markdown("""
Un ski n'est pas une planche pleine : c'est un **sandwich** de plusieurs couches collees ensemble a l'epoxy. Chaque couche a un role precis.
Cette page explique pourquoi on le construit ainsi, et pourquoi remplacer le noyau par un lattice imprime en 3D a du sens.
""")

st.header("1. Les couches, de haut en bas")
layers = pd.DataFrame([
    ["Topsheet", "Plastique (nylon...), 1 a 2 mm", "Protege le dessus et porte les graphismes", "Non modelise"],
    ["Peau composite superieure", "Fibre de verre ou de carbone + epoxy", "Travaille en traction/compression : elle fait la rigidite en flexion et en torsion", "Oui : epaisseur de peau, materiau de peau"],
    ["Noyau", "Bois lamelle (frene, peuplier) ou, ici, lattice imprime", "Ecarte les deux peaux, transmet le cisaillement, amortit les vibrations", "Oui : topologie, densite, epaisseur de noyau"],
    ["Peau composite inferieure", "Comme la peau superieure", "Reprend l'effort de l'autre cote de la fibre neutre", "Oui"],
    ["Chants lateraux (sidewalls)", "ABS ou similaire", "Protegent le noyau et transmettent l'effort vers les carres", "Non modelise"],
    ["Base + carres", "Polyethylene (P-Tex) + acier", "Glisse sur la neige, accroche sur la glace", "Non modelise"],
], columns=["Couche", "Materiau typique", "Role", "Dans l'appli ?"])
st.dataframe(layers, use_container_width=True, hide_index=True)
st.caption("Ordre general des couches d'un ski sandwich : noyau bois entre composites, avec topsheet, chants, base et carres.")

st.header("2. Pourquoi un sandwich ? L'idee de la poutre en I")
c1, c2 = st.columns(2)
c1.markdown("""
Quand un ski plie, **le dessus est comprime et le dessous est etire**. Le milieu (la fibre neutre) travaille tres peu.
Les efforts importants sont donc a la peripherie : on met la matiere rigide et resistante (les peaux) **loin du centre**, et une matiere legere au milieu (le noyau) pour les tenir ecartees.
C'est le meme principe qu'une poutre en I : deux semelles et une ame.
""")
c2.markdown("""
- **Peaux** : portent la flexion et la torsion.
- **Noyau** : maintient l'ecart entre les peaux, reprend le **cisaillement** (glissement entre les deux peaux) et evite qu'elles flambent.
- **Resultat** : tres rigide pour un poids faible. Plus les peaux sont eloignees, plus le ski est rigide, pour un surpoids modeste.
""")

st.header("3. Essayez : l'effet de l'epaisseur du noyau")
c1, c2, c3, c4, c5 = st.columns(5)
hc = c1.slider("Epaisseur noyau (mm)", 4.0, 24.0, 10.0)
tf = c2.slider("Epaisseur peau (mm)", 0.3, 3.0, 1.0)
skin = c3.selectbox("Peau", ["Epoxy/verre 0-90", "Epoxy/carbone 0-90"])
topo = c4.selectbox("Lattice", list(lat.index))
rho = c5.slider("Densite relative", 0.05, 0.6, 0.2)
b, L = 70.0, 1700.0
sk = mat[mat.materiau == skin].iloc[0]; core = mat[mat.materiau == "PA12-CF (SLS)"].iloc[0]
Ef, rf, Es, rs = float(sk.E_MPa), float(sk.densite_g_cm3), float(core.E_MPa), float(core.densite_g_cm3)
Ec = Es * lat.loc[topo, "C_ashby"] * rho ** lat.loc[topo, "n_ashby"]


def terms(hc_, tf_):
    own = 2 * Ef * b * tf_ ** 3 / 12
    dist = 2 * Ef * b * tf_ * ((hc_ + tf_) / 2) ** 2
    cor = Ec * b * hc_ ** 3 / 12
    return own, dist, cor


own, dist, cor = terms(hc, tf)
EI = own + dist + cor
EI_stack = Ef * b * (2 * tf) ** 3 / 12
mass = (2 * rf * tf + rho * rs * hc) * b * L * 1e-3
m1, m2, m3, m4 = st.columns(4)
m1.metric("Rigidite EI du sandwich (N.mm2)", f"{EI:.2e}")
m2.metric("Les 2 peaux collees sans noyau", f"{EI_stack:.2e}")
m3.metric("Gain de rigidite grace au noyau", f"x {EI / EI_stack:.0f}")
m4.metric("Masse du ski (g, noyau + peaux)", f"{mass:.0f}")

fig = go.Figure()
y = 0.0
stack = [("Base", 1.5, "#9aa5b1"), ("Peau inferieure", tf, "#1f3a5f"), (f"Noyau lattice ({topo})", hc, "#f4a259"),
         ("Peau superieure", tf, "#1f3a5f"), ("Topsheet", 1.5, "#bc4b51")]
for name, h, col in stack:
    fig.add_shape(type="rect", x0=0, x1=b, y0=y, y1=y + h, fillcolor=col, line=dict(color="#222", width=1))
    fig.add_annotation(x=b + 3, y=y + h / 2, text=f"{name} : {h:g} mm", showarrow=False, xanchor="left")
    y += h
fig.update_xaxes(range=[-5, b + 70], visible=False)
fig.update_yaxes(range=[-2, y + 2], title="mm", scaleanchor=None)
fig.update_layout(title="Coupe du ski a l'echelle (epaisseurs reelles, largeur reduite)", height=380, margin=dict(l=10, r=10, t=50, b=10))
g1, g2 = st.columns([1, 1])
g1.plotly_chart(fig, use_container_width=True)

shares = go.Figure(go.Bar(x=["Inertie propre des peaux", "Peaux eloignees du centre", "Noyau lui-meme"],
                          y=[100 * own / EI, 100 * dist / EI, 100 * cor / EI], marker_color=["#4f6d7a", "#1f3a5f", "#f4a259"]))
shares.update_layout(title="D'ou vient la rigidite ? (% de EI)", yaxis_title="%", height=380, margin=dict(l=10, r=10, t=50, b=10))
g2.plotly_chart(shares, use_container_width=True)

hs = np.linspace(4, 24, 41)
EIs = np.array([sum(terms(h, tf)) for h in hs])
ms = (2 * rf * tf + rho * rs * hs) * b * L * 1e-3
i0 = int(np.argmin(np.abs(hs - 10)))
curve = go.Figure()
curve.add_trace(go.Scatter(x=hs, y=EIs / EIs[i0], name="Rigidite EI (rapport a 10 mm)", line=dict(color="#1f3a5f", width=3)))
curve.add_trace(go.Scatter(x=hs, y=ms / ms[i0], name="Masse (rapport a 10 mm)", line=dict(color="#d62828", width=3, dash="dash")))
curve.update_layout(title="Quand on epaissit le noyau : la rigidite monte beaucoup plus vite que la masse",
                    xaxis_title="epaisseur du noyau (mm)", yaxis_title="rapport a hc = 10 mm", height=360, margin=dict(l=10, r=10, t=50, b=10))
st.plotly_chart(curve, use_container_width=True)
st.info(f"Avec ces reglages, passer le noyau de 10 a 20 mm multiplie la rigidite par {sum(terms(20, tf)) / sum(terms(10, tf)):.1f} "
        f"et la masse par {((2 * rf * tf + rho * rs * 20) / (2 * rf * tf + rho * rs * 10)):.1f}.")
st.markdown("""
**A retenir** : pour des peaux minces, la rigidite augmente a peu pres comme le **carre** de la distance entre les peaux. Un noyau massif seul augmenterait comme le **cube** de son epaisseur, mais ce n'est pas lui qui porte l'essentiel ici. C'est pour cela qu'on peut alleger le noyau (lattice peu dense) sans perdre beaucoup de rigidite en flexion.
""")

st.header("4. Pourquoi un lattice dans le noyau ?")
st.markdown("""
- **Moins de masse** : un lattice de densite 0,2 contient 80 % de vide, donc un noyau bien plus leger que le bois plein.
- **Rigidite reglable par zone** : on peut renforcer le patin et assouplir la spatule en changeant la densite ou la topologie, ce qu'un noyau de bois lamelle fait difficilement.
- **Absorption des chocs** : certaines topologies absorbent bien l'energie (gyroide, par exemple).
- **Le noyau reste utile** : il doit tenir en **cisaillement** et en compression sous le patin. Un lattice trop leger peut s'ecraser ou cisailler avant que les peaux ne cassent. Ce mode de rupture n'est pas encore modelise dans l'appli.
""")

st.header("5. Les limites a garder en tete")
st.markdown("""
- **Collage peau / noyau** : un lattice offre peu de surface de contact. Une plaque pleine fine ou une peau imprimee sur le noyau peut etre necessaire.
- **Cisaillement du noyau** : la formule utilisee ne le calcule pas (poutre sandwich simplifiee).
- **Valeurs indicatives** : les modules des bases de donnees sont des ordres de grandeur, a calibrer par essais.
""")
