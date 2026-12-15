import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from skilab import ui, viz
from skilab.fabrication import core_segments_zip, max_length, segment_core
from skilab.section import section

ui.header("Segmentation et STL", "Découper le noyau selon la machine et exporter les tronçons.")
db = ui.db()
d = ui.design()
r = ui.result()

if not r["_fab"]["printed"]:
    st.info("La conception courante a un noyau bois : rien à imprimer. Choisissez des matériaux imprimables "
            "dans la page Conception.")
    st.stop()

orient = st.radio("Orientation des tronçons dans la machine", ["3d", "xy"], horizontal=True,
                  format_func=lambda o: "diagonale 3D du volume (le plus long)" if o == "3d"
                  else "à plat, diagonale du plateau (moins d'escaliers sur les faces)")
sn = section(d, db, r["_profils"]["x"])
seg = segment_core(d, db, sn, orient)

c = st.columns(4)
c[0].metric("Tronçons", len(seg["segments"]))
c[1].metric("Jonctions collées", seg["n_jonctions"])
c[2].metric("Longueur maxi par tronçon", f"{seg['L_max_mm']:.0f} mm")
c[3].metric("Matériaux / machines", f"{seg['n_materiaux']} / {seg['machine']}")
for a in seg["alertes"]:
    st.error(a)
for a, b in seg["deplacees"]:
    st.info(f"Jonction déplacée de {a*1e3:.0f} mm à {b*1e3:.0f} mm pour sortir de la zone de fixation.")

fig = go.Figure()
for s in seg["segments"]:
    fig.add_trace(go.Bar(x=[s["longueur_mm"]], y=["noyau"], base=[s["debut_mm"]], orientation="h",
                         name=f"tronçon {s['n']} ({s['longueur_mm']:.0f} mm)", text=f"{s['n']}",
                         marker_line=dict(color="white", width=2)))
g = d.geom
fig.add_vrect(x0=(g.x_boot - d.load.boot_len / 2) * 1e3, x1=(g.x_boot + d.load.boot_len / 2) * 1e3,
              fillcolor="#D1495B", opacity=0.15, line_width=0, annotation_text="fixation")
fig.update_layout(barmode="stack", height=230, xaxis_title="x [mm]", **viz.LAYOUT)
st.plotly_chart(fig, use_container_width=True)
st.dataframe(pd.DataFrame(seg["segments"]).style.format(precision=1), hide_index=True, use_container_width=True)

st.markdown("""
**Règles appliquées** : une coupure à chaque changement de matériau ; chaque tronçon tient dans la machine
(marge de 20 mm) ; aucune jonction dans la zone de fixation (± 50 mm autour de la chaussure).
**Jonction conseillée** : enture (« finger joint ») ou queue d'aronde, collée époxy, puis laminage des peaux
par-dessus : les peaux continues reprennent la flexion au droit des jonctions.
""")
st.download_button("Télécharger les tronçons (ZIP de STL + LISEZMOI)", core_segments_zip(d, db, sn, seg),
                   file_name="noyau_troncons.zip", mime="application/zip", type="primary")
st.caption("Les STL sont les volumes enveloppes de chaque tronçon (cotes en mm, cambre incluse). Le remplissage "
           "lattice se génère ensuite dans nTop, Fusion ou Materialise avec les topologies et densités du LISEZMOI. "
           "La page « Calibrage par les essais » génère, elle, un vrai lattice pour les éprouvettes.")
