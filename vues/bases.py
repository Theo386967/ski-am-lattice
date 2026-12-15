import pandas as pd
import streamlit as st

from skilab import ui, viz
from skilab.database import Database

ui.header("Bases de données", "Matériaux, topologies de lattice (lois de Gibson-Ashby) et machines d'impression.")
db = ui.db()

ui.note("Les valeurs marquées « ordre de grandeur » sont indicatives. Les fiches matière citées sont les sources "
        "des valeurs des polymères. Les coefficients C et n des lattices viennent de la littérature et "
        "<b>doivent être calibrés sur vos propres éprouvettes</b> (page « Calibrage par les essais »).")

mat = st.selectbox("Matériau de la carte d'Ashby", db.core_materials(), format_func=lambda i: db.label("mat", i))
st.plotly_chart(viz.ashby(db, mat), use_container_width=True)
st.caption("À masse volumique égale, les bois (losanges) restent nettement devant les lattices polymères, en module "
           "longitudinal comme en cisaillement. Le lattice a d'autres atouts : une densité réglable zone par zone, "
           "des densités très faibles là où le noyau travaille peu, et une forme imprimée sans outillage. "
           "L'optimisation dit si ces atouts suffisent.")

tabs = st.tabs(["Matériaux", "Topologies de lattice", "Machines"])
for tab, attr, name in zip(tabs, ("materials", "lattices", "machines"), ("materials.csv", "lattices.csv", "machines.csv")):
    with tab:
        df = getattr(db, attr)
        ed = st.data_editor(df, key=f"ed_{attr}", num_rows="dynamic", use_container_width=True, hide_index=True)
        c1, c2, c3 = st.columns(3)
        if c1.button("Appliquer les modifications", key=f"ap_{attr}"):
            tables = {"materials": db.materials, "lattices": db.lattices, "machines": db.machines}
            tables[attr] = ed.copy()
            st.session_state.db = Database(**tables)
            st.session_state.pop("result", None)
            st.success("Base mise à jour pour cette session.")
            st.rerun()
        c2.download_button("Télécharger le CSV", df.to_csv(index=False).encode("utf-8"), file_name=name,
                           mime="text/csv", key=f"dl_{attr}")
        up = c3.file_uploader("Remplacer par un CSV", type="csv", key=f"up_{attr}")
        if up is not None:
            new = pd.read_csv(up)
            if set(df.columns) <= set(new.columns):
                tables = {"materials": db.materials, "lattices": db.lattices, "machines": db.machines}
                tables[attr] = new[df.columns]
                st.session_state.db = Database(**tables)
                st.session_state.pop("result", None)
                st.success(f"{len(new)} lignes importées.")
            else:
                st.error(f"Colonnes attendues : {', '.join(df.columns)}")

st.markdown("""
**Unités** : ρ en kg/m³ ; E, G, σ, τ en MPa ; η facteur de perte (sans unité) ; volumes machines en mm.
**Lois de Gibson-Ashby** : P*/Ps = C · ρ̄ⁿ pour Eₓ, E_z, G_xz, σ_z (écrasement) et τ_xz (cisaillement).
**Géométrie** : `k_geom` relie paroi et cellule (surface spécifique des TPMS, longueur de barres par cellule, etc.).
""")
