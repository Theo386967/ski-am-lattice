"""Noyau de ski imprimé et segmenté en lattice : conception optimisée avec l'IA.

Projet GM5 INSA Strasbourg, « Optimisation de la conception avec l'IA ».
Lancer : streamlit run app.py
"""
import streamlit as st

st.set_page_config(page_title="Ski lattice · IA", page_icon="🎿", layout="wide")

from skilab import ui  # noqa: E402

ui.css()
ui.db()
ui.design()

pages = {
    "Projet": [
        st.Page("vues/accueil.py", title="Accueil et démarche", icon="🏠", default=True),
        st.Page("vues/comprendre.py", title="Comprendre le sandwich", icon="📘"),
    ],
    "Conception": [
        st.Page("vues/conception.py", title="Conception et simulation", icon="🎿"),
        st.Page("vues/bases.py", title="Bases de données", icon="🗂️"),
    ],
    "Intelligence artificielle": [
        st.Page("vues/ia_substituts.py", title="Plan d'expériences et substituts", icon="🧠"),
        st.Page("vues/optimisation.py", title="Optimisation multi-objectif", icon="🎯"),
        st.Page("vues/calibrage.py", title="Calibrage par les essais", icon="🧪"),
    ],
    "Fabrication et validation": [
        st.Page("vues/fabrication.py", title="Segmentation et STL", icon="🖨️"),
        st.Page("vues/validation.py", title="Validation, hypothèses, sources", icon="✅"),
    ],
}
st.navigation(pages).run()

with st.sidebar:
    st.markdown("---")
    st.caption("Projet GM5 · INSA Strasbourg · Optimisation de la conception avec l'IA")
