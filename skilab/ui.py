"""Aides communes à toutes les pages Streamlit (état de session, éditeur de conception)."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from .database import Database
from .design import Design, Zone
from .evaluate import evaluate


def db() -> Database:
    if "db" not in st.session_state:
        st.session_state.db = Database.load()
    return st.session_state.db


ETUDE = Path(__file__).resolve().parent.parent / "data" / "etude_optimisation.json"


def presets() -> dict:
    """Conceptions prêtes à charger : point de départ naïf, série, et résultats de l'étude."""
    from .design import wood_reference
    out = {"Ski lattice naïf (point de départ)": Design(),
           "Ski bois de série (référence)": wood_reference(Design())}
    if ETUDE.exists():
        E = json.loads(ETUDE.read_text())
        for k, lab in (("bois_optimise", "Bois optimisé (étude)"), ("lattice_seul", "Lattice seul optimisé (étude)"),
                       ("hybride", "Hybride bois / lattice optimisé (étude)")):
            if k in E:
                out[lab] = Design.from_dict(E[k]["design"])
    return out


def design() -> Design:
    if "design" not in st.session_state:
        p = presets()
        st.session_state.design = p.get("Hybride bois / lattice optimisé (étude)", Design())
    return st.session_state.design


def set_design(d: Design):
    st.session_state.design = d
    st.session_state.pop("result", None)


def result() -> dict:
    d = design()
    key = json.dumps(d.to_dict(), sort_keys=True) + str(id(db()))
    if st.session_state.get("result_key") != key:
        st.session_state.result = evaluate(d, db())
        st.session_state.result_key = key
    return st.session_state.result


def header(title: str, subtitle: str | None = None):
    st.title(title)
    if subtitle:
        st.caption(subtitle)


def css():
    st.markdown("""
    <style>
      div[data-testid="stMetricValue"] { font-size: 1.55rem; }
      .bloc { background: #F4F7FB; border-left: 4px solid #2E6FBB; padding: .7rem 1rem;
              border-radius: 4px; margin: .4rem 0 1rem 0; }
      .alerte { background: #FDF1F2; border-left: 4px solid #D1495B; padding: .7rem 1rem;
                border-radius: 4px; margin: .4rem 0 1rem 0; }
    </style>""", unsafe_allow_html=True)


def note(text: str, kind: str = "bloc"):
    st.markdown(f'<div class="{kind}">{text}</div>', unsafe_allow_html=True)


# ------------------------------------------------------------- éditeur de zones
def zones_editor(d: Design, key: str = "zones_editor") -> list[Zone]:
    base = db()
    lat_ids = base.lattice_ids()
    mat_ids = base.core_materials() + base.woods()
    lat_lab = {i: base.label("lat", i) for i in lat_ids}
    mat_lab = {i: base.label("mat", i) for i in mat_ids}
    df = pd.DataFrame([{
        "Zone": z.name, "Début (% L)": round(100 * z.x0, 1), "Fin (% L)": round(100 * z.x1, 1),
        "Topologie": lat_lab[z.topo], "Matériau": mat_lab[z.mat], "ρ̄": z.rho,
        "Cellule [mm] (0 = auto)": z.cell} for z in d.zones])
    ed = st.data_editor(
        df, key=key, hide_index=True, use_container_width=True, num_rows="fixed",
        column_config={
            "Zone": st.column_config.TextColumn(disabled=True),
            "Début (% L)": st.column_config.NumberColumn(min_value=0.0, max_value=100.0, step=0.5, disabled=True),
            "Fin (% L)": st.column_config.NumberColumn(min_value=0.0, max_value=100.0, step=0.5),
            "Topologie": st.column_config.SelectboxColumn(options=list(lat_lab.values()), required=True),
            "Matériau": st.column_config.SelectboxColumn(options=list(mat_lab.values()), required=True),
            "ρ̄": st.column_config.NumberColumn(min_value=0.05, max_value=1.0, step=0.01, format="%.2f"),
            "Cellule [mm] (0 = auto)": st.column_config.NumberColumn(min_value=0.0, max_value=20.0, step=0.5),
        })
    inv_lat = {v: k for k, v in lat_lab.items()}
    inv_mat = {v: k for k, v in mat_lab.items()}
    zones = []
    prev = 0.0
    for i, r in ed.iterrows():
        x1 = 1.0 if i == len(ed) - 1 else max(prev + 0.02, min(float(r["Fin (% L)"]) / 100, 0.98))
        topo = inv_lat[r["Topologie"]]
        zones.append(Zone(r["Zone"], prev, x1, topo, inv_mat[r["Matériau"]],
                          1.0 if topo == "plein" else float(r["ρ̄"]), float(r["Cellule [mm] (0 = auto)"])))
        prev = x1
    return zones


def design_download(d: Design, label="Télécharger la conception (JSON)"):
    st.download_button(label, json.dumps(d.to_dict(), indent=2, ensure_ascii=False),
                       file_name="conception_ski.json", mime="application/json")


def design_upload():
    f = st.file_uploader("Charger une conception (JSON)", type="json")
    if f is not None:
        try:
            set_design(Design.from_dict(json.load(f)))
            st.success("Conception chargée.")
        except Exception as e:  # noqa: BLE001
            st.error(f"Fichier invalide : {e}")
