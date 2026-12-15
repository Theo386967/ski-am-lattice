"""Figures Plotly de l'appli."""
from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from .database import Database
from .design import Design

ZONE_COLORS = ["#4C78A8", "#72B7B2", "#E45756", "#F58518", "#54A24B", "#B279A2", "#9D755D", "#EECA3B"]
C_LAT, C_REF, C_ACC = "#2E6FBB", "#9A9A9A", "#D1495B"
LAYOUT = dict(template="plotly_white", margin=dict(l=55, r=20, t=50, b=45),
              font=dict(size=13), legend=dict(orientation="h", y=-0.2))


def _mm(x):
    return np.asarray(x) * 1e3


def _zone_bands(fig, design: Design, row=None, col=None, ymax=None, labels=True):
    L = design.geom.L
    for i, z in enumerate(design.zones):
        kw = dict(row=row, col=col) if row else {}
        fig.add_vrect(x0=z.x0 * L * 1e3, x1=z.x1 * L * 1e3, fillcolor=ZONE_COLORS[i % 8],
                      opacity=0.07, line_width=0, layer="below", **kw)


def planform(design: Design, res: dict, db: Database) -> go.Figure:
    g = design.geom
    p = res["_profils"]
    x = p["x"]
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.62, 0.38],
                        vertical_spacing=0.06,
                        subplot_titles=("Vue de dessus : ligne de cotes et zones du noyau",
                                        "Vue de côté : épaisseur de noyau et cambre (échelle verticale ×10)"))
    for i, z in enumerate(design.zones):
        m = (x >= z.x0 * g.L - 1e-9) & (x <= z.x1 * g.L + 1e-9)
        xs, bs = _mm(x[m]), _mm(p["b"][m]) / 2
        lab = f"{z.name} : {db.label('lat', z.topo)}"
        lab += "" if z.topo == "plein" else f" ρ̄={z.rho:.2f}"
        lab += f" · {db.label('mat', z.mat).split(' (')[0]}"
        fig.add_trace(go.Scatter(x=np.r_[xs, xs[::-1]], y=np.r_[bs, -bs[::-1]], fill="toself",
                                 fillcolor=ZONE_COLORS[i % 8], line=dict(color="white", width=1),
                                 name=lab, opacity=0.85), row=1, col=1)
        hc = _mm(p["hc"][m])
        z0 = _mm(p["z0"][m]) * 0.1
        fig.add_trace(go.Scatter(x=np.r_[xs, xs[::-1]], y=np.r_[z0, (z0 + hc)[::-1]], fill="toself",
                                 fillcolor=ZONE_COLORS[i % 8], line=dict(width=0), showlegend=False),
                      row=2, col=1)
    for xv, t in ((g.x_ct, "contact avant"), (g.x_cl, "contact arrière"), (g.x_boot, "centre chaussure")):
        fig.add_vline(x=xv * 1e3, line_dash="dot", line_color="#555", row="all", col=1)
        fig.add_annotation(x=xv * 1e3, y=_mm(g.w_tip) / 2 + 8, text=t, showarrow=False, font=dict(size=11),
                           row=1, col=1)
    fig.update_yaxes(title="y [mm]", scaleanchor=None, row=1, col=1)
    fig.update_yaxes(title="z [mm]", row=2, col=1)
    fig.update_xaxes(title="x depuis la pointe [mm]", row=2, col=1)
    fig.update_layout(height=560, **LAYOUT)
    fig.update_layout(legend=dict(orientation="h", y=-0.18, font=dict(size=11)))
    return fig


def stiffness_profiles(design: Design, res: dict) -> go.Figure:
    p, ref = res["_profils"], res["_ref"]
    fig = make_subplots(rows=1, cols=2, subplot_titles=("Rigidité de flexion EI(x)", "Rigidité de torsion GJ(x)"))
    for c, key in ((1, "EI"), (2, "GJ")):
        fig.add_trace(go.Scatter(x=_mm(ref["x"]), y=ref[key], name="Référence bois", line=dict(color=C_REF, width=3),
                                 showlegend=c == 1), row=1, col=c)
        fig.add_trace(go.Scatter(x=_mm(p["x"]), y=p[key], name="Conception lattice", line=dict(color=C_LAT, width=3),
                                 showlegend=c == 1), row=1, col=c)
        _zone_bands(fig, design, 1, c)
        fig.update_yaxes(title=f"{key} [N·m²]", row=1, col=c)
        fig.update_xaxes(title="x [mm]", row=1, col=c)
    fig.add_trace(go.Scatter(x=_mm(p["x"]), y=p["EI_core"], name="part du noyau dans EI",
                             line=dict(color=C_LAT, dash="dot")), row=1, col=1)
    fig.update_layout(height=380, **LAYOUT)
    return fig


def snow_pressure(design: Design, res: dict) -> go.Figure:
    p, ref = res["_profils"], res["_ref"]
    s = p["snow"]
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.6, 0.4], vertical_spacing=0.08,
                        subplot_titles=("Pression de contact sur la neige (cas A)", "Moment fléchissant"))
    fig.add_trace(go.Scatter(x=_mm(ref["x"]), y=ref["snow_q"] / 1e3, name="Référence bois",
                             line=dict(color=C_REF, width=3)), row=1, col=1)
    fig.add_trace(go.Scatter(x=_mm(p["x"]), y=s["q"] / 1e3, name="Conception lattice",
                             line=dict(color=C_LAT, width=3), fill="tozeroy",
                             fillcolor="rgba(46,111,187,0.15)"), row=1, col=1)
    fig.add_trace(go.Scatter(x=_mm(p["x"]), y=s["M"], name="M, cas A (neige)", line=dict(color=C_LAT)), row=2, col=1)
    fig.add_trace(go.Scatter(x=_mm(p["x"]), y=p["MB"], name="M, cas B (pont)", line=dict(color=C_ACC, dash="dash")),
                  row=2, col=1)
    g = design.geom
    fig.add_vrect(x0=(g.x_boot - design.load.boot_len / 2) * 1e3, x1=(g.x_boot + design.load.boot_len / 2) * 1e3,
                  fillcolor="#999", opacity=0.12, line_width=0, row="all", col=1)
    fig.update_yaxes(title="q [N/mm]", row=1, col=1)
    fig.update_yaxes(title="M [N·m]", row=2, col=1)
    fig.update_xaxes(title="x [mm]", row=2, col=1)
    fig.update_layout(height=500, **LAYOUT)
    return fig


def modes(res: dict) -> go.Figure:
    p = res["_profils"]
    fig = go.Figure()
    for j in range(p["modes"].shape[1]):
        phi = p["modes"][:, j]
        phi = phi / np.abs(phi).max()
        fig.add_trace(go.Scatter(x=_mm(p["x"]), y=phi + 0 * j,
                                 name=f"mode {j+1} : {p['modes_f'][j]:.1f} Hz, η = {100*p['modes_eta'][j]:.2f} %",
                                 line=dict(width=3, color=ZONE_COLORS[j])))
    fig.update_layout(title="Modes propres de flexion (ski libre)", xaxis_title="x [mm]",
                      yaxis_title="déformée normalisée", height=360, **LAYOUT)
    return fig


def safety(design: Design, res: dict) -> go.Figure:
    p = res["_profils"]
    fig = make_subplots(rows=1, cols=2, shared_yaxes=True,
                        subplot_titles=("Cas A : neige, n_dyn × poids", "Cas B : pont, appuis aux points de contact"))
    for c, key in ((1, "strengthA"), (2, "strengthB")):
        for k, (name, (sf, xs)) in enumerate(p[key]["modes"].items()):
            y = np.where(np.isfinite(sf), np.clip(sf, 1e-2, 1e3), np.nan)
            fig.add_trace(go.Scatter(x=_mm(xs), y=y, name=name, line=dict(color=ZONE_COLORS[k], width=2.5),
                                     showlegend=c == 1), row=1, col=c)
        fig.add_hline(y=design.sf_req, line_dash="dash", line_color=C_ACC, row=1, col=c)
        fig.update_xaxes(title="x [mm]", row=1, col=c)
    fig.update_yaxes(type="log", title="coefficient de sécurité", range=[-1, 3], row=1, col=1)
    fig.update_layout(height=400, **LAYOUT)
    return fig


def ski_3d(design: Design, res: dict) -> go.Figure:
    p = res["_profils"]
    g = design.geom
    x, b, hc, z0 = p["x"], p["b"], p["hc"], p["z0"]
    zone = p["zone"]
    xs = np.repeat(x, 4)
    ys = np.ravel(np.column_stack([-b / 2, b / 2, b / 2, -b / 2]))
    top = z0 + hc + 0.004
    zs = np.ravel(np.column_stack([z0, z0, top, top]))
    n = x.size
    I, J, K, C = [], [], [], []
    for i in range(n - 1):
        a, c = 4 * i, 4 * (i + 1)
        for k in range(4):
            k2 = (k + 1) % 4
            I += [a + k, a + k]
            J += [c + k, c + k2]
            K += [c + k2, a + k2]
            C += [ZONE_COLORS[zone[i] % 8]] * 2
    fig = go.Figure(go.Mesh3d(x=xs * 1e3, y=ys * 1e3, z=zs * 1e3 * 5, i=I, j=J, k=K, facecolor=C,
                              flatshading=True, lighting=dict(ambient=0.6, diffuse=0.7)))
    fig.update_layout(scene=dict(aspectmode="manual", aspectratio=dict(x=3.2, y=0.45, z=0.35),
                                 camera=dict(eye=dict(x=0.75, y=-1.85, z=0.95), center=dict(x=0, y=0, z=-0.15)),
                                 xaxis_title="x [mm]", yaxis_title="y [mm]", zaxis_title="z ×5"),
                      height=420, margin=dict(l=0, r=0, t=40, b=0), title="Ski en 3D (couleurs = zones du noyau)")
    return fig


def ashby(db: Database, mat: str, rho_pt=None) -> go.Figure:
    from .lattice import effective
    fig = make_subplots(rows=1, cols=2, subplot_titles=(
        "Module longitudinal Eₓ (flexion)", "Module de cisaillement G_xz (Timoshenko)"))
    r = np.linspace(0.08, 0.6, 60)
    for k, lid in enumerate(db.lattice_ids(include_solid=False)):
        L = db.lat(lid)
        rr = r[(r >= float(L["rho_min"])) & (r <= float(L["rho_max"]))]
        P = [effective(db, lid, mat, v) for v in rr]
        for c, attr in ((1, "Ex"), (2, "G")):
            fig.add_trace(go.Scatter(x=[p.rho for p in P], y=[getattr(p, attr) / 1e6 for p in P],
                                     name=db.label("lat", lid), line=dict(color=ZONE_COLORS[k % 8], width=2.5),
                                     showlegend=c == 1), row=1, col=c)
    for w in db.woods():
        m = db.mat(w)
        fig.add_trace(go.Scatter(x=[m["rho"]], y=[m["E"]], mode="markers+text", text=[m["nom"].split(" (")[0]],
                                 textposition="top center", marker=dict(size=11, color="#8B5A2B", symbol="diamond"),
                                 showlegend=False), row=1, col=1)
        fig.add_trace(go.Scatter(x=[m["rho"]], y=[m["G"]], mode="markers+text", text=[m["nom"].split(" (")[0]],
                                 textposition="top center", marker=dict(size=11, color="#8B5A2B", symbol="diamond"),
                                 showlegend=False), row=1, col=2)
    for c in (1, 2):
        fig.update_xaxes(type="log", title="masse volumique [kg/m³]", row=1, col=c)
        fig.update_yaxes(type="log", title="module [MPa]", row=1, col=c)
    fig.update_layout(height=430, **LAYOUT)
    fig.update_layout(title=f"Carte d'Ashby des lattices en {db.label('mat', mat)} et des bois de noyau")
    return fig


def parity(cv, targets, labels) -> go.Figure:
    n = len(targets)
    cols = 3
    rows = int(np.ceil(n / cols))
    fig = make_subplots(rows=rows, cols=cols, subplot_titles=[
        f"{labels.get(t, t).split(' [')[0]}  (R² = {cv.r2[t]:.3f})" for t in targets],
        horizontal_spacing=0.08, vertical_spacing=0.12)
    for k, t in enumerate(targets):
        r, c = k // cols + 1, k % cols + 1
        y, yp = cv.y_true[:, k], cv.y_pred[:, k]
        lo, hi = min(y.min(), yp.min()), max(y.max(), yp.max())
        fig.add_trace(go.Scattergl(x=y, y=yp, mode="markers", marker=dict(size=4, color=C_LAT, opacity=0.5),
                                   showlegend=False), row=r, col=c)
        fig.add_trace(go.Scatter(x=[lo, hi], y=[lo, hi], mode="lines", line=dict(color=C_ACC, dash="dash"),
                                 showlegend=False), row=r, col=c)
    fig.update_layout(height=300 * rows, **LAYOUT, title=f"Validation croisée à 5 plis : {cv.name}")
    fig.update_annotations(font_size=12)
    return fig


def sobol_bars(df, title) -> go.Figure:
    d = df.head(12)[::-1]
    fig = go.Figure()
    fig.add_trace(go.Bar(y=d["variable"], x=d["ST"], orientation="h", name="indice total Sₜ (interactions comprises)",
                         marker_color="#9ECAE9", width=0.8, error_x=dict(type="data", array=d["ST_conf"], color="#777")))
    fig.add_trace(go.Bar(y=d["variable"], x=d["S1"].clip(lower=0), orientation="h", name="indice du 1er ordre S₁",
                         marker_color=C_LAT, width=0.4))
    fig.update_layout(barmode="overlay", height=430, title=title, xaxis_title="part de la variance", **LAYOUT)
    return fig


def pareto(ver, objectives, labels, ref_point=None, front=None) -> go.Figure:
    o1, o2 = objectives[:2]
    fig = go.Figure()
    ok = ver[ver["admissible"]]
    ko = ver[~ver["admissible"]]
    if f"{o1}_predit" in ver and f"{o2}_predit" in ver:
        fig.add_trace(go.Scatter(x=ver[f"{o1}_predit"], y=ver[f"{o2}_predit"], mode="markers",
                                 marker=dict(size=6, color="rgba(0,0,0,0)", line=dict(color="#AAA", width=1)),
                                 name="prédiction du substitut"))
    if len(ko):
        fig.add_trace(go.Scatter(x=ko[o1], y=ko[o2], mode="markers", marker=dict(size=7, color=C_ACC, symbol="x"),
                                 name="non admissible après vérification"))
    fig.add_trace(go.Scatter(x=ok[o1], y=ok[o2], mode="markers", marker=dict(size=7, color="#9ECAE9"),
                             name="admissible (modèle physique)"))
    if front is not None and len(front):
        f = front.sort_values(o1)
        fig.add_trace(go.Scatter(x=f[o1], y=f[o2], mode="lines+markers+text", text=f["solution"].astype(str),
                                 textposition="top right", line=dict(color=C_LAT, width=2, shape="hv"),
                                 marker=dict(size=12, color=C_LAT), name="front de Pareto vérifié"))
    if ref_point is not None:
        fig.add_trace(go.Scatter(x=[ref_point[0]], y=[ref_point[1]], mode="markers+text", text=["bois de série"],
                                 textposition="bottom center",
                                 marker=dict(size=14, color="#8B5A2B", symbol="diamond"), name="référence bois"))
    fig.update_layout(title="Front de Pareto", xaxis_title=labels[o1], yaxis_title=labels[o2], height=480, **LAYOUT)
    return fig


def calibration_plot(res: dict, label: str, band) -> go.Figure:
    from .calibration import prediction_band
    d = res["data"]
    col = "E_MPa" if label == "E" else "sigma_MPa"
    r = np.linspace(d["rho_rel"].min() * 0.8, d["rho_rel"].max() * 1.2, 80)
    m, lo, hi = prediction_band(res, r)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=np.r_[r, r[::-1]], y=np.r_[hi, lo[::-1]], fill="toself",
                             fillcolor="rgba(46,111,187,0.15)", line=dict(width=0), name="bande de prédiction 95 %"))
    fig.add_trace(go.Scatter(x=r, y=m, line=dict(color=C_LAT, width=3), name="loi calibrée (bayésienne)"))
    fig.add_trace(go.Scatter(x=r, y=res["Ps"] * res["C_db"] * r ** res["n_db"], line=dict(color=C_REF, dash="dash", width=3),
                             name="loi de la base (avant calibrage)"))
    fig.add_trace(go.Scatter(x=d["rho_rel"], y=d[col], mode="markers", marker=dict(size=9, color=C_ACC),
                             name="essais"))
    fig.update_xaxes(type="log", title="densité relative ρ̄")
    fig.update_yaxes(type="log", title=f"{label} [MPa]")
    fig.update_layout(height=420, **LAYOUT)
    return fig


def coupon_fig(V, F) -> go.Figure:
    fig = go.Figure(go.Mesh3d(x=V[:, 0], y=V[:, 1], z=V[:, 2], i=F[:, 0], j=F[:, 1], k=F[:, 2],
                              color="#7FA7D9", flatshading=False,
                              lighting=dict(ambient=0.35, diffuse=0.9, specular=0.3, roughness=0.6),
                              lightposition=dict(x=100, y=200, z=300)))
    fig.update_layout(scene=dict(aspectmode="data", xaxis_visible=False, yaxis_visible=False, zaxis_visible=False,
                                 camera=dict(eye=dict(x=1.5, y=1.2, z=1.0))),
                      height=460, margin=dict(l=0, r=0, t=10, b=0))
    return fig
