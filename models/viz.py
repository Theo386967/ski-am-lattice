"""Figures Plotly : ski en flexion 3 points (profil et 3D), vue de dessus par zones, courbes.
Les bouts arrondis et les spatules relevees sont purement esthetiques : aucun calcul n'en depend."""
import numpy as np
import plotly.graph_objects as go
from .stl_export import rounded_half_width, tip_kick

SKIN_COL = "#1f3a5f"
PALETTE = ["#f4a259", "#5b8e7d", "#bc4b51", "#8cb369", "#4f6d7a", "#c97c5d"]


def _poly(fig, xs, ys, color, name=None, text=None, line="#222", opacity=1.0, showlegend=False):
    fig.add_trace(go.Scatter(x=list(xs) + list(xs[::-1]), y=list(ys[0]) + list(ys[1][::-1]), fill="toself",
                             mode="lines", line=dict(color=line, width=1), fillcolor=color, opacity=opacity,
                             name=name, text=text, hoverinfo="text" if text else "skip", showlegend=showlegend))


def flexion_profile(res, L, hc, tf, F, labels, amp=5.0, thick_scale=4.0, double=False):
    """Ski vu de profil sous charge centree (fleche amplifiee, epaisseurs exagerees, spatules relevees)."""
    x = res["x"]; d = np.abs(res["w"]) * amp
    nz = len(labels)
    th_core = hc * thick_scale; th_skin = tf * thick_scale
    yc = -d + tip_kick(x, L, double=double)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=list(x), y=list(tip_kick(x, L, double=double)), mode="lines", line=dict(color="#888", dash="dot"),
                             name="ski au repos", hoverinfo="skip"))
    edges = np.linspace(0, L, nz + 1)
    for i, (lab, rho) in enumerate(labels):
        m = (x >= edges[i]) & (x <= edges[i + 1])
        xi = x[m]; yi = yc[m]
        _poly(fig, xi, (yi, yi + th_core), PALETTE[i % len(PALETTE)], name=f"Zone {i+1} : {lab} (densite {rho:.2f})",
              text=f"Zone {i+1}<br>{lab}<br>densite relative {rho:.2f}", showlegend=True)
        fig.add_annotation(x=(edges[i] + edges[i + 1]) / 2, y=float(np.interp((edges[i] + edges[i + 1]) / 2, x, yc)) + th_core / 2,
                           text=f"Z{i+1}", showarrow=False, font=dict(color="white", size=14))
    _poly(fig, x, (yc + th_core, yc + th_core + th_skin), SKIN_COL, name="Peau superieure (composite)", showlegend=True)
    _poly(fig, x, (yc - th_skin, yc), SKIN_COL, name="Peau inferieure (composite)")
    top = float((yc + th_core + th_skin).max())
    for xs in (0, L):
        fig.add_trace(go.Scatter(x=[xs - L * 0.015, xs + L * 0.015, xs, xs - L * 0.015], y=[-th_skin * 3 - 2, -th_skin * 3 - 2,
                      -th_skin - 0.2, -th_skin * 3 - 2], mode="lines", fill="toself", fillcolor="#444", line=dict(color="#444"),
                      showlegend=False, hoverinfo="skip"))
    fig.add_annotation(x=L / 2, y=top, ax=L / 2, ay=top + 12 * thick_scale + 25, xref="x", yref="y", axref="x", ayref="y",
                       text=f"<b>F = {F:.0f} N</b>", showarrow=True, arrowhead=3, arrowsize=1.5, arrowwidth=4, arrowcolor="#d62828",
                       font=dict(color="#d62828", size=16))
    fig.add_annotation(x=L / 2, y=float(yc.min()) - th_skin * 3 - 4, text=f"fleche max = {np.abs(res['w']).max():.1f} mm (dessin x{amp:g})",
                       showarrow=False, font=dict(size=13))
    fig.update_layout(title="Essai de flexion 3 points : ski vu de profil", height=380, margin=dict(l=10, r=10, t=50, b=10),
                      xaxis=dict(title="position le long du ski (mm)"), yaxis=dict(visible=False),
                      legend=dict(orientation="h", y=-0.35), plot_bgcolor="#f4f7fb")
    return fig


def top_view(L, b, labels, w_tip=100, w_tail=90, double=False):
    """Ski vu de dessus : contour a bouts arrondis, zones colorees et etiquetees."""
    nz = len(labels); edges = np.linspace(0, L, nz + 1)
    fig = go.Figure()
    for i, (lab, rho) in enumerate(labels):
        xs = np.linspace(edges[i], edges[i + 1], 60)
        h = rounded_half_width(xs, L, w_tip, b, w_tail, double)
        _poly(fig, xs, (-h, h), PALETTE[i % len(PALETTE)], text=f"Zone {i+1} : {lab}, densite {rho:.2f}")
        fig.add_annotation(x=(edges[i] + edges[i + 1]) / 2, y=0, text=f"<b>Z{i+1}</b><br>{lab.split(' (')[0]}<br>{rho:.2f}",
                           showarrow=False, font=dict(color="white", size=11))
    fig.update_layout(title="Ski vu de dessus : decoupage en zones (segmentation)", height=240, showlegend=False,
                      margin=dict(l=10, r=10, t=50, b=10), xaxis=dict(title="mm"), yaxis=dict(visible=False),
                      plot_bgcolor="#f4f7fb")
    return fig


def curve_figures(res):
    """Fleche et rigidite EI le long du ski."""
    x = res["x"]
    f1 = go.Figure(go.Scatter(x=x, y=np.abs(res["w"]), fill="tozeroy", line=dict(color="#d62828"), name="fleche"))
    f1.update_layout(title="Fleche le long du ski (mm)", height=260, margin=dict(l=10, r=10, t=50, b=10))
    f2 = go.Figure(go.Scatter(x=x, y=res["EI"], fill="tozeroy", line=dict(color="#2a9d8f"), name="EI"))
    f2.update_layout(title="Rigidite en flexion EI (N.mm2) : elle change a chaque zone", height=260, margin=dict(l=10, r=10, t=50, b=10))
    return f1, f2


def _box(xs, zb, zt, hw, color, name, showlegend=False, opacity=1.0):
    """Maillage ferme d'un bloc dont le fond (zb), le dessus (zt) et la demi-largeur (hw) varient avec x."""
    n = len(xs)
    V = []
    for i in range(n):
        V += [(xs[i], -hw[i], zb[i]), (xs[i], hw[i], zb[i]), (xs[i], hw[i], zt[i]), (xs[i], -hw[i], zt[i])]
    V = np.array(V)
    I, J, K = [], [], []
    for i in range(n - 1):
        for k in range(4):
            a, b_ = 4 * i + k, 4 * i + (k + 1) % 4
            c, d = 4 * (i + 1) + (k + 1) % 4, 4 * (i + 1) + k
            I += [a, a]; J += [b_, c]; K += [c, d]
    for base in (0, 4 * (n - 1)):
        I += [base, base]; J += [base + 1, base + 2]; K += [base + 2, base + 3]
    return go.Mesh3d(x=V[:, 0], y=V[:, 1], z=V[:, 2], i=I, j=J, k=K, color=color, flatshading=True, opacity=opacity,
                     name=name, showlegend=showlegend, hoverinfo="name",
                     lighting=dict(ambient=0.55, diffuse=0.8, specular=0.25, roughness=0.6), lightposition=dict(x=0, y=-2000, z=3000))


def flexion_3d(res, L, b, hc, tf, F, labels, amp=5.0, thick_scale=4.0, w_tip=100, w_tail=90, double=False):
    """Ski en 3D sous flexion 3 points : noyau colore par zone, peaux bleues, appuis gris, force rouge.
    Epaisseurs exagerees (thick_scale), fleche amplifiee (amp), bouts arrondis et spatules relevees (esthetique)."""
    nz = len(labels); edges = np.linspace(0, L, nz + 1)
    X, W = res["x"], np.abs(res["w"]) * amp
    th_c, th_s = hc * thick_scale, tf * thick_scale
    fig = go.Figure()
    for i, (lab, rho) in enumerate(labels):
        xs = np.linspace(edges[i], edges[i + 1], 50)
        zb = -np.interp(xs, X, W) + tip_kick(xs, L, double=double); hw = rounded_half_width(xs, L, w_tip, b, w_tail, double)
        fig.add_trace(_box(xs, zb, zb + th_c, hw, PALETTE[i % len(PALETTE)], f"Zone {i+1} : {lab} ({rho:.2f})", True))
    xs = np.linspace(0, L, 200)
    zb = -np.interp(xs, X, W) + tip_kick(xs, L, double=double); hw = rounded_half_width(xs, L, w_tip, b, w_tail, double)
    fig.add_trace(_box(xs, zb + th_c, zb + th_c + th_s, hw, SKIN_COL, "Peau superieure (composite)", True))
    fig.add_trace(_box(xs, zb - th_s, zb, hw, SKIN_COL, "Peau inferieure (composite)"))
    for xs0 in (0.04 * L, 0.96 * L):
        fig.add_trace(_box(np.array([xs0 - L * 0.012, xs0 + L * 0.012]), np.array([-th_s - 10 * thick_scale] * 2),
                           np.array([-th_s] * 2), np.array([b * 0.6] * 2), "#555", "appui"))
    ztop = float((zb + th_c + th_s).max())
    fig.add_trace(go.Cone(x=[L / 2], y=[0], z=[ztop + 3 * thick_scale], u=[0], v=[0], w=[-1], sizemode="absolute", sizeref=40 * thick_scale / 4,
                          anchor="tip", colorscale=[[0, "#d62828"], [1, "#d62828"]], showscale=False, name=f"Force F = {F:.0f} N"))
    fig.add_trace(go.Scatter3d(x=[L / 2, L / 2], y=[0, 0], z=[ztop + 3 * thick_scale, ztop + 25 * thick_scale], mode="lines+text",
                               line=dict(color="#d62828", width=8), text=["", f"F = {F:.0f} N"], textposition="top center",
                               showlegend=False, hoverinfo="skip"))
    fig.add_trace(go.Scatter3d(x=[L * 0.85], y=[b * 0.7], z=[float(np.interp(L * 0.85, xs, zb)) + th_c / 2], mode="text",
                               text=[f"noyau {hc:g} mm | peau {tf:g} mm"], showlegend=False, hoverinfo="skip"))
    fig.update_layout(title=f"Ski en 3D sous flexion 3 points (fleche max {float(np.abs(res['w']).max()):.1f} mm, dessin x{amp:g})",
                      height=520, margin=dict(l=0, r=0, t=50, b=0),
                      scene=dict(aspectmode="manual", aspectratio=dict(x=3.2, y=0.9, z=0.9), xaxis_title="longueur (mm)",
                                 yaxis_title="", zaxis_title="", yaxis=dict(showticklabels=False), zaxis=dict(showticklabels=False),
                                 camera=dict(eye=dict(x=1.1, y=-1.6, z=0.7))),
                      legend=dict(orientation="h", y=-0.05))
    return fig
