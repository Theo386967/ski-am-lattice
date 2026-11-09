import numpy as np, pandas as pd, streamlit as st
import plotly.graph_objects as go
st.set_page_config(page_title="Ski AM - lattice", layout="wide")
mat=pd.read_csv("data/materials.csv"); lat=pd.read_csv("data/lattice_db.csv")
st.title("Faisabilite d'un noyau de ski imprime en lattice/TPMS")
with st.sidebar:
    st.header("Parametres d'action (PA)")
    L=st.slider("Longueur ski (mm)",1500,1900,1700); b=st.slider("Largeur (mm)",60,110,70)
    hc=st.slider("Epaisseur noyau (mm)",6.0,16.0,10.0); tf=st.slider("Epaisseur peau (mm)",0.5,2.0,1.0)
    skin=st.selectbox("Peau",["Epoxy/verre 0-90","Epoxy/carbone 0-90"])
    core=st.selectbox("Materiau noyau imprime",mat[mat.famille=="polymere"].materiau)
    nz=st.slider("Nombre de zones",2,6,3); zones=[]
    for i in range(nz):
        c1,c2=st.columns(2)
        t=c1.selectbox(f"Z{i+1} topologie",lat.topologie,key=f"t{i}")
        r=c2.slider(f"Z{i+1} densite relative",0.05,0.6,0.2,key=f"r{i}")
        zones.append((t,r))
    F=st.number_input("Charge flexion 3 points (N)",10,1000,100)
Ef=float(mat[mat.materiau==skin].E_MPa.iloc[0]); rf=float(mat[mat.materiau==skin].densite_g_cm3.iloc[0])
cm=mat[mat.materiau==core].iloc[0]; Es,rs=cm.E_MPa,cm.densite_g_cm3
x=np.linspace(0,L,300); edges=np.linspace(0,L,nz+1); idx=np.clip(np.searchsorted(edges,x,side="right")-1,0,nz-1)
Ec=np.array([Es*lat.set_index("topologie").loc[t,"C_ashby"]*r**lat.set_index("topologie").loc[t,"n_ashby"] for t,r in zones])[idx]
rho=np.array([r for t,r in zones])[idx]
EI=2*Ef*b*(tf**3/12+tf*((hc+tf)/2)**2)+Ec*b*hc**3/12
M=np.where(x<L/2,F/2*x,F/2*(L-x)); k=M/EI; dx=x[1]-x[0]
th=np.cumsum(k)*dx; w=np.cumsum(th)*dx; w-=np.linspace(0,w[-1],len(x))
mass=(rho.mean()*rs*hc*b*L+2*rf*tf*b*L)*1e-6
sig=(M*(hc/2+tf)/EI*Ef).max()
c1,c2,c3=st.columns(3)
c1.metric("Masse (g)",f"{mass:.0f}"); c2.metric("Fleche max (mm)",f"{abs(w).max():.1f}"); c3.metric("Contrainte peau (MPa)",f"{sig:.0f}")
st.plotly_chart(go.Figure(go.Scatter(x=x,y=-w,name="fleche")).update_layout(xaxis_title="x (mm)",yaxis_title="fleche (mm)"),use_container_width=True)
fig=go.Figure()
for z0,col in [(0,"lightgrey"),(hc,"lightgrey")]:
    fig.add_trace(go.Surface(x=np.array([x,x]),y=np.array([[-b/2]*len(x),[b/2]*len(x)]),z=np.array([-w+z0,-w+z0]),colorscale=[[0,col],[1,col]],showscale=False,opacity=.5))
fig.add_trace(go.Scatter3d(x=x,y=np.zeros_like(x),z=-w+hc/2,mode="markers",marker=dict(size=3,color=rho,colorscale="Viridis",colorbar=dict(title="densite"))))
fig.update_layout(scene=dict(aspectmode="data"),title="Modele 3D simplifie")
st.plotly_chart(fig,use_container_width=True)
st.subheader("Base de donnees"); st.dataframe(lat); st.dataframe(mat)
st.caption("Modele pedagogique: poutre sandwich + Gibson-Ashby E/Es=C*rho^n. Coefficients a calibrer (essais ISO 527 / FEA).")
