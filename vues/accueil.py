import pandas as pd
import streamlit as st

from skilab import ui

ui.header("Noyau de ski imprimé et segmenté en lattice",
          "Conception optimisée avec l'IA · Projet GM5, INSA Strasbourg")

st.markdown("""
### La question technique
> **Un noyau de ski imprimé en 3D, découpé en zones de topologie, de matériau et de densité
> différentes, peut-il égaler un noyau bois en rigidité et en résistance, tout en étant plus léger ?
> Et quelle part du gain vient vraiment du lattice ?**

Un ski est une poutre sandwich : deux peaux rigides (verre, Titanal) séparées par un noyau léger,
en bois en général. Le noyau doit **écarter les peaux** (rigidité de flexion), **reprendre le
cisaillement**, **éviter le plissement des peaux** et **tenir les vis de fixation**. Un lattice
imprimé permet de régler localement ces propriétés : c'est la **segmentation** du noyau.
""")

ui.note("<b>Ce que l'appli apporte par rapport à une simple calculette</b> : un modèle aux éléments finis "
        "de Timoshenko (cisaillement du lattice), le contact ski-neige, les modes de ruine des sandwichs, "
        "l'amortissement modal, des règles de fabrication réelles (épaisseur de paroi, dépoudrage, volume "
        "machine), puis une couche d'IA : plan d'expériences, modèles de substitution validés, sensibilité, "
        "optimisation multi-objectif vérifiée par le modèle physique, et calibrage bayésien à partir d'essais.")

if ui.ETUDE.exists():
    import json
    E = json.loads(ui.ETUDE.read_text())
    if all(k in E for k in ("bois_optimise", "lattice_seul", "hybride")):
        st.subheader("Résultats clés (étude complète, mêmes contraintes pour tous)")
        m0 = E["reference"]["masse_g"]
        c = st.columns(4)
        c[0].metric("Ski bois de série", f"{m0:.0f} g")
        for col, (k, lab) in zip(c[1:], (("bois_optimise", "Bois optimisé"), ("lattice_seul", "Lattice seul optimisé"),
                                         ("hybride", "Hybride bois / lattice"))):
            col.metric(lab, f"{E[k]['masse_g']:.0f} g", f"{E[k]['masse_g'] - m0:+.0f} g", delta_color="inverse")
        gl = E["lattice_seul"]["masse_g"] - E["bois_optimise"]["masse_g"]
        gh = E["hybride"]["masse_g"] - E["bois_optimise"]["masse_g"]
        ui.note(f"<b>Conclusion.</b> L'essentiel du gain vient de l'<b>empilement</b> (peaux, Titanal, chants, épaisseur) "
                f"et d'une <b>essence légère</b> (paulownia). Un noyau tout lattice est {gl:+.0f} g plus lourd que le bois optimisé : "
                f"les zones minces (spatule, talon) doivent être imprimées pleines et le polymère est moins efficace que le bois "
                f"à masse égale. Le lattice n'est utile que <b>dans les zones peu sollicitées</b> (avant et arrière) : "
                f"le noyau hybride gagne {-gh:.0f} g sur le bois optimisé, un gain du même ordre que l'incertitude "
                f"sur les coefficients de Gibson-Ashby, d'où l'importance du calibrage par les essais.")

st.subheader("Démarche")
st.graphviz_chart("""
digraph G {
  rankdir=LR; node [shape=box, style="rounded,filled", fillcolor="#EEF3FA", color="#2E6FBB", fontname="Helvetica"];
  BD [label="Bases de données\\nmatériaux · lattices · machines"];
  M [label="Modèle physique\\nEF Timoshenko · neige\\nmodes · rupture · fabrication"];
  DOE [label="Plan d'expériences\\n(hypercube latin)"];
  S [label="Modèles de substitution\\n(MLP, GP, forêt, polynôme)\\nvalidation croisée"];
  O [label="NSGA-II\\nfront de Pareto"];
  V [label="Vérification\\npar le modèle physique"];
  F [label="Fabrication\\nsegmentation · STL"];
  E [label="Essais sur éprouvettes\\nimprimées"];
  C [label="Calibrage bayésien\\nGibson-Ashby"];
  BD -> M -> DOE -> S -> O -> V -> F -> E -> C -> BD;
  V -> DOE [label="enrichissement", style=dashed];
}
""")

st.subheader("Paramètres d'action (PA)")
pa = pd.DataFrame([
    ["Topologie du lattice, par zone", "8 choix (gyroïde, diamant, Schwarz-P, gyroïde squelette, BCC, octet, nid d'abeille, plein)", "—", "Choix"],
    ["Matériau imprimé, par zone", "PA12 (SLS, MJF), PA11, PA12-CF (SLS, FDM), TPU", "—", "Choix"],
    ["Densité relative ρ̄, par zone", "0,10 à 0,60", "—", "Continu"],
    ["Bornes des zones (segmentation)", "5 zones, bornes réglables", "% de L", "Continu"],
    ["Taille de cellule, par zone", "auto (une cellule dans l'épaisseur) ou 3 à 20", "mm", "Continu"],
    ["Épaisseur de noyau sous le pied", "≈ 10 à 16 (facteur 0,85 à 1,40)", "mm", "Continu"],
    ["Épaisseur de chaque peau composite", "0,5 à 1,5", "mm", "Continu"],
    ["Épaisseur de chaque tôle de Titanal", "0 à 0,6", "mm", "Continu"],
    ["Largeur de chaque chant ABS", "1,5 à 5", "mm", "Continu"],
    ["Géométrie (longueur, cotes, cambre)", "cahier des charges : 1 750 mm, 128/85/112 mm", "mm", "Fixé (réglable)"],
    ["Machine d'impression", "EOS P 396/770, Formiga, HP MJF 5200, Prusa XL, BigRep", "—", "Choix"],
], columns=["Paramètre", "Domaine", "Unité", "Type"])
st.dataframe(pa, hide_index=True, use_container_width=True)

st.subheader("Paramètres d'évaluation (PE) et objectifs")
pe = pd.DataFrame([
    ["Masse du ski", "minimiser", "Objectif 1"],
    ["Écart RMS au profil EI(x) du ski bois de référence", "≤ 10 % (ou minimiser)", "Contrainte / objectif 2"],
    ["Rigidité de torsion GJ(x) / référence", "≥ 85 % partout", "Contrainte"],
    ["Coefficient de sécurité mini (peaux, plissement, cisaillement, écrasement ; cas A neige et B pont)", "≥ 1,0 sur le cas extrême B", "Contrainte"],
    ["Fabricabilité (paroi ≥ mini machine, ouverture ≥ 2 mm, ≥ 1 cellule dans l'épaisseur)", "aucune violation", "Contrainte"],
    ["Densité relative sous la fixation (ancrage des vis)", "≥ 0,45", "Contrainte"],
    ["Amortissement modal η₁, 1re fréquence f₁", "maximiser (au choix)", "Objectif optionnel"],
    ["Pression de contact, indice de stabilité", "comparer à la référence", "Indicateur"],
    ["Nombre de tronçons, de jonctions, de procédés", "minimiser", "Indicateur"],
], columns=["Paramètre d'évaluation", "Objectif", "Rôle"])
st.dataframe(pe, hide_index=True, use_container_width=True)

st.subheader("Parcours conseillé")
st.markdown("""
1. **Comprendre le sandwich** : pourquoi le noyau compte, et les modes de ruine.
2. **Conception et simulation** : modifier une conception et lire ses PE face au ski bois.
3. **Bases de données** : explorer la carte d'Ashby des lattices, modifier ou importer les CSV.
4. **Plan d'expériences et substituts** : entraîner et comparer les modèles d'IA.
5. **Optimisation multi-objectif** : trouver le front de Pareto, vérifier, comparer au bois optimisé.
6. **Calibrage par les essais** : générer l'éprouvette STL, importer les essais, recalibrer.
7. **Segmentation et STL** : découper le noyau pour la machine et exporter.
""")
