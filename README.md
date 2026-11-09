# Ski AM lattice

Projet GM5 - faisabilite d'un noyau de ski en fabrication additive (lattice / TPMS).

## Fonctions
- Simulation : flexion 3 points (poutre sandwich a noyau gradue par zones) et torsion (caisson ferme).
- Optimisation : masse minimale sous contraintes de fleche, contrainte de peau et torsion (scipy).
- Calibrage : ajustement de C et n (Gibson-Ashby) a partir d'un CSV d'essais.
- Modele 3D et export STL du noyau (contour, cambre).
- Bases de donnees CSV : materiaux et topologies de lattice.

## Structure
- `app.py` : interface Streamlit
- `models/` : beam, torsion, optimize, calibration, stl_export (modules independants)
- `data/` : bases CSV + exemple d'essais
- `tests/` : tests pytest

## Lancer
```
pip install -r requirements.txt
streamlit run app.py
```
Tests : `pip install -r requirements-dev.txt && pytest`

## Limites
Modele 1D pedagogique. Les valeurs des CSV sont indicatives et `data/essais_exemple.csv` est fictif : calibrer avec des essais reels (ISO 527, compression) avant toute conclusion. Le STL est le volume plein du noyau, pas la geometrie lattice.
