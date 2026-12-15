# Noyau de ski imprimé et segmenté en lattice : conception optimisée avec l'IA

Projet GM5, INSA Strasbourg, « Optimisation de la conception avec l'IA ».

**Question technique.** Un noyau de ski imprimé en 3D, découpé en zones de topologie, de matériau et de
densité différentes, peut-il égaler un noyau bois en rigidité et en résistance, tout en étant plus léger ?
Et quelle part du gain vient vraiment du lattice ?

## Lancer l'appli

```bash
pip install -r requirements.txt
streamlit run app.py
```

Tests de validation : `python -m pytest -q`

## Contenu

| Dossier / fichier | Rôle |
|---|---|
| `app.py` | point d'entrée Streamlit (navigation) |
| `vues/` | une page par étape : accueil, pédagogie, conception, bases, IA, optimisation, calibrage, fabrication, validation |
| `skilab/design.py` | définition d'une conception (géométrie, empilement, zones, chargement) |
| `skilab/section.py` | propriétés de section multicouche (EI, GA, GJ, masse, amortissement) |
| `skilab/fem.py` | éléments finis de Timoshenko, torsion, modes, ski sur neige (Winkler unilatéral) |
| `skilab/evaluate.py` | tous les PE : masse, rigidités, fréquences, η, sécurité (4 modes, 2 cas), fabrication |
| `skilab/lattice.py` | lois de Gibson-Ashby, épaisseur de paroi, règles de fabrication |
| `skilab/doe.py` | vecteur de conception (19 PA), hypercube latin, descripteurs physiques |
| `skilab/ia.py` | substituts (MLP, GP, forêt, polynôme), validation croisée, Sobol, optimisation, vérification |
| `skilab/nsga2.py` | NSGA-II en NumPy pur (contraintes, SBX et mutation bornés) |
| `skilab/calibration.py` | calibrage moindres carrés et bayésien des lois de Gibson-Ashby |
| `skilab/coupon.py` | STL réel d'éprouvettes lattice (TPMS, poutres, nid d'abeille) |
| `skilab/fabrication.py` | segmentation selon la machine, STL des tronçons |
| `data/` | bases CSV (matériaux, lattices, machines), plan d'expériences, résultats de l'étude |
| `scripts/` | génération du plan d'expériences, étude d'optimisation complète |
| `tests/` | comparaison du solveur à des solutions analytiques |

## Déploiement (Streamlit Community Cloud)

Fichier principal : `app.py`. Version de Python : 3.12 à 3.15. Les dépendances sont dans
`requirements.txt`.
