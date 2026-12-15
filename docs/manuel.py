"""Génère le manuel d'utilisation PDF à partir des captures commentées (docs/captures).

Usage : python docs/manuel.py [--url https://…streamlit.app]
"""
import argparse
import json
import sys
from pathlib import Path

from PIL import Image
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (Image as RLImage, KeepTogether, ListFlowable, ListItem, PageBreak, Paragraph,
                                SimpleDocTemplate, Spacer, Table, TableStyle)

ROOT = Path(__file__).resolve().parent.parent
CAP = ROOT / "docs" / "captures"
sys.path.insert(0, str(ROOT))

ap = argparse.ArgumentParser()
ap.add_argument("--url", default="à renseigner après le déploiement sur Streamlit Community Cloud")
ap.add_argument("--out", default=str(ROOT / "docs" / "Manuel_utilisation_ski_lattice_IA.pdf"))
args = ap.parse_args()

pdfmetrics.registerFont(TTFont("DV", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"))
pdfmetrics.registerFont(TTFont("DVB", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"))
pdfmetrics.registerFont(TTFont("DVI", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Oblique.ttf"))
from reportlab.pdfbase.pdfmetrics import registerFontFamily  # noqa: E402
registerFontFamily("DV", normal="DV", bold="DVB", italic="DVI", boldItalic="DVB")

BLUE = colors.HexColor("#2E6FBB")
RED = colors.HexColor("#D1495B")
GREY = colors.HexColor("#5A6472")
ss = getSampleStyleSheet()
S = {
    "title": ParagraphStyle("t", parent=ss["Title"], fontName="DVB", fontSize=24, leading=30, textColor=colors.HexColor("#1F2A37")),
    "sub": ParagraphStyle("s", parent=ss["Normal"], fontName="DV", fontSize=13, leading=18, alignment=TA_CENTER, textColor=GREY),
    "h1": ParagraphStyle("h1", parent=ss["Heading1"], fontName="DVB", fontSize=17, leading=22, textColor=BLUE, spaceBefore=6, spaceAfter=8),
    "h2": ParagraphStyle("h2", parent=ss["Heading2"], fontName="DVB", fontSize=13, leading=17, textColor=colors.HexColor("#1F2A37"), spaceBefore=8, spaceAfter=4),
    "p": ParagraphStyle("p", parent=ss["Normal"], fontName="DV", fontSize=10.5, leading=15, spaceAfter=5),
    "small": ParagraphStyle("sm", parent=ss["Normal"], fontName="DV", fontSize=9, leading=12, textColor=GREY),
    "cell": ParagraphStyle("c", parent=ss["Normal"], fontName="DV", fontSize=9, leading=12),
    "cellb": ParagraphStyle("cb", parent=ss["Normal"], fontName="DVB", fontSize=9, leading=12),
    "box": ParagraphStyle("b", parent=ss["Normal"], fontName="DV", fontSize=10, leading=14, backColor=colors.HexColor("#F4F7FB"),
                          borderColor=BLUE, borderWidth=0, borderPadding=7, leftIndent=7, rightIndent=7, spaceBefore=6, spaceAfter=10),
}
W = A4[0] - 4 * cm
H_MAX = A4[1] - 5.2 * cm
meta = json.loads((CAP / "meta.json").read_text())


def P(t, st="p"):
    return Paragraph(t, S[st])


def bullets(items, st="p"):
    return ListFlowable([ListItem(P(i, st), leftIndent=12) for i in items], bulletType="bullet", start="•", leftIndent=12)


def numbered(items):
    return ListFlowable([ListItem(P(i), leftIndent=14) for i in items], bulletType="1", leftIndent=14)


def image(name, width=W, max_h=H_MAX, caption=None, first_h=None):
    """Insère une image ; si elle est trop haute, elle est découpée en tranches successives."""
    path = CAP / name
    im = Image.open(path)
    w, h = im.size
    scale = width / w
    out = []
    slice_px = int(max_h / scale)
    first_px = int((first_h or max_h) / scale)
    tops = [0] + list(range(first_px, h, slice_px))
    for k, t in enumerate(tops):
        end = first_px if k == 0 else t + slice_px
        part = im.crop((0, t, w, min(h, end)))
        tmp = CAP / f"_slice_{path.stem}_{k}.png"
        part.save(tmp)
        out.append(RLImage(str(tmp), width=width, height=part.size[1] * scale))
        if k < len(tops) - 1:
            out.append(PageBreak())
    if caption:
        out.append(P(caption, "small"))
    return out


def legend(items):
    rows = [[P(f"<b>{i+1}</b>", "cellb"), P(t, "cell")] for i, t in enumerate(items)]
    t = Table(rows, colWidths=[0.9 * cm, W - 0.9 * cm])
    t.setStyle(TableStyle([("TEXTCOLOR", (0, 0), (0, -1), RED), ("VALIGN", (0, 0), (-1, -1), "TOP"),
                           ("LINEBELOW", (0, 0), (-1, -1), 0.3, colors.HexColor("#DDE3EA")),
                           ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]))
    return t


def table(data, widths, header=True):
    rows = [[P(str(c), "cellb" if (header and i == 0) else "cell") for c in r] for i, r in enumerate(data)]
    t = Table(rows, colWidths=widths, repeatRows=1 if header else 0)
    st = [("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#C9D2DC")), ("VALIGN", (0, 0), (-1, -1), "TOP"),
          ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]
    if header:
        st.append(("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#EEF3FA")))
    t.setStyle(TableStyle(st))
    return t


def page_section(key, title, intro, steps, tips=None):
    m = meta[key]
    out = [P(title, "h1"), P(intro)]
    if steps:
        out += [P("Étapes", "h2"), numbered(steps)]
    if tips:
        out += [P("À savoir", "h2"), bullets(tips)]
    out += [Spacer(1, 6), P("Légende de la capture commentée (page suivante)", "h2"), legend(m["legende"]), PageBreak()]
    out += [P(f"Capture commentée : {title.split('« ')[-1].rstrip(' »')}", "h2")]
    out += image(m["image"], first_h=H_MAX - 1.3 * cm)
    out.append(PageBreak())
    return out


def footer(c, doc):
    c.saveState()
    c.setFont("DV", 8)
    c.setFillColor(GREY)
    c.drawString(2 * cm, 1.2 * cm, "Noyau de ski lattice · Manuel d'utilisation · Projet GM5 INSA Strasbourg")
    c.drawRightString(A4[0] - 2 * cm, 1.2 * cm, f"{doc.page}")
    c.restoreState()


E = json.loads((ROOT / "data" / "etude_optimisation.json").read_text())
m0 = E["reference"]["masse_g"]
mw, ml, mh = E["bois_optimise"]["masse_g"], E["lattice_seul"]["masse_g"], E["hybride"]["masse_g"]

story = []
# ------------------------------------------------------------------ couverture
story += [Spacer(1, 3 * cm), P("Noyau de ski imprimé et segmenté en lattice", "title"),
          P("Conception optimisée avec l'intelligence artificielle", "sub"), Spacer(1, 0.6 * cm),
          P("<b>Manuel d'utilisation de l'application</b>", "sub"), Spacer(1, 1.2 * cm)]
story += image("accueil.png", width=W * 0.78, max_h=11 * cm)[:1]
story += [Spacer(1, 1 * cm),
          table([["Projet", "GM5, INSA Strasbourg : « Optimisation de la conception avec l'IA »"],
                 ["Enseignant", "H. Chibane"],
                 ["Application en ligne", args.url],
                 ["Lancement local", "pip install -r requirements.txt puis streamlit run app.py"]],
                [4 * cm, W - 4 * cm], header=False), PageBreak()]

# ------------------------------------------------------------------ 1. présentation
story += [P("1. Objet de l'application", "h1"),
          P("Un ski est une poutre sandwich : deux peaux rigides (fibre de verre, Titanal) séparées par un noyau léger, "
            "en bois en général. L'application étudie le remplacement de ce noyau par un <b>noyau imprimé en 3D</b>, "
            "découpé en <b>zones</b> (spatule, avant, fixation, arrière, talon) qui ont chacune leur topologie de "
            "lattice, leur matériau et leur densité."),
          P("<b>Question technique :</b> un tel noyau peut-il égaler un noyau bois en rigidité et en résistance tout "
            "en étant plus léger ? Et quelle part du gain vient vraiment du lattice ?", "box"),
          P("Ce que fait l'application", "h2"),
          bullets(["Calcule tous les paramètres d'évaluation (PE) d'une conception : masse, rigidités EI(x) et GJ(x), "
                   "fréquences propres, amortissement, pression de contact sur la neige, coefficients de sécurité de 4 modes "
                   "de ruine sur 2 cas de charge, règles de fabrication et segmentation selon la machine.",
                   "Compare chaque conception au même ski avec un noyau bois de série (peuplier).",
                   "Entraîne et valide des modèles de substitution (IA) sur un plan d'expériences, calcule la sensibilité "
                   "globale (indices de Sobol) et optimise avec NSGA-II. Chaque solution est revérifiée par le modèle physique.",
                   "Calibre les lois des lattices à partir d'essais et génère les fichiers STL (tronçons et éprouvettes)."]),
          P("Paramètres d'action (PA) et d'évaluation (PE)", "h2"),
          table([["PA", "Domaine"],
                 ["Topologie, par zone", "gyroïde, diamant, Schwarz-P (feuilles), gyroïde squelette, BCC, octet, nid d'abeille, plein"],
                 ["Matériau, par zone", "PA12 (SLS, MJF), PA11, PA12-CF (SLS, FDM), TPU ; ou bois plein (peuplier, paulownia, frêne)"],
                 ["Densité relative ρ̄, par zone", "0,10 à 0,60"],
                 ["Empilement", "peaux 0,5 à 1,5 mm ; Titanal 0 à 0,6 mm ; chants 1,5 à 5 mm ; noyau ×0,85 à ×1,40"],
                 ["Géométrie, chargement, machine", "réglables (cahier des charges par défaut : 1 750 mm, 128/85/112 mm, skieur de 80 kg)"]],
                [5 * cm, W - 5 * cm]),
          Spacer(1, 6),
          table([["PE", "Objectif"],
                 ["Masse du ski", "minimiser"],
                 ["Écart RMS au profil EI(x) de référence", "≤ 10 % (ou minimiser)"],
                 ["GJ(x) / référence", "≥ 85 % partout"],
                 ["Coefficient de sécurité mini (4 modes, cas A neige et B pont)", "≥ 1,0"],
                 ["Fabricabilité ; densité sous la fixation", "aucune violation ; ρ̄ ≥ 0,45"],
                 ["Amortissement η<sub>1</sub>, fréquence f<sub>1</sub>, stabilité, nombre de tronçons", "indicateurs ou objectifs au choix"]],
                [9 * cm, W - 9 * cm]),
          PageBreak()]

# ------------------------------------------------------------------ 2. accès
story += [P("2. Accès et installation", "h1"),
          P("En ligne", "h2"), P(f"Ouvrir l'adresse : <b>{args.url}</b>. Aucune installation n'est nécessaire. "
                                 "Au premier lancement, le serveur peut demander 30 à 60 s pour démarrer."),
          P("En local", "h2"),
          numbered(["Installer Python 3.12 à 3.15 (python.org).",
                    "Dans le dossier du projet : <font face='DV'>pip install -r requirements.txt</font>",
                    "Lancer : <font face='DV'>streamlit run app.py</font> ; le navigateur s'ouvre sur http://localhost:8501.",
                    "Vérifier le solveur : <font face='DV'>python -m pytest -q</font> (14 tests de validation)."]),
          P("Organisation de l'écran", "h2"),
          P("La barre latérale donne accès aux neuf pages, regroupées en quatre blocs : Projet, Conception, "
            "Intelligence artificielle, Fabrication et validation. Les pages partagent la même conception courante : "
            "une solution chargée depuis l'optimisation apparaît dans la page Conception, et une loi calibrée est "
            "utilisée partout ensuite."),
          P("Parcours conseillé", "h2"),
          numbered(["<b>Accueil</b> : question, démarche, PA et PE, résultats clés.",
                    "<b>Comprendre le sandwich</b> : rôle du noyau, effet du cisaillement, carte des modes de ruine.",
                    "<b>Conception et simulation</b> : modifier une conception et lire ses PE.",
                    "<b>Bases de données</b> : carte d'Ashby, tables modifiables.",
                    "<b>Plan d'expériences et substituts</b> : entraîner et comparer les modèles d'IA.",
                    "<b>Optimisation multi-objectif</b> : front de Pareto vérifié, part du gain due au lattice.",
                    "<b>Calibrage par les essais</b> : éprouvette STL, import des essais, nouvelle loi.",
                    "<b>Segmentation et STL</b> : découpage pour la machine et export.",
                    "<b>Validation, hypothèses, sources</b>."]),
          PageBreak()]

# ------------------------------------------------------------------ 3. pages
story += page_section("accueil", "3. Page « Accueil et démarche »",
                      "La page d'accueil pose la question technique, résume les résultats de l'étude complète et "
                      "détaille la démarche, les PA et les PE.", None)

story += page_section(
    "conception", "4. Page « Conception et simulation »",
    "C'est la page centrale. Le haut de la page contient les PA (formulaire), le bas les PE comparés au ski bois de série.",
    ["Ouvrir le panneau ① « Paramètres d'action ». L'onglet <b>Noyau (zones)</b> affiche un tableau : pour chaque zone, "
     "choisir la topologie et le matériau dans les listes, saisir la densité relative ρ̄ et, si besoin, la taille de cellule "
     "(0 = automatique). La colonne « Fin (% L) » déplace les bornes des zones.",
     "Régler si besoin l'empilement (peaux, Titanal, chants, épaisseur), la géométrie, le chargement (masse du skieur, "
     "facteurs des cas A et B, raideur de la neige, coefficient de sécurité visé) et la machine préférée.",
     "Cliquer sur <b>Appliquer et recalculer</b> (≈ 0,1 s).",
     "Lire les PE : chaque valeur est comparée au ski bois de série. Les cinq encadrés verts ou rouges indiquent si les "
     "critères sont respectés.",
     "Ouvrir les onglets de résultats pour le détail (voir pages suivantes). Télécharger la conception en JSON pour la "
     "retrouver plus tard, ou charger une conception prête."],
    ["Les PA ne sont pris en compte qu'après un clic sur « Appliquer et recalculer ».",
     "Un bois ne peut pas être en lattice : choisir « Plein » avec un bois.",
     "La spatule et le talon ne font que 2 à 3 mm d'épaisseur : un lattice n'y passe pas (paroi mini de 0,8 mm en SLS). "
     "L'onglet Fabricabilité l'indique."])

story += [P("4 bis. Les onglets de résultats", "h1")]
for img, title, txt in (
        ("conc_rigidites.png", "Rigidités", "EI(x) et GJ(x) de la conception (bleu) et de la référence bois (gris). La courbe en "
         "pointillés est la part du noyau dans EI : faible pour un lattice. La rigidité vient des peaux ; le noyau sert à les écarter."),
        ("conc_neige.png", "Neige et moments", "Pression de contact du ski posé sur la neige sous la charge du cas A (fondation de "
         "Winkler unilatérale, cambre prise en compte) et moments fléchissants des cas A (neige) et B (pont)."),
        ("conc_modes.png", "Vibrations", "Trois premiers modes de flexion du ski libre, avec leur fréquence et leur amortissement "
         "modal η calculé par la méthode de l'énergie de déformation modale."),
        ("conc_securite.png", "Sécurité", "Coefficient de sécurité le long du ski pour les 4 modes de ruine (échelle log). La ligne "
         "rouge est le coefficient visé. Le cas B (pont) est en général dimensionnant.")):
    story += [KeepTogether([P(title, "h2"), *image(img, max_h=9.5 * cm), P(txt, "small"), Spacer(1, 6)])]
story.append(PageBreak())

story += page_section(
    "bases", "5. Page « Bases de données »",
    "Trois tables CSV alimentent tous les calculs : matériaux (avec leurs sources), topologies de lattice (coefficients "
    "C et n des lois de Gibson-Ashby P*/Ps = C·ρ̄<super>n</super>) et machines (volume, paroi mini, ouverture mini).",
    ["Choisir un matériau pour afficher la carte d'Ashby : modules E<sub>x</sub> et G<sub>xz</sub> des lattices en fonction de "
     "leur masse volumique, comparés aux bois.",
     "Ouvrir l'onglet d'une table ; modifier des cellules ou ajouter des lignes.",
     "Cliquer sur <b>Appliquer les modifications</b> : la base de la session est mise à jour.",
     "Télécharger le CSV pour le conserver, ou importer un CSV complet (mêmes colonnes)."],
    ["Les modifications valent pour la session en cours. Pour les rendre permanentes, remplacer le fichier dans data/.",
     "À masse égale, le bois reste au-dessus des lattices polymères : c'est un résultat important de l'étude."])

story += page_section(
    "ia", "6. Page « Plan d'expériences et substituts »",
    "Le modèle physique coûte 20 à 50 ms par conception : trop lent pour une analyse de sensibilité (≈ 20 000 évaluations) "
    "ou une optimisation riche. On l'apprend donc avec des modèles de substitution, dont on mesure la qualité.",
    ["Le plan livré (2 500 conceptions, hypercube latin, 19 PA) est chargé automatiquement. Il est possible d'en générer un "
     "nouveau ou d'en importer un.",
     "Choisir les modèles à comparer (polynôme d'ordre 2 + Ridge, forêt aléatoire, réseau de neurones MLP, processus gaussien) "
     "et cliquer sur <b>Entraîner et valider</b> (≈ 30 à 60 s).",
     "Lire le tableau des R² en validation croisée à 5 plis, les temps et l'accélération par rapport au modèle physique. "
     "Le meilleur modèle est proposé pour l'optimisation.",
     "Examiner les graphiques de parité.",
     "Choisir un PE et cliquer sur <b>Calculer les indices de Sobol</b>.",
     "En bas de page, comparer le substitut au modèle physique sur la conception courante."],
    ["Les entrées des modèles sont des descripteurs physiques (masse volumique, log E, log G, log τ, η de chaque zone), et "
     "non un codage one-hot : le modèle peut raisonner sur un matériau ajouté à la base.",
     "Le coefficient de sécurité et l'écart au profil EI sont les PE les plus difficiles à apprendre : ce sont des minimums "
     "le long du ski, donc des fonctions non lisses."])
story += [P("Lecture des résultats d'IA", "h2"), *image("ia_sobol.png", max_h=9 * cm),
          P("Exemple : pour la masse, l'épaisseur des peaux et celle du Titanal dominent, devant les choix du noyau. "
            "C'est cohérent avec la conclusion de l'optimisation : l'empilement pèse plus que le lattice.", "small"),
          PageBreak()]

story += page_section(
    "optimisation", "7. Page « Optimisation multi-objectif »",
    "NSGA-II cherche les meilleurs compromis entre deux objectifs (par défaut la masse et l'écart au profil de rigidité), "
    "sous contraintes. Toutes les solutions proposées sont recalculées par le modèle physique.",
    ["Choisir l'<b>espace de conception</b> : hybride (bois ou lattice par zone), lattice seul, ou bois seul.",
     "Choisir les objectifs, les seuils des contraintes, l'évaluateur (substitut + vérification, ou modèle physique), "
     "la population, les générations, le nombre de relances et de cycles d'enrichissement.",
     "Cliquer sur <b>Lancer l'optimisation</b> (≈ 20 s par cycle avec le substitut).",
     "Lire le bilan : solutions proposées, admissibles après vérification, front vérifié. Le graphique montre le front "
     "de Pareto vérifié (bleu), les prédictions du substitut (cercles gris) et les solutions rejetées (croix rouges).",
     "Choisir une solution et la <b>charger</b> dans la page Conception pour l'examiner.",
     "Optionnel : <b>enrichir le plan</b> avec les solutions vérifiées puis relancer (apprentissage actif).",
     "Cliquer sur <b>Optimiser le ski bois</b> pour obtenir la référence équitable, puis lire la décomposition du gain."],
    ["Le substitut est souvent optimiste sur le front : c'est pourquoi la vérification physique et la marge sur les "
     "contraintes sont indispensables.",
     "Le problème est mixte (choix discrets par zone) : plusieurs relances et cycles d'enrichissement améliorent nettement le résultat.",
     "Le panneau « Résultats de l'étude de référence » donne les résultats d'une étude complète calculée hors ligne et "
     "permet de charger ses conceptions."])

story += page_section(
    "calibrage", "8. Page « Calibrage par les essais »",
    "Les coefficients des lattices viennent de la littérature : ils doivent être recalés sur des éprouvettes imprimées "
    "avec la machine et la matière réellement utilisées.",
    ["Choisir la topologie, la densité visée, la cellule et le nombre de cellules, puis <b>Générer l'éprouvette</b>. "
     "L'appli calcule la surface implicite, ajuste l'iso-valeur pour obtenir la densité visée et maille par marching cubes.",
     "Télécharger le STL, imprimer au moins 3 densités × 3 répétitions, faire des essais de compression.",
     "Importer le CSV d'essais (colonnes topologie, materiau, rho_rel, E_MPa, sigma_MPa), ou utiliser le jeu de démonstration.",
     "Choisir le couple topologie / matériau et la propriété ; lire la loi calibrée (moindres carrés et bayésienne), son "
     "intervalle de confiance et sa bande de prédiction.",
     "Cliquer sur <b>Appliquer la loi calibrée à la base</b> : toutes les pages utilisent la nouvelle loi."],
    ["Le jeu de démonstration est <b>synthétique</b> : il sert à illustrer la méthode, ce ne sont pas des mesures.",
     "Après un calibrage, régénérer le plan d'expériences avant de réutiliser l'IA."])

story += page_section(
    "fabrication", "9. Page « Segmentation et STL »",
    "Un noyau de 1,75 m ne tient dans aucune machine de frittage : il est découpé en tronçons collés.",
    ["Choisir l'orientation des tronçons dans la machine (diagonale 3D ou à plat).",
     "Lire le nombre de tronçons et de jonctions, la longueur maxi et les machines utilisées.",
     "Vérifier sur le schéma qu'aucune jonction ne tombe dans la zone de fixation (en rouge).",
     "Télécharger le ZIP : un STL par tronçon (volume enveloppe, en mm) et un fichier LISEZMOI avec les zones."],
    ["Règles : coupure à chaque changement de matériau, tronçon ≤ longueur maxi de sa machine (marge 20 mm), "
     "aucune jonction à ± 50 mm de la zone de chaussure.",
     "Les zones en bois sont usinées : elles ne sont pas limitées par une machine d'impression."])

story += page_section(
    "validation", "10. Page « Validation, hypothèses, sources »",
    "Cette page montre que le solveur retrouve les solutions analytiques, que le ski de référence a des ordres de grandeur "
    "réalistes, et liste les hypothèses et les sources.", None)

# ------------------------------------------------------------------ 11. exemples reproductibles
story += [P("11. Exemples reproductibles", "h1"),
          P("Les valeurs ci-dessous sont obtenues avec les bases et le plan d'expériences livrés. Les optimisations "
            "dépendent du hasard (graines) : les résultats peuvent varier de quelques pourcents d'un lancement à l'autre."),
          P("Exemple 1 : d'un lattice naïf à une conception admissible", "h2"),
          numbered(["Page Conception, liste « Conceptions prêtes » : charger <b>Ski lattice naïf (point de départ)</b>. "
                    "Lire : masse ≈ 2 047 g, écart EI ≈ 15 %, SF ≈ 0,95 (rupture des peaux, cas B), non fabricable "
                    "(parois trop minces dans les zones avant et arrière).",
                    "Charger <b>Ski bois de série (référence)</b> : masse ≈ 2 077 g, SF ≈ 1,06.",
                    f"Charger <b>Hybride bois / lattice optimisé (étude)</b> : masse ≈ {mh:.0f} g, écart EI ≈ 10 %, "
                    "SF ≈ 1,11, fabricable ; les cinq encadrés sont verts."]),
          P("Exemple 2 : qualité des substituts", "h2"),
          numbered(["Page Plan d'expériences et substituts, garder le plan livré et les 4 modèles, cliquer sur Entraîner et valider.",
                    "Résultat attendu : R² moyen ≈ 0,97 pour le réseau de neurones et ≈ 0,96 à 0,97 pour le polynôme et le "
                    "processus gaussien ; la forêt aléatoire est nettement moins bonne sur la masse.",
                    "Calculer les indices de Sobol pour « Masse du ski » : peaux et Titanal en tête."]),
          P("Exemple 3 : optimisation et part du lattice", "h2"),
          numbered(["Page Optimisation, réglages par défaut (hybride, masse + écart EI, MLP), 3 cycles d'enrichissement, Lancer.",
                    "Résultat attendu : front vérifié entre ≈ 1 700 et 1 900 g selon les graines et le nombre de cycles.",
                    f"Cliquer sur Optimiser le ski bois : ≈ {mw:.0f} g (paulownia partout, peaux minces)."]),
          P("Exemple 4 : calibrage", "h2"),
          numbered(["Page Calibrage, Utiliser le jeu d'essais de démonstration, couple Gyroïde (feuille) · PA12, propriété E.",
                    "Résultat : C ≈ 0,49 et n ≈ 1,49 (IC 95 % sur n : 1,34 à 1,65), contre C = 0,55 et n = 1,25 dans la base. "
                    "Les lois « vraies » utilisées pour générer ce jeu (C = 0,42, n = 1,38) sont dans l'intervalle.",
                    "Appliquer la loi : les PE des zones en gyroïde PA12 changent dans la page Conception."]),
          PageBreak()]

# ------------------------------------------------------------------ 12. résultats
story += [P("12. Résultats de l'étude et conclusion", "h1"),
          table([["Conception (mêmes contraintes)", "Masse", "vs série"],
                 ["Ski bois de série (peuplier)", f"{m0:.0f} g", "—"],
                 ["Bois optimisé (empilement + essence par zone)", f"{mw:.0f} g", f"{mw - m0:+.0f} g"],
                 ["Lattice imprimé seul, optimisé", f"{ml:.0f} g", f"{ml - m0:+.0f} g"],
                 ["Hybride bois / lattice, optimisé", f"{mh:.0f} g", f"{mh - m0:+.0f} g"]],
                [10 * cm, 3 * cm, W - 13 * cm]),
          Spacer(1, 8),
          P("Conclusion", "h2"),
          bullets([f"L'essentiel du gain ({mw - m0:+.0f} g) vient de l'<b>empilement</b> et du choix d'une <b>essence légère</b> (paulownia).",
                   f"Un noyau entièrement imprimé est {ml - mw:+.0f} g plus lourd que le bois optimisé : la spatule et le talon "
                   "doivent être imprimés pleins (trop minces pour un lattice), et un polymère est moins efficace que le bois à masse égale.",
                   f"Le lattice n'est utile que dans les zones peu sollicitées (avant et arrière) : le noyau hybride gagne "
                   f"{mw - mh:.0f} g sur le bois optimisé, du même ordre que l'incertitude sur les coefficients de Gibson-Ashby.",
                   "L'intérêt du lattice est donc ailleurs que dans la masse seule : densité réglable localement, fabrication sans "
                   "outillage, intégration de fonctions (inserts, canaux, amortisseurs). Le calibrage par les essais est l'étape "
                   "qui permettrait de trancher."]),
          PageBreak()]

# ------------------------------------------------------------------ 13. limites, dépannage
story += [P("13. Limites et dépannage", "h1"),
          P("Limites du modèle", "h2"),
          bullets(["Poutre 1D de Timoshenko : pas d'effets transverses, pas de couplage flexion-torsion.",
                   "Lattice homogénéisé (Gibson-Ashby) : valable si la cellule est petite devant l'épaisseur.",
                   "Coefficients C et n de la littérature : à calibrer ; anisotropie d'impression ignorée sauf pour le PA12-CF.",
                   "Deux cas de charge statiques ; pas de fatigue, de choc ni de prise de carre en virage.",
                   "Ancrage des vis traité par une règle de densité ; jonctions des tronçons supposées parfaites.",
                   "Substituts valables seulement dans le domaine du plan d'expériences."]),
          P("Dépannage", "h2"),
          table([["Symptôme", "Solution"],
                 ["Les PE ne changent pas après une modification", "Cliquer sur « Appliquer et recalculer »."],
                 ["« Aucune solution admissible »", "Relâcher une contrainte (écart EI, GJ) ou augmenter les générations."],
                 ["Optimisation lente", "Utiliser le substitut plutôt que le modèle physique ; réduire population et relances."],
                 ["Fabricable ? = non", "Onglet Fabricabilité : augmenter ρ̄ ou la cellule, ou passer la zone en plein."],
                 ["Erreur à l'import d'un CSV", "Vérifier les noms de colonnes (identiques au fichier téléchargé)."],
                 ["Appli en ligne lente au démarrage", "Le serveur gratuit se met en veille : attendre 30 à 60 s."]],
                [6.5 * cm, W - 6.5 * cm])]

doc = SimpleDocTemplate(args.out, pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm, topMargin=2 * cm, bottomMargin=2 * cm,
                        title="Manuel d'utilisation : noyau de ski lattice et IA", author="Projet GM5 INSA Strasbourg")
doc.build(story, onFirstPage=footer, onLaterPages=footer)
for f in CAP.glob("_slice_*.png"):
    f.unlink()
print("->", args.out)
