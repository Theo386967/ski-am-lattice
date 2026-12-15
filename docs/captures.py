"""Captures d'écran commentées pour le manuel (Playwright). L'appli doit tourner sur localhost:8501.

Usage : python docs/captures.py
"""
import json
import time
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
from playwright.sync_api import sync_playwright

OUT = Path(__file__).resolve().parent / "captures"
OUT.mkdir(exist_ok=True)
URL = "http://localhost:8501"
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"


def wait(pg, extra=1.5, maxs=240):
    time.sleep(1.5)
    for _ in range(maxs):
        if pg.locator('[data-testid="stStatusWidget"]').count() == 0:
            break
        time.sleep(1)
    time.sleep(extra)


def tall(pg):
    h = pg.evaluate("() => { const m = document.querySelector('[data-testid=\"stMain\"]'); return m ? m.scrollHeight : 2000 }")
    pg.set_viewport_size({"width": 1440, "height": min(int(h) + 40, 15000)})
    time.sleep(2.5)


def shot(pg, name, callouts):
    """callouts : liste de (locator, texte). Dessine des pastilles numérotées sur la capture."""
    tall(pg)
    path = OUT / f"{name}.png"
    pg.screenshot(path=str(path), full_page=True)
    boxes = []
    for loc, txt in callouts:
        try:
            b = loc.first.bounding_box()
        except Exception:  # noqa: BLE001
            b = None
        boxes.append((b, txt))
    im = Image.open(path).convert("RGB")
    im = im.crop((300, 0, im.width, im.height))       # retire la barre latérale
    d = ImageDraw.Draw(im)
    f = ImageFont.truetype(FONT, 26)
    legend = []
    k = 0
    for b, txt in boxes:
        if not b:
            continue
        k += 1
        x, y = b["x"] - 300, b["y"]
        d.rectangle([x - 4, y - 4, x + b["width"] + 4, y + b["height"] + 4], outline=(209, 73, 91), width=3)
        cx, cy = max(x - 6, 22), max(y - 6, 22)
        d.ellipse([cx - 20, cy - 20, cx + 20, cy + 20], fill=(209, 73, 91))
        d.text((cx, cy), str(k), fill="white", font=f, anchor="mm")
        legend.append(txt)
    im.save(path)
    pg.set_viewport_size({"width": 1440, "height": 1000})
    return {"image": path.name, "legende": legend}


def el(pg, name, loc):
    """Capture d'un seul élément (découpé dans une capture pleine page)."""
    tall(pg)
    tmp = OUT / "_tmp.png"
    pg.screenshot(path=str(tmp), full_page=True)
    b = loc.first.bounding_box()
    im = Image.open(tmp)
    im.crop((int(b["x"]) - 4, int(b["y"]) - 4, int(b["x"] + b["width"]) + 4, int(b["y"] + b["height"]) + 4)).save(OUT / f"{name}.png")
    tmp.unlink()
    pg.set_viewport_size({"width": 1440, "height": 1000})
    return name + ".png"


meta = {}
with sync_playwright() as p:
    b = p.chromium.launch()
    pg = b.new_page(viewport={"width": 1440, "height": 1000})

    pg.goto(f"{URL}/"); wait(pg)
    meta["accueil"] = shot(pg, "accueil", [
        (pg.get_by_text("La question technique"), "La question technique traitée par le projet"),
        (pg.locator('[data-testid="stMetric"]'), "Résultats clés de l'étude complète (masses comparées)"),
        (pg.locator('[data-testid="stGraphVizChart"]'), "Démarche : de la base de données au calibrage, en boucle"),
        (pg.get_by_text("Paramètres d'action (PA)", exact=True), "Tableau des PA et de leurs domaines"),
        (pg.get_by_text("Paramètres d'évaluation (PE) et objectifs"), "Tableau des PE et des objectifs"),
    ])

    pg.goto(f"{URL}/conception"); wait(pg)
    meta["conception"] = shot(pg, "conception", [
        (pg.get_by_role("tab", name="Noyau (zones)"), "Onglets des PA : noyau, empilement, géométrie, chargement, fabrication"),
        (pg.locator('[data-testid="stDataFrame"]'), "Tableau des zones : topologie, matériau, ρ̄, cellule (modifiable)"),
        (pg.get_by_role("button", name="Appliquer et recalculer"), "Recalcul après modification"),
        (pg.get_by_text("Conceptions prêtes"), "Charger une conception prête (naïve, série, résultats de l'étude)"),
        (pg.locator('[data-testid="stMetric"]'), "PE comparés au ski bois de série (flèche verte = mieux)"),
        (pg.locator('[data-testid="stAlertContainer"]'), "Vérification des 5 critères (vert = respecté)"),
        (pg.get_by_role("tab", name="Géométrie et zones"), "Onglets de résultats détaillés"),
    ])
    out = {}
    for tab, nm in (("Rigidités", "conc_rigidites"), ("Neige et moments", "conc_neige"),
                    ("Vibrations", "conc_modes"), ("Sécurité", "conc_securite")):
        pg.get_by_role("tab", name=tab).click(); time.sleep(2)
        idx = {"Rigidités": 2, "Neige et moments": 3, "Vibrations": 4, "Sécurité": 5}[tab]
        out[nm] = el(pg, nm, pg.locator('[data-testid="stPlotlyChart"]').nth(idx))
    meta["conception_onglets"] = out

    pg.goto(f"{URL}/comprendre"); wait(pg)
    meta["comprendre"] = {"carte": el(pg, "comprendre_carte", pg.locator('[data-testid="stPlotlyChart"]').nth(1))}

    pg.goto(f"{URL}/bases"); wait(pg)
    meta["bases"] = shot(pg, "bases", [
        (pg.locator('[data-testid="stSelectbox"]'), "Choix du matériau de la carte d'Ashby"),
        (pg.locator('[data-testid="stPlotlyChart"]'), "Carte d'Ashby : lattices (courbes) et bois (losanges)"),
        (pg.get_by_role("tab", name="Matériaux"), "Les trois tables : matériaux, topologies, machines"),
        (pg.locator('[data-testid="stDataFrame"]'), "Table modifiable (ajout de lignes possible)"),
        (pg.get_by_role("button", name="Appliquer les modifications"), "Appliquer les modifications à la session"),
    ])

    pg.goto(f"{URL}/ia_substituts"); wait(pg)
    pg.get_by_role("button", name="Entraîner et valider").click(); wait(pg, 3)
    pg.get_by_role("button", name="Calculer les indices de Sobol").click(); wait(pg, 3)
    meta["ia"] = shot(pg, "ia", [
        (pg.get_by_role("button", name="Générer un nouveau plan"), "Générer un nouveau plan d'expériences (hypercube latin)"),
        (pg.locator('[data-testid="stMetric"]'), "Taille du plan, nombre de PA, de PE appris, de points admissibles"),
        (pg.get_by_role("button", name="Entraîner et valider"), "Validation croisée à 5 plis des 4 modèles"),
        (pg.get_by_text("Coefficient de détermination R²"), "Tableau des R² par PE et par modèle"),
        (pg.get_by_text("Meilleur modèle en moyenne"), "Modèle retenu pour l'optimisation"),
        (pg.locator('[data-testid="stPlotlyChart"]').nth(1), "Graphiques de parité (prédiction / modèle physique)"),
        (pg.locator('[data-testid="stPlotlyChart"]').nth(2), "Indices de Sobol (sensibilité globale)"),
    ])
    meta["ia_el"] = {"parite": el(pg, "ia_parite", pg.locator('[data-testid="stPlotlyChart"]').nth(1)),
                     "sobol": el(pg, "ia_sobol", pg.locator('[data-testid="stPlotlyChart"]').nth(2))}

    pg.goto(f"{URL}/optimisation"); wait(pg)
    pg.get_by_role("button", name="Lancer l'optimisation").click(); wait(pg, 3)
    pg.get_by_role("button", name="Optimiser le ski bois").click(); wait(pg, 3)
    meta["optimisation"] = shot(pg, "optimisation", [
        (pg.get_by_text("Espace de conception"), "Espace de conception : hybride, lattice seul ou bois seul"),
        (pg.get_by_text("Objectifs (2 conseillés)"), "Objectifs et contraintes"),
        (pg.get_by_text("Évaluateur"), "Évaluateur : substitut + vérification, ou modèle physique"),
        (pg.get_by_role("button", name="Lancer l'optimisation"), "Lancer NSGA-II"),
        (pg.locator('[data-testid="stMetric"]'), "Bilan : solutions proposées, admissibles après vérification"),
        (pg.locator('[data-testid="stPlotlyChart"]').nth(0), "Front de Pareto vérifié (+ prédictions du substitut)"),
        (pg.get_by_role("button", name="Charger cette solution"), "Charger une solution dans la page Conception"),
        (pg.get_by_role("button", name="Enrichir le plan avec ces solutions"), "Apprentissage actif : enrichir le plan"),
        (pg.locator('[data-testid="stPlotlyChart"]').nth(1), "Décomposition du gain : empilement vs lattice"),
    ])
    meta["opt_el"] = {"pareto": el(pg, "opt_pareto", pg.locator('[data-testid="stPlotlyChart"]').nth(0)),
                      "cascade": el(pg, "opt_cascade", pg.locator('[data-testid="stPlotlyChart"]').nth(1))}

    pg.goto(f"{URL}/calibrage"); wait(pg)
    pg.get_by_role("button", name="Générer l'éprouvette").click(); wait(pg, 3)
    pg.get_by_role("button", name="Utiliser le jeu d'essais de démonstration").click(); wait(pg, 3)
    meta["calibrage"] = shot(pg, "calibrage", [
        (pg.get_by_text("Topologie", exact=True), "Paramètres de l'éprouvette (topologie, ρ̄, cellule)"),
        (pg.locator('[data-testid="stPlotlyChart"]').nth(0), "Aperçu 3D du lattice réel"),
        (pg.get_by_role("button", name="Télécharger le STL de l'éprouvette"), "STL prêt à imprimer"),
        (pg.get_by_role("button", name="Utiliser le jeu d'essais de démonstration"), "Importer les essais (ou jeu de démonstration)"),
        (pg.locator('[data-testid="stPlotlyChart"]').nth(1), "Loi calibrée, bande de prédiction 95 % et loi d'origine"),
        (pg.get_by_role("button", name="Appliquer la loi calibrée à la base (session)"), "Mettre à jour la base"),
    ])
    meta["calib_el"] = {"eprouvette": el(pg, "calib_eprouvette", pg.locator('[data-testid="stPlotlyChart"]').nth(0)),
                        "loi": el(pg, "calib_loi", pg.locator('[data-testid="stPlotlyChart"]').nth(1))}

    pg.goto(f"{URL}/fabrication"); wait(pg)
    meta["fabrication"] = shot(pg, "fabrication", [
        (pg.get_by_text("Orientation des tronçons dans la machine"), "Orientation des tronçons (longueur maxi)"),
        (pg.locator('[data-testid="stMetric"]'), "Tronçons, jonctions, longueur maxi, machines"),
        (pg.locator('[data-testid="stPlotlyChart"]'), "Découpage le long du ski (zone de fixation en rouge)"),
        (pg.locator('[data-testid="stDataFrame"]'), "Détail de chaque tronçon"),
        (pg.get_by_role("button", name="Télécharger les tronçons (ZIP de STL + LISEZMOI)"), "Export ZIP des STL"),
    ])

    pg.goto(f"{URL}/validation"); wait(pg)
    meta["validation"] = shot(pg, "validation", [
        (pg.locator('[data-testid="stDataFrame"]').nth(0), "Solveur EF comparé aux solutions analytiques"),
        (pg.locator('[data-testid="stDataFrame"]').nth(1), "Plausibilité du ski bois de référence"),
        (pg.get_by_text("3. Hypothèses et limites assumées"), "Hypothèses et limites"),
        (pg.get_by_text("4. Sources"), "Sources"),
    ])
    b.close()
(OUT / "meta.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False))
print(json.dumps(meta, indent=1, ensure_ascii=False))
