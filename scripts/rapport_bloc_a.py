"""Genere le rapport de synthese du bloc A (Word). Les chiffres sont ceux des fichiers outputs/ au 30/11/2026."""
from pathlib import Path

import pandas as pd
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
d = Document()
sec = d.sections[0]
sec.page_height, sec.page_width = Cm(29.7), Cm(21)
sec.left_margin = sec.right_margin = Cm(2.2)
sec.top_margin = sec.bottom_margin = Cm(2)
st = d.styles["Normal"]
st.font.name, st.font.size = "Calibri", Pt(10.5)
st.paragraph_format.space_after = Pt(5)
for n, s in (("Heading 1", 15), ("Heading 2", 12)):
    d.styles[n].font.name, d.styles[n].font.size = "Calibri", Pt(s)
    d.styles[n].font.color.rgb = RGBColor(0x1F, 0x3A, 0x5F)

# numero de page en pied
p = sec.footer.paragraphs[0]
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
fld = OxmlElement("w:fldSimple")
fld.set(qn("w:instr"), "PAGE")
p._p.append(fld)


def H1(t): d.add_heading(t, 1)
def H2(t): d.add_heading(t, 2)
def P(t): return d.add_paragraph(t)


def B(items):
    for x in items:
        d.add_paragraph(x, style="List Bullet")


def T(rows, widths):
    t = d.add_table(rows=len(rows), cols=len(rows[0]))
    t.style = "Light Grid Accent 1"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, row in enumerate(rows):
        for j, val in enumerate(row):
            c = t.cell(i, j)
            c.width = Cm(widths[j])
            c.text = str(val)
            for q in c.paragraphs:
                q.paragraph_format.space_after = 0
                for r in q.runs:
                    r.font.size = Pt(9)
    head = t.rows[0]._tr.get_or_add_trPr()
    h = OxmlElement("w:tblHeader")
    head.append(h)
    d.add_paragraph()


def FIG(name, caption, width=None, height=None):
    path = OUT / name
    if not path.exists():
        return
    d.add_picture(str(path), width=Cm(width) if width else None, height=Cm(height) if height else None)
    d.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    c = d.add_paragraph(caption)
    c.alignment = WD_ALIGN_PARAGRAPH.CENTER
    c.runs[0].italic = True
    c.runs[0].font.size = Pt(9)


# ------------------------------------------------------------------ titre
t = d.add_heading("Bloc A — Caractérisation géologique et séquentielle du champ de Volve", 0)
for r in t.runs:
    r.font.size = Pt(20)
P("Rapport de synthèse — 30 novembre 2026. Projet intégré : de la stratigraphie séquentielle à la prédiction de production.")

H1("1. Résumé")
P("Le bloc A construit le cadre géologique de la Formation Hugin à partir des diagraphies de 20 puits de Volve. "
  "La chaîne de traitement est en place et reproductible. Ses résultats sont inégaux, et la validation géologique reste à faire.")
T([["Volet", "Résultat principal", "Appréciation"],
   ["Base de données", "21 puits, 2,6 millions de valeurs, sommets, déviation de 24 puits", "Solide"],
   ["Faciès supervisés (ML)", "Sable contre boue : AUC 0,83 sur les faciès de référence", "Utilisable avec réserves"],
   ["Électrofaciès", "5 groupes stables", "Descriptifs des logs, pas des milieux de dépôt"],
   ["Surfaces automatiques", "Toit et base du Hugin retrouvés ; zonation interne non retrouvée", "Insuffisant à l'intérieur du réservoir"],
   ["Interprétation assistée", "Propositions intégrées sur 19 puits", "En attente de la revue du géologue"]], [3.8, 8.2, 4.6])

H1("2. Objectif et hypothèse")
P("Le bloc A fournit faciès, paraséquences, surfaces et cortèges par puits aux blocs B (réservoir) et C (production).")
P("H1 : une interprétation séquentielle proposée par un assistant à partir des diagraphies est retenue en grande partie "
  "par le géologue après vérification, et réduit le temps d'interprétation.")
P("Critère fixé avant la revue : au moins 70 % des propositions retenues, c'est-à-dire acceptées telles quelles ou "
  "déplacées de 3 m au plus sans changer de type. Un puits (15/9-F-5) interprété sans proposition sert de contrôle.")
P("Statut : H1 n'est pas encore testée. L'hypothèse initiale portait sur les faciès par ML ; les mesures de faciès sont "
  "conservées comme contrôle de qualité. H2 (qualité par cortège) relève du bloc B.")

H1("3. Données")
T([["Donnée", "Contenu et usage"],
   ["Diagraphies Volve", "GR, densité, neutron, résistivité, sonique (LAS et DLIS) ; 20 puits exploitables"],
   ["FORCE 2020", "98 puits norvégiens avec lithologie étiquetée ; entraînement"],
   ["Sommets d'Equinor", "309 sommets sur 21 puits"],
   ["Relevés de déviation", "24 puits, extraits d'un export OpenWorks"],
   ["Exports RMS", "Trajectoire, zonation du Hugin et faciès des puits 15/9-19 (3 puits)"],
   ["Faciès de référence", "Faciès génétiques GM09 sur 10 puits ; lithologie SFINX sur 15/9-19A"],
   ["Rapports", "Découverte 15/9-19 SR (1993), plan de développement (2005), biostratigraphie, VSP de F-15A"]], [4.2, 12.4])
P("Contrôle des profondeurs verticales : écart maximal de 0,7 m contre le VSP de F-15A, 0,01 m contre les sommets et "
  "1,0 m contre les exports RMS. F-7, F-9 et F-9A n'ont pas de diagraphies pétrophysiques.")
P("Les puits ne sont pas indépendants : plusieurs sont des déviations d'un même puits parent (F-1, F-11, F-15, 15/9-19). "
  "Les validations « par puits » sur Volve sont donc plus optimistes qu'elles ne le paraissent.")

H1("4. Préparation et contrôle qualité")
B(["Valeurs hors bornes physiques écartées, petits trous interpolés, washouts signalés (0 à 0,6 % des points).",
   "Gamma ray normalisé par percentiles vers un puits de référence, sur la partie profonde (≥ 2 700 m MD).",
   "Densité et neutron absents de 50 à 90 % de la hauteur totale des puits F-1 et F-11 (mesurés en partie basse seulement) ; "
   "sonique très incomplet sur plusieurs puits."])
FIG("s4_crossplots.png", "Figure 1 — Crossplots densité-neutron, GR-résistivité et GR-densité (puits chargés à l'étape S4).", width=16)

H1("5. Faciès par apprentissage supervisé")
P("La validation est toujours faite par puits, pour éviter les scores gonflés par des échantillons voisins.")
T([["Modèle (validation par puits sur FORCE 2020)", "Exactitude", "F1 macro"],
   ["Random Forest, 12 classes", "0,58", "0,27"],
   ["XGBoost, 12 classes", "0,64", "0,30"],
   ["XGBoost final : Jurassique, 6 classes", "0,68", "0,43"]], [10, 3, 3])
P("Les deux premières lignes et la troisième ne sont pas comparables (nombre de classes différent).")
P("Le levier d'amélioration le plus net est de restreindre l'entraînement aux groupes jurassiques de FORCE "
  "(Dunlin, Vestland, Viking) : l'AUC sable/boue sur Volve passe d'environ 0,79 à 0,83–0,86. Le contexte multi-échelles "
  "et le lissage dégradent les résultats. Cette configuration a été choisie sur la même vérité terrain que celle qui "
  "l'évalue : le gain peut être surestimé.")
H2("Évaluation sur Volve")
B(["Faciès génétiques GM09, 10 puits : AUC 0,83 (moyenne par puits 0,85). La référence est sableuse à 95 %, "
   "l'exactitude brute n'a donc pas de sens.",
   "15/9-19A, lithologie SFINX dans les intervalles carottés : exactitude 0,81 sur 178 échantillons, inférieure à la règle "
   "« toujours sable » (0,93). Hors carotte : 0,54 sur 444 échantillons, d'origine non documentée.",
   "Niveaux cimentés du modèle RMS : 91 % classés en sable ; seuls 9 % reconnus comme carbonate.",
   "Les faciès GM09 et ceux du modèle RMS concordent très peu (2 % sur 15/9-19A, 33 % sur 15/9-19 SR) : "
   "il n'existe pas une vérité terrain unique."])
P("Sur les 153 328 échantillons classés : sable 77 %, silt 10 %, carbonate 7 %, argile 6 %.")
FIG("s6d_confusion_force_jurassique.png", "Figure 2 — Matrice de confusion du modèle final (FORCE jurassique).", width=11)

H1("6. Électrofaciès")
P("K-means et classification hiérarchique sur GR, densité, neutron et résistivité. Cinq groupes (silhouette 0,42), "
  "K-means stable entre graines (ARI 1,00), accord avec la classification hiérarchique de 0,81.")
T([["Groupe", "Part", "Signature", "Lecture proposée"],
   ["EF0", "43 %", "GR 15, RHOB 2,56, NPHI 0,11", "Grès compact, en partie cimenté"],
   ["EF1", "16 %", "GR 24, RHOB 2,25, résistif", "Grès poreux, huile probable"],
   ["EF3", "16 %", "GR 23, RHOB 2,27, conducteur", "Grès poreux, eau possible (non prouvé)"],
   ["EF4", "21 %", "GR 51, RHOB 2,52", "Grès argileux ou silteux"],
   ["EF2", "3 %", "GR 119, NPHI 0,44", "Argile"]], [1.6, 1.4, 6, 7])
P("Les groupes EF1 et EF3 se distinguent surtout par le fluide. Le lien avec les faciès génétiques est quasi nul "
  "(NMI 0,07) : un électrofaciès décrit une réponse diagraphique, pas un environnement.")
H2("Comparaison avec les faciès supervisés")
x = pd.read_csv(OUT / "s7_croisement_faciès_supervises.csv", index_col=0)
x = (x.div(x.sum(axis=1), axis=0) * 100).round(0)
T([["Groupe"] + list(x.columns)] + [[f"EF{i}"] + [f"{int(v)} %" for v in r] for i, r in x.iterrows()], [2] + [2.3] * len(x.columns))
P("Part de chaque classe supervisée dans les groupes (en ligne). Accord global partiel : ARI 0,14 et NMI 0,29. EF1, EF3 et "
  "EF2 correspondent presque entièrement à une classe (sable pour les deux premiers, argile pour le troisième) ; EF4 est mélangé.")
FIG("s7_groupes_heatmap.png", "Figure 3 — Moyennes des courbes par électrofaciès.", width=13)

H1("7. Surfaces séquentielles automatiques")
P("Détection sur le gamma ray (pics, ruptures, INPEFA) entre le toit et la base du Hugin : 179 candidates brutes, "
  "115 après raffinement. Sur des puits synthétiques, le raffinement avec ordre imposé relève la précision "
  "(0,36 à 0,47) au prix du rappel (0,68 à 0,56) ; la version appliquée à Volve n'impose pas l'ordre.")
T([["Contrôle (surfaces raffinées, 5 m)", "Retrouvé", "Attendu par hasard"],
   ["54 toits et bases du Hugin", "52 %", "20 %"],
   ["37 limites de zones internes, 3 puits 15/9-19", "22 %", "24 %"]], [9.6, 3, 3.6])
P("La méthode retrouve les grandes limites à fort contraste, mais ne fait pas mieux que le hasard à l'intérieur du "
  "réservoir. Le premier test est favorable par construction (l'intervalle analysé part des mêmes sommets). Explication "
  "plausible, non démontrée : un sable très propre et des unités plus fines que ce que le gamma ray résout.")
P("Les cortèges de bas niveau (LST) sont conservés à la demande de l'auteur comme propositions non prouvées. "
  "Folkestad et Satur (2008) n'en identifient pas dans le Hugin de la zone de Sleipner.")

H1("8. Interprétation assistée intégrée")
res = pd.read_csv(OUT / "integree/resume_par_puits.csv")
h1 = res[res.puits.isin(["15/9-F-12", "15/9-F-14", "15/9-19A"])]
P("L'assistant propose des surfaces en croisant quatre familles de preuves : diagraphies (gamma ray, densité, neutron ; "
  "les faciès prédits et électrofaciès en dérivent et ne comptent pas à part), faciès de carotte GM09, zonation du Hugin "
  "d'Equinor et limites biostratigraphiques. La confiance suit le nombre de familles concordantes : trois ou plus, forte ; "
  "deux, moyenne ; une, faible.")
P("Convention, d'après Homewood et al. (1992) : MFS à l'inversion rétrogradation-progradation (pic de GR, faciès offshore), "
  "TS à l'inversion inverse, SB seulement pour une base érosive franche ou un chenal sur un faciès plus marin.")
P(f"{len(res)} puits, {int(res.total.sum())} surfaces : {int(res.forte.sum())} de confiance forte, {int(res.moyenne.sum())} "
  f"moyenne, {int(res.faible.sum())} faible. Les trois puits de la mesure de H1 en comptent {int(h1.total.sum())}. "
  "15/9-F-5 (contrôle) et 15/9-F-11 sont exclus.")
T([["Puits", "Preuves disponibles", "MFS", "TS", "SB", "Forte", "Total"]] +
  [[r.puits, r.familles_disponibles.replace("+", ", "), r.MFS, r.TS, r.SB, r.forte, r.total] for r in res.itertuples()],
  [3.4, 5.8, 1.2, 1.2, 1.2, 1.4, 1.4])
P("La zonation d'Equinor est une donnée d'entrée : l'accord entre ces surfaces et les zones ne constitue pas une "
  "validation. Les puits qui n'ont que des diagraphies (F-10, F-11 B, F-15 B, F-15 D) sont nettement moins sûrs. "
  "L'assistant avait déjà vu des résultats automatiques et des références : ces propositions ne sont ni aveugles ni "
  "indépendantes.")
FIG("integree/planche_15_9-F-12.png", "Figure 4 — Interprétation intégrée proposée sur F-12 (MD). Entre parenthèses : nombre de familles de preuves.", height=20)

H2("Paraséquences candidates")
ps = pd.read_csv(OUT / "s9f_parasequences_candidates.csv")
g = ps.tendance.str.split(" ").str[0].value_counts()
P(f"Intervalles entre pics de gamma ray successifs dans le réservoir : {len(ps)} candidates sur {ps.puits.nunique()} puits "
  f"(15/9-F-5 exclu), épaisseur verticale médiane {ps.epaisseur_verticale_m.median():.1f} m. Tendances : "
  f"{g.get('granocroissante', 0)} granocroissantes, {g.get('granodécroissante', 0)} granodécroissantes, {g.get('sans', 0)} sans "
  "tendance nette. Ce sont des découpages automatiques, non validés ; tableau complet dans la base.")
H2("Corrélation proposée entre puits")
P("Le panneau aplani sur le toit du Hugin propose un niveau repère : la MFS à "
  "faciès offshore, que l'on trouve à une position voisine sous le toit dans F-12, F-14 et 15/9-19 A. F-4, sans proposition, "
  "montre aussi un niveau offshore, plus bas. Cette corrélation doit être revue : elle ne repose que sur trois puits, "
  "en profondeur verticale et non en épaisseur stratigraphique vraie.")
FIG("s9f_panneau_correlation.png", "Figure 5 — Panneau de corrélation proposé (non validé).", width=16.5)

H1("9. Cadre géologique tiré des rapports")
B(["Hugin d'âge jurassique moyen, dépôt peu profond influencé par les marées : chenaux, replats et barres "
   "d'embouchure (plan de développement, 2005).",
   "Sable très propre : rapport net sur brut de 93 % ; épaisseur de 18 à 112 m, liée à la dissolution du sel.",
   "Carotte de 15/9-19 SR : shoreface et chenaux, possible barre d'embouchure ; milieu jugé difficile à conclure ; "
   "carotte fracturée avec deux zones de faille (découverte, 1993).",
   "Cimentation carbonatée à la base du réservoir à 15/9-19 SR ; influence marine croissante vers le haut."])

H1("10. Limites")
B(["Aucune validation géologique indépendante à ce jour.",
   "Vérité terrain peu abondante, très sableuse et contradictoire entre sources.",
   "Surfaces automatiques calculées en profondeur mesurée, alors que les puits sont déviés.",
   "Corrélation entre puits seulement proposée, sur trois puits.",
   "Référence de profondeur des faciès GM09 non vérifiée.",
   "Zonation d'Equinor utilisée en entrée : elle ne peut plus servir de contrôle indépendant.",
   "Biais d'ancrage possible dans la revue assistée ; un seul puits de contrôle, le gain de temps ne sera qu'indicatif.",
   "Paramètres de détection fixés par jugement et sur des puits synthétiques."])

H1("11. Travail restant")
T([["Priorité", "Action", "Responsable"],
   ["1", "Revue des propositions des 3 puits de H1 et durée par puits", "Géologue"],
   ["2", "Interprétation de F-5 sans proposition, avec sa durée", "Géologue"],
   ["3", "Mesure de H1", "Script"],
   ["4", "Revue du panneau de corrélation et note de revue", "Géologue"],
   ["5", "Revue des autres puits, ajustement des règles sur les corrections", "Assistant puis géologue"],
   ["6", "Détection des niveaux cimentés (densité), puis bloc B", "Assistant"]], [1.8, 10.8, 4])

H1("12. Conformité au plan du bloc A")
T([["Étape ou livrable prévu", "État", "Commentaire"],
   ["Base SQL (LAS, sommets, rapports)", "Fait", "Rapports inventoriés (table documents), non stockés"],
   ["Contrôle qualité, normalisation GR", "Fait", "Notebook S3"],
   ["Exploration des diagraphies", "Fait", "Notebook S4"],
   ["Faciès RF et XGBoost, validation par puits", "Fait", "Entraînement restreint au Jurassique"],
   ["Électrofaciès comparés aux faciès", "Fait", "Section 6"],
   ["Paraséquences et surfaces candidates", "Fait", "Automatique, non validé"],
   ["Corrélation entre puits", "Proposée", "3 puits, à revoir"],
   ["Validation manuelle et note de revue", "À faire", "Géologue"],
   ["Test de H1", "À faire", "Après la revue"],
   ["Dépôt Git", "Local", "Un commit initial ; pas de publication GitHub, pas d'historique hebdomadaire"]], [6.2, 2, 8.4])

H1("13. Reproductibilité")
P("Code Python dans le dossier SEQUENTAL (src, scripts, tests ; 10 tests unitaires). Base SQLite : "
  "data/processed/bloc_a.db. Ordre d'exécution détaillé dans README.md. Les données ne sont pas redistribuées.")

H2("Base de données livrée")
P("Une version lisible de la base (volve_bloc_a.db, SQLite) accompagne ce rapport : tables nommées en clair, une ligne par "
  "puits et par profondeur pour les diagraphies, clé commune puits_id, dictionnaire des colonnes avec les unités, table "
  "lisez_moi et trois vues prêtes à lire (résumé des puits, surfaces, diagraphies et faciès). Les surfaces portent leur "
  "origine et leur statut de validation.")

H1("Sources")
B(["Equinor et les partenaires de la licence Volve : jeu de données Volve (Equinor Open Data Licence).",
   "FORCE 2020 : jeu de données de la compétition de lithologie.",
   "Statoil (1993), Discovery Evaluation Report, well 15/9-19 SR ; Plan de développement de Volve (2005).",
   "Homewood, P., Guillocheau, F., Eschard, R. et Cross, T. A. (1992), Bull. Centres Rech. Explor.-Prod. Elf-Aquitaine, 16(2), 357-381.",
   "Folkestad, A. et Satur, N. (2008), Sequence stratigraphy in a rift basin : Hugin Formation, AAPG Search and Discovery 40309."])

(ROOT / "docs").mkdir(exist_ok=True)
d.save(ROOT / "docs/Rapport_synthese_bloc_A.docx")
print("ok")
