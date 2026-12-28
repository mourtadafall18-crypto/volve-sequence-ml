"""Memoire du projet (Word) : page de garde, resume, sommaire, chapitres, conclusion, references, annexes.
Les scores viennent des fichiers outputs/ ; le texte est ecrit a la main. Les champs [A completer] sont a remplir.
Apres generation, mettre a jour les champs dans Word (sommaire et listes) : Ctrl+A puis F9.
"""
from pathlib import Path

import pandas as pd
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
NOIR_BLEU = RGBColor(0x1F, 0x3A, 0x5F)

d = Document()
sec = d.sections[0]
sec.page_height, sec.page_width = Cm(29.7), Cm(21)
sec.left_margin, sec.right_margin = Cm(3), Cm(2.5)
sec.top_margin = sec.bottom_margin = Cm(2.5)
sec.different_first_page_header_footer = True
st = d.styles["Normal"]
st.font.name, st.font.size = "Times New Roman", Pt(12)
st.paragraph_format.line_spacing = 1.4
st.paragraph_format.space_after = Pt(6)
for nom, taille in (("Heading 1", 17), ("Heading 2", 14), ("Heading 3", 12), ("Caption", 10)):
    s = d.styles[nom]
    s.font.name, s.font.size, s.font.color.rgb = "Times New Roman", Pt(taille), NOIR_BLEU
    rf = s.element.rPr.find(qn("w:rFonts"))
    if rf is not None:
        for a in ("w:asciiTheme", "w:hAnsiTheme", "w:cstheme", "w:eastAsiaTheme"):
            rf.attrib.pop(qn(a), None)


def champ(par, instruction, texte="…"):
    def elem(tag, **att):
        e = OxmlElement(tag)
        for k, v in att.items():
            e.set(qn(k.replace("_", ":")), v)
        return e
    for partie in ("begin", instruction, "separate", texte, "end"):
        r = par.add_run()
        if partie in ("begin", "separate", "end"):
            r._r.append(elem("w:fldChar", w_fldCharType=partie))
        elif partie == instruction:
            t = elem("w:instrText")
            t.set(qn("xml:space"), "preserve")
            t.text = f" {instruction} "
            r._r.append(t)
        else:
            r.text = texte


pied = sec.footer.paragraphs[0]
pied.alignment = WD_ALIGN_PARAGRAPH.CENTER
champ(pied, "PAGE", "1")


def saut():
    d.add_paragraph().add_run().add_break(WD_BREAK.PAGE)


def chapitre(titre):
    h = d.add_heading(titre, 1)
    h.paragraph_format.page_break_before = True


def H2(t): d.add_heading(t, 2)
def H3(t): d.add_heading(t, 3)


def P(t, just=True):
    p = d.add_paragraph(t)
    if just:
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    return p


def B(items):
    for x in items:
        d.add_paragraph(x, style="List Bullet").alignment = WD_ALIGN_PARAGRAPH.JUSTIFY


def legende(sorte, texte):
    c = d.add_paragraph(style="Caption")
    c.alignment = WD_ALIGN_PARAGRAPH.CENTER
    c.add_run(f"{sorte} ")
    legende.n[sorte] += 1
    champ(c, f"SEQ {sorte} \\* ARABIC", str(legende.n[sorte]))
    c.add_run(f" : {texte}")
    return c


legende.n = {"Figure": 0, "Tableau": 0}


def T(titre, rows, widths):
    legende("Tableau", titre).paragraph_format.keep_with_next = True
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
                q.paragraph_format.line_spacing = 1.0
                for r in q.runs:
                    r.font.size = Pt(10)
    t.rows[0]._tr.get_or_add_trPr().append(OxmlElement("w:tblHeader"))
    d.add_paragraph()


def FIG(nom, texte, width=None, height=None):
    chemin = OUT / nom
    if not chemin.exists():
        raise FileNotFoundError(chemin)
    d.add_picture(str(chemin), width=Cm(width) if width else None, height=Cm(height) if height else None)
    d.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    d.paragraphs[-1].paragraph_format.keep_with_next = True
    legende("Figure", texte)


def centre(texte, taille=12, gras=False, avant=0):
    p = d.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(avant)
    r = p.add_run(texte)
    r.font.size, r.bold = Pt(taille), gras
    return r


def titre_liminaire(t):
    p = d.add_paragraph()
    p.paragraph_format.page_break_before = True
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run(t)
    r.font.size, r.bold, r.font.color.rgb = Pt(16), True, NOIR_BLEU


# ---------------- chiffres ----------------
pet = pd.read_csv(OUT / "s10_petrophysique_par_puits.csv")
ret = pet[(pet["statut"] == "ok") & (pet["retenu"] == 1)]
cmp_ = pd.read_csv(OUT / "s10_comparaison_equinor.csv")
cmp_ = cmp_[cmp_["puits"].isin(ret["puits"])]
ecart = {k: (cmp_[f"{k}_ici"] - cmp_[f"{k}_equinor"]) for k in ("NTG", "phi", "sw")}
vol = pd.read_csv(OUT / "s12c_volumes_P90_P50_P10.csv")
perm = pd.read_csv(OUT / "s11b_permeabilite_scores.csv").groupby("modele")[["R2", "RMSE_decades"]].mean().round(2)
tst = pd.read_csv(OUT / "s11a_tests_H2.csv")
tab = pd.read_csv(OUT / "s13_table_statique.csv")
r14 = pd.read_csv(OUT / "s14_resume_par_puits.csv")
ar = pd.read_csv(OUT / "s15_arps_par_puits.csv")
tous = pd.concat([pd.read_csv(OUT / "s16_scores.csv"), pd.read_csv(OUT / "s17_scores.csv")], ignore_index=True)
tous = tous[tous["puits"] == "TOUS"]
ref = pd.read_csv(OUT / "s17b_references_court_terme.csv")
shp = pd.read_csv(OUT / "s18_shap_importances.csv")
sc = pd.read_csv(OUT / "s18c_plt_scores.csv")
JA, JB = "A_exploitation", "B_exploitation+geologie"


def rm(modele, jeu, plan="temporel", scen="prevision", col="RMSE"):
    return tous[(tous.scenario == scen) & (tous.plan == plan) & (tous.modele == modele) & (tous.jeu == jeu)][col].iloc[0]


veille = ref[(ref.reference == "persistance_veille") & (ref.puits == "TOUS")]["RMSE"].iloc[0]


def f0(x): return f"{x:,.0f}".replace(",", " ")
def f1(x): return f"{x:.1f}".replace(".", ",")
def f2(x): return f"{x:.2f}".replace(".", ",")
def f3(x): return f"{x:.3f}".replace(".", ",")


def ec(puits, pred, campagne="premiere"):
    x = sc[(sc.puits == puits) & (sc.predicteur == pred) & (sc.campagne == campagne) & (sc.fluide == "liquide")]
    return f"{100 * x['erreur_abs_moyenne'].iloc[0]:.0f}"


# ================= PAGE DE GARDE =================
centre("MÉMOIRE DE PROJET PERSONNEL", 18, True, 60)
centre("Géosciences, ingénierie de réservoir et science des données", 12)
r = centre("De la stratigraphie séquentielle à la prédiction de production par apprentissage automatique et profond", 20, True, 80)
r.font.color.rgb = NOIR_BLEU
centre("Cas du champ de Volve (mer du Nord)", 14, False, 6)
centre("Réalisé par : Mourtada FALL", 13, True, 110)
centre("Projet mené hors cursus universitaire, pour le développement de compétences", 11)
centre("2026", 12, False, 120)

# ================= PAGES LIMINAIRES =================
titre_liminaire("Remerciements")
P("Ce travail utilise le jeu de données du champ de Volve, mis à disposition par Equinor et les partenaires de la licence, "
  "et le jeu de données de la compétition FORCE 2020.")

titre_liminaire("Résumé")
P("La prédiction de la production des puits repose surtout sur l'historique des débits et les paramètres d'exploitation. "
  "Ce mémoire examine si une caractérisation séquentielle et pétrophysique du réservoir, obtenue en partie par apprentissage "
  "automatique, améliore cette prédiction, sur les données publiques du champ de Volve. La démarche enchaîne l'analyse des "
  "diagraphies de 20 puits, la prédiction de faciès, une interprétation séquentielle assistée, une évaluation pétrophysique et "
  "volumétrique, puis la modélisation de la production de cinq puits (déclin d'Arps, forêts aléatoires, XGBoost, réseau de "
  "neurones et LSTM).")
P("La porosité calculée s'accorde avec celle de l'opérateur. Le LSTM est le meilleur modèle appris, mais ne fait pas mieux "
  "que la simple reconduction du débit de la veille, et l'ajout de variables géologiques n'apporte pas de gain démontrable avec "
  "cinq producteurs. Une analyse complémentaire, sur des diagraphies de production de trois puits, montre que la capacité "
  "d'écoulement calculée (kh) prédit parfois bien la répartition du débit entre les zones perforées, mais pas de façon fiable. "
  "L'interprétation assistée reste à valider par un géologue.")
P("Mots-clés : stratigraphie séquentielle, Formation Hugin, Volve, pétrophysique, apprentissage automatique, LSTM, "
  "prédiction de production, diagraphie de production.")

titre_liminaire("Abstract")
P("Production forecasting mostly relies on rate history and operating parameters. This thesis asks whether a sequence "
  "stratigraphic and petrophysical description of the reservoir, partly built with machine learning, improves such forecasts "
  "on the public Volve field dataset. The workflow covers log analysis of 20 wells, facies prediction, assisted sequence "
  "interpretation, petrophysics and volumetrics, and production modelling of five wells (Arps decline, random forest, XGBoost, "
  "a neural network and an LSTM).")
P("Computed porosity agrees with the operator's values. The LSTM is the best learned model but does not beat carrying forward "
  "the previous day's rate, and geological variables bring no demonstrable gain with five producers. A complementary analysis "
  "of production logs from three wells shows that computed flow capacity (kh) sometimes predicts the split of flow between "
  "perforated zones well, but not reliably. The assisted interpretation still has to be validated by a geologist.")
P("Keywords: sequence stratigraphy, Hugin Formation, Volve, petrophysics, machine learning, LSTM, production forecasting, "
  "production logging.")

titre_liminaire("Sommaire")
champ(d.add_paragraph(), 'TOC \\o "1-2" \\h \\z')
titre_liminaire("Liste des figures")
champ(d.add_paragraph(), 'TOC \\h \\z \\c "Figure"')
titre_liminaire("Liste des tableaux")
champ(d.add_paragraph(), 'TOC \\h \\z \\c "Tableau"')

titre_liminaire("Liste des abréviations")
t = d.add_table(rows=0, cols=2)
for a, b in (("ANN", "réseau de neurones artificiels"), ("AUC", "aire sous la courbe ROC"), ("Bo", "facteur volumétrique de l'huile"),
             ("DL", "apprentissage profond"), ("GR", "rayonnement gamma"), ("HKPF", "fraction de pores à hydrocarbures"),
             ("HST / LST / TST", "cortèges de haut niveau, de bas niveau, transgressif"), ("kh", "perméabilité × épaisseur"),
             ("LSTM", "réseau récurrent à mémoire longue et courte"), ("MD / TVD", "profondeur mesurée / verticale"),
             ("MFS / SB / TS", "surface d'inondation maximale, limite de séquence, surface transgressive"),
             ("ML", "apprentissage automatique"), ("NTG", "proportion de sable"), ("PLT", "diagraphie de production"),
             ("RMSE", "racine de l'erreur quadratique moyenne"), ("SHAP", "décomposition additive des contributions des variables"),
             ("STOOIP", "volume d'huile initialement en place"), ("Sw", "saturation en eau"), ("Vsh", "volume d'argile")):
    c = t.add_row().cells
    c[0].text, c[1].text = a, b
    c[0].width, c[1].width = Cm(4), Cm(11)

# ================= INTRODUCTION =================
chapitre("Introduction générale")
P("Prévoir la production d'un puits est une question centrale de l'ingénierie de réservoir. Les méthodes classiques, comme le "
  "déclin d'Arps, extrapolent l'historique des débits. Les approches récentes par apprentissage automatique ajoutent les "
  "paramètres d'exploitation (pressions, duse, heures de marche, injection). La géologie du réservoir, qui conditionne pourtant "
  "l'écoulement, y est rarement introduite de façon explicite.")
P("La stratigraphie séquentielle organise les dépôts en unités liées aux variations du niveau marin relatif, et peut aider à "
  "prévoir la distribution des corps sableux. Elle demande un travail d'interprétation long et dépendant de l'interprète. "
  "D'où la question de ce mémoire : une caractérisation séquentielle et pétrophysique, assistée par l'apprentissage automatique, "
  "améliore-t-elle la prédiction de la production ?")
H2("Hypothèses")
T("Hypothèses du travail",
  [["Code", "Énoncé"],
   ["H1", "Une interprétation séquentielle proposée par un assistant est retenue en grande partie (au moins 70 %) par le géologue après vérification, et réduit le temps d'interprétation"],
   ["H2", "La qualité du réservoir diffère entre cortèges sédimentaires"],
   ["H3", "Des variables géologiques améliorent la prédiction de production par rapport à l'exploitation seule"],
   ["H4", "Un modèle d'apprentissage profond apporte un gain sur un modèle d'apprentissage automatique et sur un déclin classique"]],
  [2, 13])
H2("Objectifs")
B(["Construire un cadre géologique et séquentiel de la Formation Hugin à partir des diagraphies.",
   "Caractériser le réservoir : propriétés pétrophysiques, perméabilité, failles et volumes en place.",
   "Modéliser la production des puits et mesurer l'apport de la géologie et de l'apprentissage profond.",
   "Restituer une chaîne reproductible et une application de consultation."])
H2("Organisation du mémoire")
P("Le chapitre 1 présente le champ et les notions utiles ; le chapitre 2, les données et la méthode. Les chapitres 3 à 5 "
  "donnent les résultats géologiques, de réservoir et de production. Le chapitre 6 analyse la répartition du débit entre zones "
  "à partir de diagraphies de production. Le chapitre 7 discute l'ensemble avant la conclusion générale.")

# ================= CHAPITRE 1 =================
chapitre("Chapitre 1 — Contexte géologique et notions de base")
H2("1.1 Le champ de Volve")
P("Volve est un champ d'huile de la mer du Nord norvégienne, produit de 2008 à 2016. Le réservoir est constitué des grès de la "
  "Formation Hugin, d'âge jurassique moyen. Equinor a publié en 2018 un jeu de données très complet (puits, diagraphies, "
  "rapports, production) sous licence Equinor Open Data.")
H2("1.2 La Formation Hugin")
P("Le plan de développement de 2005 décrit un dépôt peu profond influencé par les marées (chenaux, replats et barres "
  "d'embouchure), un sable très propre et une épaisseur de 18 à 112 m, liée à la dissolution du sel sous-jacent. La carotte du "
  "puits 15/9-19 SR montre des faciès de shoreface et de chenaux, avec une cimentation carbonatée à la base et une influence "
  "marine croissante vers le haut. Le milieu de dépôt y est jugé difficile à conclure.")
H2("1.3 Notions de stratigraphie séquentielle")
P("La stratigraphie séquentielle découpe la série sédimentaire selon des surfaces liées aux cycles de l'espace disponible et de "
  "l'apport sédimentaire (Van Wagoner et al., 1990 ; Catuneanu et al., 2009). Dans ce travail, on suit la convention inspirée de "
  "Homewood et al. (1992) : la surface d'inondation maximale (MFS) marque l'inversion entre rétrogradation et progradation ; la "
  "surface transgressive (TS), l'inversion opposée ; la limite de séquence (SB) n'est retenue que pour une base érosive franche "
  "ou un chenal posé sur un faciès plus marin. Entre ces surfaces se placent les cortèges de bas niveau (LST), transgressif "
  "(TST) et de haut niveau (HST). Folkestad et Satur (2008) n'identifient pas de LST dans la Hugin ; les LST sont ici conservés "
  "comme propositions non prouvées.")
H2("1.4 Notions de pétrophysique")
P("Le volume d'argile (Vsh) se déduit du rayonnement gamma, la porosité de la densité, et la saturation en eau de la loi d'Archie "
  "(1942), qui relie la résistivité de la formation à la porosité et à la résistivité de l'eau. La perméabilité n'est pas mesurée "
  "par les diagraphies : elle se calibre sur des carottes ou se calcule par une relation empirique.")
H2("1.5 Méthodes de prédiction de production")
P("Le déclin d'Arps (1945) ajuste le débit par une loi hyperbolique et suppose des conditions d'exploitation constantes. Les "
  "forêts aléatoires (Breiman, 2001) et XGBoost (Chen et Guestrin, 2016) combinent des arbres de décision. Le réseau LSTM "
  "(Hochreiter et Schmidhuber, 1997) est conçu pour les séries temporelles. La méthode SHAP (Lundberg et Lee, 2017) attribue à "
  "chaque variable sa contribution à une prédiction.")

# ================= CHAPITRE 2 =================
chapitre("Chapitre 2 — Données et méthodologie")
H2("2.1 Données")
T("Données utilisées",
  [["Donnée", "Contenu", "Usage"],
   ["Diagraphies (LAS, DLIS)", "20 puits", "Faciès, surfaces, pétrophysique"],
   ["Sommets, déviations, export OpenWorks", "Puits du champ", "Profondeurs, zonation, perforations"],
   ["Rapports et composites (PDF)", "Pétrophysique, carottes, biostratigraphie", "Paramètres et contrôle"],
   ["Failles et polygones", "Interprétation en temps", "Distances aux failles"],
   ["Production journalière", "5 producteurs et 2 injecteurs, 2007-2016", "Modélisation"],
   ["PLT", "F-12, F-14 (2009, 2010), F-11 B (2015)", "Débit par zone"],
   ["FORCE 2020", "Puits norvégiens annotés en lithologie", "Entraînement des faciès"]], [5, 6, 4])
P("Les profondeurs verticales ont été contrôlées : écart maximal de 0,7 m contre le VSP de F-15A, 0,01 m contre les sommets et "
  "1,0 m contre les exports du modèle. Plusieurs puits sont des déviations d'un même puits parent ; ils ne sont pas indépendants, "
  "ce qui rend les validations par puits plus optimistes qu'il n'y paraît.")
H2("2.2 Chaîne de traitement")
T("Étapes du projet",
  [["Étape", "Contenu"],
   ["S1–S4", "Inventaire, base SQL, contrôle qualité, exploration"],
   ["S5–S9", "Faciès, électrofaciès, surfaces, cortèges, interprétation assistée"],
   ["S10–S13", "Pétrophysique, perméabilité, failles, volumes, table statique par puits"],
   ["S14–S18", "Production, déclin d'Arps, ML, DL, interprétation SHAP et PLT"],
   ["S19–S20", "Application Streamlit, fichiers Docker, rapport et présentation"]], [2.5, 12.5])
H2("2.3 Préparation des diagraphies")
P("Les valeurs hors des bornes physiques sont écartées, les petits trous interpolés et les élargissements du trou signalés (0 à "
  "0,6 % des points). Le rayonnement gamma est normalisé par percentiles vers un puits de référence, sur la partie profonde "
  "(au moins 2 700 m MD). Densité et neutron manquent sur une grande partie de la hauteur des puits F-1 et F-11.")
H2("2.4 Règles d'évaluation")
B(["Validation toujours faite par puits, pour éviter les scores gonflés par des échantillons voisins.",
   "Critère de H1 fixé avant la revue : au moins 70 % des propositions acceptées ou déplacées de 3 m au plus sans changer de type ; "
   "le puits 15/9-F-5, interprété sans proposition, sert de contrôle.",
   "Production : entraînement avant le 1er juillet 2015, test après ; un second plan laisse un puits de côté à tour de rôle.",
   "Références simples (hasard, débit de la veille, parts égales) comparées aux modèles."])

# ================= CHAPITRE 3 =================
chapitre("Chapitre 3 — Caractérisation géologique et séquentielle")
H2("3.1 Exploration des diagraphies")
FIG("s4_crossplots.png", "Crossplots densité-neutron, GR-résistivité et GR-densité", width=15)
H2("3.2 Faciès par apprentissage supervisé")
P("Des forêts aléatoires et XGBoost sont entraînés sur FORCE 2020 puis appliqués à Volve. Restreindre l'entraînement aux groupes "
  "jurassiques (Dunlin, Vestland, Viking) fait passer l'AUC sable/boue sur Volve d'environ 0,79 à 0,83–0,86. Cette configuration "
  "a été choisie sur la même vérité terrain que celle qui l'évalue : le gain peut être surestimé.")
P("Sur 10 puits décrits en faciès génétiques, l'AUC est de 0,83, mais la référence est sableuse à 95 % : l'exactitude brute n'a "
  "pas de sens. Sur la carotte de 15/9-19A, l'exactitude (0,81 sur 178 échantillons) est inférieure à celle de la règle « toujours "
  "sable » (0,93). Seuls 9 % des niveaux cimentés du modèle sont reconnus comme carbonate. Les faciès prédits séparent donc sable "
  "et boue, mais ne distinguent pas les milieux de dépôt.")
FIG("s6d_confusion_force_jurassique.png", "Matrice de confusion du modèle retenu (FORCE, groupes jurassiques)", width=10)
H2("3.3 Électrofaciès")
P("Un partitionnement K-means sur GR, densité, neutron et résistivité donne cinq groupes (silhouette 0,42), stables entre graines "
  "et en accord avec une classification hiérarchique (0,81). Leur lien avec les faciès génétiques est quasi nul (NMI 0,07) : un "
  "électrofaciès décrit une réponse diagraphique, dont le fluide, et non un environnement de dépôt.")
FIG("s7_groupes_heatmap.png", "Moyennes des courbes par électrofaciès", width=12)
H2("3.4 Surfaces automatiques")
P("La détection sur le gamma ray (pics, ruptures, analyse spectrale) retrouve le toit et la base de la Hugin. À l'intérieur du "
  "réservoir, elle ne fait pas mieux que le hasard (22 % contre 24 %). Une explication plausible, non démontrée, est un sable très "
  "propre dont les unités sont plus fines que ce que le gamma ray résout.")
H2("3.5 Interprétation assistée")
P("Les surfaces sont proposées en croisant quatre familles de preuves : diagraphies, faciès de carotte, zonation de l'opérateur et "
  "biostratigraphie. La confiance suit le nombre de familles concordantes. On obtient 203 surfaces sur 19 puits : 12 de confiance "
  "forte, 98 moyenne et 93 faible. La zonation de l'opérateur étant une entrée, un accord avec elle ne constitue pas une validation.")
FIG("integree/planche_15_9-F-12.png", "Interprétation intégrée proposée sur F-12 (profondeur mesurée)", height=19)
H2("3.6 Corrélation entre puits")
P("Le panneau aplani sur le toit de la Hugin propose comme repère une surface d'inondation à faciès offshore, à une position voisine "
  "dans F-12, F-14 et 15/9-19A. Cette corrélation repose sur peu de puits, en profondeur verticale, et doit être revue.")
FIG("s9f_panneau_correlation.png", "Panneau de corrélation proposé, non validé", width=15)
H2("3.7 Bilan")
P("Le cadre géologique est une proposition. L'hypothèse H1 n'est pas testée : la revue par le géologue n'a pas été faite.")

# ================= CHAPITRE 4 =================
chapitre("Chapitre 4 — Caractérisation du réservoir")
H2("4.1 Évaluation pétrophysique")
P("Les paramètres sont ceux des rapports de l'opérateur : Vsh linéaire sur le gamma ray (GRmax 120), porosité densité (matrice 2,65, "
  "fluide 0,9), Archie avec a = 1, m = 2,02, n = 2,45 et Rw = 0,07 Ω·m à 20 °C, ramené à 111 °C. Le sable est défini par une porosité "
  "supérieure à 0,10 et un Vsh inférieur à 0,50 ; le sable utile exige en plus Sw inférieure à 0,5.")
P(f"Vingt puits ont été calculés et {len(ret)} retenus. F-1, F-10, F-15 et F-1A sont écartés car leur intervalle Hugin n'est pas fiable. "
  "F-15D est conservé avec un intervalle borné à la sortie du drain dans la Formation Heather.")
rows = [["Grandeur", "Écart moyen", "Écart absolu moyen"]]
for k, nom in (("NTG", "Proportion de sable"), ("phi", "Porosité"), ("sw", "Saturation en eau")):
    rows.append([nom, f"{ecart[k].mean():+.3f}".replace(".", ","), f3(ecart[k].abs().mean())])
T(f"Comparaison avec l'opérateur sur {len(cmp_)} puits", rows, [6, 4, 4])
P("La porosité concorde. La proportion de sable et la saturation en eau sont un peu trop élevées ; la cause n'a pas été isolée.")
FIG("s10_planche_petrophysique.png", "Vsh, porosité et Sw de F-12, F-14 et 19A", width=15)
H2("4.2 Qualité par cortège (H2)")
sig = int((tst["p"] < 0.05).sum())
P("L'unité statistique est le bloc d'un mètre, soit 2 686 blocs sur 12 puits. "
  f"Dans les puits, {sig} tests sur {len(tst)} sont significatifs à 5 % et le LST est le plus souvent le plus propre et le plus poreux. "
  "Entre puits, seuls six possèdent à la fois un LST et un HST, ce qui limite la puissance des tests (p minimal de 0,031). De plus, "
  "le Vsh vient du gamma ray qui sert aussi à définir les cortèges : la différence est en partie circulaire. Les données sont donc "
  "compatibles avec H2, sans la démontrer.")
H2("4.3 Perméabilité")
P("Aucune mesure sur carotte n'est disponible sous forme numérique. Un réseau de neurones est entraîné à reproduire la courbe de "
  "perméabilité calculée par l'opérateur sur trois puits, qui suit la relation log K = 8·φ − 9·Vsh + 2.")
T("Validation en laissant un puits de côté",
  [["Modèle", "R² moyen", "Erreur (décades)"]] +
  [[nom, f2(perm.loc[m, "R2"]), f2(perm.loc[m, "RMSE_decades"])] for m, nom in
   (("moyenne_entrainement", "Moyenne de l'entraînement"), ("formule_Equinor_sur_S10", "Formule sur notre pétrophysique"),
    ("ANN", "Réseau de neurones"), ("regression_lineaire", "Régression linéaire"))], [7, 3, 4])
P("Le réseau n'apporte rien de plus qu'une régression linéaire ou que la formule. La formule, applicable à tous les puits, est "
  "retenue pour la suite.")
H2("4.4 Failles")
P("La loi temps-profondeur d'un profil sismique vertical était biaisée et trop courte ; elle est remplacée par un polynôme ajusté "
  "sur 208 sommets pointés (écart absolu moyen de 21 m en validation par puits). Les puits F-14, F-1C, F-15D, F-1B et F-11 B ont "
  "une faille à moins de 15 m de l'intervalle Hugin, une distance à lire avec cette incertitude.")
FIG("s12b_carte_failles.png", "Failles, polygones du toit de la Hugin et puits", width=11)
H2("4.5 Volumes en place")
P("Le volume d'huile est calculé par simulation de Monte Carlo : volume brut × fraction de pores à hydrocarbures ÷ Bo. Le volume "
  "brut (217,4 millions de m³) et la distribution de Bo viennent du plan de développement de 2005.")
v = vol[vol["CV_GRV_suppose"].astype(str) == "0.15"].iloc[0]
T("Volume d'huile en place (millions de Sm³)",
  [["Estimation", "P90", "P50", "P10"], ["Ce travail, puits en conditions initiales", f1(v["P90"]), f1(v["P50"]), f1(v["P10"])],
   ["Plan de développement (2005)", "20,9", "26,7", "35,2"]], [7, 2.5, 2.5, 2.5])
P("Le contact huile-eau, facteur important d'incertitude, n'est pas simulé. Le calcul est un contrôle de cohérence et non une "
  "nouvelle estimation des réserves. Le choix des puits en conditions initiales repose sur des dates de forage à vérifier.")
FIG("s12c_monte_carlo.png", "Distribution Monte Carlo et valeurs du plan (pointillés)", width=11)
H2("4.6 Table statique")
P(f"Les résultats sont réunis en une table de {len(tab)} puits et {tab.shape[1]} variables, qui alimente la modélisation de la production.")

# ================= CHAPITRE 5 =================
chapitre("Chapitre 5 — Prédiction de la production")
H2("5.1 Données et préparation")
rows = [["Puits", "Jours en marche", "Huile (millions Sm³)", "Water cut final"]]
for _, x in r14.iterrows():
    rows.append([x["puits"].replace("15/9-", ""), x["jours_marche"], f2(x["huile_cumulee_Msm3"]), f2(x["wc_final"])])
T("Puits producteurs", rows, [3.5, 3.5, 4, 3])
P("Les jours de plus de 24 heures sont ramenés à 24, les volumes négatifs écartés, les jours manquants ajoutés vides et les débits "
  "ramenés aux heures de marche. Les variables dérivées (retards, moyennes glissantes, cumuls) n'utilisent que le passé.")
FIG("s14_series.png", "Débit d'huile, water cut et injection (moyennes sur 30 jours)", width=15)
H2("5.2 Protocole")
B(["Cible : débit d'huile des jours en marche (Sm³/j).",
   "Jeu A : variables d'exploitation ; jeu B : jeu A et huit variables géologiques.",
   "Scénario de prévision : information connue jusqu'à la veille. Scénario de diagnostic : conditions du jour connues.",
   "Trois graines par modèle, sans recherche d'hyperparamètres."])
H2("5.3 Déclin d'Arps")
rows = [["Puits", "R²", "RMSE (Sm³/j)"]]
for _, x in ar[ar["statut"] == "ok"].iterrows():
    rows.append([x["puits"].replace("15/9-", ""), f2(x["R2_Arps"]), f0(x["RMSE_Arps"])])
T("Déclin d'Arps sur la période de test", rows, [5, 4, 4])
P("La prévision d'Arps porte jusqu'à 14 mois. Les fermetures, l'injection et la montée de l'eau mettent en défaut l'hypothèse "
  "d'exploitation constante.")
FIG("s15_declin_arps.png", "Prévisions d'Arps et persistance", width=13)
H2("5.4 Modèles d'apprentissage")
P("Les forêts aléatoires, XGBoost et un réseau de neurones à deux couches (64 et 32 neurones) utilisent les mêmes variables. Le LSTM "
  "lit les 30 jours précédents ; les variables géologiques sont ajoutées à son état final.")
rows = [["Modèle", "RMSE jeu A", "RMSE jeu B", "R² jeu A"], ["Débit de la veille recopié", f0(veille), "—", "0,98"]]
for m, nom in (("LSTM", "LSTM"), ("ANN", "Réseau de neurones"), ("RandomForest", "Forêt aléatoire"), ("XGBoost", "XGBoost")):
    rows.append([nom, f0(rm(m, JA)), f0(rm(m, JB)), f2(rm(m, JA, col="R2"))])
T("Prévision, validation temporelle (RMSE en Sm³/j)", rows, [6, 3, 3, 3])
P(f"Le LSTM est le meilleur modèle appris (RMSE {f0(rm('LSTM', JA))}), mais la reconduction du débit de la veille fait mieux "
  f"({f0(veille)}). Cette référence a été ajoutée après la lecture des premiers scores ; sans elle, le R² élevé du LSTM aurait "
  "conduit à une conclusion fausse. Le déclin d'Arps, à long terme, n'est pas comparable à une prévision à un jour.")
H2("5.5 Apport de la géologie (H3)")
P(f"Les variables géologiques dégradent le LSTM ({f0(rm('LSTM', JA))} à {f0(rm('LSTM', JB))} en validation temporelle, "
  f"{f0(rm('LSTM', JA, 'puits_laisse'))} à {f0(rm('LSTM', JB, 'puits_laisse'))} avec un puits laissé de côté) et n'aident que de "
  "façon irrégulière les autres modèles. Chacune ne prend que cinq valeurs, une par puits : elle peut servir à identifier le puits.")
H2("5.6 Interprétation par SHAP")
fam = shp[(shp.famille != "diagnostic") & (shp.modele == "XGBoost")].groupby(["scenario", "famille"])["mean_abs_shap"].sum().unstack()
fam = fam.div(fam.sum(axis=1), axis=0)
T("Part des familles de variables (XGBoost, jeu B)",
  [["Scénario", "Passé", "Exploitation du jour", "Géologie"]] +
  [[n] + [f"{100 * fam.loc[k, c]:.0f} %" for c in ("passe_et_historique", "exploitation_du_jour", "geologie")]
   for k, n in (("prevision", "Prévision"), ("diagnostic", "Diagnostic"))], [4, 3.5, 4.5, 3])
P("En diagnostic, la géologie pèse davantage, mais 98 à 99 % de la variance de sa contribution s'explique par l'identité du puits. "
  "Le millésime des puits est en outre confondu avec toutes les propriétés géologiques.")
FIG("s18_shap_prevision.png", "Contributions SHAP, scénario de prévision", width=12)

# ================= CHAPITRE 6 =================
chapitre("Chapitre 6 — Répartition du débit entre les zones perforées")
H2("6.1 Motivation")
P("La production journalière ne donne qu'un débit par puits. Une diagraphie de production (PLT) mesure le débit le long du puits, "
  "donc la contribution de chaque zone perforée. On peut alors demander si la géologie calculée prédit cette répartition.")
H2("6.2 Données et méthode")
P("Trois puits sont étudiés : F-12 (cinq zones) et F-14 (six zones), mesurés en mars 2009 et en 2010, et F-11 B (huit perforations, "
  "octobre 2015). La part d'une zone est la différence des débits cumulés de part et d'autre. Elle est comparée à la part de kh "
  "(formule de perméabilité × épaisseur perforée), de porosité × épaisseur, de longueur, et à des parts égales.")
P("La comparaison porte sur le liquide, puisqu'une perméabilité ne renseigne pas sur la nature du fluide. Ce choix a été fait après "
  "avoir vu les résultats en huile de F-12 et F-14 ; la méthode a ensuite été appliquée sans changement à F-11 B. Les perforations "
  "7 et 8 de F-11 B sont réunies, la dernière n'ayant pas été mesurée jusqu'au bout.")
H2("6.3 Résultats")
T("Écart moyen à la part mesurée, en points (première campagne)",
  [["Prédicteur", "F-12", "F-14", "F-11 B"]] +
  [[nom] + [ec(w, cle) for w in ("15/9-F-12", "15/9-F-14", "15/9-F-11 B")] for nom, cle in
   (("kh calculé", "kh calculé"), ("Porosité × épaisseur", "h·phi"), ("Longueur perforée", "longueur"), ("Parts égales", "parts égales"))],
  [6, 3, 3, 3])
P(f"En 2010, l'écart du kh est de {ec('15/9-F-12', 'kh calculé', 'seconde')} points sur F-12 et "
  f"{ec('15/9-F-14', 'kh calculé', 'seconde')} sur F-14.")
FIG("s18c_plt.png", "Débit de liquide mesuré par zone et prédicteurs géologiques", height=19)
H2("6.4 Lecture")
B(["F-14 : très bon accord. F-12 : accord moyen.",
   "F-11 B : le kh fait à peine mieux que des parts égales ; la perforation du haut donne 67 % du liquide pour 20 % du kh. La "
   "productivité par zone du rapport de l'opérateur, qui tient compte des pressions, s'écarte aussi du kh ; la cause n'est pas connue.",
   "F-14 : entre 2009 et 2010, la zone principale donne surtout de l'eau. La géologie indique où le fluide circule, pas sa nature."])
P("La géologie prédit donc parfois bien la répartition du débit, mais pas de façon fiable. L'analyse est exploratoire (trois puits, "
  "18 zones après regroupement) ; elle ne teste ni les cortèges ni l'apprentissage automatique, et ne se substitue pas à H3.")

# ================= CHAPITRE 7 =================
chapitre("Chapitre 7 — Discussion générale")
H2("7.1 Bilan des hypothèses")
T("Verdict des hypothèses",
  [["Code", "Verdict", "Niveau de preuve"],
   ["H1", "Non mesurée : la revue du géologue reste à faire", "Aucun"],
   ["H2", "Compatible, non démontrée", "Faible"],
   ["H3", "Non démontrée", "Faible (5 puits)"],
   ["H4", "Le LSTM dépasse les autres modèles appris, mais pas le débit de la veille", "Moyen"]], [2, 9, 4])
H2("7.2 Apports du travail")
B(["Une chaîne complète et reproductible sur des données ouvertes, des diagraphies à la prévision.",
   "Une mise en évidence de l'importance des références simples : sans la persistance à un jour, le LSTM paraissait excellent.",
   "Une mise en garde : avec peu de puits, des variables géologiques statiques deviennent des identifiants de puits.",
   "Une confrontation de la pétrophysique à une mesure de débit par zone, qui en montre la portée et les limites.",
   "Un protocole d'interprétation assistée, avec critère et puits de contrôle fixés à l'avance, qui reste à évaluer."])
P("Ce travail ne propose pas d'algorithme nouveau et n'établit pas de découverte géologique. Aucune revue systématique de la "
  "littérature n'a été menée pour situer l'originalité de ces observations.")
H2("7.3 Limites")
B(["Surfaces, cortèges et faciès non validés par un géologue ; zonation de l'opérateur utilisée en entrée.",
   "Pétrophysique simplifiée (porosité densité seule, m et Rw fixes) et perméabilité calculée, non mesurée.",
   "Cinq producteurs seulement ; test sur la fin de vie du champ ; pas de recherche d'hyperparamètres.",
   "PLT sur trois puits, campagnes d'un même puits non indépendantes, dates de 2010 tirées du titre des tracés.",
   "Image Docker non construite ; application testée de façon automatique, page par page."])

# ================= CONCLUSION =================
chapitre("Conclusion générale et perspectives")
P("Ce mémoire a suivi une chaîne complète, de la diagraphie à la production, pour savoir si la géologie améliore la prédiction. "
  "Sur les données de Volve, la réponse est prudente. La caractérisation pétrophysique est cohérente avec celle de l'opérateur, mais "
  "le cadre séquentiel reste une proposition. Les variables géologiques n'améliorent pas, de façon démontrable, la prédiction du débit "
  "par puits, et le LSTM ne dépasse pas la persistance à un jour.")
P("Les diagraphies de production montrent que la géologie porte une information sur la répartition de l'écoulement, sans être fiable "
  "partout. C'est la piste la plus prometteuse.")
H2("Perspectives")
B(["Faire valider l'interprétation par un géologue et mesurer H1.",
   "Comprendre l'écart observé sur F-11 B (pressions, endommagement, qualité des perforations : hypothèses à tester).",
   "Ajouter les PLT d'autres puits et relier les zones aux cortèges.",
   "Évaluer les prévisions à 7, 30 et 90 jours, pour une comparaison équitable avec le déclin.",
   "Reproduire la démarche sur un champ comptant davantage de puits."])

# ================= REFERENCES ET ANNEXES =================
chapitre("Références bibliographiques")
for x in [
    "Archie, G. E. (1942). The electrical resistivity log as an aid in determining some reservoir characteristics. Transactions of the AIME, 146, 54-62.",
    "Arps, J. J. (1945). Analysis of decline curves. Transactions of the AIME, 160, 228-247.",
    "Breiman, L. (2001). Random forests. Machine Learning, 45, 5-32.",
    "Catuneanu, O. et al. (2009). Towards the standardization of sequence stratigraphy. Earth-Science Reviews, 92, 1-33.",
    "Chen, T. et Guestrin, C. (2016). XGBoost: a scalable tree boosting system. Proceedings of KDD 2016, 785-794.",
    "Folkestad, A. et Satur, N. (2008). Sequence stratigraphy in a rift basin: Hugin Formation. AAPG Search and Discovery, 40309.",
    "Hochreiter, S. et Schmidhuber, J. (1997). Long short-term memory. Neural Computation, 9, 1735-1780.",
    "Homewood, P., Guillocheau, F., Eschard, R. et Cross, T. A. (1992). Bulletin des Centres de Recherches Exploration-Production Elf-Aquitaine, 16(2), 357-381.",
    "Lundberg, S. M. et Lee, S.-I. (2017). A unified approach to interpreting model predictions. Advances in Neural Information Processing Systems, 30.",
    "Van Wagoner, J. C. et al. (1990). Siliciclastic sequence stratigraphy in well logs, cores, and outcrops. AAPG Methods in Exploration Series, 7.",
    "Statoil (1993). Discovery evaluation report, well 15/9-19 SR.",
    "Statoil (2005). Plan de développement et d'exploitation du champ de Volve.",
    "Equinor et partenaires de la licence Volve. Volve field dataset, Equinor Open Data Licence.",
    "FORCE (2020). Jeu de données de la compétition de prédiction de lithologie."]:
    p = d.add_paragraph(x)
    p.paragraph_format.left_indent, p.paragraph_format.first_line_indent = Cm(1), Cm(-1)

chapitre("Annexes")
H2("Annexe A — Outils et reproductibilité")
P("Le code est écrit en Python (dossier SEQUENTAL : src, scripts, tests, notebooks), les données dans une base SQLite. L'ordre "
  "d'exécution est décrit dans le fichier README.md. Une application Streamlit permet de consulter les puits, les propriétés, la "
  "table statique, la production et les interprétations. Les données de Volve ne sont pas redistribuées.")
H2("Annexe B — Usage d'un assistant d'intelligence artificielle")
P("Un assistant d'intelligence artificielle (Claude, Anthropic) a été utilisé pour écrire le code, exécuter les analyses, proposer "
  "des surfaces séquentielles et rédiger ce mémoire. L'auteur a fixé les orientations, pris les décisions de méthode et fourni "
  "des données. Les résultats n'ont pas été relus par un géologue ni par un ingénieur de réservoir.")

(ROOT / "docs").mkdir(exist_ok=True)
d.save(ROOT / "docs/Memoire.docx")
print("figures", legende.n["Figure"], "tableaux", legende.n["Tableau"])
