"""Rapport final du projet (blocs A, B et C) : synthese complete avec contexte, discussion et conclusion. Les chiffres viennent des fichiers outputs/ ; les phrases sont ecrites a la main."""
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
    t.rows[0]._tr.get_or_add_trPr().append(OxmlElement("w:tblHeader"))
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


# chiffres lus dans les fichiers
pet = pd.read_csv(OUT / "s10_petrophysique_par_puits.csv")
ret = pet[(pet["statut"] == "ok") & (pet["retenu"] == 1)]
cmp_ = pd.read_csv(OUT / "s10_comparaison_equinor.csv")
cmp_ = cmp_[cmp_["puits"].isin(ret["puits"])]
vol = pd.read_csv(OUT / "s12c_volumes_P90_P50_P10.csv")
perm = pd.read_csv(OUT / "s11b_permeabilite_scores.csv").groupby("modele")[["R2", "RMSE_decades"]].mean().round(2)
tst = pd.read_csv(OUT / "s11a_tests_H2.csv")
tab = pd.read_csv(OUT / "s13_table_statique.csv")
s16 = pd.read_csv(OUT / "s16_scores.csv"); s17 = pd.read_csv(OUT / "s17_scores.csv")
refc = pd.read_csv(OUT / "s17b_references_court_terme.csv"); arps = pd.read_csv(OUT / "s15_arps_par_puits.csv")
tous = pd.concat([s16, s17], ignore_index=True); tous = tous[tous["puits"] == "TOUS"]
def rm(modele, jeu, scen="prevision", plan="temporel"):
    return tous[(tous.scenario == scen) & (tous.plan == plan) & (tous.modele == modele) & (tous.jeu == jeu)]["RMSE"].iloc[0]
JA, JB = "A_exploitation", "B_exploitation+geologie"
veille = refc[(refc.reference == "persistance_veille") & (refc.puits == "TOUS")]["RMSE"].iloc[0]
def f0(x): return f"{x:,.0f}".replace(",", " ")
ecart = {k: (cmp_[f"{k}_ici"] - cmp_[f"{k}_equinor"]) for k in ("NTG", "phi", "sw")}

t = d.add_heading("Rapport final — De la stratigraphie séquentielle à la prédiction de production par ML et DL : le champ de Volve", 0)
for r in t.runs:
    r.font.size = Pt(19)
P("Synthèse du projet intégré « de la stratigraphie séquentielle à la prédiction de production par ML et DL ». "
  "État au 28 décembre 2026. Les trois blocs sont réalisés ; la validation géologique par un géologue reste à faire.")

H1("Contexte et objectifs")
P("Les modèles de prédiction de production s'appuient surtout sur l'historique des débits et les paramètres d'exploitation. La géologie du réservoir y "
  "est rarement intégrée de façon explicite. Ce projet teste, sur un seul jeu de données réel et public, le champ de Volve (mer du Nord, "
  "grès jurassiques de la Formation Hugin, produit de 2008 à 2016), si une caractérisation séquentielle et pétrophysique obtenue par machine learning "
  "améliore la prédiction de la production des puits.")
T([["Hypothèse", "Énoncé", "Statut"],
   ["H1", "Une interprétation séquentielle proposée par un assistant est retenue en grande partie (70 %) par le géologue après vérification, et réduit le temps d'interprétation", "Non mesurée"],
   ["H2", "La qualité du réservoir diffère entre cortèges sédimentaires", "Compatible, non démontrée"],
   ["H3", "Des variables géologiques améliorent la prédiction de production par rapport à l'exploitation seule", "Non démontrée"],
   ["H4", "Un modèle DL apporte un gain sur un modèle ML et sur un déclin classique", "DL > ML ; pas de gain sur la persistance à un jour"]], [1.4, 11.4, 3.8])
P("Données : jeu public de Volve (Equinor Open Data Licence, en citant Equinor et les partenaires) et jeu FORCE 2020 pour entraîner les faciès. "
  "Les données ne sont pas redistribuées avec ce rapport ni avec le code.")

H1("1. En bref")
P("Les blocs A et B transforment les diagraphies de 20 puits de Volve en un cadre géologique et en une table de variables "
  "statiques par puits, que le bloc C a utilisée pour prédire la production des 5 puits producteurs. La chaîne de calcul est complète et reproductible. "
  "La validation par le géologue n'est pas faite : les surfaces, les cortèges et les faciès restent des propositions.")
T([["Question", "Réponse à ce jour", "Niveau de preuve"],
   ["Peut-on repérer sable et boue par ML ?", "Oui, avec réserves : AUC 0,83 sur les faciès de carotte de 19A", "Moyen, un puits de référence"],
   ["Les surfaces automatiques sont-elles justes ?", "Toit et base de la Hugin retrouvés ; zonation interne non (22 % contre 24 % au hasard)", "Moyen"],
   ["H1 : l'interprétation assistée est-elle retenue à 70 % ?", "Non mesurée : la revue du géologue n'est pas faite", "Aucun"],
   ["H2 : la qualité diffère-t-elle selon les cortèges ?", "Oui dans les puits, mais en partie par construction ; non testable entre puits", "Faible"],
   ["La pétrophysique reproduit-elle celle d'Equinor ?", f"Porosité oui (écart absolu moyen {ecart['phi'].abs().mean():.3f}) ; Sw trop haute de {ecart['sw'].mean():.2f}".replace(".", ","), "Bon sur 7 puits"],
   ["Les volumes sont-ils cohérents ?", "P50 de 24,9 millions de Sm³ contre 26,7 pour le plan de développement (2005), sans le contact", "Contrôle de cohérence"],
   ["H3 : la géologie améliore-t-elle la prédiction ?", "Non démontrée : gains irréguliers avec 5 producteurs ; en prévision la géologie pèse 0 à 1 % du SHAP", "Faible (5 puits)"],
   ["La géologie prédit-elle la répartition du débit entre zones (PLT) ?", "Parfois : très bien sur F-14, moyennement sur F-12, mal sur F-11 B (section 9)", "Exploratoire (3 puits)"],
   ["H4 : le LSTM bat-il le ML et Arps ?", f"Il bat le Random Forest et l'ANN (RMSE {f0(rm('LSTM', JA))} contre {f0(rm('RandomForest', JA))} et {f0(rm('ANN', JA))} Sm³/j), mais pas le débit de la veille ({f0(veille)})", "Moyen"]], [5.2, 8.2, 3.2])

H1("2. Enchaînement du travail")
T([["Étape", "Contenu", "Livrable principal"],
   ["S1–S2", "Inventaire, base SQL (LAS, DLIS, sommets, déviation, export Oracle d'OpenWorks)", "bloc_a.db, base lisible"],
   ["S3–S4", "Contrôle qualité, exploration", "Notebooks S3 et S4"],
   ["S5–S6", "Faciès RF et XGBoost (entraînés sur FORCE 2020), validation par puits", "Faciès prédits par puits"],
   ["S7", "Électrofaciès (K-means, 5 groupes)", "Groupes et croisements"],
   ["S8–S9", "Surfaces, cortèges, interprétation assistée intégrée (diagraphies, carotte, zonation, biostratigraphie)", "203 surfaces sur 19 puits, fiches de revue"],
   ["S10", "Pétrophysique : Vsh, porosité, Sw d'Archie, épaisseur utile", "Logs et tableau par puits"],
   ["S11", "Qualité par cortège (H2) ; perméabilité", "Tests et scores"],
   ["S12", "Failles en profondeur, distances ; volumes Monte Carlo", "Distances, P90/P50/P10"],
   ["S13", "Table statique par puits", "s13_table_statique.csv"],
   ["S14", "Préparation de la production : nettoyage, fermetures, variables dérivées", "production_propre.csv"],
   ["S15", "Déclin d'Arps par puits", "Prévisions de référence"],
   ["S16", "XGBoost et Random Forest, avec et sans géologie (H3)", "Scores par puits"],
   ["S17", "ANN et LSTM, mêmes jeux (H4)", "Scores et référence à un jour"],
   ["S18", "SHAP et lien géologie-production", "Importances, tableau par puits"]], [1.8, 10.2, 4.6])

H1("3. Bloc A en résumé")
P("Le détail figure dans le rapport du bloc A. Trois points commandent la lecture du reste.")
B(["Les faciès ML donnent 82 à 99 % de sable partout. Ils séparent bien sable et boue, mais ne distinguent pas les milieux de dépôt.",
   "Les cinq électrofaciès décrivent surtout les diagraphies et le fluide (EF1 et EF3 diffèrent par la résistivité), pas la géologie. "
   "Leur lien avec les faciès génétiques est quasi nul.",
   "L'interprétation intégrée (203 surfaces : 12 fortes, 98 moyennes, 93 faibles) utilise la zonation d'Equinor comme entrée. "
   "Un accord avec cette zonation ne prouve donc rien. Les puits à diagraphies seules (F-10, F-11B, F-15B, F-15D) sont les moins fiables. "
   "Le puits F-5 est écarté volontairement : il sert de contrôle pour l'interprétation manuelle."])
FIG("s9f_panneau_correlation.png", "Figure 1. Panneau de corrélation proposé (F-12, F-14, 19A, F-4), à revoir par le géologue.", 15)

H1("4. Bloc B : pétrophysique (S10)")
P("Les paramètres sont ceux des rapports pétrophysiques d'Equinor : Vsh linéaire sur le gamma ray (GRmax 120), porosité densité "
  "(matrice 2,65, fluide 0,9), Archie avec a = 1, m = 2,02, n = 2,45 et Rw = 0,07 Ω·m à 20 °C ramené à 111 °C. "
  "Les coupures sont celles d'Equinor (porosité > 0,10 et Vsh < 0,50) ; le critère Sw < 0,5 pour le sable utile est celui du projet.")
P(f"Vingt puits ont été calculés. Quatre sont exclus parce que leur intervalle Hugin n'est pas fiable : F-1, F-10 et F-15 (aucun toit pointé), "
  f"et F-1A (base prise à la fin du log). F-15D est conservé avec un intervalle corrigé pour le bloc B : c'est un drain horizontal de géosteering dans la "
  f"Hugin supérieure, borné à sa sortie dans la Heather (4 572 m MD, sommet Heather #2), au lieu de la fin du log. Il reste {len(ret)} puits.")
rows = [["Grandeur", "Écart moyen avec Equinor", "Écart absolu moyen"]]
for k, nom in (("NTG", "Proportion de sable (NTG)"), ("phi", "Porosité"), ("sw", "Saturation en eau")):
    rows.append([nom, f"{ecart[k].mean():+.3f}".replace(".", ","), f"{ecart[k].abs().mean():.3f}".replace(".", ",")])
T(rows, [6, 5, 5])
P(f"Comparaison sur {len(cmp_)} puits dont Equinor publie les résultats. La porosité concorde ; la proportion de sable et Sw sont un peu "
  "trop élevées chez nous. Sw dépend de Rw, de m et d'une porosité calculée sur la densité seule ; je n'ai pas isolé la cause.")
FIG("s10_planche_petrophysique.png", "Figure 2. Vsh, porosité et Sw pour F-12, F-14 et 19A ; en jaune, le sable utile.", 16)

H1("5. Bloc B : qualité par cortège et perméabilité (S11)")
H2("Test de H2")
P("Les cortèges sont ceux proposés en S8 (TST, HST, LST). L'unité statistique est le bloc d'1 m, car les échantillons de 0,1 à 0,15 m "
  "sont très corrélés : 2 686 blocs sur 12 puits.")
sig = int((tst["p"] < 0.05).sum())
B([f"Dans les puits : {sig} tests sur {len(tst)} sont significatifs à 5 %. Le LST est le plus propre et le plus poreux dans la majorité des puits.",
   "Entre puits : seulement 6 puits ont à la fois LST et HST ; avec 6 paires, le plus petit p possible d'un test apparié est 0,031. LST contre HST sort à p = 0,031 pour Vsh et Sw (le maximum de significativité possible) et à 0,0625 pour la porosité, non significatif. TST contre HST n'est pas testable.",
   "Le Vsh est tiré du gamma ray, qui sert aussi à définir les cortèges : la différence est en partie circulaire. La porosité, tirée de la densité, l'est moins, "
   "mais ses écarts sont plus faibles. La saturation reflète les fluides, pas la roche.",
   "Les LST sont conservés sur votre décision, alors que Folkestad et Satur (2008) n'en trouvent pas dans la Hugin."])
P("Conclusion prudente : les données sont compatibles avec H2, sans la démontrer.")
H2("Perméabilité")
P("Aucune mesure de perméabilité sur carotte n'est disponible sous forme numérique : les tables d'analyse du dump Oracle sont vides, "
  "et les rapports de carotte sont des PDF scannés. La cible est la courbe KLOGH des fichiers CPI d'Equinor (15/9-19 SR, 19A, 19 BT2). "
  "Elle suit la formule log K = 8·φ − 9·Vsh + 2 (rapport KLOGH/formule de 1,000 sur deux puits sur trois).")
T([["Modèle (validation, un puits laissé de côté)", "R² moyen", "Erreur (décades)"]] +
  [[m.replace("_", " "), perm.loc[m, "R2"], perm.loc[m, "RMSE_decades"]] for m in
   ("moyenne_entrainement", "formule_Equinor_sur_S10", "ANN", "regression_lineaire")], [8.6, 3.6, 4])
P("Le réseau de neurones ne fait pas mieux que la régression linéaire ni que la formule appliquée à notre pétrophysique. "
  "Sur 3 puits, il reproduit un calcul d'Equinor, pas une perméabilité mesurée. Décision validée : le bloc C utilisera la formule, "
  "qui s'applique à tous les puits.")

H1("6. Bloc B : failles et volumes (S12)")
H2("Failles")
P("Les batons de failles et les polygones du toit et de la base de la Hugin sont en temps (TWT). La loi du VSP de F-15A s'écartait de 19 m en moyenne "
  "des pointes d'Equinor et ne couvrait pas la plupart des failles. Elle est remplacée par un polynôme ajusté sur 208 pointes de tous les puits ; "
  "en validation puits par puits, l'écart absolu moyen est de 21 m. Cette erreur s'ajoute à celle de la pointe sismique.")
B(["Failles à moins de 15 m de l'intervalle Hugin : F-14, F-1C, F-15D, F-1B et F-11B. À cette distance, la valeur est peu précise.",
   "Puits à plus de 200 m : F-15B, F-15C et F-4."])
FIG("s12b_carte_failles.png", "Figure 3. Batons de failles (gris), polygones du toit de la Hugin (rouge) et puits (bleu).", 11)
H2("Volumes en place")
P("STOOIP = volume brut × fraction de pores à hydrocarbures ÷ Bo. Les cartes de toit et de base ne sont pas disponibles : le volume brut "
  "(217,4 millions de m³) vient du plan de développement de 2005, avec un coefficient de variation supposé de 15 %. Le Bo suit la distribution du plan. "
  "La fraction de pores vient de notre pétrophysique, au-dessus du contact de 3 120 m, pondérée par l'épaisseur verticale.")
rows = [["Scénario", "P90", "P50", "P10"]]
for _, r in vol.iterrows():
    nom = str(r["CV_GRV_suppose"])
    if nom in ("0.1", "0.25"):
        continue
    nom = "Puits en conditions initiales, CV 15 %" if nom == "0.15" else nom
    nom = nom.replace("tous puits retenus (Sw non initiale dans F-11/F-15/F-1), CV 0.15", "Tous les puits retenus, CV 15 %")
    rows.append([nom, *(f"{r[k]:.1f}".replace(".", ",") for k in ("P90", "P50", "P10"))])
T(rows, [9.6, 2.2, 2.2, 2.2])
P("Millions de Sm³. Le scénario principal retient 19A, F-12, F-14, F-4 et F-5 (HKPF 0,161 ; plan de développement : 0,15). "
  "Les puits F-11, F-15 et F-1 traversent un réservoir déjà épuisé ou balayé, leur Sw n'est pas initiale. Cette sélection repose sur des dates "
  "de forage tirées de ma connaissance du champ, pas d'un fichier du projet : à vérifier. Le contact huile/eau, facteur dominant du plan, n'est "
  "pas tiré : la fourchette est donc plus étroite. Ce calcul est un contrôle de cohérence, pas un nouveau STOOIP.")
FIG("s12c_monte_carlo.png", "Figure 4. Distribution Monte Carlo et valeurs du plan de développement (pointillés).", 11)

H1("7. Table statique pour le bloc C (S13)")
P(f"La table s13_table_statique.csv compte {len(tab)} puits et {tab.shape[1]} variables : propriétés de la Hugin, perméabilité calculée, proportions de faciès "
  "et d'électrofaciès, propriétés par cortège et distances aux failles. Le dictionnaire des variables est fourni (s13_dictionnaire.csv).")
B([f"Seulement {len(tab)} puits : les modèles de production devront être validés en laissant un puits de côté, avec des scores incertains.",
   f"{int(tab.isna().sum().sum())} cases sont vides : quatre puits n'ont aucun cortège. Ce sont de vraies absences, pas des zéros.",
   "Les faciès ML varient peu d'un puits à l'autre (82 à 99 % de sable) ; les électrofaciès varient davantage.",
   "Les variables par cortège viennent de cortèges non validés. Sw n'est initiale que pour 5 puits.",
   "Les épaisseurs sont mesurées le long du trou : 680 à 1 240 m dans les puits horizontaux (F-11 B, F-14, F-1C) ne sont pas une épaisseur de réservoir."])

H1("8. Bloc C : production, ML et DL (S14 à S18)")
P("Cible : le débit d'huile des jours en marche des 5 producteurs (F-1C, F-11 B, F-12, F-14, F-15D), à partir des données journalières de Volve. "
  "Découpage temporel commun : entraînement avant le 1er juillet 2015, test après ; un second plan laisse un puits de côté. "
  "Jeu A : variables d'exploitation seules ; jeu B : A plus 8 variables de la table statique.")
rows = [["Prévision, validation temporelle", "RMSE jeu A (Sm³/j)", "RMSE jeu B (Sm³/j)"],
        ["Débit de la veille recopié", f0(veille), "—"]]
for m in ("LSTM", "ANN", "RandomForest", "XGBoost"):
    rows.append([m.replace("RandomForest", "Random Forest"), f0(rm(m, JA)), f0(rm(m, JB))])
rows.append(["Arps (prévision à long terme, moyenne des puits)", f0(arps["RMSE_Arps"].mean()), "—"])
T(rows, [8.2, 4, 4])
B(["Le LSTM est le meilleur modèle appris, mais ne bat pas le débit de la veille. La référence à un jour a été ajoutée après avoir vu les scores ; c'est elle qui change la lecture.",
   "Arps n'est pas comparable aux modèles du scénario prévision : sa prévision couvre jusqu'à 14 mois, la leur un jour. Il a des R² négatifs sur 4 puits sur 5.",
   "La géologie ne sert pas : elle dégrade le LSTM (70 à 133 Sm³/j en temporel) et ne prend que 5 valeurs, qui identifient le puits (part de la variance du SHAP expliquée par le puits : 0,98 à 0,99 en diagnostic).",
   "Lien géologie-production : le millésime du puits est confondu avec toutes les propriétés ; les deux puits forés en 2008 ont le plus produit. Aucun effet géologique ne peut être établi avec 5 puits.",
   "Le détail est dans le rapport du bloc C."])
FIG("s18_shap_prevision.png", "Figure 5. SHAP du XGBoost (jeu B, scénario prévision) : les variables du passé dominent, la géologie est négligeable.", 11)

H1("9. Analyse complémentaire : débit par zone (diagraphies de production, PLT)")
sc = pd.read_csv(OUT / "s18c_plt_scores.csv")
PU = ["15/9-F-12", "15/9-F-14", "15/9-F-11 B"]
def ec(puits, pred, campagne="premiere"):
    x = sc[(sc.puits == puits) & (sc.predicteur == pred) & (sc.campagne == campagne) & (sc.fluide == "liquide")]
    return f"{100 * x['erreur_abs_moyenne'].iloc[0]:.0f}"
P("La production journalière ne donne qu'un débit par puits. Des diagraphies de production (PLT) de Volve donnent le débit de chaque zone perforée : "
  "F-12 et F-14 en mars 2009 et en 2010, F-11 B en octobre 2015. La question devient : la géologie calculée à partir des diagraphies "
  "prédit-elle la répartition du débit entre les zones d'un puits ?")
P("Méthode : la part d'une zone est la différence des débits cumulés de part et d'autre ; on la compare à la part de kh (perméabilité de la formule "
  "d'Equinor × épaisseur perforée), de porosité × épaisseur, de longueur perforée, et à des parts égales. La comparaison porte sur le liquide, "
  "puisqu'une perméabilité ne dit pas si le fluide est de l'huile ou de l'eau. Ce choix a été fait après avoir vu les résultats en huile de F-12 et F-14 ; "
  "la méthode a ensuite été appliquée sans changement à F-11 B (zones 7 et 8 réunies, faute de mesure entre elles).")
T([["Écart moyen à la part mesurée (points), première campagne", "F-12 (5 zones)", "F-14 (6 zones)", "F-11 B (7 zones)"]] +
  [[nom] + [ec(w, cle) for w in PU] for nom, cle in (("kh calculé", "kh calculé"), ("Porosité × épaisseur", "h·phi"),
                                                     ("Longueur perforée", "longueur"), ("Parts égales", "parts égales"))],
  [7.6, 3, 3, 3])
P(f"En 2010, l'écart du kh est de {ec(PU[0], 'kh calculé', 'seconde')} points sur F-12 et {ec(PU[1], 'kh calculé', 'seconde')} sur F-14.")
FIG("s18c_plt.png", "Figure PLT. Débit de liquide mesuré par zone et prédicteurs géologiques.", height=17)
B(["F-14 : très bon accord. F-12 : accord moyen. F-11 B : le kh fait à peine mieux que des parts égales ; la perforation du haut donne 67 % du liquide pour 20 % du kh.",
   "F-11 B : la productivité par zone calculée dans le rapport Statoil (qui tient compte des pressions) s'écarte aussi du kh : 4 % contre 49 % pour les perforations 3 à 6. La cause n'est pas connue.",
   "F-14 : entre 2009 et 2010, la zone 3 reste la principale en liquide mais produit surtout de l'eau ; la géologie indique où le fluide circule, pas sa nature.",
   "Portée : la géologie prédit parfois bien la répartition du débit, pas de façon fiable. Trois puits, 18 zones, analyse exploratoire. Ni le ML ni les cortèges ne sont testés ici, et ce n'est pas H3 (prévision dans le temps)."])

H1("10. Limites d'ensemble")
B(["Rien n'est validé par un géologue. Les surfaces, les cortèges et les faciès sont des propositions.",
   "La zonation d'Equinor est une entrée de l'interprétation intégrée : elle ne peut plus servir de contrôle indépendant.",
   "La pétrophysique est un calcul simple (densité seule, m et Rw fixes, pas de correction d'argile) calé sur les paramètres publiés par Equinor.",
   "La perméabilité n'est pas mesurée. Les volumes dépendent du plan de développement pour le volume brut et le Bo.",
   "Seulement 5 producteurs dans le bloc C : aucune conclusion statistique sur H3 ni sur l'effet de la géologie.",
   "Les scores de prévision du bloc C portent sur 14 mois de fin de vie ; pas de recherche d'hyperparamètres, trois graines.",
   "L'analyse PLT porte sur 3 puits ; les campagnes d'un même puits ne sont pas indépendantes, et les dates de 2010 viennent du titre des tracés.",
   "Les données de Volve sont sous licence Equinor Open Data : elles ne sont pas redistribuées avec ce rapport."])

H1("11. Suite")
T([["Priorité", "Action", "Responsable"],
   ["1", "Revue des fiches H1 (F-12, F-14, 19A) avec durée par puits, puis mesure de H1", "Géologue"],
   ["2", "Interprétation de F-5 sans proposition, avec sa durée", "Géologue"],
   ["3", "Vérifier les dates de forage utilisées pour les conditions initiales", "Vous"],
   ["4", "Comprendre l'écart sur F-11 B ; PLT d'autres puits ; lien entre PLT et cortèges ; prévisions à plusieurs horizons", "Assistant"],
   ["5", "Restitution : application Streamlit, image Docker, rapport final et présentation (S19, S20)", "Assistant"]],
  [1.8, 11.4, 3.4])

H1("12. Discussion")
B(["Les résultats positifs sont techniques : une chaîne reproductible de la diagraphie à la prévision, une pétrophysique cohérente avec celle d'Equinor (porosité à 0,007 près), des volumes du même ordre que le plan de développement.",
   "Les résultats négatifs sont des résultats : la géologie n'améliore pas la prédiction avec 5 producteurs, et le deep learning ne bat pas le débit de la veille. Le projet montre surtout où les conclusions s'arrêtent, faute de puits et de validation.",
   "Plusieurs verdicts dépendent de choix faits après avoir vu des scores (référence à un jour, sélection des puits en conditions initiales). Ils sont signalés, mais un lecteur critique doit les considérer comme exploratoires.",
   "Les PLT montrent l'intérêt d'une mesure indépendante : avec F-12 et F-14 seuls, la conclusion sur le kh aurait été trop optimiste ; F-11 B la nuance.",
   "Le risque principal est le même dans les trois blocs : confondre une propriété du puits avec un effet géologique (Vsh circulaire avec les cortèges, variables statiques servant d'identifiant, millésime du puits).",
   "La valeur de l'interprétation assistée ne peut être jugée qu'après la revue du géologue ; le montage (seuil de 70 % fixé avant la revue, F-5 en contrôle sans proposition) est prêt pour le faire."])

H1("13. Conclusion")
P("Le projet livre une chaîne complète, des diagraphies de 20 puits à la prévision de production de 5 producteurs, avec ses limites écrites. "
  "La caractérisation géologique est une proposition en attente de validation. Elle n'améliore pas, sur ces données, la prédiction du débit, et "
  "un modèle LSTM ne dépasse pas un simple débit de la veille. À l'échelle des zones perforées, le kh calculé prédit bien la répartition du débit sur "
  "un puits, moyennement sur un autre et mal sur le troisième. Pour aller plus loin, il faut davantage de PLT, plusieurs horizons de prévision et la revue du géologue.")

H1("14. Reproductibilité et livrables")
B(["Code : dossier SEQUENTAL (src, scripts, tests, notebooks) ; ordre d'exécution dans README.md ; dépôt Git local (pas de publication).",
   "Bases : data/processed/bloc_a.db (travail) et volve_bloc_a.db (lisible, avec dictionnaire).",
   "Application : app/app.py (Streamlit), testée page par page ; Dockerfile et docker-compose.yml écrits, l'image n'a pas été construite (le moteur Docker n'était pas démarré).",
   "Documents : rapport du bloc A, synthèse A+B, rapport du bloc C, synthèse A+B+C, ce rapport final, présentation de 10 minutes.",
   "Les données de Volve sont montées au lancement ; elles ne sont pas dans l'image ni dans le dépôt."])

H1("Sources")
B(["Equinor et les partenaires de la licence Volve : jeu de données Volve (Equinor Open Data Licence).",
   "FORCE 2020 : jeu de données de la compétition de lithologie.",
   "Arps, J. J. (1945), Analysis of decline curves, Transactions of the AIME, 160, 228-247 ; Lundberg, S. M. et Lee, S.-I. (2017), A unified approach to interpreting model predictions, NeurIPS.",
   "Statoil, Plan de développement et d'exploitation de Volve (2005) ; rapports pétrophysiques de Volve ; rapport d'évaluation de la découverte 15/9-19 SR (1993).",
   "Homewood, P., Guillocheau, F., Eschard, R. et Cross, T. A. (1992), Bull. Centres Rech. Explor.-Prod. Elf-Aquitaine, 16(2), 357-381.",
   "Folkestad, A. et Satur, N. (2008), Sequence stratigraphy in a rift basin : Hugin Formation, AAPG Search and Discovery 40309."])

(ROOT / "docs").mkdir(exist_ok=True)
d.save(ROOT / "docs/Rapport_final.docx")
print("ok")
