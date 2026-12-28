"""Presentation de 10 minutes (12 diapositives) : blocs A, B et C. Chiffres lus dans outputs/."""
from pathlib import Path

import pandas as pd
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.util import Cm, Pt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
NAVY = RGBColor(0x1F, 0x3A, 0x5F)
prs = Presentation()
prs.slide_width, prs.slide_height = Cm(33.867), Cm(19.05)
BLANK = prs.slide_layouts[6]


def f0(x): return f"{x:,.0f}".replace(",", " ")


def slide(titre, puces=None, image=None, note=None, image_w=15.5, tableau=None, puces_w=None):
    s = prs.slides.add_slide(BLANK)
    tb = s.shapes.add_textbox(Cm(1.2), Cm(0.6), Cm(31.4), Cm(2.2)).text_frame
    tb.word_wrap = True
    tb.text = titre
    tb.paragraphs[0].font.size, tb.paragraphs[0].font.bold = Pt(28), True
    tb.paragraphs[0].font.color.rgb = NAVY
    larg = puces_w or (31.4 if not image else 15.2)
    if puces:
        haut = 3.2 if not tableau else 3.4 + 1.1 * len(tableau) + 0.8
        t = s.shapes.add_textbox(Cm(1.2), Cm(haut), Cm(larg), Cm(14)).text_frame
        t.word_wrap = True
        for i, x in enumerate(puces):
            p = t.paragraphs[0] if i == 0 else t.add_paragraph()
            p.text = "• " + x
            p.font.size = Pt(18)
            p.space_after = Pt(8)
    if image and (OUT / image).exists():
        s.shapes.add_picture(str(OUT / image), Cm(17.2), Cm(3.4), width=Cm(image_w))
    if tableau:
        rows, cols = len(tableau), len(tableau[0])
        sh = s.shapes.add_table(rows, cols, Cm(1.2), Cm(3.4), Cm(31.4), Cm(1.1 * rows)).table
        for i, r in enumerate(tableau):
            for j, v in enumerate(r):
                c = sh.cell(i, j); c.text = str(v)
                for p in c.text_frame.paragraphs:
                    p.font.size = Pt(15); p.font.bold = (i == 0)
    if note:
        s.notes_slide.notes_text_frame.text = note
    return s


s16 = pd.read_csv(OUT / "s16_scores.csv"); s17 = pd.read_csv(OUT / "s17_scores.csv")
ref = pd.read_csv(OUT / "s17b_references_court_terme.csv"); ar = pd.read_csv(OUT / "s15_arps_par_puits.csv")
tous = pd.concat([s16, s17]); tous = tous[tous.puits == "TOUS"]
rm = lambda m, j: tous[(tous.scenario == "prevision") & (tous.plan == "temporel") & (tous.modele == m) & (tous.jeu == j)]["RMSE"].iloc[0]
JA, JB = "A_exploitation", "B_exploitation+geologie"
veille = ref[(ref.reference == "persistance_veille") & (ref.puits == "TOUS")]["RMSE"].iloc[0]
vol = pd.read_csv(OUT / "s12c_volumes_P90_P50_P10.csv")
v = vol[vol["CV_GRV_suppose"].astype(str) == "0.15"].iloc[0]

# 1
s = prs.slides.add_slide(BLANK)
t = s.shapes.add_textbox(Cm(2), Cm(5), Cm(30), Cm(8)).text_frame; t.word_wrap = True
t.text = "De la stratigraphie séquentielle à la prédiction de production à Volve"
t.paragraphs[0].font.size, t.paragraphs[0].font.bold, t.paragraphs[0].font.color.rgb = Pt(38), True, NAVY
p = t.add_paragraph(); p.text = "Géologie, ingénierie de réservoir, ML et DL sur un jeu de données public (Equinor, licence Volve)"; p.font.size = Pt(20)
p = t.add_paragraph(); p.text = "Présentation de 10 minutes ; résultats au 27 décembre 2026"; p.font.size = Pt(16)
s.notes_slide.notes_text_frame.text = "Annoncer d'emblée : tout est réalisé, mais rien n'est validé par un géologue, et les conclusions sur la géologie et la production sont prudentes."

slide("Question et plan", [
    "Question : une caractérisation séquentielle et pétrophysique, obtenue par ML, améliore-t-elle la prédiction de la production ?",
    "Bloc A : cadre géologique à partir des diagraphies (faciès, surfaces, cortèges).",
    "Bloc B : propriétés du réservoir et volumes (pétrophysique, perméabilité, failles, STOOIP).",
    "Bloc C : production des 5 puits producteurs ; Arps, ML, DL, interprétation.",
    "Hypothèses : H1 interprétation assistée, H2 qualité par cortège, H3 apport de la géologie, H4 DL contre ML.",
], note="40 secondes.")

slide("Données et méthode", [
    "20 puits de Volve : diagraphies (LAS, DLIS), sommets, déviation, export Oracle d'OpenWorks, rapports Equinor.",
    "Faciès : XGBoost entraîné sur FORCE 2020, validé puits par puits ; électrofaciès par K-means.",
    "Interprétation assistée : l'assistant propose, le géologue vérifie et corrige.",
    "Production : données journalières 2007-2016, 5 producteurs, 2 injecteurs.",
    "Protocole : découpage temporel (test après le 1er juillet 2015), puis un puits laissé de côté.",
], note="40 secondes. Insister sur la validation puits par puits et sur le découpage temporel.")

slide("Bloc A : faciès et électrofaciès", [
    "Faciès ML : AUC sable/boue de 0,83 sur la carotte de 19A.",
    "Mais 82 à 99 % de sable partout : séparation sable/boue seulement.",
    "Électrofaciès : 5 groupes stables, liés au fluide et aux diagraphies, pas aux milieux de dépôt.",
    "Niveaux cimentés mal détectés (rappel 0,09 sur calcaire et marne).",
], image="s7_planche_15_9-19A.png", note="40 secondes. Honnêteté : utilisable avec réserves.", image_w=15.5)

slide("Bloc A : surfaces et interprétation assistée", [
    "203 surfaces sur 19 puits : 12 fortes, 98 moyennes, 93 faibles.",
    "Quatre familles de preuves : diagraphies, faciès de carotte, zonation Equinor, biostratigraphie.",
    "La zonation Equinor est une entrée : un accord avec elle ne prouve rien.",
    "H1 (70 % retenues) non mesurée : la revue du géologue reste à faire.",
    "F-5 gardé comme puits de contrôle, sans proposition.",
], image="s9f_panneau_correlation.png", image_w=15.5, note="1 minute. Le point le plus important du bloc A : c'est une proposition, pas une interprétation validée.")

slide("Bloc B : pétrophysique", [
    "Paramètres publiés par Equinor : Vsh sur GR, porosité densité, Archie.",
    "16 puits retenus ; F-1, F-10, F-15 et F-1A écartés (intervalle Hugin non fiable).",
    "Comparaison avec Equinor sur 7 puits : porosité à 0,007 près, Sw trop haute de 0,085, NTG de +0,06.",
    "F-15D : drain horizontal, intervalle borné à la sortie dans la Heather.",
], image="s10_planche_petrophysique.png", image_w=15.5, note="30 secondes.")

slide("Bloc B : perméabilité, cortèges, volumes", [
    "Pas de perméabilité de carotte numérique : l'ANN apprend la courbe KLOGH d'Equinor (3 puits).",
    "L'ANN (R² 0,74) ne fait pas mieux que la régression linéaire (0,77) ni que la formule : le bloc C utilise la formule.",
    "H2 : le LST est plus propre et plus poreux dans les puits, mais Vsh est circulaire avec les cortèges ; non testable entre puits.",
    f"STOOIP P90/P50/P10 : {v['P90']:.1f} / {v['P50']:.1f} / {v['P10']:.1f} Mm³ Sm³ contre 20,9 / 26,7 / 35,2 (plan de 2005), sans le contact.",
], image="s12c_monte_carlo.png", image_w=15.5, note="1 minute. Le calcul est un contrôle de cohérence, pas un nouveau STOOIP.")

slide("Bloc C : protocole et référence d'Arps", [
    "Cible : débit d'huile des jours en marche ; jeu A (exploitation) contre jeu B (+ 8 variables géologiques).",
    "Scénario prévision (information jusqu'à la veille) et scénario diagnostic (conditions du jour).",
    f"Arps : RMSE moyenne {f0(ar['RMSE_Arps'].mean())} Sm³/j, R² négatifs sur 4 puits sur 5.",
    "Arps prévoit à long terme ; les modèles à un jour : comparaison non équivalente.",
], image="s15_declin_arps.png", image_w=15.5, note="40 secondes.")

rows = [["Prévision, validation temporelle", "RMSE jeu A (Sm³/j)", "RMSE jeu B (Sm³/j)"], ["Débit de la veille recopié", f0(veille), "—"]]
for m in ("LSTM", "ANN", "RandomForest", "XGBoost"):
    rows.append([m.replace("RandomForest", "Random Forest"), f0(rm(m, JA)), f0(rm(m, JB))])
rows.append(["Arps (long terme)", f0(ar["RMSE_Arps"].mean()), "—"])
slide("Bloc C : ML et DL (H3 et H4)", [
    "Le LSTM est le meilleur modèle appris, mais le débit de la veille recopié fait mieux (50).",
    "La géologie (jeu B) dégrade le LSTM et n'aide qu'irrégulièrement les autres modèles.",
    "H4 : DL meilleur que ML, pas meilleur que la persistance à un jour ; un résultat valable.",
], tableau=rows, note="1 minute 10. Le LSTM est le meilleur modèle appris mais ne bat pas la veille ; la géologie le dégrade.")

slide("Bloc C : que disent les modèles ?", [
    "SHAP en prévision : passé 74 %, exploitation 26 %, géologie 0 %.",
    "En diagnostic, la géologie pèse 17 à 27 %, mais elle identifie le puits (0,98 de la variance).",
    "5 producteurs : 5 valeurs de chaque variable statique.",
    "Le millésime du puits est confondu avec toutes les propriétés : aucun effet géologique établi.",
], image="s18_shap_prevision.png", image_w=14.5, note="30 secondes.")

plt_sc = pd.read_csv(OUT / "s18c_plt_scores.csv")
def ec(puits, pred):
    x = plt_sc[(plt_sc.puits == puits) & (plt_sc.predicteur == pred) & (plt_sc.campagne == "premiere") & (plt_sc.fluide == "liquide")]
    return f"{100 * x['erreur_abs_moyenne'].iloc[0]:.0f}"
slide("Par zone : la géologie prédit-elle le débit ?", [
    "Diagraphies de production (PLT) : un débit mesuré par zone perforée.",
    f"Écart du kh calculé à la mesure : F-14 {ec('15/9-F-14', 'kh calculé')} points, F-12 {ec('15/9-F-12', 'kh calculé')}, F-11 B {ec('15/9-F-11 B', 'kh calculé')}.",
    f"Parts égales, pour comparer : {ec('15/9-F-14', 'parts égales')}, {ec('15/9-F-12', 'parts égales')} et {ec('15/9-F-11 B', 'parts égales')} points.",
    "Très bon sur F-14, moyen sur F-12, à peine mieux que rien sur F-11 B.",
    "Exploratoire : 3 puits, 18 zones ; choix du liquide fait après un premier essai en huile.",
], image="s18c_plt.png", image_w=14.0, note="1 minute. Dire que F-11 B, ajouté à méthode figée, a nuancé le résultat des deux premiers puits.")

slide("Limites", [
    "Rien n'est validé par un géologue : surfaces, cortèges et faciès sont des propositions.",
    "La perméabilité est calculée, pas mesurée ; les volumes dépendent du plan de développement.",
    "5 producteurs : H3 et la géologie de la production ne se testent pas statistiquement.",
    "La référence à un jour a été ajoutée après avoir vu les scores ; le rapport le dit.",
    "Dates de forage utilisées pour les conditions initiales à vérifier.",
], note="30 secondes.")

slide("Conclusions et suite", [
    "Chaîne complète et reproductible, de la diagraphie à la prévision de production, avec les limites écrites.",
    "H1 à mesurer ; H2 compatible mais non démontrée ; H3 non démontrée ; H4 : DL meilleur que ML, pas meilleur que la persistance.",
    "Suite : revue du géologue, comprendre F-11 B, davantage de PLT, plusieurs horizons de prévision.",
    "Application Streamlit et fichiers Docker écrits (image non construite) ; rapport final remis.",
], note="30 secondes. Terminer sur les résultats négatifs comme résultats valables.")

prs.save(ROOT / "docs/Presentation_10min.pptx")
print("diapositives :", len(prs.slides))
