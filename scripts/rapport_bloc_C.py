"""Rapport du bloc C (production, ML et DL). Les chiffres viennent des fichiers outputs/ ; les phrases sont ecrites a la main."""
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


def FIG(name, caption, width=None):
    path = OUT / name
    if not path.exists():
        return
    d.add_picture(str(path), width=Cm(width) if width else None)
    d.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    c = d.add_paragraph(caption)
    c.alignment = WD_ALIGN_PARAGRAPH.CENTER
    c.runs[0].italic = True
    c.runs[0].font.size = Pt(9)


def f0(x): return f"{x:,.0f}".replace(",", " ")
def f2(x): return f"{x:.2f}".replace(".", ",")


# ---- chiffres
r14 = pd.read_csv(OUT / "s14_resume_par_puits.csv")
ar = pd.read_csv(OUT / "s15_arps_par_puits.csv")
s16 = pd.read_csv(OUT / "s16_scores.csv")
s17 = pd.read_csv(OUT / "s17_scores.csv")
ref = pd.read_csv(OUT / "s17b_references_court_terme.csv")
geo = pd.read_csv(OUT / "s18_geologie_production.csv")
shp = pd.read_csv(OUT / "s18_shap_importances.csv")
allm = pd.concat([s16, s17], ignore_index=True)
tous = allm[allm["puits"] == "TOUS"]


def rmse(scen, plan, modele, jeu):
    r = tous[(tous.scenario == scen) & (tous.plan == plan) & (tous.modele == modele) & (tous.jeu == jeu)]
    return r["RMSE"].iloc[0]


def r2(scen, plan, modele, jeu):
    r = tous[(tous.scenario == scen) & (tous.plan == plan) & (tous.modele == modele) & (tous.jeu == jeu)]
    return r["R2"].iloc[0]


A, Bj = "A_exploitation", "B_exploitation+geologie"
veille = ref[(ref.reference == "persistance_veille") & (ref.puits == "TOUS")]["RMSE"].iloc[0]
arps_moy = ar["RMSE_Arps"].mean()
pers_long = ar["RMSE_persistance"].mean()

t = d.add_heading("Bloc C — Production du champ de Volve : déclin, ML et DL", 0)
for r in t.runs:
    r.font.size = Pt(19)
P("Rapport du bloc C du projet intégré « de la stratigraphie séquentielle à la prédiction de production par ML et DL ». "
  "État au 28 décembre 2026. Les blocs A et B sont décrits dans la synthèse A+B.")

H1("1. En bref")
P("Le bloc C teste si les variables géologiques des blocs A et B améliorent la prédiction du débit d'huile (H3), et si un "
  "modèle de deep learning fait mieux qu'un modèle de ML et qu'un déclin classique (H4). Les deux réponses sont prudentes : "
  "aucun effet géologique n'est démontré, et aucun modèle ne bat le simple débit de la veille.")
T([["Question", "Réponse", "Niveau de preuve"],
   ["H3 : la géologie améliore-t-elle la prédiction ?",
    "Non démontrée. Gains irréguliers avec 5 producteurs ; dans la prévision, la géologie pèse 0 à 1 % du SHAP. "
    "Elle sert d'identifiant du puits.", "Faible (5 puits)"],
   ["H4 : le LSTM bat-il le ML et Arps ?",
    f"Il bat le Random Forest et l'ANN (RMSE {f0(rmse('prevision','temporel','LSTM',A))} contre {f0(rmse('prevision','temporel','RandomForest',A))} et "
    f"{f0(rmse('prevision','temporel','ANN',A))} Sm³/j), mais pas le débit de la veille ({f0(veille)}).", "Moyen"],
   ["Arps est-il une bonne référence ?",
    f"Non sur ce test : RMSE moyenne {f0(arps_moy)} Sm³/j, R² négatifs sur 4 puits sur 5. Sa prévision est à long terme, "
    "celle des modèles à un jour.", "Moyen"],
   ["Une géologie explique-t-elle la venue d'eau ?", "Pas testable : le millésime du puits est confondu avec toutes les propriétés.", "Aucun"]],
  [5, 8.8, 2.8])

H1("2. Données et préparation (S14)")
P("Source : les données journalières de production de Volve (15 634 lignes, 2007 à 2016). Cinq puits producteurs "
  "(F-1C, F-11, F-12, F-14, F-15D) et deux injecteurs (F-4, F-5). Le producteur F-11 correspond à F-11 B dans la table statique "
  "(confirmé par vous).")
rows = [["Puits", "Période", "Jours en marche", "Jours fermés", "Huile (M Sm³)", "Water cut final"]]
for _, r in r14.iterrows():
    rows.append([r["puits"].replace("15/9-", ""), f"{str(r['debut'])[:7]} à {str(r['fin'])[:7]}", r["jours_marche"], r["jours_fermes"],
                 f2(r["huile_cumulee_Msm3"]), f2(r["wc_final"])])
T(rows, [2.2, 4.2, 2.8, 2.4, 2.6, 2.6])
B(["Aucun doublon puits-date. 20 jours avec plus de 24 h de marche ramenés à 24 h ; 4 volumes d'eau négatifs mis à vide ; 3 jours fermés avec un volume positif signalés sans correction.",
   "Chaque jour a un état (marche, fermé, sans donnée). Les 175 jours manquants sont ajoutés vides. Les débits sont ramenés aux heures de marche.",
   "Variables dérivées : water cut, rapport gaz/huile, cumuls, durée de la marche en cours, jours depuis la dernière fermeture, retards (1, 7, 30 jours) et moyennes glissantes calculés sur le passé seulement, injection de champ (F-4 et F-5).",
   "Les cumuls utilisés comme variables sont ceux de la veille, pour ne pas inclure le volume à prédire."])
FIG("s14_series.png", "Figure 1. Débit d'huile, water cut et injection (moyennes sur 30 jours).", 14)

H1("3. Protocole commun")
B(["Cible : débit d'huile des jours en marche, en Sm³/j.",
   "Découpage temporel : entraînement avant le 1er juillet 2015, test après (1 600 jours environ, 5 puits). Un second plan laisse un puits de côté à tour de rôle (entraînement sur les 4 autres puits, test sur la période après juillet 2015 du puits retenu).",
   "Jeu A : variables d'exploitation seules. Jeu B : A plus 8 variables géologiques de la table statique (NTG, porosité, Vsh, perméabilité calculée, épaisseur utile, distance à la faille, deux électrofaciès).",
   "Scénario « diagnostic » : conditions d'exploitation du jour connues ; ce n'est pas une prévision. Scénario « prévision » : information jusqu'à la veille seulement.",
   "Trois graines moyennées pour chaque modèle ; pas de recherche d'hyperparamètres."])

H1("4. Référence d'ingénierie : déclin d'Arps (S15)")
P("Ajustement hyperbolique q = qi / (1 + b·Di·t)^(1/b), avec b entre 0 et 1, sur le débit lissé après le pic de l'entraînement. "
  "La prévision couvre toute la période de test, de 1 à 14 mois d'horizon.")
rows = [["Puits", "R² Arps", "RMSE Arps", "RMSE persistance 30 j", "Débit moyen test"]]
for _, r in ar[ar["statut"] == "ok"].iterrows():
    rows.append([r["puits"].replace("15/9-", ""), f2(r["R2_Arps"]), f0(r["RMSE_Arps"]), f0(r["RMSE_persistance"]), f0(r["debit_moyen_test"])])
T(rows, [2.6, 2.6, 3, 4.2, 3.4])
P("Arps ne fait mieux que la moyenne du test que sur F-11 B. Il suppose une exploitation constante ; les fermetures, l'injection et la montée "
  "du water cut le mettent en défaut. Pour F-14, il prévoit bien plus que le débit réel de fin de vie (R² de −23).")
FIG("s15_declin_arps.png", "Figure 2. Prévisions d'Arps et de la persistance sur la période de test.", 12)

H1("5. ML : XGBoost et Random Forest (S16)")
rows = [["Scénario", "Validation", "Modèle", "RMSE jeu A", "RMSE jeu B"]]
for scen in ("prevision", "diagnostic"):
    for plan, pn in (("temporel", "temporelle"), ("puits_laisse", "un puits laissé")):
        for m in ("RandomForest", "XGBoost"):
            rows.append([scen, pn, m, f0(rmse(scen, plan, m, A)), f0(rmse(scen, plan, m, Bj))])
T(rows, [2.6, 3.6, 3.4, 3, 3])
B(["Le jeu B réduit l'erreur globale dans 7 comparaisons sur 8, mais par puits la géologie aide dans 2 à 4 puits sur 5 selon le cas.",
   "Les variables géologiques ne prennent que 5 valeurs (une par puits) : elles peuvent identifier le puits et son niveau de débit sans effet géologique. Le plan « un puits laissé » atténue ce risque ; en prévision, les gains y sont les plus faibles.",
   "XGBoost est instable (R² jusqu'à −12) : les arbres ne savent pas extrapoler les variables qui dérivent avec le temps. Aucun réglage n'a été fait.",
   f"Face à Arps : le Random Forest en prévision atteint {f0(rmse('prevision','puits_laisse','RandomForest',A))} à {f0(rmse('prevision','temporel','RandomForest',A))} contre {f0(arps_moy)}. Il ne le bat pas, mais ses informations (la veille) ne sont pas celles d'Arps."])

H1("6. DL : ANN et LSTM (S17)")
P("L'ANN (deux couches de 64 et 32 neurones) utilise les mêmes variables que S16. Le LSTM lit les 30 jours précédant le jour à "
  "prédire (débit, water cut, pression de fond, duse, heures, injection, indicateur de marche) ; en jeu B, les variables géologiques "
  "sont ajoutées à l'état final du réseau. Arrêt précoce sur les jours d'entraînement à partir de 2015.")
rows = [["Prévision, validation temporelle", "RMSE jeu A", "RMSE jeu B", "R² jeu A"]]
rows.append(["Débit de la veille recopié", f0(veille), "—", "0,98"])
for m, nm in (("LSTM", "LSTM"), ("ANN", "ANN"), ("RandomForest", "Random Forest"), ("XGBoost", "XGBoost")):
    rows.append([nm, f0(rmse("prevision", "temporel", m, A)), f0(rmse("prevision", "temporel", m, Bj)), f2(r2("prevision", "temporel", m, A))])
rows.append(["Arps (prévision à long terme)", f0(arps_moy), "—", "—"])
T(rows, [6, 3.2, 3.2, 3])
B([f"Le LSTM est le meilleur modèle appris (RMSE {f0(rmse('prevision','temporel','LSTM',A))}), mais le simple débit de la veille donne {f0(veille)}. Un modèle qui voit les 30 derniers jours ne peut guère faire plus que la persistance à un jour sur une série aussi régulière.",
   f"La géologie dégrade le LSTM : {f0(rmse('prevision','temporel','LSTM',A))} → {f0(rmse('prevision','temporel','LSTM',Bj))} en temporel, et {f0(rmse('prevision','puits_laisse','LSTM',A))} → {f0(rmse('prevision','puits_laisse','LSTM',Bj))} avec un puits laissé de côté. Le réseau s'ajuste aux 5 valeurs de puits.",
   "La persistance de 30 jours de S15 (RMSE moyenne 301) est une prévision à long terme, ce n'est pas la référence juste pour un modèle qui voit la veille. J'ai ajouté la référence à un jour a posteriori ; c'est elle qui change la lecture des scores du LSTM.",
   "Verdict H4 : le DL fait mieux que le ML sur ce test, mais aucun des deux n'apporte plus que la persistance à un jour. Le résultat est un résultat valable, pas un échec."])

H1("7. Interprétation (S18)")
fam = shp[(shp.famille != "diagnostic") & (shp.modele == "XGBoost")].groupby(["scenario", "famille"])["mean_abs_shap"].sum().unstack()
fam = fam.div(fam.sum(axis=1), axis=0)
rows = [["Scénario (XGBoost, jeu B)", "Passé et historique", "Exploitation du jour", "Géologie"]]
for sc in ("prevision", "diagnostic"):
    rows.append([sc] + [f"{100 * fam.loc[sc, c]:.0f} %" for c in ("passe_et_historique", "exploitation_du_jour", "geologie")])
T(rows, [5, 4, 4, 3])
B(["En prévision, les variables dominantes sont la moyenne du débit sur 7 jours, le débit de la veille et la durée de marche en cours. La géologie n'intervient presque pas.",
   "En diagnostic, la géologie pèse 17 % (XGBoost) à 27 % (Random Forest), mais la part de la variance de son SHAP expliquée par l'identité du puits est de 0,98 à 0,99 : le modèle reconnaît le puits."])
FIG("s18_shap_prevision.png", "Figure 3. SHAP du XGBoost (jeu B, scénario prévision).", 12)
H2("Lien géologie-production")
rows = [["Puits", "Jours avant water cut 50 %", "Pic de débit (Sm³/j)", "Huile (M Sm³)", "Perméabilité (mD)", "Distance faille (m)"]]
for _, r in geo.iterrows():
    rows.append([r["puits"].replace("15/9-", ""), f0(r["jours_avant_wc_50pct"]), f0(r["pic_debit_30j_Sm3j"]), f2(r["huile_cumulee_Msm3"]),
                 f0(r["perm_geom_mD"]), f0(r["dist_faille_m"])])
T(rows, [2.2, 3.6, 3.2, 2.6, 2.8, 2.4])
B(["La perméabilité calculée est corrélée à −0,8 avec le cumul : c'est trompeur. Les deux puits forés en 2008 (F-12, F-14), seuls en conditions initiales, ont le plus produit et une perméabilité plus faible. Le millésime du puits est confondu avec toutes les propriétés.",
   "F-1C a la venue d'eau la plus rapide (183 jours) et se trouve à 1 m d'une faille ; F-14 aussi à 1 m, mais a tenu 790 jours. Avec 5 puits et des distances à 20–30 m près, je n'en tire rien."])

H1("8. Limites")
B(["Cinq producteurs : aucune conclusion statistique sur la géologie. Il n'y a que 5 valeurs de chaque variable statique.",
   "Les variables géologiques viennent des blocs A et B, qui ne sont pas validés par un géologue ; la perméabilité est calculée, pas mesurée.",
   "Test de 14 mois en fin de vie des puits, avec des débits faibles et irréguliers ; les scores sont sensibles à cette période.",
   "Pas de recherche d'hyperparamètres ; trois graines ; les écarts entre modèles proches ne sont pas interprétables.",
   "Arps est comparé sur un autre horizon (jusqu'à 14 mois) que les modèles du scénario prévision (un jour) : les deux ne se mesurent pas à la même difficulté.",
   "La table statique donne des épaisseurs le long du trou, et F-15D est un drain horizontal à intervalle corrigé à la main."])

H1("9. Suite possible")
B(["Utiliser une géologie qui varie à l'intérieur du puits (cortège ou zone perforée) : les perforations par zone sont disponibles et n'ont pas été exploitées.",
   "Prévoir à plusieurs horizons (7, 30, 90 jours) pour que la comparaison avec Arps ait un sens.",
   "Ajouter les injecteurs F-4 et F-5 comme unités d'étude, ou des puits d'un autre champ, pour dépasser 5 puits.",
   "Faire valider les cortèges et les surfaces par le géologue avant de réutiliser les variables par cortège."])

H1("Sources")
B(["Equinor et les partenaires de la licence Volve : données de production journalières (Equinor Open Data Licence).",
   "Blocs A et B de ce projet (table statique par puits).",
   "Arps, J. J. (1945), Analysis of decline curves, Transactions of the AIME, 160, 228-247.",
   "Lundberg, S. M. et Lee, S.-I. (2017), A unified approach to interpreting model predictions, NeurIPS."])

(ROOT / "docs").mkdir(exist_ok=True)
d.save(ROOT / "docs/Rapport_bloc_C.docx")
print("ok")
