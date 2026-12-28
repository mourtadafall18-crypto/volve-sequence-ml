"""Application Streamlit du projet Volve (blocs A, B, C) : lecture des resultats, pas de recalcul.

Lancement : streamlit run app/app.py     (depuis la racine du projet)
Elle lit data/processed/ et outputs/ ; ces dossiers ne sont pas fournis avec le code (licence des donnees Volve).
Tous les resultats d'interpretation sont des PROPOSITIONS non validees par un geologue.
"""
from pathlib import Path
import sqlite3

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

RACINE = Path(__file__).resolve().parents[1]
OUT = RACINE / "outputs"
DB = RACINE / "data/processed/bloc_a.db"
PROD = RACINE / "data/processed/production_propre.csv"

st.set_page_config(page_title="Volve : blocs A, B, C", layout="wide")


def tag(puits):
    return puits.replace("/", "_").replace(" ", "")


@st.cache_data
def csv(nom, **kw):
    f = OUT / nom
    return pd.read_csv(f, **kw) if f.exists() else None


@st.cache_data
def courbes(puits, a, b):
    con = sqlite3.connect(DB)
    d = pd.read_sql("select depth, mnemonic, value from curves where well=? and depth between ? and ?", con, params=(puits, a, b))
    f = pd.read_sql("select depth, facies6, p_sand from facies where well=? and depth between ? and ?", con, params=(puits, a, b))
    con.close()
    return d.pivot_table(index="depth", columns="mnemonic", values="value", aggfunc="mean").reset_index(), f


def manque(nom):
    st.warning(f"Fichier introuvable : {nom}. Lancez d'abord les scripts du projet (voir README).")


pages = ["Accueil", "Puits : logs, faciès, surfaces", "Pétrophysique et cortèges", "Table statique", "Production et prévisions", "Interprétation (SHAP)"]
page = st.sidebar.radio("Page", pages)
st.sidebar.caption("Données : Equinor, licence Volve (Equinor Open Data Licence). Résultats : propositions non validées.")

if page == "Accueil":
    st.title("Volve : de la stratigraphie séquentielle à la prédiction de production")
    st.write("Cette application affiche les résultats des trois blocs du projet. Elle ne recalcule rien.")
    st.info("Les surfaces, les cortèges et les faciès sont des propositions : la revue par un géologue n'est pas faite. "
            "H1 n'est pas mesurée ; H3 n'est pas démontrée (5 producteurs) ; H4 : le LSTM bat le ML mais pas le débit de la veille.")
    c1, c2, c3 = st.columns(3)
    c1.metric("Puits avec diagraphies", 20)
    c2.metric("Surfaces proposées", 203)
    c3.metric("Producteurs", 5)
    s = csv("integree/resume_par_puits.csv")
    if s is not None:
        st.subheader("Interprétation intégrée par puits")
        st.dataframe(s, width="stretch")

elif page == "Puits : logs, faciès, surfaces":
    iv = csv("s8_intervalles_reservoir.csv")
    if iv is None or not DB.exists():
        manque("s8_intervalles_reservoir.csv ou bloc_a.db"); st.stop()
    puits = st.selectbox("Puits", iv["well"].tolist(), index=1)
    r = iv.set_index("well").loc[puits]
    a, b = st.slider("Intervalle (m MD)", float(r["top_m"]) - 30, float(r["base_m"]) + 30, (float(r["top_m"]) - 10, float(min(r["base_m"] + 10, r["top_m"] + 250))))
    lg, fac = courbes(puits, a, b)
    if lg.empty:
        st.warning("Pas de données dans cet intervalle."); st.stop()
    surf = csv(f"integree/surfaces_{tag(puits)}.csv")
    cols = [c for c in ("GR", "RHOB", "NPHI", "RDEP") if c in lg.columns]
    fig = make_subplots(rows=1, cols=len(cols) + 1, shared_yaxes=True, horizontal_spacing=0.02)
    for i, c in enumerate(cols, 1):
        fig.add_trace(go.Scatter(x=lg[c], y=lg["depth"], mode="lines", name=c, line=dict(width=1)), row=1, col=i)
        fig.update_xaxes(title_text=c, row=1, col=i, type="log" if c == "RDEP" else None)
    if len(fac):
        fig.add_trace(go.Scatter(x=fac["p_sand"], y=fac["depth"], mode="lines", name="P(sable) ML", line=dict(width=1)), row=1, col=len(cols) + 1)
        fig.update_xaxes(title_text="P(sable) ML", row=1, col=len(cols) + 1)
    if surf is not None:
        couleur = {"MFS": "blue", "TS": "green", "SB": "red"}
        for _, s in surf.iterrows():
            if a <= s["depth"] <= b:
                fig.add_hline(y=s["depth"], line=dict(color=couleur.get(s["kind"], "gray"), width=1 if s["confiance"] != "forte" else 2, dash="solid" if s["confiance"] != "faible" else "dot"))
    fig.update_yaxes(autorange="reversed", title_text="Profondeur (m MD)", row=1, col=1)
    fig.update_layout(height=700, showlegend=False, margin=dict(l=10, r=10, t=30, b=10))
    st.plotly_chart(fig, width="stretch")
    st.caption("Lignes : MFS bleu, TS vert, SB rouge ; trait plein épais = confiance forte, plein = moyenne, pointillé = faible.")
    if surf is not None:
        st.dataframe(surf, width="stretch")
    if puits == "15/9-F-5":
        st.warning("F-5 est le puits de contrôle de l'interprétation manuelle : aucune proposition n'est faite pour lui.")

elif page == "Pétrophysique et cortèges":
    pet = csv("s10_petrophysique_par_puits.csv")
    if pet is None:
        manque("s10_petrophysique_par_puits.csv"); st.stop()
    st.subheader("Pétrophysique par puits (S10)")
    st.dataframe(pet, width="stretch")
    cmp_ = csv("s10_comparaison_equinor.csv")
    if cmp_ is not None:
        st.subheader("Comparaison avec les rapports d'Equinor")
        st.dataframe(cmp_, width="stretch")
    st.subheader("Qualité par cortège (S11a)")
    q = csv("s11a_stats_par_cortege.csv")
    if q is not None:
        var = st.selectbox("Variable", ["PHIF", "VSH", "SW", "NTG", "utile"])
        fig = go.Figure()
        for t, g in q.groupby("tract"):
            fig.add_trace(go.Bar(x=g["puits"], y=g[var], name=t))
        fig.update_layout(barmode="group", height=400)
        st.plotly_chart(fig, width="stretch")
        st.caption("Les cortèges viennent d'une analyse du gamma ray (S8) ; Vsh en est circulaire. Les LST sont conservés sur décision, non confirmés par la littérature.")
    t = csv("s11a_tests_H2.csv")
    if t is not None:
        st.dataframe(t, width="stretch")
    v = csv("s12c_volumes_P90_P50_P10.csv")
    if v is not None:
        st.subheader("Volumes en place (Mm³ Sm³)")
        st.dataframe(v, width="stretch")

elif page == "Table statique":
    t = csv("s13_table_statique.csv")
    d = csv("s13_dictionnaire.csv")
    if t is None:
        manque("s13_table_statique.csv"); st.stop()
    st.dataframe(t, width="stretch")
    st.download_button("Télécharger (CSV)", t.to_csv(index=False).encode("utf-8-sig"), "table_statique.csv")
    if d is not None:
        with st.expander("Dictionnaire des variables"):
            st.dataframe(d, width="stretch")
    st.caption("Cases vides = absences réelles. 'conditions_initiales' repose sur des dates de forage supposées, à vérifier.")

elif page == "Production et prévisions":
    if not PROD.exists():
        manque("production_propre.csv"); st.stop()
    p = pd.read_csv(PROD, parse_dates=["date"])
    puits = st.selectbox("Producteur", sorted(p["puits"].unique()), index=2)
    g = p[p["puits"] == puits]
    fig = make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.04)
    fig.add_trace(go.Scatter(x=g["date"], y=g["q_huile"], mode="markers", marker=dict(size=2, color="gray"), name="huile"), row=1, col=1)
    fig.add_trace(go.Scatter(x=g["date"], y=g["q_huile"].rolling(30, min_periods=5).mean(), name="moyenne 30 j"), row=1, col=1)
    fig.add_trace(go.Scatter(x=g["date"], y=g["water_cut"].rolling(30, min_periods=10).mean(), name="water cut"), row=2, col=1)
    fig.add_trace(go.Scatter(x=g["date"], y=g["inj_champ_sm3"].rolling(30, min_periods=5).mean(), name="injection"), row=3, col=1)
    fig.add_vline(x=pd.Timestamp("2015-07-01"), line_dash="dash")
    fig.update_layout(height=650)
    st.plotly_chart(fig, width="stretch")
    st.caption("Trait pointillé : début du test (1er juillet 2015).")
    ar = csv("s15_arps_par_puits.csv")
    if ar is not None:
        st.subheader("Déclin d'Arps (S15)")
        st.dataframe(ar, width="stretch")
    s16, s17, ref = csv("s16_scores.csv"), csv("s17_scores.csv"), csv("s17b_references_court_terme.csv")
    if s16 is not None and s17 is not None:
        sc = pd.concat([s16, s17])
        sc = sc[(sc["scenario"] == "prevision")]
        st.subheader("Scores des modèles en prévision (RMSE, Sm³/j)")
        piv = sc.pivot_table(index=["plan", "modele", "puits"], columns="jeu", values="RMSE").round(0)
        pl = st.selectbox("Validation", ["temporel", "puits_laisse"])
        st.dataframe(piv.xs(pl, level="plan"), width="stretch")
        if ref is not None:
            st.write("Référence à un jour (débit de la veille recopié) :")
            st.dataframe(ref[ref["reference"] == "persistance_veille"], width="stretch")
        st.warning("Aucun modèle ne bat le débit de la veille. La géologie (jeu B) n'améliore pas le LSTM. Arps prévoit à long terme : comparaison non équivalente.")

else:
    imp = csv("s18_shap_importances.csv")
    if imp is None:
        manque("s18_shap_importances.csv"); st.stop()
    sc = st.selectbox("Scénario", ["prevision", "diagnostic"])
    mod = st.selectbox("Modèle", ["XGBoost", "RandomForest"])
    x = imp[(imp.scenario == sc) & (imp.modele == mod) & (imp.famille != "diagnostic")].sort_values("mean_abs_shap", ascending=False).head(15)
    fig = go.Figure(go.Bar(x=x["mean_abs_shap"][::-1], y=x["variable"][::-1], orientation="h",
                           marker_color=x["famille"][::-1].map({"geologie": "tomato", "passe_et_historique": "steelblue", "exploitation_du_jour": "seagreen"})))
    fig.update_layout(height=500, xaxis_title="SHAP absolu moyen")
    st.plotly_chart(fig, width="stretch")
    fam = imp[(imp.scenario == sc) & (imp.modele == mod) & (imp.famille != "diagnostic")].groupby("famille")["mean_abs_shap"].sum()
    st.write((100 * fam / fam.sum()).round(1).rename("part (%)"))
    g = csv("s18_geologie_production.csv")
    if g is not None:
        st.subheader("Géologie et production, 5 puits")
        st.dataframe(g, width="stretch")
        st.caption("Le millésime du puits est confondu avec toutes les propriétés : aucun lien géologique ne peut être établi avec 5 puits.")
