"""Cree et execute les notebooks S3 (controle qualite) et S4 (exploration) dans notebooks/."""
from pathlib import Path

import nbformat
from nbclient import NotebookClient
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

ROOT = Path(__file__).resolve().parents[1]
NB = ROOT / "notebooks"
NB.mkdir(exist_ok=True)

SETUP = """import sys, sqlite3
from pathlib import Path
import numpy as np, pandas as pd, matplotlib.pyplot as plt
ROOT = Path.cwd().parent
sys.path.insert(0, str(ROOT / "src"))
from bloca import database, qc
con = database.connect(ROOT / "data/processed/bloc_a.db")
wells = database.list_wells(con)
raw = {w: database.read_well(con, w) for w in wells}
NEED = {"GR", "RHOB", "NPHI", "RDEP"}
raw = {w: d for w, d in raw.items() if NEED.issubset(d.columns)}
len(raw), sorted(raw)"""

md, code = new_markdown_cell, new_code_cell

s3 = [
    md("# S3 — Contrôle qualité des diagraphies de Volve\n\nObjectif : savoir ce qui manque, écarter les valeurs impossibles, "
       "repérer les washouts et rendre le gamma ray comparable d'un puits à l'autre."),
    code(SETUP),
    md("## 1. Valeurs manquantes\n\nPourcentage de profondeurs sans valeur, sur toute la hauteur de chaque puits."),
    code("""CURVES = ["GR", "RHOB", "NPHI", "RDEP", "DTC", "CALI", "PEF"]
miss = pd.DataFrame({w: d.reindex(columns=CURVES).isna().mean() * 100 for w, d in raw.items()}).T.round(0)
miss"""),
    md("**Lecture.** Les forts pourcentages ne signalent pas forcément un défaut : densité et neutron ne sont souvent "
       "enregistrés que dans la partie basse du puits, alors que le gamma ray couvre presque toute la hauteur. "
       "Le sonique (DTC) est absent ou partiel dans plusieurs puits."),
    md("## 2. Bornes physiques et washouts\n\n`qc.run_qc` remplace les valeurs hors bornes par des manques, comble les petits trous et signale les washouts "
       "(caliper nettement supérieur au trépan)."),
    code("""clean = {w: qc.run_qc(d) for w, d in raw.items()}
rows = []
for w, d in clean.items():
    avant = raw[w].reindex(columns=CURVES).notna().sum().sum()
    apres = d.reindex(columns=CURVES).notna().sum().sum()
    rows.append({"puits": w, "valeurs_avant": int(avant), "valeurs_apres": int(apres),
                 "washout_pct": round(100 * float(d["WASHOUT"].mean()), 2) if "CALI" in d else np.nan})
pd.DataFrame(rows)"""),
    md("**Lecture.** La colonne washout est vide quand le puits n'a pas de caliper. Un solde de valeurs positif vient de l'interpolation des petits trous."),
    md("## 3. Normalisation du gamma ray\n\nRecalage par percentiles (5 et 95) vers le puits le plus complet, sur la partie profonde (≥ 2 700 m MD)."),
    code("""deep = {w: d[d.index >= 2700] for w, d in clean.items() if (d.index >= 2700).any()}
ref = max(deep, key=lambda w: deep[w]["GR"].notna().sum())
norm = qc.normalize_gr(deep, ref)
fig, ax = plt.subplots(1, 2, figsize=(12, 4), sharex=True)
for w in deep:
    ax[0].hist(deep[w]["GR"].dropna(), bins=np.arange(0, 205, 5), histtype="step", density=True)
    ax[1].hist(norm[w]["GR_N"].dropna(), bins=np.arange(0, 205, 5), histtype="step", density=True)
ax[0].set_title("GR brut"); ax[1].set_title(f"GR normalisé (référence {ref})"); plt.show()"""),
    md("**Limite.** La normalisation suppose que les puits traversent des lithologies comparables. Les intervalles n'ont pas "
       "la même longueur, et plusieurs puits sont des déviations d'un même forage : à garder en tête."),
]

s4 = [
    md("# S4 — Exploration des diagraphies\n\nHistogrammes, crossplots et corrélations, sur la partie profonde, avant toute modélisation."),
    code(SETUP),
    code("""q = pd.read_parquet(ROOT / "data/processed/volve_qc.parquet")
tops = pd.read_sql("SELECT well, md FROM picks WHERE surface='Hugin Fm. VOLVE Top' AND md IS NOT NULL", con).groupby("well").md.min()
iv = pd.read_sql("SELECT * FROM intervalles_reservoir", con).set_index("well")
inside = pd.Series(False, index=q.index)
for w, r in iv.iterrows():
    inside |= (q.WELL == w) & q.DEPTH.between(r.top_m, r.base_m)
q["unite"] = np.where(inside, "intervalle Hugin", "hors intervalle")
q.groupby("unite")[["GR_N", "RHOB", "NPHI", "RDEP"]].median().round(2)"""),
    md("## Histogrammes par intervalle"),
    code("""fig, ax = plt.subplots(1, 3, figsize=(14, 4))
for a, c, b in zip(ax, ["GR_N", "RHOB", "NPHI"], [np.arange(0, 205, 5), np.arange(1.9, 2.9, 0.025), np.arange(-0.05, 0.55, 0.0125)]):
    for u, g in q.groupby("unite"):
        a.hist(g[c].dropna(), bins=b, density=True, alpha=0.5, label=u)
    a.set_title(c)
ax[0].legend(); plt.show()"""),
    md("## Crossplots"),
    code("""s = q.dropna(subset=["GR_N", "RHOB", "NPHI"]).iloc[::10]
fig, ax = plt.subplots(1, 2, figsize=(13, 5))
sc = ax[0].scatter(s.NPHI, s.RHOB, c=s.GR_N, s=2, vmin=0, vmax=120)
ax[0].set_xlim(-0.05, 0.55); ax[0].set_ylim(3.0, 1.9); ax[0].set_xlabel("NPHI"); ax[0].set_ylabel("RHOB")
fig.colorbar(sc, ax=ax[0], label="GR normalisé")
for u, g in s.groupby("unite"):
    ax[1].scatter(g.GR_N, np.log10(g.RDEP.clip(lower=0.05)), s=2, label=u)
ax[1].set_xlim(0, 200); ax[1].set_xlabel("GR normalisé"); ax[1].set_ylabel("log10 RDEP"); ax[1].legend(markerscale=4); plt.show()"""),
    md("**Lecture.** La couleur du premier graphe montre comment l'argilosité déplace le nuage densité-neutron. "
       "La résistivité dépend aussi du fluide : elle ne doit pas servir seule à nommer une lithologie."),
    md("## Corrélations de rang (Spearman)"),
    code("""q[["GR_N", "RHOB", "NPHI", "RDEP", "DTC", "PEF"]].corr(method="spearman").round(2)"""),
    md("**Lecture.** NPHI et DTC sont fortement liés : ils apportent en partie la même information aux modèles, "
       "ce qu'il faut rappeler en lisant l'importance des variables."),
]

for name, cells in (("S3_controle_qualite.ipynb", s3), ("S4_exploration.ipynb", s4)):
    nb = new_notebook(cells=cells)
    NotebookClient(nb, timeout=600, kernel_name="python3", resources={"metadata": {"path": str(NB)}}).execute()
    nbformat.write(nb, NB / name)
    print("execute :", name)
