"""S6 - XGBoost (Grid Search, validation par puits) sur FORCE 2020, applique a Volve, evalue sur les carottes.

Evaluation sur Volve (verite terrain jamais vue a l'entrainement) :
  (a) 15/9-19A : lithologie de carotte SFINX -> accord apres regroupement
  (b) 10 puits : facies genetiques de carotte -> separation sable / boue (H1, partie facies)
Sorties : outputs/s6_*.csv|png, data/processed/volve_facies.parquet
"""
import itertools
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from bloca import facies, plots, qc  # noqa: E402

OUT = ROOT / "outputs"
Z_MIN = 2700.0
STRIDE_TRAIN, STRIDE_GRID = 5, 20

# ---------------- 1. FORCE 2020 : preparation ----------------
f = pd.read_parquet(ROOT / "data/processed/force2020.parquet")
f = f[f["LITH_CODE"].isin(facies.FORCE_LITHOLOGY)].drop(columns=["RMED"], errors="ignore")
f = qc.clean(f.rename(columns={"DEPTH": "DEPTH_MD"}) if "DEPTH" in f else f)
ref = f.groupby("WELL")["GR"].count().idxmax()
wells = {w: g for w, g in f.groupby("WELL") if g["GR"].notna().sum() > 100}
f = pd.concat(qc.normalize_gr(wells, ref).values()).sort_values(["WELL", "DEPTH_MD"])
f["LITH"] = f["LITH_CODE"].map(facies.FORCE_LITHOLOGY)
f = facies.add_features(f.iloc[::STRIDE_TRAIN].reset_index(drop=True))
feats = facies.feature_columns(f)
print("variables :", feats)

classes = np.sort(f["LITH"].unique())
y = pd.Series(np.searchsorted(classes, f["LITH"]), index=f.index)
cnt = y.value_counts()
sw = (1.0 / np.sqrt(y.map(cnt))).values
sw = sw / sw.mean()


def xgb(**kw):
    p = dict(n_estimators=300, max_depth=6, learning_rate=0.1, subsample=0.8,
             colsample_bytree=0.8, tree_method="hist", n_jobs=-1, random_state=42)
    p.update(kw)
    return XGBClassifier(**p)


def fit_predict(Xtr, ytr, wtr, Xte, **kw):
    """XGBoost veut des classes 0..n-1 contigues : on reencode si une classe rare manque dans le pli."""
    present = np.sort(np.unique(ytr))
    m = xgb(**kw)
    m.fit(Xtr, np.searchsorted(present, ytr), sample_weight=wtr)
    return present[m.predict(Xte).astype(int)]


# ---------------- 2. Grid Search, validation par puits ----------------
g = f.iloc[:: STRIDE_GRID // STRIDE_TRAIN]
yg, swg = y.loc[g.index], sw[g.index.values]
rows = []
for depth, n in itertools.product([4, 6], [150, 300]):
    sc = []
    for tr, te in GroupKFold(n_splits=3).split(g, yg, g["WELL"]):
        p = fit_predict(g[feats].iloc[tr], yg.iloc[tr].values, swg[tr], g[feats].iloc[te],
                        max_depth=depth, n_estimators=n)
        sc.append((accuracy_score(yg.iloc[te], p), f1_score(yg.iloc[te], p, average="macro")))
    rows.append({"max_depth": depth, "n_estimators": n,
                 "accuracy": np.mean([s[0] for s in sc]), "f1_macro": np.mean([s[1] for s in sc])})
    print(rows[-1], flush=True)
gs = pd.DataFrame(rows).sort_values("f1_macro", ascending=False)
gs.to_csv(OUT / "s6_gridsearch.csv", index=False)
best = gs.iloc[0]
print("\nMeilleurs hyperparametres :", dict(best), flush=True)

# CV par puits (5 plis) avec le meilleur modele -> scores FORCE
oof = np.zeros(len(f), dtype=int)
sc = []
for k, (tr, te) in enumerate(GroupKFold(n_splits=5).split(f, y, f["WELL"])):
    oof[te] = fit_predict(f[feats].iloc[tr], y.iloc[tr].values, sw[tr], f[feats].iloc[te],
                          max_depth=int(best.max_depth), n_estimators=int(best.n_estimators))
    sc.append({"fold": k, "accuracy": accuracy_score(y.iloc[te], oof[te]),
               "f1_macro": f1_score(y.iloc[te], oof[te], average="macro")})
sc = pd.DataFrame(sc)
sc.to_csv(OUT / "s6_xgb_scores_par_pli.csv", index=False)
print(sc.round(3).to_string(index=False))
print(f"Moyenne : acc {sc.accuracy.mean():.3f} | F1 macro {sc.f1_macro.mean():.3f}", flush=True)
cm = pd.DataFrame(confusion_matrix(y, oof, labels=range(len(classes))), index=classes, columns=classes)
cm.to_csv(OUT / "s6_xgb_confusion_force.csv")
plots.confusion_heatmap(cm, str(OUT / "s6_xgb_confusion_force.png"))

# ---------------- 3. Modele final -> Volve ----------------
final = xgb(max_depth=int(best.max_depth), n_estimators=int(best.n_estimators))
final.fit(f[feats], y, sample_weight=sw)
v = pd.read_parquet(ROOT / "data/processed/volve_qc.parquet").drop(columns=["RMED"], errors="ignore")
v = v[v["DEPTH"] >= Z_MIN].sort_values(["WELL", "DEPTH"]).reset_index(drop=True)
v = facies.add_features(v)
ok = v[["GR_N", "RHOB", "NPHI", "LOG_RDEP"]].notna().all(axis=1) & ~v["WASHOUT"].fillna(False).astype(bool)
v["LITH_PRED"], v["LITH_PROBA"], v["P_SAND"] = None, np.nan, np.nan
proba = final.predict_proba(v.loc[ok, feats])
cl = list(classes)
v.loc[ok, "LITH_PRED"] = classes[proba.argmax(1)]
v.loc[ok, "LITH_PROBA"] = proba.max(1)
v.loc[ok, "P_SAND"] = proba[:, cl.index("Sandstone")] + 0.5 * proba[:, cl.index("Sandstone/Shale")]
v.to_parquet(ROOT / "data/processed/volve_facies.parquet")
print(f"\nVolve : {ok.sum():,} echantillons classes sur {v.loc[ok, 'WELL'].nunique()} puits")
comp = v[ok].groupby("WELL")["LITH_PRED"].value_counts(normalize=True).unstack().fillna(0).round(2)
print(comp.to_string(), flush=True)
comp.to_csv(OUT / "s6_volve_composition_par_puits.csv")


# ---------------- 4. Verite terrain de carotte ----------------
def read_fac(path):
    d = pd.read_excel(path)
    d.columns = [c.strip("* ").strip() for c in d.columns]
    return d.rename(columns={"Top Depth (meters)": "top", "Base Depth (meters)": "base",
                             "Litho Class": "cls", "Litho Crv Type": "type"})


def map_sfinx(c):
    c = str(c).upper()
    if c.startswith("SST"): return "Sandstone"
    if c.startswith("SLTST"): return "Sandstone/Shale"
    if c.startswith(("CLST", "SH")): return "Shale"
    if c.startswith("LS"): return "Limestone"
    if c.startswith("MRL"): return "Marl"
    if c.startswith("DOLOST"): return "Dolomite"
    if c.startswith("C-"): return "Coal"
    return None


def label_depths(df, tab, col):
    lab = pd.Series(None, index=df.index, dtype=object)
    for r in tab.itertuples():
        lab[(df["DEPTH"] >= r.top) & (df["DEPTH"] < r.base)] = getattr(r, col)
    return lab


# (a) 15/9-19A : lithologie SFINX
raw19 = read_fac(ROOT / "data/raw/volve/15_9-19A/15_9-19 A Facies.xlsx")
lit = raw19[raw19["type"] == "LITH"].copy()
lit["truth"] = lit["cls"].map(map_sfinx)
lit = lit.dropna(subset=["truth"])
w19 = v[(v["WELL"] == "15/9-19A") & ok].copy()
w19["truth"] = label_depths(w19, lit, "truth")
e = w19.dropna(subset=["truth"])
print(f"\n(a) 15/9-19A vs lithologie de carotte SFINX : {len(e)} echantillons")
if len(e):
    print("Verite carotte :", e["truth"].value_counts().to_dict())
    print(f"exactitude (classes FORCE) : {accuracy_score(e.truth, e.LITH_PRED):.3f}")

    def grp(s):
        return s.map(lambda x: "Sable" if x == "Sandstone" else "Carbonate" if x in ("Limestone", "Dolomite", "Marl") else "Boue")

    ga, gp = grp(e["truth"]), grp(e["LITH_PRED"])
    print(f"exactitude 3 groupes sable/boue/carbonate : {accuracy_score(ga, gp):.3f} | F1 macro {f1_score(ga, gp, average='macro'):.3f}")
    ct = pd.crosstab(e["truth"], e["LITH_PRED"])
    ct.to_csv(OUT / "s6_19A_carotte_vs_modele.csv")
    print(ct.to_string(), flush=True)

# (b) faciès genetiques : sable / boue
SAND = {"F-TIDAL BAR", "F-MOUTHBAR", "F-TIDAL CHANNEL", "F-LOWER SHOREFACE", "F-UPPER SHOREFACE", "F-TIDAL FLAT SANDY"}
MUD = {"F-OFFSHORE", "F-MARSH", "F-TIDAL FLAT MUDDY"}
parts = []
for d in sorted((ROOT / "data/raw/volve").glob("*/*Facies.xlsx")):
    t = read_fac(d)
    t = t[t["type"] == "GENETIC FACIES"].copy()
    t["lab"] = t["cls"].map(lambda c: "sand" if c in SAND else "mud" if c in MUD else None)
    t = t.dropna(subset=["lab"])
    w = v[(v["WELL"] == d.parent.name.replace("_", "/", 1)) & ok].copy()
    if w.empty:
        continue
    w["lab"] = label_depths(w, t, "lab")
    w["gen"] = label_depths(w, t, "cls")
    parts.append(w.dropna(subset=["lab"]))
G = pd.concat(parts) if parts else pd.DataFrame()
if len(G):
    G["pred_sand"] = G["LITH_PRED"].isin(["Sandstone", "Sandstone/Shale"])
    y_true = (G["lab"] == "sand").astype(int)
    print(f"\n(b) facies genetiques : {len(G):,} echantillons, {G['WELL'].nunique()} puits")
    print(f"exactitude sable/boue : {accuracy_score(y_true, G['pred_sand']):.3f} | AUC (P_sable) : {roc_auc_score(y_true, G['P_SAND']):.3f}")
    tab = G.groupby("gen")["P_SAND"].agg(["mean", "count"]).sort_values("mean", ascending=False).round(2)
    print(tab.to_string())
    tab.to_csv(OUT / "s6_facies_genetiques_psable.csv")
    rows = []
    for wname, d in G.groupby("WELL"):
        yt = (d["lab"] == "sand")
        rows.append({"WELL": wname, "n": len(d), "acc": accuracy_score(yt, d["pred_sand"]),
                     "auc": roc_auc_score(yt, d["P_SAND"]) if yt.nunique() > 1 else np.nan})
    pw = pd.DataFrame(rows)
    print(pw.round(2).to_string(index=False))
    pw.to_csv(OUT / "s6_par_puits_sable_boue.csv", index=False)
else:
    print("\n(b) aucun recouvrement facies genetiques / diagraphies")
print("FIN", flush=True)
