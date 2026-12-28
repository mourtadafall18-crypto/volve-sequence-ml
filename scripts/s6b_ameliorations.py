"""S6b - Experiences pour ameliorer le transfert FORCE 2020 -> Volve (avant S7).

Chaque experience entraine sur FORCE 2020, predit Volve, et se mesure sur la carotte Volve :
  AUC_sable : AUC de P(sable) contre les faciès genetiques sable/boue (10 puits, ~7 600 echantillons)
  AUC_moy   : moyenne des AUC par puits (puits a 2 classes)
  acc19A_3g : exactitude 3 groupes sable/boue/carbonate contre la lithologie SFINX de 15/9-19A
Attention : peu de verite terrain -> les ecarts < ~0.02 d'AUC ne sont pas significatifs.
Sorties : outputs/s6b_experiences.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from bloca import facies, qc  # noqa: E402

OUT = ROOT / "outputs"
STRIDE = 8
N_EST, DEPTH = 150, 6


# ------------------------------------------------------------------ donnees
def add_ctx(df, windows=(), res_fix=True):
    """Variables de contexte calculees a pleine resolution, PAR PUITS (fenetres en echantillons)."""
    d = df.copy()
    for r in ("RDEP",):
        d[f"LOG_{r}"] = np.log10(d[r].clip(lower=0.01))
    gb = d.groupby("WELL", sort=False)
    d["GR_GRAD"] = gb["GR_N"].diff()
    d["GR_MEAN5"] = gb["GR_N"].transform(lambda s: s.rolling(5, center=True, min_periods=1).mean())
    d["DN_SEP"] = (2.65 - d["RHOB"]) / 1.65 - d["NPHI"]
    for w in windows:
        d[f"GR_M{w}"] = gb["GR_N"].transform(lambda s: s.rolling(w, center=True, min_periods=1).mean())
        d[f"GR_S{w}"] = gb["GR_N"].transform(lambda s: s.rolling(w, center=True, min_periods=2).std())
        d[f"RHOB_M{w}"] = gb["RHOB"].transform(lambda s: s.rolling(w, center=True, min_periods=1).mean())
        d[f"NPHI_M{w}"] = gb["NPHI"].transform(lambda s: s.rolling(w, center=True, min_periods=1).mean())
    return d


def load_force():
    f = pd.read_parquet(ROOT / "data/processed/force2020.parquet")
    f = f.rename(columns={"DEPTH": "DEPTH_MD"}) if "DEPTH" in f else f
    f = f[f["LITH_CODE"].isin(facies.FORCE_LITHOLOGY)].drop(columns=["RMED"], errors="ignore")
    f = qc.clean(f)
    ref = f.groupby("WELL")["GR"].count().idxmax()
    wells = {w: g for w, g in f.groupby("WELL") if g["GR"].notna().sum() > 100}
    f = pd.concat(qc.normalize_gr(wells, ref).values()).sort_values(["WELL", "DEPTH_MD"]).reset_index(drop=True)
    f["LITH"] = f["LITH_CODE"].map(facies.FORCE_LITHOLOGY)
    return f


def load_volve():
    v = pd.read_parquet(ROOT / "data/processed/volve_qc.parquet").drop(columns=["RMED"], errors="ignore")
    v = v[v["DEPTH"] >= 2700.0].sort_values(["WELL", "DEPTH"]).reset_index(drop=True)
    return v


def read_fac(path):
    d = pd.read_excel(path)
    d.columns = [c.strip("* ").strip() for c in d.columns]
    return d.rename(columns={"Top Depth (meters)": "top", "Base Depth (meters)": "base",
                             "Litho Class": "cls", "Litho Crv Type": "type"})


def map_sfinx(c):
    c = str(c).upper()
    if c.startswith("SST"): return "Sable"
    if c.startswith(("SLTST", "CLST", "SH")): return "Boue"
    if c.startswith(("LS", "MRL", "DOLOST")): return "Carbonate"
    return None


def label_depths(df, tab, col):
    lab = pd.Series(None, index=df.index, dtype=object)
    for r in tab.itertuples():
        lab[(df["DEPTH"] >= r.top) & (df["DEPTH"] < r.base)] = getattr(r, col)
    return lab


SAND = {"F-TIDAL BAR", "F-MOUTHBAR", "F-TIDAL CHANNEL", "F-LOWER SHOREFACE", "F-UPPER SHOREFACE", "F-TIDAL FLAT SANDY"}
MUD = {"F-OFFSHORE", "F-MARSH", "F-TIDAL FLAT MUDDY"}


def volve_truth(v):
    """Ajoute colonnes truth19 (sable/boue/carbonate) et lab (sand/mud) aux echantillons de carotte."""
    v = v.copy()
    v["truth19"], v["lab"] = None, None
    raw19 = read_fac(ROOT / "data/raw/volve/15_9-19A/15_9-19 A Facies.xlsx")
    lit = raw19[raw19["type"] == "LITH"].copy()
    lit["truth"] = lit["cls"].map(map_sfinx)
    m = v["WELL"] == "15/9-19A"
    v.loc[m, "truth19"] = label_depths(v[m], lit.dropna(subset=["truth"]), "truth")
    for d in sorted((ROOT / "data/raw/volve").glob("*/*Facies.xlsx")):
        t = read_fac(d)
        t = t[t["type"] == "GENETIC FACIES"].copy()
        t["lab"] = t["cls"].map(lambda c: "sand" if c in SAND else "mud" if c in MUD else None)
        t = t.dropna(subset=["lab"])
        m = v["WELL"] == d.parent.name.replace("_", "/", 1)
        if m.any():
            v.loc[m, "lab"] = label_depths(v[m], t, "lab")
    return v


# ------------------------------------------------------------------ classes
GROUP6 = {"Sandstone": "SAND", "Sandstone/Shale": "SILT", "Shale": "SHALE", "Marl": "MARL",
          "Limestone": "CARB", "Chalk": "CARB", "Dolomite": "CARB"}
TO3 = {"Sandstone": "Sable", "SAND": "Sable", "Limestone": "Carbonate", "Dolomite": "Carbonate", "Marl": "Carbonate",
       "CARB": "Carbonate", "MARL": "Carbonate"}


def xgb(**kw):
    p = dict(n_estimators=N_EST, max_depth=DEPTH, learning_rate=0.1, subsample=0.8, colsample_bytree=0.8,
             tree_method="hist", n_jobs=-1, random_state=42)
    p.update(kw)
    return XGBClassifier(**p)


def smooth_proba(proba, wells, w):
    if w <= 1:
        return proba
    df = pd.DataFrame(proba)
    df["W"] = wells
    out = df.groupby("W", sort=False).transform(lambda s: s.rolling(w, center=True, min_periods=1).mean())
    return out.values


def metrics(name, V, ok, proba, classes, extra=None):
    cl = list(classes)
    psand = proba[:, cl.index("Sandstone" if "Sandstone" in cl else "SAND")].copy()
    for s in ("Sandstone/Shale", "SILT"):
        if s in cl:
            psand += 0.5 * proba[:, cl.index(s)]
    pred = np.array(cl)[proba.argmax(1)]
    d = V[ok].copy()
    d["P_SAND"], d["pred"] = psand, pred
    g = d.dropna(subset=["lab"])
    y = (g["lab"] == "sand").astype(int)
    per = []
    for w, x in g.groupby("WELL"):
        yy = (x["lab"] == "sand")
        if yy.nunique() > 1:
            per.append(roc_auc_score(yy, x["P_SAND"]))
    t = d.dropna(subset=["truth19"])
    p3 = t["pred"].map(lambda c: TO3.get(c, "Boue"))
    r = {"experience": name, "AUC_sable": roc_auc_score(y, g["P_SAND"]), "AUC_moy": float(np.mean(per)),
         "bal_acc_sable_boue": balanced_accuracy_score(y, g["P_SAND"] > 0.5),
         "acc19A_3g": accuracy_score(t["truth19"], p3)}
    r.update(extra or {})
    print({k: (round(x, 3) if isinstance(x, float) else x) for k, x in r.items()}, flush=True)
    return r, d


def experiment(name, F, V, ok, feats, merge=False, smooth=0, groups=None, stride=STRIDE):
    tr = F if groups is None else F[F["GROUP"].isin(groups)]
    tr = tr.iloc[::stride]
    lab = tr["LITH"].map(GROUP6).fillna("OTHER") if merge else tr["LITH"]
    classes = np.sort(lab.unique())
    y = np.searchsorted(classes, lab)
    cnt = pd.Series(y).value_counts()
    sw = (1.0 / np.sqrt(pd.Series(y).map(cnt))).values
    sw = sw / sw.mean()
    m = xgb()
    m.fit(tr[feats], y, sample_weight=sw)
    proba = m.predict_proba(V.loc[ok, feats])
    proba = smooth_proba(proba, V.loc[ok, "WELL"].values, smooth)
    r, d = metrics(name, V, ok, proba, classes, {"n_train": len(tr), "n_feats": len(feats)})
    return r, d, m, classes


# ------------------------------------------------------------------ main
print("chargement...", flush=True)
F0 = load_force()
V0 = volve_truth(load_volve())
ok = V0[["GR_N", "RHOB", "NPHI", "RDEP"]].notna().all(axis=1) & ~V0["WASHOUT"].fillna(False).astype(bool)

BASE = ["GR_N", "RHOB", "NPHI", "DTC", "PEF", "LOG_RDEP", "GR_GRAD", "GR_MEAN5"]
CORE = ["GR_N", "RHOB", "NPHI", "LOG_RDEP", "GR_GRAD", "GR_MEAN5", "DN_SEP"]
W = (11, 41, 121)
CTX = CORE + [f"{a}{w}" for w in W for a in ("GR_M", "GR_S", "RHOB_M", "NPHI_M")]

res = []

# E0 : reproduit S6 (variables de contexte calculees APRES sous-echantillonnage -> echelle incoherente)
Fs = F0.iloc[::5].reset_index(drop=True)
Fs = facies.add_features(Fs)
Fs["DN_SEP"] = (2.65 - Fs["RHOB"]) / 1.65 - Fs["NPHI"]
Vv = facies.add_features(V0)
r, _, _, _ = experiment("E0 S6 (contexte apres sous-echantillonnage)", Fs, Vv, ok, facies.feature_columns(Fs), stride=2)
res.append(r)

# E1 : memes variables, calculees a pleine resolution (meme echelle FORCE / Volve)
F1 = add_ctx(F0, windows=W)
V1 = add_ctx(V0, windows=W)
V1 = V1.assign(truth19=V0["truth19"], lab=V0["lab"])
r, _, _, _ = experiment("E1 contexte a pleine resolution", F1, V1, ok, BASE)
res.append(r)

# E2 : sans DTC ni PEF (absents de nombreux puits Volve)
r, _, _, _ = experiment("E2 E1 sans DTC/PEF", F1, V1, ok, CORE[:-1])
res.append(r)

# E3 : contextes multi-echelles + separation densite-neutron
r, d3, m3, cl3 = experiment("E3 contexte multi-echelles (11/41/121)", F1, V1, ok, CTX)
res.append(r)

# E4 : classes regroupees (6 groupes geologiques)
r, d4, m4, cl4 = experiment("E4 E3 + 6 classes regroupees", F1, V1, ok, CTX, merge=True)
res.append(r)

# E5 : entrainement restreint aux groupes stratigraphiques proches du Hugin
print("\ngroupes FORCE :", F1["GROUP"].value_counts().head(10).to_dict(), flush=True)
near = [g for g in F1["GROUP"].dropna().unique() if any(k in g for k in ("VESTLAND", "VIKING", "BRENT", "DUNLIN", "STATFJORD", "HORDALAND")) is False
        and any(k in g for k in ("VESTLAND", "VIKING", "DUNLIN", "BRENT"))]
near = sorted(set(near))
print("groupes retenus :", near, flush=True)
if near:
    r, _, _, _ = experiment("E5 E4 + entrainement restreint Jurassique", F1, V1, ok, CTX, merge=True, groups=near)
    res.append(r)

# E6 : lissage des probabilites le long du puits (~ 1 m, 3 m)
for w in (9, 25):
    r, _, _, _ = experiment(f"E6 E4 + lissage probas ({w} ech.)", F1, V1, ok, CTX, merge=True, smooth=w)
    res.append(r)

# E7 : calibration sur la carotte Volve, validation leave-one-well-out (LOWO)
print("\nE7 calibration LOWO sur faciès genetiques", flush=True)
_, d4, _, _ = experiment("(E4 recalcul pour E7)", F1, V1, ok, CTX, merge=True)
D = d4.dropna(subset=["lab"]).copy()
D["y"] = (D["lab"] == "sand").astype(int)
feat7 = ["P_SAND", "GR_N", "RHOB", "NPHI", "LOG_RDEP", "DN_SEP", "GR_M41"]
for tag, cols, mk in [
    ("Volve seul (logs), logistique", feat7[1:], lambda: make_pipeline(StandardScaler(), LogisticRegression(C=1.0, class_weight="balanced", max_iter=500))),
    ("FORCE + logs, logistique", feat7, lambda: make_pipeline(StandardScaler(), LogisticRegression(C=1.0, class_weight="balanced", max_iter=500))),
    ("FORCE + logs, XGB leger", feat7, lambda: XGBClassifier(n_estimators=100, max_depth=3, learning_rate=0.1, n_jobs=-1, random_state=1)),
]:
    pred = pd.Series(np.nan, index=D.index)
    for w in D["WELL"].unique():
        te = D["WELL"] == w
        if D.loc[~te, "y"].nunique() < 2:
            continue
        mdl = mk()
        mdl.fit(D.loc[~te, cols].fillna(D[cols].median()), D.loc[~te, "y"])
        pred[te] = mdl.predict_proba(D.loc[te, cols].fillna(D[cols].median()))[:, 1]
    per = []
    for w, x in D.groupby("WELL"):
        if x["y"].nunique() > 1:
            per.append(roc_auc_score(x["y"], pred[x.index]))
    r = {"experience": f"E7 LOWO : {tag}", "AUC_sable": roc_auc_score(D["y"], pred), "AUC_moy": float(np.mean(per)),
         "bal_acc_sable_boue": balanced_accuracy_score(D["y"], pred > 0.5)}
    print({k: (round(x, 3) if isinstance(x, float) else x) for k, x in r.items()}, flush=True)
    res.append(r)

R = pd.DataFrame(res)
R.to_csv(OUT / "s6b_experiences.csv", index=False)
print("\n", R.round(3).to_string(index=False))
print("FIN", flush=True)
