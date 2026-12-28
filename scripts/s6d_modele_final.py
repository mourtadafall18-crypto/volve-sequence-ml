"""S6d - Modele de faciès final du bloc A : XGBoost entraine sur le Jurassique de FORCE 2020, 6 classes.

Configuration retenue apres les experiences S6b/S6c (E5b) :
  - entrainement restreint aux groupes DUNLIN / VESTLAND / VIKING de FORCE 2020
  - classes regroupees : SAND, SILT, SHALE, MARL, CARB, OTHER
  - 8 variables calculees a pleine resolution
  - Grid Search (validation par puits), puis CV par puits, puis application a Volve
Sorties : data/processed/volve_facies.parquet (remplace celui de S6), outputs/s6d_*.csv
"""
import itertools
from pathlib import Path

from sklearn.metrics import confusion_matrix, f1_score
from sklearn.model_selection import GroupKFold

src = (Path(__file__).parent / "s6b_ameliorations.py").read_text(encoding="utf8")
exec(compile(src.split("# ------------------------------------------------------------------ main")[0], "s6b", "exec"))

STRIDE_FIT, STRIDE_GRID = 4, 12
FEATS = ["GR_N", "RHOB", "NPHI", "DTC", "PEF", "LOG_RDEP", "GR_GRAD", "GR_MEAN5"]

F0 = load_force()
V0 = volve_truth(load_volve())
ok = V0[["GR_N", "RHOB", "NPHI", "RDEP"]].notna().all(axis=1) & ~V0["WASHOUT"].fillna(False).astype(bool)
F1, V1 = add_ctx(F0), add_ctx(V0)
V1 = V1.assign(truth19=V0["truth19"], lab=V0["lab"])

jur = [g for g in F1["GROUP"].dropna().unique() if any(k in g for k in ("VESTLAND", "VIKING", "DUNLIN"))]
T = F1[F1["GROUP"].isin(jur)].copy()
T["C6"] = T["LITH"].map(GROUP6).fillna("OTHER")
classes = np.sort(T["C6"].unique())
T["y"] = np.searchsorted(classes, T["C6"])
print("groupes :", sorted(jur), "| puits FORCE :", T["WELL"].nunique(), "| echantillons :", len(T))
print("classes :", dict(T["C6"].value_counts()), flush=True)


def weights(y):
    c = pd.Series(y).value_counts()
    w = (1.0 / np.sqrt(pd.Series(y).map(c))).values
    return w / w.mean()


def fit_predict(Xtr, ytr, Xte, **kw):
    present = np.sort(np.unique(ytr))
    m = xgb(**kw)
    m.fit(Xtr, np.searchsorted(present, ytr), sample_weight=weights(ytr))
    return present[m.predict(Xte).astype(int)]


# --- Grid Search par puits
G = T.iloc[::STRIDE_GRID]
rows = []
for depth, n in itertools.product([4, 6], [150, 300]):
    s = []
    for tr, te in GroupKFold(n_splits=3).split(G, G["y"], G["WELL"]):
        p = fit_predict(G[FEATS].iloc[tr], G["y"].values[tr], G[FEATS].iloc[te], max_depth=depth, n_estimators=n)
        s.append((float((p == G["y"].values[te]).mean()), f1_score(G["y"].values[te], p, average="macro")))
    rows.append({"max_depth": depth, "n_estimators": n, "accuracy": np.mean([a for a, _ in s]), "f1_macro": np.mean([b for _, b in s])})
    print(rows[-1], flush=True)
gs = pd.DataFrame(rows).sort_values("f1_macro", ascending=False)
gs.to_csv(OUT / "s6d_gridsearch.csv", index=False)
best = gs.iloc[0]
bd, bn = int(best.max_depth), int(best.n_estimators)
print("\nmeilleur :", bd, bn, flush=True)

# --- CV par puits (5 plis), modele final sur FORCE jurassique
H = T.iloc[::STRIDE_FIT].reset_index(drop=True)
oof = np.zeros(len(H), dtype=int)
sc = []
for k, (tr, te) in enumerate(GroupKFold(n_splits=5).split(H, H["y"], H["WELL"])):
    oof[te] = fit_predict(H[FEATS].iloc[tr], H["y"].values[tr], H[FEATS].iloc[te], max_depth=bd, n_estimators=bn)
    sc.append({"fold": k, "accuracy": float((oof[te] == H["y"].values[te]).mean()),
               "f1_macro": f1_score(H["y"].values[te], oof[te], average="macro")})
sc = pd.DataFrame(sc)
sc.to_csv(OUT / "s6d_scores_par_pli.csv", index=False)
print(sc.round(3).to_string(index=False))
print(f"Moyenne : acc {sc.accuracy.mean():.3f} | F1 macro {sc.f1_macro.mean():.3f}", flush=True)
cm = pd.DataFrame(confusion_matrix(H["y"], oof, labels=range(len(classes))), index=classes, columns=classes)
cm.to_csv(OUT / "s6d_confusion_force_jurassique.csv")
from bloca import plots  # noqa: E402
plots.confusion_heatmap(cm, str(OUT / "s6d_confusion_force_jurassique.png"))

# --- Modele final et application a Volve
final = xgb(max_depth=bd, n_estimators=bn)
final.fit(H[FEATS], H["y"], sample_weight=weights(H["y"].values))
proba = final.predict_proba(V1.loc[ok, FEATS])
cl = list(classes)
v = V1.copy()
for i, c in enumerate(classes):
    v[f"P_{c}"] = np.nan
    v.loc[ok, f"P_{c}"] = proba[:, i]
v["FACIES6"] = None
v.loc[ok, "FACIES6"] = classes[proba.argmax(1)]
v["FACIES_PROBA"] = np.nan
v.loc[ok, "FACIES_PROBA"] = proba.max(1)
v["P_SAND"] = np.nan
v.loc[ok, "P_SAND"] = proba[:, cl.index("SAND")] + 0.5 * proba[:, cl.index("SILT")]
v.to_parquet(ROOT / "data/processed/volve_facies.parquet")
comp = v[ok].groupby("WELL")["FACIES6"].value_counts(normalize=True).unstack().fillna(0).round(2)
comp.to_csv(OUT / "s6d_volve_composition_par_puits.csv")
print(f"\nVolve : {int(ok.sum()):,} echantillons classes, {v.loc[ok, 'WELL'].nunique()} puits")
print(comp.to_string(), flush=True)

# --- Evaluation sur la carotte Volve
r, d = metrics("FINAL", V1, ok, proba, classes)
t = d.dropna(subset=["truth19"])
t = t.assign(p3=t["pred"].map(lambda c: TO3.get(c, "Boue")))
print("\n19A vs lithologie SFINX (3 groupes) :")
ct = pd.crosstab(t["truth19"], t["p3"])
print(ct.to_string())
ct.to_csv(OUT / "s6d_19A_carotte_vs_modele.csv")
g = d.dropna(subset=["lab"]).copy()
tab = g.groupby(g["lab"].map({"sand": "sable", "mud": "boue"}))["P_SAND"].agg(["mean", "count"]).round(2)
print("\nP_sable moyenne par type de faciès de carotte :\n", tab.to_string())
per = []
for w, x in g.groupby("WELL"):
    yy = x["lab"] == "sand"
    per.append({"WELL": w, "n": len(x), "part_sable_carotte": round(float(yy.mean()), 2),
                "auc": roc_auc_score(yy, x["P_SAND"]) if yy.nunique() > 1 else np.nan})
pw = pd.DataFrame(per)
print(pw.round(2).to_string(index=False))
pw.to_csv(OUT / "s6d_par_puits.csv", index=False)
pd.DataFrame([r]).to_csv(OUT / "s6d_metriques_carotte.csv", index=False)
print("FIN", flush=True)
