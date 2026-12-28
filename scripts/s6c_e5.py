"""S6c - E5 : entrainement restreint aux groupes stratigraphiques jurassiques (reprend les fonctions de s6b)."""
from pathlib import Path
src = (Path(__file__).parent / "s6b_ameliorations.py").read_text(encoding="utf8")
exec(compile(src.split("# ------------------------------------------------------------------ main")[0], "s6b", "exec"))

F0 = load_force()
V0 = volve_truth(load_volve())
ok = V0[["GR_N", "RHOB", "NPHI", "RDEP"]].notna().all(axis=1) & ~V0["WASHOUT"].fillna(False).astype(bool)
W = (11, 41, 121)
F1, V1 = add_ctx(F0, windows=W), add_ctx(V0, windows=W)
V1 = V1.assign(truth19=V0["truth19"], lab=V0["lab"])
CORE = ["GR_N", "RHOB", "NPHI", "LOG_RDEP", "GR_GRAD", "GR_MEAN5", "DN_SEP"]
BASE = ["GR_N", "RHOB", "NPHI", "DTC", "PEF", "LOG_RDEP", "GR_GRAD", "GR_MEAN5"]
jur = [g for g in F1["GROUP"].dropna().unique() if any(k in g for k in ("VESTLAND", "VIKING", "DUNLIN", "BRENT"))]
print("groupes retenus :", sorted(jur), flush=True)
rows = []
for name, feats, kw in [
    ("E5a Jurassique, base 8 var.", BASE, {}),
    ("E5b Jurassique, base 8 var., 6 classes", BASE, {"merge": True}),
    ("E5c Jurassique, sans DTC/PEF, 6 classes", CORE, {"merge": True}),
]:
    r, _, _, _ = experiment(name, F1, V1, ok, feats, groups=jur, **kw)
    rows.append(r)
pd.DataFrame(rows).to_csv(OUT / "s6c_e5.csv", index=False)
print("FIN", flush=True)
