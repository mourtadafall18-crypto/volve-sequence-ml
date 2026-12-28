"""S6e - Controle de la verite terrain de 15/9-19A et sensibilite au decalage de carotte.

La lithologie SFINX de 19A (2186-4131 m) depasse largement les intervalles carottes (3837-4017 m) : hors carotte,
son origine (deblais ? composite ?) n'est pas documentee dans le fichier. Les scores sont donc donnes separement.
Les faciès genetiques commencent parfois AU-DESSUS de la premiere carotte : leur reference de profondeur
(carotte ou diagraphie) est inconnue. On mesure l'effet du decalage sans l'appliquer au pipeline.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw/volve"
d = pd.read_parquet(ROOT / "data/processed/volve_facies.parquet")


def read(path):
    t = pd.read_excel(path)
    t.columns = [c.strip("* ").strip() for c in t.columns]
    return t


def cores(folder):
    f = next((RAW / folder).glob("*core shift.xlsx"), None)
    return None if f is None else read(f)


# ---- 1. lithologie SFINX de 19A, dans / hors carotte
c = cores("15_9-19A")
w = d[(d.WELL == "15/9-19A") & d.FACIES6.notna() & d.truth19.notna()].copy()
inc = np.zeros(len(w), bool)
for r in c.itertuples(index=False):
    r = dict(zip(c.columns, r))
    inc |= ((w.DEPTH >= r["Top Shift Depth (meters)"]) & (w.DEPTH <= r["Base Shift Depth (meters)"])).values
w["zone"] = np.where(inc, "carotte", "hors carotte")
w["pred3"] = w.FACIES6.map({"SAND": "Sable", "CARB": "Carbonate", "MARL": "Carbonate"}).fillna("Boue")
rows = []
for z, x in w.groupby("zone"):
    rows.append({"zone": z, "n": len(x), "n_sable": int((x.truth19 == "Sable").sum()),
                 "n_boue": int((x.truth19 == "Boue").sum()), "n_carbonate": int((x.truth19 == "Carbonate").sum()),
                 "exactitude_3g": float((x.pred3 == x.truth19).mean())})
r1 = pd.DataFrame(rows)
r1.to_csv(ROOT / "outputs/s6e_19A_dans_hors_carotte.csv", index=False)
print(r1.round(3).to_string(index=False))
print("\nconfusion DANS la carotte :\n", pd.crosstab(w[inc].truth19, w[inc].pred3).to_string())

# ---- 2. sensibilite des faciès genetiques au decalage (log = carotte + delta du carottage le plus proche)
SAND = {"F-TIDAL BAR", "F-MOUTHBAR", "F-TIDAL CHANNEL", "F-LOWER SHOREFACE", "F-UPPER SHOREFACE", "F-TIDAL FLAT SANDY"}
MUD = {"F-OFFSHORE", "F-MARSH", "F-TIDAL FLAT MUDDY"}
rows = []
for folder in ("15_9-19A", "15_9-19 S&SR"):
    c = cores(folder)
    fac = read(next((RAW / folder).glob("*Facies.xlsx")))
    fac = fac[fac["Litho Crv Type"] == "GENETIC FACIES"]
    x = d[(d.WELL == folder.replace("_", "/", 1)) & d.P_SAND.notna()]
    mid_core = (c["Top Depth (meters)"] + c["Base Depth (meters)"]) / 2
    delta = c["Top Shift Depth (meters)"] - c["Top Depth (meters)"]
    for label, apply_shift in (("tel quel", False), ("decale", True)):
        y = pd.Series(np.nan, index=x.index)
        for r in fac.itertuples():
            top, base, cls = r[5], r[6], r[7]
            if apply_shift:
                k = int((mid_core - (top + base) / 2).abs().idxmin())
                top, base = top + delta[k], base + delta[k]
            v = 1.0 if cls in SAND else 0.0 if cls in MUD else np.nan
            y[(x.DEPTH >= top) & (x.DEPTH < base)] = v
        m = y.notna()
        rows.append({"puits": folder, "version": label, "n": int(m.sum()), "part_sable": float(y[m].mean()),
                     "auc": roc_auc_score(y[m], x.P_SAND[m]) if y[m].nunique() > 1 else np.nan,
                     "P_sable_moy_sable": float(x.P_SAND[m][y[m] == 1].mean())})
r2 = pd.DataFrame(rows)
r2.to_csv(ROOT / "outputs/s6e_sensibilite_decalage.csv", index=False)
print("\n", r2.round(3).to_string(index=False))
