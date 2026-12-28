"""S8d / S6f - Controles contre les exports RMS d'Equinor (3 puits 19). Sorties AGREGEES (aucune profondeur).

 1. limites de zones du Hugin contre surfaces automatiques S8, comparees au hasard ;
 2. niveaux 'CEMENT' du modele RMS : que predisent le modele supervise (S6d) et les electrofaciès (S7) ?
"""
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
con = sqlite3.connect(ROOT / "data/processed/bloc_a.db")
zones = pd.read_sql("SELECT * FROM zones_rms", con)
fac = pd.read_sql("SELECT * FROM facies_rms", con)
con.close()
grid = pd.read_parquet(ROOT / "data/processed/volve_s8_grille.parquet", columns=["WELL", "DEPTH"])

# limites internes et externes des zones (une seule fois quand deux zones se touchent)
bounds = {}
for w, z in zones.groupby("well"):
    b = np.sort(np.concatenate([z.top_md.values, z.base_md.values]))
    bounds[w] = np.array([v for i, v in enumerate(b) if i == 0 or v - b[i - 1] > 1.0])

rows = []
for src, name in (("s8_surfaces_brutes.csv", "brutes"), ("s8_surfaces_candidates.csv", "raffinees")):
    s = pd.read_csv(ROOT / "outputs" / src)
    for tol in (2.0, 3.0, 5.0):
        hit, chance = [], []
        for w, b in bounds.items():
            g = grid.loc[grid.WELL == w, "DEPTH"].values
            a = s.loc[s.well == w, "depth"].values
            zr = zones[zones.well == w]
            inside = g[(g >= zr.top_md.min()) & (g <= zr.base_md.max())]   # hasard tire DANS le Hugin
            p = float((np.abs(inside[:, None] - a[None, :]).min(axis=1) <= tol).mean()) if len(a) and len(inside) else 0.0
            for v in b:
                if len(g) and g.min() <= v <= g.max():
                    hit.append(bool(len(a)) and np.abs(a - v).min() <= tol)
                    chance.append(p)
        rows.append({"surfaces": name, "tol_m": tol, "n_limites": len(hit), "retrouvees": int(np.sum(hit)),
                     "part": float(np.mean(hit)), "attendu_hasard": float(np.mean(chance))})
R = pd.DataFrame(rows)
R.to_csv(ROOT / "outputs/s8d_test_zonation.csv", index=False)
print(R.round(2).to_string(index=False))

v = pd.read_parquet(ROOT / "data/processed/volve_ef.parquet",
                    columns=["WELL", "DEPTH", "FACIES6", "EF_KM", "RHOB", "NPHI", "GR_N"])
v["rms"] = None
for r in fac.itertuples():
    v.loc[(v.WELL == r.well) & (v.DEPTH >= r.top_md) & (v.DEPTH <= r.base_md), "rms"] = r.facies
x = v.dropna(subset=["rms"]).copy()
x["groupe"] = np.where(x.rms.str.contains("CEMENT"), "cimente", "autre faciès")
print("\nechantillons :", x.groupby("groupe").size().to_dict(), "| puits :", sorted(x.WELL.unique()))
print("\nmedianes des logs :\n", x.groupby("groupe")[["GR_N", "RHOB", "NPHI"]].median().round(2).to_string())
t1 = (pd.crosstab(x.groupe, x.FACIES6, normalize="index") * 100).round(0)
t2 = (pd.crosstab(x.groupe, x.EF_KM, normalize="index") * 100).round(0)
print("\n% par faciès S6d :\n", t1.to_string(), "\n\n% par electrofaciès :\n", t2.to_string())
t1.to_csv(ROOT / "outputs/s6f_cimente_vs_facies.csv")
t2.to_csv(ROOT / "outputs/s6f_cimente_vs_ef.csv")
cim = x.groupe == "cimente"
carb = x.FACIES6.isin(["CARB", "MARL"])
print(f"\ndetection du cimente par FACIES6 = CARB/MARL : rappel {carb[cim].mean():.2f} | precision {cim[carb].mean():.2f}")
