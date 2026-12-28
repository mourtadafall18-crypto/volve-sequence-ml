"""S8c - Test externe de S8 : les surfaces automatiques sont-elles plus proches des toit/base du Hugin (Equinor)
que des profondeurs tirees au hasard dans le meme intervalle ?  Sortie agregee (aucune profondeur affichee).
Limites : le GR change souvent au toit du Hugin (test favorable) et un toit de formation n'est pas forcement une
surface sequentielle. Ce n'est pas le test de H1 (interpretation manuelle)."""
from pathlib import Path
import sqlite3

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
con = sqlite3.connect(ROOT / "data/processed/bloc_a.db")
pk = pd.read_sql("SELECT well, surface, md FROM picks WHERE md IS NOT NULL AND surface IN "
                 "('Hugin Fm. VOLVE Top','Hugin Fm. VOLVE Base')", con)
con.close()
grid = pd.read_parquet(ROOT / "data/processed/volve_s8_grille.parquet", columns=["WELL", "DEPTH"])
rows = []
for src, name in (("s8_surfaces_brutes.csv", "brutes"), ("s8_surfaces_candidates.csv", "raffinees")):
    s = pd.read_csv(ROOT / "outputs" / src)
    for tol in (3.0, 5.0, 10.0):
        hit, chance = [], []
        for r in pk.itertuples():
            z = grid.loc[grid.WELL == r.well, "DEPTH"].values
            a = s.loc[s.well == r.well, "depth"].values
            if not len(z) or r.md < z.min() or r.md > z.max():
                continue
            if not len(a):
                hit.append(False); chance.append(0.0); continue
            hit.append(np.abs(a - r.md).min() <= tol)
            chance.append(float((np.abs(z[:, None] - a[None, :]).min(axis=1) <= tol).mean()))
        n, k = len(hit), int(np.sum(hit))
        # probabilite d'obtenir au moins k succes par hasard (loi de Poisson-binomiale)
        dist = np.array([1.0])
        for p in chance:
            dist = np.convolve(dist, [1 - p, p])
        rows.append({"surfaces": name, "tol_m": tol, "n_sommets": n, "retrouves": k, "part": k / n,
                     "attendu_hasard": float(np.mean(chance)), "p_hasard": float(dist[k:].sum())})
R = pd.DataFrame(rows)
R.to_csv(ROOT / "outputs/s8c_test_sommets.csv", index=False)
print(R.round(3).to_string(index=False))
