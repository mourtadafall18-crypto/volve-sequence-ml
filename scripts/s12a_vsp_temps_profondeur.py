"""Preparation du bloc B (S12) : loi temps-profondeur du VSP de 15/9-F-15A (liste de sommation READ Well Services).

Colonnes extraites par station : premiere arrivee (temps aller simple BRUT, en s), MD et TVD RKB du geophone.
Le temps n'est PAS corrige au datum sismique (profondeur du canon, delais, decalage horizontal) : a faire avant
de convertir les failles (TWT) en profondeur.
Controle au passage : TVD du VSP contre la TVD approchee interpolee entre les sommets (volve_picks.tvd_from_points).
Sorties : outputs/vsp_F-15A_temps_profondeur.csv, table SQLite `checkshot`.
"""
import re
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from pypdf import PdfReader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from bloca import volve_picks  # noqa: E402

WELL = "15/9-F-15 A"
txt = "\n".join(p.extract_text() or "" for p in PdfReader(ROOT / "data/raw/volve/vsp/VSPNI_COMPUTED_STKLIST.PDF").pages)
# le debut du PDF est une legende avec une ligne d'EXEMPLE : on ne lit qu'apres le titre des donnees
parts = txt.split("STACK INCLUDE FILE", 2)
txt = parts[2] if len(parts) == 3 else parts[-1]
pat = re.compile(r"^\s*(\d{1,3})\s+(\d{1,3})\s+(\d{6,7})\s+(\d{3,4}\.\d)\s+(\d{3,4}\.\d)\s", re.M)
d = pd.DataFrame([(int(a), int(b), int(c) / 1e6, float(e), float(f)) for a, b, c, e, f in pat.findall(txt)],
                 columns=["station", "n_traces", "first_break_s", "md_rkb", "tvd_rkb"])
d = d.drop_duplicates("md_rkb").sort_values("md_rkb").reset_index(drop=True)
d.insert(0, "well", WELL)
d.to_csv(ROOT / "outputs/vsp_F-15A_temps_profondeur.csv", index=False)
print(f"{len(d)} stations | MD {d.md_rkb.min():.0f}-{d.md_rkb.max():.0f} m | TVD {d.tvd_rkb.min():.0f}-{d.tvd_rkb.max():.0f} m"
      f" | temps croissant avec la TVD : {bool((d.sort_values('tvd_rkb').first_break_s.diff().dropna() > -0.002).all())}")
dt = d.first_break_s.diff()
v = (d.tvd_rkb.diff() / dt)[dt > 0]
print(f"vitesse d'intervalle mediane (brute) : {v.median():.0f} m/s")

con = sqlite3.connect(ROOT / "data/processed/bloc_a.db")
d.to_sql("checkshot", con, if_exists="replace", index=False)

# controle TVD : sommets (TVD sous le niveau de la mer) contre VSP (TVD RKB). L'ecart attendu est une constante (elevation KB).
pk = pd.read_sql("SELECT well, md, tvd, tvdss FROM picks", con)
con.close()
p = pk[pk.well.str.replace(" ", "") == WELL.replace(" ", "")]
approx = volve_picks.tvd_from_points(d.md_rkb.values, p, col="tvd")
m = ~np.isnan(approx)
if m.any():
    e = approx[m] - d.tvd_rkb.values[m]
    print(f"TVD interpolee (sommets) - TVD VSP sur {int(m.sum())} stations : moyenne {e.mean():+.1f} m | "
          f"ecart-type {e.std():.1f} m | max |ecart| {np.abs(e).max():.1f} m")
else:
    print("pas de recouvrement entre les sommets et les stations VSP")
