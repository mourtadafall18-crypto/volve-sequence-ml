"""Releves de deviation definitifs, lus dans l'export Oracle du projet OpenWorks (VOLVE_PUBLIC.bck).

Tables SQLite : deviation (well, md, incl, azi, tvd [sous la table de rotation], tvdss [sous le niveau de la mer],
x_offset, y_offset). Controle contre le VSP (F-15A), les sommets (picks) et les exports RMS (puits 19).
Le fichier .bck est attendu dans data/raw/volve/openworks/ ou a la racine PETROLE (non copie : 500 Mo).
"""
import mmap
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from bloca import database, oracle_exp, volve_picks  # noqa: E402

cands = [ROOT / "data/raw/volve/openworks/VOLVE_PUBLIC.bck", ROOT.parent / "VOLVE_PUBLIC.bck"]
src = next(p for p in cands if p.exists())
with open(src, "rb") as h:
    buf = mmap.mmap(h.fileno(), 0, access=mmap.ACCESS_READ)
    pt = oracle_exp.read_table(buf, "DIR_SURVEY_PT")
    hd = oracle_exp.read_table(buf, "DIR_SURVEY_HDR")
    wm = oracle_exp.read_table(buf, "WELL_MASTER")

units = hd[["MEASURED_DEPTH_OUOM", "TRUE_VERT_DEPTH_OUOM"]].drop_duplicates().values.tolist()
assert units == [["meters", "meters"]], f"unites inattendues : {units}"
hd = hd[hd["PREFERRED_SURVEY_IND"] == "Y"]
d = pt.merge(hd[["WELL_ID", "SURVEY_NAME"]], on=["WELL_ID", "SURVEY_NAME"])
d = d.merge(wm[["WELL_ID", "WELL_UWI", "DEPTH_DATUM", "DEPTH_DATUM_OUOM", "DEPTH_DATUM_TYPE"]], on="WELL_ID")
print("datum :", d[["DEPTH_DATUM_TYPE", "DEPTH_DATUM", "DEPTH_DATUM_OUOM"]].drop_duplicates().to_string(index=False))

con = database.connect(ROOT / "data/processed/bloc_a.db")
db_wells = database.list_wells(con)
names = volve_picks.match_wells(d["WELL_UWI"], db_wells)
# 19B&BT2 : le releve '19 BT2' ; puits absents de la base (F-7, F-9...) : nom Volve sans 'NO '
d["well"] = names.fillna(d["WELL_UWI"].str.replace("NO ", "", regex=False))
d = d.rename(columns={"MEASURED_DEPTH": "md", "INCLINATION": "incl", "AZIMUTH": "azi", "TRUE_VERT_DEPTH": "tvd",
                      "X_OFFSET": "x_offset", "Y_OFFSET": "y_offset"})
d = d.sort_values(["well", "md"]).drop_duplicates(["well", "md"])

# elevation de reference par puits : mediane de (TVD - TVDSS) des sommets (independante du champ datum)
pk = pd.read_sql("SELECT well, md, tvd, tvdss FROM picks", con)
pk["kb"] = pk["tvd"] - pk["tvdss"].abs()
kb = pk.groupby("well")["kb"].median()
d["kb"] = d["well"].map(kb).fillna(d["DEPTH_DATUM"])
d["tvdss"] = d["tvd"] - d["kb"]
out = d[["well", "md", "incl", "azi", "tvd", "tvdss", "kb", "x_offset", "y_offset"]]
out.to_sql("deviation", con, if_exists="replace", index=False)
con.execute("CREATE INDEX IF NOT EXISTS idx_dev ON deviation (well, md)")
print(f"deviation : {len(out)} points, {out['well'].nunique()} puits | elevation KB (m) : "
      f"{sorted(out['kb'].round(1).unique().tolist())}")


def interp(well, md, col="tvd"):
    g = out[out["well"] == well]
    return np.interp(md, g["md"], g[col], left=np.nan, right=np.nan)


def resume(nom, ecarts):
    e = np.asarray(ecarts, float)
    e = e[~np.isnan(e)]
    return {"controle": nom, "n": len(e), "ecart_median_m": np.median(e), "ecart_abs_95e_m": np.percentile(np.abs(e), 95),
            "ecart_abs_max_m": np.abs(e).max()}


rows = []
v = pd.read_sql("SELECT well, md_rkb, tvd_rkb FROM checkshot", con)
w = v["well"].iloc[0]
w = next(x for x in out["well"].unique() if x.replace(" ", "") == w.replace(" ", ""))
rows.append(resume("VSP F-15A (TVD)", interp(w, v["md_rkb"]) - v["tvd_rkb"]))
rows.append(resume("sommets Equinor (TVD)", np.concatenate(
    [interp(wl, g["md"]) - g["tvd"].values for wl, g in pk.dropna(subset=["md", "tvd"]).groupby("well")])))
r = pd.read_sql("SELECT well, md, tvd FROM trajectoire_rms", con)
rows.append(resume("exports RMS puits 19 (TVDSS)", np.concatenate(
    [interp(wl, g["md"], "tvdss") - g["tvd"].values for wl, g in r.groupby("well")])))
R = pd.DataFrame(rows)
R.to_csv(ROOT / "outputs/s2e_controle_deviation.csv", index=False)
print(R.round(2).to_string(index=False))
con.commit()
con.close()
