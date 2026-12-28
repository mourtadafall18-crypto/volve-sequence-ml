"""Charge les sommets de formations (Equinor) et les perforations dans la base SQLite.

Entrees : data/raw/volve/Well_picks_Volve_v1.dat, data/raw/volve/Well_perforations_Volve.dat
Tables  : tops (well, name, depth=MD), picks (MD, TVD, TVDSS, qualificatif...), perforations
Qualificatifs (qlf) : ER erode, FP pick fautif, FO absent par faille, NL non diagraphie, NR non atteint.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from bloca import database, volve_picks as vp  # noqa: E402

RAW = ROOT / "data/raw/volve"
con = database.connect(ROOT / "data/processed/bloc_a.db")
wells = database.list_wells(con)

p = vp.read_picks(RAW / "Well_picks_Volve_v1.dat")
p["well"] = vp.match_wells(p["well_name"], wells)
p = p.dropna(subset=["well"]).drop(columns=["well_name"])
p.to_sql("picks", con, if_exists="replace", index=False)

# table tops (well, name, depth) : une ligne par surface ; les observations multiples sont numerotees
t = p.dropna(subset=["md"]).sort_values(["well", "surface", "md"]).copy()
k = t.groupby(["well", "surface"]).cumcount()
t["name"] = t["surface"].where(k == 0, t["surface"] + " #" + (k + 1).astype(str))
con.execute("DELETE FROM tops")
con.executemany("INSERT OR REPLACE INTO tops VALUES (?, ?, ?)", t[["well", "name", "md"]].itertuples(index=False))

f = vp.read_perforations(RAW / "Well_perforations_Volve.dat")
f["well"] = vp.match_wells(f["well_name"], wells)
f.to_sql("perforations", con, if_exists="replace", index=False)
con.commit()
print(f"picks : {len(p)} lignes, {p['well'].nunique()} puits | tops : {len(t)} | perforations : {len(f)} "
      f"(dont {f['well'].notna().sum()} sur des puits de la base)")
con.close()
