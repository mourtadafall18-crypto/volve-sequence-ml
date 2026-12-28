"""Charge les interpretations du bloc A dans la base SQLite (relancable : les tables sont recreees).

Tables : facies, electrofacies, surfaces, corteges, facies_reference, intervalles_reservoir.
La table `tops` (sommets de formations) reste vide tant qu'un CSV well,name,depth n'est pas fourni
(data/raw/volve/tops.csv).
Lancer apres S6d, S7, S8 (et S9 si des fichiers outputs/manual_*.csv sont remplis).
"""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from bloca import database, volve_picks  # noqa: E402

OUT, PROC, RAW = ROOT / "outputs", ROOT / "data/processed", ROOT / "data/raw/volve"
con = database.connect(PROC / "bloc_a.db")


def write(name: str, df: pd.DataFrame, index_cols: str = "well"):
    df.to_sql(name, con, if_exists="replace", index=False)
    con.execute(f"CREATE INDEX IF NOT EXISTS idx_{name} ON {name} ({index_cols})")
    print(f"{name:24s} {len(df):>8,} lignes, {df['well'].nunique()} puits")


low = {"WELL": "well", "DEPTH": "depth"}

f = pd.read_parquet(PROC / "volve_facies.parquet")
f = f[f["FACIES6"].notna()]
write("facies", f[["WELL", "DEPTH", "FACIES6", "FACIES_PROBA", "P_SAND"]].rename(columns=low).rename(columns=str.lower), "well, depth")

e = pd.read_parquet(PROC / "volve_ef.parquet")
write("electrofacies", e[["WELL", "DEPTH", "EF_KM", "EF_HC"]].rename(columns=low).rename(columns=str.lower), "well, depth")

# surfaces : candidates automatiques + manuelles (si renseignees)
auto = pd.read_csv(OUT / "s8_surfaces_candidates.csv")[["well", "depth", "kind", "confidence"]]
auto["source"] = "auto"
parts = [auto]
for p in sorted(OUT.glob("manual_*.csv")):
    m = pd.read_csv(p).dropna(subset=["depth"])
    tag = p.stem.replace("manual_", "")
    wells = [w for w in auto["well"].unique() if w.replace("/", "_").replace(" ", "") == tag]
    if len(m) and wells:
        parts.append(m.assign(well=wells[0], kind=m["kind"].str.upper().str.strip(), confidence=None, source="manuel")
                     [["well", "depth", "kind", "confidence", "source"]])
surf = pd.concat(parts, ignore_index=True)
# TVDSS : releves de deviation (table deviation, s2e) ; a defaut, interpolation approchee entre les sommets (s2c)
has = {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}
source = "deviation" if "deviation" in has else "picks" if "picks" in has else None
surf["tvdss"] = float("nan")
if source:
    pts = pd.read_sql(f"SELECT well, md, tvdss FROM {source}", con)
    pts["tvdss"] = pts["tvdss"].abs()
    for w, g in surf.groupby("well"):
        surf.loc[g.index, "tvdss"] = volve_picks.tvd_from_points(g["depth"].values, pts[pts.well == w]).round(2)
print("TVDSS des surfaces :", source, "| manquantes :", int(surf["tvdss"].isna().sum()))
write("surfaces", surf, "well, depth")

write("corteges", pd.read_csv(OUT / "s8_corteges_proposes.csv"))
write("intervalles_reservoir", pd.read_csv(OUT / "s8_intervalles_reservoir.csv"))

# faciès de reference livres avec Volve (origine : colonne `source` ; reference de profondeur non verifiee)
rows = []
for p in sorted(RAW.glob("*/*Facies.xlsx")):
    t = pd.read_excel(p)
    t.columns = [c.strip("* ").strip() for c in t.columns]
    rows.append(pd.DataFrame({
        "well": p.parent.name.replace("_", "/", 1), "top": t["Top Depth (meters)"], "base": t["Base Depth (meters)"],
        "type": t["Litho Crv Type"], "class": t["Litho Class"], "source": t["Source"]}))
write("facies_reference", pd.concat(rows, ignore_index=True), "well, top")

tops = RAW / "tops.csv"
if tops.exists():
    database.load_tops_csv(con, tops)
print("tops :", con.execute("SELECT COUNT(*) FROM tops").fetchone()[0], "lignes")
con.commit()
con.close()
