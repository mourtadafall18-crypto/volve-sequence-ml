"""Exports RMS des puits 19 (trajectoire, zonation Hugin, faciès génétiques) : recalage en MD et chargement SQLite.

La colonne "MD" de ces fichiers n'est PAS la MD de forage (elle part de la TVD au premier echantillon, puis suit
l'inclinaison). La MD vraie est obtenue par un decalage constant, trouve en correlant le GR du fichier avec le GR
diagraphique de la base. Controle : TVD comparee a la TVDSS des sommets.
Tables : trajectoire_rms (well, md, tvd, incl, azi, easting, northing), zones_rms (well, zone, top_md, base_md, ...),
         faciès_rms (well, faciès, top_md, base_md). Aucune profondeur n'est affichee.
"""
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from bloca import database, volve_picks  # noqa: E402

RAW = ROOT / "data/raw/volve/rms"
FILES = {"NO_15_9-19_A.las": "15/9-19A", "NO_15_9-19_BT2.las": "15/9-19B&BT2", "NO_15_9-19_SR.las": "15/9-19 S&SR"}


def read_rms(path: Path) -> pd.DataFrame:
    lines = path.read_text(encoding="latin1").splitlines()
    i = next(k for k, l in enumerate(lines) if l.startswith("~ASCII"))
    cols = lines[i].split()[1:]
    rows = [l.split() for l in lines[i + 1:] if l.strip()]
    df = pd.DataFrame([r for r in rows if len(r) == len(cols)], columns=cols)
    for c in cols:
        if c not in ("Zones", "GENETIC_FACIES", "GENETIC_FACIES_Combined", "GENETIC_FACIES_NEWCOMB"):
            df[c] = pd.to_numeric(df[c], errors="coerce").replace(-999.25, np.nan)
        else:
            df[c] = df[c].replace("-999.25", None)
    return df


def best_offset(r: pd.DataFrame, gr: pd.Series, lo: float, hi: float):
    """Decalage (m) qui maximise la correlation GR_fichier(md + d) / GR_base ; balayage grossier puis fin."""
    z, g = r["MD"].values, r["GR"].values
    ok = ~np.isnan(g)
    z, g = z[ok], g[ok]
    gz, gv = gr.index.values, gr.values

    def score(d):
        q = z + d
        m = (q >= gz[0]) & (q <= gz[-1])
        if m.sum() < 0.9 * len(q):
            return -1.0
        return float(np.corrcoef(g[m], np.interp(q[m], gz, gv))[0, 1])

    coarse = np.arange(lo, hi, 0.5)
    d0 = coarse[int(np.argmax([score(d) for d in coarse]))]
    fine = np.arange(d0 - 1.0, d0 + 1.0, 0.02)
    s = [score(d) for d in fine]
    best = fine[int(np.argmax(s))]
    others = [score(d) for d in coarse if abs(d - best) > 10]
    return float(best), float(max(s)), float(max(others))


def blocks(df: pd.DataFrame, col: str) -> pd.DataFrame:
    s = df[col]
    grp = (s.fillna("") != s.fillna("").shift()).cumsum()
    out = df[s.notna()].groupby(grp[s.notna()]).agg(nom=(col, "first"), top_md=("md", "min"), base_md=("md", "max"),
                                                    top_tvd=("TVD", "min"), base_tvd=("TVD", "max"))
    return out.reset_index(drop=True)


con = database.connect(ROOT / "data/processed/bloc_a.db")
picks = pd.read_sql("SELECT well, md, tvdss FROM picks", con)
traj, zones, fac, report = [], [], [], []
for fname, well in FILES.items():
    r = read_rms(RAW / fname)
    gr = pd.read_sql("SELECT depth, value FROM curves WHERE well=? AND mnemonic='GR' ORDER BY depth", con,
                     params=(well,)).set_index("depth")["value"]
    off, corr, second = best_offset(r, gr, gr.index.min() - r["MD"].min(), gr.index.max() - r["MD"].max())
    r["md"] = r["MD"] + off
    # controle TVD : fichier contre TVDSS des sommets (aux memes MD vraies)
    p = picks[(picks.well == well) & picks.md.between(r.md.min(), r.md.max())]
    dtvd = np.interp(p.md, r.md, r.TVD) - p.tvdss.abs() if len(p) else pd.Series(dtype=float)
    report.append({"well": well, "n": len(r), "correlation_GR": round(corr, 3), "2e_meilleure": round(second, 3),
                   "n_sommets": len(p), "TVD-TVDSS_med_m": round(float(np.median(dtvd)), 1) if len(p) else np.nan,
                   "TVD-TVDSS_max_abs_m": round(float(np.abs(dtvd).max()), 1) if len(p) else np.nan})
    traj.append(pd.DataFrame({"well": well, "md": r.md.round(3), "tvd": r.TVD, "incl": r.INCL, "azi": r.AZ,
                              "easting": r.EAST, "northing": r.NORTH}))
    zones.append(blocks(r, "Zones").rename(columns={"nom": "zone"}).assign(well=well))
    fac.append(blocks(r, "GENETIC_FACIES").rename(columns={"nom": "facies"}).assign(well=well))

rep = pd.DataFrame(report)
rep.to_csv(ROOT / "outputs/s2d_controle_recalage.csv", index=False)
print(rep.to_string(index=False))
for name, parts in (("trajectoire_rms", traj), ("zones_rms", zones), ("facies_rms", fac)):
    t = pd.concat(parts, ignore_index=True)
    t.to_sql(name, con, if_exists="replace", index=False)
    print(f"{name}: {len(t)} lignes")
con.commit()
con.close()
