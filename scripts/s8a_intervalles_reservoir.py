"""S8a - Intervalle reservoir par puits = etendue de l'interpretation petrophysique (fichiers OUTPUT / CPI).
Sortie : outputs/s8_intervalles_reservoir.csv  (well, top_m, base_m, source)"""
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw/volve"
rows = []
for d in sorted(p for p in RAW.iterdir() if p.is_dir()):
    well = d.name.replace("_", "/", 1)
    cand = [p for p in d.iterdir() if p.suffix.lower() in (".las", ".dlis")
            and (p.name.upper().startswith("WLC_PETRO_COMPUTED_OUTPUT") or p.name.upper().endswith("_CPI.LAS"))]
    best = None
    for p in cand:
        try:
            if p.suffix.lower() == ".las":
                import lasio
                df = lasio.read(str(p)).df()
                z = df.index.values.astype(float)
                use = [c for c in df.columns if any(k in c.upper() for k in ("PHIF", "VSH", "SW", "SAND_FLAG", "KLOGH"))]
                m = df[use].notna().any(axis=1).values if use else df.notna().any(axis=1).values
            else:
                import dlisio
                dlisio.common.set_encodings(["latin1"])
                with dlisio.dlis.load(str(p)) as fs:
                    fr = fs[0].frames[0]
                    cur = fr.curves()
                    z = np.asarray(cur[fr.channels[0].name], float) * {"0.1 in": 0.00254, "in": 0.0254}.get((fr.channels[0].units or "").lower(), 1.0)
                    use = [c.name for c in fr.channels[1:] if any(k in c.name.upper() for k in ("PHIF", "VSH", "SW", "SAND_FLAG"))]
                    m = np.zeros(len(z), bool)
                    for u in use:
                        v = np.asarray(cur[u], float)
                        m |= ~(np.isnan(v) | np.isclose(v, -999.25))
            if m.any():
                cur_iv = (float(z[m].min()), float(z[m].max()), p.name)
                if best is None or (cur_iv[1] - cur_iv[0]) > (best[1] - best[0]):
                    best = cur_iv
        except Exception as e:
            print(well, p.name, "erreur", str(e)[:80])
    if best:
        rows.append({"well": well, "top_m": round(best[0], 1), "base_m": round(best[1], 1), "source": best[2]})
R = pd.DataFrame(rows)
R["longueur_m"] = (R["base_m"] - R["top_m"]).round(1)

# Regle : etendue de l'interpretation petrophysique si <= 700 m ; sinon intervalle de carotte +/- 100 m si disponible ;
# sinon etendue petrophysique (puits tres devies : l'epaisseur MD d'un reservoir de ~100 m TVD peut depasser 800 m).
core = {}
for f in RAW.glob("*/*Facies.xlsx"):
    t = pd.read_excel(f)
    t.columns = [c.strip("* ").strip() for c in t.columns]
    t = t[t["Litho Crv Type"] == "GENETIC FACIES"]
    if len(t):
        core[f.parent.name.replace("_", "/", 1)] = (t["Top Depth (meters)"].min(), t["Base Depth (meters)"].max())
fin = []
for r in R.itertuples():
    if r.longueur_m <= 700:
        fin.append((r.top_m, r.base_m, "etendue petrophysique", False))
    elif r.well in core:
        fin.append((round(core[r.well][0] - 100, 1), round(core[r.well][1] + 100, 1), "carotte +/- 100 m", False))
    else:
        fin.append((r.top_m, r.base_m, "etendue petrophysique (large, puits devie ?)", True))
R["top_m"], R["base_m"], R["regle"], R["a_valider"] = zip(*fin)
R["longueur_m"] = (R["base_m"] - R["top_m"]).round(1)
R = R.drop(columns=["source"])

# PRIORITE aux sommets Equinor (table picks, voir s2c) : toit du Hugin -> base du Hugin.
# Sans base pointee (puits arrete dans le Hugin) : dernier point diagraphie du puits.
import sqlite3
con = sqlite3.connect(ROOT / "data/processed/bloc_a.db")
if con.execute("SELECT 1 FROM sqlite_master WHERE name='picks'").fetchone():
    pk = pd.read_sql("SELECT well, surface, md FROM picks WHERE md IS NOT NULL", con)
    last = pd.read_sql("SELECT well, MAX(depth) AS td FROM curves WHERE mnemonic='GR' GROUP BY well", con).set_index("well")["td"]
    R = R.set_index("well")
    for well, g in pk.groupby("well"):
        top = g.loc[g.surface == "Hugin Fm. VOLVE Top", "md"]
        if top.empty or well not in last.index:
            if well in R.index:   # pas de toit du Hugin pointe : l'ancienne regle reste, a valider
                R.loc[well, ["regle", "a_valider"]] = [R.loc[well, "regle"] + " (aucun toit Hugin pointe)", True]
            continue
        z0 = float(top.min())
        base = g.loc[(g.surface == "Hugin Fm. VOLVE Base") & (g.md > z0), "md"]
        z1 = float(base.max()) if len(base) else float(last[well])
        z1 = min(z1, float(last[well]))
        regle = "sommets Equinor : Hugin toit-base" if len(base) else "sommets Equinor : toit Hugin -> fin du GR"
        R.loc[well, ["top_m", "base_m", "regle", "a_valider"]] = [round(z0, 1), round(z1, 1), regle, False]
    R = R.reset_index()
    R["longueur_m"] = (R["base_m"] - R["top_m"]).round(1)
con.close()
R.to_csv(ROOT / "outputs/s8_intervalles_reservoir.csv", index=False)
print(R.to_string(index=False))
