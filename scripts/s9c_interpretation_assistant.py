"""S9c - Interpretation de L'ASSISTANT (IA) sur F-12, F-14 et 19A, et controles. CE N'EST PAS LE TEST DE H1.

Lecture visuelle du GR, densite/neutron et faciès GM09 (profondeurs MD). L'auteur avait deja vu des resultats
automatiques, les sommets et la zonation : l'interpretation n'est ni aveugle ni independante.
Convention (d'apres Homewood et al. 1992) : MFS = inversion retrogradation -> progradation (pic de GR) ;
TS = inversion inverse (sommet d'un sable propre, le GR remonte) ; SB = base franche de sable sur argile.
Sorties : outputs/assistant_<puits>.csv, outputs/s9c_controles.csv. N'ecrit jamais dans manual_*.csv.
"""
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from bloca import sequence  # noqa: E402

OUT = ROOT / "outputs"
F, M, W = "forte", "moyenne", "faible"
PICKS = {
    "15/9-F-12": [
        (3116.5, "MFS", F, "pic de GR le plus fort au-dessus du reservoir"),
        (3149.0, "MFS", F, "pic de GR avec facies offshore et replat vaseux"),
        (3150.5, "TS", F, "sommet du sable de chenal puis montee brutale du GR"),
        (3181.0, "MFS", M, "pic de GR entre deux corps sableux"),
        (3185.0, "TS", M, "sommet du chenal propre puis montee du GR"),
        (3208.0, "SB", M, "base franche de chenal sur shoreface et marais"),
        (3210.5, "MFS", W, "pic de GR mais facies marais : inondation peu marine"),
        (3219.5, "TS", M, "sommet de la barre d'embouchure puis marais"),
        (3282.5, "MFS", W, "pic de GR modeste sous la carotte"),
    ],
    "15/9-19A": [
        (3820.0, "MFS", M, "pic de GR au sommet du reservoir"),
        (3836.5, "MFS", M, "petit pic de GR avec facies offshore et pic de densite"),
        (3843.0, "TS", W, "GR minimal sous le facies offshore"),
        (3855.0, "MFS", W, "pic de GR avec densite forte : possible niveau cimente"),
        (3861.0, "TS", M, "sommet du sable le plus propre puis montee du GR"),
        (3875.5, "SB", M, "base du chenal le plus propre : chute du GR"),
        (3884.0, "MFS", W, "petit pic de GR a facies marais"),
        (3894.5, "MFS", W, "petit pic de GR dans une barre tidale"),
    ],
    "15/9-F-14": [
        (2988.5, "MFS", F, "pic de GR majeur au-dessus du reservoir"),
        (3029.5, "MFS", F, "pic de GR majeur"),
        (3031.0, "TS", M, "sommet de sable propre puis montee brutale du GR"),
        (3039.5, "MFS", F, "pic de GR avec facies offshore"),
        (3047.0, "TS", F, "sommet du chenal propre puis montee du GR"),
        (3088.0, "MFS", W, "pic de GR modeste dans la barre d'embouchure"),
        (3101.5, "TS", F, "sommet d'un chenal propre epais"),
        (3120.5, "SB", M, "base franche du chenal sur shoreface argileux"),
        (3126.0, "MFS", M, "pic de GR dans le shoreface inferieur"),
        (3132.5, "TS", M, "sommet de sable propre"),
        (3140.5, "SB", M, "base franche de sable propre"),
        (3145.0, "MFS", M, "pic de GR"),
        (3156.0, "TS", F, "sommet d'un sable propre epais"),
        (3171.5, "SB", M, "base franche de sable propre"),
        (3186.0, "MFS", M, "pic de GR"),
        (3213.0, "MFS", F, "pic de GR majeur sous la carotte"),
        (3327.0, "MFS", W, "pic de GR modeste"),
        (3392.5, "MFS", M, "pic de GR net"),
        (3452.0, "MFS", M, "pic de GR net"),
        (3481.0, "TS", F, "sommet d'un sable propre tres epais"),
        (3513.5, "SB", M, "base franche de ce sable"),
        (3527.0, "MFS", M, "pic de GR large"),
        (3682.0, "MFS", W, "pic de GR pres de la base : peut-etre une limite de formation"),
    ],
}


def chance(zlo, zhi, surfaces, tol, step=0.25):
    z = np.arange(zlo, zhi, step)
    return float((np.abs(z[:, None] - np.asarray(surfaces)[None, :]).min(axis=1) <= tol).mean()) if len(surfaces) else 0.0


auto = pd.read_csv(OUT / "s8_surfaces_candidates.csv")
con = sqlite3.connect(ROOT / "data/processed/bloc_a.db")
zones = pd.read_sql("SELECT * FROM zones_rms", con)
con.close()
rows = []
for well, picks in PICKS.items():
    d = pd.DataFrame(picks, columns=["depth", "kind", "confiance", "raison"])
    d.to_csv(OUT / f"assistant_{well.replace('/', '_').replace(' ', '')}.csv", index=False)
    lo, hi = d.depth.min(), d.depth.max()
    a = auto[(auto.well == well) & auto.depth.between(lo - 5, hi + 5)].reset_index(drop=True)
    for tol in (3.0, 5.0):
        for typed in (True, False):
            x = a if typed else a.assign(kind="X")
            y = d if typed else d.assign(kind="X")
            r = sequence.match_surfaces(x, y, tol_m=tol)
            rows.append({"puits": well, "contre": "S8 (type et position)" if typed else "S8 (position seule)",
                         "tol_m": tol, "n_reference": len(a), "n_assistant": len(d),
                         "part_assistant_retrouvee": r["recall"], "attendu_hasard": chance(lo, hi, a.depth.values, tol)})
        z = zones[zones.well == well]
        if len(z):
            b = np.sort(np.r_[z.top_md.values, z.base_md.values])
            b = b[np.r_[True, np.diff(b) > 1.0]]
            inz = d[d.depth.between(b.min() - tol, b.max() + tol)]
            if len(inz):
                hit = np.mean([np.abs(b - v).min() <= tol for v in inz.depth])
                rows.append({"puits": well, "contre": "limites de zones Equinor", "tol_m": tol, "n_reference": len(b),
                             "n_assistant": len(inz), "part_assistant_retrouvee": float(hit),
                             "attendu_hasard": chance(b.min(), b.max(), b, tol)})
R = pd.DataFrame(rows)
R.to_csv(OUT / "s9c_controles.csv", index=False)
print(R.round(2).to_string(index=False))
print("\nsurfaces par puits :", {w: len(p) for w, p in PICKS.items()},
      "| par confiance :", pd.Series([p[2] for v in PICKS.values() for p in v]).value_counts().to_dict())
