"""S3-S4 : QC, normalisation du GR et exploration des puits Volve presents dans la base.
Relancer a chaque nouveau puits (apres s1_s2_inventaire_et_base.py).

Sorties : data/processed/volve_qc.parquet, outputs/s3_qc_resume.csv, outputs/s4_*.png
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from bloca import database, qc  # noqa: E402

OUT = ROOT / "outputs"
con = database.connect(ROOT / "data/processed/bloc_a.db")
raw = {w: database.read_well(con, w) for w in database.list_wells(con)}
need = {"GR", "RHOB", "NPHI", "RDEP"}
raw = {w: d for w, d in raw.items() if need.issubset(d.columns)}

# --- S3 : QC par puits -----------------------------------------------------
clean, rows = {}, []
for w, d in raw.items():
    c = qc.run_qc(d)
    clean[w] = c
    miss = qc.missing_report(c[[k for k in ("GR", "RHOB", "NPHI", "RDEP", "DTC", "CALI", "PEF") if k in c]])
    rows.append({"well": w, "top_m": d.index.min(), "base_m": d.index.max(), "n": len(d),
                 "washout_pct": round(float(c["WASHOUT"].mean() * 100), 1) if "CALI" in c else np.nan,
                 **{f"miss_{k}": v for k, v in miss.items()}})
resume = pd.DataFrame(rows)
resume.to_csv(OUT / "s3_qc_resume.csv", index=False)
print(resume.round(1).to_string(index=False))

# Puits de reference pour le GR : le plus long intervalle avec GR complet
# On ne garde que l'intervalle reservoir/profond (>= Z_MIN m MD) : RHOB et NPHI n'existent
# que dans la partie basse, et normaliser sur des intervalles differents fausserait le GR.
Z_MIN = 2700.0
clean = {w: d[d.index >= Z_MIN] for w, d in clean.items() if (d.index >= Z_MIN).any()}
ref = max(clean, key=lambda w: clean[w]["GR"].notna().sum())
normed = qc.normalize_gr(clean, ref)
print(f"\nPuits de reference GR : {ref}")
allw = pd.concat({w: d for w, d in normed.items()}, names=["WELL", "DEPTH"]).reset_index()
allw.to_parquet(ROOT / "data/processed/volve_qc.parquet")

# --- S4 : exploration ------------------------------------------------------
wells = list(normed)
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
for w in wells:
    ax[0].hist(clean[w]["GR"].dropna(), bins=60, histtype="step", density=True, label=w)
    ax[1].hist(normed[w]["GR_N"].dropna(), bins=60, histtype="step", density=True)
ax[0].set_title("GR brut"); ax[1].set_title(f"GR normalise (ref {ref})")
ax[0].legend(fontsize=6); fig.tight_layout(); fig.savefig(OUT / "s4_gr_avant_apres.png", dpi=130); plt.close(fig)

d = allw[~allw["WASHOUT"].fillna(False)]
d = d.iloc[::10]
fig, ax = plt.subplots(1, 3, figsize=(15, 4.5))
for w, g in d.groupby("WELL"):
    ax[0].scatter(g["NPHI"], g["RHOB"], s=1, label=w)
    ax[1].scatter(g["GR_N"], np.log10(g["RDEP"].clip(lower=0.05)), s=1)
    ax[2].scatter(g["GR_N"], g["RHOB"], s=1)
ax[0].set_xlim(-0.05, 0.6); ax[0].set_ylim(3.0, 1.8); ax[0].set_xlabel("NPHI"); ax[0].set_ylabel("RHOB")
ax[1].set_xlabel("GR_N"); ax[1].set_ylabel("log10 RDEP"); ax[2].set_xlabel("GR_N"); ax[2].set_ylabel("RHOB")
ax[0].legend(markerscale=6, fontsize=6); fig.tight_layout(); fig.savefig(OUT / "s4_crossplots.png", dpi=130); plt.close(fig)

cols = [c for c in ("GR_N", "RHOB", "NPHI", "RDEP", "DTC", "PEF") if c in allw]
corr = allw[cols].corr(method="spearman").round(2)
corr.to_csv(OUT / "s4_correlations.csv")
print("\nCorrelations (Spearman) :\n", corr)
