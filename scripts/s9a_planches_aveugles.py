"""S9a - Planches A L'AVEUGLE pour l'interpretation manuelle (aucune surface automatique, ni INPEFA, ni tendance).

Contenu : GR (normalise), RHOB/NPHI, resistivite, faciès genetiques GM09 (quand ils existent), grille de profondeur
tous les 10 m (traits fins) et 50 m (traits epais). Intervalle = intervalle reservoir de S8 +/- 20 m.
Cree aussi un gabarit outputs/manual_<puits>.csv (en-tete seulement) pour chaque puits, sans ecraser l'existant.

Marche a suivre : interpreter SB / TS / MFS sur au moins 3 puits, ecrire les profondeurs (MD) dans le CSV, puis lancer
scripts/s9b_validation.py. Ne PAS ouvrir outputs/s8_planche_*.png ni s8_surfaces_*.csv avant d'avoir termine.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
WELLS = ["15/9-F-12", "15/9-F-14", "15/9-19A", "15/9-F-4", "15/9-F-5"]   # puits avec carotte et intervalle < 600 m

q = pd.read_parquet(ROOT / "data/processed/volve_qc.parquet")
iv = pd.read_csv(OUT / "s8_intervalles_reservoir.csv").set_index("well")


def read_fac(path):
    t = pd.read_excel(path)
    t.columns = [c.strip("* ").strip() for c in t.columns]
    return t.rename(columns={"Top Depth (meters)": "top", "Base Depth (meters)": "base", "Litho Class": "cls", "Litho Crv Type": "type"})


core = {}
for f in (ROOT / "data/raw/volve").glob("*/*Facies.xlsx"):
    t = read_fac(f)
    t = t[t["type"] == "GENETIC FACIES"]
    if len(t):
        core[f.parent.name.replace("_", "/", 1)] = t
names = sorted({c.replace("F-", "") for t in core.values() for c in t["cls"]})
cmap = ListedColormap(plt.cm.Set3.colors[:len(names)])

for well in WELLS:
    w = q[q["WELL"] == well].sort_values("DEPTH")
    if w.empty or well not in iv.index:
        print(well, "indisponible"); continue
    z0, z1 = iv.loc[well, "top_m"] - 50, iv.loc[well, "base_m"] + 50   # marge large : les sommets ne sont pas dessines
    w = w[(w["DEPTH"] >= z0) & (w["DEPTH"] <= z1)]
    h = max(14, (z1 - z0) / 12)
    fig, ax = plt.subplots(1, 5, figsize=(11, min(h, 60)), sharey=True, gridspec_kw={"width_ratios": [2.2, 2, 2, 0.9, 0.2]})
    ax[0].plot(w["GR_N"], w["DEPTH"], "k", lw=0.6); ax[0].set_title("GR (norm.)", fontsize=9)
    ax[1].plot(w["RHOB"], w["DEPTH"], "r", lw=0.6); ax[1].set_xlim(1.95, 2.95)
    a2 = ax[1].twiny(); a2.plot(w["NPHI"], w["DEPTH"], "b", lw=0.6); a2.set_xlim(0.45, -0.15)
    ax[1].set_title("RHOB (rouge)   NPHI (bleu)", fontsize=9, pad=24)
    ax[2].plot(np.log10(w["RDEP"].clip(lower=0.05)), w["DEPTH"], "g", lw=0.6); ax[2].set_title("log10 RDEP", fontsize=9)
    if well in core:
        for r in core[well].itertuples():
            k = names.index(r.cls.replace("F-", ""))
            ax[3].axhspan(r.top, r.base, color=cmap(k), alpha=0.9)
            ax[3].text(0.5, (r.top + r.base) / 2, r.cls.replace("F-", "").title(), ha="center", va="center", fontsize=6)
    ax[3].set_xticks([]); ax[3].set_title("Facies gen. (GM09)", fontsize=9)
    ax[4].axis("off")
    for a in ax[:4]:
        a.set_ylim(z1, z0)
        for z in np.arange(np.ceil(z0 / 10) * 10, z1, 10):
            a.axhline(z, color="0.8" if z % 50 else "0.4", lw=0.4 if z % 50 else 0.8, zorder=0)
    ax[0].set_yticks(np.arange(np.ceil(z0 / 50) * 50, z1, 50))
    ax[0].set_ylabel("Profondeur MD (m)")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.suptitle(f"{well} - planche a l'aveugle ({z0:.0f}-{z1:.0f} m MD)", fontsize=11, y=0.995)
    tag = well.replace("/", "_").replace(" ", "")
    fig.savefig(OUT / f"s9_planche_aveugle_{tag}.png", dpi=95)
    plt.close(fig)
    tpl = OUT / f"manual_{tag}.csv"
    if not tpl.exists():
        tpl.write_text("depth,kind\n", encoding="utf8")
    print(well, f"{z0:.0f}-{z1:.0f} m ->", tpl.name, flush=True)
print("FIN")
