"""Paraséquences candidates (tous les puits sauf F-5) et panneau de corrélation proposé en TVDSS.

Paraséquence candidate = intervalle entre deux pics de GR successifs (surfaces d'inondation à fine échelle) dans
l'intervalle réservoir. Tendance : pente du GR lue vers le haut. Résultats AUTOMATIQUES, non validés.
Panneau : F-12, F-14, 15/9-19 A et F-4, aplani sur le toit du Hugin (sommet Equinor). Les traits d'union sont une
PROPOSITION de l'assistant. 15/9-F-5 est exclu : puits de contrôle de l'interprétation assistée.
"""
import sqlite3
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from bloca import sequence, volve_picks  # noqa: E402

OUT = ROOT / "outputs"
CONTROLE = "15/9-F-5"
con = sqlite3.connect(ROOT / "data/processed/bloc_a.db")
grid = pd.read_parquet(ROOT / "data/processed/volve_s8_grille.parquet", columns=["WELL", "DEPTH", "GR_N", "P_SAND"])
iv = pd.read_sql("SELECT * FROM intervalles_reservoir", con).set_index("well")
dev = pd.read_sql("SELECT well, md, tvdss FROM deviation", con)
dev["tvdss"] = dev["tvdss"].abs()
tops = pd.read_sql("SELECT well, md FROM picks WHERE surface = 'Hugin Fm. VOLVE Top' AND md IS NOT NULL", con)
gm = pd.read_sql('SELECT well, top, base, "class" AS cls FROM facies_reference WHERE type = \'GENETIC FACIES\'', con)
con.close()


def tvd(well, md):
    return volve_picks.tvd_from_points(np.asarray(md, float), dev[dev.well == well])


# ---------------------------------------------------------------- paraséquences
rows = []
for well, g in grid.groupby("WELL"):
    if well == CONTROLE or well not in iv.index:
        continue
    g = g[g.DEPTH.between(iv.loc[well, "top_m"], iv.loc[well, "base_m"])].sort_values("DEPTH")
    if len(g) < 40:
        continue
    gr = g.set_index("DEPTH")["GR_N"].dropna()
    pics = sequence.mfs_candidates(gr, min_spacing_m=5, prominence=0.35 * gr.std())["depth"].sort_values().values
    for n, (haut, bas) in enumerate(zip(pics[:-1], pics[1:]), start=1):
        s = gr.loc[haut:bas]
        if len(s) < 6:
            continue
        pente = np.polyfit(-s.index.values, s.values, 1)[0]  # variation du GR par metre vers le HAUT
        tendance = ("granocroissante (GR diminue vers le haut)" if pente < -0.2 else
                    "granodécroissante (GR augmente vers le haut)" if pente > 0.2 else "sans tendance nette")
        t = tvd(well, [haut, bas])
        rows.append({"puits": well, "n_depuis_le_haut": n, "toit_md_m": round(haut, 1), "base_md_m": round(bas, 1),
                     "toit_tvdss_m": round(t[0], 1), "base_tvdss_m": round(t[1], 1),
                     "epaisseur_md_m": round(bas - haut, 1), "epaisseur_verticale_m": round(t[1] - t[0], 1),
                     "gr_moyen": round(float(s.mean()), 1),
                     "p_sable_moyen": round(float(g.set_index("DEPTH").loc[haut:bas, "P_SAND"].mean()), 2),
                     "tendance": tendance})
PS = pd.DataFrame(rows)
PS.to_csv(OUT / "s9f_parasequences_candidates.csv", index=False)
print(f"paraséquences candidates : {len(PS)} sur {PS.puits.nunique()} puits")
print("épaisseur verticale médiane :", round(PS.epaisseur_verticale_m.median(), 1), "m | tendances :",
      PS.tendance.str.split(" ").str[0].value_counts().to_dict())

# ---------------------------------------------------------------- panneau de corrélation
WELLS = ["15/9-F-12", "15/9-F-14", "15/9-19A", "15/9-F-4"]
q = pd.read_parquet(ROOT / "data/processed/volve_qc.parquet", columns=["WELL", "DEPTH", "GR_N"])
COL = {"MFS": "#534AB7", "TS": "#1b9e77", "SB": "#D85A30"}
FC = {"OFFSHORE": "#7a7a7a", "MARSH": "#6b8e23", "TIDAL FLAT MUDDY": "#9c8a5a", "LOWER SHOREFACE": "#bfe3c0",
      "UPPER SHOREFACE": "#fff2a8", "TIDAL BAR": "#8fbbe0", "MOUTHBAR": "#c9a8e0", "TIDAL CHANNEL": "#ffb870",
      "TIDAL FLAT SANDY": "#e8d9a0"}
# unions proposées par l'assistant : profondeurs MD des surfaces de s9c, par puits
UNIONS = [("MFS au-dessus du réservoir", {"15/9-F-12": 3116.5, "15/9-F-14": 2988.5, "15/9-19A": 3820.0}),
          ("MFS à faciès offshore", {"15/9-F-12": 3149.0, "15/9-F-14": 3039.5, "15/9-19A": 3836.5})]
fig, axes = plt.subplots(1, len(WELLS), figsize=(13, 10), sharey=True)
pos = {}
YLIM = (-25, 135)
for ax, well in zip(axes, WELLS):
    datum = float(tvd(well, [tops.loc[tops.well == well, "md"].min()])[0])
    w = q[q.WELL == well].sort_values("DEPTH")
    y = tvd(well, w.DEPTH.values) - datum
    m = (y >= YLIM[0]) & (y <= YLIM[1])
    ax.plot(w.GR_N[m], y[m], color="k", lw=0.6)
    ax.set_xlim(0, 150)
    for r in gm[gm.well == well].itertuples():
        a, b = tvd(well, [r.top, r.base]) - datum
        ax.axhspan(a, b, xmin=0.86, xmax=1, color=FC.get(r.cls.replace("F-", ""), "#ddd"))
    f = OUT / "integree" / f"surfaces_{well.replace('/', '_').replace(' ', '')}.csv"
    if f.exists():
        for r in pd.read_csv(f).itertuples():
            yy = float(tvd(well, [r.depth])[0]) - datum
            if YLIM[0] <= yy <= YLIM[1]:
                ax.axhline(yy, color=COL[r.kind], lw=1.4 if r.confiance == "forte" else 0.8,
                           ls="--" if r.confiance == "faible" else "-")
                ax.text(3, yy - 0.5, r.kind, color=COL[r.kind], fontsize=7)
    ax.axhline(0, color="red", lw=2)
    ax.set_title(well + ("" if f.exists() else "\n(sans proposition)"), fontsize=10)
    ax.set_xlabel("GR normalisé")
    pos[well] = (ax, datum)
axes[0].set_ylim(YLIM[1], YLIM[0])
axes[0].set_ylabel("Profondeur verticale sous le toit du Hugin (m)")
fig.suptitle("Panneau de corrélation PROPOSÉ (non validé) — datum : toit du Hugin ; traits noirs pointillés : unions proposées", fontsize=11)
fig.tight_layout(rect=(0, 0.03, 1, 0.96))
fig.canvas.draw()
inv = fig.transFigure.inverted()
for style, (nom, pts) in zip((":", "--"), UNIONS):
    recales = {}
    for well, z in pts.items():
        s = pd.read_csv(OUT / "integree" / f"surfaces_{well.replace('/', '_').replace(' ', '')}.csv")
        s = s[s.kind == "MFS"]
        recales[well] = float(s.depth.iloc[(s.depth - z).abs().argmin()])
    if any(abs(recales[w] - z) > 3 for w, z in pts.items()):
        print(nom, ": pas de MFS integree correspondante dans un puits, union non tracee")
        continue
    pts = recales
    print(nom, "-> ecarts au recalage (m) :", {w: round(abs(v - dict(UNIONS)[nom][w]), 1) for w, v in pts.items()})
    xy = []
    for well in WELLS:
        if well not in pts:
            continue
        ax, datum = pos[well]
        yy = float(tvd(well, [pts[well]])[0]) - datum
        xy.append((inv.transform(ax.transData.transform((0, yy))), inv.transform(ax.transData.transform((150, yy)))))
    for (_, droite), (gauche, _) in zip(xy[:-1], xy[1:]):
        fig.add_artist(plt.Line2D([droite[0], gauche[0]], [droite[1], gauche[1]], color="k", ls=style, lw=1.3,
                                  transform=fig.transFigure))
fig.text(0.5, 0.012, "Union en tirets : MFS à faciès offshore (GM09). "
         "Bande colorée à droite : faciès GM09. 15/9-F-5 exclu (contrôle).", ha="center", fontsize=8)
fig.savefig(OUT / "s9f_panneau_correlation.png", dpi=130)
print("panneau : outputs/s9f_panneau_correlation.png")
