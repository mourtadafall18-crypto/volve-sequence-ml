"""S9g - Propositions de surfaces par REGLES (les criteres de lecture de l'assistant, codes), pour tous les puits.

Regles sur le gamma ray lisse (mediane 1,5 m), profondeurs MD, lecture de bas en haut :
  MFS : pic de GR proeminent ;
  TS  : sommet d'un sable propre, le GR monte nettement au-dessus ;
Seuils relatifs a la variabilite du GR de chaque puits.
  SB  : base franche d'un sable propre epais pose sur un niveau argileux.
Les seuils sont cales sur les 40 lectures visuelles de F-12, F-14 et 15/9-19 A (validation en laissant un puits de cote).
Ce calage mesure la ressemblance avec la lecture de l'ASSISTANT, pas la justesse geologique.
15/9-F-5 est exclu (puits de controle) ; 15/9-F-11 n'a pas de diagraphie dans le reservoir.
Sorties : outputs/algorithme/ (propositions, planches, calage) et outputs/revue_algorithme/ (fiches a remplir).
"""
import itertools
import sqlite3
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import find_peaks

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from bloca import sequence, volve_picks  # noqa: E402

OUT = ROOT / "outputs"
ALG, REV = OUT / "algorithme", OUT / "revue_algorithme"
ALG.mkdir(exist_ok=True)
REV.mkdir(exist_ok=True)
EXCLUS = {"15/9-F-5": "puits de controle", "15/9-F-11": "pas de diagraphie dans le reservoir"}
STEP = 0.25
REF = ["15/9-F-12", "15/9-F-14", "15/9-19A"]
# Controle visuel des planches (30/11/2026) : regles en echec (argile tres radioactive qui ecrase les contrastes du sable)
PEU_FIABLES = {"15/9-F-1", "15/9-F-10", "15/9-F-15", "15/9-F-15 B", "15/9-F-15 C", "15/9-19 S&SR"}

q = pd.read_parquet(ROOT / "data/processed/volve_qc.parquet", columns=["WELL", "DEPTH", "GR_N", "RHOB", "NPHI"])
con = sqlite3.connect(ROOT / "data/processed/bloc_a.db")
iv = pd.read_sql("SELECT * FROM intervalles_reservoir", con).set_index("well")
dev = pd.read_sql("SELECT well, md, tvdss FROM deviation", con)
dev["tvdss"] = dev["tvdss"].abs()
gm = pd.read_sql('SELECT well, top, base, "class" AS cls FROM facies_reference WHERE type = \'GENETIC FACIES\'', con)
con.close()
tag = lambda w: w.replace("/", "_").replace(" ", "")  # noqa: E731


def courbe(well):
    z0, z1 = iv.loc[well, "top_m"] - 15, iv.loc[well, "base_m"] + 15
    w = q[(q.WELL == well) & q.DEPTH.between(z0, z1)].dropna(subset=["GR_N"]).sort_values("DEPTH")
    z = np.arange(w.DEPTH.min(), w.DEPTH.max(), STEP)
    gr = pd.Series(np.interp(z, w.DEPTH, w.GR_N), index=z)
    return gr.rolling(int(1.5 / STEP) | 1, center=True, min_periods=1).median()


def proposer(gr: pd.Series, p: dict) -> pd.DataFrame:
    z, g = gr.index.values, gr.values
    # seuils RELATIFS a la variabilite du puits (un sable tres propre et plat a des contrastes faibles)
    e = max(float(np.subtract(*np.percentile(g, [75, 25]))) / 1.35, 3.0)
    p = dict(p, prom=p["prom"] * e, saut=p["saut"] * e, propre=float(np.quantile(g, p["propre"])),
             argile=float(np.quantile(g, p["argile"])))
    out = []
    # MFS : pics
    idx, prop = find_peaks(g, prominence=p["prom"], distance=int(4 / STEP))
    for i, pr in zip(idx, prop["prominences"]):
        conf = "forte" if pr >= 2 * e and g[i] >= 65 else "moyenne" if pr >= 1.2 * e else "faible"
        out.append((z[i], "MFS", conf, f"pic de GR a {g[i]:.0f} API (proeminence {pr:.0f})", pr))
    # TS et SB : sauts francs entre fenetres de part et d'autre
    n = int(2.5 / STEP)
    au_dessus = pd.Series(g).rolling(n).mean().shift(1).values          # moins profond
    en_dessous = pd.Series(g[::-1]).rolling(n).mean().values[::-1]      # plus profond, point inclus
    saut = au_dessus - en_dessous                                       # > 0 : le GR monte vers le haut
    saut = np.nan_to_num(saut)
    for sens, kind in ((1, "TS"), (-1, "SB")):
        idx, _ = find_peaks(sens * saut, height=p["saut"], distance=int(4 / STEP))
        for i in idx:
            k = int(p["epais"] / STEP)
            sable = g[i:i + k] if kind == "TS" else g[max(0, i - k):i]     # TS : sable dessous ; SB : sable dessus
            autre = g[max(0, i - n):i] if kind == "TS" else g[i:i + n]
            if len(sable) < k // 2 or len(autre) < 2 or np.median(sable) > p["propre"]:
                continue
            if kind == "SB" and autre.max() < p["argile"]:
                continue
            a = abs(saut[i])
            conf = "forte" if a >= 2 * e and np.median(sable) < 20 else "moyenne" if a >= 1.4 * e else "faible"
            txt = (f"sommet d'un sable propre (GR median {np.median(sable):.0f}), montee de {a:.0f} API" if kind == "TS"
                   else f"base franche d'un sable propre (GR median {np.median(sable):.0f}), chute de {a:.0f} API")
            out.append((z[i], kind, conf, txt, a))
    d = pd.DataFrame(out, columns=["depth", "kind", "confiance", "raison", "force"])
    return d.sort_values("depth").reset_index(drop=True)


def accord(auto, ref, tol=2.0):
    r = sequence.match_surfaces(auto.reset_index(drop=True), ref.reset_index(drop=True), tol_m=tol)
    return r["matched"], len(auto), len(ref)


refs = {w: pd.read_csv(OUT / f"assistant_{tag(w)}.csv") for w in REF}
courbes = {w: courbe(w) for w in REF}
grille = [dict(prom=a, saut=b, propre=c, argile=d, epais=e) for a, b, c, d, e in
          itertools.product([0.6, 0.9, 1.3, 1.7], [0.8, 1.1, 1.5], [0.35, 0.5], [0.65, 0.8], [3, 5])]


def score(p, wells):
    m = na = nr = 0
    for w in wells:
        zmin, zmax = refs[w].depth.min() - 3, refs[w].depth.max() + 3
        a = proposer(courbes[w], p)
        a = a[a.depth.between(zmin, zmax)]
        x, y, z = accord(a, refs[w])
        m, na, nr = m + x, na + y, nr + z
    prec, rap = m / max(na, 1), m / max(nr, 1)
    return 2 * prec * rap / max(prec + rap, 1e-9), prec, rap


table = {i: {w: score(p, [w]) for w in REF} for i, p in enumerate(grille)}
cal = []
for w in REF:
    autres = [x for x in REF if x != w]
    best = max(range(len(grille)), key=lambda i: score(grille[i], autres)[0])
    f1, prec, rap = table[best][w]
    cal.append({"puits_laisse_de_cote": w, "precision": prec, "rappel": rap, "F1": f1})
CAL = pd.DataFrame(cal)
CAL.to_csv(ALG / "calage_un_puits_de_cote.csv", index=False)
best = max(grille, key=lambda p: score(p, REF)[0])
f1, prec, rap = score(best, REF)
print("accord avec la lecture de l'assistant, puits laisse de cote (type identique, 2 m) :")
print(CAL.round(2).to_string(index=False))
print(f"seuils retenus : {best} | sur les 3 puits de calage : precision {prec:.2f}, rappel {rap:.2f} (optimiste)")

# ------------------------------------------------------------------ application et planches
C = {"MFS": "#534AB7", "TS": "#1b9e77", "SB": "#D85A30"}
resume = []
for well in sorted(iv.index):
    if well in EXCLUS:
        continue
    gr = courbe(well)
    d = proposer(gr, best)
    for i, r in d.iterrows():                                           # appui des faciès : MFS dans un offshore
        f = gm[(gm.well == well) & (gm.top - 1 <= r.depth) & (gm.base + 1 >= r.depth)]
        if r.kind == "MFS" and f.cls.str.contains("OFFSHORE").any():
            d.loc[i, "confiance"] = "forte"
            d.loc[i, "raison"] += " ; facies offshore (GM09)"
    d["depth"] = d.depth.round(1)
    avis = "" if not bool(iv.loc[well, "a_valider"]) else "intervalle reservoir A VALIDER (aucun toit Hugin pointe)"
    if well in PEU_FIABLES:
        avis = ("REGLES EN ECHEC, a interpreter a la main. " + avis).strip()
        d["confiance"] = "faible"
    d[["depth", "kind", "confiance", "raison"]].to_csv(ALG / f"propositions_{tag(well)}.csv", index=False)
    fiche = REV / f"revue_{tag(well)}.csv"
    if not fiche.exists() and well not in REF:   # F-12, F-14, 19A : la lecture visuelle (outputs/revue) fait foi
        pts = dev[dev.well == well]
        pd.DataFrame({"id": np.arange(1, len(d) + 1), "profondeur_md": d.depth,
                      "tvdss": volve_picks.tvd_from_points(d.depth.values, pts).round(1), "type": d.kind,
                      "confiance": d.confiance, "raison_assistant": d.raison, "decision": "", "profondeur_geologue": "",
                      "type_geologue": "", "commentaire": ""}).to_csv(fiche, sep=";", decimal=",", index=False,
                                                                      encoding="utf-8-sig")
    raw = q[(q.WELL == well) & q.DEPTH.between(gr.index.min(), gr.index.max())].sort_values("DEPTH")
    L = gr.index.max() - gr.index.min()
    n = max(1, int(np.ceil(L / 300)))
    edges = np.linspace(gr.index.min(), gr.index.max(), n + 1)
    fig, axes = plt.subplots(1, n, figsize=(4.2 * n, 12), squeeze=False)
    for ax, a, b in zip(axes[0], edges[:-1], edges[1:]):
        s = raw[raw.DEPTH.between(a, b)]
        ax.plot(s.GR_N, s.DEPTH, "k", lw=0.5)
        ax.set_xlim(0, 150)
        ax.set_ylim(b, a)
        for r in d[d.depth.between(a, b)].itertuples():
            ax.axhline(r.depth, color=C[r.kind], lw=1.6 if r.confiance == "forte" else 0.9,
                       ls="--" if r.confiance == "faible" else "-")
            ax.text(149, r.depth, f"{r.kind} {r.depth:.1f}", ha="right", va="bottom", fontsize=6, color=C[r.kind])
        ax.set_xlabel("GR normalise")
    fig.suptitle(f"{well} - propositions par regles (non validees) {avis}", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(ALG / f"planche_{tag(well)}.png", dpi=90)
    plt.close(fig)
    k = d.kind.value_counts()
    resume.append({"puits": well, "intervalle_md_m": round(L, 0), "MFS": int(k.get("MFS", 0)), "TS": int(k.get("TS", 0)),
                   "SB": int(k.get("SB", 0)), "forte": int((d.confiance == "forte").sum()), "total": len(d),
                   "lecture_visuelle_aussi": "oui" if well in REF else "", "avertissement": avis})
R = pd.DataFrame(resume)
R.to_csv(ALG / "resume_par_puits.csv", index=False)
print()
print(R.drop(columns=["avertissement"]).to_string(index=False))
print(f"\n{len(R)} puits, {R.total.sum()} propositions, dont {R.forte.sum()} de confiance forte")
