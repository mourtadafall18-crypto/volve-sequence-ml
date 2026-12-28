"""S7 - Electrofacies (K-means, hierarchique) sur les 20 puits Volve, compares aux faciès supervises (S6)
et aux faciès genetiques de carotte.

Sorties : data/processed/volve_ef.parquet, outputs/s7_*.csv|png
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from bloca import electrofacies as ef  # noqa: E402

OUT = ROOT / "outputs"
FEATS = ["GR_N", "RHOB", "NPHI", "LOG_RDEP"]
rng_seed = 42

v = pd.read_parquet(ROOT / "data/processed/volve_facies.parquet")
d = v[v["FACIES6"].notna()].copy().reset_index(drop=True)
print(f"{len(d):,} echantillons, {d['WELL'].nunique()} puits, variables : {FEATS}")

# ---- faciès genetiques de carotte (noms complets) par profondeur
def read_fac(path):
    t = pd.read_excel(path)
    t.columns = [c.strip("* ").strip() for c in t.columns]
    return t.rename(columns={"Top Depth (meters)": "top", "Base Depth (meters)": "base", "Litho Class": "cls", "Litho Crv Type": "type"})

d["GEN"] = None
for f in sorted((ROOT / "data/raw/volve").glob("*/*Facies.xlsx")):
    t = read_fac(f)
    t = t[t["type"] == "GENETIC FACIES"]
    m = d["WELL"] == f.parent.name.replace("_", "/", 1)
    for r in t.itertuples():
        d.loc[m & (d["DEPTH"] >= r.top) & (d["DEPTH"] < r.base), "GEN"] = r.cls.replace("F-", "")

# ---- choix de k
ks = ef.choose_k(d, FEATS, k_range=range(3, 10))
ks.to_csv(OUT / "s7_choix_k.csv", index=False)
print(ks.round(3).to_string(index=False))
K = int(ks.loc[ks["silhouette"].idxmax(), "k"])
# Si la silhouette favorise k=3 (trop grossier pour un cadre sequentiel), on prend le meilleur k >= 5.
K_SEQ = int(ks[ks["k"] >= 5].sort_values("silhouette", ascending=False).iloc[0]["k"])
print(f"k au pic de silhouette = {K} ; meilleur k>=5 = {K_SEQ} (retenu pour l'interpretation)")
K_USE = K_SEQ

d["EF_KM"] = ef.kmeans_electrofacies(d, FEATS, K_USE).values
d["EF_HC"] = ef.hierarchical_electrofacies(d, FEATS, K_USE).values

# stabilite : K-means avec une autre graine
alt = ef.kmeans_electrofacies(d, FEATS, K_USE, seed=7).values
print(f"stabilite K-means (ARI graine 42 vs 7) : {adjusted_rand_score(d['EF_KM'], alt):.3f}")
print(f"accord K-means / hierarchique (ARI) : {adjusted_rand_score(d['EF_KM'], d['EF_HC']):.3f}")

# ---- description des groupes
desc = ef.describe_clusters(d, d["EF_KM"], FEATS + ["DTC", "PEF"])
desc["P_SAND"] = d.groupby("EF_KM")["P_SAND"].mean().round(2)
desc["%"] = (desc["n"] / desc["n"].sum() * 100).round(1)


def propose(r):
    gr, rho, nphi = r["GR_N"], r["RHOB"], r["NPHI"]
    if rho >= 2.55 and r["LOG_RDEP"] > 1.2:
        return "niveau dur / cimente (RHOB eleve, resistif)"
    if gr < 40 and rho > 2.3:
        return "gres propre"
    if gr < 70 and nphi < 0.20:
        return "gres argileux / silteux"
    if gr >= 70 and rho >= 2.45:
        return "argile compacte / marne"
    return "argile / shale"


desc["interpretation_proposee"] = desc.apply(propose, axis=1)
desc.to_csv(OUT / "s7_groupes_interpretes.csv")
print("\nGroupes K-means (moyennes) :\n", desc.to_string())

# ---- comparaison avec les faciès supervises et la carotte
ct_sup = pd.crosstab(d["EF_KM"], d["FACIES6"])
ct_sup.to_csv(OUT / "s7_croisement_faciès_supervises.csv")
print(f"\nARI electrofacies vs FACIES6 (S6)  : {adjusted_rand_score(d['FACIES6'], d['EF_KM']):.3f}")
print(f"NMI electrofacies vs FACIES6 (S6)  : {normalized_mutual_info_score(d['FACIES6'], d['EF_KM']):.3f}")
c = d.dropna(subset=["GEN"])
ct_gen = pd.crosstab(c["EF_KM"], c["GEN"])
ct_gen_pct = (ct_gen.div(ct_gen.sum(axis=1), axis=0) * 100).round(0)
ct_gen.to_csv(OUT / "s7_croisement_faciès_genetiques.csv")
print(f"\nvs faciès genetiques de carotte ({len(c):,} echantillons) : "
      f"ARI {adjusted_rand_score(c['GEN'], c['EF_KM']):.3f} | NMI {normalized_mutual_info_score(c['GEN'], c['EF_KM']):.3f}")
print("% de chaque faciès genetique par groupe (lignes = groupes) :\n", ct_gen_pct.to_string())
print("\nrappel : la carotte est a 95 % sableuse ; l'ARI contre 9 faciès genetiques reste faible par construction "
      "(un electrofaciès decrit les logs, pas l'environnement de depot).")

# ---- par puits : composition en groupes
comp = d.groupby("WELL")["EF_KM"].value_counts(normalize=True).unstack().fillna(0).round(2)
comp.to_csv(OUT / "s7_composition_par_puits.csv")

d.to_parquet(ROOT / "data/processed/volve_ef.parquet")

# ---- figures
fig, ax = plt.subplots(figsize=(7.5, 4))
z = (desc[FEATS] - desc[FEATS].mean()) / desc[FEATS].std()
im = ax.imshow(z.T.values, cmap="RdBu_r", aspect="auto", vmin=-2, vmax=2)
ax.set_xticks(range(len(desc))); ax.set_xticklabels([f"EF{i}" for i in desc.index])
ax.set_yticks(range(len(FEATS))); ax.set_yticklabels(FEATS)
for i in range(len(FEATS)):
    for j in range(len(desc)):
        ax.text(j, i, f"{desc[FEATS[i]].iloc[j]:.2f}", ha="center", va="center", fontsize=7)
ax.set_title("Moyennes par electrofaciès (couleur : ecart standardise)")
fig.colorbar(im, ax=ax, shrink=0.8); fig.tight_layout(); fig.savefig(OUT / "s7_groupes_heatmap.png", dpi=130); plt.close(fig)

cols = plt.cm.tab10.colors
cm_ef = ListedColormap(cols[:K_USE])
sup_names = ["CARB", "MARL", "OTHER", "SAND", "SHALE", "SILT"]
cm_sup = ListedColormap(["#8c564b", "#bcbd22", "#7f7f7f", "#ffcc33", "#6b8e23", "#e6a05b"])
gen_names = sorted(c["GEN"].unique())
cm_gen = ListedColormap(plt.cm.Set2.colors[:len(gen_names)])


def strip(ax, z, codes, cmap, vmax, title):
    ax.imshow(codes[:, None], aspect="auto", cmap=cmap, vmin=0, vmax=vmax,
              extent=[0, 1, z.max(), z.min()], interpolation="nearest")
    ax.set_xticks([]); ax.set_title(title, fontsize=8)


for well in ["15/9-19A", "15/9-F-14", "15/9-F-4"]:
    w = d[d["WELL"] == well].sort_values("DEPTH")
    if w.empty:
        continue
    z0 = w["DEPTH"].values
    fig, axs = plt.subplots(1, 6, figsize=(12, 9), sharey=True,
                            gridspec_kw={"width_ratios": [2, 2, 2, 0.8, 0.8, 0.8]})
    axs[0].plot(w["GR_N"], z0, "k", lw=0.5); axs[0].set_title("GR_N", fontsize=8)
    axs[1].plot(w["RHOB"], z0, "r", lw=0.5); axs[1].set_title("RHOB (rouge) / NPHI (bleu)", fontsize=8)
    a2 = axs[1].twiny(); a2.plot(w["NPHI"], z0, "b", lw=0.5); a2.set_xlim(0.6, -0.05)
    axs[2].plot(w["LOG_RDEP"], z0, "g", lw=0.5); axs[2].set_title("log10 RDEP", fontsize=8)
    strip(axs[3], z0, w["EF_KM"].values, cm_ef, K_USE - 1, "EF K-means")
    strip(axs[4], z0, np.searchsorted(sup_names, w["FACIES6"].values), cm_sup, 5, "FACIES6 (S6)")
    g = w["GEN"].map({n: i for i, n in enumerate(gen_names)})
    gz = np.where(g.notna(), g, np.nan)
    axs[5].imshow(np.ma.masked_invalid(gz)[:, None], aspect="auto", cmap=cm_gen, vmin=0, vmax=len(gen_names) - 1,
                  extent=[0, 1, z0.max(), z0.min()], interpolation="nearest")
    axs[5].set_xticks([]); axs[5].set_title("Carotte", fontsize=8)
    axs[0].invert_yaxis()
    fig.suptitle(f"{well} - electrofaciès (K={K_USE}), faciès supervises et carotte", fontsize=10)
    fig.tight_layout(); fig.savefig(OUT / f"s7_planche_{well.replace('/', '_').replace(' ', '')}.png", dpi=110); plt.close(fig)
print("\nlegende carotte :", dict(enumerate(gen_names)))
print("FIN", flush=True)
