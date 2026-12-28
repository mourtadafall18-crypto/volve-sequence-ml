"""S8 - Paraséquences, surfaces séquentielles candidates et cortèges proposés (GR_N), puits par puits.

TOUT CE QUI SORT ICI EST CANDIDAT : la revue manuelle (S9) tranche. Rien n'est une interprétation.

Intervalle analysé par puits : outputs/s8_intervalles_reservoir.csv (scripts/s8a, règle explicite, à valider en S9), + 20 m de marge.
Profondeurs en MD (les puits F-* sont devies : l'epaisseur et la correlation entre puits demandent le TVD, voir S9).
Sorties : outputs/s8_*.csv, outputs/s8_planche_*.png, data/processed/volve_s8_grille.parquet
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
from bloca import plots, sequence  # noqa: E402

OUT = ROOT / "outputs"
STEP = 0.5          # pas de la grille (m)
PAD = 20.0          # marge autour de l'intervalle sableux (m)
MIN_LEN = 40.0      # intervalle minimal analysable (m)

qc = pd.read_parquet(ROOT / "data/processed/volve_qc.parquet", columns=["WELL", "DEPTH", "GR_N"])
fac = pd.read_parquet(ROOT / "data/processed/volve_ef.parquet", columns=["WELL", "DEPTH", "P_SAND", "FACIES6", "EF_KM", "GEN"])


IV = pd.read_csv(OUT / "s8_intervalles_reservoir.csv").set_index("well")


def grid(df, col, how="mean"):
    s = df.assign(Z=(df["DEPTH"] / STEP).round() * STEP).groupby("Z")[col].agg(how)
    return s


def longest_run(mask: pd.Series, max_gap: int = 40):
    """Plus long intervalle de True, en comblant les trous <= max_gap echantillons."""
    m = mask.fillna(False).astype(int).values.copy()
    i = 0
    while i < len(m):
        if m[i] == 0:
            j = i
            while j < len(m) and m[j] == 0:
                j += 1
            if 0 < i and j < len(m) and (j - i) <= max_gap:
                m[i:j] = 1
            i = j
        else:
            i += 1
    best, start = (0, 0), None
    for k, x in enumerate(list(m) + [0]):
        if x and start is None:
            start = k
        if not x and start is not None:
            if k - start > best[1] - best[0]:
                best = (start, k)
            start = None
    return best


rows_s, rows_t, rows_sum, grids, rows_raw = [], [], [], [], []
for well, q in qc.groupby("WELL"):
    f = fac[fac["WELL"] == well]
    if f.empty or q["GR_N"].notna().sum() < 200:
        continue
    gr = grid(q, "GR_N")
    full = pd.Series(np.nan, index=np.arange(gr.index.min(), gr.index.max() + STEP, STEP))
    full.loc[gr.index] = gr.values
    full = full.interpolate(limit=20, limit_area="inside")           # trous <= 10 m
    ps = grid(f, "P_SAND").reindex(full.index)
    if well not in IV.index:
        print(f"{well}: pas d'intervalle reservoir, ignore")
        continue
    z0, z1 = IV.loc[well, "top_m"] - PAD, IV.loc[well, "base_m"] + PAD
    seg = full.loc[z0:z1].dropna()
    # le GR doit etre continu sur l'intervalle (on garde le plus long bloc sans NaN)
    L = seg.index.max() - seg.index.min()
    if L < MIN_LEN:
        continue
    n_bk = int(np.clip(L / 50, 3, 15))
    top_mfs = int(np.clip(L / 80, 2, 8))
    raw = sequence.candidate_surfaces(seg, top_mfs=top_mfs, n_bkps=n_bk)
    surf = sequence.refine_surfaces(raw, min_gap_m=5.0, min_conf=0.25, enforce_cycle=False)   # voir s8b
    rows_raw.append(raw.assign(well=well))
    tr = sequence.systems_tracts(surf)
    d = pd.DataFrame({"GR_N": seg})
    d["TREND"] = sequence.trend(seg)
    d["INPEFA"] = sequence.inpefa(seg)
    fz = f.assign(Z=(f["DEPTH"] / STEP).round() * STEP).drop_duplicates("Z").set_index("Z")
    d["FACIES6"] = fz["FACIES6"].reindex(d.index, method="nearest", tolerance=1.0)
    d["P_SAND"] = ps.reindex(d.index)
    d["WELL"] = well
    surf.insert(0, "well", well)
    tr.insert(0, "well", well)
    # P(sable) moyenne par cortege propose
    if len(tr):
        tr["P_SAND_moy"] = [round(float(d.loc[t.depth_top:t.depth_base, "P_SAND"].mean()), 2) for t in tr.itertuples()]
        tr["epaisseur_m"] = (tr["depth_base"] - tr["depth_top"]).round(1)
        d["CORTEGES"] = None
    rows_s.append(surf)
    rows_t.append(tr)
    k = surf["kind"].value_counts()
    rows_sum.append({"well": well, "top_m": round(seg.index.min(), 1), "base_m": round(seg.index.max(), 1),
                     "longueur_m": round(L, 1), "n_SB": int(k.get("SB", 0)), "n_TS": int(k.get("TS", 0)),
                     "n_MFS": int(k.get("MFS", 0))})
    grids.append(d.reset_index().rename(columns={"index": "DEPTH", "Z": "DEPTH"}))
    fig = plots.well_panel(d, surf, tr, facies_col="FACIES6" if d["FACIES6"].notna().any() else None,
                           title=f"{well} - surfaces candidates (S8), MD", path=None)
    fig.savefig(OUT / f"s8_planche_{well.replace('/', '_').replace(' ', '')}.png", dpi=85)
    plt.close(fig)
    print(f"{well}: {seg.index.min():.0f}-{seg.index.max():.0f} m ({L:.0f} m) | SB {k.get('SB', 0)} TS {k.get('TS', 0)} MFS {k.get('MFS', 0)}", flush=True)

S = pd.concat(rows_s, ignore_index=True)
T = pd.concat(rows_t, ignore_index=True)
R = pd.DataFrame(rows_sum)
pd.concat(rows_raw, ignore_index=True).to_csv(OUT / "s8_surfaces_brutes.csv", index=False)
S.to_csv(OUT / "s8_surfaces_candidates.csv", index=False)
T.to_csv(OUT / "s8_corteges_proposes.csv", index=False)
R.to_csv(OUT / "s8_resume_par_puits.csv", index=False)
pd.concat(grids).to_parquet(ROOT / "data/processed/volve_s8_grille.parquet")
print("\n", R.to_string(index=False))
print("\nCortèges proposés : epaisseur et P(sable) moyenne")
print(T.groupby(T["tract"].str.rstrip("?")).agg(n=("tract", "size"), epaisseur_med=("epaisseur_m", "median"),
                                                  P_SAND_moy=("P_SAND_moy", "mean")).round(2).to_string())
raw_all = pd.concat(rows_raw)
print(f"surfaces : {len(raw_all)} brutes -> {len(S)} apres raffinement")
print(f"cortèges '?' : {(T['tract'].str.contains('?', regex=False)).mean():.0%} apres raffinement")
print("FIN", flush=True)
