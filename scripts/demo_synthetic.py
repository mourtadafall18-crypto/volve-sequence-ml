"""Demonstration de la chaine du bloc A sur des puits SYNTHETIQUES.

Objectif : verifier que tout fonctionne avant d'avoir les vraies donnees.
Chaque puits contient une sequence connue (HST - SB - LST - TS - TST - MFS - HST),
ce qui permet de tester si les surfaces automatiques retrouvent la verite.

Lancer depuis la racine du projet :  python scripts/demo_synthetic.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from bloca import database, electrofacies, facies, plots, qc, sequence  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "outputs"
OUT.mkdir(exist_ok=True)
rng = np.random.default_rng(7)


def synthetic_well(name: str, top=2700.0, step=0.5, shift=0.0):
    """Puits synthetique avec surfaces connues. Profondeur croissante vers le bas."""
    z = np.arange(top, top + 300, step)
    h = z - top  # 0 au sommet
    gr = np.full_like(z, 95.0)
    # Du sommet vers la base : HST2 (entonnoirs), MFS, TST (cloches), TS, LST (cylindre), SB, HST1
    mfs, ts, sb = 110 + shift, 175 + shift, 215 + shift
    for p0 in np.arange(0, mfs - 1, 22):                     # HST2 : entonnoirs progradants
        seg = (h >= p0) & (h < p0 + 22)
        gr[seg] = 45 + (h[seg] - p0) / 22 * 55 - (mfs - p0) * 0.08
    seg = (h >= mfs - 4) & (h < mfs + 4)
    gr[seg] = 140                                             # MFS : pic de GR
    for p0 in np.arange(mfs + 4, ts, 18):                     # TST : cloches retrogradantes
        seg = (h >= p0) & (h < min(p0 + 18, ts))
        gr[seg] = 70 + (p0 + 18 - h[seg]) / 18 * -25 + (ts - p0) * 0.45
    seg = (h >= ts) & (h < sb)
    gr[seg] = 35                                              # LST : sable propre en cylindre
    for p0 in np.arange(sb, 300, 22):                         # HST1 : entonnoirs
        seg = (h >= p0) & (h < p0 + 22)
        gr[seg] = 55 + (h[seg] - p0) / 22 * 50
    gr += rng.normal(0, 4, len(z)) * (1.15 if name.endswith("2") else 1.0)
    gr *= 1.12 if name.endswith("3") else 1.0                 # ecart d'outil a corriger

    sand = np.clip((110 - gr) / 75, 0, 1)
    df = pd.DataFrame({
        "GR": gr,
        "RHOB": 2.55 - 0.25 * sand + rng.normal(0, 0.02, len(z)),
        "NPHI": 0.30 - 0.12 * sand + rng.normal(0, 0.01, len(z)),
        "RDEP": 10 ** (0.4 + 1.2 * sand + rng.normal(0, 0.05, len(z))),
        "RMED": 10 ** (0.35 + 1.0 * sand + rng.normal(0, 0.05, len(z))),
        "DTC": 95 - 15 * sand + rng.normal(0, 2, len(z)),
        "CALI": 8.5 + rng.normal(0, 0.1, len(z)),
        "BS": 8.5,
    }, index=pd.Index(z, name="DEPTH"))
    df.loc[df.sample(frac=0.01, random_state=1).index, "RHOB"] = -999.25  # valeurs nulles
    df.iloc[100:120, df.columns.get_loc("CALI")] = 11.0                    # un washout
    lith = np.where(sand > 0.6, "Sandstone", np.where(sand > 0.3, "Sandstone/Shale", "Shale"))
    truth = pd.DataFrame({"depth": [top + mfs, top + ts, top + sb], "kind": ["MFS", "TS", "SB"]})
    return df, pd.Series(lith, index=df.index), truth


def main():
    wells, liths, truths = {}, {}, {}
    for i in range(1, 7):
        name = f"SYN-{i}"
        wells[name], liths[name], truths[name] = synthetic_well(name, shift=rng.uniform(-8, 8))

    # S2 - base de donnees
    con = database.connect(OUT / "demo.db")
    for name, df in wells.items():
        database.insert_well_frame(con, name, df, source="synthetic")
    print("S2  puits en base :", database.list_wells(con))

    # S3 - controle qualite + normalisation du GR
    cleaned = {n: qc.run_qc(database.read_well(con, n)) for n in wells}
    print("S3  manquants SYN-1 (%) :", qc.missing_report(cleaned["SYN-1"]).head(3).to_dict(),
          "| washouts :", int(cleaned["SYN-1"]["WASHOUT"].sum()))
    cleaned = qc.normalize_gr(cleaned, key_well="SYN-1")

    # S5 - facies supervises, validation par puits
    table = pd.concat([d.assign(WELL=n, LITH=liths[n]) for n, d in cleaned.items()]).reset_index()
    table = facies.add_features(table)
    cv = facies.cross_validate_by_well(table, kind="rf", n_splits=3)
    print("S5  RF par puits :\n", cv["scores"][["fold", "accuracy", "f1_macro"]].round(3).to_string(index=False))
    plots.confusion_heatmap(cv["confusion"], OUT / "demo_confusion.png")

    # S7 - electrofacies
    feats = ["GR_N", "LOG_RDEP", "RHOB", "NPHI", "DTC"]
    ks = electrofacies.choose_k(table, feats, k_range=range(2, 7))
    k = int(ks.loc[ks.silhouette.idxmax(), "k"])
    table["EF"] = electrofacies.kmeans_electrofacies(table, feats, k).values
    comp = electrofacies.compare_with_supervised(table["EF"], table["LITH"])
    print(f"S7  k choisi = {k} | ARI electrofacies vs lithologie = {comp['ari']:.2f}")

    # S8 - surfaces candidates et S9 - validation contre la verite
    results = []
    for name, d in cleaned.items():
        d["TREND"] = sequence.trend(d["GR_N"])
        d["INPEFA"] = sequence.inpefa(d["GR_N"])
        surf = sequence.candidate_surfaces(d["GR_N"], top_mfs=2, n_bkps=4)
        tracts = sequence.systems_tracts(surf)
        m = sequence.match_surfaces(surf, truths[name], tol_m=5)
        results.append({"well": name, **m})
        if name == "SYN-1":
            d["EF"] = table.loc[table.WELL == name, "EF"].values
            plots.well_panel(d, surf, tracts, facies_col="EF", title="SYN-1 : interpretation automatique",
                             path=OUT / "demo_well_SYN-1.png")
            print("S8  surfaces vraies SYN-1 :", truths[name].round(1).to_dict("records"))
            print("S8  surfaces candidates SYN-1 :\n", surf.round(2).to_string(index=False))
    res = pd.DataFrame(results)
    print("S9  accord avec les surfaces vraies (tolerance 5 m) :\n",
          res[["well", "precision", "recall", "mean_offset_m"]].round(2).to_string(index=False))
    res.to_csv(OUT / "demo_surface_match.csv", index=False)


if __name__ == "__main__":
    main()
