"""S5 - Random Forest sur FORCE 2020, validation croisee PAR PUITS.

Lancer :  python scripts/s5_facies_rf.py      (necessite data/processed/force2020.parquet)
"""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from bloca import facies, plots, qc  # noqa: E402

STRIDE = 5  # 1 echantillon sur 5 (0,76 m) : rapide, et limite l'autocorrelation
f = pd.read_parquet(ROOT / "data/processed/force2020.parquet")
f = f[f["LITH_CODE"].isin(facies.FORCE_LITHOLOGY)]
f = f.rename(columns={"DEPTH": "DEPTH_MD"}) if "DEPTH" in f else f
f = qc.clean(f)

# Normalisation du GR par puits vers le puits de reference (le plus long)
ref = f.groupby("WELL")["GR"].count().idxmax()
wells = {w: g for w, g in f.groupby("WELL") if g["GR"].notna().sum() > 100}
f = pd.concat(qc.normalize_gr(wells, ref).values()).sort_values(["WELL", "DEPTH_MD"])
f = f.iloc[::STRIDE].reset_index(drop=True)
f["LITH"] = f["LITH_CODE"].map(facies.FORCE_LITHOLOGY)
f = facies.add_features(f)
print(f"puits de reference GR : {ref} | {f['WELL'].nunique()} puits | {len(f):,} echantillons")

res = facies.cross_validate_by_well(f, kind="rf", n_splits=5)
print(res["scores"][["fold", "accuracy", "f1_macro"]].to_string(index=False))
print(f"\nMoyenne : accuracy {res['scores'].accuracy.mean():.3f} | F1 macro {res['scores'].f1_macro.mean():.3f}")
print(res["report"])
(ROOT / "outputs").mkdir(exist_ok=True)
res["scores"].to_csv(ROOT / "outputs/s5_rf_scores_par_pli.csv", index=False)
res["confusion"].to_csv(ROOT / "outputs/s5_rf_confusion.csv")
