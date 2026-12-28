"""S1-S2 sur les VRAIES donnees : inventaire des LAS et creation de la base SQLite.

Avant de lancer :
  1. Telecharger les diagraphies de Volve (Equinor Volve Data Village) dans data/raw/volve/
  2. Telecharger FORCE 2020 dans data/raw/force2020/ (fichier CSV d'entrainement)

Lancer :  python scripts/s1_s2_inventaire_et_base.py
"""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from bloca import database  # noqa: E402

con = database.connect(ROOT / "data/processed/bloc_a.db")

# Volve : fichiers LAS
inv = database.load_las_folder(con, ROOT / "data/raw/volve", source="volve")
if inv.empty:
    print('Volve absent de data/raw/volve/ (a telecharger)')
else:
    inv.to_csv(ROOT / "outputs/s1_inventaire_volve.csv", index=False)
    print(inv[["well", "top_m", "base_m", "curves", "error"]].to_string(index=False))

    # Puits utilisables pour la classification : GR + densite + neutron + resistivite
    need = {"GR", "RHOB", "NPHI", "RDEP"}
    ok = inv.dropna(subset=["well"])
    ok = ok[ok["curves"].apply(lambda c: need.issubset(set(str(c).split(","))))]
    print(f"\n{len(ok)} puits Volve avec GR, RHOB, NPHI et RDEP :", sorted(ok["well"]))


# FORCE 2020 : un seul CSV (separateur ';'), deja en format large
force_csv = next((ROOT / "data/raw/force2020").glob("*.csv"), None)
if force_csv:
    f = pd.read_csv(force_csv, sep=";")
    f = f.rename(columns={"DEPTH_MD": "DEPTH", "FORCE_2020_LITHOFACIES_LITHOLOGY": "LITH_CODE"})
    f.to_parquet(ROOT / "data/processed/force2020.parquet")
    print(f"\nFORCE 2020 : {f['WELL'].nunique()} puits, {len(f):,} echantillons")
    print(f["LITH_CODE"].value_counts().head(8))
else:
    print("\nFORCE 2020 absent de data/raw/force2020/ (a telecharger)")
