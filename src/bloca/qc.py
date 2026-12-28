"""S3 - Controle qualite : valeurs manquantes, washouts, normalisation du GR."""
from __future__ import annotations

import numpy as np
import pandas as pd

NULLS = [-999.25, -999.0, -9999.0]

# Bornes physiques larges : une valeur hors bornes est presque toujours une erreur.
PHYSICAL_RANGES = {
    "GR": (0, 400), "RDEP": (0.05, 5000), "RMED": (0.05, 5000),
    "RHOB": (1.0, 3.2), "NPHI": (-0.1, 1.0), "DTC": (35, 200), "CALI": (3, 30), "PEF": (0, 15),
}


def clean(df: pd.DataFrame) -> pd.DataFrame:
    out = df.replace(NULLS, np.nan).copy()
    for col, (lo, hi) in PHYSICAL_RANGES.items():
        if col in out:
            out.loc[(out[col] < lo) | (out[col] > hi), col] = np.nan
    return out


def missing_report(df: pd.DataFrame) -> pd.Series:
    """Pourcentage de valeurs manquantes par courbe."""
    return (df.isna().mean() * 100).round(1).sort_values(ascending=False)


def flag_washouts(df: pd.DataFrame, tol_in: float = 1.0) -> pd.Series:
    """Washout = diametre du trou (CALI) superieur au diametre du trepan (BS) + tolerance.
    Densite et neutron y sont peu fiables."""
    if "CALI" not in df:
        return pd.Series(False, index=df.index)
    bs = df["BS"] if "BS" in df else df["CALI"].rolling(201, center=True, min_periods=20).median()
    return (df["CALI"] - bs) > tol_in


def fill_small_gaps(df: pd.DataFrame, max_gap: int = 5) -> pd.DataFrame:
    """Interpolation lineaire des trous courts seulement (max_gap echantillons)."""
    return df.interpolate(method="index", limit=max_gap, limit_area="inside")


def normalize_gr(wells: dict[str, pd.DataFrame], key_well: str, p_low=5, p_high=95) -> dict:
    """Normalisation du GR par percentiles vers un puits de reference :
    GR_norm = ref_low + (GR - low) * (ref_high - ref_low) / (high - low).
    Corrige les ecarts d'outils et de calibration entre puits."""
    ref = wells[key_well]["GR"].dropna()
    ref_lo, ref_hi = np.percentile(ref, [p_low, p_high])
    out = {}
    for name, df in wells.items():
        d = df.copy()
        gr = d["GR"].dropna()
        lo, hi = np.percentile(gr, [p_low, p_high])
        d["GR_N"] = ref_lo + (d["GR"] - lo) * (ref_hi - ref_lo) / (hi - lo)
        out[name] = d
    return out


def run_qc(df: pd.DataFrame) -> pd.DataFrame:
    """Chaine standard : nettoyage, petits trous, drapeau washout."""
    d = fill_small_gaps(clean(df))
    d["WASHOUT"] = flag_washouts(d)
    return d
