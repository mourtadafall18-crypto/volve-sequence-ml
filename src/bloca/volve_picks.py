"""Lecture des fichiers Volve `Well_picks_*.dat` (sommets) et `Well_perforations_*.dat`."""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

_COLS = ["well_name", "surface", "obs", "qlf", "md", "tvd", "tvdss", "twt", "dip", "azi", "easting", "northing", "intrp"]
# Nom Volve (sans "NO " ni espaces) -> nom du puits dans notre base (sans espaces)
_ALIAS = {"15/9-19BT2": "15/9-19B&BT2", "15/9-19SR": "15/9-19S&SR"}


def db_key(volve_name: str) -> str:
    k = volve_name.replace("NO ", "").replace(" ", "")
    return _ALIAS.get(k, k)


def match_wells(volve_names: pd.Series, db_wells: list[str]) -> pd.Series:
    """Associe chaque nom Volve au nom exact utilise dans la base (NaN si puits absent de la base)."""
    lookup = {w.replace(" ", ""): w for w in db_wells}
    return volve_names.map(lambda n: lookup.get(db_key(n)))


def read_picks(path: str | Path) -> pd.DataFrame:
    """Colonnes a largeur fixe, delimitees par la ligne de tirets de chaque bloc."""
    rows, spans = [], None
    for line in Path(path).read_text(encoding="latin1").splitlines():
        if re.match(r"^\s*-{5,}\s+-{5,}", line):
            spans = [m.span() for m in re.finditer(r"-+", line)]
            continue
        if spans is None or not line.strip().startswith("NO "):
            continue
        vals = [line[a:(spans[i + 1][0] if i + 1 < len(spans) else None)].strip() for i, (a, _) in enumerate(spans)]
        rows.append(dict(zip(_COLS, vals)))
    df = pd.DataFrame(rows)
    for c in ("obs", "md", "tvd", "tvdss", "twt", "dip", "azi", "easting", "northing"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def read_perforations(path: str | Path) -> pd.DataFrame:
    pat = re.compile(r"^\s*\d+\s+(NO .+?)\s{2,}(\S.*?)\s{2,}(\d+)\s+(?:(\d+)\s+)?((?:-?\d+\.\d+\s*){6,})")
    rows = []
    for line in Path(path).read_text(encoding="latin1").splitlines():
        m = pat.match(line)
        if m:
            v = [float(x) for x in m.group(5).split()]
            rows.append({"well_name": m.group(1).strip(), "formation": m.group(2).strip(), "perf_obs": int(m.group(3)),
                         "top_md": v[0], "base_md": v[1], "top_tvd": v[2], "base_tvd": v[3],
                         "top_tvdss": v[4], "base_tvdss": v[5]})
    return pd.DataFrame(rows)


def tvd_from_points(md: np.ndarray, points: pd.DataFrame, col: str = "tvdss") -> np.ndarray:
    """TVD APPROCHEE : interpolation lineaire entre les couples (MD, TVD) connus du puits.
    Pas d'extrapolation (NaN hors de l'intervalle couvert). A remplacer par un releve de deviation."""
    p = points.dropna(subset=["md", col]).drop_duplicates("md").sort_values("md")
    md = np.asarray(md, dtype=float)
    if len(p) < 2:
        return np.full(md.shape, np.nan)
    return np.interp(md, p["md"].values, p[col].values, left=np.nan, right=np.nan)
