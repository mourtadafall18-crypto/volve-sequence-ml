"""S2 - Base de donnees : chargement des fichiers LAS et des sommets dans SQLite.

Schema (format "long" pour accepter des puits avec des courbes differentes) :
    wells(well, source, x, y, kb)
    curves(well, depth, mnemonic, value)
    tops(well, name, depth)
    interpretations(well, depth_top, depth_base, kind, label, confidence, author)
"""
from __future__ import annotations

import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

SCHEMA = """
CREATE TABLE IF NOT EXISTS wells (
    well TEXT PRIMARY KEY, source TEXT, x REAL, y REAL, kb REAL
);
CREATE TABLE IF NOT EXISTS curves (
    well TEXT, depth REAL, mnemonic TEXT, value REAL,
    PRIMARY KEY (well, depth, mnemonic)
);
CREATE TABLE IF NOT EXISTS tops (
    well TEXT, name TEXT, depth REAL, PRIMARY KEY (well, name)
);
CREATE TABLE IF NOT EXISTS interpretations (
    well TEXT, depth_top REAL, depth_base REAL, kind TEXT,
    label TEXT, confidence REAL, author TEXT
);
CREATE INDEX IF NOT EXISTS idx_curves_well ON curves (well, mnemonic);
"""

# Harmonisation des mnemoniques : les compagnies n'utilisent pas toutes les memes noms.
MNEMONIC_ALIASES = {
    "GR": ["GR", "GRC", "GR_EDTC", "SGR", "CGR", "LFP_GR"],
    "RDEP": ["RDEP", "RD", "ILD", "LLD", "RT", "RES_DEEP", "LFP_RT"],
    "RMED": ["RMED", "RM", "ILM", "LLS", "RES_MED"],
    "RHOB": ["RHOB", "DEN", "RHOZ", "DENS", "LFP_RHOB"],
    "NPHI": ["NPHI", "NEU", "TNPH", "NPOR", "LFP_NPHI"],
    "DTC": ["DTC", "DT", "AC", "DTCO", "LFP_DT"],
    "CALI": ["CALI", "CAL", "HCAL", "C1", "LFP_CALI"],
    "BS": ["BS", "BIT", "BITSIZE"],
    "PEF": ["PEF", "PE", "PEFZ"],
}


def canonical(mnemonic: str) -> str | None:
    m = mnemonic.upper().split(":")[0].strip()
    for canon, aliases in MNEMONIC_ALIASES.items():
        if m in aliases:
            return canon
    return None


def connect(db_path: str | Path) -> sqlite3.Connection:
    con = sqlite3.connect(db_path)
    con.executescript(SCHEMA)
    return con


def las_to_frame(las_path: str | Path) -> tuple[str, pd.DataFrame]:
    """Lit un fichier LAS et renvoie (nom du puits, DataFrame indexe par la profondeur)."""
    import lasio  # importe ici pour que le reste du module marche sans lasio

    las = lasio.read(str(las_path))
    well = str(las.well.WELL.value or Path(las_path).stem).strip()
    df = las.df()
    df.index.name = "DEPTH"
    keep = {}
    for col in df.columns:
        c = canonical(col)
        if c and c not in keep:
            keep[c] = df[col]
    return well, pd.DataFrame(keep)


def dlis_to_frame(path: str | Path) -> tuple[str, pd.DataFrame]:
    """Lit un fichier DLIS (puits F-10, F-14, F-15...). Profondeur '0.1 in' convertie en metres."""
    import dlisio

    dlisio.common.set_encodings(["latin1"])
    parts, well = [], Path(path).parent.name.replace("_", "/", 1)
    with dlisio.dlis.load(str(path)) as files:
        for lf in files:
            for fr in lf.frames:
                cur = fr.curves()
                depth = np.asarray(cur[fr.channels[0].name], dtype=float)
                unit = (fr.channels[0].units or "").lower()
                depth = depth * {"0.1 in": 0.00254, "in": 0.0254, "ft": 0.3048}.get(unit, 1.0)
                data = {}
                for ch in fr.channels[1:]:
                    c = canonical(ch.name)
                    v = np.asarray(cur[ch.name], dtype=float)
                    if c and c not in data and v.ndim == 1:
                        v[np.isclose(v, -999.25)] = np.nan
                        data[c] = v
                parts.append(pd.DataFrame(data, index=pd.Index(depth.round(4), name="DEPTH")))
    df = pd.concat(parts, axis=1) if parts else pd.DataFrame()
    return well, df[~df.index.duplicated()]


def insert_well_frame(con, well: str, df: pd.DataFrame, source: str = "volve") -> int:
    """Insere un puits (DataFrame indexe par DEPTH, une colonne par courbe)."""
    con.execute("INSERT OR REPLACE INTO wells(well, source) VALUES (?, ?)", (well, source))
    long = (
        df.reset_index()
        .melt(id_vars=df.index.name or "DEPTH", var_name="mnemonic", value_name="value")
        .dropna()
    )
    long.columns = ["depth", "mnemonic", "value"]
    long.insert(0, "well", well)
    con.executemany(
        "INSERT OR REPLACE INTO curves VALUES (?, ?, ?, ?)", long.itertuples(index=False)
    )
    con.commit()
    return len(long)


def load_las_folder(con, folder: str | Path, source: str = "volve") -> pd.DataFrame:
    """Charge tous les .las d'un dossier ; renvoie l'inventaire (S1)."""
    rows = []
    files = [p for p in sorted(Path(folder).glob("**/*")) if p.suffix.lower() in (".las", ".dlis")]
    for path in files:
        try:
            well, df = dlis_to_frame(path) if path.suffix.lower() == ".dlis" else las_to_frame(path)
        except Exception as exc:  # fichier corrompu : on le note et on continue
            rows.append({"file": path.name, "well": None, "error": str(exc)})
            continue
        if path.parent != Path(folder):  # nom du puits = nom du dossier (les LAS 'LFP' de 19A et 19BT2 portent tous deux '15/9-19')
            well = path.parent.name.replace("_", "/", 1)
        if df.shape[1] < 3:  # ex. fichiers OUTPUT (VSH, PHIF...) : sans courbe de base, pour le bloc B
            rows.append({"file": path.name, "well": None, "error": "aucune courbe de base (ignore)"})
            continue
        n = insert_well_frame(con, well, df, source)
        rows.append({
            "file": path.name, "well": well, "n_values": n,
            "top_m": df.index.min(), "base_m": df.index.max(),
            "curves": ",".join(df.columns), "error": None,
        })
    return pd.DataFrame(rows)


def load_tops_csv(con, csv_path: str | Path) -> None:
    """CSV attendu : colonnes well, name, depth (a preparer a partir des sommets Volve)."""
    tops = pd.read_csv(csv_path)[["well", "name", "depth"]]
    con.executemany("INSERT OR REPLACE INTO tops VALUES (?, ?, ?)", tops.itertuples(index=False))
    con.commit()


def read_well(con, well: str, mnemonics: list[str] | None = None) -> pd.DataFrame:
    """Relit un puits en format large (une colonne par courbe)."""
    q = "SELECT depth, mnemonic, value FROM curves WHERE well = ?"
    long = pd.read_sql(q, con, params=(well,))
    wide = long.pivot(index="depth", columns="mnemonic", values="value").sort_index()
    wide.index.name = "DEPTH"
    if mnemonics:
        wide = wide.reindex(columns=mnemonics)
    return wide


def list_wells(con) -> list[str]:
    return [r[0] for r in con.execute("SELECT well FROM wells ORDER BY well")]
