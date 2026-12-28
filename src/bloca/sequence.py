"""S8-S9 - Analyse sequentielle automatique sur le gamma ray.

Tout ce module produit des surfaces CANDIDATES. Elles doivent etre validees par le
geologue (S9) : c'est cette revue qui donne sa valeur au projet.

Convention : la profondeur augmente vers le bas ; on lit les sequences de bas en haut.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.signal import find_peaks, savgol_filter


# ---------------------------------------------------------------- lissage et tendances
def smooth(gr: pd.Series, window: int = 11, poly: int = 2) -> pd.Series:
    g = gr.interpolate(limit_direction="both")
    window = window if window % 2 else window + 1
    return pd.Series(savgol_filter(g.values, window, poly), index=gr.index)


def trend(gr: pd.Series, window: int = 15) -> pd.Series:
    """Pente locale du GR lue vers le HAUT.
    Pente < 0 (GR diminue vers le haut) = entonnoir, granocroissant (progradation).
    Pente > 0 (GR augmente vers le haut) = cloche, granodecroissant (retrogradation)."""
    g = gr.interpolate(limit_direction="both")
    up = -np.gradient(g.values, g.index.values)  # derivee par rapport a la "hauteur"
    return pd.Series(up, index=gr.index).rolling(window, center=True, min_periods=1).mean()


def trend_class(slope: pd.Series, threshold: float | None = None) -> pd.Series:
    thr = threshold if threshold is not None else slope.abs().quantile(0.4)
    return pd.Series(np.select([slope < -thr, slope > thr], ["entonnoir", "cloche"], "cylindre"),
                     index=slope.index)


# ---------------------------------------------------------------- INPEFA simplifie
def _burg_ar(x: np.ndarray, order: int) -> np.ndarray:
    """Coefficients AR par la methode de Burg (entropie maximale)."""
    f, b = x[1:].copy(), x[:-1].copy()
    a = np.array([1.0])
    for _ in range(order):
        k = -2 * np.dot(f, b) / (np.dot(f, f) + np.dot(b, b))
        a = np.concatenate([a, [0]]) + k * np.concatenate([a, [0]])[::-1]
        f, b = (f + k * b)[1:], (b + k * f)[:-1]
    return a


def inpefa(gr: pd.Series, order: int = 20) -> pd.Series:
    """INPEFA simplifie : erreur de prediction d'un filtre AR (Burg) sur le GR,
    integree depuis la base du puits.
    Lecture : une tendance negative vers le haut = regression (progradation) ;
    une tendance positive vers le haut = transgression. Les points d'inflexion
    vers le positif signalent des limites de sequence candidates, les maxima
    des surfaces d'inondation candidates."""
    g = gr.interpolate(limit_direction="both").values
    g = (g - g.mean()) / g.std()
    up = g[::-1]  # de la base vers le sommet
    a = _burg_ar(up, order)
    pred_err = np.convolve(up, a, mode="full")[: len(up)]
    pred_err[:order] = 0.0
    cum = np.cumsum(pred_err)
    cum = cum - np.linspace(cum[0], cum[-1], len(cum))  # retrait de la derive lineaire
    return pd.Series(cum[::-1], index=gr.index, name="INPEFA")


# ---------------------------------------------------------------- surfaces candidates
def mfs_candidates(gr: pd.Series, min_spacing_m: float = 10, prominence: float | None = None,
                   top_n: int | None = None) -> pd.DataFrame:
    """MFS candidates = pics de GR proeminents (argiles condensees)."""
    g = smooth(gr)
    step = np.median(np.diff(g.index.values))
    prom = prominence if prominence is not None else 0.5 * g.std()
    idx, props = find_peaks(g.values, prominence=prom, distance=max(1, int(min_spacing_m / step)))
    out = pd.DataFrame({"depth": g.index.values[idx], "gr": g.values[idx],
                        "prominence": props["prominences"]})
    out["confidence"] = (out["prominence"] / out["prominence"].max()).round(2)
    out = out.sort_values("prominence", ascending=False)
    return (out.head(top_n) if top_n else out).sort_values("depth").assign(kind="MFS")


def _binary_segmentation(x: np.ndarray, n_bkps: int, min_size: int) -> list[int]:
    """Detection de ruptures de moyenne (repli si 'ruptures' n'est pas installe)."""
    def cost(s, e):
        seg = x[s:e]
        return ((seg - seg.mean()) ** 2).sum()
    bkps, segments = [], [(0, len(x))]
    for _ in range(n_bkps):
        best = None
        for s, e in segments:
            if e - s < 2 * min_size:
                continue
            base = cost(s, e)
            for t in range(s + min_size, e - min_size, max(1, min_size // 4)):
                gain = base - cost(s, t) - cost(t, e)
                if best is None or gain > best[0]:
                    best = (gain, t, (s, e))
        if best is None:
            break
        _, t, seg = best
        segments.remove(seg)
        segments += [(seg[0], t), (t, seg[1])]
        bkps.append(t)
    return sorted(bkps)


def _refine(x: np.ndarray, b: int, w: int) -> int:
    """Recale une rupture la ou le contraste entre fenetres au-dessus et au-dessous est maximal."""
    lo, hi = max(w, b - 2 * w), min(len(x) - w, b + 2 * w)
    if hi <= lo:
        return b
    contrast = [abs(x[t - w:t].mean() - x[t:t + w].mean()) for t in range(lo, hi)]
    return lo + int(np.argmax(contrast))


def change_points(gr: pd.Series, n_bkps: int = 8, min_size_m: float = 5) -> pd.DataFrame:
    """Ruptures franches du GR. Une rupture ou le GR CHUTE vers le haut (sable propre
    sur argile) est une SB candidate ; ou il MONTE brutalement, une TS candidate."""
    g = smooth(gr, window=5)
    step = np.median(np.diff(g.index.values))
    min_size = max(2, int(min_size_m / step))
    try:
        import ruptures as rpt
        bk = rpt.Binseg(model="l2", min_size=min_size).fit(g.values).predict(n_bkps=n_bkps)[:-1]
    except ImportError:
        bk = _binary_segmentation(g.values, n_bkps, min_size)
    bk = [_refine(g.values, b, min_size) for b in bk]
    rows = []
    for b in sorted(set(bk)):
        above = g.values[max(0, b - min_size): b].mean()   # moins profond = au-dessus
        below = g.values[b: b + min_size].mean()
        jump = above - below
        rows.append({"depth": g.index.values[b], "gr_jump_upward": round(jump, 1),
                     "kind": "SB" if jump < 0 else "TS"})
    out = pd.DataFrame(rows)
    if len(out):
        out["confidence"] = (out["gr_jump_upward"].abs() / out["gr_jump_upward"].abs().max()).round(2)
    return out


def candidate_surfaces(gr: pd.Series, **kw) -> pd.DataFrame:
    """Toutes les surfaces candidates d'un puits, triees par profondeur."""
    mfs = mfs_candidates(gr, top_n=kw.get("top_mfs"))
    cps = change_points(gr, n_bkps=kw.get("n_bkps", 8))
    cols = ["depth", "kind", "confidence"]
    return pd.concat([mfs[cols], cps[cols]]).sort_values("depth").reset_index(drop=True)


def systems_tracts(surfaces: pd.DataFrame) -> pd.DataFrame:
    """Proposition de cortege entre surfaces successives, lue de bas en haut :
    SB -> TS : LST ; TS -> MFS : TST ; MFS -> SB : HST. A valider manuellement."""
    s = surfaces.sort_values("depth", ascending=False).reset_index(drop=True)
    rule = {("SB", "TS"): "LST", ("TS", "MFS"): "TST", ("MFS", "SB"): "HST",
            ("SB", "MFS"): "TST", ("MFS", "TS"): "HST?", ("TS", "SB"): "LST?"}
    rows = []
    for i in range(len(s) - 1):
        base, top = s.loc[i], s.loc[i + 1]
        rows.append({"depth_base": base.depth, "depth_top": top.depth,
                     "tract": rule.get((base.kind, top.kind), "?")})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- raffinement des candidates
_VALID_NEXT = {"SB": {"TS", "MFS"}, "TS": {"MFS"}, "MFS": {"SB"}}


def refine_surfaces(surfaces: pd.DataFrame, min_gap_m: float = 8.0, min_conf: float = 0.25,
                    enforce_cycle: bool = True) -> pd.DataFrame:
    """Nettoie les candidates :
      1. ecarte celles de confiance < min_conf ;
      2. fusionne celles distantes de moins de min_gap_m (garde la plus confiante) ;
      3. impose l'ordre SB -> (TS) -> MFS -> SB lu de bas en haut : si une surface ne peut pas suivre
         la precedente, on retire la moins confiante des deux.
    Reste un ensemble de CANDIDATES a valider par le geologue."""
    s = surfaces[surfaces["confidence"] >= min_conf].sort_values("depth", ascending=False).reset_index(drop=True)
    kept: list[dict] = []
    for r in s.to_dict("records"):
        if kept and abs(kept[-1]["depth"] - r["depth"]) < min_gap_m:
            if r["confidence"] > kept[-1]["confidence"]:
                kept[-1] = r
            continue
        if enforce_cycle and kept and r["kind"] not in _VALID_NEXT[kept[-1]["kind"]]:
            if r["confidence"] > kept[-1]["confidence"]:
                kept[-1] = r
                # la nouvelle remplace la precedente : on reverifie la coherence avec l'avant-derniere
                while len(kept) > 1 and kept[-1]["kind"] not in _VALID_NEXT[kept[-2]["kind"]]:
                    if kept[-1]["confidence"] >= kept[-2]["confidence"]:
                        kept.pop(-2)
                    else:
                        kept.pop(-1)
                        break
            continue
        kept.append(r)
    return pd.DataFrame(kept).sort_values("depth").reset_index(drop=True) if kept else s.iloc[0:0]


# ---------------------------------------------------------------- validation (H1)
def match_surfaces(auto: pd.DataFrame, manual: pd.DataFrame, tol_m: float = 3.0) -> dict:
    """Compare surfaces automatiques et manuelles (meme type, a +/- tol_m metres).
    Fournit precision, rappel et ecart moyen : c'est la mesure de H1."""
    hits, offsets = 0, []
    used = set()
    for _, m in manual.iterrows():
        cand = auto[(auto.kind == m.kind) & (~auto.index.isin(used))]
        if cand.empty:
            continue
        d = (cand.depth - m.depth).abs()
        j = d.idxmin()
        if d[j] <= tol_m:
            hits += 1
            used.add(j)
            offsets.append(d[j])
    return {"precision": hits / max(len(auto), 1), "recall": hits / max(len(manual), 1),
            "mean_offset_m": float(np.mean(offsets)) if offsets else np.nan,
            "matched": hits, "n_auto": len(auto), "n_manual": len(manual)}
