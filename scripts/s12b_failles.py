"""S12b (bloc B) - failles en profondeur et distances aux puits.

Entrees : batons de failles officiels (x, y, TWT), polygones de failles au toit et a la base
de la Hugin (x, y, TWT), loi temps-profondeur du VSP de 15/9-F-15A, positions des puits
(reconstruites depuis les pointes de formation + deviation).

Conversion TWT -> profondeur : le VSP de F-15A (jusqu'a 2.67 s) s'ecarte en moyenne de +19 m des
pointes d'Equinor et ne couvre pas la plupart des failles ; la loi retenue est un polynome de degre 2
ajuste sur les pointes (TWT, TVDSS) de tous les puits, validee par puits laisse de cote.
L'erreur de conversion s'ajoute a l'erreur de pointe sismique.
Sorties : outputs/s12b_*.csv, s12b_carte_failles.png
"""
from pathlib import Path
import re
import sqlite3
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.spatial import cKDTree

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from bloca.intervalles import intervalles_b

RACINE = Path(__file__).resolve().parents[1]
PETROLE = RACINE.parent
OUT = RACINE / "outputs"
KB_F15A = 54.9


def loi_vsp():
    v = pd.read_csv(OUT / "vsp_F-15A_temps_profondeur.csv").sort_values("first_break_s")
    twt = 2 * v["first_break_s"].to_numpy() * 1000          # ms
    z = v["tvd_rkb"].to_numpy() - KB_F15A                    # TVDSS m
    ok = np.r_[True, np.diff(twt) > 0] & np.r_[True, np.diff(z) > 0]
    twt, z = twt[ok], z[ok]
    vint = (z[-1] - z[np.searchsorted(twt, twt[-1] - 300)]) / ((twt[-1] - (twt[-1] - 300)) / 2000)

    def conv(t):
        t = np.asarray(t, float)
        zz = np.interp(t, twt, z)
        hors = t > twt[-1]
        zz = np.where(hors, z[-1] + (t - twt[-1]) / 2000 * vint, zz)
        return zz, hors
    return conv, twt[-1], z[-1], vint


def lire_batons(fichier):
    pts = []
    rx = re.compile(r"^\s*(\d+\.\d+)\s+(\d+\.\d+)\s+(\d+\.\d+)\s+\S+\s+\S+\s+\S+\s+\S+\s+([123])(\S+)")
    for ligne in open(fichier, encoding="latin-1"):
        if ligne.startswith("!"):
            continue
        m = rx.match(ligne)
        if m:
            pts.append((float(m[1]), float(m[2]), float(m[3]), int(m[4]), m[5]))
    d = pd.DataFrame(pts, columns=["x", "y", "twt", "pos", "nom"])
    d["baton"] = (d["pos"] == 1).cumsum()
    return d


def lire_polygones(fichier):
    rx = re.compile(r"^\s*(-?\d+\.\d+)\s+(-?\d+\.\d+)\s+(-?\d+\.\d+)\s*$")
    pol, cur, k = [], [], 0
    for ligne in open(fichier, encoding="latin-1"):
        if ligne.startswith("!") or not ligne.strip():
            continue
        m = rx.match(ligne)
        if m:
            cur.append((float(m[1]), float(m[2]), float(m[3])))
        else:
            if len(cur) >= 3:
                pol += [(k, *p) for p in cur]
                k += 1
            cur = []
    if len(cur) >= 3:
        pol += [(k, *p) for p in cur]
    return pd.DataFrame(pol, columns=["poly", "x", "y", "twt"])


def positions_puits(con):
    """Coordonnees de surface de chaque puits : pointe(e,n) - decalage(md) de la deviation."""
    pk = pd.read_sql("select well, md, easting, northing from picks where easting is not null "
                     "and md is not null", con)
    dv = pd.read_sql("select well, md, tvdss, x_offset, y_offset from deviation", con)
    res = {}
    for w, g in pk.groupby("well"):
        d = dv[dv["well"] == w].sort_values("md").drop_duplicates("md")
        if len(d) < 3:
            continue
        sx = g["easting"].to_numpy() - np.interp(g["md"], d["md"], d["x_offset"])
        sy = g["northing"].to_numpy() - np.interp(g["md"], d["md"], d["y_offset"])
        res[w] = (float(np.median(sx)), float(np.median(sy)), float(np.std(sx)), float(np.std(sy)), len(g))
    return res, dv


def dist_point_segments(P, A, B):
    """Distance 3D de points P (n,3) a des segments [A,B] (m,3) ; retourne min et index."""
    AB = B - A
    L2 = (AB ** 2).sum(1)
    out = np.empty(len(P)); idx = np.empty(len(P), int)
    for i, p in enumerate(P):
        t = np.clip(((p - A) * AB).sum(1) / np.where(L2 == 0, 1, L2), 0, 1)
        proj = A + t[:, None] * AB
        d = np.linalg.norm(proj - p, axis=1)
        idx[i] = d.argmin(); out[i] = d[idx[i]]
    return out, idx


def main():
    con = sqlite3.connect(RACINE / "data/processed/bloc_a.db")
    conv, t_max, z_max, vint = loi_vsp()
    print(f"VSP : jusqu'a {t_max:.0f} ms TWT = {z_max:.0f} m TVDSS ; vitesse d'intervalle d'extrapolation {vint:.0f} m/s")

    # pointes d'Equinor ayant a la fois un TWT et un TVDSS (tvdss negatif sous la mer dans la table)
    pk = pd.read_sql("select well, surface, twt, tvdss from picks where twt is not null and tvdss is not null "
                     "and twt>2000 and twt<3200", con)
    pk["z_ref"] = -pk["tvdss"]
    zc, hors = conv(pk["twt"])
    pk["z_vsp"] = zc; pk["ecart_vsp_m"] = zc - pk["z_ref"]; pk["hors_vsp"] = hors
    print("Loi VSP vs pointes (n=%d) : ecart moyen %.1f m, absolu %.1f m, max %.1f m ; hors VSP : %d"
          % (len(pk), pk["ecart_vsp_m"].mean(), pk["ecart_vsp_m"].abs().mean(), pk["ecart_vsp_m"].abs().max(), hors.sum()))
    # recalage : polynome de degre 2 ajuste sur toutes les pointes (tous puits), plus robuste hors du VSP
    coef = np.polyfit(pk["twt"], pk["z_ref"], 2)
    res = pk["z_ref"] - np.polyval(coef, pk["twt"])
    print("Loi recalee sur les pointes : ecart type %.1f m, absolu max %.1f m (en ajustement, non independant)" % (res.std(), res.abs().max()))
    # validation croisee par puits
    cv = []
    for w in pk["well"].unique():
        c = np.polyfit(pk.loc[pk["well"] != w, "twt"], pk.loc[pk["well"] != w, "z_ref"], 2)
        cv += list(pk.loc[pk["well"] == w, "z_ref"] - np.polyval(c, pk.loc[pk["well"] == w, "twt"]))
    cv = np.array(cv); print("Validation croisee par puits : ecart moyen %.1f m, absolu %.1f m" % (cv.mean(), np.abs(cv).mean()))
    pk["ecart_loi_recalee_m"] = res; pk.to_csv(OUT / "s12b_validation_temps_profondeur.csv", index=False)

    def conv(t):  # loi retenue pour les failles
        t = np.asarray(t, float)
        return np.polyval(coef, t), np.zeros(t.shape, bool)

    bat = lire_batons(PETROLE / "Faults/Faults/Volve_Official_Faults.dat")
    bat["z"], bat["hors_vsp"] = conv(bat["twt"])
    ptop = lire_polygones(PETROLE / "Fault_polygons/Fault_polygons/2014_Volve_Hugin_Top.dat")
    pbase = lire_polygones(PETROLE / "Fault_polygons/Fault_polygons/2014_Volve_Hugin_Base.dat")
    for p in (ptop, pbase):
        p["z"], _ = conv(p["twt"])
    print("batons :", bat["baton"].nunique(), "points", len(bat), "failles nommees", bat["nom"].nunique(),
          "; polygones toit", ptop["poly"].nunique(), "base", pbase["poly"].nunique())
    print("TWT batons : %.0f-%.0f ms, hors VSP : %.0f %%" % (bat["twt"].min(), bat["twt"].max(), 100 * bat["hors_vsp"].mean()))

    pos, dv = positions_puits(con)
    pet = pd.read_csv(OUT / "s10_petrophysique_par_puits.csv")
    iv = intervalles_b(con).set_index("well")
    # segments des batons
    A, B, noms = [], [], []
    for _, g in bat.groupby("baton"):
        g = g.sort_values("pos")
        P = g[["x", "y", "z"]].to_numpy()
        A += list(P[:-1]); B += list(P[1:]); noms += [g["nom"].iloc[0]] * (len(P) - 1)
    A, B = np.array(A), np.array(B)
    tree_top = cKDTree(ptop[["x", "y"]].to_numpy()); tree_base = cKDTree(pbase[["x", "y"]].to_numpy())

    lignes = []
    for w, (sx, sy, ex, ey, n) in pos.items():
        d = dv[dv["well"] == w].sort_values("md").drop_duplicates("md")
        if w not in iv.index:
            continue
        a, b = iv.loc[w, "top_m"], iv.loc[w, "base_m"]
        md = np.arange(a, b, 2.0)
        if len(md) < 2:
            md = np.array([a, b])
        X = sx + np.interp(md, d["md"], d["x_offset"]); Y = sy + np.interp(md, d["md"], d["y_offset"])
        Z = np.interp(md, d["md"], d["tvdss"])
        P = np.c_[X, Y, Z]
        dist, idx = dist_point_segments(P, A, B)
        dt, _ = tree_top.query(P[:, :2]); db, _ = tree_base.query(P[:, :2])
        j = dist.argmin()
        ret = pet[pet["puits"] == w]
        lignes.append({"puits": w, "incertitude_position_surface_m": round(max(ex, ey), 1), "n_pointes": n,
                       "dist_faille_3D_min_m": round(dist.min(), 0), "dist_faille_3D_moy_m": round(dist.mean(), 0),
                       "faille_la_plus_proche": noms[idx[j]],
                       "dist_polygone_toit_Hugin_min_m": round(dt.min(), 0),
                       "dist_polygone_base_Hugin_min_m": round(db.min(), 0),
                       "retenu_S10": int(ret["retenu"].iloc[0]) if len(ret) else 0})
    R = pd.DataFrame(lignes).sort_values("puits")
    R.to_csv(OUT / "s12b_distances_failles.csv", index=False, encoding="utf-8-sig")
    print(R.to_string())

    fig, ax = plt.subplots(figsize=(9, 9))
    for _, g in bat.groupby("baton"):
        ax.plot(g["x"], g["y"], color="0.6", lw=.6)
    for k, g in ptop.groupby("poly"):
        ax.plot(g["x"], g["y"], color="tab:red", lw=.7)
    for w, (sx, sy, *_r) in pos.items():
        d = dv[dv["well"] == w].sort_values("md")
        ax.plot(sx + d["x_offset"], sy + d["y_offset"], "b", lw=1)
        ax.text(sx, sy, w.replace("15/9-", ""), fontsize=7)
    ax.set_aspect("equal"); ax.set_title("Batons de failles (gris), polygones toit Hugin (rouge), puits (bleu)")
    ax.set_xlim(432000, 439000); ax.set_ylim(6476000, 6482000)
    plt.savefig(OUT / "s12b_carte_failles.png", dpi=110, bbox_inches="tight")


if __name__ == "__main__":
    main()
