"""S9h - Interpretation sequentielle INTEGREE (proposee par l'assistant, a verifier par le geologue).

Quatre familles de preuves independantes ou quasi :
  logs      : gamma ray (pics, transitions), densite/neutron ; les faciès ML et electrofaciès en derivent et ne
              comptent donc PAS comme une famille separee
  carotte   : faciès genetiques GM09 et leur ordre de proximalite (hypothese de classement, voir RANG)
  zonation  : zones du Hugin d'Equinor (GM09, base OpenWorks)
  biostrat  : limites de sequences biostratigraphiques « SVG » (base OpenWorks)
Confiance : 3 familles ou plus = forte ; 2 = moyenne ; 1 = faible.
Methode : Homewood et al. (1992) pour MFS/TS ; SB seulement avec base franche ou chenal sur facies plus marin.
ATTENTION : la zonation d'Equinor est une ENTREE ; comparer ensuite ces surfaces a cette zonation serait circulaire.
15/9-F-5 exclu (controle), 15/9-F-11 sans diagraphie dans le reservoir.
Sorties : outputs/integree/ ; fiches outputs/revue/ (F-12, F-14, 19A : perimetre de H1) et outputs/revue_autres/.
"""
import re
import shutil
import sqlite3
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import find_peaks

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from bloca import oracle_exp, volve_picks  # noqa: E402

OUT = ROOT / "outputs"
INT = OUT / "integree"
INT.mkdir(exist_ok=True)
H1_WELLS = ["15/9-F-12", "15/9-F-14", "15/9-19A"]
EXCLUS = {"15/9-F-5", "15/9-F-11"}
STEP, TOL = 0.25, 2.5
RANG = {"MARSH": 0, "TIDAL CHANNEL": 1, "TIDAL FLAT SANDY": 1, "MOUTHBAR": 2, "TIDAL BAR": 3, "UPPER SHOREFACE": 4,
        "TIDAL FLAT MUDDY": 4, "LOWER SHOREFACE": 5, "OFFSHORE": 6}
tag = lambda w: w.replace("/", "_").replace(" ", "")  # noqa: E731
key = lambda s: str(s).replace("NO ", "").replace(" ", "").replace("19SR", "19S&SR").replace("19BT2", "19B&BT2")  # noqa: E731

# ------------------------------------------------------------------ pointes OpenWorks (mis en cache)
CACHE = ROOT / "data/processed/openworks_picks.parquet"
if not CACHE.exists():
    import mmap
    src = next(p for p in (ROOT / "data/raw/volve/openworks/VOLVE_PUBLIC.bck", ROOT.parent / "VOLVE_PUBLIC.bck") if p.exists())
    with open(src, "rb") as h:
        m = mmap.mmap(h.fileno(), 0, access=mmap.ACCESS_READ)
        p = oracle_exp.read_table(m, "PICK")
        n = oracle_exp.read_table(m, "VC_PICKSURF_NAME")
        w = oracle_exp.read_table(m, "WELL_MASTER")[["WELL_ID", "WELL_UWI"]]
    ow = p.merge(n[["PICK_SURF_ID", "PICK_SURF_NAME"]], on="PICK_SURF_ID").merge(w, on="WELL_ID")
    ow[["WELL_UWI", "PICK_SURF_NAME", "DATA_SOURCE", "PICK_DEPTH"]].to_parquet(CACHE)
ow = pd.read_parquet(CACHE).dropna(subset=["PICK_DEPTH"])
ow["k"] = ow["WELL_UWI"].map(key)

con = sqlite3.connect(ROOT / "data/processed/bloc_a.db")
iv = pd.read_sql("SELECT * FROM intervalles_reservoir", con).set_index("well")
dev = pd.read_sql("SELECT well, md, tvdss FROM deviation", con)
dev["tvdss"] = dev["tvdss"].abs()
gm = pd.read_sql('SELECT well, top, base, "class" AS cls FROM facies_reference WHERE type = \'GENETIC FACIES\' '
                 "AND source = 'GM09'", con)
gm["cls"] = gm.cls.str.replace("F-", "", regex=False)
con.close()
q = pd.read_parquet(ROOT / "data/processed/volve_qc.parquet", columns=["WELL", "DEPTH", "GR_N", "RHOB", "NPHI"])
ml = pd.read_parquet(ROOT / "data/processed/volve_ef.parquet", columns=["WELL", "DEPTH", "P_SAND", "EF_KM"])


def log_candidates(gr: pd.Series, k_prom: float, k_saut: float):
    """Pics (MFS) et sauts francs (TS, SB) ; seuils relatifs a la variabilite robuste du puits."""
    z, g = gr.index.values, gr.values
    e = max(float(np.subtract(*np.percentile(g, [75, 25]))) / 1.35, 3.0)
    out = []
    idx, prop = find_peaks(g, prominence=k_prom * e, distance=int(4 / STEP))
    out += [(z[i], "MFS", f"pic de GR ({g[i]:.0f} API)") for i in idx]
    n = int(2.5 / STEP)
    haut = pd.Series(g).rolling(n).mean().shift(1).values
    bas = pd.Series(g[::-1]).rolling(n).mean().values[::-1]
    saut = np.nan_to_num(haut - bas)
    propre, argile, k = np.quantile(g, 0.35), np.quantile(g, 0.65), int(5 / STEP)
    for sens, kind in ((1, "TS"), (-1, "SB")):
        idx, _ = find_peaks(sens * saut, height=k_saut * e, distance=int(4 / STEP))
        for i in idx:
            sable = g[i:i + k] if kind == "TS" else g[max(0, i - k):i]
            autre = g[max(0, i - n):i] if kind == "TS" else g[i:i + n]
            if len(sable) < k // 2 or len(autre) < 2 or np.median(sable) > propre or (kind == "SB" and autre.max() < argile):
                continue
            out.append((z[i], kind, "GR remonte au-dessus d'un sable propre" if kind == "TS" else "base franche de sable propre"))
    return out, e


def evidences(well, gr, e):
    """Liste de preuves : (profondeur, type propose ou None, famille, texte, priorite de position)."""
    ev = []
    forts, _ = log_candidates(gr, 1.7, 1.5)
    faibles, _ = log_candidates(gr, 0.8, 0.9)
    ev += [(z, k, "logs", t, 3, True) for z, k, t in forts]
    ev += [(z, k, "logs", t, 4, False) for z, k, t in faibles if not any(abs(z - a) <= TOL and k == b for a, b, _ in forts)]
    f = gm[gm.well == well].sort_values("top").reset_index(drop=True)
    for r in f.itertuples():
        if r.cls == "OFFSHORE":
            s = gr.loc[r.top - 1:r.base + 1]
            z = float(s.idxmax()) if len(s) else (r.top + r.base) / 2
            ev.append((z, "MFS", "carotte", "facies offshore", 1, True))
    for i in range(len(f) - 1):
        haut, bas = f.loc[i], f.loc[i + 1]
        if abs(haut.base - bas.top) > 1.0:
            continue
        delta = RANG.get(haut.cls, 3) - RANG.get(bas.cls, 3)   # > 0 : plus marin vers le haut
        if delta >= 2:
            ev.append((bas.top, "TS", "carotte", f"approfondissement {bas.cls.lower()} -> {haut.cls.lower()}", 2, delta >= 3))
        elif delta <= -2 and haut.cls == "TIDAL CHANNEL":
            ev.append((bas.top, "SB", "carotte", f"chenal tidal sur {bas.cls.lower()}", 2, True))
    k = key(well)
    z = ow[(ow.k == k) & (ow.DATA_SOURCE == "GM09") & ow.PICK_SURF_NAME.str.contains(r"^Hugin Fm\. (?:\d+ )?VOLVE")]
    for r in z.itertuples():
        nom = re.sub(r"Hugin Fm\. | VOLVE", "", r.PICK_SURF_NAME).strip()
        ev.append((r.PICK_DEPTH, None, "zonation", f"limite de zone Equinor ({nom})", 5, False))
    b = ow[(ow.k == k) & (ow.DATA_SOURCE == "BIOS") & ow.PICK_SURF_NAME.str.match(r"SVG ")]
    for depth, g in b.groupby(b.PICK_DEPTH.round(0)):
        ev.append((float(depth), None, "biostrat", "limite biostratigraphique " + g.PICK_SURF_NAME.iloc[0].rsplit(" ", 1)[0], 6, False))
    return ev, f, z


def classer_zone(gr, z, e):
    """Une limite de zone sans autre candidate : MFS si elle porte un maximum local net de GR, sinon rien."""
    s = gr.loc[z - 4:z + 4]
    if len(s) < 8 or s.max() - s.median() < 0.8 * e:
        return None
    zm = float(s.idxmax())
    return (zm, "MFS") if abs(zm - z) <= TOL else None


def integrer(well):
    z0, z1 = iv.loc[well, "top_m"] - 15, iv.loc[well, "base_m"] + 15
    w = q[(q.WELL == well) & q.DEPTH.between(z0, z1)].dropna(subset=["GR_N"]).sort_values("DEPTH")
    grid = np.arange(w.DEPTH.min(), w.DEPTH.max(), STEP)
    gr = pd.Series(np.interp(grid, w.DEPTH, w.GR_N), index=grid).rolling(7, center=True, min_periods=1).median()
    _, e = log_candidates(gr, 1.7, 1.5)
    ev, fac, zon = evidences(well, gr, e)
    ev = [x for x in ev if grid[0] <= x[0] <= grid[-1]]
    typed = sorted([x for x in ev if x[1]], key=lambda x: (x[4], x[0]))
    surfaces, used = [], set()
    for i, x in enumerate(typed):
        if i in used:
            continue
        same = [j for j, y in enumerate(typed) if j not in used and y[1] == x[1] and abs(y[0] - x[0]) <= TOL]
        grp = [typed[j] for j in same]
        support = [y for y in ev if y[1] is None and abs(y[0] - x[0]) <= TOL]
        familles = {y[2] for y in grp + support}
        if not any(y[5] for y in grp) and len(familles) < 2:
            continue                                                      # indice faible isole : ecarte
        used.update(same)
        logs = [y for y in grp if y[2] == "logs"]
        pos = logs[0][0] if logs else grp[0][0]                           # position lue sur les logs si possible
        surfaces.append({"depth": pos, "kind": x[1], "familles": familles,
                         "preuves": [f"{y[2]} : {y[3]}" for y in grp] + [f"{y[2]} : {y[3]}" for y in support]})
    # limites de zone sans candidate typee, mais portant un maximum de GR
    muettes = 0
    for z, _, famille, texte, _, _ in [x for x in ev if x[2] == "zonation"]:
        if any(abs(s["depth"] - z) <= TOL for s in surfaces):
            continue
        c = classer_zone(gr, z, e)
        if c is None:
            muettes += 1
            continue
        surfaces.append({"depth": c[0], "kind": c[1], "familles": {"zonation", "logs"},
                         "preuves": [f"zonation : {texte}", "logs : maximum local de GR"]})
    # une seule surface par intervalle de TOL : garder la mieux appuyee
    surfaces.sort(key=lambda s: (-len(s["familles"]), s["depth"]))
    garde = []
    for s in surfaces:
        if all(abs(s["depth"] - g["depth"]) > TOL for g in garde):
            garde.append(s)
    rows = []
    for s in sorted(garde, key=lambda s: s["depth"]):
        n = len(s["familles"])
        conf = "forte" if n >= 3 else "moyenne" if n == 2 else "faible"
        near = w[w.DEPTH.between(s["depth"] - 1, s["depth"] + 1)]
        notes = list(dict.fromkeys(s["preuves"]))
        if len(near) and near.RHOB.median() > 2.45 and near.GR_N.median() < 40:
            notes.append("ATTENTION densite elevee : niveau cimente possible")
        m = ml[(ml.WELL == well)]
        up, dn = m[m.DEPTH.between(s["depth"] - 3, s["depth"])], m[m.DEPTH.between(s["depth"], s["depth"] + 3)]
        if len(up) > 3 and len(dn) > 3 and abs(up.P_SAND.mean() - dn.P_SAND.mean()) > 0.25:
            notes.append(f"derive des logs : P(sable) {dn.P_SAND.mean():.2f} -> {up.P_SAND.mean():.2f} vers le haut")
        rows.append({"depth": round(float(s["depth"]), 1), "kind": s["kind"], "confiance": conf, "n_familles": n,
                     "raison": " ; ".join(notes)})
    return pd.DataFrame(rows), w, fac, zon, muettes, {x[2] for x in ev}


def fiche(path, d, well):
    pts = dev[dev.well == well]
    pd.DataFrame({"id": np.arange(1, len(d) + 1), "profondeur_md": d.depth,
                  "tvdss": volve_picks.tvd_from_points(d.depth.values, pts).round(1), "type": d.kind,
                  "confiance": d.confiance, "raison_assistant": d.raison, "decision": "", "profondeur_geologue": "",
                  "type_geologue": "", "commentaire": ""}).to_csv(path, sep=";", decimal=",", index=False, encoding="utf-8-sig")


def vide(path):
    d = pd.read_csv(path, sep=";", dtype=str, encoding="utf-8-sig").fillna("")
    return (d["decision"].str.strip() == "").all()


# ------------------------------------------------------------------ fiches : ne jamais ecraser un travail saisi
REV, AUTRES, ARCH = OUT / "revue", OUT / "revue_autres", OUT / "archive_propositions_v1"
for dossier in (REV, OUT / "revue_algorithme"):
    for f in sorted(dossier.glob("revue_*.csv")):
        if not vide(f):
            raise SystemExit(f"{f} contient des decisions : arret, rien n'est modifie.")
        (ARCH / dossier.name).mkdir(parents=True, exist_ok=True)
        dest = ARCH / dossier.name / f.name
        if dest.exists():
            f.unlink()          # fiche vide qui va etre regeneree ; l'archive de la premiere version est conservee
        else:
            shutil.move(str(f), dest)
for f in AUTRES.glob("revue_*.csv"):
    if not vide(f):
        raise SystemExit(f"{f} contient des decisions : arret.")
AUTRES.mkdir(exist_ok=True)
REV.mkdir(exist_ok=True)

C = {"MFS": "#534AB7", "TS": "#1b9e77", "SB": "#D85A30"}
FC = {"OFFSHORE": "#7a7a7a", "MARSH": "#6b8e23", "TIDAL FLAT MUDDY": "#9c8a5a", "LOWER SHOREFACE": "#bfe3c0",
      "UPPER SHOREFACE": "#fff2a8", "TIDAL BAR": "#8fbbe0", "MOUTHBAR": "#c9a8e0", "TIDAL CHANNEL": "#ffb870",
      "TIDAL FLAT SANDY": "#e8d9a0"}
resume = []
for well in sorted(iv.index):
    if well in EXCLUS:
        continue
    d, w, fac, zon, muettes, fam = integrer(well)
    d.to_csv(INT / f"surfaces_{tag(well)}.csv", index=False)
    fiche((REV if well in H1_WELLS else AUTRES) / f"revue_{tag(well)}.csv", d, well)
    avis = "intervalle reservoir A VALIDER" if bool(iv.loc[well, "a_valider"]) else ""
    L = w.DEPTH.max() - w.DEPTH.min()
    n = max(1, int(np.ceil(L / 220)))
    edges = np.linspace(w.DEPTH.min(), w.DEPTH.max(), n + 1)
    fig, axes = plt.subplots(1, 3 * n, figsize=(max(5.6 * n, 9.5), 14), squeeze=False,
                             gridspec_kw={"width_ratios": [2.4, 1.7, 0.7] * n})
    for c in range(n):
        a, b = edges[c], edges[c + 1]
        ax = axes[0][3 * c:3 * c + 3]
        s = w[w.DEPTH.between(a, b)]
        ax[0].plot(s.GR_N, s.DEPTH, "k", lw=0.6)
        ax[0].set_xlim(0, 150)
        ax[1].plot(s.RHOB, s.DEPTH, "r", lw=0.6)
        ax[1].set_xlim(1.95, 2.95)
        t = ax[1].twiny()
        t.plot(s.NPHI, s.DEPTH, "b", lw=0.6)
        t.set_xlim(0.45, -0.15)
        t.set_ylim(b, a)
        for r in fac.itertuples():
            if r.base >= a and r.top <= b:
                ax[2].axhspan(max(r.top, a), min(r.base, b), color=FC.get(r.cls, "#ddd"))
        ax[2].set_xticks([])
        for z in zon.PICK_DEPTH:
            if a <= z <= b:
                ax[2].axhline(z, color="k", lw=0.7)
        for x in ax:
            x.set_ylim(b, a)
            x.tick_params(labelsize=7)
        for x in ax[1:]:
            x.set_yticklabels([])
        for r in d[d.depth.between(a, b)].itertuples():
            for x in ax:
                x.axhline(r.depth, color=C[r.kind], lw={"forte": 2, "moyenne": 1.2, "faible": 0.8}[r.confiance],
                          ls="--" if r.confiance == "faible" else "-")
            ax[0].text(149, r.depth, f"{r.kind} {r.depth:.1f} ({r.n_familles})", ha="right", va="bottom", fontsize=6, color=C[r.kind])
        ax[0].set_title("GR", fontsize=8)
        ax[2].set_title("GM09 / zones", fontsize=7)
    fig.suptitle(f"{well} - interpretation integree PROPOSEE (entre parentheses : nombre de familles de preuves) {avis}", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.975))
    fig.savefig(INT / f"planche_{tag(well)}.png", dpi=100)
    plt.close(fig)
    k, cc = d.kind.value_counts(), d.confiance.value_counts()
    resume.append({"puits": well, "familles_disponibles": "+".join(sorted(fam)), "MFS": int(k.get("MFS", 0)),
                   "TS": int(k.get("TS", 0)), "SB": int(k.get("SB", 0)), "forte": int(cc.get("forte", 0)),
                   "moyenne": int(cc.get("moyenne", 0)), "faible": int(cc.get("faible", 0)), "total": len(d),
                   "limites_zone_sans_expression": muettes, "avertissement": avis})
R = pd.DataFrame(resume)
R.to_csv(INT / "resume_par_puits.csv", index=False)
print(R.drop(columns=["avertissement"]).to_string(index=False))
print(f"\n{len(R)} puits, {R.total.sum()} surfaces : forte {R.forte.sum()}, moyenne {R.moyenne.sum()}, faible {R.faible.sum()}")
