"""S18c - PLT de 15/9-F-12, F-14 et F-11 B : part du debit par zone perforee, comparee a la geologie calculee.

Debit d'une zone = debit cumule juste au-dessus de la zone moins celui juste au-dessus de la suivante
(coupures au milieu des intervalles non perfores ; sous la derniere, tout revient a la derniere zone).
Campagnes : "premiere" = mars 2009 (F-12, F-14, 3 debits) et octobre 2015 (F-11 B, 1 debit) ;
"seconde" = fichiers 302A/B/C (date non ecrite dans les fichiers ; traces PLT de septembre 2010).
Seules les PARTS sont comparees. Une permeabilite predit un debit de LIQUIDE ; l'huile est donnee aussi.
Le choix du liquide a ete fait apres les resultats en huile de F-12 et F-14 ; il a ete applique sans
changement a F-11 B. F-11 B : les zones 7 et 8 sont reunies (zone 8 non diagraphiee jusqu'au bout).
Comparaison exploratoire : 3 puits, peu de zones.
Sorties : outputs/s18c_plt_parts.csv, s18c_plt_vs_geologie.csv, s18c_plt_scores.csv, s18c_plt.png
"""
import io
import itertools
import zipfile
from pathlib import Path

import lasio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RACINE = Path(__file__).resolve().parents[1]
OUT = RACINE / "outputs"
# puits : dossier, archive, debits de l'archive, passes 302, zones reunies
PUITS = {"15/9-F-12": ("F-12", "2009", ("LR", "MR", "HR"), ("302A", "302B"), {}),
         "15/9-F-14": ("F-14", "2009", ("LR", "MR", "HR"), ("302A", "302B", "302C"), {}),
         "15/9-F-11 B": ("F-11B", "2015", ("HR",), (), {8: 7})}
PREDICTEURS = {"part_kh_calcule": "kh calculé", "part_h_phi": "h·phi", "part_longueur": "longueur",
               "part_egale": "parts égales"}


def releves(court, annee, debits, passes):
    dossier = RACINE.parent / "PLT" / court
    z = zipfile.ZipFile(dossier / f"{court}_{annee}.zip")
    for nom in debits:
        d = lasio.read(io.StringIO(z.read(f"{nom}_{court}_{annee}.las").decode("latin1"))).df()
        yield "premiere", f"{annee} {nom}", d["QOZT"], d["QTZT"]
    for run in passes:
        d = lasio.read(dossier / f"{court.replace('-', '')}_PLT_{run}.LAS").df()
        d.columns = [c.upper().split("-")[-1] for c in d.columns]
        yield "seconde", f"2010 {run}", d["QOIL"], d["QTOT"]


def parts(q, zones):
    hauts, bases = zones["top_md"].to_numpy(), zones["base_md"].to_numpy()
    coupes = [(hauts[0] - 3.0, 1.5)] + [((b + h) / 2, min(1.5, (h - b) / 2)) for b, h in zip(bases[:-1], hauts[1:])]
    v = np.array([q.loc[c - w:c + w].median() for c, w in coupes] + [0.0])
    if np.isnan(v).any():
        raise ValueError(f"debit manquant a une coupure : {v}")
    return (v[:-1] - v[1:]) / v[0]


def geologie(puits, zones):
    """kh, h.phi et longueur sur les intervalles perfores (zones reunies : somme des intervalles)."""
    logs = pd.read_csv(OUT / f"s10_logs_{puits.replace('/', '_').replace(' ', '')}.csv")
    lignes = []
    for r in zones.itertuples():
        s = logs[(logs["depth"] >= r.top_md) & (logs["depth"] <= r.base_md)].dropna(subset=["PHIF", "VSH"])
        lignes.append({"groupe": r.groupe, "top_md": r.top_md, "base_md": r.base_md, "longueur_m": r.longueur_m,
                       "kh": float((10 ** (8 * s["PHIF"] - 9 * s["VSH"] + 2)).mean() * r.longueur_m),
                       "h_phi": float(s["PHIF"].mean() * r.longueur_m)})
    g = pd.DataFrame(lignes).groupby("groupe").agg(
        top_md=("top_md", "min"), base_md=("base_md", "max"), longueur_m=("longueur_m", "sum"),
        kh=("kh", "sum"), h_phi=("h_phi", "sum"))
    g["part_longueur"] = g["longueur_m"] / g["longueur_m"].sum()
    g["part_h_phi"] = g["h_phi"] / g["h_phi"].sum()
    g["part_kh_calcule"] = g["kh"] / g["kh"].sum()
    g["part_egale"] = 1 / len(g)
    return g


def main():
    toutes = pd.read_csv(OUT / "s18b_zones_perforees.csv")
    detail, tables = [], []
    for puits, (court, annee, debits, passes, reunies) in PUITS.items():
        zones = toutes[toutes["puits"] == puits].sort_values("top_md").copy()
        zones["groupe"] = zones["zone"].replace(reunies)
        g = geologie(puits, zones)
        lignes = []
        for campagne, nom, huile, total in releves(court, annee, debits, passes):
            vo, vt = parts(huile, g), parts(total, g)
            lignes += [{"puits": puits, "campagne": campagne, "releve": nom, "zone": int(z),
                        "part_huile": float(a), "part_liquide": float(b)} for z, a, b in zip(g.index, vo, vt)]
        p = pd.DataFrame(lignes)
        detail.append(p)
        m = p.groupby(["campagne", "zone"])[["part_huile", "part_liquide"]].mean()
        for campagne in m.index.get_level_values(0).unique():
            t = g.join(m.loc[campagne]).reset_index().rename(columns={"groupe": "zone"})
            t.insert(0, "puits", puits)
            t.insert(1, "campagne", campagne)
            tables.append(t)
    p, g = pd.concat(detail), pd.concat(tables, ignore_index=True)
    p.round(3).to_csv(OUT / "s18c_plt_parts.csv", index=False, encoding="utf-8-sig")
    g.drop(columns=["kh", "h_phi"]).round(3).to_csv(OUT / "s18c_plt_vs_geologie.csv", index=False,
                                                    encoding="utf-8-sig")

    scores = []
    for (campagne, puits), d in g.groupby(["campagne", "puits"], sort=False):
        for fluide in ("liquide", "huile"):
            y = d[f"part_{fluide}"]
            for c, nom in PREDICTEURS.items():
                ligne = {"campagne": campagne, "puits": puits, "fluide": fluide, "predicteur": nom,
                         "zones": len(d), "erreur_abs_moyenne": float((d[c] - y).abs().mean())}
                if c != "part_egale":
                    rx, ry = d[c].rank().to_numpy(), y.rank().to_numpy()
                    obs = np.corrcoef(rx, ry)[0, 1]
                    nulle = [np.corrcoef(np.array(q), ry)[0, 1] for q in itertools.permutations(rx)]
                    ligne["rho"] = float(obs)
                    ligne["p_permutation"] = float(np.mean(np.array(nulle) >= obs - 1e-9))
                scores.append(ligne)
    s = pd.DataFrame(scores)
    s.round(4).to_csv(OUT / "s18c_plt_scores.csv", index=False, encoding="utf-8-sig")

    fig, axes = plt.subplots(3, 1, figsize=(10, 10.5))
    couleurs = {"Liquide mesuré (2009 ; 2015 pour F-11 B)": "C0", "Liquide mesuré 2010": "C1",
                "kh calculé (formule)": "C2", "h·phi": "C3", "Longueur": "C4"}
    for ax, puits in zip(axes, PUITS):
        d = g[g["puits"] == puits]
        a = d[d["campagne"] == "premiere"]
        series = [(a["part_liquide"], "Liquide mesuré (2009 ; 2015 pour F-11 B)")]
        if (d["campagne"] == "seconde").any():
            series.append((d[d["campagne"] == "seconde"]["part_liquide"], "Liquide mesuré 2010"))
        series += [(a["part_kh_calcule"], "kh calculé (formule)"), (a["part_h_phi"], "h·phi"),
                   (a["part_longueur"], "Longueur")]
        x = np.arange(len(a))
        for i, (v, nom) in enumerate(series):
            ax.bar(x + (i - (len(series) - 1) / 2) * 0.16, 100 * v.to_numpy(), 0.16, label=nom, color=couleurs[nom])
        ax.set_xticks(x, [f"Zone {r.zone}\n{r.top_md:.0f} m" for r in a.itertuples()])
        ax.set_ylabel("Part du total (%)")
        ax.set_title(f"{puits} : débit de liquide mesuré par zone et géologie")
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "s18c_plt.png", dpi=150)

    pd.set_option("display.width", 200)
    print(g[g["puits"] == "15/9-F-11 B"][["zone", "top_md", "part_longueur", "part_h_phi", "part_kh_calcule",
                                          "part_liquide", "part_huile"]].round(3).to_string(index=False))
    print(s[s["fluide"] == "liquide"].drop(columns="fluide").round(3).to_string(index=False))


if __name__ == "__main__":
    main()
