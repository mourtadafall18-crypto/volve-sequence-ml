"""S11a (bloc B) - qualite du reservoir par cortege (test de H2).

H2 : argilosite, porosite et epaisseur utile different entre corteges.
Corteges : ceux proposes en S8 (outputs/s8_corteges_proposes.csv), intervalles de type '?' exclus.
Puits : ceux retenus en S10 (intervalle Hugin fiable).
Unite statistique : bloc de 1 m (moyenne des echantillons), car les echantillons
a 0.1-0.15 m sont tres autocorreles. Tests : Kruskal-Wallis par puits ; puis, entre puits,
test de Wilcoxon apparie sur les moyennes par puits. Les p-values ne sont pas corrigees
(famille de tests listee dans le fichier). Attention : les corteges viennent d'une
analyse du GR, donc une difference de Vsh (egalement derivee du GR) est en partie circulaire ;
la porosite (densite) est le critere le moins circulaire.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

RACINE = Path(__file__).resolve().parents[1]
OUT = RACINE / "outputs"
VARS = ["VSH", "PHIF", "SW"]


def charge_puits(puits):
    f = OUT / f"s10_logs_{puits.replace('/', '_').replace(' ', '')}.csv"
    return pd.read_csv(f) if f.exists() else None


def blocs(df, taille=1.0):
    df = df.copy()
    df["b"] = np.floor(df["depth"] / taille)
    g = df.groupby("b").agg(VSH=("VSH", "mean"), PHIF=("PHIF", "mean"), SW=("SW", "mean"),
                            SABLE=("SABLE", "mean"), UTILE=("UTILE", "mean"), n=("depth", "size"))
    return g[g["n"] >= 3]


def main():
    pet = pd.read_csv(OUT / "s10_petrophysique_par_puits.csv")
    retenus = set(pet[(pet["statut"] == "ok") & (pet["retenu"] == 1)]["puits"])
    tr = pd.read_csv(OUT / "s8_corteges_proposes.csv")
    tr = tr[tr["tract"].isin(["TST", "HST", "LST"]) & tr["well"].isin(retenus)]
    lignes, blocs_all = [], []
    for puits, t in tr.groupby("well"):
        df = charge_puits(puits)
        if df is None:
            continue
        for _, r in t.iterrows():
            a, b = sorted([r["depth_top"], r["depth_base"]])
            sel = df[(df["depth"] >= a) & (df["depth"] < b)]
            if len(sel) < 6:
                continue
            g = blocs(sel)
            g["puits"], g["tract"] = puits, r["tract"]
            blocs_all.append(g)
    B = pd.concat(blocs_all).reset_index(drop=True)
    B.to_csv(OUT / "s11a_blocs_1m.csv", index=False)

    res = B.groupby(["puits", "tract"]).agg(
        n_blocs=("VSH", "size"), VSH=("VSH", "mean"), PHIF=("PHIF", "mean"),
        SW=("SW", "mean"), NTG=("SABLE", "mean"), utile=("UTILE", "mean")).round(3).reset_index()
    res.to_csv(OUT / "s11a_stats_par_cortege.csv", index=False, encoding="utf-8-sig")
    print(res.to_string())

    tests = []
    for puits, g in B.groupby("puits"):
        classes = [x for x in ("TST", "HST", "LST") if (g["tract"] == x).sum() >= 5]
        if len(classes) < 2:
            continue
        for v in VARS:
            groupes = [g[g["tract"] == c][v].dropna() for c in classes]
            h, p = stats.kruskal(*groupes)
            tests.append({"niveau": puits, "variable": v, "classes": "/".join(classes),
                          "n": sum(len(x) for x in groupes), "stat": round(h, 2), "p": round(p, 4)})
    # entre puits : moyenne par puits et cortege, Wilcoxon apparie TST vs HST
    m = B.groupby(["puits", "tract"])[VARS + ["SABLE"]].mean().reset_index()
    for a, b in (("TST", "HST"), ("LST", "HST"), ("LST", "TST")):
        pa = m[m["tract"] == a].set_index("puits")
        pb = m[m["tract"] == b].set_index("puits")
        com = pa.index.intersection(pb.index)
        for v in VARS + ["SABLE"]:
            if len(com) >= 5:
                try:
                    w, p = stats.wilcoxon(pa.loc[com, v], pb.loc[com, v])
                except ValueError:
                    continue
                tests.append({"niveau": f"entre puits {a} vs {b}", "variable": v, "classes": f"{a}/{b}",
                              "n": len(com), "stat": round(w, 2), "p": round(p, 4),
                              "diff_moy": round((pa.loc[com, v] - pb.loc[com, v]).mean(), 3)})
    T = pd.DataFrame(tests)
    T.to_csv(OUT / "s11a_tests_H2.csv", index=False, encoding="utf-8-sig")
    print(T.to_string())
    print("\nNombre de tests :", len(T), "; significatifs a 5 % sans correction :", int((T["p"] < .05).sum()),
          "; a 5 %/n (Bonferroni) :", int((T["p"] < .05 / len(T)).sum()))
    print("\nBlocs par cortege :", B["tract"].value_counts().to_dict(), "; puits :", B["puits"].nunique())


if __name__ == "__main__":
    main()
