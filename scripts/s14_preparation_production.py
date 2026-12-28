"""S14 (bloc C) - preparation des series de production (donnees journalieres de Volve).

Regles de nettoyage (toutes comptees et ecrites dans outputs/s14_nettoyage.csv) :
- une ligne par puits et par jour (aucun doublon dans la source) ;
- ON_STREAM_HRS > 24 : ramene a 24 et signale ; volume d'eau negatif : mis a vide et signale ;
- etat du jour : 'marche' (heures > 0), 'ferme' (heures = 0), 'sans_donnee' (heures vides) ;
- debit corrige = volume / heures * 24 (debit pendant la marche), uniquement les jours 'marche' ;
- les jours fermes gardent leurs volumes (nuls) ; la ligne n'est pas supprimee, pour que les
  fermetures restent une information (variables 'jours_depuis_fermeture', 'duree_marche').
Variables derivees : water cut, GOR, cumuls, injection de champ (somme des injecteurs F-4 et F-5),
retards (1, 7, 30 j) et moyennes glissantes (7, 30 j), calculees puits par puits SANS regarder le futur.
Sorties : data/processed/production_propre.csv, outputs/s14_*.csv, s14_series.png
Projet : le champ est produit par 5 puits producteurs (F-1C, F-11, F-12, F-14, F-15D) et 2 injecteurs.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RACINE = Path(__file__).resolve().parents[1]
XLS = RACINE.parent / "Volve production data.xlsx"
OUT = RACINE / "outputs"
PRODUCTEURS = ["15/9-F-1 C", "15/9-F-11", "15/9-F-12", "15/9-F-14", "15/9-F-15 D"]
INJECTEURS = ["15/9-F-4", "15/9-F-5"]


def main():
    d = pd.read_excel(XLS, sheet_name="Daily Production Data")
    d = d.rename(columns={"NPD_WELL_BORE_NAME": "puits", "DATEPRD": "date", "ON_STREAM_HRS": "heures",
                          "AVG_DOWNHOLE_PRESSURE": "p_fond", "AVG_DOWNHOLE_TEMPERATURE": "t_fond",
                          "AVG_WHP_P": "p_tete", "AVG_CHOKE_SIZE_P": "duse_pct", "BORE_OIL_VOL": "huile_sm3",
                          "BORE_GAS_VOL": "gaz_sm3", "BORE_WAT_VOL": "eau_sm3", "BORE_WI_VOL": "inj_eau_sm3"})
    d["date"] = pd.to_datetime(d["date"])
    nett = []
    nett.append(("lignes source", len(d)))
    nett.append(("doublons puits-date", int(d.duplicated(["puits", "date"]).sum())))
    n24 = int((d["heures"] > 24).sum()); d["heures_corrigees"] = (d["heures"] > 24)
    d["heures"] = d["heures"].clip(upper=24); nett.append(("heures > 24 ramenees a 24", n24))
    neg = int((d["eau_sm3"] < 0).sum()); d.loc[d["eau_sm3"] < 0, "eau_sm3"] = np.nan
    nett.append(("volumes d'eau negatifs mis a vide", neg))
    d["etat"] = np.where(d["heures"].isna(), "sans_donnee", np.where(d["heures"] > 0, "marche", "ferme"))
    nett.append(("jours fermes avec volume > 0 (anomalie)", int(((d["etat"] == "ferme") & ((d["huile_sm3"] > 0) | (d["eau_sm3"] > 0))).sum())))

    # injection de champ : somme des injecteurs, par date
    inj = d[d["puits"].isin(INJECTEURS)].groupby("date")["inj_eau_sm3"].sum(min_count=1).rename("inj_champ_sm3")
    p = d[d["puits"].isin(PRODUCTEURS)].copy().sort_values(["puits", "date"])
    p = p.merge(inj, on="date", how="left")
    # calendrier complet par puits : un jour manquant est une information, on le garde vide
    pieces = []
    for w, g in p.groupby("puits"):
        g = g.set_index("date").reindex(pd.date_range(g["date"].min(), g["date"].max(), freq="D"))
        g["puits"] = w; g["etat"] = g["etat"].fillna("sans_donnee"); g.index.name = "date"
        pieces.append(g.reset_index())
    p = pd.concat(pieces, ignore_index=True)
    nett.append(("jours ajoutes pour completer le calendrier", int(p["heures"].isna().sum() - d[d["puits"].isin(PRODUCTEURS)]["heures"].isna().sum())))
    p["inj_champ_sm3"] = p["inj_champ_sm3"].fillna(0)

    m = p["etat"] == "marche"
    for c, n in (("huile_sm3", "q_huile"), ("eau_sm3", "q_eau"), ("gaz_sm3", "q_gaz")):
        p[n] = np.where(m, p[c] / p["heures"] * 24, np.nan)
    liq = p["q_huile"] + p["q_eau"]
    p["water_cut"] = np.where(m & (liq > 0), p["q_eau"] / liq, np.nan)
    p["gor"] = np.where(m & (p["q_huile"] > 0), p["q_gaz"] / p["q_huile"], np.nan)
    p["cum_huile_sm3"] = p.groupby("puits")["huile_sm3"].transform(lambda s: s.fillna(0).cumsum())
    p["cum_eau_sm3"] = p.groupby("puits")["eau_sm3"].transform(lambda s: s.fillna(0).cumsum())
    p["jours_depuis_debut"] = p.groupby("puits").cumcount()

    # fermetures : duree de la marche en cours et jours depuis la derniere fermeture
    def durees(g):
        marche = (g["etat"] == "marche").astype(int)
        grp = (marche == 0).cumsum()
        g = g.copy(); g["duree_marche"] = marche.groupby(grp).cumsum()
        ferme = (g["etat"] != "marche")
        g["jours_depuis_fermeture"] = (~ferme).groupby(ferme.cumsum()).cumsum()
        return g
    p = pd.concat([durees(g) for _, g in p.groupby("puits")]).reset_index(drop=True)

    # retards et moyennes glissantes : uniquement sur le passe
    for w, idx in p.groupby("puits").groups.items():
        g = p.loc[idx]
        for c in ("q_huile", "water_cut", "p_fond", "p_tete", "duse_pct"):
            for k in (1, 7, 30):
                p.loc[idx, f"{c}_lag{k}"] = g[c].shift(k)
            for k in (7, 30):
                p.loc[idx, f"{c}_moy{k}"] = g[c].shift(1).rolling(k, min_periods=max(2, k // 3)).mean()
        p.loc[idx, "inj_champ_moy30"] = g["inj_champ_sm3"].shift(1).rolling(30, min_periods=10).mean()
    # cible : debit d'huile du jour (apres nettoyage) ; la cible utilisee en S16 sera le debit des jours en marche

    cols = ["date", "puits", "etat", "heures", "heures_corrigees", "p_fond", "t_fond", "p_tete", "duse_pct",
            "huile_sm3", "eau_sm3", "gaz_sm3", "q_huile", "q_eau", "q_gaz", "water_cut", "gor",
            "cum_huile_sm3", "cum_eau_sm3", "inj_champ_sm3", "duree_marche", "jours_depuis_fermeture", "jours_depuis_debut"]
    cols += [c for c in p.columns if "_lag" in c or "_moy" in c]
    (RACINE / "data/processed").mkdir(parents=True, exist_ok=True)
    p[cols].to_csv(RACINE / "data/processed/production_propre.csv", index=False)

    res = p.groupby("puits").agg(
        debut=("date", "min"), fin=("date", "max"), jours=("date", "size"),
        jours_marche=("etat", lambda x: int((x == "marche").sum())),
        jours_fermes=("etat", lambda x: int((x == "ferme").sum())),
        jours_sans_donnee=("etat", lambda x: int((x == "sans_donnee").sum())),
        huile_cumulee_Msm3=("huile_sm3", lambda x: round(x.sum() / 1e6, 3)),
        wc_final=("water_cut", lambda x: round(x.dropna().iloc[-30:].mean(), 2) if x.notna().any() else np.nan),
        p_fond_dispo=("p_fond", lambda x: round(float(x.notna().mean()), 2)))
    res.to_csv(OUT / "s14_resume_par_puits.csv", encoding="utf-8-sig")
    pd.DataFrame(nett, columns=["controle", "valeur"]).to_csv(OUT / "s14_nettoyage.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 250)
    print(res.to_string()); print(pd.DataFrame(nett).to_string(index=False, header=False))

    fig, ax = plt.subplots(3, 1, figsize=(11, 9), sharex=True)
    for w, g in p.groupby("puits"):
        ax[0].plot(g["date"], g["q_huile"].rolling(30, min_periods=5).mean(), label=w, lw=.9)
        ax[1].plot(g["date"], g["water_cut"].rolling(30, min_periods=5).mean(), lw=.9)
    ax[2].plot(inj.index, inj.rolling(30, min_periods=5).mean(), "k", lw=.9)
    ax[0].set_ylabel("huile (Sm3/j en marche)"); ax[1].set_ylabel("water cut"); ax[2].set_ylabel("injection de champ (Sm3/j)")
    ax[0].legend(fontsize=7); plt.tight_layout(); plt.savefig(OUT / "s14_series.png", dpi=110)


if __name__ == "__main__":
    main()
