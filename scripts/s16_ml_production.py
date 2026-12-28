"""S16 (bloc C) - XGBoost et Random Forest : debit d'huile avec et sans variables geologiques (test de H3).

Cible : debit d'huile des jours en marche (Sm3/j). Deux scenarios d'information :
- 'diagnostic' : variables d'exploitation du jour meme (heures, duse, pressions de fond et de tete, injection)
  et historique cumule ; estime le debit pour des conditions d'exploitation connues. Ce n'est PAS une prevision.
- 'prevision' : uniquement l'information jusqu'a la veille (debits, water cut, pressions, duse retardes ou lisses,
  injection lissee) ; peut etre compare a Arps et a la persistance.
Jeux d'entrees : A = exploitation seule ; B = A + variables geologiques statiques par puits (table S13).
Deux plans de validation : (1) temporel : entrainement < 2015-07-01, test apres ; (2) un puits laisse de cote
(tout le temps des 4 autres puits, test = periode apres 2015-07-01 du puits retenu).
ATTENTION : les variables geologiques sont constantes par puits ; avec 5 producteurs, elles ne prennent que 5 valeurs
et peuvent servir d'identifiant du puits. Seul le plan 'un puits laisse de cote' teste vraiment leur apport sur un
puits inconnu.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline

RACINE = Path(__file__).resolve().parents[1]
OUT = RACINE / "outputs"
CUT = pd.Timestamp("2015-07-01")
MAPPING = {"15/9-F-1 C": "15/9-F-1C", "15/9-F-11": "15/9-F-11 B", "15/9-F-12": "15/9-F-12",
           "15/9-F-14": "15/9-F-14", "15/9-F-15 D": "15/9-F-15 D"}
GEO = ["NTG_sable", "phi_moy_sable", "vsh_moy_sable", "perm_geom_mD", "epaisseur_utile_md_m",
       "dist_faille_3D_m", "ef1", "ef3"]
EXPL_JOUR = ["heures", "duse_pct", "p_fond", "p_tete", "t_fond", "inj_champ_sm3", "inj_champ_moy30",
             "duree_marche", "jours_depuis_fermeture", "jours_depuis_debut", "cum_huile_prec", "cum_eau_prec"]
PASSE = ["q_huile_lag1", "q_huile_lag7", "q_huile_lag30", "q_huile_moy7", "q_huile_moy30", "water_cut_lag1",
         "water_cut_moy7", "water_cut_moy30", "p_fond_moy7", "p_fond_moy30", "p_tete_moy30", "duse_pct_moy30",
         "inj_champ_moy30", "duree_marche", "jours_depuis_fermeture", "jours_depuis_debut", "cum_huile_prec", "cum_eau_prec"]
SCEN = {"diagnostic": EXPL_JOUR, "prevision": PASSE}


def charge():
    d = pd.read_csv(RACINE / "data/processed/production_propre.csv", parse_dates=["date"])
    d = d.sort_values(["puits", "date"])
    # cumuls AVANT le jour courant (evite d'inclure le volume a predire)
    d["cum_huile_prec"] = d.groupby("puits")["cum_huile_sm3"].shift(1)
    d["cum_eau_prec"] = d.groupby("puits")["cum_eau_sm3"].shift(1)
    t = pd.read_csv(OUT / "s13_table_statique.csv").set_index("puits")
    for c in GEO:
        d[c] = d["puits"].map(lambda w: t.loc[MAPPING[w], c])
    return d[(d["etat"] == "marche") & d["q_huile"].notna()].reset_index(drop=True)


def modeles(seed):
    return {
        "XGBoost": xgb.XGBRegressor(n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.8,
                                    colsample_bytree=0.8, random_state=seed, n_jobs=2),
        "RandomForest": make_pipeline(SimpleImputer(strategy="median"),
                                      RandomForestRegressor(n_estimators=300, min_samples_leaf=5, max_features=0.5,
                                                            random_state=seed, n_jobs=2)),
    }


def score(y, p):
    ss = ((y - y.mean()) ** 2).sum()
    return {"RMSE": float(np.sqrt(((y - p) ** 2).mean())), "MAE": float(np.abs(y - p).mean()),
            "R2": float(1 - ((y - p) ** 2).sum() / ss) if ss > 0 else np.nan, "n": len(y)}


def main():
    d = charge()
    lignes, importances = [], []
    for scen, base in SCEN.items():
        for jeu, cols in (("A_exploitation", base), ("B_exploitation+geologie", base + GEO)):
            for plan in ("temporel", "puits_laisse"):
                for nom in ("XGBoost", "RandomForest"):
                    pred = pd.Series(np.nan, index=d.index)
                    for seed in (0, 1, 2):
                        if plan == "temporel":
                            tr = d["date"] < CUT
                            m = modeles(seed)[nom].fit(d.loc[tr, cols], d.loc[tr, "q_huile"])
                            te = ~tr
                            pred[te] = pred[te].fillna(0) + m.predict(d.loc[te, cols]) / 3
                        else:
                            for w in d["puits"].unique():
                                tr = d["puits"] != w
                                te = (d["puits"] == w) & (d["date"] >= CUT)
                                m = modeles(seed)[nom].fit(d.loc[tr, cols], d.loc[tr, "q_huile"])
                                pred[te] = pred[te].fillna(0) + m.predict(d.loc[te, cols]) / 3
                    te = d["date"] >= CUT
                    for w, g in d[te].groupby("puits"):
                        lignes.append({"scenario": scen, "jeu": jeu, "plan": plan, "modele": nom, "puits": w,
                                       **score(g["q_huile"].to_numpy(), pred[g.index].to_numpy())})
                    lignes.append({"scenario": scen, "jeu": jeu, "plan": plan, "modele": nom, "puits": "TOUS",
                                   **score(d.loc[te, "q_huile"].to_numpy(), pred[te].to_numpy())})
                    if plan == "temporel" and nom == "XGBoost" and jeu.startswith("B"):
                        tr = d["date"] < CUT
                        m = modeles(0)["XGBoost"].fit(d.loc[tr, cols], d.loc[tr, "q_huile"])
                        for c, v in zip(cols, m.feature_importances_):
                            importances.append({"scenario": scen, "variable": c, "importance": round(float(v), 4)})
    R = pd.DataFrame(lignes)
    R.to_csv(OUT / "s16_scores.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(importances).sort_values(["scenario", "importance"], ascending=[True, False]).to_csv(
        OUT / "s16_importances.csv", index=False, encoding="utf-8-sig")

    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 200)
    tout = R[R["puits"] == "TOUS"].pivot_table(index=["scenario", "plan", "modele"], columns="jeu", values=["RMSE", "R2"])
    print(tout.round(2).to_string())
    # variation A -> B par puits (RMSE) : negatif = la geologie aide
    dlt = R.pivot_table(index=["scenario", "plan", "modele", "puits"], columns="jeu", values="RMSE")
    dlt["delta_RMSE_B_moins_A"] = dlt["B_exploitation+geologie"] - dlt["A_exploitation"]
    dlt.round(1).to_csv(OUT / "s16_delta_B_moins_A.csv", encoding="utf-8-sig")
    print("\nPuits ou la geologie reduit la RMSE (delta < 0), sur 5 :")
    print((dlt[dlt.index.get_level_values("puits") != "TOUS"]["delta_RMSE_B_moins_A"] < 0)
          .groupby(level=["scenario", "plan", "modele"]).sum().to_string())
    ref = pd.read_csv(OUT / "s15_arps_par_puits.csv")
    print("\nReferences S15 (RMSE moyenne sur les puits) : Arps %.0f, persistance %.0f"
          % (ref["RMSE_Arps"].mean(), ref["RMSE_persistance"].mean()))
    print(pd.DataFrame(importances).query("variable in @GEO").sort_values("importance", ascending=False).head(8).to_string())


if __name__ == "__main__":
    main()
