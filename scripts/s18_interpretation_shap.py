"""S18 (bloc C) - interpretation : SHAP des modeles de S16 et lien geologie-production.

1. SHAP (TreeExplainer) du XGBoost et du Random Forest du jeu B (exploitation + geologie), entraines avant le
   2015-07-01 et expliques sur la periode de test, pour les scenarios 'prevision' et 'diagnostic'. Les variables sont
   regroupees en trois familles : passe (debits, water cut retardes), exploitation du jour, geologie statique.
   Un SHAP eleve pour une variable geologique ne prouve PAS un effet geologique : elles ne prennent que 5 valeurs
   (une par puits) et peuvent servir d'identifiant du puits (voir le test : part de la variance entre puits).
2. Lien geologie-production (description, 5 puits, aucune statistique inferentielle) : venue d'eau, debit,
   cumul, face aux proprietes statiques et a la distance aux failles.
Sorties : outputs/s18_*.csv, s18_shap_*.png
"""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import shap
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
import s16_ml_production as s16

OUT, CUT = s16.OUT, s16.CUT
PASSE_VARS = {"q_huile_lag1", "q_huile_lag7", "q_huile_lag30", "q_huile_moy7", "q_huile_moy30", "water_cut_lag1",
              "water_cut_moy7", "water_cut_moy30", "p_fond_moy7", "p_fond_moy30", "p_tete_moy30", "duse_pct_moy30",
              "cum_huile_prec", "cum_eau_prec", "jours_depuis_debut", "inj_champ_moy30"}


def famille(v):
    if v in s16.GEO:
        return "geologie"
    return "passe_et_historique" if v in PASSE_VARS else "exploitation_du_jour"


def main():
    d = s16.charge()
    tr, te = d["date"] < CUT, d["date"] >= CUT
    lignes, graphiques = [], []
    for scen, base in s16.SCEN.items():
        cols = base + s16.GEO
        for nom in ("XGBoost", "RandomForest"):
            m = s16.modeles(0)[nom].fit(d.loc[tr, cols], d.loc[tr, "q_huile"])
            Xt = d.loc[te, cols]
            if nom == "RandomForest":
                Xt = Xt.sample(600, random_state=0)
                est = m.steps[-1][1]; Xe = pd.DataFrame(m.steps[0][1].transform(Xt), columns=cols, index=Xt.index)
            else:
                est, Xe = m, Xt
            sv = shap.TreeExplainer(est).shap_values(Xe)
            sv = pd.DataFrame(sv, columns=cols, index=Xe.index)
            imp = sv.abs().mean().rename("mean_abs_shap").reset_index().rename(columns={"index": "variable"})
            imp["famille"] = imp["variable"].map(famille); imp["scenario"] = scen; imp["modele"] = nom
            lignes.append(imp)
            fam = imp.groupby("famille")["mean_abs_shap"].sum()
            print(f"{scen:10s} {nom:12s} part des familles :", (fam / fam.sum()).round(2).to_dict())
            # la geologie sert-elle d'identifiant ? part de la variance du SHAP geologique expliquee par le puits
            geo = sv[s16.GEO].sum(axis=1)
            w = d.loc[Xe.index, "puits"]
            ss_tot = ((geo - geo.mean()) ** 2).sum()
            ss_ent = (geo.groupby(w).transform("mean").sub(geo.mean()) ** 2).sum()
            entre = ss_ent / ss_tot if ss_tot > 0 else np.nan   # eta carre : part expliquee par l'identite du puits
            lignes.append(pd.DataFrame([{"variable": "(variance SHAP geologie expliquee par le puits)", "mean_abs_shap": float(entre),
                                         "famille": "diagnostic", "scenario": scen, "modele": nom}]))
            if nom == "XGBoost":
                plt.figure(figsize=(8, 6))
                shap.summary_plot(sv.to_numpy(), Xe, max_display=14, show=False)
                plt.title(f"SHAP XGBoost, jeu B, scenario {scen}"); plt.tight_layout()
                plt.savefig(OUT / f"s18_shap_{scen}.png", dpi=110); plt.close()
    R = pd.concat(lignes, ignore_index=True)
    R.to_csv(OUT / "s18_shap_importances.csv", index=False, encoding="utf-8-sig")
    print("\nTop variables (XGBoost, prevision) :")
    print(R[(R.scenario == "prevision") & (R.modele == "XGBoost") & (R.famille != "diagnostic")].nlargest(8, "mean_abs_shap")[["variable", "famille", "mean_abs_shap"]].round(1).to_string(index=False))
    print("\nVariance du SHAP geologique expliquee par l'identite du puits :")
    print(R[R.famille == "diagnostic"][["scenario", "modele", "mean_abs_shap"]].round(2).to_string(index=False))

    # --- lien geologie - production (description)
    prod = pd.read_csv(s16.RACINE / "data/processed/production_propre.csv", parse_dates=["date"])
    stat = pd.read_csv(OUT / "s13_table_statique.csv").set_index("puits")
    ligs = []
    for w, g in prod.groupby("puits"):
        g = g.sort_values("date")
        wc = g.set_index("date")["water_cut"].rolling(30, min_periods=10).mean()
        venue = wc[wc > 0.5].index.min()
        q = g.set_index("date")["q_huile"].rolling(30, min_periods=10).mean()
        s = stat.loc[s16.MAPPING[w]]
        ligs.append({"puits": w, "date_debut": g["date"].min().date(),
                     "jours_avant_wc_50pct": (venue - g["date"].min()).days if pd.notna(venue) else np.nan,
                     "pic_debit_30j_Sm3j": round(q.max()), "huile_cumulee_Msm3": round(g["huile_sm3"].sum() / 1e6, 2),
                     "NTG": s["NTG_sable"], "phi": s["phi_moy_sable"], "vsh": s["vsh_moy_sable"],
                     "perm_geom_mD": s["perm_geom_mD"], "dist_faille_m": s["dist_faille_3D_m"],
                     "conditions_initiales": s["conditions_initiales"]})
    Lg = pd.DataFrame(ligs)
    Lg.to_csv(OUT / "s18_geologie_production.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 250)
    print("\nGeologie et production (5 puits) :"); print(Lg.to_string(index=False))
    num = Lg.drop(columns=["puits", "date_debut"]).astype(float)
    print("\nCorrelations de rang (Spearman), 5 puits, a titre indicatif :")
    print(num.corr(method="spearman")[["jours_avant_wc_50pct", "pic_debit_30j_Sm3j", "huile_cumulee_Msm3"]].round(2).to_string())


if __name__ == "__main__":
    main()
