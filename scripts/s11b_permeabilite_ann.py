"""S11b (bloc B) - permeabilite : reseau de neurones qui reproduit KLOGH d'Equinor.

IMPORTANT (a dire dans tout compte rendu) : aucune mesure de perméabilité sur carotte n'est
disponible sous forme numerique. La cible est la courbe KLOGH des fichiers CPI d'Equinor
(15/9-19 SR, 19A, 19 BT2), qui est elle-meme calculee par une formule fixe
(log10 K = 8*PHIF - 9*VSH + 2 pour la Hugin), ajustee par Equinor sur des carottes.
Le modele apprend donc le produit petrophysique d'Equinor a partir des diagraphies brutes,
pas la perméabilité mesuree. Validation : un puits laisse de cote a tour de role (3 puits).
Entrees : GR, RHOB, NPHI, log10(RDEP). Cible : log10(KLOGH), sables (SAND_FLAG=1) de la Hugin.
Comparaisons : (a) moyenne du jeu d'entrainement, (b) la formule Equinor appliquee a notre
S10 (PHIF densite, Vsh GR), (c) regression lineaire sur les memes entrees.
"""
from pathlib import Path
import sqlite3
import numpy as np
import pandas as pd
import lasio
from sklearn.neural_network import MLPRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import r2_score, mean_squared_error

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from bloca.intervalles import intervalles_b

RACINE = Path(__file__).resolve().parents[1]
OUT = RACINE / "outputs"
CPI = {"15/9-19 S&SR": "15_9-19 S&SR/15_9-19_SR_CPI.las",
       "15/9-19A": "15_9-19A/15_9-19_A_CPI.las",
       "15/9-19B&BT2": "15_9-19B&BT2/15_9-19_BT2_CPI.las"}
FEATS = ["GR", "RHOB", "NPHI", "LRDEP"]


def jeu(con, puits, fichier):
    cpi = lasio.read(RACINE / "data/raw/volve" / fichier).df().reset_index()
    cpi = cpi.rename(columns={cpi.columns[0]: "depth"})
    cpi = cpi[["depth", "KLOGH", "SAND_FLAG"]].dropna()
    cpi = cpi[(cpi["SAND_FLAG"] == 1) & (cpi["KLOGH"] > 0)]
    iv = pd.read_sql("select top_m, base_m from intervalles_reservoir where well=?", con, params=(puits,)).iloc[0]
    cpi = cpi[(cpi["depth"] >= iv["top_m"]) & (cpi["depth"] <= iv["base_m"])]
    lg = pd.read_sql("select depth, mnemonic, value from curves where well=? and mnemonic in "
                     "('GR','RHOB','NPHI','RDEP') and depth between ? and ?", con,
                     params=(puits, iv["top_m"], iv["base_m"]))
    w = lg.pivot_table(index="depth", columns="mnemonic", values="value", aggfunc="mean").dropna().reset_index()
    w["LRDEP"] = np.log10(w["RDEP"].clip(lower=0.05))
    w = w.sort_values("depth")
    d = pd.merge_asof(cpi.sort_values("depth"), w, on="depth", tolerance=0.08, direction="nearest").dropna()
    d["puits"] = puits
    d["logK"] = np.log10(d["KLOGH"])
    # formule Equinor appliquee a notre petrophysique (S10)
    gmin = np.percentile(d["GR"], 5)
    vsh = ((d["GR"] - gmin) / (120 - gmin)).clip(0, 1)
    phi = ((2.65 - d["RHOB"]) / 1.75).clip(0, 0.45)
    d["logK_formule"] = 8 * phi - 9 * vsh + 2
    return d


def main():
    con = sqlite3.connect(RACINE / "data/processed/bloc_a.db")
    D = pd.concat([jeu(con, p, f) for p, f in CPI.items()], ignore_index=True)
    print(D.groupby("puits")["logK"].describe().round(2))
    res, pred_all = [], []
    for test in CPI:
        tr, te = D[D["puits"] != test], D[D["puits"] == test]
        base = np.full(len(te), tr["logK"].mean())
        lin = make_pipeline(StandardScaler(), Ridge(1.0)).fit(tr[FEATS], tr["logK"])
        preds = []
        for seed in range(5):
            ann = make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=(32, 16), alpha=1e-2, early_stopping=True,
                                max_iter=800, random_state=seed)).fit(tr[FEATS], tr["logK"])
            preds.append(ann.predict(te[FEATS]))
        p_ann = np.mean(preds, axis=0)
        for nom, p in (("moyenne_entrainement", base), ("formule_Equinor_sur_S10", te["logK_formule"]),
                       ("regression_lineaire", lin.predict(te[FEATS])), ("ANN", p_ann)):
            res.append({"puits_test": test, "modele": nom, "n": len(te),
                        "R2": round(r2_score(te["logK"], p), 3),
                        "RMSE_decades": round(mean_squared_error(te["logK"], p) ** .5, 3),
                        "biais_decades": round(float(np.mean(p - te["logK"])), 3)})
        out = te[["puits", "depth", "logK"]].copy(); out["ann"] = p_ann; pred_all.append(out)
    R = pd.DataFrame(res)
    R.to_csv(OUT / "s11b_permeabilite_scores.csv", index=False, encoding="utf-8-sig")
    pd.concat(pred_all).to_csv(OUT / "s11b_permeabilite_predictions.csv", index=False)
    print(R.to_string())
    print(R.groupby("modele")[["R2", "RMSE_decades"]].mean().round(3))


if __name__ == "__main__":
    main()
