"""S15 (bloc C) - declin d'Arps par puits : prevision de reference pour comparer le ML et le DL.

Decoupage temporel commun a tout le bloc C : entrainement < 2015-07-01, test >= 2015-07-01
(jours en marche seulement). L'ajustement d'Arps n'utilise QUE la periode d'entrainement.
Modele : q(t) = qi / (1 + b*Di*t)^(1/b), t en jours depuis le pic de debit lisse ; b entre 0 (exponentiel) et 1
(harmonique), ajuste sur le debit d'huile des jours en marche (moyenne glissante 14 j, apres le pic).
Previsions comparees a : (a) persistance (moyenne des 30 derniers jours d'entrainement), (b) Arps.
Mapping : le producteur '15/9-F-11' de la production correspond a 15/9-F-11 B de la table statique (confirme).
Attention : Arps suppose une exploitation constante ; les fermetures, l'injection et la montee du water cut le mettent en defaut.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import curve_fit
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RACINE = Path(__file__).resolve().parents[1]
OUT = RACINE / "outputs"
CUT = pd.Timestamp("2015-07-01")
MAPPING = {"15/9-F-1 C": "15/9-F-1C", "15/9-F-11": "15/9-F-11 B", "15/9-F-12": "15/9-F-12",
           "15/9-F-14": "15/9-F-14", "15/9-F-15 D": "15/9-F-15 D"}


def arps(t, qi, di, b):
    return qi / (1 + b * di * t) ** (1 / b)


def metriques(y, p):
    y, p = np.asarray(y), np.asarray(p)
    ok = ~np.isnan(y) & ~np.isnan(p)
    y, p = y[ok], p[ok]
    ss = ((y - y.mean()) ** 2).sum()
    return {"n": len(y), "RMSE": float(np.sqrt(((y - p) ** 2).mean())), "MAE": float(np.abs(y - p).mean()),
            "R2": float(1 - ((y - p) ** 2).sum() / ss) if ss > 0 else np.nan}


def main():
    d = pd.read_csv(RACINE / "data/processed/production_propre.csv", parse_dates=["date"])
    lignes, fig = [], plt.subplots(5, 1, figsize=(11, 14), sharex=False)[0]
    ax = fig.axes
    for k, (w, g) in enumerate(d.groupby("puits")):
        g = g.sort_values("date")
        tr = g[(g["date"] < CUT) & (g["etat"] == "marche")].copy()
        te = g[(g["date"] >= CUT) & (g["etat"] == "marche")].copy()
        if len(tr) < 60 or len(te) < 20:
            lignes.append({"puits": w, "statut": f"donnees insuffisantes (train {len(tr)}, test {len(te)})"})
            continue
        lis = tr.set_index("date")["q_huile"].rolling(14, min_periods=5).median().dropna()
        pic = lis.idxmax()
        ap = lis[lis.index >= pic]
        t0 = (ap.index - pic).days.to_numpy().astype(float)
        try:
            (qi, di, b), _ = curve_fit(arps, t0, ap.to_numpy(), p0=[ap.iloc[0], 0.002, 0.5],
                                       bounds=([0, 1e-6, 1e-3], [ap.iloc[0] * 3, 0.1, 1.0]), maxfev=20000)
        except Exception as e:
            lignes.append({"puits": w, "statut": f"ajustement impossible : {e}"}); continue
        t_te = (te["date"] - pic).dt.days.to_numpy().astype(float)
        p_arps = arps(t_te, qi, di, b)
        p_pers = np.full(len(te), tr["q_huile"].tail(30).mean())
        ma, mp = metriques(te["q_huile"], p_arps), metriques(te["q_huile"], p_pers)
        # qualite de l'ajustement sur la periode d'entrainement
        m_fit = metriques(ap.to_numpy(), arps(t0, qi, di, b))
        lignes.append({"puits": w, "statut": "ok", "pic": pic.date(), "qi_Sm3j": round(qi), "Di_par_jour": round(di, 5),
                       "b": round(b, 2), "n_train": len(tr), "n_test": len(te),
                       "R2_ajustement_train": round(m_fit["R2"], 2),
                       "RMSE_Arps": round(ma["RMSE"]), "MAE_Arps": round(ma["MAE"]), "R2_Arps": round(ma["R2"], 2),
                       "RMSE_persistance": round(mp["RMSE"]), "MAE_persistance": round(mp["MAE"]), "R2_persistance": round(mp["R2"], 2),
                       "debit_moyen_test": round(te["q_huile"].mean())})
        a = ax[k]
        a.plot(g["date"], g["q_huile"], ".", ms=1.5, color="0.7"); a.plot(te["date"], p_arps, "r", lw=1.2, label="Arps")
        a.plot(te["date"], p_pers, "b--", lw=1, label="persistance"); a.axvline(CUT, color="k", lw=.7)
        a.set_title(f"{w} : b = {b:.2f}"); a.legend(fontsize=7)
    plt.tight_layout(); plt.savefig(OUT / "s15_declin_arps.png", dpi=100)
    R = pd.DataFrame(lignes)
    R.to_csv(OUT / "s15_arps_par_puits.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    print(R.to_string(index=False))
    ok = R[R["statut"] == "ok"]
    if len(ok):
        print("\nMoyenne sur les puits : RMSE Arps %.0f, persistance %.0f ; R2 Arps %.2f, persistance %.2f"
              % (ok["RMSE_Arps"].mean(), ok["RMSE_persistance"].mean(), ok["R2_Arps"].mean(), ok["R2_persistance"].mean()))


if __name__ == "__main__":
    main()
