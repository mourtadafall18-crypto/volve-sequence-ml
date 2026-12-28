"""S12c (bloc B) - volumes en place par Monte Carlo (STOOIP), P90/P50/P10.

STOOIP = GRV x HKPF / Bo, avec :
- GRV : volume brut de la fermeture de Volve (217,4 millions de m3, PUD 2005 table 3.3, contact
  3120 m). Nous n'avons PAS les cartes de toit et de base : GRV est une donnee du PUD, avec une
  incertitude supposee lognormale (CV 15 % par defaut, test 10 et 25 %).
- HKPF (fraction de pores a hydrocarbures dans le volume brut) : calculee a partir de NOTRE
  petrophysique S10 : moyenne de NTG * phi * (1 - Sw) par puits, ponderee par l'epaisseur
  verticale (TVDSS), au-dessus du contact 3120 m, puis bootstrap sur les puits.
- Bo : distribution du PUD (table 3.7 : 1,27 / 1,365 / 1,385 / 1,415 / 1,5 ; 5/25/40/25/5 %).
- Le contact huile/eau N'EST PAS tire : c'est le facteur dominant du PUD, absent ici faute de cartes.
  Les P90/P10 ci-dessous sont donc plus etroits que ceux du PUD (20,9 / 26,7 / 35,2 Mm3 Sm3).
Sorties : outputs/s12c_*.csv, s12c_monte_carlo.png
"""
from pathlib import Path
import sqlite3
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RACINE = Path(__file__).resolve().parents[1]
OUT = RACINE / "outputs"
OWC = 3120.0
GRV0 = 217.4            # Mm3, PUD table 3.3
PUD = {"P90": 20.9, "P50": 26.7, "P10": 35.2}
BO_V = np.array([1.27, 1.365, 1.385, 1.415, 1.5]); BO_P = np.array([.05, .25, .40, .25, .05])
RNG = np.random.default_rng(42)
N = 20000


def hkpf_par_puits():
    con = sqlite3.connect(RACINE / "data/processed/bloc_a.db")
    pet = pd.read_csv(OUT / "s10_petrophysique_par_puits.csv")
    dv = pd.read_sql("select well, md, tvdss from deviation", con)
    lignes = []
    for _, r in pet[(pet["statut"] == "ok") & (pet["retenu"] == 1)].iterrows():
        f = OUT / f"s10_logs_{r['puits'].replace('/', '_').replace(' ', '')}.csv"
        p = pd.read_csv(f)
        d = dv[dv["well"] == r["puits"]].sort_values("md").drop_duplicates("md")
        p["tvdss"] = np.interp(p["depth"], d["md"], d["tvdss"])
        p = p.sort_values("depth")
        p["w"] = np.abs(np.gradient(p["tvdss"]))             # epaisseur verticale par echantillon
        p = p[p["tvdss"] < OWC]
        if p["w"].sum() < 20:
            lignes.append({"puits": r["puits"], "epaisseur_verticale_m": round(p["w"].sum(), 1), "HKPF": np.nan,
                           "NTG": np.nan, "motif": "moins de 20 m verticaux au-dessus du contact"})
            continue
        hc = p["SABLE"] * p["PHIF"] * (1 - p["SW"])
        lignes.append({"puits": r["puits"], "epaisseur_verticale_m": round(p["w"].sum(), 1),
                       "HKPF": round(float((hc * p["w"]).sum() / p["w"].sum()), 4),
                       "NTG": round(float((p["SABLE"] * p["w"]).sum() / p["w"].sum()), 3), "motif": ""})
    return pd.DataFrame(lignes)


def simule(hk, cv_grv):
    s = np.sqrt(np.log(1 + cv_grv ** 2)); mu = np.log(GRV0) - s ** 2 / 2
    grv = RNG.lognormal(mu, s, N)
    h = RNG.choice(hk["HKPF"].to_numpy(), size=(N, len(hk))).mean(axis=1)   # bootstrap sur les puits
    bo = RNG.choice(BO_V, size=N, p=BO_P)
    return grv * h / bo


# Puits fores avant ou au debut de la production (conditions initiales). Les puits F-11, F-15 et
# F-1 (2013-2016) traversent un reservoir deja depletee ou balaye par l'eau : leur Sw n'est pas initiale.
# Les dates de forage viennent de ma connaissance du champ, non d'un fichier du projet : a verifier.
INITIAUX = {"15/9-19A", "15/9-F-12", "15/9-F-14", "15/9-F-4", "15/9-F-5"}


def main():
    H = hkpf_par_puits()
    H.to_csv(OUT / "s12c_hkpf_par_puits.csv", index=False, encoding="utf-8-sig")
    print(H.to_string())
    hk_tous = H.dropna(subset=["HKPF"])
    hk = hk_tous[hk_tous["puits"].isin(INITIAUX)]
    print("Scenario principal : puits en conditions initiales ", sorted(hk["puits"]))
    print("\nHKPF : moyenne ponderee simple %.3f (PUD : mode 0,150, P90 0,132 / P10 0,168) sur %d puits ; ecart-type entre puits %.3f"
          % (hk["HKPF"].mean(), len(hk), hk["HKPF"].std()))
    lignes = []
    for cv in (0.10, 0.15, 0.25):
        v = simule(hk, cv)
        q = np.percentile(v, [10, 50, 90])           # P90 = percentile 10 (convention petroliere)
        lignes.append({"CV_GRV_suppose": cv, "P90": round(q[0], 1), "P50": round(q[1], 1), "P10": round(q[2], 1),
                       "moyenne": round(v.mean(), 1)})
    R = pd.DataFrame(lignes)
    for cv in (0.15,):
        q = np.percentile(simule(hk_tous, cv), [10, 50, 90])
        R.loc[len(R)] = {"CV_GRV_suppose": "tous puits retenus (Sw non initiale dans F-11/F-15/F-1), CV 0.15",
                         "P90": round(q[0], 1), "P50": round(q[1], 1), "P10": round(q[2], 1), "moyenne": np.nan}
    R.loc[len(R)] = {"CV_GRV_suppose": "PUD 2005 (avec incertitude du contact)", **PUD, "moyenne": 27.5}
    R.to_csv(OUT / "s12c_volumes_P90_P50_P10.csv", index=False, encoding="utf-8-sig")
    print("\nSTOOIP (millions de Sm3) :"); print(R.to_string(index=False))
    # sensibilite : poids de chaque facteur (CV pour 15 %)
    v0 = simule(hk, 0.15)
    ref = v0.std() / v0.mean()
    print("\nCV total (GRV 15 %%) : %.2f ; CV de HKPF seul entre puits : %.2f ; CV de Bo : %.2f"
          % (ref, hk["HKPF"].std() / hk["HKPF"].mean(), np.sqrt((BO_P * BO_V ** 2).sum() - (BO_P * BO_V).sum() ** 2) / (BO_P * BO_V).sum()))
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(v0, bins=60, color="tab:blue", alpha=.7, label="Monte Carlo (sans incertitude de contact)")
    for k, c in zip(PUD, ("tab:red", "k", "tab:red")):
        ax.axvline(PUD[k], color=c, ls="--", lw=1)
    ax.set_xlabel("STOOIP (Mm3 Sm3) ; pointilles : P90/P50/P10 du PUD"); ax.legend()
    plt.savefig(OUT / "s12c_monte_carlo.png", dpi=110, bbox_inches="tight")


if __name__ == "__main__":
    main()
