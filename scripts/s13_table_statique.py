"""S13 (bloc B) - table des variables statiques par puits, pour le bloc C.

Une ligne par puits retenu en S10 (15 puits). Variables : epaisseur et proprietes de la Hugin,
proprietes par cortege (S11a), proportions de facies ML et d'electrofacies dans l'intervalle,
permeabilite (formule Equinor appliquee a notre petrophysique, choix valide), distances aux
failles (S12b). Les cases vides (NaN) sont de vraies absences, pas des zeros.
Sorties : outputs/s13_table_statique.csv et s13_dictionnaire.csv
"""
from pathlib import Path
import sqlite3
import numpy as np
import pandas as pd

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from bloca.intervalles import intervalles_b

RACINE = Path(__file__).resolve().parents[1]
OUT = RACINE / "outputs"
INITIAUX = {"15/9-19A", "15/9-F-12", "15/9-F-14", "15/9-F-4", "15/9-F-5"}


def logs(puits):
    return pd.read_csv(OUT / f"s10_logs_{puits.replace('/', '_').replace(' ', '')}.csv")


def main():
    con = sqlite3.connect(RACINE / "data/processed/bloc_a.db")
    pet = pd.read_csv(OUT / "s10_petrophysique_par_puits.csv")
    pet = pet[(pet["statut"] == "ok") & (pet["retenu"] == 1)].copy()
    iv = intervalles_b(con).set_index("well")
    fac = pd.read_sql("select well, depth, facies6 from facies", con)
    ef = pd.read_sql("select well, depth, ef_km from electrofacies", con)
    cort = pd.read_csv(OUT / "s11a_stats_par_cortege.csv")
    dist = pd.read_csv(OUT / "s12b_distances_failles.csv").set_index("puits")
    hk = pd.read_csv(OUT / "s12c_hkpf_par_puits.csv").set_index("puits")

    lignes = []
    for _, r in pet.iterrows():
        w = r["puits"]
        p = logs(w)
        pas = float(np.median(np.diff(p["depth"])))
        s = p[p["SABLE"]]
        # permeabilite : formule Equinor (Hugin) sur nos Vsh et phi ; sables uniquement
        logk = 8 * s["PHIF"] - 9 * s["VSH"] + 2
        k = 10 ** logk
        a, b = iv.loc[w, "top_m"], iv.loc[w, "base_m"]
        f = fac[(fac["well"] == w) & (fac["depth"] >= a) & (fac["depth"] <= b)]["facies6"].value_counts(normalize=True)
        e = ef[(ef["well"] == w) & (ef["depth"] >= a) & (ef["depth"] <= b)]["ef_km"].value_counts(normalize=True)
        L = {"puits": w, "intervalle_md_m": r["intervalle_md"], "epaisseur_md_m": r["epaisseur_m"],
             "NTG_sable": r["NTG_sable"], "phi_moy_sable": r["phi_moy_sable"], "vsh_moy_sable": r["vsh_moy_sable"],
             "sw_moy_sable": r["sw_moy_sable"], "epaisseur_utile_md_m": r["epaisseur_utile_m"],
             "perm_geom_mD": round(float(10 ** logk.mean()), 1) if len(s) else np.nan,
             "perm_harm_mD": round(float(len(k) / (1 / k).sum()), 2) if len(s) else np.nan,
             "HKPF_au_dessus_contact": hk["HKPF"].get(w, np.nan),
             "conditions_initiales": int(w in INITIAUX)}
        for c in ("SAND", "SILT", "SHALE", "MARL", "CARB", "OTHER"):
            L[f"fac_{c}"] = round(float(f.get(c, 0.0)), 3)
        for c in range(5):
            L[f"ef{c}"] = round(float(e.get(c, 0.0)), 3)
        c = cort[cort["puits"] == w]
        for t in ("TST", "HST", "LST"):
            x = c[c["tract"] == t]
            L[f"epaisseur_{t}_m"] = float(x["n_blocs"].iloc[0]) if len(x) else np.nan   # blocs de 1 m (MD)
            L[f"phi_{t}"] = float(x["PHIF"].iloc[0]) if len(x) else np.nan
            L[f"vsh_{t}"] = float(x["VSH"].iloc[0]) if len(x) else np.nan
            L[f"NTG_{t}"] = float(x["NTG"].iloc[0]) if len(x) else np.nan
        if w in dist.index:
            L["dist_faille_3D_m"] = dist.loc[w, "dist_faille_3D_min_m"]
            L["dist_polygone_toit_m"] = dist.loc[w, "dist_polygone_toit_Hugin_min_m"]
        lignes.append(L)
    T = pd.DataFrame(lignes)
    T.to_csv(OUT / "s13_table_statique.csv", index=False, encoding="utf-8-sig")

    dico = [
        ("puits", "", "Nom du puits"), ("intervalle_md_m", "m MD", "Intervalle Hugin (sommets Equinor), profondeur mesuree"),
        ("epaisseur_md_m", "m MD", "Epaisseur le long du trou ; pas verticale dans les puits devies ou horizontaux"),
        ("NTG_sable", "fraction", "Part de l'intervalle avec phi>0,10 et Vsh<0,50 (coupures Equinor), echantillons ponderes egalement"),
        ("phi_moy_sable", "v/v", "Porosite densite moyenne des sables"), ("vsh_moy_sable", "v/v", "Vsh moyen des sables"),
        ("sw_moy_sable", "v/v", "Sw d'Archie moyenne des sables ; non initiale pour les puits hors conditions_initiales"),
        ("epaisseur_utile_md_m", "m MD", "Sable avec Sw<0,5 (coupure du projet)"),
        ("perm_geom_mD", "mD", "Moyenne geometrique de 10^(8phi-9Vsh+2) sur les sables ; derive de la formule Equinor, pas mesuree"),
        ("perm_harm_mD", "mD", "Moyenne harmonique, meme formule (limite basse)"),
        ("HKPF_au_dessus_contact", "fraction", "S12c ; vide si moins de 20 m verticaux au-dessus du contact 3120 m"),
        ("conditions_initiales", "0/1", "1 si le puits a ete fore avant le balayage du reservoir (a verifier)"),
        ("fac_*", "fraction", "Proportions des faciès predits par XGBoost (S6) dans l'intervalle ; derive des diagraphies"),
        ("ef0..ef4", "fraction", "Proportions des electrofacies K-means (S7)"),
        ("epaisseur_TST/HST/LST_m", "m MD", "Nombre de blocs d'1 m du cortege (S8 puis S11a) ; vide si absent"),
        ("phi_*, vsh_*, NTG_* par cortege", "", "Moyennes par cortege (S11a) ; cortèges proposes, non valides ; Vsh circulaire avec le decoupage"),
        ("dist_faille_3D_m", "m", "Distance minimale 3D de l'intervalle Hugin aux batons de failles (S12b), erreur ~20-30 m + pointe sismique"),
        ("dist_polygone_toit_m", "m", "Distance en plan aux polygones de failles du toit Hugin"),
    ]
    pd.DataFrame(dico, columns=["variable", "unite", "definition"]).to_csv(OUT / "s13_dictionnaire.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 60)
    print(T.round(2).T.to_string())
    print("\nlignes :", len(T), "; colonnes :", T.shape[1], "; valeurs vides :", int(T.isna().sum().sum()))


if __name__ == "__main__":
    main()
