"""S10 (bloc B) - petrophysique : Vsh, porosite, Sw (Archie), epaisseur utile.

Methode (parametres publies par Equinor dans les rapports petrophysiques Volve) :
- Vsh lineaire sur le GR : (GR-GRmin)/(GRmax-GRmin), GRmax=120 ; GRmin = percentile 5 du GR
  dans l'intervalle Hugin du puits (Equinor donne un GRmin par puits, 4 a 30 api).
- Porosite densite : (RHOma-RHOB)/(RHOma-RHOfl), RHOma=2.65, RHOfl=0.9 (Hugin).
- Sw Archie : a=1, m=2.02, n=2.45, Rw=0.07 ohm.m a 20 C ramene a 111 C (Arps) ; Rt=RDEP.
- Coupures Equinor : SAND_FLAG = PHIF>0.10 et VSH<0.50 ; reservoir "utile" = sable et Sw<0.5.
Puits exclus (intervalle Hugin non fiable) : F-1, F-10, F-15, F-1A, F-15D.
Sortie : outputs/s10_petrophysique_par_puits.csv, s10_comparaison_equinor.csv, planche.
Limites : pas de correction d'argile sur la porosite, RHOB seul (NPHI non utilise), m fixe,
Rw unique, pas de correction d'environnement ; ciments (RHOB eleve) -> porosite faible, ce qui
est voulu (ils sont non-reservoir).
"""
from pathlib import Path
import sqlite3
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from bloca.intervalles import intervalles_b

RACINE = Path(__file__).resolve().parents[1]
DB = RACINE / "data/processed/bloc_a.db"
SORTIE = RACINE / "outputs"

RHOMA, RHOFL = 2.65, 0.9
GRMAX = 120.0
A, M, N = 1.0, 2.02, 2.45
RW20, T_RES = 0.07, 111.0
RW = RW20 * (20 + 21.5) / (T_RES + 21.5)
PHI_MIN, VSH_MAX, SW_MAX = 0.10, 0.50, 0.50

# Resultats publies par Equinor pour la Hugin (NetGros, Phif, Sw) lus dans les rapports.
EQUINOR = {
    "15/9-F-10": (0.997, 0.240, 0.997),
    "15/9-F-12": (0.813, 0.230, 0.154),
    "15/9-F-14": (0.906, 0.233, 0.099),
    "15/9-F-15": (0.959, 0.207, 0.992),
    "15/9-F-15 A": (0.828, 0.229, 0.919),
    "15/9-F-15 B": (0.820, 0.215, 0.181),
    "15/9-F-15 C": (0.910, 0.237, 0.419),
    "15/9-F-4": (0.879, 0.232, 0.227),
    "15/9-F-5": (0.889, 0.220, 0.216),
}


def petro(df):
    """df : colonnes depth, GR, RHOB, RDEP. Retourne df avec VSH, PHIF, SW, SABLE, UTILE."""
    gr_min = float(np.nanpercentile(df["GR"], 5))
    vsh = ((df["GR"] - gr_min) / (GRMAX - gr_min)).clip(0, 1)
    phi = ((RHOMA - df["RHOB"]) / (RHOMA - RHOFL)).clip(0, 0.45)
    rt = df["RDEP"].clip(lower=0.05)
    sw = ((A * RW) / (rt * phi.clip(lower=0.02) ** M)) ** (1 / N)
    sw = sw.clip(0, 1)
    out = df.copy()
    out["VSH"], out["PHIF"], out["SW"] = vsh, phi, sw
    out["SABLE"] = (phi > PHI_MIN) & (vsh < VSH_MAX)
    out["UTILE"] = out["SABLE"] & (sw < SW_MAX)
    out.attrs["grmin"] = gr_min
    return out


def charger(con, puits, top, base):
    d = pd.read_sql("select depth, mnemonic, value from curves where well=? and mnemonic in "
                    "('GR','RHOB','RDEP') and depth between ? and ?", con, params=(puits, top, base))
    if d.empty:
        return None
    w = d.pivot_table(index="depth", columns="mnemonic", values="value", aggfunc="mean")
    if not {"GR", "RHOB", "RDEP"} <= set(w.columns):
        return None
    w = w.dropna().reset_index()
    return w if len(w) > 50 else None


def main():
    con = sqlite3.connect(DB)
    iv = intervalles_b(con)
    lignes, planches = [], []
    for _, r in iv.iterrows():
        w = charger(con, r["well"], r["top_m"], r["base_m"])
        if w is None:
            lignes.append({"puits": r["well"], "statut": "donnees insuffisantes (GR, RHOB, RDEP)"})
            continue
        p = petro(w)
        pas = float(np.median(np.diff(p["depth"])))
        s = p[p["SABLE"]]
        u = p[p["UTILE"]]
        lignes.append({
            "puits": r["well"], "a_valider": int(r["a_valider"]),
            "retenu": int(r["a_valider"] == 0 and "fin du GR" not in r["regle"]),
            "intervalle_md": f"{r['top_m']:.1f}-{r['base_m']:.1f}",
            "epaisseur_m": round(len(p) * pas, 1), "pas_m": round(pas, 3),
            "GRmin_p5": round(p.attrs["grmin"], 1),
            "NTG_sable": round(p["SABLE"].mean(), 3),
            "NTG_utile": round(p["UTILE"].mean(), 3),
            "phi_moy_sable": round(s["PHIF"].mean(), 3) if len(s) else np.nan,
            "vsh_moy_sable": round(s["VSH"].mean(), 3) if len(s) else np.nan,
            "sw_moy_sable": round(s["SW"].mean(), 3) if len(s) else np.nan,
            "epaisseur_utile_m": round(len(u) * pas, 1), "statut": "ok"})
        planches.append((r["well"], p))
        p.to_csv(SORTIE / f"s10_logs_{r['well'].replace('/', '_').replace(' ', '')}.csv", index=False)
    res = pd.DataFrame(lignes)
    res["motif_exclusion"] = np.where(res["retenu"] == 1, "", "intervalle Hugin non fiable (toit non pointe ou base = fin du GR)")
    res.to_csv(SORTIE / "s10_petrophysique_par_puits.csv", index=False, encoding="utf-8-sig")

    cmp = []
    for _, r in res[(res["statut"] == "ok") & (res["retenu"] == 1)].iterrows():
        if r["puits"] in EQUINOR:
            ntg, phi, sw = EQUINOR[r["puits"]]
            cmp.append({"puits": r["puits"], "NTG_equinor": ntg, "NTG_ici": r["NTG_sable"],
                        "phi_equinor": phi, "phi_ici": r["phi_moy_sable"],
                        "sw_equinor": sw, "sw_ici": r["sw_moy_sable"]})
    c = pd.DataFrame(cmp)
    c.to_csv(SORTIE / "s10_comparaison_equinor.csv", index=False, encoding="utf-8-sig")
    print(res.to_string())
    print(c.to_string())
    if len(c):
        for k in ("NTG", "phi", "sw"):
            e, i = c[f"{k}_equinor"], c[f"{k}_ici"]
            print(f"{k}: ecart moyen {np.mean(i - e):+.3f}, ecart absolu {np.mean(np.abs(i - e)):.3f}, n={len(c)}")

    ok = [x for x in planches if x[0] in ("15/9-F-12", "15/9-F-14", "15/9-19A")]
    if ok:
        fig, axs = plt.subplots(1, 4 * len(ok), figsize=(4 * len(ok) * 1.3, 8), sharey=False)
        for k, (nom, p) in enumerate(ok):
            a = axs[4 * k:4 * k + 4]
            a[0].plot(p["GR"], p["depth"], "g", lw=.6); a[0].set_title(f"{nom}\nGR")
            a[1].plot(p["VSH"], p["depth"], "k", lw=.6); a[1].set_title("Vsh"); a[1].set_xlim(0, 1)
            a[2].plot(p["PHIF"], p["depth"], "b", lw=.6); a[2].set_title("phi"); a[2].set_xlim(0, .4)
            a[3].plot(p["SW"], p["depth"], "r", lw=.6); a[3].set_title("Sw"); a[3].set_xlim(0, 1)
            a[3].fill_betweenx(p["depth"], 0, 1, where=p["UTILE"], color="gold", alpha=.4)
            for x in a:
                x.set_ylim(p["depth"].max(), p["depth"].min())
        plt.tight_layout(); plt.savefig(SORTIE / "s10_planche_petrophysique.png", dpi=110)


if __name__ == "__main__":
    main()
