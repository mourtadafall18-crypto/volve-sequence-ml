"""S18b - geologie des zones perforees : proprietes et cortege de chaque perforation des producteurs.

Limite : la production est mesuree par PUITS, pas par zone (aucun log de production disponible), et aucune
fermeture de perforation datee n'est connue. Cette table decrit la variation dans le puits ; elle ne permet
pas d'attribuer un debit a une zone ni de tester H3.
Sorties : outputs/s18b_zones_perforees.csv, s18b_zones_ouvertes_vs_hugin.csv
"""
from pathlib import Path
import sqlite3
import numpy as np
import pandas as pd

RACINE = Path(__file__).resolve().parents[1]
OUT = RACINE / "outputs"
PRODUCTEURS = ["15/9-F-11 B", "15/9-F-12", "15/9-F-14", "15/9-F-1C", "15/9-F-15 D"]


def main():
    con = sqlite3.connect(RACINE / "data/processed/bloc_a.db")
    perf = pd.read_sql("select well, top_md, base_md from perforations where well is not null", con)
    tr = pd.read_csv(OUT / "s8_corteges_proposes.csv")
    tab = pd.read_csv(OUT / "s13_table_statique.csv").set_index("puits")
    zones, bilan = [], []
    for w in PRODUCTEURS:
        p = perf[(perf["well"] == w) & (perf["base_md"] > perf["top_md"])].sort_values("top_md")
        if p.empty:
            bilan.append({"puits": w, "statut": "aucune perforation dans les donnees"})
            continue
        logs = pd.read_csv(OUT / f"s10_logs_{w.replace('/', '_').replace(' ', '')}.csv")
        ouverts = []
        for i, (_, r) in enumerate(p.iterrows(), 1):
            s = logs[(logs["depth"] >= r["top_md"]) & (logs["depth"] <= r["base_md"])]
            if s.empty:
                continue
            ouverts.append(s)
            # cortege dominant : recouvrement maximal avec les corteges proposes (S8)
            t = tr[tr["well"] == w]
            rec = (np.minimum(t["depth_base"], r["base_md"]) - np.maximum(t["depth_top"], r["top_md"])).clip(lower=0)
            tract = t.loc[rec.idxmax(), "tract"] if len(t) and rec.max() > 0 else "?"
            logk = 8 * s["PHIF"] - 9 * s["VSH"] + 2
            zones.append({"puits": w, "zone": i, "top_md": r["top_md"], "base_md": r["base_md"],
                          "longueur_m": round(r["base_md"] - r["top_md"], 1), "cortege_propose": tract,
                          "phi": round(s["PHIF"].mean(), 3), "vsh": round(s["VSH"].mean(), 3),
                          "sw": round(s["SW"].mean(), 3), "perm_geom_mD": round(float(10 ** logk.mean()), 1)})
        a = pd.concat(ouverts)
        bilan.append({"puits": w, "statut": "ok", "nb_zones": len(ouverts),
                      "phi_ouvert": round(a["PHIF"].mean(), 3), "phi_hugin_sable": tab.loc[w, "phi_moy_sable"],
                      "vsh_ouvert": round(a["VSH"].mean(), 3), "vsh_hugin_sable": tab.loc[w, "vsh_moy_sable"],
                      "perm_ouvert_mD": round(float(10 ** (8 * a["PHIF"] - 9 * a["VSH"] + 2).mean()), 1),
                      "perm_hugin_mD": tab.loc[w, "perm_geom_mD"]})
    z, b = pd.DataFrame(zones), pd.DataFrame(bilan)
    z.to_csv(OUT / "s18b_zones_perforees.csv", index=False, encoding="utf-8-sig")
    b.to_csv(OUT / "s18b_zones_ouvertes_vs_hugin.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 250)
    print(z.to_string(index=False))
    print(b.to_string(index=False))


if __name__ == "__main__":
    main()
