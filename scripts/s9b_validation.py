"""S9b - Comparaison interpretation manuelle / surfaces automatiques (mesure de H1, volet surfaces) + journal de revue.

Entrees : outputs/manual_<puits>.csv (depth,kind ; kind = SB, TS ou MFS) ; outputs/s8_surfaces_candidates.csv
Sorties :
  outputs/s9_h1_surfaces.csv            precision / rappel / ecart moyen par puits et tolerance
  outputs/s9_journal_<puits>.csv        une ligne par surface automatique : a remplir (accepte / deplace / rejete + raison)
  outputs/s9_manquantes_<puits>.csv     surfaces manuelles non retrouvees par l'automatique
Usage : python scripts/s9b_validation.py [dossier_des_csv_manuels]
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from bloca import sequence  # noqa: E402

OUT = ROOT / "outputs"
SRC = Path(sys.argv[1]) if len(sys.argv) > 1 else OUT
TOLS = (3.0, 5.0, 10.0)   # metres, en MD

auto_all = pd.read_csv(OUT / "s8_surfaces_candidates.csv")
rows = []
for f in sorted(SRC.glob("manual_*.csv")):
    man = pd.read_csv(f)
    man = man.dropna(subset=["depth"])
    if man.empty:
        print(f.name, ": vide, ignore")
        continue
    tag = f.stem.replace("manual_", "")
    well = "15/9-" + tag.split("15_9-")[1]
    # les noms de dossiers n'ont pas d'espace ; les puits de la base en ont (ex. '15/9-F-1 A' -> '15_9-F-1A')
    cand = [w for w in auto_all["well"].unique() if w.replace("/", "_").replace(" ", "") == tag]
    if not cand:
        print(f.name, ": puits absent de S8"); continue
    well = cand[0]
    auto = auto_all[auto_all["well"] == well].reset_index(drop=True)
    man["kind"] = man["kind"].str.upper().str.strip()
    for tol in TOLS:
        m = sequence.match_surfaces(auto, man.reset_index(drop=True), tol_m=tol)
        # volet 'position seule' : on ignore le type (SB/TS/MFS) pour separer detection et classification
        a2, m2 = auto.assign(kind="X"), man.assign(kind="X").reset_index(drop=True)
        p = sequence.match_surfaces(a2, m2, tol_m=tol)
        rows.append({"well": well, "tol_m": tol, "n_manual": len(man), "n_auto": len(auto),
                     "precision_type": m["precision"], "rappel_type": m["recall"], "ecart_moy_m": m["mean_offset_m"],
                     "precision_position": p["precision"], "rappel_position": p["recall"]})
    # journal : plus proche surface manuelle du meme type pour chaque automatique
    j = []
    for a in auto.itertuples():
        mm = man[man["kind"] == a.kind]
        d = (mm["depth"] - a.depth).abs() if len(mm) else pd.Series(dtype=float)
        j.append({"well": well, "depth_auto": a.depth, "kind_auto": a.kind, "confiance": a.confidence,
                  "manuelle_la_plus_proche_m": round(float(d.min()), 1) if len(d) else np.nan,
                  "decision": "", "nouvelle_profondeur": "", "raison": ""})
    pd.DataFrame(j).to_csv(OUT / f"s9_journal_{tag}.csv", index=False)
    miss = []
    for r in man.itertuples():
        aa = auto[auto["kind"] == r.kind]
        d = (aa["depth"] - r.depth).abs() if len(aa) else pd.Series([np.inf])
        if d.min() > TOLS[1]:
            miss.append({"well": well, "depth_manuelle": r.depth, "kind": r.kind,
                         "auto_la_plus_proche_m": round(float(d.min()), 1) if np.isfinite(d.min()) else np.nan})
    pd.DataFrame(miss).to_csv(OUT / f"s9_manquantes_{tag}.csv", index=False)

if rows:
    R = pd.DataFrame(rows)
    R.to_csv(OUT / "s9_h1_surfaces.csv", index=False)
    print(R.round(2).to_string(index=False))
    g = R[R["tol_m"] == 5.0]
    print(f"\nMoyenne (tolerance 5 m, {g['well'].nunique()} puits) : precision type {g['precision_type'].mean():.2f} | "
          f"rappel type {g['rappel_type'].mean():.2f} | precision position {g['precision_position'].mean():.2f} | "
          f"rappel position {g['rappel_position'].mean():.2f}")
else:
    print("Aucune interpretation manuelle renseignee dans", SRC)
