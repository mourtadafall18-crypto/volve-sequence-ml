"""S17b - references de prevision a un jour pour juger les modeles de S16 et S17 (meme test, meme jeu de jours).
La 'persistance' de S15 est une prevision a long terme (moyenne des 30 derniers jours d'entrainement). Les modeles
du scenario 'prevision' voient la veille : leur reference juste est le debit de la veille (lag 1) ou une moyenne glissante."""
import sys
from pathlib import Path
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import s16_ml_production as s

d = s.charge(); te = d[d["date"] >= s.CUT]
lignes = []
for nom, col in (("persistance_veille", "q_huile_lag1"), ("moyenne_7j", "q_huile_moy7"), ("moyenne_30j", "q_huile_moy30")):
    t = te.dropna(subset=[col])
    lignes.append({"reference": nom, "puits": "TOUS", **s.score(t["q_huile"].to_numpy(), t[col].to_numpy())})
    for w, g in t.groupby("puits"):
        lignes.append({"reference": nom, "puits": w, **s.score(g["q_huile"].to_numpy(), g[col].to_numpy())})
R = pd.DataFrame(lignes).round(2)
R.to_csv(s.OUT / "s17b_references_court_terme.csv", index=False, encoding="utf-8-sig")
print(R[R["puits"] == "TOUS"].to_string(index=False))
