"""S8b - Mesure objective du raffinement sur 40 puits SYNTHETIQUES a surfaces connues (SB, TS, MFS),
puis effet sur les puits Volve. Tolerance 5 m. Les puits synthetiques sont simples : ils servent a
verifier que le raffinement ne degrade pas le rappel, pas a prouver la performance sur Volve."""
import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import demo_synthetic as demo  # noqa: E402
from bloca import qc, sequence  # noqa: E402

rng = np.random.default_rng(11)
wells, truths = {}, {}
for i in range(40):
    df, lith, truth = demo.synthetic_well(f"S{i}", shift=rng.uniform(-8, 8))
    wells[f"S{i}"], truths[f"S{i}"] = qc.run_qc(df), truth
wells = qc.normalize_gr(wells, "S0")


def score(fn):
    res = []
    for n, d in wells.items():
        surf = fn(sequence.candidate_surfaces(d["GR_N"], top_mfs=2, n_bkps=4))
        res.append(sequence.match_surfaces(surf, truths[n], tol_m=5))
    r = pd.DataFrame(res)
    return {"precision": r["precision"].mean(), "recall": r["recall"].mean(), "offset_m": r["mean_offset_m"].mean(),
            "n_auto": r["n_auto"].mean()}


rows = [{"config": "brutes (S8 initial)", **score(lambda s: s)}]
for gap, conf, cyc in itertools.product([5, 8, 12], [0.0, 0.25, 0.4], [False, True]):
    rows.append({"config": f"gap {gap} m, conf>={conf}, cycle={cyc}",
                 **score(lambda s, g=gap, c=conf, y=cyc: sequence.refine_surfaces(s, g, c, y))})
R = pd.DataFrame(rows)
R["F1"] = 2 * R["precision"] * R["recall"] / (R["precision"] + R["recall"])
R.to_csv(ROOT / "outputs/s8b_raffinement_synthetique.csv", index=False)
print(R.round(3).sort_values("F1", ascending=False).to_string(index=False))
