"""Copie les fichiers utiles des dossiers de puits telecharges (../15_9-*) vers data/raw/volve/.
Garde : LAS INPUT/OUTPUT petrophysiques et rapports petrophysiques / CPI.  Lancer puis s1_s2_*.py"""
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "data/raw/volve"
for d in sorted(ROOT.parent.glob("15_9-*")):
    if not d.is_dir():
        continue
    out = DEST / d.name
    out.mkdir(parents=True, exist_ok=True)
    n = 0
    for f in d.iterdir():
        u = f.name.upper()
        if u.startswith("WLC_PETRO_COMPUTED_") and u.endswith((".LAS", ".ASC", ".DLIS")) or "PETROPHYSICAL_REPORT" in u or "CPI_REPORT" in u \
                or u.endswith(("_LFP.LAS", "_CPI.LAS", "CORE SHIFT.XLSX", "FACIES.XLSX", "KLOGH_NEW.LAS")):
            shutil.copy2(f, out / f.name); n += 1
    print(f"{d.name}: {n} fichiers")
