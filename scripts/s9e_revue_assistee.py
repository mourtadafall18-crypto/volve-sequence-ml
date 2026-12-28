"""S9e - Interpretation ASSISTEE : l'assistant propose, le geologue decide.

Usage
  python scripts/s9e_revue_assistee.py preparer            cree outputs/revue/revue_<puits>.csv (n'ecrase jamais)
  python scripts/s9e_revue_assistee.py appliquer [dossier]  lit les fiches remplies, produit l'interpretation finale
                                                            et les mesures ; charge le resultat en base

Colonnes a remplir par le geologue (separateur ';', virgule ou point decimal acceptes, Excel convient) :
  decision    A = accepter, D = deplacer, T = changer le type, R = rejeter, N = nouvelle surface (ligne ajoutee)
  profondeur_geologue  (MD) pour D et N          type_geologue  (SB, TS, MFS) pour T et N
  commentaire          la raison geologique
Les lignes sans decision ne sont PAS considerees comme acceptees.

Biais connu : un relecteur qui voit une proposition tend a l'accepter (ancrage). Garder au moins un puits interprete
sans proposition comme controle.
"""
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from bloca import volve_picks  # noqa: E402

OUT = ROOT / "outputs"
DOSSIER = OUT / "revue"
DB = ROOT / "data/processed/bloc_a.db"
KINDS = {"SB", "TS", "MFS"}
# H1, fixe AVANT la revue (2026-11-30) : au moins 70 % des propositions "retenues", c'est-a-dire acceptees telles
# quelles, ou deplacees de 3 m au plus sans changer de type.
SEUIL_H1 = 0.70
DEPLACEMENT_MAX_M = 3.0


def tvdss(well: str, md: np.ndarray) -> np.ndarray:
    with sqlite3.connect(DB) as con:
        p = pd.read_sql("SELECT md, tvdss FROM deviation WHERE well = ?", con, params=(well,))
    p["tvdss"] = p["tvdss"].abs()
    return volve_picks.tvd_from_points(md, p).round(1)


def well_of(tag: str) -> str:
    with sqlite3.connect(DB) as con:
        wells = [r[0] for r in con.execute("SELECT well FROM wells")]
    return next(w for w in wells if w.replace("/", "_").replace(" ", "") == tag)


def preparer():
    DOSSIER.mkdir(exist_ok=True)
    for tag in ("15_9-F-12", "15_9-F-14", "15_9-19A"):   # perimetre de H1 (fiches aussi creees par s9h)
        f = OUT / "integree" / f"surfaces_{tag}.csv"
        cible = DOSSIER / f"revue_{tag}.csv"
        if cible.exists():
            print("existe deja, non modifie :", cible.name)
            continue
        d = pd.read_csv(f).sort_values("depth").reset_index(drop=True)
        out = pd.DataFrame({"id": np.arange(1, len(d) + 1), "profondeur_md": d["depth"],
                            "tvdss": tvdss(well_of(tag), d["depth"].values), "type": d["kind"],
                            "confiance": d["confiance"], "raison_assistant": d["raison"], "decision": "",
                            "profondeur_geologue": "", "type_geologue": "", "commentaire": ""})
        out.to_csv(cible, sep=";", decimal=",", index=False, encoding="utf-8-sig")
        print(f"cree : outputs/revue/{cible.name} ({len(out)} propositions)")


def _num(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s.astype(str).str.replace(",", ".", regex=False).str.strip(), errors="coerce")


def lire_fiche(path: Path) -> pd.DataFrame:
    head = path.read_text(encoding="utf-8-sig", errors="replace").splitlines()[0]
    d = pd.read_csv(path, sep=";" if ";" in head else ",", dtype=str, encoding="utf-8-sig").fillna("")
    for c in ("profondeur_md", "profondeur_geologue"):
        d[c] = _num(d[c])
    d["decision"] = d["decision"].str.strip().str.upper()
    d["type"] = d["type"].str.strip().str.upper()
    d["type_geologue"] = d["type_geologue"].str.strip().str.upper()
    return d


def decider(d: pd.DataFrame, nom: str):
    """Renvoie (surfaces finales, erreurs de saisie)."""
    finales, erreurs = [], []
    for i, r in enumerate(d.itertuples(), start=2):  # ligne 1 = en-tete
        dec = r.decision
        if dec == "":
            continue
        z, k = r.profondeur_md, r.type
        if dec in ("D", "N"):
            z = r.profondeur_geologue
        if dec in ("T", "N") or (dec == "D" and r.type_geologue):
            k = r.type_geologue
        if dec not in ("A", "D", "T", "R", "N"):
            erreurs.append(f"{nom} ligne {i} : decision '{dec}' inconnue")
        elif dec != "R" and (not np.isfinite(z) or k not in KINDS):
            erreurs.append(f"{nom} ligne {i} : decision {dec} sans profondeur ou type valide")
        elif dec != "R":
            finales.append({"depth": float(z), "kind": k, "decision": dec, "confiance": r.confiance,
                            "commentaire": r.commentaire})
    return pd.DataFrame(finales), erreurs


def retenues(prop: pd.DataFrame) -> pd.Series:
    """Vrai pour chaque proposition retenue au sens de H1."""
    petit = (prop["profondeur_geologue"] - prop["profondeur_md"]).abs() <= DEPLACEMENT_MAX_M + 1e-9
    meme_type = prop["type_geologue"].isin(["", None]) | (prop["type_geologue"] == prop["type"])
    return (prop["decision"] == "A") | ((prop["decision"] == "D") & petit & meme_type)


def appliquer(dossier: Path):
    resumes, toutes = [], []
    auto = pd.read_csv(OUT / "s8_surfaces_candidates.csv")
    for f in sorted(dossier.glob("revue_*.csv")):
        d = lire_fiche(f)
        if (d["decision"] == "").all():
            print(f.name, ": aucune decision, ignore")
            continue
        final, erreurs = decider(d, f.name)
        if erreurs:
            print("\n".join(erreurs))
            raise SystemExit("Corriger la saisie ; rien n'a ete ecrit.")
        tag = f.stem.replace("revue_", "")
        well = well_of(tag)
        prop = d[d["decision"] != "N"]
        revues = prop[prop["decision"] != ""]
        n = {k: int((d["decision"] == k).sum()) for k in "ADTRN"}
        dz = (prop.loc[prop["decision"] == "D", "profondeur_geologue"] - prop.loc[prop["decision"] == "D", "profondeur_md"]).abs()
        res = {"puits": well, "propositions": len(prop), "revues": len(revues), **{f"n_{k}": v for k, v in n.items()},
               "n_retenues": int(retenues(revues).sum()),
               "part_retenue_H1": float(retenues(revues).mean()) if len(revues) else np.nan,
               "part_acceptee_telle_quelle": n["A"] / max(len(revues), 1),
               "deplacement_median_m": float(dz.median()) if len(dz) else np.nan,
               "part_ajoutee_par_geologue": n["N"] / max(len(final), 1)}
        for niveau in ("forte", "moyenne", "faible"):
            x = revues[revues["confiance"] == niveau]
            res[f"acceptee_{niveau}"] = float((x["decision"] == "A").mean()) if len(x) else np.nan
        # la methode automatique S8, comparee a l'interpretation revue (position seule, 5 m, zone revue)
        if len(final):
            a = auto[(auto["well"] == well) & auto["depth"].between(final.depth.min() - 5, final.depth.max() + 5)]
            res["S8_proche_d_une_surface_finale_5m"] = (float(np.mean([(final.depth - z).abs().min() <= 5 for z in a.depth]))
                                                        if len(a) else np.nan)
            final = final.sort_values("depth")
            final.insert(0, "well", well)
            final["tvdss"] = tvdss(well, final["depth"].values)
            final.to_csv(dossier / f"final_{tag}.csv", index=False)
            toutes.append(final)
        if len(revues) < len(prop):
            print(f"{well} : {len(prop) - len(revues)} proposition(s) sans decision, exclue(s) du resultat")
        resumes.append(res)
    if not resumes:
        print("Aucune fiche remplie dans", dossier)
        return
    R = pd.DataFrame(resumes)
    R.to_csv(dossier / "mesures_revue.csv", index=False)
    print(R.T.to_string(header=False))
    part = R["n_retenues"].sum() / max(R["revues"].sum(), 1)
    complet = len(R) == len(list(dossier.glob("revue_*.csv"))) and (R["revues"] == R["propositions"]).all()
    verdict = ("seuil atteint" if part >= SEUIL_H1 else "seuil non atteint") if complet else "PROVISOIRE (revue incomplete)"
    print(f"\nH1 (volet acceptation) : {int(R['n_retenues'].sum())}/{int(R['revues'].sum())} retenues = {part:.0%} "
          f"| seuil {SEUIL_H1:.0%} | {verdict}")
    print("Le volet 'gain de temps' de H1 n'est pas mesure par ce script (noter les durees a la main).")
    if toutes and dossier.resolve() == DOSSIER.resolve():
        s = pd.concat(toutes, ignore_index=True)
        with sqlite3.connect(DB) as con:
            s.to_sql("surfaces_revues", con, if_exists="replace", index=False)
        print(f"\nbase : table surfaces_revues ({len(s)} lignes)")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "preparer":
        preparer()
    elif len(sys.argv) > 1 and sys.argv[1] == "appliquer":
        appliquer(Path(sys.argv[2]) if len(sys.argv) > 2 else DOSSIER)
    else:
        print(__doc__)
