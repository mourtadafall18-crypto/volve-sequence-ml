"""Construit une base SQLite lisible et documentee, destinee a un lecteur exterieur, a partir de bloc_a.db.

Sortie : docs/base/volve_bloc_a.db et docs/base/LISEZ_MOI_base.md. La base de travail (bloc_a.db) n'est pas modifiee.
Les donnees viennent de Volve (Equinor Open Data Licence) : citer Equinor et les partenaires, et verifier la licence
avant toute redistribution.
"""
import re
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs/base"
OUT.mkdir(parents=True, exist_ok=True)
DEST = OUT / "volve_bloc_a.db"
src = sqlite3.connect(ROOT / "data/processed/bloc_a.db")
q = lambda s: pd.read_sql(s, src)  # noqa: E731


def key(name: str) -> str:
    return name.replace(" ", "")


def officiel(name: str) -> str:
    """Nom Equinor usuel a partir d'un nom de travail."""
    special = {"15/9-19B&BT2": "15/9-19 BT2", "15/9-19S&SR": "15/9-19 SR", "15/9-19A": "15/9-19 A"}
    k = key(name)
    if k in special:
        return special[k]
    m = re.match(r"^(.*F-)(\d+)(.*)$", k)
    if not m:
        return name
    return f"{m.group(1)}{m.group(2)}" + (f" {m.group(3)}" if m.group(3) else "")


# ------------------------------------------------------------------ puits
logs_wells = q("SELECT well FROM wells")["well"].tolist()
dev = q("SELECT * FROM deviation")
noms = {}
for w in logs_wells + dev["well"].unique().tolist():
    noms.setdefault(key(officiel(w)), officiel(w))
ordre = sorted(noms.values())
pid = {key(n): i + 1 for i, n in enumerate(ordre)}


def ident(s: pd.Series) -> pd.Series:
    return s.map(lambda w: pid.get(key(officiel(w))) if isinstance(w, str) else np.nan).astype("Int64")


kb = dev.assign(p=ident(dev["well"])).groupby("p")["kb"].first()
puits = pd.DataFrame({"puits_id": range(1, len(ordre) + 1), "nom": ordre})
puits["puits_parent"] = puits["nom"].str.split(" ").str[0]
puits["elevation_table_rotation_m"] = puits["puits_id"].map(kb).round(1)
avec = set(ident(pd.Series(logs_wells)).dropna())
puits["a_des_diagraphies"] = puits["puits_id"].isin(avec).astype(int)
REM = {"15/9-F-11": "diagraphies superficielles seulement (188-347 m MD)", "15/9-19 BT2": "dossier Volve '15_9-19B&BT2'",
       "15/9-19 SR": "dossier Volve '15_9-19 S&SR'", "15/9-F-7": "trajectoire seule", "15/9-F-9": "trajectoire seule",
       "15/9-F-9 A": "trajectoire seule"}
puits["remarque"] = puits["nom"].map(REM)


def tvdss(p: pd.Series, md: pd.Series) -> np.ndarray:
    out = np.full(len(md), np.nan)
    d = dev.assign(p=ident(dev["well"]))
    p = p.to_numpy(dtype=float, na_value=np.nan)
    md = md.to_numpy(dtype=float)
    for k, g in d.groupby("p"):
        m = p == k
        g = g.sort_values("md")
        out[m] = np.interp(md[m], g["md"], g["tvdss"].abs(), left=np.nan, right=np.nan)
    return np.round(out, 2)


# ------------------------------------------------------------------ diagraphies (une ligne par profondeur)
c = q("SELECT well, depth, mnemonic, value FROM curves")
c["depth"] = c["depth"].round(4)
w = c.pivot_table(index=["well", "depth"], columns="mnemonic", values="value", aggfunc="first").reset_index()
COLS = {"GR": "gamma_ray_api", "RHOB": "densite_g_cm3", "NPHI": "neutron_v_v", "RDEP": "resistivite_profonde_ohm_m",
        "RMED": "resistivite_moyenne_ohm_m", "DTC": "sonique_us_ft", "PEF": "facteur_photoelectrique_b_e",
        "CALI": "diametre_trou_pouces", "BS": "diametre_trepan_pouces"}
diag = pd.DataFrame({"puits_id": ident(w["well"]), "profondeur_md_m": w["depth"]})
diag["profondeur_tvdss_m"] = tvdss(diag["puits_id"], diag["profondeur_md_m"])
for k, v in COLS.items():
    diag[v] = w[k].round(4) if k in w else np.nan

# ------------------------------------------------------------------ faciès predits
f = q("SELECT * FROM facies").merge(q("SELECT * FROM electrofacies"), on=["well", "depth"], how="left")
fac = pd.DataFrame({"puits_id": ident(f["well"]), "profondeur_md_m": f["depth"].round(4),
                    "facies_predit": f["facies6"], "probabilite": f["facies_proba"].round(3),
                    "probabilite_sable": f["p_sand"].round(3), "electrofacies_kmeans": f["ef_km"],
                    "electrofacies_hierarchique": f["ef_hc"]})
codes_fac = pd.DataFrame({"code": ["SAND", "SILT", "SHALE", "MARL", "CARB", "OTHER"],
                          "signification": ["gres", "silt / gres argileux", "argile", "marne", "carbonate", "autre"]})
g = pd.read_csv(ROOT / "outputs/s7_groupes_interpretes.csv")
codes_ef = pd.DataFrame({"electrofacies": g["EF_KM"], "gamma_ray_moyen": g["GR_N"], "densite_moyenne": g["RHOB"],
                         "neutron_moyen": g["NPHI"], "part_pct": g["%"],
                         "lecture_proposee_a_verifier": g["interpretation_proposee"]})

# ------------------------------------------------------------------ surfaces : trois origines distinctes
s = q("SELECT * FROM surfaces")
parts = [pd.DataFrame({"well": s["well"], "profondeur_md_m": s["depth"], "type": s["kind"],
                       "origine": np.where(s["source"] == "auto", "automatique (S8)", "manuelle"),
                       "confiance": s["confidence"].map(lambda x: None if pd.isna(x) else f"{float(x):.2f}"),
                       "justification": None, "statut": np.where(s["source"] == "auto", "candidate non validee", "saisie")})]
for p in sorted((ROOT / "outputs/integree").glob("surfaces_15_9-*.csv")):
    a = pd.read_csv(p)
    tag = p.stem.replace("surfaces_", "").replace("_", "/", 1)
    parts.append(pd.DataFrame({"well": tag, "profondeur_md_m": a["depth"], "type": a["kind"],
                               "origine": "proposition integree de l'assistant", "confiance": a["confiance"],
                               "justification": a["raison"], "statut": "en attente de revue du geologue"}))
if q("SELECT name FROM sqlite_master WHERE name='surfaces_revues'").shape[0]:
    r = q("SELECT * FROM surfaces_revues")
    parts.append(pd.DataFrame({"well": r["well"], "profondeur_md_m": r["depth"], "type": r["kind"],
                               "origine": "interpretation revue par le geologue", "confiance": r["confiance"],
                               "justification": r["commentaire"], "statut": "validee"}))
sf = pd.concat(parts, ignore_index=True)
sf.insert(0, "puits_id", ident(sf.pop("well")))
sf.insert(2, "profondeur_tvdss_m", tvdss(sf["puits_id"], sf["profondeur_md_m"]))
sf = sf.sort_values(["puits_id", "origine", "profondeur_md_m"]).reset_index(drop=True)
sf.insert(0, "surface_id", range(1, len(sf) + 1))

x = q("SELECT * FROM corteges")
cort = pd.DataFrame({"puits_id": ident(x["well"]), "toit_md_m": x["depth_top"], "base_md_m": x["depth_base"],
                     "cortege_propose": x["tract"], "epaisseur_md_m": x["epaisseur_m"]})
x = q("SELECT * FROM picks")
som = pd.DataFrame({"puits_id": ident(x["well"]), "surface": x["surface"], "observation": x["obs"],
                    "qualificatif": x["qlf"].replace("", None), "profondeur_md_m": x["md"], "profondeur_tvd_m": x["tvd"],
                    "profondeur_tvdss_m": x["tvdss"].abs(), "temps_double_ms": x["twt"]})
traj = pd.DataFrame({"puits_id": ident(dev["well"]), "profondeur_md_m": dev["md"], "inclinaison_deg": dev["incl"],
                     "azimut_deg": dev["azi"], "profondeur_tvd_m": dev["tvd"], "profondeur_tvdss_m": dev["tvdss"].abs(),
                     "decalage_x_m": dev["x_offset"], "decalage_y_m": dev["y_offset"]})
x = q("SELECT * FROM perforations WHERE well IS NOT NULL")
perf = pd.DataFrame({"puits_id": ident(x["well"]), "formation": x["formation"], "toit_md_m": x["top_md"],
                     "base_md_m": x["base_md"], "toit_tvdss_m": x["top_tvdss"].abs(), "base_tvdss_m": x["base_tvdss"].abs()})
x = q("SELECT * FROM intervalles_reservoir")
res = pd.DataFrame({"puits_id": ident(x["well"]), "toit_md_m": x["top_m"], "base_md_m": x["base_m"],
                    "regle_utilisee": x["regle"], "a_valider": x["a_valider"].astype(int)})
x = q('SELECT well, top, base, type, "class" AS classe, source FROM facies_reference')
y = q("SELECT well, top_md, base_md, facies FROM facies_rms")
z = q("SELECT well, top_md, base_md, zone FROM zones_rms")
ref = pd.concat([
    pd.DataFrame({"puits_id": ident(x["well"]), "toit_md_m": x["top"], "base_md_m": x["base"],
                  "nature": x["type"].map({"GENETIC FACIES": "facies genetique", "LITH": "lithologie"}),
                  "classe": x["classe"], "source": x["source"]}),
    pd.DataFrame({"puits_id": ident(y["well"]), "toit_md_m": y["top_md"], "base_md_m": y["base_md"],
                  "nature": "facies genetique", "classe": y["facies"], "source": "modele RMS Equinor"}),
], ignore_index=True)
zon = pd.DataFrame({"puits_id": ident(z["well"]), "zone": z["zone"], "toit_md_m": z["top_md"], "base_md_m": z["base_md"]})
x = q("SELECT * FROM checkshot")
vsp = pd.DataFrame({"puits_id": ident(x["well"]), "station": x["station"], "profondeur_md_m": x["md_rkb"],
                    "profondeur_tvd_m": x["tvd_rkb"], "temps_simple_brut_s": x["first_break_s"]})

ps = pd.read_csv(ROOT / "outputs/s9f_parasequences_candidates.csv")
paraseq = ps.drop(columns=["puits"]).rename(columns={"n_depuis_le_haut": "numero_depuis_le_haut", "p_sable_moyen": "probabilite_sable_moyenne",
                                                     "gr_moyen": "gamma_ray_moyen_api"})
paraseq.insert(0, "puits_id", ident(ps["puits"]))


def genre(n: str) -> str:
    n = n.upper()
    for mot, g in (("BIOSTRAT", "biostratigraphie"), ("PETROPHYSICAL_REPORT", "petrophysique"), ("CPI", "petrophysique"),
                   ("LFP_PETRO", "petrophysique"), ("PETROPHYSICAL_EVAL", "petrophysique"), ("COMPOSITE", "planche composite"),
                   ("CORE", "carotte"), ("MUD_LOG", "mud log"), ("DISCOVERY", "rapport de decouverte"), ("PUD", "plan de developpement"),
                   ("PRESS", "pression"), ("GCH", "geochimie"), ("VSP", "sismique de puits")):
        if mot in n:
            return g
    return "autre"


docs = []
for f in sorted(ROOT.parent.glob("15_9-*/*")) + sorted(ROOT.parent.glob("*.pdf")):
    if f.suffix.lower() != ".pdf" or f.name.startswith(("Chapter", "~$")):
        continue
    w = "15/9-" + f.parent.name.split("15_9-")[1] if "15_9-" in f.parent.name else None
    docs.append({"puits_id": pid.get(key(officiel(w.replace(" S&SR", "S&SR")))) if w else None, "fichier": f.name,
                 "dossier": f.parent.name, "nature": genre(f.name), "taille_mo": round(f.stat().st_size / 1e6, 2)})
documents = pd.DataFrame(docs).drop_duplicates(["fichier", "dossier"])
documents["puits_id"] = documents["puits_id"].astype("Int64")

TABLES = {  # nom : (donnees, cles SQL, description)
    "puits": (puits, "PRIMARY KEY (puits_id)", "Liste des puits ; toutes les autres tables s'y rattachent par puits_id"),
    "diagraphies": (diag, "PRIMARY KEY (puits_id, profondeur_md_m)", "Courbes brutes mesurees dans les puits (avant controle qualite)"),
    "facies_predits": (fac, "PRIMARY KEY (puits_id, profondeur_md_m)", "Resultats du modele de facies et des electrofacies (profondeur >= 2700 m)"),
    "code_facies": (codes_fac, "PRIMARY KEY (code)", "Signification des codes de facies_predits"),
    "code_electrofacies": (codes_ef, "PRIMARY KEY (electrofacies)", "Description des electrofacies K-means"),
    "surfaces": (sf, "PRIMARY KEY (surface_id)", "Surfaces sequentielles ; lire la colonne origine avant tout usage"),
    "corteges_proposes": (cort, "", "Corteges deduits automatiquement des surfaces (non valides)"),
    "intervalle_reservoir": (res, "PRIMARY KEY (puits_id)", "Intervalle analyse par puits et regle utilisee"),
    "sommets_equinor": (som, "", "Sommets de formations interpretes par Equinor"),
    "zones_equinor": (zon, "", "Zonation du Hugin (puits 15/9-19 seulement)"),
    "facies_reference": (ref, "", "Facies de reference ; les sources ne concordent pas entre elles"),
    "trajectoires": (traj, "PRIMARY KEY (puits_id, profondeur_md_m)", "Releves de deviation definitifs"),
    "perforations": (perf, "", "Intervalles perfores"),
    "parasequences_candidates": (paraseq, "", "Parasequences candidates automatiques (15/9-F-5 exclu, controle)"),
    "documents": (documents, "", "Inventaire des rapports PDF (les fichiers ne sont pas dans la base)"),
    "temps_profondeur_vsp": (vsp, "", "VSP de 15/9-F-15 A, temps non corriges au datum"),
}
DESC = {
    "puits_id": ("", "identifiant du puits (table puits)"), "nom": ("", "nom du puits"), "puits_parent": ("", "puits dont il derive"),
    "elevation_table_rotation_m": ("m", "altitude de la table de rotation au-dessus de la mer"),
    "a_des_diagraphies": ("0/1", "1 si des courbes sont chargees"), "remarque": ("", "particularite"),
    "profondeur_md_m": ("m", "profondeur mesuree le long du puits"), "profondeur_tvd_m": ("m", "profondeur verticale sous la table de rotation"),
    "profondeur_tvdss_m": ("m", "profondeur verticale sous le niveau de la mer"), "toit_md_m": ("m", "toit, profondeur mesuree"),
    "base_md_m": ("m", "base, profondeur mesuree"), "toit_tvdss_m": ("m", "toit sous la mer"), "base_tvdss_m": ("m", "base sous la mer"),
    "gamma_ray_api": ("API", "radioactivite naturelle (argilosite)"), "densite_g_cm3": ("g/cm3", "densite de formation"),
    "neutron_v_v": ("v/v", "porosite neutron"), "resistivite_profonde_ohm_m": ("ohm.m", "resistivite profonde"),
    "resistivite_moyenne_ohm_m": ("ohm.m", "resistivite moyenne"), "sonique_us_ft": ("us/ft", "temps de parcours acoustique"),
    "facteur_photoelectrique_b_e": ("b/e", "facteur photoelectrique"), "diametre_trou_pouces": ("pouce", "caliper"),
    "diametre_trepan_pouces": ("pouce", "taille du trepan"), "facies_predit": ("code", "voir code_facies"),
    "probabilite": ("0-1", "probabilite de la classe predite"), "probabilite_sable": ("0-1", "P(gres) + 0,5 P(silt)"),
    "electrofacies_kmeans": ("code", "voir code_electrofacies"), "electrofacies_hierarchique": ("code", "classification hierarchique"),
    "type": ("", "SB limite de sequence, TS transgression, MFS inondation maximale"),
    "origine": ("", "automatique, proposition de l'assistant, ou revue par le geologue"), "statut": ("", "etat de validation"),
    "confiance": ("", "automatique : 0-1 ; assistant : forte / moyenne / faible"), "justification": ("", "raison du choix"),
    "temps_double_ms": ("ms", "temps sismique aller-retour"), "temps_simple_brut_s": ("s", "premiere arrivee, aller simple, non corrigee"),
    "qualificatif": ("", "ER erode, FP pick fautif, FO absent par faille, NL non diagraphie, NR non atteint"),
    "a_valider": ("0/1", "1 si l'intervalle doit etre confirme"), "source": ("", "origine de la donnee"),
}

if DEST.exists():
    DEST.unlink()
con = sqlite3.connect(DEST)
con.execute("PRAGMA foreign_keys = ON")


def sqltype(s: pd.Series) -> str:
    return "INTEGER" if pd.api.types.is_integer_dtype(s) else "REAL" if pd.api.types.is_float_dtype(s) else "TEXT"


dico = []
for name, (df, keys, desc) in TABLES.items():
    cols = [f'"{col}" {sqltype(df[col])}' for col in df.columns]
    extra = [keys] if keys else []
    if "puits_id" in df and name != "puits":
        extra.append("FOREIGN KEY (puits_id) REFERENCES puits (puits_id)")
    con.execute(f'CREATE TABLE {name} ({", ".join(cols + extra)})')
    clean = df.astype(object).where(df.notna(), None)
    con.executemany(f'INSERT INTO {name} VALUES ({",".join("?" * len(df.columns))})', clean.itertuples(index=False, name=None))
    if "puits_id" in df and "PRIMARY KEY (puits_id" not in keys and name != "puits":
        con.execute(f"CREATE INDEX idx_{name} ON {name} (puits_id)")
    for col in df.columns:
        u, t = DESC.get(col, ("", col.replace("_", " ")))
        dico.append((name, col, u, t))

con.execute("CREATE TABLE dictionnaire (table_nom TEXT, colonne TEXT, unite TEXT, description TEXT)")
con.executemany("INSERT INTO dictionnaire VALUES (?,?,?,?)", dico)
LISEZ = [
    ("Contenu", "Bloc A : geologie et stratigraphie sequentielle du champ de Volve (mer du Nord), reservoir Hugin."),
    ("Par ou commencer", "Ouvrir la vue vue_resume_puits, puis la table dictionnaire."),
    ("Lien entre tables", "Toutes les tables se rattachent a puits par la colonne puits_id."),
    ("Profondeurs", "md = le long du puits ; tvdss = verticale sous la mer (positive vers le bas)."),
    ("Prudence", "Les surfaces automatiques et celles de l'assistant ne sont pas validees. Les facies predits sont des estimations."),
    ("Licence", "Donnees Volve : Equinor Open Data Licence ; citer Equinor et les partenaires. Verifier la licence avant redistribution."),
    ("Date", "30 novembre 2026"),
]
con.execute("CREATE TABLE lisez_moi (rubrique TEXT, texte TEXT)")
con.executemany("INSERT INTO lisez_moi VALUES (?,?)", LISEZ)
VUES = {
    "vue_resume_puits": """SELECT p.nom AS puits, p.puits_parent, p.a_des_diagraphies,
        (SELECT ROUND(MIN(profondeur_md_m),1) FROM diagraphies d WHERE d.puits_id=p.puits_id) AS md_min_m,
        (SELECT ROUND(MAX(profondeur_md_m),1) FROM diagraphies d WHERE d.puits_id=p.puits_id) AS md_max_m,
        r.toit_md_m AS reservoir_toit_md_m, r.base_md_m AS reservoir_base_md_m,
        (SELECT COUNT(*) FROM surfaces s WHERE s.puits_id=p.puits_id AND s.origine LIKE 'automatique%') AS surfaces_automatiques,
        (SELECT COUNT(*) FROM surfaces s WHERE s.puits_id=p.puits_id AND s.origine LIKE 'proposition%') AS surfaces_assistant,
        p.remarque
        FROM puits p LEFT JOIN intervalle_reservoir r USING (puits_id) ORDER BY p.nom""",
    "vue_diagraphies_et_facies": """SELECT p.nom AS puits, d.profondeur_md_m, d.profondeur_tvdss_m, d.gamma_ray_api,
        d.densite_g_cm3, d.neutron_v_v, d.resistivite_profonde_ohm_m, f.facies_predit, f.probabilite, f.electrofacies_kmeans
        FROM diagraphies d JOIN puits p USING (puits_id)
        JOIN facies_predits f ON f.puits_id=d.puits_id AND f.profondeur_md_m=d.profondeur_md_m""",
    "vue_surfaces": """SELECT p.nom AS puits, s.profondeur_md_m, s.profondeur_tvdss_m, s.type, s.origine, s.confiance,
        s.statut, s.justification FROM surfaces s JOIN puits p USING (puits_id) ORDER BY p.nom, s.origine, s.profondeur_md_m""",
}
for name, sql in VUES.items():
    con.execute(f"CREATE VIEW {name} AS {sql}")
con.commit()
assert not con.execute("PRAGMA foreign_key_check").fetchall(), "cle etrangere invalide"
assert con.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
con.execute("VACUUM")

md = ["# Base de données Volve — bloc A (`volve_bloc_a.db`)", "",
      "Fichier SQLite : l'ouvrir avec **DB Browser for SQLite** (gratuit), onglet « Parcourir les données ».", ""]
md += [f"**{k}.** {v}" + "\n" for k, v in LISEZ]
md += ["## Tables", "", "| Table | Lignes | Contenu |", "|---|---|---|"]
md += [f"| `{n}` | {len(df):,} | {desc} |"for n, (df, _, desc) in TABLES.items()]
md += ["", "## Vues prêtes à lire", "", "- `vue_resume_puits` : une ligne par puits.",
       "- `vue_surfaces` : toutes les surfaces avec leur origine et leur statut.",
       "- `vue_diagraphies_et_facies` : courbes et faciès prédits côte à côte.", "",
       "## Exemple", "", "```sql", "SELECT * FROM vue_surfaces WHERE puits = '15/9-F-12';", "```", "", "## Dictionnaire des colonnes", "",
       "| Table | Colonne | Unité | Description |", "|---|---|---|---|"]
md += [f"| `{a}` | `{b}` | {u} | {t} |" for a, b, u, t in dico]
(OUT / "LISEZ_MOI_base.md").write_text("\n".join(md) + "\n", encoding="utf-8")

for n, (df, _, _) in TABLES.items():
    print(f"{n:22s} {len(df):>8}")
print(pd.read_sql("SELECT * FROM vue_resume_puits", con).to_string(index=False))
con.close()
print(round(DEST.stat().st_size / 1e6, 1), "Mo")
