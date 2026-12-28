# De la stratigraphie séquentielle à la prédiction de production (Volve)

Projet personnel : faciès et interprétation séquentielle assistée, pétrophysique, volumes, prédiction de production
(Arps, XGBoost, forêts aléatoires, réseau de neurones, LSTM) et comparaison avec des diagraphies de production (PLT)
sur le champ de Volve. Données : Equinor et les partenaires de la licence Volve (Equinor Open Data Licence), non
redistribuées ici ; FORCE 2020 pour l'entraînement des faciès.

## Ce qu'il faut retenir

- La géologie n'améliore pas, de façon démontrable, la prédiction du débit avec 5 producteurs.
- Le LSTM ne fait pas mieux que la reconduction du débit de la veille.
- Le kh calculé prédit parfois bien la répartition du débit entre zones (F-14), mal ailleurs (F-11 B).
- L'interprétation géologique n'est pas validée par un géologue.

Le détail ci-dessous porte d'abord sur la caractérisation géologique (bloc A).

## Installation

```bash
python -m venv .venv
.venv\Scripts\activate        # Linux/macOS : source .venv/bin/activate
pip install -r requirements.txt
python -m unittest discover -s tests -v
```

`ruptures` est facultatif (il ne se compilait pas sous Python 3.14) : `sequence.py` a un repli.

## Données (non versionnées)

```
data/raw/force2020/train.csv        FORCE 2020 (github.com/bolgebrygg/Force-2020-Machine-Learning-competition)
data/raw/volve/<puits>/             LAS/DLIS pétrophysiques INPUT et OUTPUT, rapports, Facies.xlsx, core shift
data/raw/volve/Well_picks_Volve_v1.dat, Well_perforations_Volve.dat   sommets et perforations (Equinor)
```

`scripts/sync_volve_wells.py` copie les dossiers de puits `../15_9-*` vers `data/raw/volve/`.

## Ordre d'exécution

| # | Script | Rôle |
|---|---|---|
| S1–S2 | `s1_s2_inventaire_et_base.py` | inventaire, LAS/DLIS vers SQLite, FORCE en parquet |
| sommets | `s2c_charger_sommets.py` | sommets (MD, TVD, TVDSS) et perforations dans SQLite |
| déviation | `s2e_deviation.py` | relevés définitifs (24 puits) lus dans `VOLVE_PUBLIC.bck`, TVD et TVDSS |
| exports RMS | `s2d_exports_rms.py`, `s8d_test_zonation.py` | trajectoire et zonation des puits 19 (MD recalée sur le GR), contrôles |
| S3–S4 | `s3_s4_qc_exploration.py` | QC, normalisation du GR (≥ 2700 m MD), histogrammes et crossplots |
| S5 | `s5_facies_rf.py` | Random Forest sur FORCE, validation par puits (référence) |
| S6 | `s6_xgboost_volve.py`, `s6b_*.py`, `s6c_e5.py` | XGBoost et expériences d'amélioration |
| S6 final | `s6d_modele_final.py` | modèle retenu : FORCE jurassique, 6 classes |
| S6 contrôle | `s6e_controle_verite_terrain.py` | vérité terrain de 19A dans / hors carotte, décalage |
| S7 | `s7_electrofacies.py` | K-means et hiérarchique |
| S8 | `s8a_intervalles_reservoir.py` puis `s8_surfaces_candidates.py` | intervalles, surfaces candidates |
| S8 contrôle | `s8b_evaluation_raffinement.py` | raffinement mesuré sur puits synthétiques |
| S8 test externe | `s8c_test_sommets.py` | surfaces contre toit/base du Hugin |
| S9 | `s9a_planches_aveugles.py`, interprétation manuelle, `s9b_validation.py` | revue et score H1 |
| bloc B (préparation) | `s12a_vsp_temps_profondeur.py` | loi temps-profondeur du VSP de F-15A, table `checkshot` (temps bruts, non corrigés au datum) |
| S9 (assistant) | `s9c_interpretation_assistant.py`, `s9d_planches_assistant.py` | interprétation par l'IA, ni aveugle ni indépendante : **ne teste pas H1** |
| base | `s2b_charger_interpretations.py` | faciès, électrofaciès, surfaces dans SQLite |

## Résultats actuels et ce qu'ils valent

| Mesure | Valeur | Limite |
|---|---|---|
| FORCE jurassique, validation par puits (6 classes) | exactitude 0,68, F1 macro 0,43 | non comparable aux 12 classes de S5/S6 |
| Sable/boue contre faciès génétiques (GM09), 10 puits | AUC 0,83 | 95 % de sable ; référence de profondeur non vérifiée |
| 15/9-19A, SFINX **dans** les intervalles carottés | exactitude 0,81 (178 éch.) | 93 % de sable : « toujours sable » ferait mieux |
| 15/9-19A, SFINX **hors** carotte | exactitude 0,54 (444 éch.) | origine de la lithologie non documentée |
| Surfaces S8 contre limites de zones Hugin (3 puits 19, 5 m) | 27 % (brutes) | **pas mieux que le hasard** (28 %) |
| Niveaux cimentés (modèle RMS) retrouvés comme CARB/MARL | rappel 0,09 | référence : modèle d'Equinor, pas une mesure de carotte |
| Électrofaciès | 5 groupes, K-means stable | EF1/EF3 séparés surtout par le fluide (résistivité) |
| Surfaces séquentielles | 115 candidates, 20 puits | **non validées** (S9 en attente) |

## Règles

- Validation **par puits**. Les side-tracks d'un même puits ne sont pas indépendants.
- Les surfaces automatiques sont des candidates.
- S9 : interpréter **avant** de regarder `outputs/s8_*`. Format `outputs/manual_<puits>.csv` : `depth,kind` (SB, TS, MFS), MD.

## Hypothèse H1 (formulation retenue)

> H1 : une interprétation séquentielle proposée par un assistant à partir des diagraphies est retenue en grande partie
> par le géologue après vérification, et réduit le temps d'interprétation.

Mesures : part des propositions retenues (`outputs/revue/mesures_revue.csv`) ; temps de revue par puits comparé au temps
d'interprétation manuelle de F-5, sans proposition (à noter à la main). Seuil fixé avant la revue (2026-11-30) : **au moins 70 %** des propositions retenues, c'est-à-dire acceptées telles quelles, ou déplacées de 3 m au plus sans changer de type.

## Interprétation assistée (S9)

L'assistant propose, le géologue décide : `python scripts/s9e_revue_assistee.py preparer`, remplir
`outputs/revue/revue_<puits>.csv` (A accepter, D déplacer, T changer le type, R rejeter, N ajouter), puis
`python scripts/s9e_revue_assistee.py appliquer`. Mesures : part acceptée telle quelle (par niveau de confiance),
déplacements, rejets, ajouts. Biais d'ancrage : garder au moins un puits (F-5) sans proposition comme contrôle.

## Notebooks et livrables

- `notebooks/S3_controle_qualite.ipynb`, `notebooks/S4_exploration.ipynb` (créés par `scripts/creer_notebooks.py`).
- `scripts/s9f_parasequences_correlation.py` : paraséquences candidates et panneau de corrélation proposé.
- `scripts/s10_base_lisible.py` : base lisible `docs/base/volve_bloc_a.db`. `scripts/rapport_bloc_a.py` : rapport.
- Les notebooks sont publiés sans leurs sorties ; les exécuter suppose d'avoir téléchargé les données Volve.

## Interprétation intégrée (version courante)

`scripts/s9h_interpretation_integree.py` croise diagraphies, faciès GM09, zonation d'Equinor (base OpenWorks) et
biostratigraphie ; 19 puits (F-5 exclu, contrôle). Sorties `outputs/integree/`, fiches `outputs/revue/` (3 puits de H1) et
`outputs/revue_autres/`. Les propositions précédentes (lecture visuelle, règles) sont archivées dans
`outputs/archive_propositions_v1/`. La zonation étant une entrée, elle n'est plus un contrôle indépendant.

## Manques connus

F-7, F-9 et F-9A sans LAS pétrophysique ; pas de toit du Hugin pointé pour F-1, F-10 et F-15.
Profondeurs verticales : table `deviation` (écart contre le VSP de F-15A < 0,8 m, contre les sommets 0,01 m).
Les intervalles et surfaces de S8 restent calculés en MD.

## Application et restitution (S19, S20)

- Application Streamlit (lecture des résultats, aucun recalcul) : `pip install -r requirements-app.txt` puis `streamlit run app/app.py` depuis la racine. Elle lit `data/processed/` et `outputs/`, qui ne sont pas dans le dépôt (licence des données Volve).
- Docker : `docker compose up --build` (le dossier `data/processed` et `outputs` sont montés en lecture seule). L'image n'a pas été construite lors de la rédaction : le moteur Docker n'était pas démarré. Seul `docker compose config` a été vérifié.
- Documents : `python scripts/rapport_final.py`, `scripts/rapport_synthese_ABC.py`, `scripts/rapport_bloc_C.py`, `scripts/presentation_10min.py` (sortie dans `docs/`).
- Débit par zone : `scripts/s18b_zones_perforees.py` puis `scripts/s18c_plt.py` (lit les PLT Volve rangés dans `../PLT/<puits>/`, hors dépôt).
