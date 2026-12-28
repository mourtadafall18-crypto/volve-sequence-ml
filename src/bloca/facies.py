"""S5-S6 - Classification supervisee des lithofacies.

Point cle : validation croisee PAR PUITS (GroupKFold). Une validation aleatoire
melange des echantillons voisins d'un meme puits et donne des scores trop optimistes.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import GroupKFold

# Codes de lithologie de FORCE 2020 (colonne FORCE_2020_LITHOFACIES_LITHOLOGY).
FORCE_LITHOLOGY = {
    30000: "Sandstone", 65030: "Sandstone/Shale", 65000: "Shale", 80000: "Marl",
    74000: "Dolomite", 70000: "Limestone", 70032: "Chalk", 88000: "Halite",
    86000: "Anhydrite", 99000: "Tuff", 90000: "Coal", 93000: "Basement",
}

FEATURES = ["GR_N", "RDEP", "RMED", "RHOB", "NPHI", "DTC", "PEF"]


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Variables derivees : log des resistivites, gradient et lissage du GR."""
    d = df.copy()
    for r in ("RDEP", "RMED"):
        if r in d:
            d[f"LOG_{r}"] = np.log10(d[r].clip(lower=0.01))
    if "GR_N" in d:
        d["GR_GRAD"] = d.groupby("WELL")["GR_N"].diff() if "WELL" in d else d["GR_N"].diff()
        roll = d.groupby("WELL")["GR_N"] if "WELL" in d else d["GR_N"]
        d["GR_MEAN5"] = roll.transform(lambda s: s.rolling(5, center=True, min_periods=1).mean())
    return d


def feature_columns(df: pd.DataFrame) -> list[str]:
    base = [c for c in FEATURES if c in df and c not in ("RDEP", "RMED")]
    extra = [c for c in ("LOG_RDEP", "LOG_RMED", "GR_GRAD", "GR_MEAN5") if c in df]
    return base + extra


def make_model(kind: str = "rf", random_state: int = 42):
    if kind == "xgb":
        from xgboost import XGBClassifier  # pip install xgboost
        return XGBClassifier(n_estimators=400, max_depth=6, learning_rate=0.05,
                             subsample=0.8, colsample_bytree=0.8, tree_method="hist",
                             random_state=random_state)
    # Random Forest gere mal les NaN selon la version : on impute dans le pipeline.
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import make_pipeline
    return make_pipeline(SimpleImputer(strategy="median"),
                         RandomForestClassifier(n_estimators=300, min_samples_leaf=3,
                                                class_weight="balanced", n_jobs=-1,
                                                random_state=random_state))


def cross_validate_by_well(df: pd.DataFrame, target: str = "LITH", kind: str = "rf",
                           n_splits: int = 5) -> dict:
    """Validation croisee par puits. Renvoie scores par pli et predictions hors-pli."""
    feats = feature_columns(df)
    data = df.dropna(subset=[target])
    X, y, groups = data[feats], data[target], data["WELL"]
    classes = np.sort(y.unique())
    y_idx = pd.Series(np.searchsorted(classes, y), index=y.index)  # XGBoost veut 0..n-1
    oof = pd.Series(index=data.index, dtype=object)
    scores = []
    for fold, (tr, te) in enumerate(GroupKFold(n_splits=n_splits).split(X, y, groups)):
        model = make_model(kind)
        model.fit(X.iloc[tr], y_idx.iloc[tr])
        pred = classes[model.predict(X.iloc[te]).astype(int)]
        oof.iloc[te] = pred
        scores.append({
            "fold": fold, "test_wells": sorted(groups.iloc[te].unique()),
            "accuracy": float((pred == y.iloc[te].values).mean()),
            "f1_macro": float(f1_score(y.iloc[te], pred, average="macro")),
        })
    return {
        "scores": pd.DataFrame(scores), "oof": oof, "features": feats,
        "report": classification_report(y, oof.astype(y.dtype), zero_division=0),
        "confusion": pd.DataFrame(confusion_matrix(y, oof.astype(y.dtype), labels=classes),
                                  index=classes, columns=classes),
    }


def fit_and_predict(train: pd.DataFrame, apply_to: pd.DataFrame, target="LITH", kind="rf"):
    """Entraine sur FORCE 2020 et predit sur Volve (S6). Renvoie aussi les probabilites,
    utiles pour signaler les intervalles ou le modele hesite."""
    feats = [f for f in feature_columns(train) if f in apply_to]
    data = train.dropna(subset=[target])
    classes = np.sort(data[target].unique())
    model = make_model(kind)
    model.fit(data[feats], np.searchsorted(classes, data[target]))
    proba = model.predict_proba(apply_to[feats])
    out = apply_to.copy()
    out["LITH_PRED"] = classes[proba.argmax(axis=1)]
    out["LITH_PROBA"] = proba.max(axis=1)
    return out, model, feats
