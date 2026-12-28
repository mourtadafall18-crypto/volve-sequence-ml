"""S17 (bloc C) - ANN tabulaire et LSTM : debit d'huile avec et sans variables geologiques (test de H4).

Memes donnees, memes decoupages, memes jeux d'entrees A et B que S16 (voir ce script pour les definitions).
- ANN : perceptron a 2 couches cachees (64, 32) sur les variables tabulaires de S16 (scenarios diagnostic et prevision).
- LSTM : fenetre des 30 jours precedant le jour a predire (debit d'huile, water cut, pression de fond, duse, heures,
  injection de champ, indicateur de marche), un puits a la fois ; les variables geologiques statiques (jeu B) sont
  concatenees a l'etat cache final. C'est un scenario de prevision (information jusqu'a la veille).
- Standardisation et imputation calculees sur les donnees d'entrainement ; arret precoce sur les jours >= 2015-01-01
  de l'entrainement ; 3 graines moyennees ; torch CPU.
Sorties : outputs/s17_scores.csv, s17_comparaison_H4.csv (tous modeles sur le test), s17_log.txt
"""
from pathlib import Path
import sys
import copy
import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
import s16_ml_production as s16

RACINE = s16.RACINE
OUT = s16.OUT
CUT = s16.CUT
VAL_DEBUT = pd.Timestamp("2015-01-01")
L = 30
SEQ_COLS = ["q_huile", "water_cut", "p_fond", "duse_pct", "heures", "inj_champ_sm3", "marche"]
EPOCHS, BATCH = 60, 128
torch.set_num_threads(4)


class MLP(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(n, 64), nn.ReLU(), nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)


class LSTMNet(nn.Module):
    def __init__(self, n_seq, n_stat):
        super().__init__()
        self.lstm = nn.LSTM(n_seq, 32, batch_first=True)
        self.head = nn.Sequential(nn.Linear(32 + n_stat, 16), nn.ReLU(), nn.Linear(16, 1))

    def forward(self, x, s):
        h = self.lstm(x)[0][:, -1]
        return self.head(torch.cat([h, s], 1) if s.shape[1] else h).squeeze(-1)


def entraine(model, fwd, tr, va, ytr, yva, seed):
    """tr, va : tuples de tenseurs d'entree ; arret precoce sur la validation."""
    torch.manual_seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    lossf = nn.MSELoss()
    best, etat, patience = 1e18, None, 0
    n = len(ytr)
    for ep in range(EPOCHS):
        model.train()
        perm = torch.randperm(n)
        for i in range(0, n, BATCH):
            idx = perm[i:i + BATCH]
            opt.zero_grad()
            loss = lossf(fwd(model, *[t[idx] for t in tr]), ytr[idx]); loss.backward(); opt.step()
        model.eval()
        with torch.no_grad():
            v = lossf(fwd(model, *va), yva).item()
        if v < best - 1e-4:
            best, etat, patience = v, copy.deepcopy(model.state_dict()), 0
        else:
            patience += 1
            if patience >= 8:
                break
    model.load_state_dict(etat)
    return model


def tabulaire(d, cols, tr_mask, te_mask, seed):
    imp = SimpleImputer(strategy="median").fit(d.loc[tr_mask, cols])
    sc = StandardScaler().fit(imp.transform(d.loc[tr_mask, cols]))
    X = lambda m: torch.tensor(sc.transform(imp.transform(d.loc[m, cols])), dtype=torch.float32)
    mu, sd = d.loc[tr_mask, "q_huile"].mean(), d.loc[tr_mask, "q_huile"].std()
    y = lambda m: torch.tensor(((d.loc[m, "q_huile"] - mu) / sd).to_numpy(), dtype=torch.float32)
    va_m = tr_mask & (d["date"] >= VAL_DEBUT); tr_m = tr_mask & ~va_m
    # le scaler/imputer ont ete ajustes sur tout l'entrainement : c'est un choix assume (pas de fuite du test)
    modele = entraine(MLP(len(cols)), lambda m, x: m(x), (X(tr_m),), (X(va_m),), y(tr_m), y(va_m), seed)
    modele.eval()
    with torch.no_grad():
        return modele(X(te_mask)).numpy() * sd + mu


def fenetres(prod, d):
    """Pour chaque ligne de d (jour en marche), fenetre des L jours precedents du meme puits."""
    out = np.full((len(d), L, len(SEQ_COLS)), np.nan, dtype=np.float32)
    pos = {}
    for w, g in prod.groupby("puits"):
        g = g.sort_values("date").reset_index(drop=True)
        g["marche"] = (g["etat"] == "marche").astype(float)
        a = g[SEQ_COLS].to_numpy(dtype=np.float32)
        pos[w] = (a, {t: i for i, t in enumerate(g["date"])})
    ok = np.zeros(len(d), bool)
    for k, (w, t) in enumerate(zip(d["puits"], d["date"])):
        a, ix = pos[w]
        i = ix.get(t)
        if i is not None and i >= L:
            out[k] = a[i - L:i]; ok[k] = True
    return out, ok


def sequence(d, S, ok, tr_mask, te_mask, jeu_B, seed):
    tr_mask, te_mask = tr_mask & ok, te_mask & ok
    # statistiques de standardisation sur l'entrainement, NaN -> 0 apres standardisation
    flat = S[tr_mask.to_numpy()].reshape(-1, len(SEQ_COLS))
    mu, sd = np.nanmean(flat, 0), np.nanstd(flat, 0) + 1e-6
    prep = lambda m: torch.tensor(np.nan_to_num((S[m.to_numpy()] - mu) / sd), dtype=torch.float32)
    if jeu_B:
        sc = StandardScaler().fit(d.loc[tr_mask, s16.GEO])
        st = lambda m: torch.tensor(sc.transform(d.loc[m, s16.GEO]), dtype=torch.float32)
    else:
        st = lambda m: torch.zeros((int(m.sum()), 0))
    ymu, ysd = d.loc[tr_mask, "q_huile"].mean(), d.loc[tr_mask, "q_huile"].std()
    y = lambda m: torch.tensor(((d.loc[m, "q_huile"] - ymu) / ysd).to_numpy(), dtype=torch.float32)
    va_m = tr_mask & (d["date"] >= VAL_DEBUT); tr_m = tr_mask & ~va_m
    n_stat = len(s16.GEO) if jeu_B else 0
    modele = entraine(LSTMNet(len(SEQ_COLS), n_stat), lambda m, x, s: m(x, s), (prep(tr_m), st(tr_m)),
                      (prep(va_m), st(va_m)), y(tr_m), y(va_m), seed)
    modele.eval()
    with torch.no_grad():
        p = modele(prep(te_mask), st(te_mask)).numpy() * ysd + ymu
    return p, te_mask


def main():
    d = s16.charge()
    prod = pd.read_csv(RACINE / "data/processed/production_propre.csv", parse_dates=["date"])
    S, ok = fenetres(prod, d)
    print("lignes :", len(d), "; avec fenetre complete :", int(ok.sum()), flush=True)
    lignes = []

    def enreg(scen, jeu, plan, nom, pred, te):
        for w, g in d[te].groupby("puits"):
            lignes.append({"scenario": scen, "jeu": jeu, "plan": plan, "modele": nom, "puits": w,
                           **s16.score(g["q_huile"].to_numpy(), pred[g.index].to_numpy())})
        lignes.append({"scenario": scen, "jeu": jeu, "plan": plan, "modele": nom, "puits": "TOUS",
                       **s16.score(d.loc[te, "q_huile"].to_numpy(), pred[te].to_numpy())})

    for jeu_nom, geo in (("A_exploitation", False), ("B_exploitation+geologie", True)):
        for plan in ("temporel", "puits_laisse"):
            # ANN (deux scenarios) et LSTM (prevision)
            for scen in ("diagnostic", "prevision"):
                cols = s16.SCEN[scen] + (s16.GEO if geo else [])
                pred = pd.Series(np.nan, index=d.index)
                for seed in (0, 1, 2):
                    if plan == "temporel":
                        tr = d["date"] < CUT; te = ~tr
                        pred[te] = pred[te].fillna(0) + tabulaire(d, cols, tr, te, seed) / 3
                    else:
                        for w in d["puits"].unique():
                            tr = d["puits"] != w; te = (d["puits"] == w) & (d["date"] >= CUT)
                            pred[te] = pred[te].fillna(0) + tabulaire(d, cols, tr, te, seed) / 3
                enreg(scen, jeu_nom, plan, "ANN", pred, d["date"] >= CUT)
                print("ANN", scen, jeu_nom, plan, "ok", flush=True)
            pred = pd.Series(np.nan, index=d.index); masque = pd.Series(False, index=d.index)
            for seed in (0, 1, 2):
                if plan == "temporel":
                    tr = d["date"] < CUT
                    p, te = sequence(d, S, ok, tr, ~tr, geo, seed)
                    pred[te] = pred[te].fillna(0) + p / 3; masque |= te
                else:
                    for w in d["puits"].unique():
                        tr = d["puits"] != w; te0 = (d["puits"] == w) & (d["date"] >= CUT)
                        p, te = sequence(d, S, ok, tr, te0, geo, seed)
                        pred[te] = pred[te].fillna(0) + p / 3; masque |= te
            enreg("prevision", jeu_nom, plan, "LSTM", pred, masque)
            print("LSTM", jeu_nom, plan, "ok", flush=True)

    R = pd.DataFrame(lignes)
    R.to_csv(OUT / "s17_scores.csv", index=False, encoding="utf-8-sig")
    S16 = pd.read_csv(OUT / "s16_scores.csv")
    allm = pd.concat([S16, R], ignore_index=True)
    tout = allm[(allm["puits"] == "TOUS") & (allm["scenario"] == "prevision")]
    comp = tout.pivot_table(index=["plan", "modele"], columns="jeu", values=["RMSE", "R2"]).round(2)
    ref = pd.read_csv(OUT / "s15_arps_par_puits.csv")
    comp.to_csv(OUT / "s17_comparaison_H4.csv", encoding="utf-8-sig")
    pd.set_option("display.width", 250)
    print(comp.to_string())
    print("\nReferences S15 (RMSE moyenne sur les puits) : Arps %.0f, persistance %.0f" % (ref["RMSE_Arps"].mean(), ref["RMSE_persistance"].mean()))
    dg = allm[(allm["puits"] == "TOUS") & (allm["scenario"] == "diagnostic")].pivot_table(
        index=["plan", "modele"], columns="jeu", values="RMSE").round(0)
    print("\nDiagnostic (RMSE) :"); print(dg.to_string())
    dlt = R.pivot_table(index=["scenario", "plan", "modele", "puits"], columns="jeu", values="RMSE")
    dlt["delta"] = dlt["B_exploitation+geologie"] - dlt["A_exploitation"]
    print("\nPuits ou la geologie reduit la RMSE (sur 5) :")
    print((dlt[dlt.index.get_level_values("puits") != "TOUS"]["delta"] < 0).groupby(level=["scenario", "plan", "modele"]).sum().to_string())


if __name__ == "__main__":
    main()
