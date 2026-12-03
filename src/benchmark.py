"""Benchmark par validation croisée IMBRIQUÉE.

- Boucle interne (3 plis) : GridSearchCV choisit les hyperparamètres.
- Boucle externe (5 plis) : mesure la performance sur des données jamais vues par le réglage.
Sans boucle externe, le score du meilleur réglage est optimiste (on a « triché » en choisissant sur le test).

Usage : python -m src.benchmark            (complet)
        python -m src.benchmark --fast     (rapide)
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold

from src.datasets import ALL, Dataset
from src.models import SEED, catalog

REPORTS = Path(__file__).resolve().parent.parent / "reports"


def evaluate(ds: Dataset, name: str, pipeline, grid, outer: int = 5, inner: int = 3) -> dict:
    cv_out = StratifiedKFold(outer, shuffle=True, random_state=SEED)
    cv_in = StratifiedKFold(inner, shuffle=True, random_state=SEED)
    scoring = "roc_auc" if ds.binary else "f1_macro"
    acc, f1, auc, fit_s, best = [], [], [], [], []
    for train, test in cv_out.split(ds.X, ds.y):
        search = GridSearchCV(pipeline, grid, cv=cv_in, scoring=scoring, n_jobs=-1)
        t0 = time.perf_counter()
        search.fit(ds.X[train], ds.y[train])
        fit_s.append(time.perf_counter() - t0)
        pred = search.predict(ds.X[test])
        proba = search.predict_proba(ds.X[test])
        acc.append(accuracy_score(ds.y[test], pred))
        f1.append(f1_score(ds.y[test], pred, average="binary" if ds.binary else "macro"))
        auc.append(roc_auc_score(ds.y[test], proba[:, 1]) if ds.binary
                   else roc_auc_score(ds.y[test], proba, multi_class="ovr"))
        best.append({k.replace("model__", ""): v for k, v in search.best_params_.items()})
    return {"dataset": ds.name, "modele": name,
            "accuracy": np.mean(acc), "accuracy_std": np.std(acc),
            "f1": np.mean(f1), "f1_std": np.std(f1), "f1_plis": f1,
            "roc_auc": np.mean(auc), "temps_s": np.mean(fit_s),
            "params_frequents": max(map(json.dumps, best), key=list(map(json.dumps, best)).count)}


def compare_to_best(df: pd.DataFrame) -> pd.DataFrame:
    """Test de Wilcoxon apparié (mêmes plis) entre chaque modèle et le meilleur de son jeu de données.
    Avec 5 plis le test est peu puissant : on l'utilise comme indice, pas comme preuve."""
    rows = []
    for ds, g in df.groupby("dataset"):
        top = g.loc[g["f1"].idxmax()]
        for _, r in g.iterrows():
            p = 1.0 if r["modele"] == top["modele"] else stats.wilcoxon(top["f1_plis"], r["f1_plis"]).pvalue
            rows.append({"dataset": ds, "modele": r["modele"], "p_vs_meilleur": round(float(p), 3)})
    return df.merge(pd.DataFrame(rows), on=["dataset", "modele"])


def run(fast: bool = False, datasets: list[str] | None = None) -> pd.DataFrame:
    results = []
    for key in datasets or list(ALL):
        ds = ALL[key]()
        for name, (pipe, grid) in catalog(fast).items():
            r = evaluate(ds, name, pipe, grid, outer=3 if fast else 5, inner=2 if fast else 3)
            print(f"[{ds.name:13}] {name:22} F1={r['f1']:.3f} ± {r['f1_std']:.3f}  AUC={r['roc_auc']:.3f}  {r['temps_s']:.1f}s")
            results.append(r)
    df = compare_to_best(pd.DataFrame(results))
    df["rang"] = df.groupby("dataset")["f1"].rank(ascending=False, method="min").astype(int)
    return df.sort_values(["dataset", "rang"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--fast", action="store_true")
    args = ap.parse_args()
    df = run(fast=args.fast)
    REPORTS.mkdir(exist_ok=True)
    df.drop(columns=["f1_plis"]).round(4).to_csv(REPORTS / "results.csv", index=False)
    print(f"\nRésultats → {REPORTS / 'results.csv'}")
