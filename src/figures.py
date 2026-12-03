"""Graphiques du README.  Usage : python -m src.figures  (après src.benchmark)"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.metrics import ConfusionMatrixDisplay
from sklearn.model_selection import train_test_split

from src.datasets import breast_cancer, digits
from src.models import SEED, catalog

FIG = Path(__file__).resolve().parent.parent / "reports" / "figures"
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False})


def comparison(results: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    for ax, (ds, g) in zip(axes, results.groupby("dataset")):
        g = g.sort_values("f1")
        colors = ["#14b8a6" if r == 1 else "#94a3b8" for r in g["rang"]]
        ax.barh(g["modele"], g["f1"], xerr=g["f1_std"], color=colors, capsize=3)
        lo = max(0.0, g["f1"].min() - 0.08)
        ax.set_xlim(lo, 1.0)
        ax.set_title({"breast_cancer": "Cancer du sein (F1)", "digits": "Chiffres manuscrits (F1 macro)"}[ds])
        for y, (v, s) in enumerate(zip(g["f1"], g["f1_std"])):
            ax.text(v + s + 0.003, y, f"{v:.3f}", va="center", fontsize=8)
    fig.suptitle("Validation croisée imbriquée 5×3 — moyenne ± écart-type sur les plis externes")
    fig.tight_layout()
    fig.savefig(FIG / "comparaison_modeles.png")
    plt.close(fig)


def decision_boundaries() -> None:
    """Frontières de décision sur les 2 premières composantes principales : on VOIT comment chaque modèle découpe l'espace."""
    ds = breast_cancer()
    X2 = PCA(2, random_state=SEED).fit_transform((ds.X - ds.X.mean(0)) / ds.X.std(0))
    models = catalog()
    names = ["Régression logistique", "KNN", "SVM (RBF)", "Random Forest", "XGBoost", "MLP"]
    xx, yy = np.meshgrid(np.linspace(X2[:, 0].min() - 1, X2[:, 0].max() + 1, 300),
                         np.linspace(X2[:, 1].min() - 1, X2[:, 1].max() + 1, 300))
    fig, axes = plt.subplots(2, 3, figsize=(12, 7.5))
    for ax, name in zip(axes.ravel(), names):
        pipe = models[name][0]
        pipe.fit(X2, ds.y)
        zz = pipe.predict_proba(np.c_[xx.ravel(), yy.ravel()])[:, 1].reshape(xx.shape)
        ax.contourf(xx, yy, zz, levels=20, cmap="RdBu_r", alpha=0.75)
        ax.contour(xx, yy, zz, levels=[0.5], colors="k", linewidths=1)
        ax.scatter(X2[:, 0], X2[:, 1], c=ds.y, cmap="RdBu_r", edgecolor="k", s=12, linewidth=0.3)
        ax.set_title(name)
        ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle("Frontières de décision (2 composantes principales, cancer du sein) — rouge = maligne")
    fig.tight_layout()
    fig.savefig(FIG / "frontieres_decision.png")
    plt.close(fig)


def confusion(results: pd.DataFrame) -> None:
    ds = digits()
    best = results[(results.dataset == "digits") & (results.rang == 1)].iloc[0]["modele"]
    pipe, _ = catalog()[best]
    Xtr, Xte, ytr, yte = train_test_split(ds.X, ds.y, test_size=0.25, stratify=ds.y, random_state=SEED)
    pipe.fit(Xtr, ytr)
    fig, ax = plt.subplots(figsize=(6, 5.4))
    ConfusionMatrixDisplay.from_estimator(pipe, Xte, yte, ax=ax, cmap="Greens", colorbar=False)
    ax.set_title(f"Chiffres manuscrits — {best} (jeu de test 25 %)")
    fig.tight_layout()
    fig.savefig(FIG / "confusion_digits.png")
    plt.close(fig)


if __name__ == "__main__":
    FIG.mkdir(parents=True, exist_ok=True)
    res = pd.read_csv(FIG.parent / "results.csv")
    comparison(res)
    decision_boundaries()
    confusion(res)
    print(f"Figures → {FIG}")
