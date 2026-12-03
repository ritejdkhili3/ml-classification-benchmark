import numpy as np
from sklearn.model_selection import cross_val_score, StratifiedKFold

from src.benchmark import run
from src.datasets import breast_cancer, digits
from src.models import catalog


def test_datasets_charges():
    bc, dg = breast_cancer(), digits()
    assert bc.X.shape == (569, 30) and bc.binary and bc.y.mean() < 0.5  # 1 = maligne (minoritaire)
    assert dg.X.shape == (1797, 64) and not dg.binary


def test_catalogue_complet():
    noms = set(catalog())
    assert {"SVM (RBF)", "XGBoost", "Random Forest", "KNN", "LightGBM", "Régression logistique"} <= noms


def test_pas_de_fuite_la_normalisation_est_dans_le_pipeline():
    pipe, _ = catalog()["SVM (RBF)"]
    assert pipe.steps[0][0] == "scaler"


def test_benchmark_rapide_produit_des_scores_coherents():
    df = run(fast=True, datasets=["breast_cancer"])
    assert len(df) == len(catalog())
    assert df["f1"].between(0, 1).all() and df["roc_auc"].between(0.5, 1).all()
    assert df["rang"].min() == 1
    assert df.loc[df["rang"] == 1, "p_vs_meilleur"].eq(1.0).all()


def test_svm_bat_largement_le_hasard_sur_les_chiffres():
    ds = digits()
    pipe, _ = catalog()["SVM (RBF)"]
    scores = cross_val_score(pipe, ds.X, ds.y, cv=StratifiedKFold(3, shuffle=True, random_state=0), scoring="accuracy")
    assert np.mean(scores) > 0.95  # hasard = 10 %
