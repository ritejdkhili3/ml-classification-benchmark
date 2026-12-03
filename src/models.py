"""Les 8 modèles comparés, chacun avec sa grille d'hyperparamètres.

Grilles volontairement compactes : le benchmark complet tourne en quelques minutes sur un portable.
Chaque modèle est un Pipeline : la normalisation est apprise DANS la validation croisée (pas de fuite de données).
"""
from lightgbm import LGBMClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

SEED = 42


def _scaled(model):
    return Pipeline([("scaler", StandardScaler()), ("model", model)])


def _raw(model):
    # Les arbres n'ont pas besoin de normalisation.
    return Pipeline([("model", model)])


def catalog(fast: bool = False) -> dict:
    """Renvoie {nom: (pipeline, grille)}. fast=True : grilles réduites pour les tests."""
    models = {
        "Naive Bayes": (_scaled(GaussianNB()), {"model__var_smoothing": [1e-9, 1e-7]}),
        "Régression logistique": (
            _scaled(LogisticRegression(max_iter=5000)),
            {"model__C": [0.01, 0.1, 1, 10]},
        ),
        "KNN": (_scaled(KNeighborsClassifier()), {"model__n_neighbors": [3, 7], "model__weights": ["uniform", "distance"]}),
        "SVM (RBF)": (
            _scaled(SVC(kernel="rbf", probability=True, random_state=SEED)),
            {"model__C": [1, 10], "model__gamma": ["scale", 0.01]},
        ),
        "MLP": (
            _scaled(MLPClassifier(max_iter=2000, early_stopping=True, random_state=SEED)),
            {"model__hidden_layer_sizes": [(128, 64)], "model__alpha": [1e-4, 1e-2]},
        ),
        "Random Forest": (
            _raw(RandomForestClassifier(n_estimators=300, random_state=SEED, n_jobs=1)),
            {"model__max_depth": [None, 10]},
        ),
        "XGBoost": (
            _raw(XGBClassifier(n_estimators=300, random_state=SEED, n_jobs=1, eval_metric="logloss", tree_method="hist")),
            {"model__max_depth": [3, 6], "model__learning_rate": [0.05, 0.1]},
        ),
        "LightGBM": (
            _raw(LGBMClassifier(n_estimators=300, random_state=SEED, n_jobs=1, verbose=-1)),
            {"model__num_leaves": [15, 31], "model__learning_rate": [0.05, 0.1]},
        ),
    }
    if fast:
        models = {k: (p, {key: vals[:1] for key, vals in g.items()}) for k, (p, g) in models.items()}
    return models
