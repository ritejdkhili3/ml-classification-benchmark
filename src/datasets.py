"""Jeux de données publics fournis avec scikit-learn : le projet fonctionne sans téléchargement."""
from dataclasses import dataclass

import numpy as np
from sklearn.datasets import load_breast_cancer, load_digits


@dataclass
class Dataset:
    name: str
    title: str
    X: np.ndarray
    y: np.ndarray
    labels: list[str]

    @property
    def binary(self) -> bool:
        return len(np.unique(self.y)) == 2


def breast_cancer() -> Dataset:
    """Diagnostic de tumeur (bénigne / maligne) à partir de 30 mesures de cellules — 569 patientes."""
    d = load_breast_cancer()
    # On recode pour que 1 = maligne (la classe qu'on cherche à détecter).
    return Dataset("breast_cancer", "Diagnostic cancer du sein (binaire)", d.data, 1 - d.target, ["bénigne", "maligne"])


def digits() -> Dataset:
    """Reconnaissance de chiffres manuscrits 8x8 pixels (10 classes) — 1 797 images."""
    d = load_digits()
    return Dataset("digits", "Chiffres manuscrits (10 classes)", d.data, d.target, [str(i) for i in range(10)])


ALL = {"breast_cancer": breast_cancer, "digits": digits}
