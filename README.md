# 📊 Classification : 8 modèles comparés rigoureusement (SVM, XGBoost, Random Forest...)

![tests](https://github.com/ritejdkhili3/ml-classification-benchmark/actions/workflows/tests.yml/badge.svg)

**Question :** sur un problème de classification, quel modèle choisir ? XGBoost est souvent présenté comme « le meilleur partout ». Ce projet le vérifie **honnêtement** : 8 modèles, 2 problèmes très différents, et une méthode d'évaluation qui ne triche pas.

| Jeu de données | Type | Taille |
|---|---|---|
| **Diagnostic du cancer du sein** (Wisconsin) | binaire : bénigne / maligne | 569 patientes, 30 mesures |
| **Chiffres manuscrits** (8×8 pixels) | 10 classes | 1 797 images, 64 pixels |

Les deux jeux sont fournis avec scikit-learn : **aucun téléchargement**, tout est reproductible.

**Modèles :** Naive Bayes · Régression logistique · KNN · **SVM (noyau RBF)** · MLP · **Random Forest** · **XGBoost** · **LightGBM**

---

## Méthode : validation croisée imbriquée

```
Boucle externe (5 plis)  → mesure la performance sur des données jamais vues
└── Boucle interne (3 plis, GridSearchCV) → choisit les hyperparamètres
```

Si on règle les hyperparamètres puis qu'on annonce le meilleur score obtenu, ce score est **trop optimiste** : on a choisi le réglage en regardant les données de test. La boucle externe évite ce piège.

Autres précautions :
- **Normalisation dans le pipeline** (`StandardScaler` → modèle) : elle est apprise uniquement sur les plis d'entraînement, donc pas de fuite de données.
- **Mêmes plis pour tous les modèles** (graine fixe), ce qui permet une comparaison appariée.
- **Test de Wilcoxon** entre chaque modèle et le meilleur.

## Résultats

![comparaison](reports/figures/comparaison_modeles.png)

| | Cancer du sein — F1 | AUC | | Chiffres — F1 macro | AUC |
|---|---|---|---|---|---|
| 🥇 | **Régression logistique 0,961** | 0,994 | 🥇 | **SVM (RBF) 0,985** | 1,000 |
| 🥈 | SVM (RBF) 0,959 | **0,996** | 🥈 | Random Forest 0,979 | 0,999 |
| 🥉 | LightGBM 0,954 | 0,994 | 🥉 | KNN 0,977 | 0,995 |
| | KNN 0,953 | 0,987 | | LightGBM 0,976 | 1,000 |
| | XGBoost 0,949 | 0,993 | | Régression logistique 0,968 | 0,999 |
| | MLP 0,946 | 0,989 | | XGBoost 0,965 | 0,999 |
| | Random Forest 0,935 | 0,990 | | MLP 0,958 | 0,998 |
| | Naive Bayes 0,904 | 0,985 | | Naive Bayes 0,827 | 0,976 |

Le détail (écarts-types, temps, hyperparamètres retenus, p-values) est dans [`reports/results.csv`](reports/results.csv). Ces résultats et les graphiques sont **régénérés automatiquement par GitHub Actions** à chaque modification du code. Les scores peuvent varier légèrement (± 0,01) selon les versions des bibliothèques.

### Ce qu'on apprend

1. **XGBoost n'est pas automatiquement le meilleur.** Il finit 5e sur le cancer du sein et 6e sur les chiffres. Sur le cancer du sein, une **régression logistique** fait mieux, environ 7 fois plus vite, et elle reste interprétable. Sur des données petites et presque linéairement séparables, un modèle simple suffit.
2. **Le SVM gagne sur les images.** Les chiffres forment des groupes « ronds » dans l'espace des pixels, et le noyau RBF les entoure très bien. Les arbres coupent l'espace en rectangles, ce qui convient moins.
3. **Les écarts entre les 3 premiers sont dans le bruit.** Sur le cancer du sein, l'écart-type (~0,025) est plus grand que l'écart entre les modèles (~0,002). Le test de Wilcoxon ne voit pas de différence. Avec 5 plis, sa p-value ne peut pas descendre sous 0,0625 : **aucune différence n'est démontrée à 5 %**. C'est une limite à connaître avant d'annoncer « le modèle X est meilleur ».
4. **Naive Bayes est nettement en retrait**, car son hypothèse d'indépendance est fausse : les pixels voisins sont corrélés.

En pratique, pour le cancer du sein, je choisirais la régression logistique : même performance, plus rapide, et un médecin peut lire ses coefficients.

### Comment chaque modèle découpe l'espace

![frontieres](reports/figures/frontieres_decision.png)

Les données sont projetées sur leurs 2 composantes principales :
- **Régression logistique** : une droite.
- **SVM** : une courbe lisse.
- **KNN** : une frontière irrégulière qui suit les points.
- **Random Forest et XGBoost** : des marches d'escalier, parallèles aux axes.

### Erreurs du meilleur modèle sur les chiffres

<img src="reports/figures/confusion_digits.png" width="420">

## Lancer le projet

```bash
git clone https://github.com/ritejdkhili3/ml-classification-benchmark.git
cd ml-classification-benchmark
pip install -r requirements.txt

python -m src.benchmark      # benchmark complet (~2 min) → reports/results.csv
python -m src.figures        # graphiques → reports/figures/
python -m pytest -v          # tests
```

## Structure

```
├── src/
│   ├── datasets.py    # chargement des 2 jeux de données
│   ├── models.py      # 8 pipelines + grilles d'hyperparamètres
│   ├── benchmark.py   # validation croisée imbriquée + test de Wilcoxon
│   └── figures.py     # graphiques
├── reports/           # résultats et figures
└── tests/
```

## Pistes d'amélioration
- Répéter la validation croisée (5×5 plis) pour un test statistique plus puissant.
- Remplacer GridSearch par une recherche bayésienne (Optuna).
- Ajouter un jeu de données tabulaire déséquilibré (fraude), où le *boosting* est souvent plus fort.

---
**Ritej Dkhili** — AI & Data Engineer · [Portfolio](https://ritejdkhili3.github.io)
