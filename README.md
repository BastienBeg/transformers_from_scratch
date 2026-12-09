# Arithmetic Transformer · From Scratch

[![Tests](https://github.com/BastienBeg/transformers_from_scratch/actions/workflows/tests.yml/badge.svg)](https://github.com/BastienBeg/transformers_from_scratch/actions/workflows/tests.yml)
[![Licence MIT](https://img.shields.io/badge/licence-MIT-blue)](LICENSE)

Un Transformer encodeur-décodeur implémenté en PyTorch apprend à résoudre des additions et des soustractions **en français, de bout en bout**.

> **Entrée** · onze plus trente-cinq égale<br>
> **Sortie** · quarante-six

Le modèle livré atteint **99,08 % en validation (863/871)** et **98,75 % sur le jeu de test (870/881)**. Les opérandes et les résultats du domaine évalué vont de zéro à neuf cent quatre-vingt-dix-neuf.

## Lancer la démo

Depuis la racine du projet, avec Docker :

```bash
docker build -f webapp/Dockerfile -t arithmetic-transformer .
docker run --rm -p 8000:8000 arithmetic-transformer
```

Ou dans le devcontainer :

```bash
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 uvicorn webapp.app:app --port 8000
```

Pour rendre disponibles les runs entraînés dans le notebook avec Docker,
monter leur dossier depuis la racine du projet :

```bash
docker run --rm -p 8000:8000 \
  --mount "type=bind,source=$PWD/models/runs,target=/app/models/runs,readonly" \
  arithmetic-transformer
```

Ouvrir [localhost:8000](http://localhost:8000). Le checkpoint est fourni avec le projet dans [cfg_f6a2b296/run_001](models/runs/cfg_f6a2b296/run_001). La démo permet de saisir une opération, de comparer la prédiction à une réponse proposée et d’explorer l’attention par couche et par tête. Les modèles entraînés dans le notebook apparaissent dans le sélecteur de la démo.

<p align="center">
  <img src="docs/webapp_screenshot.png" alt="Démo française avec prédiction, schéma du Transformer et visualisation de l’attention" width="760">
</p>

## Des mots aux mots

Le tokenizer découpe les nombres en mots et en traits d’union. L’encodeur reçoit les deux opérandes, l’opérateur et « égale ». Le décodeur part de `[BOS]` et génère une réponse en français jusqu’à `[EOS]`. `[PAD]` sert à regrouper les séquences de longueurs différentes.

```mermaid
flowchart LR
  S["onze plus trente-cinq égale"] --> T["Tokens français"]
  T --> E["Encodeur × 3"]
  E --> D["Décodeur × 3"]
  B["[BOS] et tokens déjà générés"] --> D
  D --> O["quarante · - · six · [EOS]"]
```

L’inférence travaille sur les tokens français. Les opérations sur des entiers servent à fabriquer les exemples et à diagnostiquer les erreurs hors du modèle. Lorsqu’une réponse suit « égale », elle est comparée au texte généré après l’inférence.

L’implémentation couvre les embeddings, les positions apprises, l’attention multi-tête, les masques et les blocs encodeur-décodeur. Le modèle utilise **254 369 paramètres**, une dimension d'embedding de **64**, **4 têtes** et une couche feed-forward de dimension **128** dans chaque bloc. [Code du Transformer](src/model.py) · [Génération et chargement](src/model_utils.py)

## Données et résultats

Le corpus synthétique contient **13 009 expressions d’entraînement**, **871 de validation**
et **881 de test**. Les deux ordres d’une addition restent dans le même jeu.

| Mesure du modèle officiel | Exact match |
| --- | ---: |
| Validation, meilleur checkpoint à l’époque 187 sur 200 | 863/871 · 99,08 % |
| Jeu de test | 870/881 · 98,75 % |

L’exact match compare toute la séquence générée à la cible, fin de séquence comprise.
La démo affiche le score de test du modèle sélectionné.

<p align="center">
  <img src="docs/training_curves.png" alt="Perte d’entraînement et exact match en validation du modèle français" width="760">
</p>

## Explorer l’attention

Dans la démo, la matrice de gauche montre quels tokens de l’entrée l’encodeur consulte. Le graphe de droite montre ce que le décodeur consulte à chaque étape de génération, dans l’ordre où sont prédits les tokens. Voici une tête de la première couche de l’encodeur pour « onze plus trente-cinq égale ».

<p align="center">
  <img src="docs/attention_heatmap.png" alt="Matrice d’attention de l’encodeur pour onze plus trente-cinq égale" width="430">
</p>

## Reproduire et explorer

- [Notebook d’entraînement](notebooks/train_arithmetic.ipynb) · lire les tokens et les lots, charger ou entraîner un modèle, explorer les courbes, les erreurs et l’attention.
- [Entraîner et tester le modèle français](docs/training.md) · recette d’entraînement, données et utilisation dans la démo.
- [Notebook pédagogique](notebooks/notebook_transformers_pedagogique.ipynb) · cours illustré sur les Transformers.

```bash
python -m pytest
jupyter lab notebooks/train_arithmetic.ipynb
```

## Licence

[MIT](LICENSE)
