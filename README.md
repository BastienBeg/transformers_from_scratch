<div align="center">

# Arithmetic Transformer - From Scratch

[![tests](https://github.com/BastienBeg/transformers_from_scratch/actions/workflows/tests.yml/badge.svg)](https://github.com/BastienBeg/transformers_from_scratch/actions/workflows/tests.yml)
[![Python](https://img.shields.io/badge/python-3.11-blue?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.14-ee4c2c?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.165-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![License](https://img.shields.io/badge/licence-MIT-blue)](LICENSE)

Transformer seq2seq écrit de zéro en PyTorch, entraîné à faire des additions
et des soustractions sur des données synthétiques équilibrées par type d'opération.

</div>

---

## Démo

```bash
pip install -r webapp/requirements-web.txt
uvicorn webapp.app:app --port 8000
```

Ou avec Docker, depuis la racine du dépôt :

```bash
docker build -f webapp/Dockerfile -t arithmetic-transformer .
docker run -p 8000:8000 arithmetic-transformer
```

Puis ouvrir [http://localhost:8000](http://localhost:8000). Le modèle de démo
(`models/cfg_aefc2b62`) est versionné dans le dépôt : rien à entraîner.

<p align="center">
  <img src="docs/webapp_screenshot.png" alt="Interface web" width="700">
</p>

---

## Fonctionnalités

- **Transformer from scratch** : encodeur, décodeur, multi-head attention, positional encoding, tout est implémenté sans `nn.Transformer`
- **Dataset équilibré et sans fuite** : 31 types d'opérations, chacun avec le même budget d'exemples, paires uniques et jeux train / validation / test disjoints
- **99,7 % de précision sur le jeu de test**, mesurée en génération autorégressive (le modèle ne voit jamais la réponse)
- **Interface web interactive** : test des prédictions, visualisation de l'attention, sélection des modèles entraînés
- **Sauvegarde par run** : chaque entraînement est versionné avec sa configuration, son historique et ses métriques

---

## Architecture

```mermaid
graph LR
    src["54+39="] --> Emb[Embedding]
    Emb --> Pos[Positional Encoding]
    Pos --> Enc[Encoder x3]
    tgt["="] --> Emb2[Embedding]
    Emb2 --> Pos2[Positional Encoding]
    Pos2 --> Dec[Decoder x3]
    Enc --> Dec
    Dec --> Out[Projection]
    Out --> logits[Logits]
```

Le modèle suit l'architecture Transformer originale (Vaswani et al., 2017) :

- **Embedding** : chaque caractère est projeté dans un espace de dimension `d_model`
- **Positional Encoding** (appris) : injection de l'information de position
- **Encodeur** : 3 couches de self-attention + feed-forward, avec add & norm
- **Décodeur** : 3 couches de self-attention causale + cross-attention sur l'encodeur + feed-forward
- **Sortie** : projection linéaire sur le vocabulaire (14 tokens : 0-9, +, -, =, PAD)

---

## Dataset

Le dataset est généré algorithmiquement : chaque opération est une paire
`(expression, résultat)` comme `"199+1="` → `"200"`. Le résultat est inversé
(LSB-first : les unités d'abord) pour faciliter l'apprentissage des retenues.

Les opérations sont classées en **31 types** selon le nombre de chiffres des
opérandes et du résultat :

| Type | Exemple | Description |
|---|---|---|
| 1D+1D=1D | `5+3=` | Addition simple |
| 2D+2D=3D | `99+1=` | Addition avec retenue |
| 3D-2D=1D | `100-99=` | Soustraction avec emprunt maximal |
| ... | ... | ... |

**Pourquoi équilibrer ?** Avec un tirage uniforme dans `[0, 999]`, environ 81 %
des opérations sont du type `3D op 3D`, et les cas courts ou les changements de
longueur sont presque absents. Ici, chaque type reçoit le même budget.

**Pourquoi dédupliquer ?** Certains types sont minuscules (`1D+1D=1D` n'a que 55
paires possibles). Les tirer avec remise remplit le dataset de doublons et met
les mêmes opérations en entraînement et en évaluation. Les paires sont donc
uniques, puis découpées par type en trois ensembles disjoints :

| Ensemble | Taille | Rôle |
|---|---|---|
| Train | 7 621 | apprentissage |
| Validation | 1 361 | early stopping, choix du checkpoint |
| Test | 1 603 | score final, jamais vu pendant l'entraînement |

---

## Entraînement et résultats

| Paramètre | Valeur |
|---|---|
| d_model | 32 |
| têtes | 4 |
| couches | 3 encodeur + 3 décodeur |
| d_ff | 128 |
| paramètres | 89 646 |
| optimiseur | Adam, lr 1e-3 |
| batch size | 64 |
| early stopping | patience 10 (100 époques max) |

<p align="center">
  <img src="docs/training_curves.png" alt="Courbes d'entraînement" width="650">
</p>

L'entraînement prend quelques minutes sur CPU. La précision reste faible pendant
une vingtaine d'époques, puis grimpe brutalement entre les époques 20 et 40, quand
le modèle « comprend » la propagation des retenues. Le meilleur checkpoint est
atteint à l'époque 71.

**Sur le jeu de test : 99,7 % (1598/1603)**, avec 100 % sur 30 des 31 types.
Les 5 erreurs ont toutes la même forme : une soustraction dont le résultat a un
**zéro au rang des dizaines** (`628-524=104` → `4`, `911-309=602` → `2`). Le
modèle émet la fin de séquence juste après les unités au lieu du `0`.

Le notebook [`notebooks/train_arithmetic.ipynb`](notebooks/train_arithmetic.ipynb)
reproduit l'entraînement et détaille la précision par type, les cas tordus et les erreurs.

> Documentation technique détaillée (modèle, backend, frontend) :
> [`docs/PROJECT_GUIDE.md`](docs/PROJECT_GUIDE.md)

---

## Visualisation de l'attention

Les poids d'attention montrent comment l'information circule dans le modèle.
Sur l'exemple `199 + 1 = 200`, la tête 0 de la couche 1 de l'encodeur a appris un
motif très net : **chaque token regarde son voisin de droite** (poids ≈ 1). Pour
un chiffre, le voisin de droite est le chiffre de rang inférieur, c'est-à-dire
celui d'où vient une éventuelle retenue.

<p align="center">
  <img src="docs/attention_heatmap.png" alt="Heatmap d'attention" width="400">
</p>

Les autres têtes se spécialisent différemment : dans la première couche, l'une
concentre toute l'attention sur l'opérateur `+` / `-`, et dans la dernière couche
plusieurs têtes utilisent le token `=` comme point d'agrégation. La webapp permet
d'explorer toutes les têtes, couche par couche.

---

## Contenu du projet

```
src/
  config.py           Hyperparamètres (dataclass)
  tokenizer.py        Encodage/décodage caractère par caractère
  dataset.py          Génération équilibrée, split par type, collate
  positional.py       Positional encoding (appris ou sinusoïdal)
  attention.py        Multi-head attention (Q/K/V, masques)
  encoder.py          Couche d'encodeur + pile
  decoder.py          Couche de décodeur + pile (self + cross)
  model.py            Transformer seq2seq + génération
  train.py            Boucle d'entraînement + early stopping
  model_utils.py      Prédiction, évaluation, save/load par run
  metrics.py          Sequence et token accuracy

webapp/
  app.py              API FastAPI (8 endpoints)
  templates/          Page HTML unique
  static/             CSS + JS (heatmap Canvas et graphe de flux)

notebooks/
  train_arithmetic.ipynb                   Entraînement, évaluation, attention
  notebook_transformers_pedagogique.ipynb  Cours sur les Transformers

models/cfg_aefc2b62/  Modèle de démo (checkpoint + métriques)
tests/                79 tests unitaires (pytest)
```

---

## Reproduire

```bash
pip install -r requirements.txt
python -m pytest                                    # tests
jupyter lab notebooks/train_arithmetic.ipynb        # entraînement
python scripts/generate_readme_images.py            # images du README
```

---

## Tech stack

| Couche | Technologie |
|---|---|
| Modèle | PyTorch (CPU) |
| Backend | FastAPI |
| Frontend | HTML / CSS / Canvas vanilla |
| Visualisation | Matplotlib + Canvas JS |
| Tests | pytest + GitHub Actions |
| Conteneurisation | Docker |
| Entraînement | Jupyter notebook |

---

## Licence

[MIT](LICENSE)

---

*Projet réalisé dans le cadre de l'apprentissage des Transformers :
implémentation pédagogique, pas de production.*
