<div align="center">

# Arithmetic Transformer - From Scratch

[![Python](https://img.shields.io/badge/python-3.11-blue?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.6-ee4c2c?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.165-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![tests](https://img.shields.io/badge/tests-80%20passed-brightgreen)](https://github.com/BastienBeg/transformers_from_scratch)
[![License](https://img.shields.io/badge/licence-MIT-blue)](LICENSE)

Transformer seq2seq ecrit de zero en PyTorch, entraine a faire des additions
et soustractions sur donnees synthetiques equilibrees par type d'operation.

</div>

---

## Demo

```bash
pip install -r requirements-web.txt
uvicorn webapp.app:app --port 8000
```

Ouvre [http://localhost:8000](http://localhost:8000).

<p align="center">
  <img src="docs/webapp_screenshot.png" alt="Interface web" width="700">
</p>

---

## Fonctionnalites

- **Transformer from scratch** : encoder, decoder, multi-head attention, positional encoding, tout est implemente sans `nn.Transformer`
- **Dataset equilibre** : 31 types d'operations (additions et soustractions), chaque type recoit le meme nombre d'exemples pour eviter les biais de distribution
- **99.5% de precision** sur la validation apres entrainement
- **Interface web interactive** : test des predictions, visualisation de l'attention, selection des modeles entrainees
- **Sauvegarde par run** : chaque entrainement est versionne avec sa configuration et ses metriques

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

Le modele suit l'architecture Transformer originale (Vaswani et al. 2017) :

- **Embedding** : chaque caractere est projete dans un espace de dimension `d_model`
- **Positional Encoding** (appris) : injection de l'information de position
- **Encoder** : 3 couches de self-attention + feed-forward avec add & norm
- **Decoder** : 3 couches de self-attention causale + cross-attention sur l'encodeur + feed-forward
- **Sortie** : projection lineaire sur le vocabulaire (14 tokens : 0-9, +, -, =, PAD)

---

## Dataset

Le dataset est genere algorithmiquement : chaque operation est une paire
`(expression, resultat)` comme `"199+1="` `"200"`. Le resultat est inverse
(LSB-first) pour faciliter l'apprentissage des retenues.

Le jeu de donnees contient **31 types d'operations** differents :

| Type | Exemple | Description |
|---|---|---|
| 1D+1D=1D | `5+3=` | Addition simple |
| 2D+2D=3D | `99+1=` | Addition avec retenue |
| 3D-2D=1D | `100-99=` | Soustraction avec emprunt maximal |
| ... | ... | ... |

Chaque type recoit le meme budget d'exemples. Cette contrainte est cruciale :
sans elle, le modele apprend juste a repondre "sans retenue" et n'atteint
**que 1.3%** de precision (contre 99.5% avec l'equilibrage).

---

## Entrainement

| Parametre | Valeur |
|---|---|
| d_model | 32 |
| tete | 4 |
| couches | 3 encodeur + 3 decodeur |
| d_ff | 128 |
| parametres | ~90 000 |
| learning rate | 1e-3 |
| batch size | 64 |
| early stopping | patience 5 |

<p align="center">
  <img src="docs/training_curves.png" alt="Courbes d'entrainement" width="650">
</p>

Le modele converge en environ 25 epoques sur 10 000 exemples d'entrainement.
La perte sur la validation suit decay sans overfitting significatif.

---

## Visualisation de l'attention

Les poids d'attention permettent de comprendre comment le modele raisonne.
Sur l'exemple `199 + 1 = 200`, la tete 2 de la derniere couche de l'encodeur
montre le **pattern de retenue** : le token `1` (centaine de `199`) regarde
les tokens `9` (dizaine et unite) avec un poids de 0.38.

<p align="center">
  <img src="docs/attention_heatmap.png" alt="Heatmap d'attention" width="400">
</p>

Les differentes tetes d'attention apprennent des strategies complementaires :
certaines utilisent le token `=` comme point d'agregation, d'autres regardent
l'operateur `+` ou `-`, et certaines decodent les relations entre chiffres
pour gerer les retenues et emprunts.

---

## Contenu du projet

```
src/
  config.py           Hyperparametres (dataclass)
  tokenizer.py        Encodage/decodage caractere par caractere
  dataset.py          Generation d'operations + collate
  positional.py       Positional encoding (appris ou sinusoidal)
  attention.py        Multi-head attention (Q/K/V, masks)
  encoder.py          Encoder layer + pile
  decoder.py          Decoder layer + pile (self + cross)
  model.py            Transformer seq2seq + generation
  train.py            Boucle d'entrainement + early stopping
  model_utils.py      Prediction, evaluation, save/load par run
  metrics.py          Sequence et token accuracy

webapp/
  app.py              API FastAPI (5 endpoints)
  templates/          Page HTML unique
  static/             CSS + JS (Canvas heatmap et flow graph)

notebooks/
  train_arithmetic.ipynb  Notebook d'entrainement et visualisation

tests/
  80 tests unitaires (pytest)
```

---

## Tech stack

| Couche | Technologie |
|---|---|
| Modeles | PyTorch (CPU) |
| Backend | FastAPI |
| Frontend | HTML / CSS / Canvas vanilla |
| Visualisation | Matplotlib + Canvas JS |
| Tests | Pytest (80 tests) |
| Conteneurisation | Docker |
| Entrainement | Jupyter notebook |

---

## Licence

MIT

---

*Projet realise dans le cadre de l'apprentissage des Transformers -
implentation pedagogique, pas de production.*