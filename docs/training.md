# Entraîner et tester le Transformer français

Ouvrir [le notebook](../notebooks/train_arithmetic.ipynb) dans le
devcontainer et exécuter les cellules dans l’ordre. Avec `ENTRAINER = False`,
le notebook charge le modèle officiel. Pour entraîner un modèle depuis zéro,
mettre `ENTRAINER = True` dans la cellule **Configuration** et relancer les
cellules. Le nombre d’époques se règle dans cette même cellule.

## La recette du notebook

La configuration proposée utilise la graine 42, une largeur de 64, trois couches
dans chaque pile, quatre têtes et une couche feed-forward de dimension 128.
L’entraînement effectue 200 époques par défaut, avec des lots de 128 et Adam à
un taux fixe de 0,003. Le décodeur reçoit le préfixe de la réponse attendue.
La perte ignore `[PAD]`. En validation, le modèle génère librement depuis
`[BOS]`, et le score tient compte de toute la réponse, `[EOS]` compris.

Le corpus synthétique contient **13 009** expressions d’entraînement,
**871** de validation et **881** de test. Les opérandes et résultats vont de
0 à 999. Les deux ordres d’une addition restent dans le même jeu. Le meilleur
checkpoint est choisi sur la validation, puis évalué une seule fois sur le test.

## Utiliser le modèle dans la démo

La démo démarre sur le modèle officiel. Le notebook enregistre chaque entraînement
terminé dans `models/runs/`, avec ses poids, sa configuration,
son historique et son score de test. Revenir sur la page de la démo ou
l’actualiser pour choisir le run. L’architecture et l’attention suivent le
modèle sélectionné.

Le partage du dossier est direct dans le devcontainer. Avec l’image Docker,
monter le dossier des runs en lecture seule comme indiqué dans le
[README principal](../README.md#lancer-la-démo).

## Résultats du modèle officiel

Le run livré est `cfg_f6a2b296/run_001`. Avec cette configuration,
la meilleure validation a été obtenue à l’époque **187 sur 200** avec
**863/871** réponses exactes (**99,08 %**). Ces poids obtiennent **870/881**
sur le test (**98,75 %**). La démo affiche ce score de test.

Les nouveaux entraînements utilisent le même catalogue. Un autre run avec
la configuration livrée reçoit le prochain numéro, à partir de `run_002`.
