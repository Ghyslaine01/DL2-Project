# DL2 — Deep Q-Learning sur MinAtar Breakout

Partant du DQN fourni, nous étudions trois leviers motivés par l'analyse de la baseline : **Double DQN** (B1), **retours à n pas** (B4) et **réglage d'ε** (A, par Optuna), puis une **augmentation par symétrie gauche-droite** des mini-batchs. Chaque levier est d'abord comparé seul à la baseline, puis combiné (plan factoriel), sur 7 seeds par configuration.

Rapport : [report.pdf](report.pdf) · Présentation : [slides.pdf](slides.pdf)

## Vérification

```bash
# 1. Créer et activer l'environnement
conda env create -f config/environment.yml
conda activate dl2-project
# (Mac Intel : pip install "numpy<2")

# 2. Évaluer les poids de la meilleure configuration
python evaluate.py --weights weights/best.pt
# -> weights/best.pt : score = 13.08 ± 10.44 sur 100 épisodes

# 3. Ré-entraîner la meilleure configuration (seed 1) puis l'évaluer
python dqn_breakout.py --seed 1 --n_step 2 --eps_end 0.013618654415946837 --eps_decay 20000 --mirror --save_path weights/retrain.pt
python evaluate.py --weights weights/retrain.pt
```

`weights/best.pt` est la seed médiane (seed 1) de la meilleure configuration, **n=2 + ε\* + miroir**, dont le score moyen sur les 7 seeds est **13,41** (moyennes par seed comprises entre 12,03 et 15,21). Un ré-entraînement doit donner un score dans cette dispersion. La configuration complète est dans `weights/best_config.json`.

Sans conda : `python -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt`.

## Résultats

Score de `evaluate.py` (100 épisodes, ε = 0,05), moyenne sur 7 seeds ± écart-type entre seeds :

| Configuration | Score |
|---|---|
| Baseline | 8,31 ± 1,02 |
| Double DQN (B1) | 8,36 ± 1,04 |
| n-step, n = 5 | 9,27 ± 0,86 |
| n-step, n = 2 (Optuna) | 11,82 ± 1,66 |
| ε\* : 1 → 0,0136 sur 20 000 pas (Optuna) | 8,28 ± 0,92 |
| **n = 2 + ε\* + miroir** | **13,41 ± 1,22** |
| B1 + n = 2 + ε\* + miroir | 12,46 ± 1,27 |

Les 14 configurations sont dans `results/07_final/results_summary.csv`.

## Organisation du dépôt

| Fichier / dossier | Rôle |
|---|---|
| `dqn_breakout.py` | Point d'entrée : entraîne un agent (`--double`, `--n_step`, `--mirror`, `--eps_end`, …) |
| `network.py` | `QNetwork` fourni, non modifié |
| `agent.py` | Agent DQN : cible standard, Double DQN ou n-step ; augmentation miroir (chaque transition du mini-batch est retournée avec probabilité 1/2, gauche et droite échangées) |
| `replay_buffer.py` | Replay buffer et accumulateur des retours à n pas (gestion des fins d'épisode) |
| `training.py` | Arguments en ligne de commande et boucle d'entraînement |
| `run_logger.py` | Journalisation de chaque run (CSV, checkpoints) |
| `runner.py` | Nommage des runs par configuration, lancement en parallèle, reprise des runs incomplets |
| `analysis.py`, `diagnostics.py` | Chargement des runs, diagnostics Q vs retour observé G, test de symétrie |
| `experiment_utils.py`, `visualization/` | Fonctions partagées et figures du notebook |
| `DL2_experiences.ipynb` | Toutes les expériences, étape par étape (00 à 08) |
| `select_best.py` | Choix de la meilleure configuration et export dans `weights/` |
| `export_official_scores.py`, `export_diagnostics.py`, `validate_report.py` | Régénèrent les tableaux et vérifient leur cohérence, sans entraînement |
| `evaluate.py` | Évaluateur officiel, non modifié |
| `runs/` | Les 98 runs (14 configurations × 7 seeds), `runs/tuning/` (essais Optuna) et `runs/optuna.db` |
| `results/` | Figures (PNG) et tableaux (CSV) par étape : `00_baseline` … `08_double_mirror` |
| `_diagnostics_cache/` | Diagnostics finaux mis en cache, liés aux poids par empreinte SHA-256 |
| `weights/` | `best.pt` et `best_config.json` |

## Gestion des expériences

Chaque run est rangé dans `runs/<leviers>__<id>/seed_<k>/`, où `<id>` est un hachage de la configuration complète (hors seed et chemins) : deux runs de même configuration ont toujours le même chemin, et un run déjà terminé n'est jamais relancé. Chaque dossier contient :

- `config.json` : arguments complets, versions de PyTorch et commit Git ;
- `train.csv`, `episodes.csv`, `target.csv` : perte, ε, Q-values, cibles, retours par épisode, morts précédées d'une action aléatoire, dérive du réseau cible ;
- `evals.csv` : évaluation rapide tous les 10 000 pas (10 épisodes) : score, biais Q − G, corrélation, symétrie ;
- `ckpt_100000.pt`, `ckpt_200000.pt`, `weights.pt` : checkpoints et poids finaux ;
- `official_eval.json` : les 100 scores de `evaluate.py` ; `done.json` : score officiel et score de validation.

**Protocole.** 300 000 pas par run, seeds 0 à 6. Optuna utilise des seeds séparées (100 à 102). La sélection finale se fait sur un score de validation (50 épisodes sur des seeds d'environnement distinctes de celles de `evaluate.py`), jamais sur le score officiel. On retient la meilleure configuration en moyenne, puis sa seed médiane.

## Régénérer les figures

```bash
jupyter notebook DL2_experiences.ipynb
```

Par défaut, le notebook relit les runs enregistrés et régénère tout `results/` et `weights/` en environ une minute, sans entraîner. Pour entraîner les runs manquants, définir `DL2_TRAIN_MISSING=1` avant de le lancer. Sans notebook :

```bash
python export_official_scores.py --runs runs --output results
python export_diagnostics.py --runs runs --cache _diagnostics_cache --output results
python select_best.py --runs runs --output weights
python validate_report.py --runs runs --output results   # vérifie la cohérence de l'ensemble
```

## Git

Une branche par levier (`feature/double-dqn`, `feature/n-step`, `feature/mirror`), une par expérience (`experiment/n-step-5`, `experiment/optuna-epsilon`, `experiment/optuna-n`, `experiment/factorial`, `experiment/mirror-factorial`, `experiment/double-mirror`) et `release/final`. Chaque branche est fusionnée dans `main` par pull request, après relecture.
