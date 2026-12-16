# Deep Q-Learning sur MinAtar Breakout

Projet final de Deep Learning II, Université Paris-Dauphine PSL.

Auteurs : Ghyslaine El Mountasser et Alexandre Kau

## 1. Objectif du projet

L'objectif de ce projet est d'améliorer les performances d'un agent DQN sur MinAtar Breakout et de comprendre les effets des modifications apportées à l'algorithme.

Nous avons étudié quatre leviers :

- Double DQN
- Retours à n pas (n-step)
- Optimisation de la décroissance d'epsilon
- Augmentation des données par symétrie horizontale (Mirror)

Ces modifications ont d'abord été étudiées séparément, puis combinées dans le cadre de plans factoriels.

## 2. Installation

Cloner le dépôt :

```bash
git clone https://github.com/Ghyslaine01/DL2-Project.git
cd DL2-Project
```

Créer un environnement Python :

```bash
python -m venv .venv
```

Activer l'environnement sous Linux ou macOS :

```bash
source .venv/bin/activate
```

Sous Windows (PowerShell) :

```powershell
.\.venv\Scripts\Activate.ps1
```

Installer les dépendances :

```bash
python -m pip install -r requirements.txt
```

## 3. Principaux résultats

Chaque configuration retenue pour les comparaisons est entraînée sur sept seeds, avec un budget de 300 000 pas d'environnement par seed. L'évaluation officielle porte sur 100 épisodes par agent.

| Configuration | Score moyen |
|---|---:|
| Baseline | 8,31 |
| Double DQN | 8,36 |
| N-step (n = 5) | 9,27 |
| N-step (n = 2) | 11,82 |
| Epsilon optimisé | 8,28 |
| N-step + Epsilon + Mirror | **13,41** |
| Combinaison des quatre leviers | 12,46 |

La meilleure configuration améliore le score moyen de la baseline de 61,4 %.

## 4. Évaluation du modèle final

Les poids du modèle sélectionné sont disponibles dans `weights/best.pt`.

```bash
python evaluate.py --weights weights/best.pt
```

Résultat attendu :

```text
weights/best.pt : score = 13.08 ± 10.44 sur 100 épisodes
```

Le modèle correspond à la seed 1 de notre meilleure configuration. Le score de 13,41 correspond à la moyenne des sept seeds.

## 5. Reproduction des entraînements

Pour reproduire la baseline :

```bash
python dqn_breakout.py --seed 1 --total_steps 300000 --save_path weights/baseline_retrain.pt
```

Pour réentraîner la meilleure configuration :

```bash
python dqn_breakout.py --seed 1 --total_steps 300000 --n_step 2 --eps_decay 20000 --eps_end 0.013618654415946837 --mirror --save_path weights/retrain.pt
```

Pour évaluer les nouveaux poids :

```bash
python evaluate.py --weights weights/retrain.pt
```

Les nouveaux poids sont enregistrés séparément afin de ne pas écraser le modèle final fourni dans le dépôt. Les résultats peuvent varier selon la seed et le matériel utilisé.

Pour consulter les arguments disponibles :

```bash
python dqn_breakout.py --help
```

## 6. Organisation du dépôt

| Fichier ou dossier | Contenu |
|---|---|
| `network.py` | Architecture du réseau |
| `agent.py` | Agent DQN et calcul des cibles |
| `replay_buffer.py` | Gestion des transitions |
| `training.py` | Boucle d'entraînement |
| `dqn_breakout.py` | Point d'entrée de l'entraînement |
| `runner.py` | Gestion des configurations et des expériences |
| `experiment_utils.py` | Fonctions utilitaires pour les expériences |
| `run_logger.py` | Journalisation des entraînements |
| `diagnostics.py` | Diagnostics du comportement de l'agent |
| `analysis.py` | Agrégation et analyse des résultats |
| `select_best.py` | Sélection du modèle final |
| `export_official_scores.py` | Export des scores des évaluations officielles |
| `export_diagnostics.py` | Export des données issues des diagnostics |
| `validate_report.py` | Vérification de la cohérence des résultats du rapport |
| `evaluate.py` | Script d'évaluation officiel |
| `DL2_experiences.ipynb` | Notebook des expériences |
| `config/` | Fichiers de configuration |
| `visualization/` | Génération des graphiques |
| `runs/` | Configurations, journaux, checkpoints et poids |
| `results/` | Résultats agrégés et graphiques |
| `_diagnostics_cache/` | Données des diagnostics |
| `weights/` | Poids du modèle final |

## 7. Gestion des expériences

Au total, 14 configurations ont été évaluées sur sept seeds, soit 98 entraînements comparatifs, auxquels s'ajoutent les essais réalisés avec Optuna.

Pour chaque entraînement, nous conservons la configuration utilisée, les poids du réseau, les checkpoints, les journaux d'apprentissage et les résultats d'évaluation.

Les données issues des diagnostics sont également sauvegardées afin de pouvoir reproduire les analyses et les graphiques sans relancer les entraînements.

## 8. Organisation du travail

Le travail a été réparti entre les deux membres du groupe. Les différentes modifications et leurs résultats ont été intégrés progressivement au dépôt à l'aide de branches et de pull requests, avec une relecture mutuelle avant leur fusion sur la branche principale.

## 9. Rapport

Le détail de notre démarche expérimentale, de nos résultats et de leur interprétation est disponible dans le [rapport du projet](report.pdf).
