# DL2 — Breakout

## Installation

Copier `evaluate.py` du dépôt officiel https://github.com/matteo-st/DL2-Project dans ce dossier. Le notebook fourni ne contient pas ce fichier ; il est volontairement conservé sans réécriture. Installer `pip install -r requirements.txt`, puis ouvrir `DL2_experiences.ipynb` depuis ce dossier. Sur Colab, se placer dans le dossier avant d’exécuter les cellules. Le projet final lit `runs/`, écrit les résultats dans `results/`, les diagnostics dans `_diagnostics_cache/` et les poids sélectionnés dans `weights/`. Ces dossiers sont relatifs à la racine du dépôt. Le script d’assemblage copie les résultats existants dans ces dossiers sans entraîner de nouveaux agents.

## Intégration progressive

La racine contient la version finale. Extraire le kit d’intégration séparé en dehors du dépôt final. Pour une intégration réelle sur GitHub, commencer avec les modules communs et remplacer les quatre fichiers du cœur par ceux de `integration/00_baseline`. Ne pas ajouter le notebook final ni les étapes futures à cette première branche. Appliquer ensuite les fichiers ou patches de `01_double_dqn`, puis `02_nstep`, intégrer les cellules correspondantes du notebook principal pour `03_optuna_epsilon`, `04_optuna_n`, `05_factorial`, puis appliquer `06_mirror` et intégrer les cellules miroir, enfin `07_final`, puis `08_double_mirror` pour l’analyse du test complémentaire. Les notebooks d’étape sont des extraits à intégrer, pas des notebooks autonomes. Chaque branche peut être relue et testée par le binôme avant fusion. Les patches ne créent aucun commit ni historique fictif. Les options de CLI futures restent déclarées pour préserver les identifiants de cache, mais les agents intermédiaires refusent les leviers non intégrés.

## Protocoles

Entraînement : 300 000 pas, seeds 0–6 ; tuning : seeds 100–102, 50 épisodes indépendants. Diagnostic rapide : 10 épisodes, tous les 10 000 pas. Diagnostic final : 100 épisodes par seed, epsilon 0,05, horizon 1 000, exclusion des 300 derniers pas des trajectoires tronquées. Les métriques finales regroupent les couples Q,G ; les courbes agrègent les seeds. Le diagnostic n’est pas une mesure directe du biais de Q*. La référence exploration utilise les fins d’épisode MinAtar et les trois derniers indicateurs d’exploration, action terminale comprise ; elle ne prouve pas une causalité. Les scores officiels restent distincts des scores de tuning et de validation. Les poids finaux sont choisis selon la validation, seed médiane.

## Limites

Le code d’apprentissage est extrait du notebook, sans modification volontaire de ses calculs. Les diagnostics oracle et les graphiques B2/B3 sont retirés de la version de rapport. Les caches historiques sont associés aux poids via le manifeste de copie ; cette vérification ne prouve pas à elle seule leur provenance expérimentale. Les diagnostics manquants nécessitent les poids. Le notebook peut lancer des entraînements coûteux seulement si DL2_TRAIN_MISSING=1. L’évaluation officielle et l’environnement MinAtar doivent être disponibles pour un test complet. Les figures et CSV sont générés à partir des résultats enregistrés ; les données et poids ne sont pas inclus dans le ZIP de code.

Par défaut, `DL2_TRAIN_MISSING=0` empêche les nouveaux entraînements. Passer à `1` dans la cellule de configuration pour les autoriser. Les diagnostics finaux manquants sont calculés à partir des poids, même en mode cache. Les notebooks d’étape utilisent les variables des étapes précédentes.

## Figures

`DL2_FIGURES` permet de choisir le dossier de sortie avant les imports (par défaut `results/`). Les neuf sous-dossiers `00_baseline` à `08_double_mirror` suivent les étapes du notebook. Chaque figure ou panneau est exporté exclusivement en PNG 300 dpi, sans titre interne ; axes, légendes, barres de couleur et annotations utiles sont conservés. Les chemins par défaut sont `results/` et `_diagnostics_cache/` à la racine du projet, en local comme sur Colab. Les chemins historiques servent seulement à la migration. Les diagnostics nouvellement calculés sont mis en cache dans `_diagnostics_cache/` à la racine, ou dans `DL2_DIAGNOSTICS`. Les études Optuna existantes sont chargées sans optimisation en mode cache ; la base unique `runs/optuna.db` est utilisée. Les résultats d’origine ne sont pas renommés. Le notebook final peut écrire `weights/best.pt` dans le dossier du projet ; il ne copie plus ce fichier dans les résultats bruts. Les métriques des évaluations rapides sont explicitement distinguées des diagnostics finaux.

## Sélection finale
Les 13 configurations initiales (8 du factoriel, n=5 et 4 avec miroir), ainsi que le test complémentaire des quatre leviers, sont incluses dans la sélection finale. Ce test est reproduit lorsque DL2_TRAIN_MISSING=1 ; sinon les sept runs complets sont exigés. Le choix reste fondé sur la moyenne des scores de validation, et non le score officiel. Les quatre comparaisons miroir sont également exportées séparément. La variable DL2_RUNS définie avant l'ouverture du notebook est respectée sur Colab.


## Scores officiels détaillés
Dans chaque étape, `official_scores_by_episode.csv` contient les 100 scores officiels (une ligne par configuration et épisode, colonnes `seed_0` à `seed_6`). `official_scores_by_seed.csv` contient les statistiques descriptives par seed : moyenne, écart-type d’échantillon, quartiles, médiane, minimum et maximum. La fonction refuse les seeds manquantes, scores non finis, scores non conformes à 100 épisodes, et moyennes incohérentes.

Un boxplot par nouvelle configuration est exporté dans son étape ; les étapes 07 et 08 exportent aussi les comparaisons finales. Chaque figure de distribution par seed comporte sept boîtes (100 scores chacune), moustaches min–max, médiane, moyenne par seed, maximum annoté et moyenne globale. Les boxplots agrégés entre configurations sont explicitement nommés `official_scores_boxplot_pooled.png`. Les fichiers CSV du dossier final regroupent toutes les configurations complètes (14 actuellement). Les CSV ne remplacent jamais les évaluations brutes.

Pour exporter uniquement les CSV et boxplots sans MinAtar, exécuter `python export_official_scores.py --runs /chemin/vers/dl2_runs_7seeds_v3 --output /chemin/vers/DL2_report_clean`. Le script ne lance aucune évaluation ni aucun entraînement. Utiliser `--output results` depuis la racine pour le dépôt final.

Le module `run_logger.py` inclut l’import `torch` qui manquait dans l’ancienne archive. L’import de MinAtar est différé jusqu’à l’appel de la fonction d’entraînement ; aucun calcul d’apprentissage n’a été modifié. Le kit d’intégration séparé contient les extraits des étapes, dont le test complémentaire.

## Dossier final autonome

- `runs/` : les 98 entraînements principaux, leurs 100 scores officiels, les logs, configurations, poids finaux et checkpoints intermédiaires ; `tuning/` et `optuna.db` conservent les essais d'optimisation.
- `_diagnostics_cache/` : les 98 fichiers `diag_final_100.pkl` ; `analysis.final_diag` les crée lorsqu'ils manquent et que l'évaluateur est disponible. Ne charger que des Pickle de confiance.
- `results/00_baseline` à `results/08_double_mirror` : figures PNG sans titre et tableaux CSV. `results/diagnostics/` : Q, G, distances D, action gaps, erreurs, délais, scores de diagnostic et résumés par seed, exportés par `export_diagnostics.py`. L'indice `observation` correspond à la position dans chaque tableau du cache, pas à un numéro de pas de jeu ou d'épisode ; `action_gaps.csv` est séparé car les écarts d'action peuvent inclure des pas tronqués absents de Q et G. Les scores de diagnostic sont distincts des scores officiels.
- `weights/best.pt` et `weights/best_config.json` : réseau sélectionné selon la moyenne de validation, puis seed médiane de cette configuration.
- `release_validation.json` et `copy_manifest.csv` : vérification de la migration, pas un nouveau test du simulateur.

Le notebook `DL2_experiences.ipynb` peut régénérer les figures et caches à partir des runs ; il utilise `DL2_TRAIN_MISSING=0` par défaut. Les scripts `export_official_scores.py`, `export_diagnostics.py`, `validate_report.py` et `assemble_release.py` sont des commandes indépendantes du simulateur pour les résultats existants. `assemble_release.py` prend le dossier brut, le cache historique, un instantané des figures et un dossier de destination. Il conserve les fichiers sources, vérifie les copies par SHA-256 et valide les tableaux officiels avant de déplacer les anciens sous-dossiers de figures incomplets vers une sauvegarde voisine. Aucun entraînement ni réévaluation officielle n'est lancé par l'assemblage.

L'évaluateur officiel `evaluate.py` n'est pas redistribué dans ce kit ; le copier sans modification depuis le dépôt fourni par le professeur. Ne pas annoncer une validation de l'évaluateur avant l'avoir exécuté.

Les résultats, poids, logs et caches ne sont pas exclus par `.gitignore`. Pour une publication intégrale, vérifier la taille totale du dépôt et les éventuelles règles de l’établissement avant le push ; ne jamais publier de données privées ou de secrets.

Les caches sont associés à une empreinte des poids, au gamma et au nombre d’épisodes. Les caches historiques vérifiés par le manifeste peuvent être réutilisés ; sinon ils sont recalculés. `assemble_release.py` assemble un instantané de figures existant ; pour régénérer les figures, exécuter le notebook principal avant l’assemblage. Le dossier `integration/` du kit séparé est un support de préparation des branches, à conserver hors de la branche finale.

`main.py` est un point d’entrée de compatibilité vers `training.py` ; `dqn_breakout.py` reste le point d’entrée du projet. Les figures répétées dans des étapes de comparaison et la copie `weights/best.pt` sont intentionnelles. Les résultats d’entraînement peuvent varier entre environnements matériels et versions de bibliothèques. La validation de 72 figures porte sur le jeu historique de 14 configurations.
