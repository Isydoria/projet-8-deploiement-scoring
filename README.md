# Déploiement et monitoring d'un modèle de scoring crédit

L'entreprise **Prêt à Dépenser** propose des crédits à la consommation. Son département
**Crédit Express** veut utiliser en quasi temps réel un modèle de scoring qui estime la
probabilité qu'un client ne rembourse pas son crédit.

Ce dépôt met ce modèle en production :

- une **API** qui reçoit les données d'un client et renvoie un score et une décision ;
- une **image Docker** pour la déployer ;
- un **pipeline CI/CD** qui teste, construit et déploie à chaque changement ;
- un **suivi en production** : stockage des appels, analyse de la dérive des données,
  tableau de bord (distribution des scores, temps de réponse…).

> Projet réalisé dans le cadre du parcours AI Engineer d'OpenClassrooms. Le modèle vient du
> projet précédent, où il a été entraîné, évalué et versionné avec MLflow : il n'est pas
> réentraîné ici.

**État d'avancement**

| Étape | Contenu | État |
|---|---|---|
| 1 | Contrôle de version, export du modèle | 🔄 en cours |
| 2 | API, tests automatisés, Docker, pipeline CI/CD, déploiement | ⬜ à venir |
| 3 | Stockage des données de production, analyse de la dérive, tableau de bord | ⬜ à venir |
| 4 | Profilage et optimisation de l'inférence | ⬜ à venir |

---

## Le modèle

| Caractéristique | Valeur |
|---|---|
| Algorithme | XGBoost (classification binaire) |
| Variables d'entrée | 535 : 521 numériques et 14 catégorielles |
| Sortie | probabilité de défaut, puis décision `accorde` / `refuse` |
| Seuil de décision | **0,51** : à partir de cette probabilité de défaut, le crédit est refusé |
| Critère d'optimisation | coût métier `10 × faux négatifs + 1 × faux positif` (accorder un crédit à un client qui ne rembourse pas coûte dix fois plus cher que refuser un bon client) |
| Performances (projet précédent, validation croisée 5 plis) | AUC 0,7891 · coût métier 149 155 |
| Origine | registre MLflow, modèle `scoring-credit`, version 1 |

### Ce que contient `modele/`

| Fichier | Contenu |
|---|---|
| `modele_xgboost.json` | le modèle XGBoost au **format natif** (format documenté par XGBoost, sans pickle) |
| `metadonnees.json` | tout ce qui, en plus du modèle, décide d'un crédit : le seuil, l'ordre des 535 colonnes, les modalités des 14 variables catégorielles, la traçabilité vers le registre MLflow (version, run d'origine) et les valeurs de référence de non-régression |

Le fichier du modèle enregistre lui-même les modalités vues à l'entraînement : XGBoost 3.2
retrouve chaque valeur par son nom, et leur ordre n'a pas d'effet sur le score (vérifié). La
liste de `metadonnees.json` sert à donner aux colonnes le type « catégorie » qu'exige XGBoost,
et au contrat d'entrée pour refuser une modalité inconnue.

### Pourquoi un format natif plutôt que l'enveloppe MLflow

Au projet précédent, le modèle était servi dans une enveloppe MLflow sérialisée avec
cloudpickle. La charger en production imposerait d'embarquer MLflow dans l'image, de figer
Python 3.11 et la version exacte de cloudpickle, et laisserait la logique de décision
illisible. Le modèle a donc été **exporté** depuis le registre MLflow :

- la production n'a besoin que de `xgboost`, `pandas` et `numpy` ;
- MLflow, cloudpickle et scikit-learn ne servent qu'à l'export : ce sont des dépendances de
  développement, absentes de l'image ;
- le seuil et les catégories sont lisibles dans `metadonnees.json`.

### Non-régression : le modèle exporté est bien le même

Le script d'export rejoue la prédiction **à partir des seuls fichiers exportés** sur les 3
clients de l'exemple enregistré avec le modèle, et la compare à l'enveloppe d'origine et aux
valeurs relevées au projet précédent :

| Client | Projet précédent | Enveloppe d'origine | Fichiers exportés | Décision |
|---|---|---|---|---|
| 1 | 0,7754629 | 0,7754629 | 0,7754629 | refuse |
| 2 | 0,1047093 | 0,1047093 | 0,1047093 | accorde |
| 3 | 0,2251337 | 0,2251337 | 0,2251337 | accorde |

Écart maximal : **0** avec l'enveloppe d'origine, **4,3 × 10⁻⁸** avec les valeurs relevées
(arrondies à 7 décimales). Tolérance acceptée : 10⁻⁶, décisions identiques.

### Le modèle est autonome ; seule sa régénération demande le registre d'origine

Les fichiers de `modele/` sont versionnés et suffisent à eux seuls : ils fonctionnent sur
n'importe quelle machine, dans le pipeline CI/CD comme dans l'image Docker.

Seul le **script d'export** (`scripts/exporter_modele.py`) a besoin du registre MLflow du
projet précédent : il ne sert qu'à **régénérer** ces fichiers, par exemple si une nouvelle
version du modèle était enregistrée. Voir [Régénérer le modèle](#régénérer-le-modèle).

---

## Organisation du dépôt

Le code est rangé par rôle : ce qui est déployé (`api/`, `modele/`) est séparé de ce qui ne
l'est pas.

```
api/                ← le service déployé                              (à venir)
modele/             ← le modèle exporté et ses métadonnées
tests/              ← tests automatisés                               (à venir)
scripts/            ← export du modèle ; simulation de trafic, profilage (à venir)
monitoring/         ← tableau de bord                                 (à venir)
notebooks/          ← analyse de la dérive des données                (à venir)
rapports/           ← figures, captures, rapport d'optimisation       (à venir)
.github/workflows/  ← pipeline CI/CD                                  (à venir)
donnees/            ← journaux de production, données de référence (non versionné)
pyproject.toml      ← dépendances déclarées (production / développement)
uv.lock             ← versions exactes, pour un environnement reproductible
```

---

## Installation

Prérequis : [uv](https://docs.astral.sh/uv/), le gestionnaire d'environnements Python utilisé
par le projet. Il installe lui-même Python 3.11 s'il est absent.

```bash
git clone https://github.com/Isydoria/projet-8-deploiement-scoring.git
cd projet-8-deploiement-scoring

uv sync            # environnement complet : production + développement
uv sync --no-dev   # production seule : ce qu'installera l'image Docker
```

`uv.lock` fige la version exacte de chaque paquet : tout le monde obtient le même
environnement, sur un poste, dans le pipeline CI/CD ou dans l'image Docker.

---

## Régénérer le modèle

Inutile pour utiliser le projet : les fichiers de `modele/` sont déjà versionnés. Cette
procédure ne sert que si le modèle change dans le registre MLflow.

```bash
# avec la variable d'environnement standard de MLflow
export MLFLOW_TRACKING_URI="sqlite:///../Projet_6/mlflow.db"
uv run python scripts/exporter_modele.py

# ou en passant l'adresse en argument (prioritaire sur la variable)
uv run python scripts/exporter_modele.py --tracking-uri "sqlite:///../Projet_6/mlflow.db" --version 1
```

Le script lit la version demandée dans le registre, exporte le modèle dans un dossier
temporaire, vérifie la non-régression, et n'écrit dans `modele/` **que si elle réussit**.
Sans adresse de registre valide, il s'arrête avec un message explicite.

**Limite** : le registre du projet précédent est une base SQLite locale, qui désigne les
fichiers du modèle par des chemins absolus. L'export ne fonctionne donc que sur le poste où se
trouve ce registre. En entreprise, le registre serait hébergé sur un serveur partagé, avec un
stockage distant des artefacts : l'export pourrait alors devenir une étape du pipeline CI/CD.

---

## Stratégie de branches

Le dépôt suit **GitHub Flow** :

- `main` correspond à ce qui est déployé : elle doit toujours fonctionner ;
- chaque changement est développé sur une branche courte, nommée selon son intention
  (`feat/…`, `fix/…`, `test/…`, `ci/…`, `docs/…`, `chore/…`, `perf/…`, `refactor/…`) ;
- il rejoint `main` par une **pull request**, puis la branche est supprimée.

Les tests automatiques sur chaque pull request et la protection de `main` (fusion impossible
si les tests échouent) arriveront avec le pipeline CI/CD.
