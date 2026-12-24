# Déploiement et monitoring d'un modèle de scoring crédit

L'entreprise **Prêt à Dépenser** propose des crédits à la consommation. Son département
**Crédit Express** veut utiliser en quasi temps réel un modèle de scoring qui estime le
risque qu'un client ne rembourse pas son crédit.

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
| 1 | Contrôle de version, export du modèle | ✅ terminée |
| 2 | API, tests automatisés, Docker, pipeline CI/CD, déploiement | ✅ terminée : API, tests (couverture 100 %), image Docker, pipeline sur Linux, Windows et macOS, déploiement automatique sur Render vérifié en ligne |
| 3 | Stockage des données de production, analyse de la dérive, tableau de bord | 🔄 en cours : stockage des données de production et analyse de la dérive faits ; tableau de bord à venir |
| 4 | Profilage et optimisation de l'inférence | ⬜ à venir |

---

## Le modèle

| Caractéristique | Valeur |
|---|---|
| Algorithme | XGBoost (classification binaire) |
| Variables d'entrée | 535 : 521 numériques et 14 catégorielles |
| Sortie | score de risque de défaut, entre 0 et 1, puis décision `accorde` / `refuse` |
| Seuil de décision | **0,51** : à partir de ce score, le crédit est refusé |
| Critère d'optimisation | coût métier `10 × faux négatifs + 1 × faux positif` (accorder un crédit à un client qui ne rembourse pas coûte dix fois plus cher que refuser un bon client) |
| Performances (projet précédent, validation croisée 5 plis) | AUC 0,7891 · coût métier 149 155 |
| Origine | registre MLflow, modèle `scoring-credit`, version 1 |

**Le score n'est pas une probabilité.** Au projet précédent, les clients en défaut ont reçu plus
de poids pendant l'entraînement, pour compenser leur rareté. Le client typique obtient un score
d'environ 0,33 alors que 8 % seulement des clients font défaut : un score de 0,33 ne veut donc
pas dire « 33 % de risque ». Il sert à classer les clients et à les comparer au seuil. C'est pour
cette raison que l'API le nomme `score_risque`.

### Ce que contient `modele/`

| Fichier | Contenu |
|---|---|
| `modele_xgboost.json` | le modèle XGBoost au **format natif** (format documenté par XGBoost, sans pickle) |
| `metadonnees.json` | tout ce qui, en plus du modèle, décide d'un crédit : le seuil, l'ordre des 535 colonnes, les modalités des 14 variables catégorielles, la traçabilité vers le registre MLflow (version, run d'origine) et les valeurs de référence de non-régression |
| `contrat_entree.json` | le **contrat d'entrée** de l'API : la règle de chacune des 535 variables, et trois exemples de demande (voir [Le contrat d'entrée](#le-contrat-dentrée)) |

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

## Le contrat d'entrée

Le modèle ne vérifie rien : il rendrait un score même sur une donnée absurde. Avant de lui
confier une demande, l'API la contrôle donc avec un **contrat d'entrée**, déduit des données
d'entraînement du projet précédent (307 511 clients) :

| Règle | Ce que ça donne |
|---|---|
| Les 535 clés sont **obligatoires** | une clé absente est refusée : un oubli ne peut pas devenir une « valeur inconnue » en silence |
| `null` (valeur inconnue) n'est accepté **que là où le modèle en a vu** à l'entraînement | 461 variables l'acceptent, 74 le refusent |
| Toute clé **inconnue** est refusée | une faute de frappe dans un nom de variable ne passe pas inaperçue |
| Seules les valeurs **logiquement impossibles** sont refusées | 18 règles sur 214 variables : revenu ou montant ≤ 0, âge hors de 18 à 100 ans, durée positive, score externe hors de [0, 1]… |
| `NaN` et `Infinity` sont refusés | `null` est la seule façon d'écrire une valeur manquante |
| Une **modalité inconnue** est refusée | `"Cash Loans"` n'est pas `"Cash loans"` |

Une valeur **inhabituelle** mais possible (un revenu très élevé, par exemple) est acceptée : la
surveiller est le rôle du monitoring, pas celui du contrat. Le contrat a été vérifié sur les
307 511 clients d'entraînement : **aucun n'est refusé**.

- Les règles sont justifiées, chiffres à l'appui, dans `notebooks/01_contrat_entree.ipynb`.
- Elles sont écrites à un seul endroit, `scripts/generer_contrat.py`, qui les vérifie et produit
  `modele/contrat_entree.json`. L'API lit ce fichier au démarrage : aucune règle n'est recopiée
  à la main.
- Le fichier contient aussi trois **exemples fictifs** (crédit accordé, crédit refusé, demande
  invalide), assemblés à partir de statistiques : aucune vraie personne n'est publiée.

---

## Organisation du dépôt

Le code est rangé par rôle : ce qui est déployé (`api/`, `modele/`) est séparé de ce qui ne
l'est pas.

```
api/                ← le service déployé
  main.py             les routes, les réponses, les erreurs, la documentation
  contrat.py          le contrôle des 535 variables, construit depuis le contrat d'entrée
  modele.py           le chargement du modèle, la mise en forme des données, le score, la décision
  stockage.py         l'enregistrement de chaque requête dans la base de production (PostgreSQL)
modele/             ← le modèle exporté, ses métadonnées et le contrat d'entrée
tests/              ← tests automatisés (unitaires et d'intégration)
scripts/            ← export du modèle, génération du contrat, simulation de trafic, export des données de production ; profilage (à venir)
notebooks/          ← analyse du contrat d'entrée ; analyse de la dérive des données de production
monitoring/         ← tableau de bord                                 (à venir)
rapports/           ← captures d'écran (preuves), rapports visuels de dérive ; rapport d'optimisation (à venir)
.github/workflows/  ← pipeline CI/CD : tests et essai réel sur Linux, Windows et macOS, image Docker, publication, déploiement
donnees/            ← journaux de production, données de référence (non versionné)
Dockerfile          ← image Docker de l'API (construction en deux étapes)
.dockerignore       ← liste blanche des fichiers envoyés à Docker
pyproject.toml      ← dépendances déclarées (production / développement), réglages des tests
uv.lock             ← versions exactes, pour un environnement reproductible
.gitattributes      ← fins de ligne identiques sur tous les systèmes
.env.example        ← modèle du fichier .env (variables à définir, sans aucun secret)
```

Les modules `api/modele.py` et `api/stockage.py` ne dépendent pas de FastAPI : on peut les
tester (et profiler le modèle) seuls. Il
contient la **seule** mise en forme des données du projet ; le script du contrat la réutilise.

---

## Installation

Prérequis : [uv](https://docs.astral.sh/uv/), le gestionnaire d'environnements Python utilisé
par le projet. Il installe lui-même Python 3.11 s'il est absent.

Selon le système, XGBoost a aussi besoin d'une bibliothèque de calcul en parallèle (OpenMP) :

| Système | À installer en plus | Vérifié par le pipeline CI/CD |
|---|---|---|
| Linux | rien : la bibliothèque est livrée avec XGBoost | ✅ |
| macOS | `brew install libomp` (avec [Homebrew](https://brew.sh)) | ✅ sur un Mac neuf |
| Windows | le [Microsoft Visual C++ Redistributable](https://learn.microsoft.com/cpp/windows/latest-supported-vc-redist), présent sur la plupart des PC | ⚠️ en partie : la machine Windows du pipeline l'a déjà, le cas d'un PC qui ne l'a pas n'est donc pas testé |

Sans cette bibliothèque, l'API ne démarre pas et XGBoost l'indique : `XGBoost Library
(libxgboost.dylib) could not be loaded` sur Mac, `XGBoost Library (xgboost.dll) could not be
loaded` sous Windows.

```bash
git clone https://github.com/Isydoria/projet-8-deploiement-scoring.git
cd projet-8-deploiement-scoring

uv sync            # environnement complet : production + développement
uv sync --no-dev   # production seule : ce qu'installera l'image Docker
```

`uv.lock` fige la version exacte de chaque paquet : tout le monde obtient le même
environnement, sur un poste, dans le pipeline CI/CD ou dans l'image Docker. Une seule différence
selon le système : XGBoost 3.2.0 est installé sous le nom `xgboost` sur macOS, et sous le nom
`xgboost-cpu` sous Linux et Windows, une variante sans prise en charge des cartes graphiques qui,
sous Linux, évite de télécharger environ 460 Mo inutiles. Les scores sont identiques au dernier
chiffre près sur les trois systèmes (vérifié par le pipeline).

---

## Lancer l'API

```bash
uv run uvicorn api.main:app
```

Le serveur répond sur http://127.0.0.1:8000. Au démarrage, une ligne du journal confirme que le
modèle est chargé **une seule fois**, puis réutilisé pour toutes les demandes :

```
INFO:     Modèle scoring-credit v1 chargé en 15 ms (processus 4833)
```

Si un fichier du modèle ou du contrat manque, le serveur **refuse de démarrer** : le problème se
voit au déploiement, pas à la première demande d'un client.

Sur un poste, aucune base de données n'est configurée : l'enregistrement des requêtes est
**désactivé**, et l'API fonctionne normalement (`Stockage désactivé : aucune base configurée` au
démarrage). En production, chaque requête est enregistrée : voir
[Les données de production](#les-données-de-production).

| Route | Rôle |
|---|---|
| `POST /predict` | reçoit les 535 variables d'un client, renvoie son score et la décision |
| `GET /health` | indique que l'API est prête, quel modèle est en service, quel commit du code (`version_code`, « inconnue » hors de l'image construite par le pipeline), et l'état de l'enregistrement des requêtes (`stockage` : `desactive`, `actif` ou `en_echec`) |
| `GET /docs` | documentation interactive (Swagger) |

### L'essayer en un clic

Ouvrir http://127.0.0.1:8000/docs, déplier `POST /predict`, cliquer sur **Try it out**, choisir
un exemple dans la liste (crédit accordé, crédit refusé, demande invalide), puis **Execute**.

### L'appeler depuis un terminal

Depuis la racine du dépôt, avec le serveur lancé dans un autre terminal. La commande Python
extrait l'exemple « crédit accordé » du contrat d'entrée, puis il est envoyé tel quel à l'API.

**macOS et Linux** (bash, zsh) :

```bash
uv run python -c "import json; print(json.dumps(json.load(open('modele/contrat_entree.json', encoding='utf-8'))['exemples']['accorde']['demande']))" \
  | curl -s -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d @-
```

**Windows** (PowerShell) :

```powershell
$demande = uv run python -c "import json; print(json.dumps(json.load(open('modele/contrat_entree.json', encoding='utf-8'))['exemples']['accorde']['demande']))"
$reponse = Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/predict -ContentType "application/json" -Body $demande
$reponse
```

Ces commandes sont celles qu'exécute le pipeline CI/CD, sur chaque système, après avoir lancé le
vrai serveur (voir [Le pipeline CI/CD](#le-pipeline-cicd)).

Réponse :

```json
{
  "score_risque": 0.325986385345459,
  "decision": "accorde",
  "seuil": 0.51,
  "version_modele": "scoring-credit v1",
  "identifiant_requete": "3f2a9c4e-8b1d-4c6a-9e2f-7a1b5c3d9e0f"
}
```

`identifiant_requete` est un code unique propre à chaque réponse, qui permettra de la retrouver
dans les journaux. Il ne contient aucune donnée du client.

### Les codes de réponse

| Code | Signification | Contenu |
|---|---|---|
| `200` | score calculé | la réponse ci-dessus |
| `422` | demande refusée : elle ne respecte pas le contrat d'entrée | un élément par champ en cause : `champ`, `type` (code stable, à exploiter par programme), `message`, et la `valeur_recue` (absente quand le champ manque) |
| `500` | erreur inattendue de notre côté | `{"detail": "Erreur interne du serveur.", "identifiant_requete": "…"}` ; aucun détail technique n'est montré, la trace est écrite dans le journal du serveur sous le même identifiant |

Exemple de réponse `422`, pour un revenu de 0 et un âge de -5 ans :

```json
{"detail": [
  {"champ": "AMT_INCOME_TOTAL", "type": "greater_than", "message": "Input should be greater than 0", "valeur_recue": 0},
  {"champ": "DAYS_BIRTH", "type": "less_than_equal", "message": "Input should be less than or equal to -6575", "valeur_recue": 1826}
]}
```

`DAYS_BIRTH` compte les jours **avant** la demande : un âge de 18 ans s'écrit -6 575.

---

## Lancer avec Docker

Prérequis : [Docker](https://docs.docker.com/get-docker/) (Docker Desktop sous Windows et macOS,
Docker Engine sous Linux). Ni uv, ni libomp, ni le Visual C++ Redistributable ne sont
nécessaires : l'image contient son propre système Linux et tout ce dont l'API a besoin.

```bash
docker build -t scoring-credit .              # construire l'image
docker run --rm -p 8000:8000 scoring-credit   # lancer l'API ; Ctrl + C pour l'arrêter
```

L'API répond alors sur http://127.0.0.1:8000, exactement comme lancée sans Docker : même page
`/docs`, mêmes commandes d'appel (voir [L'appeler depuis un terminal](#lappeler-depuis-un-terminal)).
Ces deux commandes s'écrivent de la même façon dans PowerShell.

**Sans rien construire** : le pipeline publie l'image de chaque version de `main` sur GitHub
Container Registry, en accès public. Elle est construite pour les processeurs **amd64** (Intel et
AMD), ceux de la plupart des PC et des serveurs, et s'y lance directement :

```bash
docker run --rm -p 8000:8000 ghcr.io/isydoria/projet-8-deploiement-scoring:latest
```

Sur une machine à processeur **arm64** (Mac Apple Silicon, PC ARM), cette commande échoue avec le
message « no matching manifest for linux/arm64 ». Deux solutions :

- **construire l'image soi-même** avec les deux commandes `docker build` et `docker run`
  ci-dessus : on obtient une version arm64, native et rapide ;
- ou **demander la version amd64**, que la machine fait alors tourner par émulation, environ
  11 fois plus lentement (mesuré sur un Mac avec Colima, médiane de 20 requêtes : 0,23 s par
  requête, contre 0,02 s pour la version native) :

```bash
docker run --rm --platform linux/amd64 -p 8000:8000 ghcr.io/isydoria/projet-8-deploiement-scoring:latest
```

**Le port** : l'API écoute sur le port indiqué par la variable d'environnement `PORT`, ou sur
8000 si elle n'existe pas. C'est la convention des plateformes de déploiement, qui indiquent ainsi
à chaque service son port. Par exemple, `docker run --rm -e PORT=9000 -p 9000:9000 scoring-credit`
fait écouter l'API sur le port 9000.

### Ce que contient l'image

| Choix | Pourquoi |
|---|---|
| Construction en **deux étapes** | uv installe les dépendances dans une première étape ; l'image finale ne garde que l'environnement installé, le code (`api/`) et le modèle (`modele/`). uv et les outils de développement (pytest, MLflow…) n'y entrent pas |
| `.dockerignore` en **liste blanche** | seuls `api/`, `modele/`, `pyproject.toml` et `uv.lock` sont envoyés à Docker : un fichier ajouté plus tard au dépôt ne peut pas entrer dans l'image par oubli |
| `uv sync --locked --no-dev` | les dépendances de production seulement, aux versions exactes de `uv.lock` |
| Images de base **épinglées par empreinte** (`python:3.11.16-slim@sha256:…`) | l'image testée est exactement celle qui sera déployée ; une mise à jour se fait volontairement, en changeant l'empreinte |
| Utilisateur **sans privilèges** (`scoring`) | si l'API était compromise, l'attaquant n'aurait pas les droits d'administrateur du conteneur ; l'API ne peut pas modifier le modèle |
| **Un seul processus** uvicorn, sur `0.0.0.0`, port `PORT` (8000 par défaut) | une seule copie du modèle en mémoire ; `0.0.0.0` rend l'API joignable depuis l'extérieur du conteneur |
| Lancement par `exec` | uvicorn reste le processus n° 1 du conteneur et s'arrête proprement quand on le lui demande. Sans `exec`, il était tué de force au bout de 10 secondes (vérifié) |
| Version du code (`VERSION_CODE`) | inscrite par le pipeline à la construction (`--build-arg VERSION_CODE=<commit>`) et annoncée par `/health` ; une image construite sur un poste annonce « inconnue » |

### Mesures

Mesurées sur un Mac (processeur arm64) :

| Mesure | Valeur |
|---|---|
| Taille compressée (ce qui transite vers ou depuis un registre d'images) | 144 Mo |
| Taille décompressée (système de fichiers du conteneur) | 497 Mo, dont 341 Mo de dépendances Python |
| Délai avant que `/health` réponde | 0,9 s |
| Mémoire au repos | 92 Mio |
| Arrêt sur demande (`docker stop` ou Ctrl + C) | 0,4 s, propre (« Application shutdown complete ») |

---

## L'API en ligne

L'API est déployée sur [Render](https://render.com), en offre gratuite, dans la région de
Francfort :

**https://projet-8-deploiement-scoring-latest.onrender.com** — documentation interactive :
[`/docs`](https://projet-8-deploiement-scoring-latest.onrender.com/docs)

Les commandes d'appel de [L'appeler depuis un terminal](#lappeler-depuis-un-terminal) fonctionnent
telles quelles, en remplaçant `http://127.0.0.1:8000` par cette adresse. `/health` indique en plus
quel commit du code est en service (`version_code`), et si l'enregistrement des requêtes fonctionne
(`stockage`).

| Caractéristique de l'offre gratuite | Conséquence |
|---|---|
| 0,1 processeur, 512 Mo de mémoire | une requête prend environ 0,5 s (médiane de 20 requêtes depuis la France), contre 0,02 s sur un poste de développement |
| Mise en veille après 15 minutes sans requête | la première requête après la veille est **retenue** par Render pendant le réveil, puis servie : **47 s mesurées** (réponse 200), puis environ 0,1 s pour les suivantes |
| « Ne pas utiliser pour la production », selon Render | adapté à un projet de démonstration ; une mise en production réelle demanderait une offre payante |

L'API n'est pas maintenue éveillée artificiellement : avant une démonstration, un premier appel à
`/health` la réveille.

Le déploiement est automatique après chaque fusion sur `main` : voir
[Le pipeline CI/CD](#le-pipeline-cicd).

### Les ressources de l'offre gratuite suffisent-elles ?

Pour le savoir, l'image a été lancée sur un poste **avec les mêmes limites que l'offre gratuite**,
imposées à Docker (`--cpus 0.1 --memory 512m`), puis soumise à des requêtes :

| Ressource | Offre gratuite de Render | Ce que consomme l'API | Verdict |
|---|---|---|---|
| Mémoire | 512 Mo | 89 Mio au repos, **100 Mio au pic** (80 requêtes) | suffisante : environ 5 fois la marge |
| Processeur | 0,1 processeur | démarrage en 16 s ; requêtes l'une après l'autre : 0,7 s (médiane) ; **5 requêtes simultanées : 4,5 s chacune** (médiane) | suffisant pour une démonstration ; les requêtes simultanées font la queue. Pour un vrai trafic, il faudrait plus de processeur (l'offre suivante de Render en donne 0,5) |
| Taille de l'image | 10 Go au plus (compressée) | 147 Mo | largement suffisante |
| Disque | effacé à chaque redémarrage et mise en veille | l'API n'y écrit rien | adapté : les données de production sont enregistrées dans une base externe (voir [Les données de production](#les-données-de-production)) |
| Heures de fonctionnement | 750 h par mois | un seul service, qui s'endort sans trafic | suffisantes |

Ces mesures sont une approximation : le poste utilisé a un processeur arm64, alors que Render
utilise des processeurs amd64, et les deux ne partagent pas forcément le processeur de la même façon
(0,7 s par requête sur le poste, 0,5 s mesurées en ligne).

---

## Les données de production

Chaque requête de prédiction reçue par l'API en ligne est enregistrée dans une **base PostgreSQL**.
C'est la matière du monitoring (distribution des scores, latence, taux d'erreur) et de l'analyse
de la dérive des données. Les captures de la base en service sont dans
[Preuves en images](#le-stockage-des-données-de-production).

### Où, et pourquoi là

| Choix | Raison |
|---|---|
| **PostgreSQL 18**, une base de données relationnelle | des tables interrogeables en SQL, lisibles directement par pandas pour l'analyse ; un logiciel de référence, cité par l'énoncé |
| Hébergée chez **Neon**, en offre gratuite | aucune carte bancaire ; 1 Go ; **jamais mise hors ligne pour inactivité** (elle s'endort après 5 minutes sans requête et se réveille à la connexion suivante) |
| Région **AWS Europe Central 1 (Francfort)** | la même que l'API : écriture rapide ; données personnelles conservées dans l'Union européenne |

Écartées : la base gratuite de Render (supprimée au bout de 30 jours) ; Supabase (mise en pause
après une semaine de faible activité) ; MongoDB Atlas (base de documents, sans tables) ; Elastic
Cloud (essai de 14 jours seulement) ; et les journaux de Render rapatriés à la main (conservés
7 jours seulement).

### Ce qui est enregistré

Une ligne par requête `POST /predict`, dans la table `predictions` :

| Colonne | Contenu | Sert à |
|---|---|---|
| `identifiant_requete` | le code renvoyé au client dans sa réponse | relier une réponse à sa ligne, et une erreur 500 à sa trace dans le journal |
| `horodatage` | l'heure d'arrivée, en UTC | découper par période |
| `statut` | `200`, `422` ou `500` | le **taux d'erreur** |
| `latence_ms` | la durée de toute la requête, vue par le serveur | la **latence**, et ses anomalies |
| `inference_ms` | la durée du calcul par le modèle seul | savoir si le temps se perd dans le modèle ou autour |
| `score_risque`, `decision` | les sorties du modèle | la **distribution des scores**, la dérive des prédictions |
| `version_modele`, `version_code` | le modèle et le commit en service | comparer des versions |
| `entrees` | les **535 variables reçues** (JSON) | la **dérive des données** |
| `erreurs` | pour un refus (422) : les champs en cause et la règle non respectée | les causes de refus |

Selon la réponse : une prédiction réussie (200) a toutes les colonnes ; un refus (422) a ses
`erreurs`, **sans les valeurs reçues** ; une erreur interne (500) n'a que l'identifiant, l'heure, la
latence et la version. `/health`, `/docs` et les autres routes ne sont pas enregistrées.

**Volume** : le JSON des 535 variables occupe environ 6 Ko (PostgreSQL le compresse), contre 20 Ko
en texte. Avec les autres colonnes et l'index, la table mesurée en production occupe 15 Mo pour
2 006 requêtes, soit environ 7,7 Ko par requête : 1 Go représente donc environ **135 000 requêtes**.

### Protection des données (RGPD)

Les entrées ne contiennent ni nom ni identifiant client. Mais la combinaison de l'âge au jour près,
du revenu, du nombre d'enfants, de la situation familiale et de centaines d'autres variables peut
permettre de retrouver une personne : ce sont des **données personnelles pseudonymisées**, qui
restent soumises au RGPD.

| Mesure | Mise en œuvre |
|---|---|
| Durée de conservation définie | **90 jours** : un trimestre, assez pour comparer des périodes. Les lignes plus anciennes sont effacées automatiquement à chaque démarrage de l'API |
| Minimisation | pour une requête refusée, ni les entrées ni les valeurs fautives ne sont gardées |
| Hébergement | dans l'Union européenne (Francfort) |
| Accès | l'adresse de la base, qui contient son mot de passe, est un secret rangé dans Render (`DATABASE_URL`), jamais écrit dans le dépôt ni dans un journal |
| Séparation des essais | les tests utilisent une autre variable (`URL_POSTGRES_ESSAIS`) et une base locale ; `DATABASE_URL` est retirée avant leur lancement : ils ne peuvent pas écrire dans la base de production |

### Une panne de la base n'arrête pas le service

| Situation | Comportement |
|---|---|
| Chaque requête | la ligne est écrite **après** l'envoi de la réponse : le client n'attend jamais la base |
| La base ne répond pas au démarrage | l'API démarre quand même ; `/health` indique `stockage: en_echec` |
| Une écriture échoue | aucune erreur pour le client ; la ligne complète est écrite dans le journal de Render (conservé 7 jours) |
| Juste après un échec | un **disjoncteur** suspend les écritures pendant 30 s (les lignes vont directement dans le journal), puis on réessaie : une base en panne n'occupe pas le serveur |
| Attente maximale | 3 s par écriture (10 s au démarrage, le temps que Neon se réveille) |
| Après chaque déploiement | le pipeline exige `stockage: actif` : une variable oubliée ou fausse fait échouer le déploiement |

Mesuré sur un poste, avec une adresse de base volontairement fausse : les prédictions répondent à
la même vitesse, aucune tentative d'écriture n'a lieu pendant la pause du disjoncteur, et les
lignes sont gardées dans le journal.

### Limites assumées

- L'effacement des lignes de plus de 90 jours a lieu au démarrage de l'API, fréquent sur Render
  (réveils, déploiements). Un serveur jamais redémarré demanderait une tâche planifiée.
- Les deux requêtes de l'essai en ligne du pipeline (exemples « crédit accordé » et « demande
  invalide ») sont enregistrées à chaque déploiement. Elles sont reconnaissables à leurs entrées,
  identiques à ces exemples.
- Les écritures partagent les fils du serveur avec les prédictions. Pour un fort trafic, un fil
  dédié aux écritures, avec une file d'attente, les isolerait complètement.

### Configuration

En production, une seule variable d'environnement, définie dans les réglages du service Render :
`DATABASE_URL`, l'adresse de connexion fournie par Neon. La table est créée par l'API au premier
démarrage. Sans cette variable, l'enregistrement est simplement désactivé.

### Simuler le trafic de production

Personne n'utilise encore l'API : pour alimenter le monitoring et l'analyse de dérive, le script
`scripts/simuler_trafic.py` lui envoie des clients du jeu d'entraînement préparé au projet
précédent, en **deux périodes** :

| | Période 1 : témoin | Période 2 : avec une dérive volontaire |
|---|---|---|
| Clients | tirés au hasard, tels quels | **plus jeunes** : 60 % de moins de 35 ans (27,5 % dans la référence), par sélection de vrais clients |
| Score externe `EXT_SOURCE_3` | inchangé (vide pour 19,8 % des clients de la référence) | **retiré pour environ la moitié des clients**, comme lors d'une panne partielle du fournisseur |
| Demandes invalides | aucune | **3 %** : un champ manquant ou un revenu de 0, comme un bogue côté client |

La dérive est **connue d'avance** : l'analyse doit la retrouver, et ne trouver dans la période 1
que les écarts dus au hasard. Pour qu'elle reste réaliste :
- quand `EXT_SOURCE_3` est retiré, les variables qui en dérivent (moyenne, nombre et écart-type des
  scores externes) sont **recalculées** exactement comme au projet précédent (vérifié sur 2 000
  clients). Sans ce recalcul, on fabriquerait des clients impossibles ;
- chaque demande est vérifiée avec les règles de l'API **avant l'envoi** : une demande valide l'est
  vraiment, une invalide l'est pour la raison prévue.

```bash
uv run python -m scripts.simuler_trafic \
  --reference ../Projet_6/data/processed/jeu_prepare.parquet \
  --adresse https://projet-8-deploiement-scoring-latest.onrender.com
```

Lancement du 23 décembre 2026, vers l'API en ligne : 1 000 demandes par période, environ
17 minutes. Période 1 : 1 000 réponses `200`. Période 2 : 970 réponses `200` et **30 refus
`422`**, exactement les demandes invalides prévues. Le script note l'instant de la bascule entre
les périodes, et écrit dans `donnees/` (non versionné) la « vérité » de la simulation : pour chaque
demande, sa période, ce qui a été modifié, et le client d'origine avec son vrai résultat. La base de
production, elle, ne contient aucun identifiant de client.

### Exporter les données pour l'analyse

L'analyse de dérive ne lit pas la base directement : elle travaille sur un **instantané** figé et
daté, ce qui la rend reproductible. Le script `scripts/exporter_production.py` lit la table en
**lecture seule** et écrit `donnees/production_<date>.parquet` (non versionné) : une ligne par
requête, avec une colonne par variable reçue, comme dans le jeu de référence.

L'adresse de la base se met dans un fichier `.env`, exclu du dépôt, créé à partir du modèle
`.env.example` :

```bash
cp .env.example .env     # puis y remplacer l'adresse factice par la vraie
uv run --env-file .env python -m scripts.exporter_production
```

Export du 23 décembre 2026 : 2 002 requêtes. Ce sont les 2 000 de la simulation, plus les deux
requêtes de l'essai en ligne d'un déploiement (voir [Limites assumées](#limites-assumées)).
L'instantané contient des données personnelles pseudonymisées : il reste sur le poste, et il est
supprimé une fois l'analyse terminée.

---

## L'analyse de la dérive

Le notebook [`notebooks/02_analyse_derive.ipynb`](notebooks/02_analyse_derive.ipynb) compare les
données de production à la **référence**, les 307 511 clients sur lesquels le modèle a appris.
Ses résultats sont enregistrés dans le notebook. Deux rapports visuels interactifs d'Evidently, un
par période, sont dans [`rapports/derive/`](rapports/derive/) : ils s'ouvrent dans un navigateur.

### La méthode

| Ce qu'on mesure | Comment | Pourquoi |
|---|---|---|
| La dérive de chacune des 535 variables | **Evidently** : distance de Wasserstein (numériques) ou de Jensen-Shannon (catégorielles), dérive signalée à partir de 0,1 | une bibliothèque dédiée, recommandée par l'énoncé |
| Le poids de chaque dérive | l'**importance** de la variable pour le modèle (part de son gain total) | une dérive sur une variable dont le modèle se sert peu compte peu |
| Les valeurs manquantes | la part de vides de chaque variable, alerte à partir d'un écart de 5 points | Evidently ne compare que les valeurs présentes : une hausse des vides lui échappe |
| La stabilité des variables clés | le **PSI**, indicateur du scoring crédit, avec une tranche à part pour les vides | il mesure à la fois le déplacement des valeurs et celui des vides |
| La dérive des prédictions | le taux de refus, le score médian, le PSI du score | le score ne dépend que des entrées : si elles dérivent, les décisions peuvent changer |
| Les anomalies opérationnelles | le taux d'erreur et la latence (médiane, 95e et 99e centiles) | demandées par l'énoncé (« taux d'erreur, latence anormale ») |

La vérité de la simulation permet en plus de **séparer l'effet de chaque cause** et de mesurer la
**justesse** des décisions (AUC), ce qu'une production réelle ne permettrait qu'après des mois.

### Les résultats

| Injecté en période 2 | Retrouvé par | Mesure |
|---|---|---|
| Une clientèle plus jeune | Evidently et le PSI | âge (`DAYS_BIRTH`) : 0,547 (Evidently), 0,445 (PSI) ; les variables liées à l'âge suivent (scores externes, emploi, employeur) |
| Une panne partielle du score externe `EXT_SOURCE_3` | les valeurs manquantes et le PSI | vides de 19,8 % à 56,3 % ; PSI de 0,620. Evidently ne la voit qu'indirectement |
| 3 % de demandes invalides | le taux d'erreur | 3,0 %, d'où une alerte ; les causes sont identifiées sans garder les valeurs reçues |

- **La période témoin ne montre aucune vraie dérive.** Evidently y signale 27 fausses alarmes, toutes
  sur des variables très souvent vides et peu utiles au modèle (0,5 % de son importance) ; les autres
  indicateurs n'y signalent rien.
- **La règle d'Evidently « au moins 50 % des colonnes » est trompeuse** : en période 2, seulement
  12,1 % des colonnes dérivent, mais elles portent 49,7 % de l'importance du modèle.
- **L'effet sur les décisions reste limité, mais réel** : le taux de refus passe de 28,8 % à 30,7 %,
  car les deux causes se compensent en partie. La panne change pourtant la décision de 27 clients,
  sans dégrader la justesse du modèle de façon significative.
- **Le modèle représente presque toute la latence** (environ 380 ms sur 395 ms sur l'offre gratuite
  de Render) : c'est la piste prioritaire de l'optimisation.

### Les règles d'alerte proposées

L'énoncé ne fixe aucun seuil : ceux-ci sont des choix du projet, justifiés dans le notebook.

| Surveillance | Alerte si |
|---|---|
| Valeurs manquantes d'une variable clé | la part de vides change d'au moins 5 points |
| PSI d'une variable clé ou du score | il dépasse 0,25 (seuil d'usage du scoring crédit) |
| Taux d'erreur (422 et 500) | il dépasse 1 % |
| Latence | le 95e centile dépasse le double de l'état normal, ou 1 seconde (« quasi temps réel ») |

### Relancer l'analyse

1. Exporter les données de production (voir [Exporter les données pour l'analyse](#exporter-les-données-pour-lanalyse)).
2. Ouvrir le notebook avec le noyau du projet, puis tout exécuter. La cellule d'Evidently sur les 535
   variables, avec toute la référence, prend environ **8 minutes** et environ **4,4 Go de mémoire**.

Le notebook a besoin du jeu de référence du projet précédent, qui n'est pas dans ce dépôt.

---

## Les tests

```bash
uv run pytest          # lance les tests
uv run pytest --cov    # lance les tests et mesure la couverture du code de l'API
```

La couverture est mesurée sur `api/`, **branches comprises** (chaque `if` parcouru dans les deux
sens). En dessous de **95 %**, la commande échoue, et le pipeline CI/CD devient rouge.
Couverture actuelle : 100 %.

Les tests du stockage sur un **vrai PostgreSQL** ne tournent que si une base d'essai est fournie.
Sur un poste avec Docker :

```bash
# Une base PostgreSQL 18.7 jetable, joignable seulement depuis le poste, supprimée à l'arrêt
docker run -d --rm --name postgres-essais -e POSTGRES_PASSWORD=essais_locaux -e POSTGRES_DB=scoring \
  -p 127.0.0.1:5433:5432 postgres:18.7

URL_POSTGRES_ESSAIS=postgresql://postgres:essais_locaux@127.0.0.1:5433/scoring uv run pytest

docker stop postgres-essais
```

Ces tests effacent la table à chaque essai : ils refusent toute base qui n'est pas locale.

### Ce que vérifie chaque groupe de tests

| Groupe | Ce qu'il prouve | Risque couvert |
|---|---|---|
| **Modèle** (`test_modele.py`) | les fichiers du dépôt sont bien lus ; un fichier absent arrête tout ; 0,51 donne « refuse » et 0,5099999 « accorde » ; des colonnes dans le désordre donnent le même score ; `null` est traité comme une valeur manquante ; les variables catégorielles arrivent avec le bon type | un `>` à la place d'un `≥` ; des variables lues à la mauvaise position ; un vide mal interprété |
| **Cohérence règlement / modèle** (`test_contrat.py`) | le contrat décrit exactement les 535 colonnes du modèle, avec les mêmes modalités, et a été généré pour les métadonnées actuelles (empreinte SHA-256) | l'API contrôlerait une variable que le modèle ne lit pas ; un modèle réexporté sans régénérer le contrat |
| **Scores** (`test_modele.py`, `test_api.py`) | les deux exemples redonnent **exactement** leur score enregistré, de bout en bout | un changement de score passé inaperçu (non-régression) |
| **Justesse** (`test_modele.py`) | les 3 clients du projet précédent redonnent leurs probabilités d'origine | une erreur de mise en forme que nos propres scores enregistrés ne verraient pas |
| **Cas critiques de l'énoncé** (`test_api.py`) | champ obligatoire manquant, revenu de 0 et âge de -5 ans, texte à la place d'un nombre → `422` sur le bon champ, avec le bon type d'erreur | une demande invalide qui atteindrait le modèle |
| **Autres règles du contrat** (`test_api.py`) | un cas refusé par règle (veille des 18 ans, 1,5 enfant, `NaN`, `Infinity`, clé inconnue, modalité inconnue, `null` interdit) et des cas acceptés aux limites (18 ans pile, `null` permis, `2.0` enfants…) | une règle qui ne serait plus appliquée, ou trop sévère |
| **Erreurs** (`test_api.py`) | format des `422`, `404` et `405` en JSON, `500` sans aucun détail technique et retrouvable dans le journal | une fuite d'informations internes ; une erreur du client déguisée en panne |
| **Chargement unique** (`test_api.py`) | un seul chargement, au démarrage, avant toute demande ; démarrage refusé sans modèle | un rechargement à chaque demande (exigence de l'énoncé) |
| **Documentation** (`test_api.py`) | chaque exemple publié dans Swagger, envoyé tel quel, donne le résultat annoncé | une démo qui échoue au premier clic |
| **Stockage, logique** (`test_stockage.py`, sur une fausse base) | désactivé sans base ; table créée et lignes de plus de 90 jours effacées au démarrage ; écriture complète ; une base en panne au démarrage ou à l'écriture ne lève aucune erreur et garde la ligne dans le journal ; le mot de passe n'apparaît jamais dans le journal ; disjoncteur de 30 s ; attente de 3 s | une panne de la base qui casserait le service ; des données perdues sans trace ; un secret dans les journaux |
| **Stockage, vrai SQL** (`test_stockage_postgres.py`, sur PostgreSQL 18) | colonnes et types de la table ; une prédiction relue à l'identique (score au dernier chiffre) ; un refus avec ses erreurs ; effacement à 90 jours (91 jours effacé, 89 gardé) ; redémarrage sans perte | un SQL valide dans le code mais refusé par la base |
| **Simulation** (`test_simulation.py`) | les variables dérivées des scores externes recalculées comme au projet précédent, cas limites compris ; une période témoin non modifiée ; une période 2 avec exactement la dérive annoncée, et rien d'autre ; des demandes toutes valides, sauf les défauts prévus | une dérive simulée différente de celle annoncée, ou des clients impossibles qui fausseraient l'analyse |
| **Export** (`test_export.py`) | une colonne par variable, comme la référence ; une prédiction écrite par l'API relue à l'identique par l'export (sur un vrai PostgreSQL) | une analyse de dérive faite sur des données déformées |
| **Suivi des requêtes** (`test_api.py`) | une prédiction enregistrée avec les 535 entrées, le même identifiant et le même score que la réponse ; un refus sans les valeurs reçues ; une erreur 500 sous l'identifiant renvoyé ; `/health` et `/docs` non enregistrées ; l'état du stockage dans `/health` | des données de production incomplètes, incohérentes ou trop intrusives |

Le test de **justesse** utilise des données du projet précédent, qui ne sont pas dans ce dépôt :
il tourne sur le poste où elles se trouvent, et il est sauté (« skipped ») ailleurs, notamment
dans le pipeline CI/CD. Les tests du stockage sur vrai PostgreSQL sont sautés sans base d'essai,
sauf sur la machine Linux du pipeline, où ils sont **obligatoires** : si la base manquait, ils
échoueraient au lieu de disparaître en silence. Tous les autres tests n'utilisent que des fichiers
du dépôt.

**Les tests ont été eux-mêmes vérifiés** : chaque groupe a été confronté à une erreur introduite
volontairement dans le code (par exemple `>` à la place de `≥`, ou un rechargement du modèle à
chaque demande), et le test attendu a bien échoué. Ils ont aussi trouvé deux vrais défauts,
corrigés depuis : une demande contenant `NaN` obtenait une erreur `500` au lieu de `422`, et les
exemples publiés dans Swagger perdaient leurs valeurs `null`, ce qui les faisait refuser.

---

## Le pipeline CI/CD

Le pipeline est décrit dans `.github/workflows/pipeline.yml` (GitHub Actions).

- **Quand** : à chaque push sur `main` et à chaque pull request vers `main`.
- **Où** : les tests sur trois machines **neuves**, en parallèle : Linux, Windows et macOS.
  Chacune ne connaît que le contenu du dépôt : si elle réussit, le projet ne dépend de rien qui se
  trouverait seulement sur un poste de développement. Puis l'image Docker, sur Linux.
- **Où lire le résultat** : sur chaque pull request (une coche par job), et dans l'onglet
  *Actions* du dépôt.

**Job « tests »**, sur chaque machine :

| Étape | Commande | Échoue si… |
|---|---|---|
| Récupérer le code | `actions/checkout` | |
| Installer libomp (macOS seulement) | `brew install libomp` | |
| Installer uv 0.12.5 et Python 3.11.16 | `astral-sh/setup-uv` | |
| Installer exactement les versions du verrou | `uv sync --locked` | `uv.lock` ne correspond plus à `pyproject.toml` |
| Démarrer un PostgreSQL d'essai (Linux seulement) | `docker run … postgres:18.7` (image épinglée par son empreinte) | la base ne démarre pas |
| Lancer les tests et mesurer la couverture | `uv run pytest --cov` | un test échoue, la couverture passe sous 95 %, ou (sous Linux) les tests sur vrai PostgreSQL ne peuvent pas tourner |
| **Essai réel** : lancer le vrai serveur, l'appeler avec les commandes de ce README | `uv run uvicorn api.main:app`, puis `curl` ou PowerShell | le serveur ne démarre pas, le modèle est chargé plus d'une fois, ou la réponse n'est pas « accorde » |

L'essai réel complète les tests : ceux-ci appellent l'API **en mémoire**, alors que l'essai lance
le serveur comme le ferait une personne qui découvre le dépôt.

**Job « Image Docker »**, sur Linux, **seulement si les trois jobs de tests sont verts** :

| Étape | Commande | Échoue si… |
|---|---|---|
| Construire l'image, avec la version du code | `docker build --build-arg VERSION_CODE=<commit> -t scoring-credit .` | la construction échoue (par exemple, `uv.lock` plus à jour) |
| Afficher sa taille | `docker image inspect`, `docker image ls` | |
| **Essai réel du conteneur** : le lancer, puis lui envoyer l'exemple « crédit accordé » | `docker run -p 8000:8000 scoring-credit`, puis `curl` | le conteneur ne répond pas, le modèle est chargé plus d'une fois, la réponse n'est pas « accorde », ou `/health` n'annonce pas le bon commit |
| **Essai avec la variable `PORT`** et arrêt | `docker run -e PORT=10000 …`, puis `docker stop` | l'API n'écoute pas sur le port demandé, ou ne s'arrête pas proprement (code 0, en moins de 5 s) |
| **Publication** (après une fusion sur `main` seulement) | `docker push` vers `ghcr.io/isydoria/projet-8-deploiement-scoring`, étiquettes `sha-<commit>` et `latest` | le registre refuse l'image |

Cette image est construite pour les processeurs amd64, ceux de la plupart des plateformes de
déploiement. Sur une pull request, le job la construit et l'essaie. Après une fusion sur `main`, il
publie **cette même image**, déjà essayée, et transmet son **empreinte** (`sha256:…`), qui la
désigne de façon unique et définitive : c'est elle que le déploiement utilise.

**Job « Déploiement »**, sur Linux, **seulement après une fusion sur `main`**, et si l'image est
publiée :

| Étape | Commande | Échoue si… |
|---|---|---|
| Demander à Render de déployer **l'image publiée, désignée par son empreinte** | `curl` vers le déclencheur de Render, rangé dans le secret `RENDER_DEPLOY_HOOK`, avec `imgURL=<image>@sha256:…` | l'empreinte manque, ou Render refuse la demande |
| **Attendre la nouvelle version** | interroger `/health` sur l'adresse publique jusqu'à ce que `version_code` soit le commit qui vient d'être publié (10 minutes au plus) | la nouvelle version ne répond pas à temps |
| **Essai réel en ligne** | l'exemple « crédit accordé » et l'exemple invalide, envoyés à l'adresse publique | le score n'est pas **exactement** le score attendu, la décision n'est pas « accorde », ou l'exemple invalide n'est pas refusé (422) |
| **Vérifier le stockage en production** | interroger `/health` jusqu'à `stockage: actif` (30 s au plus) | la base n'est pas configurée sur Render (`desactive`) ou ne répond pas (`en_echec`) |

Sans l'attente de la nouvelle version, l'essai pourrait interroger **l'ancienne**, qui continue de
répondre pendant que Render démarre la nouvelle : le pipeline serait vert sans rien prouver.
Chaque déploiement apparaît aussi sur la page du dépôt, dans l'environnement `production`, avec
l'adresse publique. Deux déploiements ne peuvent pas se croiser : le second attend la fin du premier.

**Sécurité** : le pipeline ne peut que lire le dépôt (`contents: read`), sauf le job « Image
Docker », qui a aussi le droit de publier l'image (`packages: write`) ; l'adresse du déclencheur
de Render est un secret GitHub, jamais écrit dans le dépôt et masqué dans les journaux ; les
actions utilisées sont épinglées par l'empreinte complète de leur commit, pour qu'aucun autre code
ne puisse être exécuté à leur place ; le jeton d'accès n'est pas conservé sur la machine ; chaque
machine est arrêtée au bout de 15 minutes au plus.

**Ce qu'il a déjà trouvé.** Dès son premier passage, le pipeline a révélé deux problèmes
invisibles sur le poste de développement :

- sous Windows, git convertissait les fins de ligne en récupérant les fichiers, ce qui changeait
  l'empreinte SHA-256 de `modele/metadonnees.json`. Corrigé à la source par `.gitattributes`, ce
  qui vaut pour tout clone du dépôt ;
- sur un Mac neuf, XGBoost ne se chargeait pas faute de libomp. Le prérequis est désormais
  indiqué dans [Installation](#installation), et le pipeline prouve qu'il suffit.

**Protection de `main`** : une pull request ne peut être fusionnée que si les trois jobs de tests
et le job « Image Docker » sont verts (voir [Stratégie de branches](#stratégie-de-branches)). Le job
« Déploiement » n'en fait pas partie : il ne tourne qu'après la fusion.

---

## Preuves en images

### Le déploiement et l'API en ligne

Captures prises le 22 décembre 2026, après la fusion de la pull request n°11. Les pages publiques
ont été capturées **en visiteur non connecté**, c'est-à-dire telles que tout le monde les voit ;
les captures 03 et 06 montrent des pages réservées au propriétaire du dépôt et du service.

![Pipeline complet au vert sur main : tests sur trois systèmes, image Docker, déploiement](rapports/captures/etape2_01_pipeline_main.png)

| N° | Capture | Ce qu'elle montre |
|---|---|---|
| 01 | [Pipeline sur `main`](rapports/captures/etape2_01_pipeline_main.png) | Après une fusion, les 5 jobs au vert : tests sur Linux, Windows et macOS, image Docker, déploiement (commit `9ddb5d8`) |
| 02 | [Pipeline d'une pull request](rapports/captures/etape2_02_pipeline_pr.png) | Sur une pull request, les tests et l'image sont vérifiés, le déploiement est sauté |
| 03 | [Historique des déploiements](rapports/captures/etape2_03_deploiements.png) | L'environnement `production` et ses deux déploiements automatiques (pull requests n°10 et n°11) |
| 04 | [Règle de protection de `main`](rapports/captures/etape2_04_regle_main.png) | Pull request obligatoire, historique protégé, et les 4 vérifications exigées avant toute fusion |
| 05 | [Image publiée](rapports/captures/etape2_05_image_publiee.png) | L'image publique sur GitHub Container Registry : `latest` = `sha-9ddb5d8`, et les versions précédentes |
| 06 | [Service Render](rapports/captures/etape2_06_render.png) | Le service *Live* en offre gratuite, déployé à partir d'une image ; chaque déploiement déclenché par le pipeline (*Triggered via Deploy Hook*) |
| 07 | [Swagger en ligne : crédit accordé](rapports/captures/etape2_07_swagger_accorde.png) | Réponse 200 de l'API en ligne : score 0,325986385345459, décision `accorde` |
| 08 | [Swagger en ligne : demande invalide](rapports/captures/etape2_08_swagger_invalide.png) | Réponse 422 : chaque champ en cause, avec la règle non respectée et la valeur reçue |
| 09 | [`/health` en ligne](rapports/captures/etape2_09_health.png) | L'API annonce le commit du code en service : `9ddb5d8` |

### Le stockage des données de production

Captures prises le 24 décembre 2026 dans la console de Neon (pages réservées au propriétaire de la
base), après les deux périodes de trafic simulé et le déploiement de la pull request n°16. Les
images ont seulement été recadrées (barres du navigateur, infobulle) ; sur la capture 01, un bandeau
promotionnel de la console a été flouté.

![Bilan de la table predictions en SQL : 1 973 prédictions réussies, 33 refus, 15 Mo](rapports/captures/etape3_05_resultat_sql.png)

| N° | Capture | Ce qu'elle montre |
|---|---|---|
| 01 | [Projet Neon](rapports/captures/etape3_01_neon_projet.png) | La base PostgreSQL en offre gratuite, dans la région AWS Europe Central 1 (Francfort) ; la branche de production n'expire pas (*Expires: Never*) |
| 02 | [Structure de la table](rapports/captures/etape3_02_table_structure.png) | Les 11 colonnes de `predictions`, leurs types (`uuid`, `timestamptz`, `jsonb`…) et la clé primaire |
| 03 | [Contenu de la table](rapports/captures/etape3_03_table_donnees.png) | De vraies lignes : identifiant, heure, statut, latence, temps d'inférence, score. La colonne `entrees` (les 535 variables) est volontairement hors cadre |
| 04 | [Requête de bilan](rapports/captures/etape3_04_requete_sql.png) | La requête SQL exécutée dans la console, et le début de ses résultats |
| 05 | [Résultat complet](rapports/captures/etape3_05_resultat_sql.png) | 1 973 prédictions réussies (200) et 33 refus (422), soit 2 006 requêtes, du 23 décembre 16 h 25 au 24 décembre 13 h 15 (UTC) ; latence moyenne de 436 ms ; score moyen de 0,396 ; **15 Mo** pour toute la table |

Le compteur « 2 rows » affiché par la console en haut des captures 02 et 03 ne correspond pas au
nombre de lignes : le décompte exact est celui de la requête (captures 04 et 05).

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

### Régénérer le contrat d'entrée

À faire si une règle change, ou si le modèle est réexporté (un test le signale alors : l'empreinte
des métadonnées ne correspond plus).

```bash
uv run python -m scripts.generer_contrat --reference ../Projet_6/data/processed/jeu_prepare.parquet
```

Le script lit le jeu d'entraînement préparé du projet précédent, vérifie qu'aucun de ses clients
n'est refusé par le contrat, vérifie les trois exemples, et n'écrit `modele/contrat_entree.json`
**que si tout est correct**. L'option `-m` est nécessaire : elle permet au script de trouver le
paquet `api/`, dont il réutilise la mise en forme des données.

---

## Stratégie de branches

Le dépôt suit **GitHub Flow** :

- `main` correspond à ce qui est déployé : elle doit toujours fonctionner ;
- chaque changement est développé sur une branche courte, nommée selon son intention
  (`feat/…`, `fix/…`, `test/…`, `ci/…`, `docs/…`, `chore/…`, `perf/…`, `refactor/…`) ;
- il rejoint `main` par une **pull request**, puis la branche est supprimée.

Chaque changement arrive avec ses tests, dans la même pull request, et le pipeline CI/CD les
exécute automatiquement sur chaque pull request.

`main` est protégée par une règle GitHub,
[« Protection de main »](https://github.com/Isydoria/projet-8-deploiement-scoring/rules/30104654),
consultable par tous. Elle s'applique à tout le monde, propriétaire du dépôt comprise :

- aucun push direct : tout changement passe par une pull request ;
- la fusion n'est possible que si les trois jobs de tests (Linux, Windows, macOS) et le job
  « Image Docker » sont verts, sur une branche à jour avec `main` ;
- l'historique de `main` ne peut être ni réécrit ni supprimé ;
- la fusion se fait uniquement par commit de fusion.

Un push direct sur `main` est refusé par GitHub : « GH013: Repository rule violations found ».
