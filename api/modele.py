"""Le modèle de scoring : chargement, mise en forme des données, score et décision.

Rôle de ce fichier (un fichier par rôle dans api/) :
- charger le modèle XGBoost exporté et ses métadonnées, rangés dans le dossier modele/ ;
- mettre des données sous la forme exacte vue à l'entraînement ;
- calculer le score de risque, puis appliquer le seuil de décision.

Il ne connaît ni le réseau ni FastAPI : on peut donc le tester et le profiler seul.

C'est la SEULE mise en forme des données du projet : le script du contrat
(scripts/generer_contrat.py) l'utilise aussi pour calculer les scores attendus de ses
exemples. Une seule copie, donc aucun risque que l'API et le script divergent.

À savoir sur le score : ce n'est PAS une probabilité calibrée. Au Projet 6, les clients
en défaut ont reçu plus de poids pendant l'entraînement (scale_pos_weight), pour
compenser leur rareté. Le client typique obtient environ 0,33, alors que 8 % seulement
des clients font défaut. Le score sert à classer les clients et à les comparer au seuil,
pas à dire « x % de risque ».
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

# Dossier des fichiers du modèle, retrouvé à partir de l'emplacement de CE fichier :
# api/modele.py → dossier parent (la racine du projet) → modele/.
# Ainsi, le chemin est juste quel que soit le dossier depuis lequel on lance l'API,
# sur un poste comme dans un conteneur Docker.
DOSSIER_MODELE = Path(__file__).resolve().parent.parent / "modele"
FICHIER_METADONNEES = "metadonnees.json"


class ModeleScoring:
    """Le modèle chargé, avec tout ce qu'il faut savoir pour s'en servir.

    Dans l'API, un seul objet de cette classe est créé, au démarrage, puis partagé par
    toutes les demandes. Il ne doit donc jamais être modifié après sa création : une
    modification serait vue par toutes les demandes suivantes.
    """

    def __init__(self, booster: xgb.Booster, metadonnees: dict) -> None:
        self.booster = booster

        # Ordre exact des 535 colonnes à l'entraînement. XGBoost repère les variables
        # par leur POSITION : une colonne déplacée fausserait le score sans erreur.
        self.colonnes: list[str] = metadonnees["colonnes"]

        # Modalités de chaque variable catégorielle, telles qu'à l'entraînement. Elles
        # servent à donner aux colonnes le type « catégorie » qu'exige XGBoost. Le modèle
        # (XGBoost 3.2) a lui-même enregistré ses modalités et retrouve chaque valeur par
        # son NOM : l'ordre de cette liste n'a pas d'effet sur le score (vérifié).
        self.categories: dict[str, list[str]] = metadonnees["categories"]

        # Seuil de décision choisi au Projet 6 par le coût métier (10 × FN + 1 × FP).
        self.seuil: float = metadonnees["seuil"]

        # Version lisible du modèle, par exemple « scoring-credit v1 » : elle figure dans
        # les réponses de l'API, pour savoir quel modèle a produit chaque score.
        trace = metadonnees["tracabilite"]
        self.version: str = f"{trace['registre_mlflow']} v{trace['version']}"

    @classmethod
    def charger(cls, dossier: Path = DOSSIER_MODELE) -> "ModeleScoring":
        """Lit les métadonnées, puis le modèle.

        Si un fichier manque ou est illisible, l'erreur remonte telle quelle : dans l'API,
        le chargement a lieu au démarrage, et le serveur refuse alors de démarrer
        (« échouer tôt »), au lieu de découvrir le problème à la première demande.
        """
        metadonnees = json.loads((dossier / FICHIER_METADONNEES).read_text(encoding="utf-8"))

        # Booster : la classe « de base » de XGBoost. Elle donne exactement les mêmes
        # scores que XGBClassifier (vérifié : écart nul), sans avoir besoin de
        # scikit-learn, qui n'est donc pas installé en production.
        booster = xgb.Booster()
        booster.load_model(dossier / metadonnees["fichier_modele"])
        return cls(booster, metadonnees)

    def preparer(self, donnees: pd.DataFrame) -> pd.DataFrame:
        """Met des données sous la forme exacte vue à l'entraînement.

        1. Les colonnes sont remises dans l'ordre de l'entraînement.
        2. Les variables catégorielles reçoivent le type « catégorie » qu'exige XGBoost,
           avec les modalités connues à l'entraînement.
        3. Une colonne numérique qui contient des `null` est lue par pandas comme du texte
           (type « object ») : elle est convertie en nombres, les `null` devenant des
           valeurs manquantes, que le modèle sait traiter.

        Les données reçues ne sont pas modifiées : `reindex` renvoie un nouveau tableau.
        """
        X = donnees.reindex(columns=self.colonnes)
        for colonne in X.columns:
            if colonne in self.categories:
                X[colonne] = pd.Categorical(X[colonne], categories=self.categories[colonne])
            elif X[colonne].dtype == object:
                X[colonne] = pd.to_numeric(X[colonne])
        return X

    def scores(self, donnees: pd.DataFrame) -> np.ndarray:
        """Score de risque de chaque ligne, entre 0 et 1 : plus il est haut, plus le
        risque est élevé.

        `inplace_predict` calcule directement sur le tableau, sans construire de structure
        intermédiaire. Mesuré : aussi rapide que XGBClassifier, et plus rapide que
        `Booster.predict` avec une DMatrix.
        """
        return self.booster.inplace_predict(self.preparer(donnees))

    def decider(self, score: float) -> str:
        """Applique le seuil : « refuse » à partir du seuil (0,51), sinon « accorde »."""
        return "refuse" if score >= self.seuil else "accorde"
