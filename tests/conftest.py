"""Fixtures partagées par les tests.

Une fixture prépare une fois quelque chose que plusieurs tests réutilisent. pytest lit ce
fichier tout seul : un test qui veut une fixture la demande simplement en paramètre, par
son nom (par exemple `def test_…(modele):`), et pytest la lui fournit.

`scope="session"` : la fixture est préparée une seule fois pour toute la séance de tests
(le modèle n'est pas rechargé à chaque test).
"""

import os

import pytest
from fastapi.testclient import TestClient

# Sécurité : les tests ne doivent JAMAIS écrire dans la base de production. Si la variable
# DATABASE_URL est définie sur la machine (par exemple pour lancer le notebook de dérive),
# on la retire avant tout : l'API démarrée par les tests a alors son stockage désactivé.
# Les tests qui ont besoin d'une vraie base utilisent URL_POSTGRES_ESSAIS, une base locale.
os.environ.pop("DATABASE_URL", None)

from api.contrat import CONTRAT  # noqa: E402 — importé après le retrait de DATABASE_URL
from api.main import app
from api.modele import ModeleScoring


@pytest.fixture(scope="session")
def modele() -> ModeleScoring:
    """Le modèle, chargé depuis les fichiers du dépôt (dossier modele/)."""
    return ModeleScoring.charger()


@pytest.fixture(scope="session")
def contrat() -> dict:
    """Le règlement modele/contrat_entree.json, tel que l'API le lit."""
    return CONTRAT


@pytest.fixture(scope="session")
def exemples(contrat: dict) -> dict:
    """Les trois exemples FICTIFS du règlement (accordé, refusé, invalide), avec leurs
    résultats attendus. Ils sont dans le dépôt : les tests qui s'en servent tournent
    aussi dans le pipeline CI/CD, qui n'a pas accès aux données d'entraînement."""
    return contrat["exemples"]


@pytest.fixture(scope="session")
def client():
    """Le client de test de FastAPI : il envoie des requêtes à l'API en mémoire, sans
    démarrer de serveur.

    Le `with` exécute le démarrage de l'application, donc le chargement unique du modèle.
    Sans lui, FastAPI refuse de répondre (« use TestClient as a context manager »).
    Par défaut, si l'API plante, le client fait remonter l'erreur : le test échoue alors
    avec l'erreur d'origine, ce qui aide à trouver la cause.
    """
    with TestClient(app) as client_de_test:
        yield client_de_test
