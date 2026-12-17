"""Fixtures partagées par les tests.

Une fixture prépare une fois quelque chose que plusieurs tests réutilisent. pytest lit ce
fichier tout seul : un test qui veut une fixture la demande simplement en paramètre, par
son nom (par exemple `def test_…(modele):`), et pytest la lui fournit.

`scope="session"` : la fixture est préparée une seule fois pour toute la séance de tests
(le modèle n'est pas rechargé à chaque test).
"""

import pytest

from api.contrat import CONTRAT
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
