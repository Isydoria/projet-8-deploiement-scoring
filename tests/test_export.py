"""Tests de l'export des données de production (scripts/exporter_production.py).

- Un test UNITAIRE (partout) : la mise en forme d'une ligne de la table en tableau.
- Un test d'INTÉGRATION sur un vrai PostgreSQL (comme tests/test_stockage_postgres.py) : une
  requête écrite par le stockage de l'API est relue par l'export à l'identique. Il ne tourne
  qu'avec une base d'essai locale (URL_POSTGRES_ESSAIS), et il est obligatoire dans le
  pipeline sous Linux (EXIGER_POSTGRES).
"""

import json
import math
import os
import uuid
from datetime import UTC, datetime

import psycopg
import pytest

from api.stockage import Stockage
from scripts.exporter_production import COLONNES_TABLE, aplatir, lire_table

URL = os.environ.get("URL_POSTGRES_ESSAIS")


def ligne_table(exemples, statut: int) -> tuple:
    """Une ligne telle que la table la renvoie, pour une prédiction (200) ou un refus (422)."""
    valeurs = {
        "identifiant_requete": uuid.uuid4(), "horodatage": datetime.now(UTC), "statut": statut,
        "latence_ms": 18.4, "inference_ms": 2.1 if statut == 200 else None,
        "score_risque": 0.325986385345459 if statut == 200 else None,
        "decision": "accorde" if statut == 200 else None,
        "version_modele": "scoring-credit v1", "version_code": "essai",
        "entrees": exemples["accorde"]["demande"] if statut == 200 else None,
        "erreurs": None if statut == 200 else [{"champ": "AMT_INCOME_TOTAL", "type": "greater_than"}],
    }
    return tuple(valeurs[c] for c in COLONNES_TABLE)


# ── E1. Mise en forme ──────────────────────────────────────────────────────

def test_aplatir_une_colonne_par_variable(exemples):
    """Prouve que chaque requête devient une ligne avec une colonne par variable reçue (535),
    comme dans le jeu de référence ; qu'un refus a ses 535 colonnes vides et ses erreurs en
    texte JSON ; et que les valeurs sont inchangées.
    Risque couvert : une analyse de dérive qui comparerait des colonnes mal alignées."""
    tableau = aplatir([ligne_table(exemples, 200), ligne_table(exemples, 422)])
    demande = exemples["accorde"]["demande"]
    assert len(tableau) == 2
    assert set(demande) <= set(tableau.columns) and "entrees" not in tableau.columns
    prediction, refus = tableau.iloc[0], tableau.iloc[1]
    for nom, valeur in demande.items():
        if valeur is None:
            assert prediction[nom] is None or (isinstance(prediction[nom], float) and math.isnan(prediction[nom]))
        else:
            assert prediction[nom] == valeur
    assert refus[list(demande)].isna().all()
    assert json.loads(refus["erreurs"]) == [{"champ": "AMT_INCOME_TOTAL", "type": "greater_than"}]
    assert isinstance(prediction["identifiant_requete"], str)


# ── E2. Aller-retour réel : stockage de l'API → base → export ──────────────

@pytest.mark.skipif(not URL and not os.environ.get("EXIGER_POSTGRES"),
                    reason="URL_POSTGRES_ESSAIS absente : pas de PostgreSQL d'essai sur cette machine")
def test_export_relit_a_l_identique_ce_que_l_api_a_ecrit(exemples):
    """Prouve qu'une prédiction écrite par le stockage de l'API est relue par l'export avec le même
    identifiant, le même score au dernier chiffre et les mêmes entrées.
    Risque couvert : une analyse de dérive faite sur des données déformées par l'export."""
    assert URL, "EXIGER_POSTGRES est défini, mais URL_POSTGRES_ESSAIS est absente"
    hote = psycopg.conninfo.conninfo_to_dict(URL).get("host")
    assert hote in ("127.0.0.1", "localhost"), f"refus : {hote} n'est pas une base locale"
    with psycopg.connect(URL, autocommit=True) as connexion:
        connexion.execute("DROP TABLE IF EXISTS predictions")

    stockage = Stockage(URL)
    stockage.ouvrir()
    ligne = dict(zip(COLONNES_TABLE, ligne_table(exemples, 200)))
    ligne["identifiant_requete"] = str(ligne["identifiant_requete"])
    stockage.enregistrer(ligne)
    stockage.fermer()

    (relu,) = aplatir(lire_table(URL)).to_dict("records")
    assert relu["identifiant_requete"] == ligne["identifiant_requete"]
    assert relu["score_risque"] == 0.325986385345459
    demande = exemples["accorde"]["demande"]
    assert {n: relu[n] for n in demande if demande[n] is not None} == {n: v for n, v in demande.items() if v is not None}
