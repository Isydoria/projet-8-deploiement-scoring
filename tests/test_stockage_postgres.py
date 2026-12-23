"""Tests d'INTÉGRATION du stockage contre un VRAI PostgreSQL (même version que Neon : 18).

Ils exécutent réellement le SQL du module : création de la table, insertion, effacement
des lignes anciennes. Ils ne tournent que si la variable URL_POSTGRES_ESSAIS est définie :
- dans le pipeline, sur la machine Linux, où un PostgreSQL d'essai est démarré ;
- sur un poste, après avoir lancé le conteneur décrit dans le README.
Ailleurs, ils sont sautés (« skipped ») : les tests unitaires de test_stockage.py, avec
une fausse base, couvrent alors la logique du module.

Sécurité : ces tests EFFACENT la table à chaque essai. Ils refusent donc de tourner sur une
autre base qu'une base locale (127.0.0.1 ou localhost), pour ne jamais toucher à la base
de production, même par erreur.
"""

import os
import uuid
from datetime import UTC, datetime, timedelta

import psycopg
import pytest

from api.stockage import ACTIF, Stockage

URL = os.environ.get("URL_POSTGRES_ESSAIS")

# Dans le pipeline, sur Linux, EXIGER_POSTGRES interdit de sauter ces tests : si la base
# d'essai manquait, ils ÉCHOUERAIENT, au lieu de disparaître en silence des résultats (un
# « 5 skipped » passe facilement inaperçu dans un pipeline vert).
pytestmark = pytest.mark.skipif(
    not URL and not os.environ.get("EXIGER_POSTGRES"),
    reason="URL_POSTGRES_ESSAIS absente : pas de PostgreSQL d'essai sur cette machine",
)


@pytest.fixture
def base_vide():
    """Une base d'essai locale, sans table « predictions » : chaque test part de zéro."""
    assert URL, "EXIGER_POSTGRES est défini, mais URL_POSTGRES_ESSAIS est absente"
    hote = psycopg.conninfo.conninfo_to_dict(URL).get("host")
    assert hote in ("127.0.0.1", "localhost"), f"refus : {hote} n'est pas une base locale"
    with psycopg.connect(URL, autocommit=True) as connexion:
        connexion.execute("DROP TABLE IF EXISTS predictions")
    yield URL


@pytest.fixture
def stockage(base_vide):
    """Le vrai module de stockage, ouvert sur la base d'essai, puis fermé."""
    s = Stockage(base_vide)
    s.ouvrir()
    yield s
    s.fermer()


def lire(sql: str, *parametres):
    with psycopg.connect(URL) as connexion:
        return connexion.execute(sql, parametres).fetchall()


def ligne(**modifications) -> dict:
    base = {
        "identifiant_requete": str(uuid.uuid4()),
        "horodatage": datetime.now(UTC),
        "statut": 200,
        "latence_ms": 18.4,
        "inference_ms": 2.1,
        "score_risque": 0.325986385345459,
        "decision": "accorde",
        "version_modele": "scoring-credit v1",
        "version_code": "essai",
        "entrees": {"AMT_INCOME_TOTAL": 202500.0, "DAYS_BIRTH": -12005, "EXT_SOURCE_1": None},
    }
    return base | modifications


# ── P1. La table créée a la forme attendue ─────────────────────────────────

def test_table_creee_avec_les_bonnes_colonnes(stockage):
    """Prouve que le SQL de création s'exécute sur un vrai PostgreSQL, avec les types attendus.
    Risque couvert : un SQL valide dans le code mais refusé par la base en production."""
    colonnes = dict(lire(
        "SELECT column_name, data_type FROM information_schema.columns WHERE table_name = 'predictions'"
    ))
    assert colonnes == {
        "identifiant_requete": "uuid",
        "horodatage": "timestamp with time zone",
        "statut": "smallint",
        "latence_ms": "double precision",
        "inference_ms": "double precision",
        "score_risque": "double precision",
        "decision": "text",
        "version_modele": "text",
        "version_code": "text",
        "entrees": "jsonb",
        "erreurs": "jsonb",
    }
    assert stockage.etat == ACTIF


# ── P2. Une prédiction est relue à l'identique ─────────────────────────────

def test_prediction_relue_a_l_identique(stockage):
    """Prouve qu'une prédiction écrite est relue telle quelle : score exact au dernier
    chiffre, entrées identiques (y compris une valeur manquante).
    Risque couvert : des données déformées à l'écriture, qui fausseraient l'analyse de dérive."""
    envoyee = ligne()
    stockage.enregistrer(envoyee)
    (score, entrees, statut), = lire(
        "SELECT score_risque, entrees, statut FROM predictions WHERE identifiant_requete = %s",
        envoyee["identifiant_requete"],
    )
    assert score == 0.325986385345459
    assert entrees == envoyee["entrees"]
    assert statut == 200


# ── P3. Une requête refusée (422) ──────────────────────────────────────────

def test_requete_refusee_enregistree_avec_ses_erreurs(stockage):
    """Prouve qu'une requête refusée est enregistrée avec ses erreurs, sans entrées ni score.
    Risque couvert : un taux d'erreur impossible à calculer depuis la base."""
    refusee = ligne(statut=422, inference_ms=None, score_risque=None, decision=None, entrees=None,
                    erreurs=[{"champ": "AMT_INCOME_TOTAL", "type": "greater_than"}])
    stockage.enregistrer(refusee)
    (statut, entrees, erreurs), = lire("SELECT statut, entrees, erreurs FROM predictions")
    assert (statut, entrees) == (422, None)
    assert erreurs == [{"champ": "AMT_INCOME_TOTAL", "type": "greater_than"}]


# ── P4. Effacement au-delà de 90 jours ─────────────────────────────────────

def test_lignes_de_plus_de_90_jours_effacees_au_demarrage(stockage, base_vide):
    """Prouve qu'au démarrage suivant, les lignes de plus de 90 jours sont effacées, et
    celles de moins de 90 jours gardées.
    Risque couvert : une durée de conservation annoncée (RGPD) mais pas appliquée."""
    maintenant = datetime.now(UTC)
    ancienne = ligne(horodatage=maintenant - timedelta(days=91))
    recente = ligne(horodatage=maintenant - timedelta(days=89))
    stockage.enregistrer(ancienne)
    stockage.enregistrer(recente)
    stockage.fermer()

    redemarre = Stockage(base_vide)  # nouveau démarrage de l'API
    redemarre.ouvrir()
    restantes = {r[0] for r in lire("SELECT identifiant_requete::text FROM predictions")}
    redemarre.fermer()
    assert restantes == {recente["identifiant_requete"]}


# ── P5. Redémarrage sur une table existante ────────────────────────────────

def test_redemarrage_ne_touche_pas_aux_donnees(stockage, base_vide):
    """Prouve qu'un redémarrage, alors que la table existe déjà, ne la recrée pas et garde
    les données récentes (« créer si elle n'existe pas »).
    Risque couvert : des données de production effacées à chaque redéploiement."""
    stockage.enregistrer(ligne())
    stockage.fermer()
    redemarre = Stockage(base_vide)
    redemarre.ouvrir()
    redemarre.fermer()
    assert lire("SELECT count(*) FROM predictions") == [(1,)]
