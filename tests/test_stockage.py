"""Tests UNITAIRES du stockage (api/stockage.py), avec une FAUSSE base.

Ces tests tournent partout (Linux, Windows, macOS), sans PostgreSQL : on remplace le
gestionnaire de connexions par une imitation qui enregistre les instructions SQL reçues,
et qu'on peut faire tomber en panne à volonté. Ils vérifient la LOGIQUE du module :
désactivation, états, et surtout qu'une panne de la base ne casse jamais rien.

Le VRAI SQL, lui, est vérifié contre un vrai PostgreSQL dans tests/test_stockage_postgres.py.
Chaque test indique ce qu'il prouve et le risque qu'il couvre.
"""

import json
import logging
from contextlib import contextmanager

import pytest
from psycopg import OperationalError
from psycopg.types.json import Jsonb

from api.stockage import (
    ACTIF, DELAI_CONNEXION_S, DELAI_ECRITURE_S, DESACTIVE, EN_ECHEC, PAUSE_APRES_ECHEC_S, VARIABLE_URL, Stockage,
)

URL_FACTICE = "postgresql://utilisateur:motdepasse@base-factice/scoring"


class FausseConnexion:
    """Imite une connexion psycopg : note chaque instruction reçue."""

    def __init__(self, pool: "FauxPool") -> None:
        self.pool = pool

    def execute(self, sql: str, parametres=None):
        if self.pool.en_panne:
            raise OperationalError("connexion refusée (panne simulée)")
        self.pool.instructions.append((sql, parametres))

        class Resultat:
            rowcount = 0

        return Resultat()


class FauxPool:
    """Imite le gestionnaire de connexions (psycopg_pool.ConnectionPool)."""

    def __init__(self, url, **reglages) -> None:
        self.url = url
        self.reglages = reglages
        self.instructions: list = []
        self.delais: list = []  # le délai d'attente demandé à chaque prise de connexion
        self.en_panne = False
        self.ouvert = False

    def open(self, wait: bool = False, timeout: float = 30.0) -> None:
        self.ouvert = True

    @contextmanager
    def connection(self, timeout=None):
        self.delais.append(timeout)
        yield FausseConnexion(self)

    def close(self, timeout: float = 5.0) -> None:
        self.ouvert = False


class FausseHorloge:
    """Une horloge qu'on avance à la main : le test n'attend pas 30 vraies secondes."""

    def __init__(self) -> None:
        self.maintenant = 1000.0

    def __call__(self) -> float:
        return self.maintenant


def stockage_factice(en_panne: bool = False, horloge=None) -> tuple[Stockage, list]:
    """Un stockage branché sur une fausse base. Renvoie aussi la liste des pools créés,
    pour que le test puisse regarder ce que la base a reçu."""
    pools: list[FauxPool] = []

    def fabrique(url, **reglages):
        pool = FauxPool(url, **reglages)
        pool.en_panne = en_panne
        pools.append(pool)
        return pool

    return Stockage(URL_FACTICE, fabrique_pool=fabrique, horloge=horloge or FausseHorloge()), pools


def ligne_prediction() -> dict:
    return {
        "identifiant_requete": "bb84df8b-9b36-40f8-a40e-4ef4f372df86",
        "horodatage": "2026-12-23T09:14:02+00:00",
        "statut": 200,
        "latence_ms": 18.4,
        "inference_ms": 2.1,
        "score_risque": 0.325986385345459,
        "decision": "accorde",
        "version_modele": "scoring-credit v1",
        "version_code": "b135fb1",
        "entrees": {"AMT_INCOME_TOTAL": 202500.0, "DAYS_BIRTH": -12005},
    }


# ── S1. Sans base configurée : désactivé, sans effet ───────────────────────

def test_sans_url_le_stockage_est_desactive(monkeypatch):
    """Prouve que sans DATABASE_URL, le stockage est désactivé et ne fait rien.
    Risque couvert : une API qui planterait en local, dans les tests ou dans le pipeline,
    faute de base de données."""
    monkeypatch.delenv(VARIABLE_URL, raising=False)
    stockage = Stockage.depuis_environnement()
    stockage.ouvrir()
    stockage.enregistrer(ligne_prediction())  # ne doit rien faire, ni lever d'erreur
    stockage.fermer()
    assert stockage.etat == DESACTIVE


def test_url_lue_dans_la_variable_d_environnement(monkeypatch):
    """Prouve que l'adresse est bien lue dans DATABASE_URL (et nulle part ailleurs)."""
    monkeypatch.setenv(VARIABLE_URL, URL_FACTICE)
    assert Stockage.depuis_environnement().etat == ACTIF


# ── S2. Ouverture : table créée, lignes anciennes effacées ─────────────────

def test_ouverture_cree_la_table_et_efface_au_dela_de_90_jours():
    """Prouve qu'au démarrage, la table est créée si besoin, puis que les lignes de plus
    de 90 jours sont effacées.
    Risque couvert : une base qui grossit sans fin, et une conservation contraire au RGPD."""
    stockage, pools = stockage_factice()
    stockage.ouvrir()
    sql = [s for s, _ in pools[0].instructions]
    assert "CREATE TABLE IF NOT EXISTS predictions" in sql[0]
    assert sql[1].startswith("DELETE FROM predictions")
    assert pools[0].instructions[1][1] == (90,)
    assert stockage.etat == ACTIF


def test_connexions_verifiees_avant_usage():
    """Prouve que le gestionnaire vérifie chaque connexion avant de la prêter, et travaille
    sans transaction à valider.
    Risque couvert : chez Neon, la base qui s'endort ferme les connexions ; sans cette
    vérification, la première écriture après chaque réveil échouerait."""
    stockage, pools = stockage_factice()
    stockage.ouvrir()
    assert pools[0].reglages["check"] is not None
    assert pools[0].reglages["kwargs"] == {"autocommit": True}
    assert pools[0].reglages["max_size"] == 2


# ── S3. Écriture d'une ligne ───────────────────────────────────────────────

def test_ecriture_d_une_prediction():
    """Prouve qu'une ligne est insérée avec toutes ses colonnes, les entrées au format JSON,
    et qu'une colonne absente de la ligne est envoyée vide.
    Risque couvert : des données de production incomplètes, inutilisables pour la dérive."""
    stockage, pools = stockage_factice()
    stockage.ouvrir()
    stockage.enregistrer(ligne_prediction())
    sql, valeurs = pools[0].instructions[-1]
    assert sql.startswith("INSERT INTO predictions")
    assert valeurs["score_risque"] == 0.325986385345459
    assert valeurs["statut"] == 200
    assert isinstance(valeurs["entrees"], Jsonb)
    assert valeurs["entrees"].obj == {"AMT_INCOME_TOTAL": 202500.0, "DAYS_BIRTH": -12005}
    assert valeurs["erreurs"] is None  # absente de la ligne : envoyée vide
    assert stockage.etat == ACTIF


# ── S4. Base indisponible au démarrage ─────────────────────────────────────

def test_base_indisponible_au_demarrage_ne_bloque_pas_l_api(caplog):
    """Prouve que si la base ne répond pas au démarrage, aucune erreur ne remonte : l'API
    démarre, et le stockage passe « en_echec ».
    Risque couvert : une panne de la base qui empêcherait l'API de démarrer."""
    stockage, _ = stockage_factice(en_panne=True)
    with caplog.at_level(logging.ERROR, logger="api.stockage"):
        stockage.ouvrir()  # ne doit pas lever d'exception
    assert stockage.etat == EN_ECHEC
    assert "Stockage indisponible au démarrage" in caplog.text


# ── S5. Écriture impossible : rien ne casse, rien n'est perdu ──────────────

def test_ecriture_impossible_ligne_gardee_dans_le_journal(caplog):
    """Prouve qu'une écriture impossible ne lève aucune erreur, passe le stockage
    « en_echec », et écrit la ligne COMPLÈTE dans le journal.
    Risque couvert : une panne de la base qui casserait le service, ou qui ferait perdre
    les données sans laisser de trace."""
    stockage, pools = stockage_factice()
    stockage.ouvrir()
    pools[0].en_panne = True
    with caplog.at_level(logging.ERROR, logger="api.stockage"):
        stockage.enregistrer(ligne_prediction())  # ne doit pas lever d'exception
    assert stockage.etat == EN_ECHEC
    assert "Écriture en base impossible (OperationalError)" in caplog.text
    # La ligne complète est dans le journal, relisible en JSON.
    ligne_journal = caplog.text.split("ligne non enregistrée : ", 1)[1].strip()
    assert json.loads(ligne_journal) == ligne_prediction()


def test_adresse_de_la_base_jamais_dans_le_journal(caplog):
    """Prouve que l'adresse de la base, qui contient le mot de passe, n'apparaît jamais
    dans le journal, même quand tout échoue.
    Risque couvert : un secret qui fuirait dans les journaux de Render."""
    stockage, pools = stockage_factice(en_panne=True)
    with caplog.at_level(logging.INFO, logger="api.stockage"):
        stockage.ouvrir()
        stockage.enregistrer(ligne_prediction())
    assert "motdepasse" not in caplog.text
    assert URL_FACTICE not in caplog.text


# ── S6. Retour à la normale ────────────────────────────────────────────────

def test_retour_a_actif_apres_une_panne_et_table_creee_a_ce_moment():
    """Prouve qu'après une panne au démarrage, la première écriture réussie (une fois la
    pause du disjoncteur passée) crée la table puis repasse le stockage « actif ».
    Risque couvert : un stockage bloqué en échec pour toujours après une panne passagère,
    ou des écritures dans une table qui n'existe pas encore."""
    horloge = FausseHorloge()
    stockage, pools = stockage_factice(en_panne=True, horloge=horloge)
    stockage.ouvrir()
    assert stockage.etat == EN_ECHEC
    pools[0].en_panne = False  # la base revient…
    horloge.maintenant += PAUSE_APRES_ECHEC_S + 1  # …et la pause du disjoncteur est passée
    stockage.enregistrer(ligne_prediction())
    sql = [s for s, _ in pools[0].instructions]
    assert "CREATE TABLE IF NOT EXISTS predictions" in sql[0]
    assert sql[1].startswith("INSERT INTO predictions")
    assert stockage.etat == ACTIF


# ── S7. Arrêt ──────────────────────────────────────────────────────────────

def test_fermeture_ferme_les_connexions():
    """Prouve qu'à l'arrêt de l'API, les connexions sont fermées proprement.
    Risque couvert : des connexions laissées ouvertes, qui occupent la base."""
    stockage, pools = stockage_factice()
    stockage.ouvrir()
    assert pools[0].ouvert
    stockage.fermer()
    assert not pools[0].ouvert
    stockage.fermer()  # une seconde fermeture ne doit rien casser


@pytest.mark.parametrize("vide", ["", None])
def test_adresse_vide_equivaut_a_desactive(vide):
    """Prouve qu'une variable DATABASE_URL définie mais vide désactive le stockage, au
    lieu de tenter une connexion vers nulle part."""
    assert Stockage(vide).etat == DESACTIVE


# ── S8. Le disjoncteur et l'attente courte ─────────────────────────────────

def test_disjoncteur_aucune_tentative_pendant_30_s_apres_un_echec(caplog):
    """Prouve qu'après un échec, aucune écriture n'est tentée pendant 30 s : la ligne va
    directement dans le journal. Passé ce délai, on réessaie, et une réussite repasse
    l'état « actif ».
    Risque couvert : une base en panne qui occuperait un fil du serveur à chaque requête,
    jusqu'à faire attendre les prédictions elles-mêmes (constaté en essai : 10 s par écriture)."""
    horloge = FausseHorloge()
    stockage, pools = stockage_factice(horloge=horloge)
    stockage.ouvrir()
    pools[0].en_panne = True
    stockage.enregistrer(ligne_prediction())          # échec : le disjoncteur s'ouvre
    assert stockage.etat == EN_ECHEC
    tentatives = len(pools[0].delais)

    horloge.maintenant += PAUSE_APRES_ECHEC_S - 1     # 29 s plus tard : toujours en pause
    with caplog.at_level(logging.WARNING, logger="api.stockage"):
        stockage.enregistrer(ligne_prediction())
    assert len(pools[0].delais) == tentatives          # aucune tentative auprès de la base
    assert "Stockage en pause après un échec — ligne non enregistrée" in caplog.text
    assert ligne_prediction()["identifiant_requete"] in caplog.text  # la ligne est gardée

    pools[0].en_panne = False                          # la base revient
    horloge.maintenant += 2                            # 31 s après l'échec : on réessaie
    stockage.enregistrer(ligne_prediction())
    assert len(pools[0].delais) > tentatives
    assert pools[0].instructions[-1][0].startswith("INSERT INTO predictions")
    assert stockage.etat == ACTIF


def test_attente_courte_pour_les_ecritures_longue_au_demarrage():
    """Prouve que l'écriture n'attend la base que 3 s, contre 10 s au démarrage (le temps
    que Neon se réveille).
    Risque couvert : de longues attentes répétées à chaque requête quand la base répond mal."""
    stockage, pools = stockage_factice()
    stockage.ouvrir()
    assert set(pools[0].delais) == {DELAI_CONNEXION_S}
    pools[0].delais.clear()
    stockage.enregistrer(ligne_prediction())
    assert pools[0].delais == [DELAI_ECRITURE_S]
    assert (DELAI_ECRITURE_S, DELAI_CONNEXION_S) == (3.0, 10.0)
