"""Le stockage des données de production : une ligne par requête, dans PostgreSQL.

Rôle de ce fichier (un fichier par rôle dans api/) :
- préparer les connexions à la base au démarrage, puis les réutiliser ;
- créer la table si elle n'existe pas, et effacer les lignes trop anciennes ;
- écrire une ligne par requête (entrées, sorties, temps, statut, versions) ;
- dire dans quel état est le stockage, pour la route /health.

Comme api/modele.py, il ne connaît ni le réseau ni FastAPI : on peut le tester seul.

Trois règles de conception, décidées pour le projet :
1. L'adresse de la base (variable DATABASE_URL) est un SECRET : elle contient le mot de
   passe. Elle n'est jamais écrite dans le code ni dans un journal.
2. Sans DATABASE_URL (sur un poste, dans les tests, dans le pipeline), le stockage est
   simplement DÉSACTIVÉ : l'API fonctionne normalement.
3. Une panne de la base ne doit JAMAIS empêcher une prédiction : toute erreur d'écriture
   est attrapée, et la ligne complète est écrite dans le journal à la place, pour ne pas
   la perdre (Render garde ce journal 7 jours).
"""

import json
import logging
import os

from psycopg.types.json import Jsonb
from psycopg_pool import ConnectionPool

journal = logging.getLogger("api.stockage")

# Nom de la variable d'environnement qui contient l'adresse de la base de PRODUCTION.
# Les tests utilisent volontairement un AUTRE nom (URL_POSTGRES_ESSAIS) : ainsi, ils ne
# peuvent jamais écrire dans la base de production par erreur.
VARIABLE_URL = "DATABASE_URL"

# Durée de conservation des lignes (RGPD : une durée définie et justifiée).
# 90 jours : un trimestre d'historique, assez pour comparer des périodes et suivre la dérive.
DUREE_CONSERVATION_JOURS = 90

# Délai maximal pour obtenir une connexion, en secondes. Chez Neon, la base s'endort après
# 5 minutes sans requête ; son réveil prend environ une seconde. 10 s laissent de la marge
# sans bloquer longtemps le démarrage de l'API si la base est vraiment indisponible.
DELAI_CONNEXION_S = 10.0

# États possibles, affichés par /health (champ « stockage ») :
DESACTIVE = "desactive"  # aucune base configurée : c'est normal hors production
ACTIF = "actif"          # la base répond : la dernière opération a réussi
EN_ECHEC = "en_echec"    # la dernière opération a échoué : des lignes manquent dans la base

# La table : une ligne par requête reçue sur /predict, quelle que soit la réponse.
#   - identifiant_requete : le même que celui renvoyé au client, pour relier les deux ;
#   - horodatage          : l'heure d'arrivée de la requête (UTC) ;
#   - statut              : le code HTTP renvoyé (200, 422, 500) → taux d'erreur ;
#   - latence_ms          : la durée de toute la requête, vue par le serveur ;
#   - inference_ms        : la durée du calcul par le modèle (vide si le modèle n'a pas tourné) ;
#   - score_risque, decision : les sorties du modèle (vides en cas d'erreur) ;
#   - version_modele, version_code : quelles versions ont répondu ;
#   - entrees             : les 535 variables reçues, en JSON (requêtes valides seulement) ;
#   - erreurs             : pour une requête refusée (422), les champs en cause et la règle
#                           non respectée, SANS les valeurs reçues (minimisation, RGPD).
# Le type `jsonb` range le JSON sous une forme compressée et interrogeable : une demande de
# 535 variables y occupe environ 6 Ko, contre 20 Ko en texte.
CREATION_TABLE = """
CREATE TABLE IF NOT EXISTS predictions (
    identifiant_requete uuid PRIMARY KEY,
    horodatage          timestamptz NOT NULL,
    statut              smallint NOT NULL,
    latence_ms          double precision NOT NULL,
    inference_ms        double precision,
    score_risque        double precision,
    decision            text,
    version_modele      text,
    version_code        text,
    entrees             jsonb,
    erreurs             jsonb
);
CREATE INDEX IF NOT EXISTS predictions_horodatage ON predictions (horodatage);
"""
# L'index sur l'horodatage accélère les deux usages qui filtrent par date : l'effacement
# des lignes anciennes, et l'analyse par période (dérive d'une semaine à l'autre…).

EFFACEMENT = "DELETE FROM predictions WHERE horodatage < now() - make_interval(days => %s)"

# Colonnes écrites, dans l'ordre de la requête d'insertion.
COLONNES = (
    "identifiant_requete", "horodatage", "statut", "latence_ms", "inference_ms",
    "score_risque", "decision", "version_modele", "version_code", "entrees", "erreurs",
)
# Colonnes au format JSON : psycopg doit savoir qu'il faut les envoyer en `jsonb`.
COLONNES_JSON = {"entrees", "erreurs"}

INSERTION = (
    f"INSERT INTO predictions ({', '.join(COLONNES)}) "
    f"VALUES ({', '.join(f'%({c})s' for c in COLONNES)})"
)


class Stockage:
    """L'accès à la base des données de production.

    Dans l'API, un seul objet est créé, au démarrage, comme pour le modèle. Ses connexions
    sont préparées une fois (méthode `ouvrir`), puis réutilisées par toutes les requêtes.
    """

    def __init__(self, url: str | None, fabrique_pool=ConnectionPool) -> None:
        # `fabrique_pool` permet aux tests de remplacer la vraie base par une fausse.
        self._url = url or None
        self._fabrique_pool = fabrique_pool
        self._pool = None
        self._table_prete = False
        self._etat = ACTIF if self._url else DESACTIVE

    @classmethod
    def depuis_environnement(cls) -> "Stockage":
        """Le stockage configuré par la variable DATABASE_URL (désactivé si elle est absente)."""
        return cls(os.environ.get(VARIABLE_URL))

    @property
    def etat(self) -> str:
        """`desactive`, `actif` ou `en_echec` : ce que /health affiche."""
        return self._etat

    def ouvrir(self) -> None:
        """Au démarrage de l'API : prépare les connexions, crée la table, efface l'ancien.

        Ne lève jamais d'exception : si la base ne répond pas, l'API démarre quand même,
        le stockage passe « en_echec », et la création de la table sera retentée à la
        première écriture.
        """
        if self._url is None:
            journal.info("Stockage désactivé : aucune base configurée (%s absente).", VARIABLE_URL)
            return
        self._pool = self._fabrique_pool(
            self._url,
            min_size=1,
            max_size=2,
            open=False,
            # autocommit : chaque instruction est enregistrée aussitôt, sans transaction à valider.
            kwargs={"autocommit": True},
            # check : avant de prêter une connexion, le gestionnaire vérifie qu'elle est
            # encore vivante. Indispensable avec Neon : quand la base s'endort, elle ferme
            # les connexions ouvertes, et la première écriture suivante échouerait.
            check=ConnectionPool.check_connection,
            name="stockage",
        )
        # wait=False : le gestionnaire ouvre ses connexions en arrière-plan, sans bloquer.
        self._pool.open(wait=False)
        try:
            self._preparer_table()
            with self._pool.connection(timeout=DELAI_CONNEXION_S) as connexion:
                effacees = connexion.execute(EFFACEMENT, (DUREE_CONSERVATION_JOURS,)).rowcount
            self._etat = ACTIF
            journal.info(
                "Stockage prêt : table « predictions » vérifiée, %d ligne(s) de plus de %d jours effacée(s).",
                effacees, DUREE_CONSERVATION_JOURS,
            )
        except Exception as erreur:  # noqa: BLE001 — aucune erreur de la base ne doit arrêter l'API
            self._etat = EN_ECHEC
            journal.error("Stockage indisponible au démarrage (%s) : %s", type(erreur).__name__, erreur)

    def enregistrer(self, ligne: dict) -> None:
        """Écrit une ligne dans la table. Appelée APRÈS l'envoi de la réponse au client.

        Ne lève jamais d'exception : en cas d'échec, la ligne complète est écrite dans le
        journal, et l'état passe « en_echec ». Une écriture réussie le repasse « actif ».
        """
        if self._url is None:
            return
        try:
            self._preparer_table()  # au cas où la base était indisponible au démarrage
            valeurs = {c: ligne.get(c) for c in COLONNES}
            for c in COLONNES_JSON:
                if valeurs[c] is not None:
                    valeurs[c] = Jsonb(valeurs[c])
            with self._pool.connection(timeout=DELAI_CONNEXION_S) as connexion:
                connexion.execute(INSERTION, valeurs)
            self._etat = ACTIF
        except Exception as erreur:  # noqa: BLE001 — la surveillance ne doit jamais casser le service
            self._etat = EN_ECHEC
            # La ligne complète va dans le journal : elle n'est pas perdue (7 jours chez Render).
            journal.error(
                "Écriture en base impossible (%s) : %s — ligne non enregistrée : %s",
                type(erreur).__name__, erreur, json.dumps(ligne, default=str, ensure_ascii=False),
            )

    def fermer(self) -> None:
        """À l'arrêt de l'API : ferme proprement les connexions."""
        if self._pool is not None:
            self._pool.close()
            self._pool = None

    def _preparer_table(self) -> None:
        """Crée la table et son index s'ils n'existent pas (une seule fois par démarrage)."""
        if self._table_prete:
            return
        with self._pool.connection(timeout=DELAI_CONNEXION_S) as connexion:
            connexion.execute(CREATION_TABLE)
        self._table_prete = True
