"""Tests d'INTÉGRATION de l'API : de vraies requêtes, comme le logiciel de Crédit Express.

Le client de test (fixture `client`, dans conftest.py) envoie chaque requête à l'API en
mémoire : la requête traverse toute la chaîne (contrôle d'entrée, modèle, réponse ou erreur).
Les demandes utilisées sont les exemples FICTIFS du règlement, présents dans le dépôt.
"""

import json
import uuid

import pytest


def envoyer(client, demande: dict):
    """Envoie une demande à POST /predict.

    Le corps est écrit avec `json.dumps`, qui accepte d'écrire NaN et Infinity (hors de la
    norme JSON), exactement comme pourrait le faire un logiciel client écrit en Python.
    """
    return client.post("/predict", content=json.dumps(demande), headers={"Content-Type": "application/json"})


def champs_et_types(reponse) -> list[tuple[str, str]]:
    """Les erreurs d'une réponse 422, réduites à (champ, type) : les deux informations
    stables qu'un logiciel client exploite."""
    return [(erreur["champ"], erreur["type"]) for erreur in reponse.json()["detail"]]


@pytest.fixture
def demande_valide(exemples) -> dict:
    """Une COPIE de l'exemple « accordé », que chaque test peut modifier librement sans
    gêner les autres (un test ne doit jamais dépendre d'un autre)."""
    return dict(exemples["accorde"]["demande"])


# ── I1. Santé ───────────────────────────────────────────────────────────────

def test_sante_repond_avec_la_version_du_modele(client):
    """Prouve que l'API répond et dit quel modèle tourne.
    Risque couvert : après un déploiement, ne pas savoir quel modèle est en service."""
    reponse = client.get("/health")
    assert reponse.status_code == 200
    assert reponse.json() == {"statut": "ok", "version_modele": "scoring-credit v1"}


# ── I2. Non-régression des scores, de bout en bout ─────────────────────────

@pytest.mark.parametrize("cle", ["accorde", "refuse"])
def test_prediction_des_exemples(client, exemples, cle):
    """Prouve que l'API, par une vraie requête, redonne exactement le score enregistré de
    chaque exemple, avec la bonne décision, le seuil, la version et un identifiant valide.
    Risque couvert : un changement de score passé inaperçu, ou une réponse incomplète."""
    exemple = exemples[cle]
    reponse = envoyer(client, exemple["demande"])
    assert reponse.status_code == 200
    corps = reponse.json()
    assert corps["score_risque"] == exemple["probabilite_attendue"]
    assert corps["decision"] == exemple["decision_attendue"]
    assert corps["seuil"] == 0.51
    assert corps["version_modele"] == "scoring-credit v1"
    uuid.UUID(corps["identifiant_requete"])   # échoue si ce n'est pas un identifiant valide


def test_identifiant_different_a_chaque_requete(client, demande_valide):
    """Prouve que chaque réponse a son propre identifiant.
    Risque couvert : deux réponses impossibles à distinguer dans les journaux (étape 3)."""
    identifiants = {envoyer(client, demande_valide).json()["identifiant_requete"] for _ in range(3)}
    assert len(identifiants) == 3


# ── I3. Les trois cas critiques exigés par l'énoncé ────────────────────────

def test_cas_critique_champ_obligatoire_manquant(client, demande_valide):
    """Énoncé : « des entrées avec des données manquantes pour des champs obligatoires »."""
    del demande_valide["AMT_CREDIT"]
    reponse = envoyer(client, demande_valide)
    assert reponse.status_code == 422
    assert champs_et_types(reponse) == [("AMT_CREDIT", "missing")]


def test_cas_critique_valeurs_hors_plage(client, exemples):
    """Énoncé : « un âge de -5 ans ou un revenu de 0 ». C'est l'exemple « invalide » du
    règlement : les DEUX erreurs doivent être signalées, et elles seules."""
    reponse = envoyer(client, exemples["invalide"]["demande"])
    assert reponse.status_code == 422
    assert champs_et_types(reponse) == [
        ("AMT_INCOME_TOTAL", "greater_than"),
        ("DAYS_BIRTH", "less_than_equal"),
    ]


def test_cas_critique_type_incorrect(client, demande_valide):
    """Énoncé : « du texte là où un chiffre est attendu »."""
    demande_valide["AMT_INCOME_TOTAL"] = "beaucoup"
    reponse = envoyer(client, demande_valide)
    assert reponse.status_code == 422
    assert champs_et_types(reponse) == [("AMT_INCOME_TOTAL", "float_parsing")]


# ── I4. Nos autres refus, un cas par décision ──────────────────────────────

@pytest.mark.parametrize(
    ("champ", "valeur", "type_attendu"),
    [
        pytest.param("DAYS_BIRTH", -6574, "less_than_equal", id="veille-des-18-ans"),
        pytest.param("CNT_CHILDREN", 1.5, "int_from_float", id="1,5-enfant"),
        pytest.param("EXT_SOURCE_2", float("nan"), "finite_number", id="NaN"),
        pytest.param("AMT_CREDIT", float("inf"), "finite_number", id="Infinity"),
        pytest.param("AMT_CREDT", 1, "extra_forbidden", id="cle-inconnue"),
        pytest.param("NAME_CONTRACT_TYPE", "Cash Loans", "literal_error", id="modalite-inconnue"),
        pytest.param("AMT_CREDIT", None, "float_type", id="null-interdit"),
    ],
)
def test_refus_decides_ensemble(client, demande_valide, champ, valeur, type_attendu):
    """Prouve que chaque règle décidée pour le contrat d'entrée est appliquée : une demande
    qui l'enfreint est refusée (422), sur ce seul champ, avec le bon type d'erreur.
    Risque couvert : une règle qui ne serait plus appliquée, ou une erreur du client
    transformée en panne de notre côté (500)."""
    demande_valide[champ] = valeur
    reponse = envoyer(client, demande_valide)
    assert reponse.status_code == 422
    assert champs_et_types(reponse) == [(champ, type_attendu)]


# ── I5. Cas acceptés aux limites ───────────────────────────────────────────

@pytest.mark.parametrize(
    ("champ", "valeur"),
    [
        pytest.param("DAYS_BIRTH", -6575, id="18-ans-pile"),
        pytest.param("EXT_SOURCE_2", None, id="null-autorise-decimal"),
        pytest.param("NAME_TYPE_SUITE", None, id="null-autorise-categorie"),
        pytest.param("CNT_CHILDREN", 2.0, id="2.0-enfants"),
        pytest.param("FLAG_EMP_PHONE", True, id="vrai-dans-un-indicateur"),
    ],
)
def test_cas_acceptes_aux_limites(client, demande_valide, champ, valeur):
    """Prouve qu'une valeur à la limite de ce qui est permis est acceptée.
    Risque couvert : une règle trop sévère, qui refuserait un client légitime."""
    demande_valide[champ] = valeur
    assert envoyer(client, demande_valide).status_code == 200


def test_nombre_ecrit_en_texte_donne_le_meme_score(client, demande_valide):
    """Prouve que la conversion souple (« 147150.0 » → 147150.0) ne change pas le score.
    Risque couvert : une conversion qui altérerait la valeur."""
    score_nombre = envoyer(client, demande_valide).json()["score_risque"]
    demande_valide["AMT_INCOME_TOTAL"] = str(demande_valide["AMT_INCOME_TOTAL"])
    reponse = envoyer(client, demande_valide)
    assert reponse.status_code == 200
    assert reponse.json()["score_risque"] == score_nombre
