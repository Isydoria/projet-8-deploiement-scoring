"""Tests d'INTÉGRATION de l'API : de vraies requêtes, comme le logiciel de Crédit Express.

Le client de test (fixture `client`, dans conftest.py) envoie chaque requête à l'API en
mémoire : la requête traverse toute la chaîne (contrôle d'entrée, modèle, réponse ou erreur).
Les demandes utilisées sont les exemples FICTIFS du règlement, présents dans le dépôt.
"""

import json
import logging
import uuid

import pytest
from fastapi.testclient import TestClient

from api.main import app
from api.modele import ModeleScoring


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

def test_sante_repond_avec_la_version_du_modele(client, monkeypatch):
    """Prouve que l'API répond et dit quel modèle tourne.
    Risque couvert : après un déploiement, ne pas savoir quel modèle est en service."""
    monkeypatch.delenv("VERSION_CODE", raising=False)
    reponse = client.get("/health")
    assert reponse.status_code == 200
    assert reponse.json() == {"statut": "ok", "version_modele": "scoring-credit v1", "version_code": "inconnue"}


@pytest.mark.parametrize(
    ("valeur", "attendu"),
    [("05a39e3", "05a39e3"), ("", "inconnue")],
    ids=["commit inscrit dans l'image", "variable vide"],
)
def test_sante_annonce_le_commit_du_code(client, monkeypatch, valeur, attendu):
    """Prouve que /health renvoie le commit inscrit dans l'image (VERSION_CODE), et
    « inconnue » si la variable est vide.
    Risque couvert : après un déploiement, croire que la nouvelle version répond alors que
    c'est encore l'ancienne (le pipeline compare ce commit à celui qu'il vient de publier)."""
    monkeypatch.setenv("VERSION_CODE", valeur)
    assert client.get("/health").json()["version_code"] == attendu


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


# ── I6. Forme des erreurs 422 ───────────────────────────────────────────────

def test_champ_manquant_sans_recopie_de_la_demande(client, demande_valide):
    """Prouve qu'un champ manquant est signalé sans recopier la demande (format allégé).
    Risque couvert : des réponses d'erreur de 20 000 caractères, qui recopient les
    535 valeurs du client (comportement par défaut de FastAPI)."""
    del demande_valide["AMT_CREDIT"]
    erreur = envoyer(client, demande_valide).json()["detail"][0]
    assert set(erreur) == {"champ", "type", "message"}   # pas de « valeur_recue »


def test_valeur_recue_renvoyee_pour_le_champ_en_cause(client, demande_valide):
    """Prouve que l'erreur montre la valeur refusée, et seulement elle."""
    demande_valide["AMT_INCOME_TOTAL"] = 0
    erreur = envoyer(client, demande_valide).json()["detail"][0]
    assert erreur["valeur_recue"] == 0


@pytest.mark.parametrize(
    ("valeur", "texte_attendu"),
    [(float("nan"), "NaN"), (float("inf"), "Infinity"), (float("-inf"), "-Infinity")],
)
def test_nan_et_infini_renvoyes_en_texte(client, demande_valide, valeur, texte_attendu):
    """Prouve que NaN et l'infini, qui ne s'écrivent pas en JSON, sont renvoyés en texte.
    Risque couvert : le bogue trouvé par les tests (erreur 422 transformée en 500)."""
    demande_valide["EXT_SOURCE_2"] = valeur
    reponse = envoyer(client, demande_valide)
    assert reponse.status_code == 422
    assert reponse.json()["detail"][0]["valeur_recue"] == texte_attendu


@pytest.mark.parametrize(
    ("valeur", "valeur_recue_attendue"),
    [
        pytest.param([float("nan")], ["NaN"], id="liste"),
        pytest.param({"a": float("inf")}, {"a": "Infinity"}, id="objet"),
    ],
)
def test_nan_dans_une_liste_ou_un_objet(client, demande_valide, valeur, valeur_recue_attendue):
    """Prouve que NaN et l'infini sont aussi convertis quand ils sont À L'INTÉRIEUR d'une
    liste ou d'un objet envoyé à la place d'un nombre. Risque couvert : le même bogue
    (422 transformé en 500), dans un cas plus rare."""
    demande_valide["AMT_CREDIT"] = valeur
    reponse = envoyer(client, demande_valide)
    assert reponse.status_code == 422
    assert reponse.json()["detail"][0]["valeur_recue"] == valeur_recue_attendue


def test_json_mal_forme(client):
    """Prouve qu'un corps illisible est désigné comme tel, et non par un faux nom de champ.
    Risque couvert : « champ : 15 » (la position du caractère fautif), trompeur."""
    reponse = client.post("/predict", content='{"AMT_CREDIT": ', headers={"Content-Type": "application/json"})
    assert reponse.status_code == 422
    erreur = reponse.json()["detail"][0]
    assert erreur["champ"] == "(corps de la requête)"
    assert erreur["type"] == "json_invalid"
    assert "valeur_recue" not in erreur


def test_demande_sans_corps(client):
    """Prouve qu'une demande vide est refusée proprement."""
    reponse = client.post("/predict")
    assert reponse.status_code == 422
    assert champs_et_types(reponse) == [("(corps de la requête)", "missing")]


# ── I7. Erreurs 404, 405 et 500 ─────────────────────────────────────────────

@pytest.mark.parametrize(
    ("methode", "adresse", "code_attendu"),
    [
        pytest.param("GET", "/inconnue", 404, id="adresse-inconnue"),
        pytest.param("GET", "/predict", 405, id="mauvais-verbe"),
    ],
)
def test_erreurs_du_client_en_json(client, methode, adresse, code_attendu):
    """Prouve que toutes les erreurs ont la même forme JSON (clé « detail »)."""
    reponse = client.request(methode, adresse)
    assert reponse.status_code == code_attendu
    assert "detail" in reponse.json()


def test_erreur_interne_500_sans_detail_technique(monkeypatch, caplog, demande_valide):
    """Prouve qu'une erreur inattendue de notre côté donne un 500 en JSON, avec un
    identifiant, SANS aucun détail technique pour le client, et que la trace complète est
    écrite au journal sous le même identifiant.
    Risque couvert : une fuite d'informations internes (sécurité), ou une erreur
    impossible à retrouver dans les journaux.

    On simule une panne du modèle. `raise_server_exceptions=False` : le client de test
    renvoie la réponse 500, comme le ferait un vrai serveur, au lieu de faire remonter
    l'erreur."""
    def panne(self, donnees):
        raise RuntimeError("détail interne confidentiel")

    monkeypatch.setattr(ModeleScoring, "scores", panne)
    with TestClient(app, raise_server_exceptions=False) as client_panne:
        with caplog.at_level(logging.ERROR, logger="uvicorn.error"):
            reponse = envoyer(client_panne, demande_valide)
    assert reponse.status_code == 500
    corps = reponse.json()
    assert corps["detail"] == "Erreur interne du serveur."
    assert "confidentiel" not in reponse.text and "RuntimeError" not in reponse.text
    identifiant = corps["identifiant_requete"]
    uuid.UUID(identifiant)
    # La trace est au journal, sous le même identifiant.
    assert any(identifiant in r.getMessage() and r.exc_info for r in caplog.records)


# ── I8. Chargement unique du modèle (exigence de l'énoncé) ─────────────────

def test_modele_charge_une_seule_fois(monkeypatch):
    """Prouve que le modèle est chargé UNE fois, au démarrage, avant toute demande, puis
    réutilisé : exigence de l'énoncé (« chargez le modèle une seule fois »).
    Risque couvert : un rechargement à chaque demande (lenteur, mémoire)."""
    chargements = []
    charger_original = ModeleScoring.charger.__func__

    def charger_et_compter(cls, *args, **kwargs):
        chargements.append(1)
        return charger_original(cls, *args, **kwargs)

    monkeypatch.setattr(ModeleScoring, "charger", classmethod(charger_et_compter))
    with TestClient(app) as nouveau_client:
        assert len(chargements) == 1            # chargé au démarrage, avant toute demande
        for _ in range(5):
            assert nouveau_client.get("/health").status_code == 200
    assert len(chargements) == 1                # toujours un seul chargement


def test_demarrage_refuse_sans_modele(monkeypatch):
    """Prouve qu'un modèle introuvable empêche l'API de démarrer (« échouer tôt »).
    Risque couvert : une API qui démarrerait et ne découvrirait le problème qu'à la
    première demande d'un client."""
    def introuvable(cls, *args, **kwargs):
        raise FileNotFoundError("modele/modele_xgboost.json introuvable")

    monkeypatch.setattr(ModeleScoring, "charger", classmethod(introuvable))
    with pytest.raises(FileNotFoundError):
        with TestClient(app):
            pass


# ── I9. Documentation (Swagger) ─────────────────────────────────────────────

def test_documentation_de_la_prediction(client):
    """Prouve que la documentation décrit la route de prédiction : les 3 exemples, les
    réponses 200, 422 et 500, les 535 champs obligatoires et l'avertissement sur le score.
    Risque couvert : une documentation qui se dégrade sans qu'on le voie (indicateur A2)."""
    schema = client.get("/openapi.json").json()
    predire = schema["paths"]["/predict"]["post"]
    exemples = predire["requestBody"]["content"]["application/json"]["examples"]
    assert set(exemples) == {"accorde", "refuse", "invalide"}
    assert {"200", "422", "500"} <= set(predire["responses"])
    demande = schema["components"]["schemas"]["Demande"]
    assert len(demande["properties"]) == 535
    assert len(demande["required"]) == 535
    description_score = schema["components"]["schemas"]["ReponsePrediction"]["properties"]["score_risque"]["description"]
    assert "PAS une probabilité" in description_score
    assert "/health" in schema["paths"]


@pytest.mark.parametrize("cle", ["accorde", "refuse", "invalide"])
def test_exemples_publies_dans_swagger_donnent_le_resultat_annonce(client, exemples, cle):
    """Prouve que chaque exemple PUBLIÉ dans la documentation, envoyé tel quel (comme un
    clic sur « Execute » dans Swagger), donne le résultat annoncé.
    Risque couvert : une démo qui échoue au premier clic. Bogue trouvé par ce test : FastAPI
    retirait les valeurs `null` des exemples publiés (130 clés manquantes → 422)."""
    publie = (client.get("/openapi.json").json()["paths"]["/predict"]["post"]
              ["requestBody"]["content"]["application/json"]["examples"][cle]["value"])
    reponse = envoyer(client, publie)
    attendu = exemples[cle]
    if "decision_attendue" in attendu:
        assert reponse.status_code == 200
        assert reponse.json()["score_risque"] == attendu["probabilite_attendue"]
        assert reponse.json()["decision"] == attendu["decision_attendue"]
    else:
        assert reponse.status_code == 422
        assert sorted(e["champ"] for e in reponse.json()["detail"]) == attendu["erreurs_attendues"]


def test_page_swagger_accessible(client):
    """Prouve que la page interactive de la démo (/docs) s'affiche."""
    reponse = client.get("/docs")
    assert reponse.status_code == 200
    assert "text/html" in reponse.headers["content-type"]
