"""L'API de scoring crédit : les routes, les réponses et les erreurs.

Rôle de ce fichier (un fichier par rôle dans api/) : relier les deux autres.
- api/contrat.py fournit la classe `Demande`, qui contrôle les 535 variables reçues ;
- api/modele.py fournit le modèle, qui calcule le score et la décision ;
- ici : les deux routes, la forme des réponses, le traitement des erreurs, et la
  documentation affichée par Swagger (adresse /docs).

Lancement, depuis la racine du dépôt :

    uv run uvicorn api.main:app

puis ouvrir http://127.0.0.1:8000/docs pour essayer l'API.
"""

import logging
import math
import os
import time
import uuid
from typing import Annotated, Any, Literal

import pandas as pd
from fastapi import Body, Depends, FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from api.contrat import EXEMPLES, Demande
from api.modele import ModeleScoring

# Journal du serveur. On écrit dans celui d'uvicorn, déjà configuré pour s'afficher
# (lignes « INFO: » et « ERROR: »). La journalisation structurée des demandes viendra à
# l'étape 3 ; ici, on note seulement le chargement du modèle et les erreurs inattendues.
journal = logging.getLogger("uvicorn.error")


# ── Chargement unique du modèle ─────────────────────────────────────────────

def fournir_modele() -> ModeleScoring:
    """Charge le modèle. Appelée UNE fois par processus, au démarrage du serveur.

    C'est une « dépendance de cycle de vie » (`scope="lifespan"`, voir `ModeleCharge`) :
    FastAPI l'appelle au démarrage, puis donne le même objet à toutes les demandes.
    Si un fichier du modèle manque, l'erreur remonte et le serveur refuse de démarrer.
    La ligne écrite au journal permet de VÉRIFIER qu'il n'y a qu'un chargement par
    processus.
    """
    debut = time.perf_counter()
    modele = ModeleScoring.charger()
    duree_ms = (time.perf_counter() - debut) * 1000
    journal.info("Modèle %s chargé en %.0f ms (processus %d)", modele.version, duree_ms, os.getpid())
    return modele


# Ce que reçoit une route qui déclare un paramètre `modele: ModeleCharge` : le modèle
# déjà chargé au démarrage, jamais rechargé.
ModeleCharge = Annotated[ModeleScoring, Depends(fournir_modele, scope="lifespan")]


# ── Forme des réponses (servent aussi à la documentation Swagger) ───────────

class ReponsePrediction(BaseModel):
    """Résultat du scoring d'un client."""

    score_risque: float = Field(
        description="Score de risque de défaut, entre 0 et 1 : plus il est élevé, plus le risque "
                    "est grand. Ce n'est PAS une probabilité : il sert à comparer au seuil.",
        examples=[0.3259864],
    )
    decision: Literal["accorde", "refuse"] = Field(
        description="« refuse » si le score atteint le seuil, sinon « accorde ».",
    )
    seuil: float = Field(description="Seuil de décision du modèle.", examples=[0.51])
    version_modele: str = Field(description="Modèle qui a calculé le score.", examples=["scoring-credit v1"])
    identifiant_requete: str = Field(
        description="Code unique de cette réponse, pour la retrouver dans les journaux. "
                    "Il ne contient aucune donnée du client.",
        examples=["3f2a9c4e-8b1d-4c6a-9e2f-7a1b5c3d9e0f"],
    )


class ReponseSante(BaseModel):
    """État de l'API. Une réponse prouve que le modèle est chargé : sinon, le serveur
    n'aurait pas démarré."""

    statut: Literal["ok"]
    version_modele: str = Field(examples=["scoring-credit v1"])
    version_code: str = Field(
        description=(
            "Commit du code de l'API en service, inscrit dans l'image Docker par le pipeline "
            "(« inconnue » hors de cette image). Permet de vérifier, après un déploiement, "
            "que c'est bien la nouvelle version qui répond."
        ),
        examples=["05a39e3"],
    )


class DetailErreur(BaseModel):
    """Une erreur de validation, sur un champ."""

    champ: str = Field(description="Nom de la variable en cause.", examples=["AMT_INCOME_TOTAL"])
    type: str = Field(description="Code stable de l'erreur, à exploiter par programme.", examples=["greater_than"])
    message: str = Field(description="Explication pour le développeur.", examples=["Input should be greater than 0"])
    valeur_recue: Any = Field(
        default=None,
        description="Valeur envoyée pour ce champ. Absente quand le champ manque.",
        examples=[0],
    )


class ErreurValidation(BaseModel):
    """Réponse 422 : la demande ne respecte pas le contrat d'entrée."""

    detail: list[DetailErreur]


class ErreurInterne(BaseModel):
    """Réponse 500 : erreur inattendue de notre côté."""

    detail: str = Field(examples=["Erreur interne du serveur."])
    identifiant_requete: str = Field(
        description="À communiquer à l'équipe pour retrouver la trace de l'erreur dans le journal.",
        examples=["3f2a9c4e-8b1d-4c6a-9e2f-7a1b5c3d9e0f"],
    )


# ── L'application ───────────────────────────────────────────────────────────

app = FastAPI(
    title="API de scoring crédit — Prêt à Dépenser",
    description=(
        "Calcule le **score de risque de défaut** d'un client à partir de ses 535 variables "
        "préparées, et en déduit la décision : crédit **accordé** ou **refusé**.\n\n"
        "**Le score n'est pas une probabilité.** Le modèle a été entraîné en donnant plus de poids "
        "aux clients en défaut : un score de 0,33 ne veut pas dire « 33 % de risque ». Il sert à "
        "classer les clients et à les comparer au seuil (0,51).\n\n"
        "**Codes de réponse**\n"
        "- `200` : score calculé ;\n"
        "- `422` : demande refusée, car elle ne respecte pas le contrat d'entrée (champ manquant, "
        "valeur impossible, type incorrect, clé inconnue). La réponse liste chaque champ en cause ;\n"
        "- `500` : erreur inattendue de notre côté. La réponse donne un identifiant pour la retrouver."
    ),
)


def valeur_json(valeur: Any) -> Any:
    """Rend une valeur reçue écrivable en JSON, pour la renvoyer dans une erreur.

    NaN et l'infini ne font pas partie de la norme JSON : la réponse ne pourrait pas les
    écrire, et l'erreur 422 se transformerait en erreur 500 (bogue trouvé par les tests).
    On les renvoie donc sous forme de texte, tels que le client les a écrits : "NaN",
    "Infinity" ou "-Infinity", y compris à l'intérieur d'une liste ou d'un objet.
    """
    if isinstance(valeur, float) and not math.isfinite(valeur):
        if math.isnan(valeur):
            return "NaN"
        return "Infinity" if valeur > 0 else "-Infinity"
    if isinstance(valeur, list):
        return [valeur_json(element) for element in valeur]
    if isinstance(valeur, dict):
        return {cle: valeur_json(element) for cle, element in valeur.items()}
    return valeur


@app.exception_handler(RequestValidationError)
async def erreur_de_validation(request: Request, erreur: RequestValidationError) -> JSONResponse:
    """Erreurs 422 au format allégé : un élément par champ en cause.

    Par défaut, FastAPI recopie la demande ENTIÈRE (535 valeurs) dans chaque erreur de
    champ manquant. Ici, on ne renvoie que la valeur du champ concerné, et rien quand
    le champ manque.
    """
    details = []
    for e in erreur.errors():
        if e["type"] == "json_invalid":
            # Le corps n'est pas du JSON lisible. `loc` contient alors la POSITION du
            # caractère fautif (par exemple 15), pas un nom de champ : on le dit clairement.
            position = e["loc"][-1]
            details.append({
                "champ": "(corps de la requête)",
                "type": e["type"],
                "message": f"{e['msg']} (caractère n° {position})",
            })
            continue
        # `loc` indique où se trouve l'erreur : ("body", "AMT_CREDIT") → champ AMT_CREDIT.
        chemin = [str(partie) for partie in e["loc"] if partie != "body"]
        detail = {
            "champ": ".".join(chemin) or "(corps de la requête)",
            "type": e["type"],
            "message": e["msg"],
        }
        # Pour un champ manquant, `input` contient la demande entière : on ne la renvoie pas.
        if e["type"] != "missing":
            detail["valeur_recue"] = valeur_json(e.get("input"))
        details.append(detail)
    return JSONResponse(status_code=422, content={"detail": details})


@app.exception_handler(Exception)
async def erreur_interne(request: Request, erreur: Exception) -> JSONResponse:
    """Erreur inattendue (500) : rien de technique n'est montré au client.

    La trace complète est écrite dans le journal du serveur, sous un identifiant unique ;
    le client reçoit ce même identifiant, qui permet de retrouver la trace.
    """
    identifiant = str(uuid.uuid4())
    journal.error(
        "Erreur interne %s sur %s %s", identifiant, request.method, request.url.path,
        exc_info=erreur,
    )
    return JSONResponse(
        status_code=500,
        content={"detail": "Erreur interne du serveur.", "identifiant_requete": identifiant},
    )


# ── Les routes ──────────────────────────────────────────────────────────────
# Fonctions écrites avec `def` (et non `async def`) : le calcul du score occupe le
# processeur. FastAPI exécute alors chaque demande dans un fil séparé, sans bloquer
# les autres demandes pendant le calcul.

def version_code() -> str:
    """Version du code en service : le commit, inscrit dans l'image Docker par le pipeline,
    sous la forme de la variable d'environnement VERSION_CODE.

    Hors de cette image (poste de développement, tests), la variable n'existe pas : la
    version vaut alors « inconnue ». Elle est relue à chaque appel : lire une variable
    d'environnement ne coûte rien, et les tests peuvent ainsi la modifier.
    """
    return os.environ.get("VERSION_CODE") or "inconnue"


@app.get(
    "/health",
    response_model=ReponseSante,
    tags=["Surveillance"],
    summary="État de l'API",
    description=(
        "Répond si l'API est prête. Donne la version du modèle en service et le commit du "
        "code de l'API (« inconnue » hors de l'image construite par le pipeline)."
    ),
)
def sante(modele: ModeleCharge) -> ReponseSante:
    return ReponseSante(statut="ok", version_modele=modele.version, version_code=version_code())


@app.post(
    "/predict",
    response_model=ReponsePrediction,
    tags=["Scoring"],
    summary="Score de risque d'un client",
    description="Reçoit les 535 variables préparées d'un client, vérifie qu'elles respectent le "
                "contrat d'entrée, puis renvoie le score de risque et la décision. "
                "Choisir un exemple dans la liste pour essayer.",
    responses={
        422: {"model": ErreurValidation, "description": "Demande refusée : contrat d'entrée non respecté."},
        500: {"model": ErreurInterne, "description": "Erreur inattendue de notre côté."},
    },
)
def predire(
    demande: Annotated[Demande, Body(openapi_examples=EXEMPLES)],
    modele: ModeleCharge,
) -> ReponsePrediction:
    # Arrivée ici, la demande a déjà été contrôlée par la classe `Demande` : une demande
    # invalide n'atteint jamais le modèle (FastAPI répond 422 avant).
    donnees = pd.DataFrame([demande.model_dump()])
    score = float(modele.scores(donnees)[0])
    return ReponsePrediction(
        score_risque=score,
        decision=modele.decider(score),
        seuil=modele.seuil,
        version_modele=modele.version,
        identifiant_requete=str(uuid.uuid4()),
    )


# ── Documentation : les exemples publiés tels quels ─────────────────────────
# En générant la documentation (/openapi.json, lue par Swagger), FastAPI retire TOUTES
# les valeurs `null` du document, y compris celles de nos exemples. Or les 535 clés sont
# obligatoires : un exemple publié sans ses `null` serait refusé (422) au premier clic sur
# « Execute » (bogue trouvé par les tests). On reprend donc la documentation générée par
# FastAPI, puis on y remet les exemples exacts, avec leurs `null`. C'est la méthode prévue
# par FastAPI pour personnaliser sa documentation.

documentation_generee = app.openapi   # la méthode d'origine (elle garde le résultat en mémoire)


def documentation_avec_exemples_exacts() -> dict[str, Any]:
    """La documentation de FastAPI, avec les trois exemples complets pour POST /predict."""
    documentation = documentation_generee()
    corps = documentation["paths"]["/predict"]["post"]["requestBody"]["content"]["application/json"]
    corps["examples"] = EXEMPLES
    return documentation


app.openapi = documentation_avec_exemples_exacts
