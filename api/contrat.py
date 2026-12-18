"""Le contrat d'entrée : la classe qui contrôle les 535 variables de chaque demande.

Rôle de ce fichier (un fichier par rôle dans api/) :
- lire le règlement modele/contrat_entree.json, produit et vérifié par
  scripts/generer_contrat.py. C'est la seule source des règles : aucune règle n'est
  écrite à la main ici, tout vient du fichier ;
- construire la classe `Demande`, que FastAPI utilise pour contrôler chaque demande
  AVANT de la confier au modèle, et pour décrire les 535 champs dans Swagger ;
- préparer les trois exemples affichés dans Swagger (accordé, refusé, invalide).

Le règlement est lu UNE fois, au moment où Python lit ce fichier (l'« import »). La route
de prédiction a besoin de la classe `Demande` dès sa déclaration, pour se décrire dans la
documentation. Si le règlement manque, l'import échoue et le serveur refuse de démarrer :
on le voit au déploiement, pas à la première demande (« échouer tôt »).
"""

import json
from pathlib import Path
from typing import Any, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, create_model

# Le règlement, retrouvé à partir de l'emplacement de CE fichier (api/ → racine → modele/).
FICHIER_CONTRAT = Path(__file__).resolve().parent.parent / "modele" / "contrat_entree.json"

# Correspondance entre les types écrits dans le règlement et les types Python.
TYPES = {"entier": int, "decimal": float}

# Titres des exemples dans la liste déroulante de Swagger.
TITRES_EXEMPLES = {
    "accorde": "Crédit accordé",
    "refuse": "Crédit refusé",
    "invalide": "Demande invalide (erreur 422)",
}


def lire_contrat(chemin: Path = FICHIER_CONTRAT) -> dict:
    """Lit le règlement. Une erreur (fichier absent, JSON illisible) remonte telle quelle."""
    return json.loads(chemin.read_text(encoding="utf-8"))


def type_de(regle: dict) -> Any:
    """Type Python d'une variable, d'après sa règle.

    - catégorie → `Literal[...]` : seules les modalités listées sont acceptées ; une
      autre, même à une majuscule près (« Cash Loans »), est refusée (422) ;
    - entier → `int` : 1,5 enfant est refusé, mais 2.0 est accepté (c'est bien 2) ;
    - décimal → `float`.
    Si `null` est autorisé, le type devient `Optional[...]` : `null` veut alors dire
    « valeur inconnue », ce que le modèle sait traiter.
    """
    if regle["type"] == "categorie":
        type_python = Literal[tuple(regle["modalites"])]
    else:
        type_python = TYPES[regle["type"]]
    if regle["vide_autorise"]:
        type_python = Optional[type_python]
    return type_python


def champ_de(regle: dict) -> Any:
    """Contraintes d'une variable : obligatoire, bornes, et description pour Swagger.

    `...` signifie « aucune valeur par défaut » : la clé est OBLIGATOIRE, même quand
    `null` est permis. Un oubli donne donc une erreur 422, jamais une « valeur
    inconnue » silencieuse.
    Les bornes gardent les noms de Pydantic, déjà utilisés dans le règlement :
    gt (strictement supérieur), ge (supérieur ou égal), le (inférieur ou égal).
    """
    bornes = {cle: regle[cle] for cle in ("gt", "ge", "le") if cle in regle}
    description = " ; ".join(regle.get("regles", [])) or None
    return Field(..., description=description, **bornes)


def construire_demande(contrat: dict) -> type[BaseModel]:
    """Construit la classe `Demande` à partir du règlement, variable par variable.

    `create_model` fabrique une classe Pydantic par programme : c'est ce qui évite
    d'écrire 535 champs à la main, et donc d'avoir une deuxième copie des règles.
    """
    champs = {nom: (type_de(regle), champ_de(regle)) for nom, regle in contrat["variables"].items()}
    return create_model(
        "Demande",
        __config__=ConfigDict(
            # Une clé inconnue (par exemple une faute de frappe) est REFUSÉE (422).
            # Par défaut, Pydantic l'ignorerait, et la vraie variable resterait absente.
            extra="forbid",
            # NaN et Infinity sont refusés (422) : `null` est la seule façon d'écrire une
            # valeur manquante.
            allow_inf_nan=False,
        ),
        __doc__=(
            "Données d'un client : les 535 variables préparées attendues par le modèle. "
            "Toutes les clés sont obligatoires. `null` n'est accepté que pour les variables "
            "qui avaient des valeurs manquantes à l'entraînement. Seules les valeurs "
            "logiquement impossibles sont refusées (voir la description de chaque champ)."
        ),
        **champs,
    )


def exemples_swagger(contrat: dict) -> dict:
    """Les trois exemples du règlement, au format attendu par FastAPI (`openapi_examples`).

    Ce sont des clients FICTIFS, assemblés à partir de statistiques : aucune vraie
    personne n'est publiée. La description rappelle le résultat attendu, pour la démo.
    """
    exemples = {}
    for cle, exemple in contrat["exemples"].items():
        if "decision_attendue" in exemple:
            attendu = (f"Résultat attendu : score {exemple['probabilite_attendue']:.3f}, "
                       f"décision « {exemple['decision_attendue']} ».")
        else:
            attendu = f"Résultat attendu : erreur 422 sur {', '.join(exemple['erreurs_attendues'])}."
        exemples[cle] = {
            "summary": TITRES_EXEMPLES.get(cle, cle),
            "description": f"{exemple['description']} {attendu}",
            "value": exemple["demande"],
        }
    return exemples


# ── Lecture unique, à l'import ──────────────────────────────────────────────
CONTRAT = lire_contrat()
Demande = construire_demande(CONTRAT)
EXEMPLES = exemples_swagger(CONTRAT)
