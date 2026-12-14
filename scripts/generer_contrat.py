"""Génération du contrat d'entrée de l'API : modele/contrat_entree.json.

Le contrat décrit, pour chacune des 535 variables attendues par le modèle :
  - son type : entier, décimal ou catégorie ;
  - si la valeur `null` (valeur manquante) est autorisée ;
  - ses bornes, quand une valeur est logiquement impossible au-delà ;
  - ses modalités autorisées, pour une variable catégorielle.

Il applique les décisions justifiées dans notebooks/01_contrat_entree.ipynb :
  - les 535 clés sont obligatoires, et toute clé inconnue est refusée ;
  - `null` n'est autorisé que dans les variables qui ont des vides dans la référence ;
  - seules les valeurs logiquement IMPOSSIBLES sont refusées (règles ci-dessous) ;
    une valeur seulement INHABITUELLE est acceptée et relève du monitoring ;
  - NaN et Infinity sont refusés ; une modalité inconnue est refusée.

Ce script est la SOURCE UNIQUE des règles : l'API ne fait que lire le fichier produit.
Le notebook reste le document qui a justifié ces règles, à une date donnée.

Avant d'écrire, le script vérifie le contrat sur la référence (le jeu d'entraînement
préparé du Projet 6) : aucun client de l'entraînement ne doit être refusé. Sinon, il
s'arrête sans rien écrire.

Il produit aussi trois EXEMPLES de demande, affichés dans la documentation de l'API
(Swagger) pour l'essayer sans taper 535 valeurs. Ce sont des clients FICTIFS, assemblés
à partir de statistiques de la référence : aucune vraie personne n'est publiée.
  - « accordé »  : la valeur typique de chaque variable, sur tous les clients ;
  - « refusé »   : la valeur typique, sur les clients que le modèle refuse ;
  - « invalide » : l'exemple accordé avec un revenu de 0 et un âge de -5 ans (erreur 422).
Le script interroge le modèle pour vérifier que les deux premiers donnent bien la
décision annoncée, et le contrat pour vérifier que le troisième est refusé sur
exactement les deux champs prévus. Sinon, il s'arrête sans rien écrire.

Le modèle est interrogé avec le module de l'API (api/modele.py) : la mise en forme des
données, le calcul du score et l'application du seuil n'existent qu'à cet endroit. Les
scores attendus des exemples sont donc calculés par le code même de l'API.

Utilisation, depuis la racine du dépôt :

    uv run python -m scripts.generer_contrat --reference ../Projet_6/data/processed/jeu_prepare.parquet

L'option `-m` lance le script comme un module, à partir de la racine : c'est ce qui
permet à Python de trouver le dossier api/.

Limite : la référence n'est pas versionnée (155 Mo, données de clients). La génération
ne fonctionne donc que sur un poste qui la possède. C'est le fichier produit, versionné,
qui sert ensuite partout.
"""

import argparse
import hashlib
import json
import math
import platform
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd
import xgboost as xgb

# Le module du modèle de l'API. Si le script est lancé à l'ancienne
# (`python scripts/generer_contrat.py`), Python ne cherche que dans scripts/ et ne trouve
# pas api/ : on l'explique clairement au lieu d'afficher une erreur obscure.
try:
    from api.modele import ModeleScoring
except ModuleNotFoundError:
    sys.exit(
        "Le dossier api/ est introuvable. Lancez le script comme un module, depuis la racine du dépôt :\n"
        "  uv run python -m scripts.generer_contrat "
        "--reference ../Projet_6/data/processed/jeu_prepare.parquet"
    )

# ── Emplacements ────────────────────────────────────────────────────────────
# La racine du dépôt est calculée à partir de l'emplacement de ce fichier
# (scripts/ → racine) : le script fonctionne quel que soit le dossier courant.
RACINE = Path(__file__).resolve().parent.parent
DOSSIER_MODELE = RACINE / "modele"
FICHIER_METADONNEES = DOSSIER_MODELE / "metadonnees.json"
FICHIER_CONTRAT = DOSSIER_MODELE / "contrat_entree.json"

# ── Familles de variables ───────────────────────────────────────────────────
# Agrégats d'historique : bureau de crédit (BUR_), demandes précédentes (PREV_),
# échéances (INST_), crédits en magasin (POS_), cartes de crédit (CC_).
# Toutes les autres variables décrivent la demande elle-même.
PREFIXES_HISTORIQUE = ("BUR_", "PREV_", "INST_", "POS_", "CC_")

# DAYS_BIRTH compte les jours EN ARRIÈRE depuis la demande : la valeur est négative.
# Un âge en années se convertit donc en -âge × 365,25 jours.
JOURS_PAR_AN = 365.25


class Regle(NamedTuple):
    """Une règle d'impossibilité, appliquée à un groupe de variables.

    mini / maxi : bornes (None = pas de borne de ce côté).
    min_stricte : True → « strictement supérieur à mini » ; False → « supérieur ou égal ».
    """
    description: str
    variables: list[str]
    mini: float | None
    maxi: float | None
    min_stricte: bool


def definir_regles(numeriques: list[str]) -> list[Regle]:
    """Les règles d'impossibilité, justifiées par le SENS de chaque variable.

    Elles reprennent exactement celles vérifiées dans le notebook (section 6).
    Pour en changer une, c'est ici qu'il faut le faire : le script revérifie
    alors automatiquement qu'elle ne refuse aucun client de la référence.
    """
    def demande(motif: str) -> list[str]:
        """Variables numériques de la DEMANDE dont le nom correspond au motif."""
        return [c for c in numeriques if not c.startswith(PREFIXES_HISTORIQUE) and re.search(motif, c)]

    def historique(motif: str) -> list[str]:
        """Variables numériques d'HISTORIQUE dont le nom correspond au motif."""
        return [c for c in numeriques if c.startswith(PREFIXES_HISTORIQUE) and re.search(motif, c)]

    return [
        Regle("Revenu, montant du crédit, annuité > 0",
              ["AMT_INCOME_TOTAL", "AMT_CREDIT", "AMT_ANNUITY"], 0, None, True),
        # Choix métier : majorité légale (18 ans) et âge maximal plausible (100 ans).
        Regle("Âge entre 18 et 100 ans",
              ["DAYS_BIRTH"], -100 * JOURS_PAR_AN, -18 * JOURS_PAR_AN, False),
        # Ces durées sont des comptes à rebours depuis la demande : jamais positives.
        Regle("Durées de la demande ≤ 0",
              ["DAYS_EMPLOYED", "DAYS_REGISTRATION", "DAYS_ID_PUBLISH", "DAYS_LAST_PHONE_CHANGE"],
              None, 0, False),
        Regle("Indicateurs 0 ou 1",
              demande(r"^FLAG_|^REG_(REGION|CITY)_NOT_"), 0, 1, False),
        Regle("Scores externes entre 0 et 1",
              ["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3", "EXT_SOURCES_MEAN"], 0, 1, False),
        Regle("Nombre de scores externes entre 0 et 3",
              ["EXT_SOURCES_COUNT"], 0, 3, False),
        Regle("Écart-type des scores ≥ 0",
              ["EXT_SOURCES_STD"], 0, None, False),
        Regle("Logement (valeurs normalisées) entre 0 et 1",
              demande(r"_AVG$|^TOTALAREA_MODE$"), 0, 1, False),
        Regle("Population relative de la région entre 0 et 1",
              ["REGION_POPULATION_RELATIVE"], 0, 1, False),
        Regle("Note de la région : 1, 2 ou 3",
              ["REGION_RATING_CLIENT_W_CITY"], 1, 3, False),
        Regle("Heure de la demande entre 0 et 23",
              ["HOUR_APPR_PROCESS_START"], 0, 23, False),
        Regle("Comptages de la demande ≥ 0",
              ["CNT_CHILDREN", "OWN_CAR_AGE", "OBS_30_CNT_SOCIAL_CIRCLE", "DEF_30_CNT_SOCIAL_CIRCLE"]
              + demande(r"^AMT_REQ_CREDIT_BUREAU_"), 0, None, False),
        # Choix métier : le demandeur lui-même est un adulte du foyer.
        Regle("Au moins un adulte dans le foyer",
              ["CNT_ADULTES"], 1, None, False),
        Regle("Ratios de la demande > 0",
              ["RATIO_CREDIT_REVENU", "RATIO_ANNUITE_REVENU", "DUREE_CREDIT",
               "CREDIT_SUR_BIEN", "REVENU_PAR_TETE"], 0, None, True),
        Regle("Historique : nombres et comptages ≥ 0",
              historique(r"_NB_|_COUNT$|_CNT_"), 0, None, False),
        Regle("Historique : parts entre 0 et 1",
              historique(r"_PART_"), 0, 1, False),
        # Une variance est une moyenne de carrés : jamais négative.
        Regle("Historique : variances ≥ 0",
              historique(r"_VAR$"), 0, None, False),
        Regle("Historique : jours de retard (DPD) ≥ 0",
              historique(r"DPD"), 0, None, False),
    ]


def lire_arguments() -> argparse.Namespace:
    """Lit la ligne de commande. `--help` affiche cette documentation."""
    parseur = argparse.ArgumentParser(
        description="Génère et vérifie le contrat d'entrée de l'API (modele/contrat_entree.json).",
    )
    parseur.add_argument(
        "--reference",
        type=Path,
        help="Fichier parquet du jeu d'entraînement préparé du Projet 6, par exemple "
             "../Projet_6/data/processed/jeu_prepare.parquet",
    )
    return parseur.parse_args()


def verifier_reference(chemin: Path | None) -> None:
    """Arrête le script, avec un message clair, si la référence manque ou n'existe pas."""
    if chemin is None:
        sys.exit(
            "Fichier de référence manquant. Exemple :\n"
            "  uv run python -m scripts.generer_contrat "
            "--reference ../Projet_6/data/processed/jeu_prepare.parquet"
        )
    if not chemin.is_file():
        sys.exit(f"Fichier de référence introuvable : {chemin}")


def empreinte_sha256(chemin: Path) -> str:
    """Empreinte SHA-256 d'un fichier : change dès qu'un seul octet du fichier change.

    Le fichier est lu par blocs de 1 Mo, pour ne pas le charger d'un coup en mémoire.
    """
    calcul = hashlib.sha256()
    with chemin.open("rb") as fichier:
        for bloc in iter(lambda: fichier.read(1024 * 1024), b""):
            calcul.update(bloc)
    return calcul.hexdigest()


def bornes_par_variable(regles: list[Regle]) -> dict[str, dict]:
    """Traduit les règles en bornes, variable par variable.

    Les bornes reprennent les noms de Pydantic, que l'API utilisera tels quels :
      gt : strictement supérieur · ge : supérieur ou égal · le : inférieur ou égal.
    Si une variable relève de plusieurs règles, on garde la borne la plus restrictive
    de chaque côté, et on note toutes les règles qui la concernent.
    """
    bornes: dict[str, dict] = {}
    for regle in regles:
        for nom in regle.variables:
            entree = bornes.setdefault(nom, {"regles": []})
            entree["regles"].append(regle.description)
            if regle.mini is not None:
                actuelle = entree.get("gt", entree.get("ge"))
                plus_restrictive = (
                    actuelle is None
                    or regle.mini > actuelle
                    or (regle.mini == actuelle and regle.min_stricte)
                )
                if plus_restrictive:
                    entree.pop("gt", None)
                    entree.pop("ge", None)
                    entree["gt" if regle.min_stricte else "ge"] = regle.mini
            if regle.maxi is not None and ("le" not in entree or regle.maxi < entree["le"]):
                entree["le"] = regle.maxi
    return bornes


def construire_variables(reference: pd.DataFrame, meta: dict, regles: list[Regle]) -> dict[str, dict]:
    """Règle de chaque variable, dans l'ordre des colonnes du modèle."""
    vides = reference.isna().any()          # True si la variable a au moins un vide
    bornes = bornes_par_variable(regles)
    variables = {}
    for nom in meta["colonnes"]:
        if nom in meta["categories"]:
            entree = {"type": "categorie"}
        elif pd.api.types.is_integer_dtype(reference[nom]):
            entree = {"type": "entier"}     # stockée en entiers dans la référence
        else:
            entree = {"type": "decimal"}
        # `null` n'est autorisé que là où le modèle a vu des vides à l'entraînement.
        entree["vide_autorise"] = bool(vides[nom])
        if nom in meta["categories"]:
            # Modalités autorisées, dans l'ordre fixé à l'entraînement.
            entree["modalites"] = list(meta["categories"][nom])
        if nom in bornes:
            for cle in ("gt", "ge", "le"):
                if cle not in bornes[nom]:
                    continue
                valeur = bornes[nom][cle]
                if entree["type"] == "entier":
                    # Une variable entière exige des bornes entières : sinon, l'API ne
                    # pourrait pas construire sa validation et refuserait de démarrer.
                    # On écrit l'entier ÉQUIVALENT, qui accepte et refuse exactement les
                    # mêmes valeurs entières. Exemple : 18 ans = -6574,5 jours, et pour un
                    # nombre entier de jours, « ≤ -6574,5 » équivaut à « ≤ -6575 ».
                    #   ge (≥) : arrondi vers le haut ; le (≤) et gt (>) : vers le bas.
                    valeur = math.ceil(valeur) if cle == "ge" else math.floor(valeur)
                entree[cle] = valeur
            entree["regles"] = bornes[nom]["regles"]
        variables[nom] = entree
    return variables


def verifier_contrat(variables: dict[str, dict], reference: pd.DataFrame) -> tuple[int, list[tuple[str, int]]]:
    """Compte les clients de la référence que le contrat refuserait.

    La vérification porte sur le CONTENU du contrat (ce qui sera écrit), pas sur les
    règles : on contrôle ainsi exactement le fichier que l'API lira.
    Renvoie le nombre de clients refusés et, pour chaque variable fautive, son nombre de refus.
    """
    refus_total = pd.Series(False, index=reference.index)
    fautives = []
    for nom, regle in variables.items():
        serie = reference[nom]
        refus = pd.Series(False, index=reference.index)
        if not regle["vide_autorise"]:
            refus |= serie.isna()
        if regle["type"] == "categorie":
            refus |= serie.notna() & ~serie.isin(regle["modalites"])
        else:
            valeurs = serie.astype("float64")
            refus |= np.isinf(valeurs)                      # l'API refusera Infinity
            if "gt" in regle:
                refus |= valeurs <= regle["gt"]
            if "ge" in regle:
                refus |= valeurs < regle["ge"]
            if "le" in regle:
                refus |= valeurs > regle["le"]
            if regle["type"] == "entier":
                refus |= valeurs.notna() & (valeurs != valeurs.round())
        if refus.any():
            fautives.append((nom, int(refus.sum())))
        refus_total |= refus
    return int(refus_total.sum()), fautives


# ── Exemples de demande pour la documentation ───────────────────────────────

# Une variable vide chez plus de la moitié des clients d'un groupe est laissée vide
# dans l'exemple : le client « typique » de ce groupe n'a pas cette information.
PART_VIDES_MAX = 0.5


def client_typique(groupe: pd.DataFrame, variables: dict[str, dict]) -> dict:
    """Client FICTIF : pour chaque variable, la valeur typique d'un groupe de clients.

      - vide chez plus de la moitié du groupe → null ;
      - nombre    → la médiane (la moitié du groupe au-dessus, l'autre en dessous),
                    arrondie pour une variable entière ;
      - catégorie → la modalité la plus fréquente.
    Chaque valeur est choisie INDÉPENDAMMENT des autres : le client n'est pas forcément
    cohérent (son ratio crédit / revenu n'est pas exactement son crédit divisé par
    son revenu). C'est le prix de n'utiliser aucune vraie personne.
    """
    exemple = {}
    for nom, regle in variables.items():
        serie = groupe[nom]
        if serie.isna().mean() > PART_VIDES_MAX:
            exemple[nom] = None
        elif regle["type"] == "categorie":
            exemple[nom] = str(serie.mode(dropna=True).iloc[0])
        else:
            mediane = float(serie.median())            # les vides sont ignorés
            exemple[nom] = int(round(mediane)) if regle["type"] == "entier" else mediane
    # Aller-retour en JSON : on travaille ensuite EXACTEMENT sur ce qui sera écrit.
    return json.loads(json.dumps(exemple))


def construire_exemples(reference: pd.DataFrame, variables: dict[str, dict]) -> dict:
    """Fabrique et VÉRIFIE les trois exemples. Arrête le script si l'un d'eux est faux.

    Le modèle est chargé et interrogé par le module de l'API : mise en forme des
    données, score et seuil sont exactement ceux de la production.
    """
    modele = ModeleScoring.charger(DOSSIER_MODELE)

    # Les clients que le modèle refuse : la référence entière est scorée une fois.
    scores_reference = modele.scores(reference)
    refuses = reference[scores_reference >= modele.seuil]
    print(f"   clients refusés par le modèle dans la référence : {len(refuses):,}".replace(",", " "))

    exemples = {}
    for cle, groupe, attendue, description in [
        ("accorde", reference, "accorde",
         "Client fictif : valeur typique de chaque variable sur l'ensemble des clients d'entraînement."),
        ("refuse", refuses, "refuse",
         "Client fictif : valeur typique de chaque variable sur les clients que le modèle refuse."),
    ]:
        demande = client_typique(groupe, variables)
        nb_refus, fautives = verifier_contrat(variables, pd.DataFrame([demande]))
        if nb_refus:
            sys.exit(f"L'exemple « {cle} » ne respecte pas le contrat : {fautives}. Rien n'a été écrit.")
        p = float(modele.scores(pd.DataFrame([demande]))[0])
        print(f"   exemple « {cle} » : score {p:.7f} → {modele.decider(p)} (attendu : {attendue})")
        if modele.decider(p) != attendue:
            sys.exit(f"L'exemple « {cle} » donne « {modele.decider(p)} » au lieu de « {attendue} ». "
                     "Rien n'a été écrit.")
        exemples[cle] = {"description": description, "demande": demande,
                         "probabilite_attendue": p, "decision_attendue": attendue}

    # Exemple invalide : les deux erreurs citées par l'énoncé, sur l'exemple accordé.
    #   revenu de 0 → interdit (> 0) ; âge de -5 ans → DAYS_BIRTH = +5 × 365,25 ≈ +1826.
    erreurs_attendues = ["AMT_INCOME_TOTAL", "DAYS_BIRTH"]
    invalide = dict(exemples["accorde"]["demande"], AMT_INCOME_TOTAL=0, DAYS_BIRTH=round(5 * JOURS_PAR_AN))
    _, fautives = verifier_contrat(variables, pd.DataFrame([invalide]))
    trouvees = sorted(nom for nom, _ in fautives)
    print(f"   exemple « invalide » : champs refusés {trouvees} (attendus : {erreurs_attendues})")
    if trouvees != erreurs_attendues:
        sys.exit("L'exemple « invalide » n'est pas refusé sur exactement les champs prévus. "
                 "Rien n'a été écrit.")
    exemples["invalide"] = {
        "description": "Exemple accordé, avec un revenu de 0 et un âge de -5 ans : erreur 422 attendue.",
        "demande": invalide,
        "erreurs_attendues": erreurs_attendues,
    }
    return exemples


def main() -> None:
    arguments = lire_arguments()
    verifier_reference(arguments.reference)

    print(f"1. Lecture des métadonnées du modèle : {FICHIER_METADONNEES.relative_to(RACINE)}")
    meta = json.loads(FICHIER_METADONNEES.read_text(encoding="utf-8"))
    colonnes = meta["colonnes"]
    numeriques = [c for c in colonnes if c not in meta["categories"]]
    print(f"   {len(colonnes)} colonnes · {len(meta['categories'])} catégorielles")

    print(f"2. Lecture de la référence : {arguments.reference.name}")
    reference = pd.read_parquet(arguments.reference)
    manquantes = [c for c in colonnes if c not in reference.columns]
    if manquantes:
        sys.exit(f"Colonnes du modèle absentes de la référence : {manquantes[:5]}…")
    reference = reference[colonnes]         # uniquement les variables du modèle
    print(f"   {len(reference):,} clients".replace(",", " "))

    print("3. Construction du contrat")
    regles = definir_regles(numeriques)
    variables = construire_variables(reference, meta, regles)
    types = pd.Series([v["type"] for v in variables.values()]).value_counts().to_dict()
    nb_vides = sum(v["vide_autorise"] for v in variables.values())
    nb_bornes = sum("regles" in v for v in variables.values())
    print(f"   types : {types} · null autorisé : {nb_vides} · avec bornes : {nb_bornes}"
          f" · {len(regles)} règles")

    print("4. Vérification sur la référence : aucun client de l'entraînement ne doit être refusé")
    refuses, fautives = verifier_contrat(variables, reference)
    if refuses:
        for nom, nombre in fautives:
            print(f"   ÉCHEC {nom} : {nombre} clients refusés")
        sys.exit(f"{refuses} clients de la référence seraient refusés. Rien n'a été écrit.")
    print(f"   OK : 0 client refusé sur {len(reference):,}".replace(",", " "))

    print("5. Exemples de demande pour la documentation, vérifiés par le modèle et le contrat")
    exemples = construire_exemples(reference, variables)

    contrat = {
        "description": "Contrat d'entrée de l'API de scoring : règle de chacune des variables "
                       "attendues par le modèle. Généré par scripts/generer_contrat.py.",
        "regles_generales": {
            "cles": "Les clés de toutes les variables sont obligatoires ; toute clé inconnue est refusée.",
            "valeur_manquante": "null, accepté uniquement si vide_autorise vaut true.",
            "nan_infinity": "NaN et Infinity sont refusés.",
            "categorie": "Seules les modalités listées sont acceptées.",
            "bornes": "gt : strictement supérieur · ge : supérieur ou égal · le : inférieur ou égal.",
        },
        "variables": variables,
        "verification": {
            "clients_reference": len(reference),
            "clients_refuses": refuses,
            "variables": len(variables),
            "vide_autorise": nb_vides,
            "avec_bornes": nb_bornes,
            "regles": len(regles),
        },
        # Demandes prêtes à l'emploi pour la documentation de l'API (clients fictifs).
        "exemples": exemples,
        # D'où vient ce contrat : sur quelles données exactes il a été vérifié,
        # et pour quel modèle.
        "tracabilite": {
            "reference": {
                "fichier": arguments.reference.name,
                "lignes": len(reference),
                "sha256": empreinte_sha256(arguments.reference),
            },
            "modele": {
                "fichier_metadonnees": FICHIER_METADONNEES.name,
                "sha256_metadonnees": empreinte_sha256(FICHIER_METADONNEES),
                "registre_mlflow": meta["tracabilite"]["registre_mlflow"],
                "version": meta["tracabilite"]["version"],
                "run_id": meta["tracabilite"]["run_id"],
            },
            "genere_le": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "environnement": {"python": platform.python_version(), "pandas": pd.__version__,
                              "xgboost": xgb.__version__},
        },
    }

    # Le fichier écrit est exactement celui dont le contenu vient d'être vérifié.
    print(f"6. Écriture de {FICHIER_CONTRAT.relative_to(RACINE)}")
    FICHIER_CONTRAT.write_text(json.dumps(contrat, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"   {FICHIER_CONTRAT.stat().st_size / 1024:.0f} Ko")
    print("Contrat généré et vérifié.")


if __name__ == "__main__":
    main()
