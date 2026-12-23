"""Simulation du trafic de production : envoie des demandes de crédit à l'API, en deux périodes.

Personne n'utilise encore l'API pour de vrai. Pour alimenter le monitoring et l'analyse de
dérive, ce script envoie des clients du jeu d'entraînement préparé au Projet 6, comme le
ferait le logiciel de Crédit Express :

  - PÉRIODE 1, « témoin » : des clients tirés au hasard, tels quels. Aucune dérive : c'est
    l'état de référence. L'analyse ne doit y trouver que les écarts dus au hasard ;
  - PÉRIODE 2, « avec dérive » : une dérive VOLONTAIRE, connue d'avance, pour vérifier que
    l'analyse la retrouve (comme un sabotage, appliqué à la surveillance) :
      a. une clientèle plus jeune : on tire plus souvent des moins de 35 ans (des clients
         réels : chaque ligne reste cohérente) ;
      b. une panne partielle d'un fournisseur de score : EXT_SOURCE_3 absent pour la moitié
         des clients, et les variables qui en dérivent RECALCULÉES comme au Projet 6
         (moyenne, nombre et écart-type des scores externes). Sans ce recalcul, on
         fabriquerait des clients impossibles, et l'analyse mesurerait un artefact ;
      c. environ 3 % de demandes invalides (un champ manquant, ou un revenu de 0), comme le
         ferait un bogue côté client : elles doivent être refusées (422).

Les deux périodes sont envoyées l'une après l'autre : l'analyse les séparera par
l'horodatage enregistré dans la base. Le script note l'instant exact de la bascule.

Il écrit aussi, dans donnees/ (non versionné), la « vérité » de la simulation : pour chaque
demande, sa période, ce qui a été modifié, et le client d'origine avec son vrai résultat
(TARGET). La base de production, elle, ne contient aucun identifiant de client.

Utilisation, depuis la racine du dépôt :

    uv run python -m scripts.simuler_trafic \\
        --reference ../Projet_6/data/processed/jeu_prepare.parquet \\
        --adresse https://projet-8-deploiement-scoring-latest.onrender.com

Pour un essai rapide sur un poste (API lancée localement) : --adresse http://127.0.0.1:8000
--par-periode 20.
"""

import argparse
import json
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import httpx2
import numpy as np
import pandas as pd
from pydantic import ValidationError

# Le contrat d'entrée de l'API : les mêmes règles que l'API, pour vérifier chaque demande AVANT
# de l'envoyer (une demande valide doit l'être vraiment, une invalide doit l'être pour la
# raison prévue). Lancé « à l'ancienne », Python ne trouverait pas api/ : on l'explique.
try:
    from api.contrat import CONTRAT, Demande
except ModuleNotFoundError:
    sys.exit("Le dossier api/ est introuvable. Lancez le script comme un module, depuis la racine du "
             "dépôt : uv run python -m scripts.simuler_trafic --reference … --adresse …")

RACINE = Path(__file__).resolve().parent.parent
DOSSIER_SORTIE = RACINE / "donnees"   # non versionné (.gitignore)

# ── Paramètres de la dérive volontaire (décisions D3.14 et D3.15) ──────────
PAR_PERIODE = 1000                    # demandes par période
AGE_JEUNE_JOURS = round(35 * 365.25)  # « moins de 35 ans » : DAYS_BIRTH > -12784 jours
PART_JEUNES_PERIODE_2 = 0.60          # a. part de moins de 35 ans dans la période 2
PART_SANS_EXT3_PERIODE_2 = 0.50       # b. part de clients sans EXT_SOURCE_3 dans la période 2
PART_INVALIDES_PERIODE_2 = 0.03       # c. part de demandes invalides dans la période 2
GRAINE = 42                           # tirages reproductibles

# Les scores externes et les trois variables qui en dérivent (Projet 6, notebook 02).
SCORES_EXTERNES = ["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3"]


# ── Préparation des demandes (fonctions pures, testées dans tests/test_simulation.py) ──

def recalculer_sources_externes(clients: pd.DataFrame) -> pd.DataFrame:
    """Recalcule les variables dérivées des scores externes, EXACTEMENT comme au Projet 6 :
    moyenne des scores disponibles, nombre de scores disponibles, écart-type (pandas : les
    vides sont ignorés ; avec un seul score, l'écart-type est vide)."""
    clients = clients.copy()
    clients["EXT_SOURCES_MEAN"] = clients[SCORES_EXTERNES].mean(axis=1)
    clients["EXT_SOURCES_COUNT"] = clients[SCORES_EXTERNES].notna().sum(axis=1)
    clients["EXT_SOURCES_STD"] = clients[SCORES_EXTERNES].std(axis=1)
    return clients


def periode_temoin(reference: pd.DataFrame, nombre: int, graine: int) -> pd.DataFrame:
    """Période 1 : des clients tirés au hasard, sans aucune modification."""
    return reference.sample(n=nombre, random_state=graine)


def periode_avec_derive(
    reference: pd.DataFrame, nombre: int, graine: int,
    part_jeunes: float = PART_JEUNES_PERIODE_2, part_sans_ext3: float = PART_SANS_EXT3_PERIODE_2,
) -> pd.DataFrame:
    """Période 2 : a. plus de jeunes (par sélection) ; b. EXT_SOURCE_3 retiré pour une partie
    des clients, avec ses variables dérivées recalculées. La colonne « ext3_retire » garde la
    trace de la modification (elle n'est pas envoyée à l'API)."""
    hasard = np.random.default_rng(graine)
    jeunes = reference[reference["DAYS_BIRTH"] > -AGE_JEUNE_JOURS]
    autres = reference[reference["DAYS_BIRTH"] <= -AGE_JEUNE_JOURS]
    nb_jeunes = round(nombre * part_jeunes)
    clients = pd.concat([
        jeunes.sample(n=nb_jeunes, random_state=graine),
        autres.sample(n=nombre - nb_jeunes, random_state=graine + 1),
    ]).sample(frac=1, random_state=graine + 2)  # mélangés : les jeunes n'arrivent pas tous d'abord

    retires = hasard.random(len(clients)) < part_sans_ext3
    clients = clients.copy()
    clients.loc[retires, "EXT_SOURCE_3"] = np.nan
    clients = recalculer_sources_externes(clients)
    clients["ext3_retire"] = retires
    return clients


def vers_demande(client: pd.Series) -> dict:
    """Une ligne de données → le corps JSON d'une demande, selon le type de chaque variable du
    contrat : vide → null, entier → int, décimal → float, catégorie → texte."""
    demande = {}
    for nom, regle in CONTRAT["variables"].items():
        valeur = client[nom]
        if pd.isna(valeur):
            demande[nom] = None
        elif regle["type"] == "categorie":
            demande[nom] = str(valeur)
        elif regle["type"] == "entier":
            demande[nom] = int(valeur)
        else:
            demande[nom] = float(valeur)
    return demande


def rendre_invalide(demande: dict, rang: int) -> tuple[dict, str]:
    """c. Une demande rendue invalide, en alternant deux bogues côté client : un champ
    obligatoire manquant, ou un revenu de 0. Renvoie aussi le défaut introduit."""
    demande = dict(demande)
    if rang % 2 == 0:
        del demande["AMT_CREDIT"]
        return demande, "champ AMT_CREDIT manquant"
    demande["AMT_INCOME_TOTAL"] = 0.0
    return demande, "revenu de 0"


def choisir_invalides(nombre: int, part: float, graine: int) -> set[int]:
    """Les positions des demandes à rendre invalides, tirées au hasard."""
    hasard = np.random.default_rng(graine)
    return set(hasard.choice(nombre, size=round(nombre * part), replace=False).tolist())


def est_valide(demande: dict) -> bool:
    """La demande respecte-t-elle le contrat ? (les mêmes règles que l'API)"""
    try:
        Demande.model_validate(demande)
        return True
    except ValidationError:
        return False


# ── Envoi ───────────────────────────────────────────────────────────────────

def lire_arguments() -> argparse.Namespace:
    parseur = argparse.ArgumentParser(description="Simule le trafic de production, en deux périodes.")
    parseur.add_argument("--reference", type=Path, required=True,
                         help="jeu d'entraînement préparé du Projet 6 (jeu_prepare.parquet)")
    parseur.add_argument("--adresse", required=True, help="adresse de l'API (en ligne ou locale)")
    parseur.add_argument("--par-periode", type=int, default=PAR_PERIODE, help="demandes par période")
    parseur.add_argument("--graine", type=int, default=GRAINE, help="graine des tirages au hasard")
    return parseur.parse_args()


def envoyer(client_http: httpx2.Client, demandes: list[dict], periode: str) -> list[dict]:
    """Envoie les demandes une par une. Renvoie, pour chacune, le statut et la réponse."""
    resultats = []
    debut = time.monotonic()
    for rang, item in enumerate(demandes, start=1):
        # Sur 17 minutes d'envoi, un incident réseau ou une réponse illisible (Render qui
        # redémarre…) ne doit pas tout arrêter : la demande est notée en erreur, et on continue.
        try:
            reponse = client_http.post("/predict", json=item["demande"])
            statut, corps = reponse.status_code, reponse.json()
        except (httpx2.HTTPError, ValueError) as erreur:
            statut, corps = None, {"erreur_reseau": type(erreur).__name__}
        resultats.append({
            **item["trace"],
            "statut": statut,
            "identifiant_requete": corps.get("identifiant_requete"),
            "score_risque": corps.get("score_risque"),
            "decision": corps.get("decision"),
            "erreur_reseau": corps.get("erreur_reseau"),
        })
        if rang % 100 == 0 or rang == len(demandes):
            statuts = pd.Series([r["statut"] for r in resultats]).value_counts().to_dict()
            print(f"   {periode} : {rang}/{len(demandes)} envoyées en {time.monotonic() - debut:.0f} s · statuts {statuts}")
    return resultats


def main() -> None:
    arguments = lire_arguments()
    if not arguments.reference.is_file():
        sys.exit(f"Référence introuvable : {arguments.reference}")

    print(f"1. Lecture de la référence : {arguments.reference.name}")
    colonnes = list(CONTRAT["variables"])
    reference = pd.read_parquet(arguments.reference)
    gardees = colonnes + [c for c in ("SK_ID_CURR", "TARGET") if c in reference.columns]
    reference = reference[gardees]
    part_jeunes_ref = (reference["DAYS_BIRTH"] > -AGE_JEUNE_JOURS).mean()
    part_ext3_vide_ref = reference["EXT_SOURCE_3"].isna().mean()
    print(f"   {len(reference):,} clients · moins de 35 ans : {part_jeunes_ref:.1%} · "
          f"EXT_SOURCE_3 vide : {part_ext3_vide_ref:.1%}".replace(",", " "))

    # Contrôle du recalcul : sur des clients NON modifiés, il doit redonner exactement les
    # valeurs du Projet 6. Sinon, notre « dérive » serait en partie un artefact de calcul.
    echantillon = reference.sample(n=2000, random_state=arguments.graine)
    recalcule = recalculer_sources_externes(echantillon)
    for nom in ("EXT_SOURCES_MEAN", "EXT_SOURCES_COUNT", "EXT_SOURCES_STD"):
        if not np.allclose(recalcule[nom], echantillon[nom], equal_nan=True, rtol=0, atol=1e-12):
            sys.exit(f"Le recalcul de {nom} ne redonne pas les valeurs du Projet 6 : arrêt.")
    print("   recalcul des variables dérivées des scores externes : identique au Projet 6 (2 000 clients)")

    print("2. Préparation des demandes")
    n = arguments.par_periode
    periode1 = periode_temoin(reference, n, arguments.graine)
    periode2 = periode_avec_derive(reference, n, arguments.graine + 100)
    invalides = choisir_invalides(n, PART_INVALIDES_PERIODE_2, arguments.graine + 200)

    def preparer(clients: pd.DataFrame, nom_periode: str, positions_invalides: set[int]) -> list[dict]:
        items = []
        for rang, (_, client) in enumerate(clients.iterrows()):
            demande, defaut = vers_demande(client), None
            if rang in positions_invalides:
                demande, defaut = rendre_invalide(demande, rang)
            # Chaque demande est vérifiée avec les règles de l'API AVANT l'envoi.
            if est_valide(demande) != (defaut is None):
                sys.exit(f"{nom_periode}, demande {rang} : validité inattendue ({defaut or 'aucun défaut'}). Arrêt.")
            items.append({"demande": demande, "trace": {
                "periode": nom_periode,
                "client": int(client["SK_ID_CURR"]) if "SK_ID_CURR" in client else None,
                "target": int(client["TARGET"]) if "TARGET" in client else None,
                "jeune": bool(client["DAYS_BIRTH"] > -AGE_JEUNE_JOURS),
                "ext3_retire": bool(client.get("ext3_retire", False)),
                "defaut_introduit": defaut,
            }})
        return items

    demandes1 = preparer(periode1, "periode_1", set())
    demandes2 = preparer(periode2, "periode_2", invalides)
    print(f"   période 1 : {len(demandes1)} demandes, toutes valides")
    print(f"   période 2 : {len(demandes2)} demandes · moins de 35 ans : {PART_JEUNES_PERIODE_2:.0%} · "
          f"sans EXT_SOURCE_3 : {periode2['ext3_retire'].mean():.1%} · invalides : {len(invalides)}")

    print(f"3. Réveil de l'API : {arguments.adresse}")
    with httpx2.Client(base_url=arguments.adresse, timeout=120) as client_http:
        sante = client_http.get("/health").json()
        print(f"   /health : {sante}")
        if sante.get("stockage") != "actif":
            print("   ATTENTION : le stockage n'est pas « actif » : les demandes ne seront pas enregistrées en base.")

        print("4. Envoi")
        debut_1 = datetime.now(UTC)
        resultats = envoyer(client_http, demandes1, "période 1")
        bascule = datetime.now(UTC)
        resultats += envoyer(client_http, demandes2, "période 2")
        fin_2 = datetime.now(UTC)

    DOSSIER_SORTIE.mkdir(exist_ok=True)
    fichier = DOSSIER_SORTIE / f"simulation_{debut_1:%Y%m%d_%H%M%S}.json"
    fichier.write_text(json.dumps({
        "adresse": arguments.adresse,
        "debut_periode_1": debut_1.isoformat(),
        "bascule_periode_2": bascule.isoformat(),
        "fin_periode_2": fin_2.isoformat(),
        "parametres": {"par_periode": n, "graine": arguments.graine,
                       "part_jeunes_periode_2": PART_JEUNES_PERIODE_2,
                       "part_sans_ext3_periode_2": PART_SANS_EXT3_PERIODE_2,
                       "part_invalides_periode_2": PART_INVALIDES_PERIODE_2,
                       "reference_part_jeunes": round(float(part_jeunes_ref), 4),
                       "reference_part_ext3_vide": round(float(part_ext3_vide_ref), 4)},
        "demandes": resultats,
    }, ensure_ascii=False, indent=1), encoding="utf-8")

    statuts = pd.DataFrame(resultats).groupby("periode")["statut"].value_counts().to_dict()
    print(f"5. Terminé · statuts par période : {statuts}")
    print(f"   bascule entre les périodes : {bascule.isoformat()}")
    print(f"   vérité de la simulation : {fichier.relative_to(RACINE)} (non versionné)")


if __name__ == "__main__":
    main()
