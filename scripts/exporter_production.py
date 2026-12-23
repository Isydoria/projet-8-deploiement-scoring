"""Export des données de production : un instantané local de la table « predictions ».

L'analyse de dérive (notebook) ne lit pas la base directement : elle travaille sur un
INSTANTANÉ figé et daté. L'analyse est ainsi reproductible (mêmes données, mêmes résultats),
et le notebook n'a besoin d'aucun secret. C'est l'approche que l'énoncé donne en exemple :
« les logs peuvent être générés par l'API (cloud) puis téléchargés, stockés et analysés
localement ».

Le script lit la table (lecture seule) et écrit un fichier Parquet dans donnees/ (non
versionné) : une ligne par requête, avec les colonnes de la table et les 535 variables
reçues, remises chacune dans sa propre colonne, comme dans le jeu de référence.

Attention : l'instantané contient des données personnelles pseudonymisées. Il reste sur le
poste, hors du dépôt, et doit être supprimé une fois l'analyse terminée.

Utilisation, depuis la racine du dépôt. L'adresse de la base (un secret : elle contient le mot
de passe) est lue dans un fichier .env, exclu du dépôt par .gitignore :

    uv run --env-file .env python -m scripts.exporter_production
"""

import argparse
import json
import os
import sys
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
import psycopg

try:
    from api.contrat import CONTRAT
except ModuleNotFoundError:
    sys.exit("Le dossier api/ est introuvable. Lancez le script comme un module, depuis la racine du "
             "dépôt : uv run --env-file .env python -m scripts.exporter_production")

RACINE = Path(__file__).resolve().parent.parent
DOSSIER_SORTIE = RACINE / "donnees"  # non versionné (.gitignore)

# Les colonnes de la table, dans l'ordre (voir api/stockage.py).
COLONNES_TABLE = [
    "identifiant_requete", "horodatage", "statut", "latence_ms", "inference_ms",
    "score_risque", "decision", "version_modele", "version_code", "entrees", "erreurs",
]


def aplatir(lignes: list[tuple]) -> pd.DataFrame:
    """Lignes lues dans la table → un tableau : une colonne par information de la table, et une
    colonne par variable reçue (535), comme dans le jeu de référence. Une requête refusée (422)
    ou en erreur (500) n'a pas d'entrées : ses 535 colonnes sont vides. Les erreurs (422) sont
    gardées sous forme de texte JSON."""
    table = pd.DataFrame(lignes, columns=COLONNES_TABLE)
    variables = list(CONTRAT["variables"])
    entrees = pd.DataFrame(
        [e if isinstance(e, dict) else {} for e in table["entrees"]], columns=variables, index=table.index
    )
    table["identifiant_requete"] = table["identifiant_requete"].astype(str)
    table["erreurs"] = table["erreurs"].map(lambda e: None if e is None else json.dumps(e, ensure_ascii=False))
    return pd.concat([table.drop(columns="entrees"), entrees], axis=1)


def lire_table(adresse: str) -> list[tuple]:
    """Lit toute la table, de la plus ancienne requête à la plus récente."""
    with psycopg.connect(adresse) as connexion:
        connexion.read_only = True  # ce script ne doit rien pouvoir modifier
        return connexion.execute(
            f"SELECT {', '.join(COLONNES_TABLE)} FROM predictions ORDER BY horodatage"
        ).fetchall()


def main() -> None:
    parseur = argparse.ArgumentParser(description="Exporte la table « predictions » dans un fichier local.")
    parseur.add_argument("--sortie", type=Path, default=DOSSIER_SORTIE, help="dossier du fichier produit")
    arguments = parseur.parse_args()

    adresse = os.environ.get("DATABASE_URL")
    if not adresse:
        sys.exit("DATABASE_URL absente. Mettre l'adresse de la base dans un fichier .env (exclu du dépôt), "
                 "puis lancer : uv run --env-file .env python -m scripts.exporter_production")

    # L'adresse contient le mot de passe : on n'affiche que l'hôte.
    hote = psycopg.conninfo.conninfo_to_dict(adresse).get("host")
    print(f"1. Lecture de la table « predictions » sur {hote}")
    lignes = lire_table(adresse)
    if not lignes:
        sys.exit("La table est vide : rien à exporter.")

    print("2. Mise en forme")
    production = aplatir(lignes)
    print(f"   {len(production)} requêtes, du {production['horodatage'].min():%Y-%m-%d %H:%M} "
          f"au {production['horodatage'].max():%Y-%m-%d %H:%M} (UTC)")
    print(f"   statuts : {production['statut'].value_counts().sort_index().to_dict()}")

    arguments.sortie.mkdir(parents=True, exist_ok=True)
    fichier = arguments.sortie / f"production_{datetime.now(UTC):%Y%m%d_%H%M%S}.parquet"
    production.to_parquet(fichier, index=False)
    print(f"3. Instantané écrit : {fichier} ({fichier.stat().st_size / 1e6:.1f} Mo, non versionné)")


if __name__ == "__main__":
    main()
