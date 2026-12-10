"""Export du modèle de scoring : du registre MLflow du Projet 6 au format natif XGBoost.

Le modèle validé au Projet 6 est enregistré dans le registre MLflow sous le nom
« scoring-credit », dans une enveloppe sérialisée avec cloudpickle. Cette enveloppe
transporte quatre pièces :
  - le modèle XGBoost entraîné ;
  - l'ordre des 535 colonnes attendues ;
  - les modalités des 14 variables catégorielles, dans leur ordre ;
  - le seuil de décision (probabilité de défaut à partir de laquelle on refuse).

Ce script ouvre l'enveloppe UNE fois et écrit dans modele/ :
  - modele_xgboost.json : le modèle au format natif XGBoost (format documenté, sans pickle) ;
  - metadonnees.json    : les trois autres pièces en clair, la traçabilité vers le
                          registre MLflow et les références de non-régression.

Avant d'écrire quoi que ce soit dans modele/, il vérifie que les fichiers exportés
redonnent les mêmes probabilités et les mêmes décisions que l'enveloppe d'origine.
Si ce n'est pas le cas, il s'arrête sans rien écrire.

Utilisation, depuis la racine du dépôt :

    # avec la variable d'environnement standard de MLflow
    export MLFLOW_TRACKING_URI="sqlite:///../Projet_6/mlflow.db"
    uv run python scripts/exporter_modele.py

    # ou en passant l'adresse en argument (prioritaire sur la variable)
    uv run python scripts/exporter_modele.py --tracking-uri "sqlite:///../Projet_6/mlflow.db"

Limite : le registre du Projet 6 désigne les fichiers du modèle par des chemins
absolus. L'export ne fonctionne donc que sur le poste où se trouve ce registre.
Ce sont ses résultats (modele/), versionnés, qui servent ensuite partout.

MLflow peut afficher un avertissement sur `psutil`, absent de cet environnement :
ce paquet ne sert à MLflow qu'à mesurer le système, il n'a aucun effet sur le modèle.
"""

import argparse
import json
import os
import platform
import shutil
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
import xgboost as xgb
from mlflow.models import Model

# ── Emplacements ────────────────────────────────────────────────────────────
# La racine du dépôt est calculée à partir de l'emplacement de ce fichier
# (scripts/ → racine) : le script fonctionne quel que soit le dossier courant.
RACINE = Path(__file__).resolve().parent.parent
DOSSIER_SORTIE = RACINE / "modele"
FICHIER_MODELE = "modele_xgboost.json"
FICHIER_METADONNEES = "metadonnees.json"

# ── Modèle à exporter ───────────────────────────────────────────────────────
NOM_REGISTRE = "scoring-credit"

# ── Non-régression ──────────────────────────────────────────────────────────
# Probabilités et décisions obtenues au Projet 6 sur les 3 clients de l'exemple
# d'entrée enregistré avec le modèle. Elles ont été notées à 7 décimales.
PROBABILITES_P6 = [0.7754629, 0.1047093, 0.2251337]
DECISIONS_P6 = ["refuse", "accorde", "accorde"]

# Écart absolu toléré entre deux probabilités.
#   - Les références ci-dessus sont arrondies à 7 décimales : erreur d'arrondi ≤ 5e-8.
#   - Le calcul en virgule flottante peut varier très légèrement d'une machine à l'autre.
#   - Un vrai changement de modèle produirait des écarts de l'ordre du millième.
TOLERANCE = 1e-6


def lire_arguments() -> argparse.Namespace:
    """Lit la ligne de commande. `--help` affiche cette documentation."""
    parseur = argparse.ArgumentParser(
        description="Exporte le modèle du registre MLflow du Projet 6 au format natif XGBoost.",
    )
    parseur.add_argument(
        "--tracking-uri",
        # Valeur par défaut : la variable d'environnement standard de MLflow.
        # L'argument, s'il est donné, est prioritaire.
        default=os.environ.get("MLFLOW_TRACKING_URI"),
        help="Adresse du registre MLflow, par exemple sqlite:///../Projet_6/mlflow.db "
             "(par défaut : la variable d'environnement MLFLOW_TRACKING_URI).",
    )
    parseur.add_argument(
        "--version",
        type=int,
        default=1,
        help=f"Version de « {NOM_REGISTRE} » à exporter (par défaut : 1).",
    )
    return parseur.parse_args()


def verifier_registre(tracking_uri: str | None) -> None:
    """Arrête le script si l'adresse du registre manque ou désigne une base inexistante.

    Sans cette vérification, MLflow créerait EN SILENCE un registre vide (dans le
    dossier courant si l'adresse manque, ou à l'adresse donnée si la base n'existe
    pas), et le script échouerait plus loin avec un message obscur.
    """
    if not tracking_uri:
        sys.exit(
            "Adresse du registre MLflow manquante. Deux façons de la donner :\n"
            '  export MLFLOW_TRACKING_URI="sqlite:///../Projet_6/mlflow.db"\n'
            '  ou : --tracking-uri "sqlite:///../Projet_6/mlflow.db"'
        )
    # Pour une base SQLite, l'adresse contient le chemin du fichier après
    # « sqlite:/// » (chemin relatif au dossier courant, ou absolu s'il commence par /).
    prefixe = "sqlite:///"
    if tracking_uri.startswith(prefixe):
        base = Path(tracking_uri[len(prefixe):])
        if not base.is_file():
            sys.exit(f"Base du registre MLflow introuvable : {base.resolve()}")


def charger_depuis_registre(version: int):
    """Récupère la version demandée dans le registre.

    Renvoie :
      - le modèle MLflow (l'enveloppe telle que servie au Projet 6) ;
      - l'exemple d'entrée enregistré avec lui (les 3 clients de référence) ;
      - les informations du registre (run d'origine, identifiant, date).
    """
    client = mlflow.MlflowClient()
    infos = client.get_model_version(NOM_REGISTRE, str(version))

    # « models:/nom/version » : l'adresse MLflow d'une version du registre.
    # download_artifacts en fait une copie locale temporaire, d'où l'on charge
    # à la fois le modèle et son exemple d'entrée.
    dossier = mlflow.artifacts.download_artifacts(artifact_uri=f"models:/{NOM_REGISTRE}/{version}")
    modele_mlflow = mlflow.pyfunc.load_model(dossier)
    exemple = Model.load(dossier).load_input_example(dossier)
    return modele_mlflow, exemple, infos


def construire_metadonnees(enveloppe, infos, version: int) -> dict:
    """Rassemble en clair tout ce qui, en plus du modèle XGBoost, décide d'un crédit."""
    enregistre_le = datetime.fromtimestamp(infos.creation_timestamp / 1000, tz=timezone.utc)
    return {
        "fichier_modele": FICHIER_MODELE,
        "format_modele": "XGBoost natif (JSON)",
        # Probabilité de défaut à partir de laquelle le crédit est refusé.
        "seuil": float(enveloppe.seuil),
        # Ordre exact des colonnes vues à l'entraînement.
        "colonnes": list(enveloppe.colonnes),
        # Modalités de chaque variable catégorielle, DANS LEUR ORDRE : la position
        # d'une modalité dans sa liste fixe le code numérique vu par le modèle.
        # Le format natif XGBoost ne les conserve pas : elles n'existent qu'ici.
        "categories": {colonne: list(modalites) for colonne, modalites in enveloppe.categories.items()},
        # D'où vient ce modèle : on peut remonter jusqu'à l'expérience du Projet 6.
        "tracabilite": {
            "registre_mlflow": NOM_REGISTRE,
            "version": version,
            "run_id": infos.run_id,
            # Ce que dit le registre, sans interprétation : « models:/m-… » désigne
            # le modèle enregistré par le run d'origine. (Le champ `model_id` de
            # MLflow n'est pas toujours rempli : vide pour cette version.)
            "source": infos.source,
            "enregistre_le": enregistre_le.isoformat(timespec="seconds"),
            "exporte_le": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        },
        "environnement_export": {
            "python": platform.python_version(),
            "xgboost": xgb.__version__,
            "mlflow": mlflow.__version__,
        },
        # Ce que tout chargement de ce modèle doit retrouver.
        "non_regression": {
            "description": "3 clients de l'exemple d'entrée enregistré avec le modèle au Projet 6",
            "tolerance_absolue": TOLERANCE,
            "probabilites_reference": PROBABILITES_P6,
            "decisions_reference": DECISIONS_P6,
        },
    }


def predire_depuis_fichiers(dossier: Path, donnees: pd.DataFrame) -> pd.DataFrame:
    """Rejoue la logique de l'enveloppe du P6 à partir des SEULS fichiers exportés.

    Aucune information ne vient de l'enveloppe d'origine : si les résultats
    concordent, c'est que modele_xgboost.json et metadonnees.json suffisent.

    Le modèle est rechargé avec XGBClassifier, la même classe que l'original :
    on contrôle ici la fidélité des fichiers. La façon dont l'API chargera le
    modèle sera décidée plus tard et aura son propre test.
    """
    meta = json.loads((dossier / FICHIER_METADONNEES).read_text(encoding="utf-8"))
    modele = xgb.XGBClassifier()
    modele.load_model(dossier / FICHIER_MODELE)

    # 1) Colonnes remises dans l'ordre de l'entraînement.
    X = donnees.reindex(columns=meta["colonnes"])
    # 2) Types catégoriels restaurés avec les modalités dans leur ordre d'origine.
    for colonne, modalites in meta["categories"].items():
        X[colonne] = pd.Categorical(X[colonne], categories=modalites)
    # 3) Probabilité de défaut (colonne 1 = classe « défaut »).
    proba = modele.predict_proba(X)[:, 1]
    # 4) Décision par le seuil.
    return pd.DataFrame({
        "probabilite_defaut": proba,
        "decision": np.where(proba >= meta["seuil"], "refuse", "accorde"),
    })


def comparer(libelle: str, obtenu: pd.DataFrame, probas_attendues, decisions_attendues) -> None:
    """Compare probabilités (à la tolérance près) et décisions (à l'identique).

    En cas d'écart, arrête le script : comme l'export n'a encore été écrit que
    dans un dossier temporaire, rien n'arrive dans modele/.
    """
    ecart = float(np.max(np.abs(obtenu["probabilite_defaut"].to_numpy() - np.asarray(probas_attendues))))
    memes_decisions = obtenu["decision"].tolist() == list(decisions_attendues)
    conforme = ecart <= TOLERANCE and memes_decisions
    print(f"   {'OK   ' if conforme else 'ÉCHEC'} {libelle:<48} écart max {ecart:.1e}"
          f" · décisions identiques : {'oui' if memes_decisions else 'NON'}")
    if not conforme:
        sys.exit(f"Non-régression échouée ({libelle}). Rien n'a été écrit dans modele/.")


def main() -> None:
    arguments = lire_arguments()
    verifier_registre(arguments.tracking_uri)
    mlflow.set_tracking_uri(arguments.tracking_uri)

    print(f"1. Lecture du registre MLflow : {NOM_REGISTRE}, version {arguments.version}")
    modele_mlflow, exemple, infos = charger_depuis_registre(arguments.version)
    enveloppe = modele_mlflow.unwrap_python_model()   # l'objet ModeleScoring du P6
    if not isinstance(enveloppe.modele, xgb.XGBClassifier):
        sys.exit(f"Modèle inattendu : {type(enveloppe.modele).__name__} (XGBClassifier attendu).")
    print(f"   run {infos.run_id} · {len(enveloppe.colonnes)} colonnes"
          f" · {len(enveloppe.categories)} catégorielles · seuil {enveloppe.seuil}")

    print("2. Prédictions de l'enveloppe d'origine sur les 3 clients de référence")
    reference = modele_mlflow.predict(exemple)

    # Tout l'export se fait d'abord dans un dossier temporaire, supprimé
    # automatiquement à la sortie du bloc, y compris en cas d'échec.
    with tempfile.TemporaryDirectory() as dossier_temporaire:
        temporaire = Path(dossier_temporaire)

        print("3. Export dans un dossier temporaire")
        enveloppe.modele.save_model(temporaire / FICHIER_MODELE)
        metadonnees = construire_metadonnees(enveloppe, infos, arguments.version)
        (temporaire / FICHIER_METADONNEES).write_text(
            json.dumps(metadonnees, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )

        print("4. Non-régression : prédiction rejouée à partir des seuls fichiers exportés")
        exporte = predire_depuis_fichiers(temporaire, exemple)
        print(pd.DataFrame({
            "noté au P6": PROBABILITES_P6,
            "enveloppe": reference["probabilite_defaut"],
            "exporté": exporte["probabilite_defaut"],
            "décision": exporte["decision"],
        }).to_string(float_format=lambda v: f"{v:.7f}"))
        comparer("fichiers exportés / enveloppe d'origine",
                 exporte, reference["probabilite_defaut"], reference["decision"])
        comparer("fichiers exportés / valeurs notées au Projet 6",
                 exporte, PROBABILITES_P6, DECISIONS_P6)

        # Les fichiers copiés sont exactement ceux qui viennent d'être vérifiés.
        print(f"5. Écriture dans {DOSSIER_SORTIE.relative_to(RACINE)}/")
        DOSSIER_SORTIE.mkdir(exist_ok=True)
        for nom in (FICHIER_MODELE, FICHIER_METADONNEES):
            shutil.copy2(temporaire / nom, DOSSIER_SORTIE / nom)
            print(f"   {nom} ({(DOSSIER_SORTIE / nom).stat().st_size / 1024:.0f} Ko)")

    print("Export terminé et vérifié.")


if __name__ == "__main__":
    main()
