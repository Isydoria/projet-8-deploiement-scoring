"""Tests UNITAIRES du module du modèle (api/modele.py).

Le module ne connaît ni le réseau ni FastAPI : on le teste seul, sans démarrer l'API.
Chaque test indique ce qu'il prouve et le risque qu'il couvre.
"""

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from api.modele import DOSSIER_MODELE, ModeleScoring


# ── U1. Chargement ──────────────────────────────────────────────────────────

def test_chargement_lit_les_fichiers_du_depot(modele):
    """Prouve que les fichiers du dépôt sont bien lus.
    Risque couvert : un fichier du modèle modifié ou mal exporté."""
    assert modele.version == "scoring-credit v1"
    assert modele.seuil == 0.51
    assert len(modele.colonnes) == 535
    assert len(modele.categories) == 14
    # Toute variable catégorielle doit être une colonne du modèle.
    assert set(modele.categories) <= set(modele.colonnes)


# ── U2. Fichier absent ──────────────────────────────────────────────────────

def test_dossier_sans_modele_leve_une_erreur(tmp_path):
    """Prouve que le chargement s'arrête net s'il manque un fichier (« échouer tôt »).
    Risque couvert : un serveur qui démarrerait sans modèle.
    `tmp_path` est une fixture fournie par pytest : un dossier temporaire vide."""
    with pytest.raises(FileNotFoundError):
        ModeleScoring.charger(tmp_path)


# ── U3. Seuil, à la frontière ───────────────────────────────────────────────

@pytest.mark.parametrize(
    ("score", "decision_attendue"),
    [
        (0.51, "refuse"),          # pile sur le seuil : refus (la règle est « ≥ »)
        (0.5099999, "accorde"),    # juste en dessous
        (0.0, "accorde"),
        (1.0, "refuse"),
    ],
)
def test_decision_selon_le_seuil(modele, score, decision_attendue):
    """Prouve la règle métier exacte, y compris à la frontière.
    Risque couvert : un « > » écrit à la place d'un « ≥ », l'erreur classique."""
    assert modele.decider(score) == decision_attendue


# ── U4. Mise en forme des données ───────────────────────────────────────────

def test_colonnes_dans_le_desordre_donnent_le_meme_score(modele, exemples):
    """Prouve que l'ordre d'arrivée des colonnes n'a aucun effet.
    Risque couvert : XGBoost lit les variables par leur POSITION ; sans remise en ordre,
    le score serait faux (décalage entre entraînement et production)."""
    demande = pd.DataFrame([exemples["accorde"]["demande"]])
    a_l_envers = demande[list(reversed(demande.columns))]
    assert modele.scores(a_l_envers)[0] == modele.scores(demande)[0]


def test_null_devient_une_valeur_manquante(modele, exemples):
    """Prouve qu'un `null` reçu en JSON est traité comme une valeur manquante (NaN),
    exactement comme à l'entraînement, et pas comme 0 ou comme du texte.
    Risque couvert : un vide mal interprété, qui fausserait le score en silence."""
    avec_null = dict(exemples["accorde"]["demande"], EXT_SOURCE_2=None)
    avec_nan = dict(exemples["accorde"]["demande"], EXT_SOURCE_2=np.nan)
    X = modele.preparer(pd.DataFrame([avec_null]))
    assert pd.api.types.is_float_dtype(X["EXT_SOURCE_2"])
    assert X["EXT_SOURCE_2"].isna().all()
    assert modele.scores(pd.DataFrame([avec_null]))[0] == modele.scores(pd.DataFrame([avec_nan]))[0]


def test_variables_categorielles_transmises_comme_categories(modele, exemples):
    """Prouve que chaque variable catégorielle arrive au modèle avec le type « catégorie »
    qu'exige XGBoost, et sa valeur intacte (ou vide si elle était `null`).
    Risque couvert : une variable catégorielle transmise comme du simple texte.
    (L'ordre des modalités, lui, n'a pas d'effet : XGBoost 3.2 retrouve chaque valeur
    par son nom. Le tester reviendrait à tester un détail sans conséquence.)"""
    demande = exemples["accorde"]["demande"]
    X = modele.preparer(pd.DataFrame([demande]))
    for nom in modele.categories:
        assert isinstance(X[nom].dtype, pd.CategoricalDtype)
        if demande[nom] is None:
            assert X[nom].isna().all()
        else:
            assert X[nom].iloc[0] == demande[nom]


# ── Non-régression des scores (version unitaire) ────────────────────────────

@pytest.mark.parametrize("cle", ["accorde", "refuse"])
def test_scores_des_exemples_inchanges(modele, exemples, cle):
    """Prouve que le modèle et la mise en forme n'ont pas changé : chaque exemple FICTIF
    redonne exactement le score enregistré dans le règlement, et la décision attendue.
    Risque couvert : un changement de score passé inaperçu (test de non-régression)."""
    exemple = exemples[cle]
    score = float(modele.scores(pd.DataFrame([exemple["demande"]]))[0])
    assert score == exemple["probabilite_attendue"]
    assert modele.decider(score) == exemple["decision_attendue"]


# ── Justesse sur les 3 clients du Projet 6 (local seulement) ───────────────
# Les données de ces clients ne sont PAS dans le dépôt (vraies données, non publiées).
# Le test tourne sur un poste où le Projet 6 est présent, à côté de ce dépôt ; ailleurs,
# notamment dans le pipeline CI/CD, il est sauté et affiché « skipped ».

FICHIER_CLIENTS_P6 = (
    DOSSIER_MODELE.parent.parent / "Projet_6" / "mlartifacts" / "models"
    / "m-53d9ae1c457a4d6ba348a788a7319e68" / "artifacts" / "input_example.json"
)


@pytest.mark.skipif(
    not FICHIER_CLIENTS_P6.is_file(),
    reason="données du Projet 6 absentes (normal dans le pipeline) : justesse prouvée à l'export",
)
def test_justesse_sur_les_clients_du_projet_6(modele):
    """Prouve la JUSTESSE : comparaison avec des valeurs indépendantes de notre code,
    les probabilités d'origine du Projet 6. Risque couvert : une erreur de mise en forme
    que les scores enregistrés des exemples, calculés par notre propre code, ne verraient pas."""
    reference = json.loads((DOSSIER_MODELE / "metadonnees.json").read_text(encoding="utf-8"))["non_regression"]
    exemple = json.loads(FICHIER_CLIENTS_P6.read_text())
    # Les valeurs manquantes du fichier (NaN) deviennent None, comme un `null` reçu par l'API.
    clients = pd.DataFrame([
        {col: (None if isinstance(x, float) and math.isnan(x) else x) for col, x in zip(exemple["columns"], ligne)}
        for ligne in exemple["data"]
    ])
    scores = modele.scores(clients)
    ecart = float(np.max(np.abs(scores - np.array(reference["probabilites_reference"]))))
    assert ecart <= reference["tolerance_absolue"]
    assert [modele.decider(float(s)) for s in scores] == reference["decisions_reference"]
