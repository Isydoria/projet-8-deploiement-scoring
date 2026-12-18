"""Tests UNITAIRES de la cohérence entre le règlement et le modèle.

Le règlement (modele/contrat_entree.json) dit à l'API quelles variables contrôler ; les
métadonnées (modele/metadonnees.json) disent au modèle quelles variables lire. Les deux
doivent parler EXACTEMENT des mêmes variables : sinon, l'API contrôlerait une chose et le
modèle en lirait une autre, sans aucune erreur visible.
"""

import hashlib

from api.modele import DOSSIER_MODELE


def test_reglement_decrit_exactement_les_colonnes_du_modele(contrat, modele):
    """Prouve que le règlement décrit les 535 colonnes du modèle, ni plus ni moins, dans
    le même ordre. Risque couvert : une variable contrôlée par l'API mais ignorée par le
    modèle, ou l'inverse."""
    assert list(contrat["variables"]) == modele.colonnes


def test_variables_categorielles_coherentes(contrat, modele):
    """Prouve que les variables catégorielles du règlement sont celles du modèle, avec les
    mêmes modalités autorisées. Risque couvert : l'API accepterait une modalité que le
    modèle ne connaît pas, ou refuserait une modalité qu'il connaît."""
    categorielles = {
        nom: regle["modalites"]
        for nom, regle in contrat["variables"].items()
        if regle["type"] == "categorie"
    }
    assert categorielles == modele.categories


def test_reglement_genere_pour_ces_metadonnees(contrat):
    """Prouve que le règlement a été généré à partir des métadonnées ACTUELLES du modèle :
    l'empreinte SHA-256 enregistrée par le script du contrat doit être celle du fichier
    présent dans le dépôt. Risque couvert : un modèle réexporté sans régénérer le
    règlement (il faudrait alors relancer scripts/generer_contrat.py)."""
    empreinte = hashlib.sha256((DOSSIER_MODELE / "metadonnees.json").read_bytes()).hexdigest()
    assert contrat["tracabilite"]["modele"]["sha256_metadonnees"] == empreinte
