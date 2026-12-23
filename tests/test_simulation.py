"""Tests UNITAIRES de la préparation du trafic simulé (scripts/simuler_trafic.py).

Le jeu du Projet 6 n'est pas dans le dépôt : ces tests fabriquent une petite « référence »
à partir de l'exemple « crédit accordé » du contrat, en faisant varier l'âge et les scores
externes. Ils vérifient que la dérive injectée est exactement celle annoncée, et surtout
que les demandes restent COHÉRENTES : une dérive mal simulée fausserait toute l'analyse.
L'envoi à l'API, lui, est vérifié par un essai réel (README).
"""

import math

import numpy as np
import pandas as pd
import pytest

from scripts.simuler_trafic import (
    AGE_JEUNE_JOURS, choisir_invalides, est_valide, periode_avec_derive, periode_temoin,
    recalculer_sources_externes, rendre_invalide, vers_demande,
)


@pytest.fixture
def reference(exemples) -> pd.DataFrame:
    """400 clients fabriqués à partir de l'exemple « accordé » : moitié de moins de 35 ans,
    des scores externes variés (parfois vides), un identifiant et un résultat."""
    base = exemples["accorde"]["demande"]
    hasard = np.random.default_rng(0)
    lignes = []
    for i in range(400):
        client = dict(base)
        client["DAYS_BIRTH"] = int(-9000 - 10 * i) if i < 200 else int(-14000 - 30 * i)
        for nom in ("EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3"):
            client[nom] = None if hasard.random() < 0.2 else float(hasard.uniform(0.05, 0.95))
        client["SK_ID_CURR"], client["TARGET"] = 100000 + i, int(i % 12 == 0)
        lignes.append(client)
    return recalculer_sources_externes(pd.DataFrame(lignes))


# ── Recalcul des variables dérivées des scores externes ────────────────────

def test_recalcul_comme_au_projet_6():
    """Prouve que moyenne, nombre et écart-type des scores sont calculés sur les seuls scores
    disponibles, comme au Projet 6, y compris dans les cas limites (1 score : écart-type vide ;
    aucun score : moyenne vide, nombre 0).
    Risque couvert : des clients « impossibles », dont la moyenne ne correspond plus aux scores."""
    clients = pd.DataFrame({
        "EXT_SOURCE_1": [0.2, None, None],
        "EXT_SOURCE_2": [0.4, 0.6, None],
        "EXT_SOURCE_3": [0.9, None, None],
    })
    r = recalculer_sources_externes(clients)
    assert r["EXT_SOURCES_MEAN"].iloc[0] == pytest.approx(0.5)
    assert r["EXT_SOURCES_STD"].iloc[0] == pytest.approx(pd.Series([0.2, 0.4, 0.9]).std())
    assert list(r["EXT_SOURCES_COUNT"]) == [3, 1, 0]
    assert r["EXT_SOURCES_MEAN"].iloc[1] == pytest.approx(0.6) and math.isnan(r["EXT_SOURCES_STD"].iloc[1])
    assert math.isnan(r["EXT_SOURCES_MEAN"].iloc[2])


# ── Période 1 : témoin ─────────────────────────────────────────────────────

def test_periode_temoin_sans_modification(reference):
    """Prouve que la période témoin contient de vrais clients, inchangés, et reproductibles
    avec la même graine.
    Risque couvert : une période « de référence » qui contiendrait déjà une dérive."""
    p1 = periode_temoin(reference, 100, graine=1)
    assert len(p1) == 100
    pd.testing.assert_frame_equal(p1, reference.loc[p1.index])
    pd.testing.assert_frame_equal(p1, periode_temoin(reference, 100, graine=1))


# ── Période 2 : la dérive injectée est exactement celle annoncée ────────────

def test_periode_avec_derive(reference):
    """Prouve que la période 2 contient la part de jeunes demandée, que la part de clients sans
    EXT_SOURCE_3 est proche de celle demandée, que leurs variables dérivées sont recalculées, et
    que rien d'autre n'est modifié.
    Risque couvert : une dérive différente de celle annoncée, ou des lignes incohérentes."""
    p2 = periode_avec_derive(reference, 100, graine=3, part_jeunes=0.6, part_sans_ext3=0.5)
    assert len(p2) == 100
    assert (p2["DAYS_BIRTH"] > -AGE_JEUNE_JOURS).sum() == 60
    assert 0.35 <= p2["ext3_retire"].mean() <= 0.65
    assert p2.loc[p2["ext3_retire"], "EXT_SOURCE_3"].isna().all()
    # Variables dérivées : cohérentes avec les scores, ligne par ligne.
    attendu = recalculer_sources_externes(p2)
    for nom in ("EXT_SOURCES_MEAN", "EXT_SOURCES_COUNT", "EXT_SOURCES_STD"):
        assert np.allclose(p2[nom], attendu[nom], equal_nan=True)
    # Le reste de chaque client est inchangé.
    autres = [c for c in reference.columns if c not in ("EXT_SOURCE_3", "EXT_SOURCES_MEAN",
                                                         "EXT_SOURCES_COUNT", "EXT_SOURCES_STD")]
    pd.testing.assert_frame_equal(p2[autres], reference.loc[p2.index, autres])


# ── Conversion en demande, et demandes invalides ───────────────────────────

def test_demandes_valides_selon_le_contrat(reference):
    """Prouve que chaque client, témoin ou modifié, devient une demande acceptée par les règles de
    l'API, avec les bons types (vide → null).
    Risque couvert : des refus (422) dus à la simulation elle-même, qui gonfleraient le taux d'erreur."""
    p2 = periode_avec_derive(reference, 50, graine=5)
    for _, client in p2.iterrows():
        demande = vers_demande(client)
        assert len(demande) == 535 and est_valide(demande)
    sans_ext3 = vers_demande(p2[p2["ext3_retire"]].iloc[0])
    assert sans_ext3["EXT_SOURCE_3"] is None
    assert isinstance(sans_ext3["EXT_SOURCES_COUNT"], int)


@pytest.mark.parametrize("rang", [0, 1], ids=["champ manquant", "revenu de 0"])
def test_demande_rendue_invalide(exemples, rang):
    """Prouve que chaque défaut introduit rend la demande invalide selon le contrat (422 attendu).
    Risque couvert : un taux d'erreur simulé qui n'en serait pas un."""
    demande, defaut = rendre_invalide(exemples["accorde"]["demande"], rang)
    assert not est_valide(demande)
    assert defaut in ("champ AMT_CREDIT manquant", "revenu de 0")
    assert est_valide(exemples["accorde"]["demande"])  # l'original n'est pas modifié


def test_part_des_demandes_invalides():
    """Prouve que 3 % de 1 000 demandes donnent exactement 30 demandes invalides, distinctes."""
    positions = choisir_invalides(1000, 0.03, graine=7)
    assert len(positions) == 30 and all(0 <= p < 1000 for p in positions)
