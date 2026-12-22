# ─────────────────────────────────────────────────────────────────────────────
# Image Docker de l'API de scoring
#
# Construction en deux étapes :
#   1. « construction » : uv installe les dépendances de production, avec
#      exactement les versions de uv.lock, dans l'environnement /app/.venv ;
#   2. image finale : on ne garde que cet environnement, le code de l'API et le
#      modèle. uv et les outils de développement (pytest, MLflow…) n'y entrent pas.
#
# Construire :  docker build -t scoring-credit .
# Lancer     :  docker run --rm -p 8000:8000 scoring-credit
#
# Les images de base sont épinglées par leur EMPREINTE (sha256:…), l'étiquette
# restant écrite devant pour la lisibilité : Docker utilise l'empreinte, qui
# désigne un contenu unique et immuable. Une étiquette, elle, peut être déplacée
# (les images Python officielles sont reconstruites sous la même étiquette à
# chaque correctif de Debian). L'image testée est ainsi exactement celle qui
# sera déployée ; une mise à jour se fait volontairement, en changeant
# l'empreinte, et le pipeline vérifie alors que tout fonctionne encore.
# Chaque empreinte désigne un index multi-plateformes (linux/amd64 et
# linux/arm64 notamment).
# ─────────────────────────────────────────────────────────────────────────────

# ── Étape 1 : construction de l'environnement ────────────────────────────────
# Même version de Python que les tests et que l'enregistrement du modèle.
FROM python:3.11.16-slim@sha256:e41613d42d4891e4930f79523f93f81bbc7632584ec65e36ab055f41a800b41e AS construction

# uv, copié depuis son image officielle, à la même version que sur le poste de
# développement et dans le pipeline.
COPY --from=ghcr.io/astral-sh/uv:0.12.5@sha256:e85be844203885286c60ffad8a858d48afb6c5a5c237ca0e67f12e74b8f174b1 /uv /bin/uv

# Réglages de uv dans l'image :
# - UV_PYTHON_DOWNLOADS=0 : utiliser le Python de l'image, ne jamais en
#   télécharger un autre. L'image finale part de la même base : l'environnement
#   copié y retrouvera exactement le même Python ;
# - UV_COMPILE_BYTECODE=1 : compiler le code Python dès l'installation, pour que
#   le conteneur démarre plus vite ;
# - UV_LINK_MODE=copy : copier les fichiers plutôt que de créer des liens
#   (évite un avertissement de uv dans un conteneur).
ENV UV_PYTHON_DOWNLOADS=0 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy

WORKDIR /app

# On copie D'ABORD la seule liste des dépendances. Tant que pyproject.toml et
# uv.lock ne changent pas, Docker réutilise depuis son cache la couche suivante
# (l'installation), même si le code de l'API a changé.
COPY pyproject.toml uv.lock ./

# Installer les dépendances de PRODUCTION seulement (--no-dev), avec exactement
# les versions de uv.lock (--locked : échoue si le verrou n'est plus à jour).
RUN uv sync --locked --no-dev

# ── Étape 2 : image finale ───────────────────────────────────────────────────
# Même base que l'étape 1, à la même empreinte.
FROM python:3.11.16-slim@sha256:e41613d42d4891e4930f79523f93f81bbc7632584ec65e36ab055f41a800b41e

# - PATH : les programmes de l'environnement (uvicorn…) sont trouvés en premier ;
# - PYTHONUNBUFFERED=1 : les lignes du journal s'affichent immédiatement.
ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONUNBUFFERED=1

WORKDIR /app

# Un utilisateur sans privilèges pour faire tourner l'API : si elle était
# compromise, l'attaquant n'aurait pas les droits d'administrateur du conteneur.
RUN useradd --uid 10001 --no-create-home --shell /usr/sbin/nologin scoring

# L'environnement installé à l'étape 1, puis le code et le modèle : seulement le
# nécessaire. Ces fichiers appartiennent à l'administrateur (root) : le service
# peut les lire, mais pas les modifier.
COPY --from=construction /app/.venv /app/.venv
COPY api/ ./api/
COPY modele/ ./modele/

# La version du code (le commit), fournie par le pipeline au moment de la
# construction : docker build --build-arg VERSION_CODE=<commit> …
# L'API l'annonce dans /health. Sans cette option (construction sur un poste de
# développement), elle vaut « inconnue ».
# Placée APRÈS les copies : elle change à chaque commit, et Docker refait toutes
# les couches qui la suivent. Les couches lourdes (environnement, code, modèle)
# restent ainsi réutilisables depuis le cache.
ARG VERSION_CODE=inconnue
ENV VERSION_CODE=${VERSION_CODE}

USER scoring

# Le port d'écoute par défaut (indication pour qui lance le conteneur).
EXPOSE 8000

# Un seul processus uvicorn : une seule copie du modèle en mémoire.
# --host 0.0.0.0 : écouter sur toutes les interfaces du conteneur. Avec
# 127.0.0.1, l'API ne serait joignable que depuis l'intérieur du conteneur.
#
# Le port : celui de la variable d'environnement PORT si elle existe, 8000
# sinon. Les plateformes de déploiement (Render, Google Cloud Run, Heroku…)
# indiquent ainsi à chaque service le port sur lequel il doit écouter.
# - La commande passe par un petit shell (sh -c), seul capable de lire PORT et
#   d'appliquer la valeur par défaut ${PORT:-8000} ;
# - « exec » REMPLACE ce shell par uvicorn : uvicorn reste le processus n° 1 du
#   conteneur et reçoit directement la demande d'arrêt (docker stop, ou la
#   plateforme lors d'un redéploiement). Sans « exec », le shell la recevrait
#   et uvicorn serait tué de force au bout de 10 secondes.
CMD ["sh", "-c", "exec uvicorn api.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
