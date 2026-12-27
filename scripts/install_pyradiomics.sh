#!/usr/bin/env bash
# Installs PyRadiomics (used by Ticket 04's src/radiomics_engine/), working
# around two real upstream packaging defects in pyradiomics 3.1.0 — neither
# specific to this repo or this machine:
#
#   1. Its published PyPI sdist is missing radiomics/src/*.h headers needed
#      to compile its C extensions, so `pip install pyradiomics` cannot
#      build it from source on any Python version; PyPI only has prebuilt
#      wheels up to Python 3.9.
#   2. Its vendored versioneer.py calls configparser.SafeConfigParser,
#      removed in Python 3.12.
#
# This script clones the real GitHub source (which has the headers),
# patches the one removed API call, and installs with
# --no-build-isolation (so pip uses the already-installed numpy rather
# than trying, and failing, to fetch a fresh one into an isolated build
# env — pyradiomics' own build backend doesn't declare numpy as a
# build-time requirement).

set -euo pipefail

VERSION="${1:-v3.1.0}"
WORKDIR="$(mktemp -d)"
trap 'rm -rf "$WORKDIR"' EXIT

pip install --quiet numpy versioneer wheel SimpleITK PyWavelets pykwalify six

git clone --quiet --depth 1 --branch "$VERSION" \
    https://github.com/AIM-Harvard/pyradiomics.git "$WORKDIR/pyradiomics"
sed -i 's/configparser\.SafeConfigParser()/configparser.ConfigParser()/' \
    "$WORKDIR/pyradiomics/versioneer.py"

pip install --no-build-isolation "$WORKDIR/pyradiomics"
