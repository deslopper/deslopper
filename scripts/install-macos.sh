#!/bin/bash
set -euo pipefail

usage() {
    cat <<'EOF'
Usage: bash scripts/install-macos.sh [--codex]
Install Deslopper in .venv, prepare the language resources, and run deep validation.
The six analysis checkpoints total about 6.6 GB, plus parser and Python packages.
Set PYTHON to a Python 3.11 or 3.12 executable. With --codex, CODEX_BIN may
point to a Codex CLI executable outside PATH.
EOF
}

with_codex=false
case "${1:-}" in
    "") ;;
    --help|-h) usage; exit 0 ;;
    --codex) with_codex=true ;;
    *) usage >&2; exit 2 ;;
esac
if (( $# > 1 )); then usage >&2; exit 2; fi
if [[ "$(uname -s)" != Darwin ]]; then
    echo 'This installer runs on macOS. See README.md for other systems.' >&2
    exit 1
fi

cd "$(dirname "$0")/.."
if [[ -z "${PYTHON:-}" ]]; then
    for candidate in python3.11 python3.12 python3; do
        if command -v "$candidate" >/dev/null; then PYTHON="$candidate"; break; fi
    done
fi
if ! "${PYTHON:-python3}" -c 'import sys; sys.exit(sys.version_info[:2] not in ((3, 11), (3, 12)))'; then
    echo 'Install Python 3.11 or 3.12 and set PYTHON to its executable.' >&2
    exit 1
fi

if "$with_codex"; then
    codex_bin="${CODEX_BIN:-$(command -v codex || true)}"
    if [[ -z "$codex_bin" ]]; then
        for apps in /Applications "$HOME/Applications"; do
            for app in Codex ChatGPT; do
                candidate="$apps/$app.app/Contents/Resources/codex"
                if [[ -x "$candidate" ]]; then codex_bin="$candidate"; break 2; fi
            done
        done
    fi
    if [[ -z "$codex_bin" || ! -x "$codex_bin" ]]; then
        echo 'Set CODEX_BIN to the full path of your Codex CLI executable, or install the CLI from https://developers.openai.com/codex/cli/.' >&2
        exit 1
    fi
    "$codex_bin" plugin --help >/dev/null
fi

echo 'Preparing .venv. The six analysis checkpoints total about 6.6 GB, plus parser and Python packages.'
if [[ ! -e .venv ]]; then "$PYTHON" -m venv .venv; fi
python=.venv/bin/python
if ! "$python" -c 'import sys; sys.exit(sys.version_info[:2] not in ((3, 11), (3, 12)))'; then
    echo 'The existing .venv needs Python 3.11 or 3.12. Use a fresh checkout to keep it intact.' >&2
    exit 1
fi
"$python" -m pip install --upgrade pip certifi
if [[ -z "${SSL_CERT_FILE:-}" ]]; then
    SSL_CERT_FILE="${REQUESTS_CA_BUNDLE:-$("$python" -m certifi)}"
    export SSL_CERT_FILE
fi
"$python" -m pip install '.[analysis,hub]'
"$python" -m pip check

for model in en_core_web_sm en_core_web_trf; do
    echo "Checking spaCy model $model"
    if ! "$python" -c 'import importlib.util, sys; sys.exit(importlib.util.find_spec(sys.argv[1]) is None)' "$model"; then
        "$python" -m spacy download "$model"
    fi
done

echo 'Preparing NLTK corpora and the constituency and dependency parsers'
"$python" - <<'PY'
import benepar
import nltk
import stanza

for name in ("wordnet", "cmudict", "stopwords"):
    nltk.download(name, raise_on_error=True)
benepar.download("benepar_en3", raise_on_error=True)
stanza.download("en", processors="tokenize,pos,lemma,depparse")
PY

export PATH="$PWD/.venv/bin:$PATH"
revision=ac1c701c31c09d534d01c42c498cd41035136416
for group in corpus evidence; do
    echo "Preparing Deslopper $group"
    deslopper fetch "$group" --repo Deslopper/deslopper-corpus --revision "$revision"
done

echo 'Checking dependencies and running deep validation'
deslopper doctor --deep
if "$with_codex"; then
    "$codex_bin" plugin marketplace add "$PWD/plugins/native"
    "$codex_bin" plugin add deslopper@deslopper-tools
fi
echo 'For subsequent commands, run: source .venv/bin/activate'
