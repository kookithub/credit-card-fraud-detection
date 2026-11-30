# usage: . src/tools/kg.sh
# Loads the Kaggle API token from a file outside the repo (default ~/.config/kaggle_api_token.txt,
# override with KAGGLE_TOKEN_FILE) and defines $K for the Kaggle CLI.
TOKEN_FILE="${KAGGLE_TOKEN_FILE:-$HOME/.config/kaggle_api_token.txt}"
export KAGGLE_API_TOKEN="$(sed 's/^[^=]*= *//' "$TOKEN_FILE" | tr -d '\r\n')"
export PYTHONIOENCODING=utf-8
K="python -m kaggle"
