#!/bin/bash
# Saves your Copernicus CDS API key to ~/.cdsapirc without showing it on screen.
# Paste only the key (the long text after "key:"). A leading "key:" is removed if you paste it by mistake.
set -e
if [ -f "$HOME/.cdsapirc" ]; then
  echo "~/.cdsapirc already exists. Delete it first if you want to replace it."
  exit 1
fi
read -rsp "Paste your CDS key (hidden), then press Enter: " KEY
echo
KEY="${KEY#key:}"
KEY="$(echo "$KEY" | tr -d '[:space:]')"
if [ -z "$KEY" ]; then
  echo "Nothing was entered, so nothing was saved."
  exit 1
fi
printf 'url: https://cds.climate.copernicus.eu/api\nkey: %s\n' "$KEY" > "$HOME/.cdsapirc"
chmod 600 "$HOME/.cdsapirc"
echo "Saved ~/.cdsapirc (key length: ${#KEY} characters)."
