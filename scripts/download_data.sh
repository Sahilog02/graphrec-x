#!/usr/bin/env bash
# Convenience wrapper if you just want fresh data without retraining everything.
set -e
CATEGORY="${1:-All_Beauty}"
python -m src.data.download --category "$CATEGORY"
python -m src.data.preprocess --category "$CATEGORY"
