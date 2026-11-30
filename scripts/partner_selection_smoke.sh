#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 2 ]]; then
  echo "Usage: bash scripts/partner_selection_smoke.sh BANK_JSON POOL_NAME" >&2
  exit 2
fi

bank_path=$1
pool_name=$2

python -m experiments.partner_selection.cli plan \
  --bank "$bank_path" --pool "$pool_name" --budget-updates 4

python -m experiments.partner_selection.cli suite \
  --bank "$bank_path" --pool "$pool_name" --seed 0 \
  --method ft --num-envs 8 --num-steps 50 \
  --old-stage-updates 1 --budget-updates 4 \
  --eval-episodes 2 --probe-episodes 2 \
  --out results/partner_selection_smoke

