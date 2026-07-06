#!/usr/bin/env bash
set -euo pipefail

python -m codire.train --config configs/ddi_plain_pubmedbert_7ep.json
python -m codire.train --config configs/ddi_hard_swap_pubmedbert_7ep.json
python -m codire.train --config configs/ddi_spo_pubmedbert_7ep.json
python -m codire.train --config configs/ddi_symmetric_pair_pubmedbert_7ep.json
python -m codire.train --config configs/ddi_full_distill_pubmedbert_7ep.json

python scripts/analyze_ddi_consistency.py \
  --methods plain,hard_swap,spoeq,symmetric_pair,distill_full \
  --out-dir analysis/ddi_consistency
