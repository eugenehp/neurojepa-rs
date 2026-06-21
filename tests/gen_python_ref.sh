#!/usr/bin/env bash
# Generate cross-implementation parity references from the reference
# Neuro-JEPA PyTorch model, consumed by tests/python_parity.rs.
#
# Requires: python3 with torch + einops + timm. Writes weight/input/output
# dumps (raw little-endian f32 + meta.json) to /tmp/njpa_ref. The parity test
# skips itself when this directory is absent.
set -euo pipefail

REPO=/tmp/Neuro-JEPA
OUT=/tmp/njpa_ref
HERE="$(cd "$(dirname "$0")" && pwd)"

if [ ! -d "$REPO/src/neurojepa" ]; then
  git clone --depth 1 https://github.com/NYUMedML/Neuro-JEPA "$REPO"
fi
mkdir -p "$OUT"

export PYTHONPATH="$REPO/src"
python3 "$HERE/python_ref/dump_encoder.py"
python3 "$HERE/python_ref/dump_moe.py"
python3 "$HERE/python_ref/dump_predictor.py"
python3 "$HERE/python_ref/dump_pooler.py"
python3 "$HERE/python_ref/dump_moe_encoder.py"
echo "[gen_python_ref] wrote references to $OUT"
