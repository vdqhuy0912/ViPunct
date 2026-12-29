#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
data=${DATA:-data/wiki_vi/corpus.jsonl}
config=${CONFIG:-configs/small.yaml}
variant=$(basename "$config" .yaml)
out=${OUT:-artifacts/wiki_$variant}
if [[ ! -s "$data" && ! -d "$data" ]]; then
    echo "Missing $data. Copy corpus.jsonl or build it following data/README.md." >&2
    exit 1
fi
exec uv run --locked vipunct train --data "$data" --out "$out" \
  --config "$config" --device "${DEVICE:-auto}" --precision "${PRECISION:-auto}" \
  --epochs "${EPOCHS:-30}" --batch-size "${BATCH_SIZE:-128}" --num-workers "${WORKERS:-4}" \
  --log-every "${LOG_EVERY:-10}" --patience "${PATIENCE:-5}" "$@"
