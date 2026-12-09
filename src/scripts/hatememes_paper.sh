#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")/../.." && pwd)
cd "$root"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
python="${PYTHON:-python}"
case "${1:-}" in
  config) extra=(--cfg job) ;;
  train)  extra=() ;;
  *) echo "Usage: bash $0 {config|train} [seed ...]" >&2; exit 2 ;;
esac
shift
# The paper reports five repetitions but does not identify the five seeds.
if (( $# == 0 )); then set -- 2024 2025 2026 2027 2028; fi
for seed in "$@"; do
  [[ "$seed" =~ ^[0-9]+$ ]] || exit 2
  for mode in text image both; do
    "$python" "$root/src/main.py" --config-name=hatememes_paper "seed=$seed" \
      "data_para.missing_type=$mode" \
      "save_path=checkpoints/hatememes/$mode/seed$seed" "${extra[@]}"
  done
done
