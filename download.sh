#!/usr/bin/env bash
set -euo pipefail

repo=Mia-AiLab/NemoChonk-Flash-422B-A24B-Preview-EXL3-3.0bpw
revision=049e2ade35e2faf982ccf68a7064fb4fa31823e9
hf_cli="${HF_CLI:-hf}"
cache_dir="$HOME/.cache/huggingface/hub"

exec "$hf_cli" download "$repo" --revision "$revision" --cache-dir "$cache_dir" --max-workers 4 "$@"
