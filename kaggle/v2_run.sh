#!/bin/bash
# Dataset-v2 run on Kaggle 2x T4: fetch STL-10, rebuild the near-duplicate exclusion list (deterministic),
# train one config with DDP, then run the standard validation report.
#   bash kaggle/v2_run.sh <config> <run_name> [--set key=value ...]
set -euo pipefail
CFG=$1; NAME=$2; shift 2
OI=$(dirname "$(find /kaggle/input -maxdepth 7 -type d -name validation | head -1)")
STL=/kaggle/temp/stl10; EXT=/kaggle/temp/ext; OUT=/kaggle/working/out
echo "Open Images crops root: $OI"; mkdir -p "$OUT"
python -c "from datasets import stl10; stl10.download('$STL'); print(stl10.verify('$STL'))"
if [ ! -s datasets/splits/openimages_v1_exclude.json ]; then
  python -m datasets.openimages dedup --root "$OI" --stl "$STL" --pairs "$OUT/dedup_top_pairs.json"
fi
cp datasets/splits/openimages_v1_exclude.json "$OUT/"
python -m training.train_ddp --config "$CFG" --data "$STL" --oi "$OI" --out "$OUT/$NAME" "$@"
python -m training.validate --run "$OUT/$NAME" --data "$STL" --ext "$EXT"
