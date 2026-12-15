#!/bin/bash
# One-shot final test of the frozen v2 model, side by side with original and v1 (evaluation/final_test_v2.py).
# Inputs: private Kaggle datasets oi-stl10-crops-v1 (Open Images crops), or-v2-frozen (v2 best.pt),
#         or-frozen-model (v1 best.pt + baseline_original.pt).
set -euo pipefail
OI=$(dirname "$(find /kaggle/input -maxdepth 7 -type d -name validation | head -1)")
V2=$(dirname "$(find /kaggle/input -path '*or-v2-frozen*' -name best.pt | head -1)")
V1=$(dirname "$(find /kaggle/input -path '*or-frozen-model*' -name best.pt | head -1)")
STL=/kaggle/temp/stl10; EXT=/kaggle/temp/ext; OUT=/kaggle/working/out
echo "OI=$OI V1=$V1 V2=$V2"; mkdir -p "$OUT" /kaggle/temp/frozen_v2 /kaggle/temp/frozen_v1 checkpoints
python -c "from datasets import stl10; stl10.download('$STL'); print(stl10.verify('$STL'))"
cp "$V2/best.pt" /kaggle/temp/frozen_v2/; cp "$V1/best.pt" /kaggle/temp/frozen_v1/; cp "$V1/baseline_original.pt" checkpoints/baseline_original.pt
python -m evaluation.final_test_v2 --manifest reports/frozen/convnext_t160_oi_v2_s42.json --v1-run /kaggle/temp/frozen_v1 \
  --data "$STL" --ext "$EXT" --oi "$OI" --out "$OUT"
