#!/bin/bash
# Full VolDiT training pipeline of the paper for one data set:
#   canvas NIfTI export -> KL autoencoder -> latent encoding of all splits -> scale factor -> DiT -> endpoint fine-tuning.
# Usage: VOLDIT_DIR=/path/to/patched/voldit bash train.sh <sr23brain|sr23pelvis|sr25|wmh> <data_root> <work_dir>
# Outputs: <work_dir>/ae/final_model.pth            (= <ds>_VolDiT_ae.pth)
#          <work_dir>/ft_B/ft_<updates>.pth         (= <ds>_VolDiT_dit.pth)
# Single GPU. Set PY to the python of the VolDiT environment (default: python).
set -euo pipefail
DS=$1; ROOT=$(realpath "$2"); W=$3; mkdir -p "$W"; W=$(realpath "$W")
HERE=$(cd "$(dirname "$0")" && pwd); PY=${PY:-python}
VS=$(realpath "${VOLDIT_DIR:?set VOLDIT_DIR to the patched VolDiT clone}")
AE_CFG=$HERE/configs/${DS}_ae.yaml; DIT_CFG=$HERE/configs/${DS}_dit.yaml
read -r EPOCH UPD SAVE BS < <(cd "$HERE" && $PY -c "from common import DATASETS as D; d = D['$DS']; print(d['dit_epoch'], d['ft_updates'], d['ft_save'], d['enc_bs'])")

# 1. padded canvases as NIfTI + id lists
(cd "$HERE" && $PY prepare.py --dataset "$DS" --root "$ROOT" --work "$W")

cd "$VS"
# 2. KL autoencoder on source and target images (resumes from <work>/ae/last_checkpoint.pth if present)
$PY src/scripts/train_vqgan.py --config "$AE_CFG" --output_dir "$W" --run_name ae \
    --training_ids "$W/ae_train.csv" --validation_ids "$W/ae_val.csv"

# 3. posterior-mean latents of every split (fp32)
for sp in train val test; do for m in src tgt; do
  $PY -c "import pandas as pd; d = pd.read_csv('$W/pairs_$sp.csv'); pd.DataFrame({'image': d['$m']}).to_csv('$W/ids_${sp}_$m.csv', index=False)"
  $PY src/scripts/encode_images.py --csv "$W/ids_${sp}_$m.csv" --output_dir "$W/lat_${sp}_$m" \
      --vqvae_ckpt "$W/ae/final_model.pth" --config "$AE_CFG" --batch_size "$BS"
done; done
# DiT id lists: image = target latent, t1w = source latent (the column name cond_key of the DiT config)
$PY - <<PY
import glob, pandas as pd
for sp in ("train", "val", "test"):
    t = sorted(glob.glob("$W/lat_%s_tgt/*.pt" % sp)); s = sorted(glob.glob("$W/lat_%s_src/*.pt" % sp))
    assert [p.split("/")[-1] for p in t] == [p.split("/")[-1] for p in s] and t
    pd.DataFrame({"image": t, "t1w": s}).to_csv("$W/dit_%s.csv" % sp, index=False)
PY

# 4. scale factor = 1 / std of the training target latents, written into a copy of the DiT config
SF=$($PY src/scripts/compute_scale_factor.py --latents_csv "$W/dit_train.csv" 2>&1 | grep "scale_factor =" | awk '{print $3}')
echo "scale_factor $SF (released model: $(grep scale_factor "$DIT_CFG" | awk '{print $2}'))"
sed "s/^  scale_factor: .*/  scale_factor: $SF/" "$DIT_CFG" > "$W/dit.yaml"

# 5. DiT (v-prediction, 300-step cosine schedule, source latent concatenated to the input)
$PY src/scripts/train_dit.py --config "$W/dit.yaml" --output_dir "$W" --run_name dit \
    --training_ids "$W/dit_train.csv" --validation_ids "$W/dit_val.csv"

# 6. endpoint fine-tuning of the final time step from the last DiT epoch
cd "$HERE"
$PY finetune_endpoint.py --cfg "$W/dit.yaml" --ckpt "$W/dit/checkpoint_epoch_$EPOCH.pth" --train_csv "$W/dit_train.csv" \
    --out_dir "$W/ft_B" --updates "$UPD" --save_at "$SAVE" --seed 42 --voldit "$VS"
echo "VOLDIT_TRAIN_DONE $DS: $W/ae/final_model.pth $W/ft_B/ft_$UPD.pth"
