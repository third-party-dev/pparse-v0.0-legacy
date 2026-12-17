#!/usr/bin/env bash
# Download the public Paddle samples listed in Netron's test/models.json into an EMPTY directory.
# Licences are unknown (user attachments to Netron issues): keep them out of the repository.
# Usage: fetch_public_samples.sh DEST_DIR
set -euo pipefail
dest=${1:?destination directory}
mkdir -p "$dest/dl" "$dest/x"
cd "$dest/dl"
gh=https://github.com/lutzroeder/netron/files
ua=https://github.com/user-attachments/files
for u in 8748319/ch_ppocr_mobile_v2.0_det_infer.zip 8882903/emb.pdparams.zip 8548969/paddle_example.zip \
         8882900/adam.pdopt.zip 8748332/critic.pdparams.zip 4985730/recognize_digits_multilayer_perceptron_model.zip \
         5551009/recognize_digits_multilayer_perceptron_weights.tar.zip 5160568/tranformer_base.zip \
         7272515/squeezenet1.1.nb.zip 8932893/ckpt_precompile_20.nb.zip 8886768/det_monitor.nb.zip \
         3021210/with_dummy_tensor_type.zip 3021211/without_tensor_type.zip 5485296/assign.pbtxt.zip \
         7084134/lite_naive_model_opt.nb.tar.gz; do
  curl -sSL --max-filesize 60000000 -o "$(basename "$u")" "$gh/$u"
done
for u in 18105171/if_net.json 18213718/empty_list.json 18105172/ir_model.json 18105174/for_net.json \
         18105173/while_net.json 18105175/model_pylayer.json 19405445/fluid.pbtxt.zip; do
  curl -sSL -o "$(basename "$u")" "$ua/$u"
done
cd "$dest/x"
for z in ../dl/*.zip; do d=$(basename "$z" .zip); mkdir -p "$d"; (cd "$d" && unzip -oq "../$z"); done
tar xzf ../dl/lite_naive_model_opt.nb.tar.gz 2>/dev/null
cp ../dl/*.json .
sha256sum $(find . -type f | sort)
