#!/usr/bin/env bash
# Fetches SD-Turbo (fp16 weights only, about 2.6 GB) into bench/.cache/sd-turbo; resumes where it stopped.
set -e
dir="$(dirname "$0")/.cache/sd-turbo"
base=https://huggingface.co/stabilityai/sd-turbo/resolve/main
for f in model_index.json scheduler/scheduler_config.json text_encoder/config.json tokenizer/merges.txt \
  tokenizer/vocab.json tokenizer/special_tokens_map.json tokenizer/tokenizer_config.json unet/config.json \
  vae/config.json vae/diffusion_pytorch_model.fp16.safetensors text_encoder/model.fp16.safetensors \
  unet/diffusion_pytorch_model.fp16.safetensors; do
  mkdir -p "$dir/$(dirname "$f")"
  curl -sSL --retry 20 --retry-all-errors -C - -o "$dir/$f" "$base/$f"
done
echo done
