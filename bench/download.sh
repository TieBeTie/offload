#!/usr/bin/env bash
# Fetches the three models of bench/run.py into bench/.cache (SD-Turbo fp16 2.6 GB, Whisper small and BLIP base about
# 1 GB each); resumes where it stopped.
set -e
get() { # repo, dir, files...
  repo=$1; dir="$(dirname "$0")/.cache/$2"; shift 2
  for f in "$@"; do
    mkdir -p "$dir/$(dirname "$f")"
    curl -sSL --retry 20 --retry-all-errors -C - -o "$dir/$f" "https://huggingface.co/$repo/resolve/main/$f"
  done
}
get stabilityai/sd-turbo sd-turbo model_index.json scheduler/scheduler_config.json text_encoder/config.json tokenizer/merges.txt \
  tokenizer/vocab.json tokenizer/special_tokens_map.json tokenizer/tokenizer_config.json unet/config.json \
  vae/config.json vae/diffusion_pytorch_model.fp16.safetensors text_encoder/model.fp16.safetensors \
  unet/diffusion_pytorch_model.fp16.safetensors
get openai/whisper-small whisper-small config.json generation_config.json preprocessor_config.json tokenizer.json \
  tokenizer_config.json vocab.json merges.txt normalizer.json added_tokens.json special_tokens_map.json model.safetensors
get Salesforce/blip-image-captioning-base blip-base config.json preprocessor_config.json tokenizer.json \
  tokenizer_config.json vocab.txt special_tokens_map.json pytorch_model.bin
echo done
