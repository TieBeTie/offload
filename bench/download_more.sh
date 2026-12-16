#!/usr/bin/env bash
# Fetches Whisper small and BLIP captioning base (about 1 GB each) into bench/.cache, for bench/mixed.py.
set -e
get() { # repo, dir, files...
  repo=$1; dir="$(dirname "$0")/.cache/$2"; shift 2
  for f in "$@"; do
    mkdir -p "$dir/$(dirname "$f")"
    curl -sSL --retry 20 --retry-all-errors -C - -o "$dir/$f" "https://huggingface.co/$repo/resolve/main/$f"
  done
}
get openai/whisper-small whisper-small config.json generation_config.json preprocessor_config.json tokenizer.json \
  tokenizer_config.json vocab.json merges.txt normalizer.json added_tokens.json special_tokens_map.json model.safetensors
get Salesforce/blip-image-captioning-base blip-base config.json preprocessor_config.json tokenizer.json \
  tokenizer_config.json vocab.txt special_tokens_map.json pytorch_model.bin
echo done
