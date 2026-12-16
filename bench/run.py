"""One memory manager, one process: SD-Turbo, 512x512, 1 step, requests with pauses between them.

    python bench/run.py MODE [--budget GIB]

MODE: cuda (everything on the card), model (enable_model_cpu_offload), sequential (enable_sequential_cpu_offload),
block, leaf (group offloading with a stream), offload (this library, with --budget).
Prints one JSON line: the latency of each request and the peak of the card's memory."""
import argparse, json, random, sys, time
from pathlib import Path

import torch
from diffusers import StableDiffusionPipeline

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "python"))

REQUESTS, WARMUP = 30, 5
PAUSE_S, SIGNAL_S = (1.5, 4.0), 1.0  # the pause before a request, and how long before it its signal comes
PROMPTS = ["a fox in the snow", "a teacup on a table", "an astronaut holding an apple", "a cabin in a forest"]

p = argparse.ArgumentParser()
p.add_argument("mode", choices=["cuda", "model", "sequential", "block", "leaf", "offload"])
p.add_argument("--budget", type=float, default=0.0)
p.add_argument("--model", default=str(Path(__file__).parent / ".cache" / "sd-turbo"))
p.add_argument("--requests", type=int, default=REQUESTS)
args = p.parse_args()

pipe = StableDiffusionPipeline.from_pretrained(args.model, torch_dtype=torch.float16, variant="fp16" if "sd-turbo" in args.model else None, safety_checker=None)
pipe.set_progress_bar_config(disable=True)
managed = None
if args.mode == "cuda":
    pipe.to("cuda")
elif args.mode == "model":
    pipe.enable_model_cpu_offload()
elif args.mode == "sequential":
    pipe.enable_sequential_cpu_offload()
elif args.mode in ("block", "leaf"):
    from diffusers.hooks import apply_group_offloading
    block, leaf = dict(offload_type="block_level", num_blocks_per_group=1), dict(offload_type="leaf_level")
    # Diffusers 0.35.2: block_level leaves weights of AutoencoderKL on the CPU inside `decode`, so the VAE is leaf_level
    kinds = dict(text_encoder=block, unet=block, vae=leaf) if args.mode == "block" else dict(text_encoder=leaf, unet=leaf, vae=leaf)
    for name, kind in kinds.items():
        apply_group_offloading(getattr(pipe, name), onload_device=torch.device("cuda"), use_stream=True, **kind)
else:
    import predictive_offloading
    managed = predictive_offloading.manage(pipe, vram_budget=int(args.budget * 2**30))

# where a request's time goes: each stage from the call of the module to its result on the card
stages, opened = {}, {}
def timed(name, call):
    def inner(*a, **k):
        t = time.perf_counter()
        out = call(*a, **k)
        torch.cuda.synchronize()
        stages.setdefault(name, []).append(time.perf_counter() - t)
        return out
    return inner
for name in ("text_encoder", "unet"):
    module = getattr(pipe, name)
    module.register_forward_pre_hook(lambda m, a, name=name: opened.__setitem__(name, time.perf_counter()), prepend=True)
    def close(m, a, out, name=name):
        torch.cuda.synchronize()
        stages.setdefault(name, []).append(time.perf_counter() - opened[name])
    module.register_forward_hook(close)
pipe.vae.decode = timed("vae", pipe.vae.decode)

rng = random.Random(0)
pauses = [rng.uniform(*PAUSE_S) for _ in range(args.requests)]
torch.cuda.reset_peak_memory_stats()
latency = []
for i, pause in enumerate(pauses):
    time.sleep(pause - SIGNAL_S)
    if managed:
        managed.signal()  # the prompt is being typed
    time.sleep(SIGNAL_S)
    start = time.perf_counter()
    image = pipe(PROMPTS[i % len(PROMPTS)], num_inference_steps=1, guidance_scale=0.0, generator=torch.manual_seed(i)).images[0]
    latency.append(time.perf_counter() - start)
    if managed:
        managed.done()
    if i == 0:
        image.save(Path(__file__).parent / "results" / f"first-{args.mode}{args.budget or ''}.png")

steady = sorted(latency[WARMUP:])
out = dict(
    mode=args.mode, budget_gib=args.budget, latency_s=[round(x, 4) for x in latency],
    median_s=round(steady[len(steady) // 2], 4), p90_s=round(steady[int(len(steady) * 0.9)], 4), first_s=round(latency[0], 4),
    peak_gib=round(torch.cuda.max_memory_allocated() / 2**30, 3),
    reserved_gib=round(torch.cuda.max_memory_reserved() / 2**30, 3),
    stage_median_s={k: round(sorted(v[WARMUP:])[len(v[WARMUP:]) // 2], 4) for k, v in stages.items()},
)
if managed:
    facts = managed.facts()
    out["loads"] = sum(f["kind"] == "loaded" for f in facts)
    out["loads_by"] = {by: sum(f["kind"] == "loaded" and f["by"] == by for f in facts) for by in ("use", "plan", "prefetch")}
    out["misses"] = sum(f["kind"] == "used" and not f["ready"] for f in facts)
    (Path(__file__).parent / "results" / f"facts-{args.budget}.jsonl").write_text("\n".join(json.dumps(f) for f in facts), encoding="utf-8")
    managed.close()
print(json.dumps(out))
