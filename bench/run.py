"""Three models on one card, requests in a random order: SD-Turbo (an image), Whisper small (a transcription),
BLIP base (a caption). One memory manager, one process.

    python bench/run.py MODE [--budget GIB]

MODE: cuda (everything on the card), model (Diffusers model offload for SD-Turbo, the other two moved to the card for
their call and back), resident (model offload for SD-Turbo, the other two stay on the card), leaf (group offloading,
leaf level with a stream, for SD-Turbo, the other two moved for their call), offload (this library, with --budget).
Prints one JSON line."""
import argparse, json, random, sys, time
from pathlib import Path

import numpy as np
import torch
from diffusers import StableDiffusionPipeline
from PIL import Image
from transformers import BlipForConditionalGeneration, BlipProcessor, WhisperForConditionalGeneration, WhisperProcessor

sys.path.insert(0, str(Path(__file__).resolve().parent / "binding"))
cache = Path(__file__).parent / ".cache"

REQUESTS, WARMUP = 60, 12
PAUSE_S, SIGNAL_S = (1.5, 4.0), 1.0
KINDS = ["image", "speech", "caption"]  # the signal before a request says which it is: the interface knows

p = argparse.ArgumentParser()
p.add_argument("mode", choices=["cuda", "model", "resident", "leaf", "offload"])
p.add_argument("--budget", type=float, default=0.0)
p.add_argument("--requests", type=int, default=REQUESTS)
p.add_argument("--block", type=float, default=None, help="offload: a module larger than this many MiB is managed as its blocks")
p.add_argument("--wake", action="store_true", help="copy 64 MiB to the card over and over in the second before each request, "
               "as a load ahead would: does a card that was just busy answer faster?")
p.add_argument("--stay", type=float, default=0.0, help="offload: the planner's stay (rule 8)")
p.add_argument("--load-cost", type=float, default=0.0, help="offload: the planner's load_cost")
p.add_argument("--history", default=None, help="offload: a file with what the last run learned, read now and written at the end")
args = p.parse_args()

half = torch.float16
pipe = StableDiffusionPipeline.from_pretrained(str(cache / "sd-turbo"), torch_dtype=half, variant="fp16", safety_checker=None)
pipe.set_progress_bar_config(disable=True)
whisper = WhisperForConditionalGeneration.from_pretrained(str(cache / "whisper-small"), torch_dtype=half).eval()
whisper_in = WhisperProcessor.from_pretrained(str(cache / "whisper-small"))
blip = BlipForConditionalGeneration.from_pretrained(str(cache / "blip-base"), torch_dtype=half).eval()
blip_in = BlipProcessor.from_pretrained(str(cache / "blip-base"))

rng = np.random.default_rng(0)
audio = whisper_in((rng.standard_normal(16000 * 10) * 0.05).astype(np.float32), sampling_rate=16000, return_tensors="pt").input_features.to("cuda", half)
picture = blip_in(Image.fromarray(rng.integers(0, 255, (384, 384, 3), dtype=np.uint8)), return_tensors="pt").pixel_values.to("cuda", half)

began_before = bool(args.history and Path(args.history).exists())
managed, moved = None, args.mode in ("model", "leaf")
if args.mode == "cuda":
    pipe.to("cuda"), whisper.to("cuda"), blip.to("cuda")
elif args.mode in ("model", "resident"):
    pipe.enable_model_cpu_offload()
    if args.mode == "resident":
        whisper.to("cuda"), blip.to("cuda")
elif args.mode == "leaf":
    from diffusers.hooks import apply_group_offloading
    # Diffusers 0.35.2: group offloading leaves Whisper's Conv1d on the CPU, so the other two are moved for their call
    for module in (pipe.text_encoder, pipe.unet, pipe.vae):
        apply_group_offloading(module, onload_device=torch.device("cuda"), offload_type="leaf_level", use_stream=True)
else:
    import predictive_offloading
    modules = dict(text_encoder=pipe.text_encoder, unet=pipe.unet, vae=pipe.vae, whisper=whisper, blip=blip)
    managed = predictive_offloading.manage(modules, vram_budget=int(args.budget * 2**30), held=["whisper", "blip"], history=args.history,
                                          block_bytes=None if args.block is None else int(args.block * 2**20), stay=args.stay, load_cost=args.load_cost)


def on_card(name, model, call):
    if managed:
        with managed.hold(name):
            return call()
    if moved:
        model.to("cuda")
    try:
        return call()
    finally:
        if moved:
            model.to("cpu")


def request(kind, i):
    with torch.inference_mode():
        if kind == "image":
            return pipe("a fox in the snow", num_inference_steps=1, guidance_scale=0.0, generator=torch.manual_seed(i)).images[0]
        if kind == "speech":
            return on_card("whisper", whisper, lambda: whisper.generate(audio, max_new_tokens=24, do_sample=False))
        return on_card("blip", blip, lambda: blip.generate(pixel_values=picture, max_new_tokens=20, do_sample=False))


wake = torch.empty(64 << 20, dtype=torch.uint8).pin_memory() if args.wake else None
order = random.Random(0)
plan = [(order.uniform(*PAUSE_S), order.choice(KINDS)) for _ in range(args.requests)]
torch.cuda.reset_peak_memory_stats()
latency, peaks = [], []
for i, (pause, kind) in enumerate(plan):
    time.sleep(pause - SIGNAL_S)
    if managed:
        managed.signal(KINDS.index(kind))
    if args.wake:
        until = time.perf_counter() + SIGNAL_S
        while time.perf_counter() < until:
            wake.to("cuda", non_blocking=True)
            torch.cuda.synchronize()
    else:
        time.sleep(SIGNAL_S)
    before = torch.cuda.max_memory_allocated()
    start = time.perf_counter()
    request(kind, i)
    torch.cuda.synchronize()
    latency.append(time.perf_counter() - start)
    peaks.append(max(before, torch.cuda.max_memory_allocated()))
    if managed:
        managed.done()

def median(v):
    v = sorted(v)
    return round(v[len(v) // 2], 4) if v else None

steady = [(k, t) for (_, k), t in list(zip(plan, latency))[WARMUP:]]
out = dict(
    mode=args.mode, wake=args.wake, budget_gib=args.budget, block_mib=args.block, units=len(managed.names) if managed else None, began_with_history=began_before,
    first_s=round(sum(latency[:WARMUP]) / WARMUP, 4), kinds=[k for _, k in plan], latency_s=[round(x, 4) for x in latency],
    median_s=median([t for _, t in steady]), p90_s=round(sorted(t for _, t in steady)[int(len(steady) * 0.9)], 4),
    by_kind_s={kind: median([t for k, t in steady if k == kind]) for kind in KINDS},
    peak_gib=round(torch.cuda.max_memory_allocated() / 2**30, 3),
    peak_after_gib=[round(x / 2**30, 3) for x in peaks],  # the running peak after each request: which one raised it reserved_gib=round(torch.cuda.max_memory_reserved() / 2**30, 3),
)
if managed:
    facts = managed.facts()
    for f in facts:
        if "unit" in f:
            f["bytes"] = managed.sizes[f["unit"]]
    out["loads"] = sum(f["kind"] == "loaded" for f in facts)
    out["misses"] = sum(f["kind"] == "used" and not f["ready"] for f in facts)
    # the two sides of the plan, both in time. Late: how long a request stood waiting for its blocks, the sum of the
    # waits of its uses. Early: the memory held by blocks nobody was using, GiB·s, and the loads that left unused
    waited = [0.0] * len(plan)
    for f in facts:
        if f["kind"] == "used":
            waited[f["batch"]] += f["wait_s"]
    q = lambda v, at: round(sorted(v)[min(len(v) - 1, int(len(v) * at))], 4) if v else None
    by = {kind: [w for (_, k), w in list(zip(plan, waited))[WARMUP:] if k == kind] for kind in KINDS}
    out["wait_s"] = {kind: dict(p50=q(v, 0.5), p90=q(v, 0.9)) for kind, v in by.items()}
    since, uses, resident, held, wasted, loading = {}, {}, 0.0, 0.0, 0.0, 0.0
    for f in facts:
        u, gib = f.get("unit"), managed.sizes[f["unit"]] / 2**30 if "unit" in f else 0.0
        if f["kind"] == "loaded":
            since[u], uses[u] = f["at"], 0
            loading += f["took_s"]
        elif f["kind"] == "used" and u in uses:
            uses[u] += 1
        elif f["kind"] == "released":
            held += gib * f["held_s"]
        elif f["kind"] == "unloaded" and u in since:
            resident += gib * (f["at"] - since.pop(u))
            wasted += 0.0 if uses[u] else 1.0
    end = max(f["at"] for f in facts)
    resident += sum(managed.sizes[u] / 2**30 * (end - at) for u, at in since.items())
    out["idle_gib_s"] = round(resident - held, 1)
    out["in_use_share"] = round(held / resident, 4) if resident else None
    out["loads_unused_share"] = round(wasted / max(out["loads"], 1), 4)
    (Path(__file__).parent / "results" / f"facts-{args.budget}{'' if args.block is None else f'-b{args.block:g}'}.jsonl").write_text("\n".join(json.dumps(f) for f in facts), encoding="utf-8")
    managed.close()
print(json.dumps(out))
