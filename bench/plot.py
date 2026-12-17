"""bench/results/three-models.jsonl -> bench/results/three-models.png and a Markdown table on stdout."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.legend_handler import HandlerTuple
from matplotlib.patches import Patch

here = Path(__file__).parent / "results"
rows = [json.loads(line) for line in open(here / "three-models.jsonl", encoding="utf-8")]
names = dict(cuda="all on the card", resident="model offload, the other two resident", model="model offload", leaf="leaf group offload")
theirs = {r["mode"]: r for r in rows if r["mode"] != "offload"}
ours = {(r["budget_gib"], r["block_mib"]): r for r in rows if r["mode"] == "offload"}
INK, MUTED, GREY = "#191919", "#666666", "#8a8a8a"

KIND = [("image", "image · SD-Turbo", "#257de0"), ("speech", "speech · Whisper small", "#008a17"), ("caption", "caption · BLIP base", "#f47230")]
# side by side: a Diffusers mode and our run whose peak is nearest to it
PAIRS = [("leaf", "leaf group\noffload", (0.5, 128.0)), ("model", "model\noffload", (1.7, 128.0)),
         ("resident", "model offload,\nother two resident", (2.0, None)), ("cuda", "all on\nthe card", (3.4, None))]
plt.rcParams.update({"font.size": 11, "font.family": "DejaVu Sans", "axes.spines.top": False, "axes.spines.right": False,
                     "axes.spines.left": False, "axes.edgecolor": "#c8c8c8", "xtick.color": INK, "ytick.color": MUTED})
fig, axes = plt.subplots(1, 3, figsize=(14, 5.0), dpi=200, sharey=True)
for ax, (kind, name, c) in zip(axes, KIND):
    ticks = []
    for i, (mode, label, key) in enumerate(PAIRS):
        a, b = theirs[mode], ours[key]
        for x, r, colour in ((i - 0.2, a, GREY), (i + 0.2, b, c)):
            ax.bar(x, r["by_kind_s"][kind], width=0.36, color=colour, zorder=3)
            ax.text(x, r["by_kind_s"][kind] + 0.03, f"{r['by_kind_s'][kind]:.2f}", ha="center", fontsize=9.5, color=INK)
        ticks.append(f"{label}\n{a['peak_gib']:.1f} | {b['peak_gib']:.1f} GiB")
    ax.set_xticks(range(len(PAIRS)), ticks, fontsize=8.5)
    ax.set_ylim(0, 1.9)
    ax.grid(axis="y", color="#ececec", lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    ax.set_title(name, loc="left", fontsize=12.5, color=c, pad=10, fontweight="bold")
axes[0].set_ylabel("median latency of a request, s", color=MUTED)
mine = tuple(Patch(color=c) for _, _, c in KIND)
fig.legend([Patch(color=GREY), mine], ["Diffusers", "predictive-offloading at the nearest peak video memory   (under each pair, Diffusers | ours)"],
           handler_map={tuple: HandlerTuple(ndivide=None, pad=0.2)}, handlelength=3.2, frameon=False, loc="lower center", ncol=2,
           labelcolor=INK, bbox_to_anchor=(0.5, -0.01))
fig.suptitle("Three models share one card (RTX 4060 Laptop 8 GB), 60 requests in a random order", x=0.012, ha="left", fontsize=12.5, color=INK)
fig.tight_layout(rect=(0, 0.06, 1, 0.96))
fig.savefig(here / "three-models.png", facecolor="white")

print("| Memory manager | Peak, GiB | Median, s | Image, s | Speech, s | Caption, s |\n| :--- | ---: | ---: | ---: | ---: | ---: |")
for r in sorted(rows, key=lambda r: (r["mode"] == "offload", r["peak_gib"])):
    unit = "blocks of 128 MiB" if r["block_mib"] else "whole modules"
    # a run that began with the history of the one before it is of 2026-12-17, when the budget began to count what is computed too
    budget = f"budget {r['budget_gib']} GiB in all, the second run" if r.get("began_with_history") else f"budget {r['budget_gib']} GiB of weights"
    name = f"Diffusers, {names[r['mode']]}" if r["mode"] != "offload" else f"**predictive-offloading**, {unit}, {budget}"
    k = r["by_kind_s"]
    print(f"| {name} | {r['peak_gib']:.2f} | {r['median_s']:.2f} | {k['image']:.2f} | {k['speech']:.2f} | {k['caption']:.2f} |")
