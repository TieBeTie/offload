"""bench/results/mixed-2.jsonl -> bench/results/three-models.png and a Markdown table on stdout."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

here = Path(__file__).parent / "results"
rows = [json.loads(line) for line in open(here / "mixed-2.jsonl", encoding="utf-8")]
rows = [r for r in rows if not r["began_with_history"]]
names = dict(cuda="all on the card", resident="model offload, two models resident", model="model offload", leaf="leaf group offload")
ours = sorted((r for r in rows if r["mode"] == "offload"), key=lambda r: r["peak_gib"])
theirs = [r for r in rows if r["mode"] != "offload"]
INK, MUTED = "#191919", "#666666"

KIND = [("image", "image · SD-Turbo", "#257de0"), ("speech", "speech · Whisper small", "#008a17"), ("caption", "caption · BLIP base", "#f47230")]
MODE = [("leaf", "leaf group offload", "v"), ("model", "model offload", "s"), ("resident", "model offload, other two resident", "D"),
        ("cuda", "all on the card", "^")]
by_mode = {r["mode"]: r for r in theirs}
plt.rcParams.update({"font.size": 11, "font.family": "DejaVu Sans", "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#c8c8c8", "xtick.color": MUTED, "ytick.color": MUTED, "axes.labelcolor": MUTED})
fig, axes = plt.subplots(1, 3, figsize=(13, 4.6), dpi=200, sharey=True)
for ax, (kind, name, c) in zip(axes, KIND):  # one panel per model, in its colour
    ax.plot([r["peak_gib"] for r in ours], [r["by_kind_s"][kind] for r in ours], "-o", color=c, lw=2.2, ms=7, mec="white", mew=1.4, zorder=4)
    for mode, _, m in MODE:
        ax.plot(by_mode[mode]["peak_gib"], by_mode[mode]["by_kind_s"][kind], m, ms=9, mfc="white", mec=INK, mew=1.8, zorder=3)
    ax.grid(color="#ececec", lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    ax.set_xlabel("peak video memory, GiB")
    ax.set_xlim(0, 4.3)
    ax.set_ylim(0, 2.15)
    ax.set_title(name, loc="left", fontsize=12.5, color=c, pad=10, fontweight="bold")
axes[0].set_ylabel("median latency of a request, s")
h = [Line2D([], [], color=MUTED, lw=2.2, marker="o", mec="white", label="predictive-offloading, budgets 1.65 to 3.0 GiB")]
h += [Line2D([], [], color=INK, lw=0, marker=m, mfc="white", mec=INK, mew=1.8, ms=9, label="Diffusers: " + name) for _, name, m in MODE]
fig.legend(handles=h, frameon=False, loc="lower center", ncol=3, labelcolor=INK, bbox_to_anchor=(0.5, -0.02))
fig.suptitle("Three models share one card (RTX 4060 Laptop 8 GB), 60 requests in a random order", x=0.012, ha="left", fontsize=12.5, color=INK)
fig.tight_layout(rect=(0, 0.11, 1, 0.96))
fig.savefig(here / "three-models.png", facecolor="white")

print("| Memory manager | Peak, GiB | Median, s | Image, s | Speech, s | Caption, s |\n| :--- | ---: | ---: | ---: | ---: | ---: |")
for r in theirs + ours:
    name = f"Diffusers: {names[r['mode']]}" if r["mode"] != "offload" else f"**predictive-offloading**, budget {r['budget_gib']} GiB"
    k = r["by_kind_s"]
    print(f"| {name} | {r['peak_gib']:.2f} | {r['median_s']:.2f} | {k['image']:.2f} | {k['speech']:.2f} | {k['caption']:.2f} |")
