"""bench/results/mixed-2.jsonl -> bench/results/three-models.png and a Markdown table on stdout."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.legend_handler import HandlerTuple
from matplotlib.patches import Patch

here = Path(__file__).parent / "results"
rows = [json.loads(line) for line in open(here / "mixed-2.jsonl", encoding="utf-8")]
rows = [r for r in rows if not r["began_with_history"]]
names = dict(cuda="all on the card", resident="model offload, two models resident", model="model offload", leaf="leaf group offload")
ours = sorted((r for r in rows if r["mode"] == "offload"), key=lambda r: r["peak_gib"])
theirs = [r for r in rows if r["mode"] != "offload"]
INK, MUTED = "#191919", "#666666"

KIND = [("image", "image · SD-Turbo", "#257de0"), ("speech", "speech · Whisper small", "#008a17"), ("caption", "caption · BLIP base", "#f47230")]
# the same memory, side by side: a Diffusers mode and the budget whose peak is nearest to it, every run of that budget
PAIRS = [("model", "model offload", 1.65), ("resident", "model offload, the\nother two resident", 2.0), ("cuda", "all on the card", 3.4)]
every = [json.loads(line) for name in ("mixed-2.jsonl", "mixed-3.jsonl") for line in open(here / name, encoding="utf-8")]
by_mode = {r["mode"]: r for r in theirs}
GREY = "#8a8a8a"
plt.rcParams.update({"font.size": 11, "font.family": "DejaVu Sans", "axes.spines.top": False, "axes.spines.right": False,
                     "axes.spines.left": False, "axes.edgecolor": "#c8c8c8", "xtick.color": INK, "ytick.color": MUTED})
fig, axes = plt.subplots(1, 3, figsize=(13, 4.9), dpi=200, sharey=True)
for ax, (kind, name, c) in zip(axes, KIND):
    ticks = []
    for i, (mode, label, budget) in enumerate(PAIRS):
        runs = [r for r in every if r["mode"] == "offload" and r["budget_gib"] == budget]
        mine = sum(r["by_kind_s"][kind] for r in runs) / len(runs)
        peaks = sorted(r["peak_gib"] for r in runs)
        span = f"{peaks[0]:.1f}" if peaks[-1] - peaks[0] < 0.05 else f"{peaks[0]:.1f}–{peaks[-1]:.1f}"
        ax.bar(i - 0.2, by_mode[mode]["by_kind_s"][kind], width=0.36, color=GREY, zorder=3)
        ax.bar(i + 0.2, mine, width=0.36, color=c, zorder=3)
        ax.text(i - 0.2, by_mode[mode]["by_kind_s"][kind] + 0.03, f"{by_mode[mode]['by_kind_s'][kind]:.2f}", ha="center", fontsize=9.5, color=INK)
        ax.text(i + 0.2, mine + 0.03, f"{mine:.2f}", ha="center", fontsize=9.5, color=INK)
        ticks.append(f"{label}\n{by_mode[mode]['peak_gib']:.1f} | {span} GiB")
    ax.set_xticks(range(len(PAIRS)), ticks, fontsize=9)
    ax.set_ylim(0, 2.2)
    ax.grid(axis="y", color="#ececec", lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    ax.set_title(name, loc="left", fontsize=12.5, color=c, pad=10, fontweight="bold")
axes[0].set_ylabel("median latency of a request, s", color=MUTED)
mine = tuple(Patch(color=c) for _, _, c in KIND)
fig.legend([Patch(color=GREY), mine], ["Diffusers", "predictive-offloading at about the same peak video memory   (under each pair: Diffusers | ours)"],
           handler_map={tuple: HandlerTuple(ndivide=None, pad=0.2)}, handlelength=3.2, frameon=False, loc="lower center", ncol=2,
           labelcolor=INK, bbox_to_anchor=(0.5, -0.01))
fig.suptitle("Three models share one card (RTX 4060 Laptop 8 GB), 60 requests in a random order", x=0.012, ha="left", fontsize=12.5, color=INK)
fig.tight_layout(rect=(0, 0.06, 1, 0.96))
fig.savefig(here / "three-models.png", facecolor="white")

print("| Memory manager | Peak, GiB | Median, s | Image, s | Speech, s | Caption, s |\n| :--- | ---: | ---: | ---: | ---: | ---: |")
for r in theirs + ours:
    name = f"Diffusers: {names[r['mode']]}" if r["mode"] != "offload" else f"**predictive-offloading**, budget {r['budget_gib']} GiB"
    k = r["by_kind_s"]
    print(f"| {name} | {r['peak_gib']:.2f} | {r['median_s']:.2f} | {k['image']:.2f} | {k['speech']:.2f} | {k['caption']:.2f} |")
